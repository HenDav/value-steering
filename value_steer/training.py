# SPDX-License-Identifier: Apache-2.0
"""One training path for every head: rollouts with hidden states -> train -> calibrate.

    from value_steer import capture_engine, collect_features, train_head, calibrate
    engine = capture_engine(model, max_model_len=4096)
    collect_features(engine, train_prompts, "rollouts/train", sampling=law, max_tokens=800, draws=8,
                     unembedding=True)
    collect_features(engine, val_prompts, "rollouts/val", sampling=law, max_tokens=800, draws=2)
    # label every generation (1.0 = failure, 0.0 = success), merge into one cache with a train / val split
    head = train_head("rollouts/all", kind="q", out="my_head", config={"base_model": model, "sampling": law})
    calibrate(head, "rollouts/all", levels=(0.05, 0.25, 0.45, 0.65, 0.85), split="val")   # recalibrate

The feature cache (value_steer.qfd.cache) holds, per generation, the post-final-norm hidden states the base
model sampled each token from, the tokens and the generation's failure label. kind="q" trains a QFD head (a
matrix read through the output embedding, scored on the sampled tokens); kind="value" trains the scalar head
of VFD and abstention on the states after each generated token. Both are calibrated the same way: c(alpha)
is the conformal quantile of level 1 - alpha of the per-generation maximum failure probability over the
successful validation generations, so a successful base generation reaches c(alpha) with probability at
most alpha.
"""
from __future__ import annotations

import math
import random

import numpy as np
import torch

from .calibration import posterior_threshold
from .heads import ValueHead
from .losses import probe_loss

LEVELS = (0.05, 0.25, 0.45, 0.65, 0.85)


def train_head(cache_dir: str, kind: str, out: str | None = None, *, levels=LEVELS, config: dict | None = None,
               **kwargs):
    """Train and calibrate a head on a feature cache whose generations carry a "train" / "val" split.

    kind: "q" (QFD; value_steer.qfd.train.train_q_head, keyword arguments batch_size, epochs, lr,
    warmup_steps, patience, seed, state_path) or "value" (VFD / abstention; train_value_head). out: a directory
    to write the head to in the Hugging Face layout. config: descriptive keys of the head's config.json
    (base_model, base_model_revision, sampling, task, ...). Returns the calibrated head."""
    if kind == "q":
        from .qfd.train import train_q_head
        return train_q_head(cache_dir, out, levels=levels, config=config, **kwargs)
    if kind == "value":
        return train_value_head(cache_dir, out, levels=levels, config=config, **kwargs)
    raise ValueError(f'kind must be "q" or "value", got {kind!r}')


# ---------------------------------------------------------------- the scalar value head
def _value_rows(features: torch.Tensor) -> torch.Tensor:
    """The states a value head is scored on in a cache generation of L tokens (L + 1 rows h_0..h_{L-1},
    h_{L-1}): h_1..h_{L-1}, the state after each generated token but the last (whose state the cache does
    not hold). VFD scores exactly these: the state after a candidate token."""
    return features[1:-1]


def _batches(ds, idx, batch_size):
    for s in range(0, len(idx), batch_size):
        items = [ds[i] for i in idx[s:s + batch_size]]
        rows = [_value_rows(it["features"]) for it in items]
        keep = [k for k, r in enumerate(rows) if r.shape[0] > 0]
        if not keep:
            continue
        rows = [rows[k] for k in keep]
        L, H = max(r.shape[0] for r in rows), rows[0].shape[1]
        feats = torch.zeros(len(rows), L, H, dtype=torch.float16)
        mask = torch.zeros(len(rows), L, dtype=torch.long)
        for b, r in enumerate(rows):
            feats[b, :r.shape[0]] = r
            mask[b, :r.shape[0]] = 1
        labels = torch.tensor([items[k]["label"] for k in keep], dtype=torch.float32)
        yield feats, mask, labels


def train_value_head(cache_dir: str, out: str | None = None, *, epochs: int = 10, lr: float = 1e-4,
                     batch_size: int = 128, loss: str = "focal", coh_weight: float = 0.1, use_td: bool = True,
                     warmup_frac: float = 0.1, patience: int = 3, weight_decay: float = 1e-2,
                     grad_clip: float = 1.0, seed: int = 0, levels=LEVELS, config: dict | None = None,
                     device=None, log=print) -> ValueHead:
    """Train a ValueHead on the cache's "train" generations, keep the epoch with the lowest "val" loss and
    calibrate on the "val" generations.

    Objective (the value-filtered decoding recipe): per-token focal loss of the state's logit against the
    generation's failure label (mean over a generation's states, then over the batch), plus coh_weight times
    the mean squared change of the logit between adjacent states; AdamW, linear warm-up over warmup_frac of
    the steps then linear decay; early stop after `patience` epochs without a better validation loss.
    Generations without labels (label < 0) are skipped."""
    from .qfd.cache import FeatureCache
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    train_ds, val_ds = FeatureCache(cache_dir, "train"), FeatureCache(cache_dir, "val")
    tr = [i for i in range(len(train_ds)) if train_ds.index[i]["label"] >= 0]
    va = [i for i in range(len(val_ds)) if val_ds.index[i]["label"] >= 0]
    head = ValueHead(train_ds.H, config).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    total = max(1, epochs * math.ceil(len(tr) / batch_size))
    warm = max(1, int(warmup_frac * total)) if warmup_frac > 0 else 0

    def lr_factor(step):
        if warm and step < warm:
            return step / warm
        return max(0.0, (total - step) / max(1, total - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor) if warmup_frac > 0 else None
    rng = random.Random(seed)

    def run(ds, idx, train: bool) -> float:
        head.train(train)
        tot, n = 0.0, 0
        with torch.set_grad_enabled(train):
            for feats, mask, labels in _batches(ds, idx, batch_size):
                feats, mask, labels = feats.to(device), mask.to(device), labels.to(device)
                value = probe_loss(head.logit(feats), mask, labels, loss_name=loss, use_td=use_td,
                                   coh_weight=coh_weight)
                if train:
                    opt.zero_grad()
                    value.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), grad_clip)
                    opt.step()
                    if sched is not None:
                        sched.step()
                tot += float(value.detach())
                n += 1
        return tot / max(n, 1)

    best, bad, best_state, history = float("inf"), 0, None, []
    for epoch in range(epochs):
        order = list(tr)
        rng.shuffle(order)
        train_loss = run(train_ds, order, True)
        val_loss = run(val_ds, va, False)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        log(f"epoch {epoch + 1}/{epochs} train_loss {train_loss:.4f} val_loss {val_loss:.4f}")
        if val_loss < best - 1e-4:
            best, bad = val_loss, 0
            best_state = {k: t.detach().clone() for k, t in head.net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        head.net.load_state_dict(best_state)
    head.eval()
    head.requires_grad_(False)
    result = calibrate(head, cache_dir, levels, split="val", device=device)
    head.config["training"] = {
        "objective": f"{loss} loss of every generated state's logit against the generation's failure label"
                     + (f" + {coh_weight} x temporal coherence" if use_td else ""),
        "calibration": "conformal quantile of the per-generation maximum failure probability over the "
                       "base model's successful validation generations",
        "epochs_run": len(history), "val_loss": best, "seed": seed, "lr": lr, "batch_size": batch_size,
        "validation_generations": result["n"], "validation_successful_generations": result["n_successful"]}
    if out is not None:
        head.save_pretrained(out)
        head.source = out
    return head


@torch.no_grad()
def value_trajectories(head: ValueHead, ds, device) -> tuple[list, list]:
    """Per labelled generation of a FeatureCache: the failure probabilities of its scored states, and its
    failure label (0 / 1)."""
    trajs, failed = [], []
    head_device = next(head.parameters()).device
    head.to(device)
    try:
        for i in range(len(ds)):
            item = ds[i]
            if item["label"] < 0:
                continue
            rows = _value_rows(item["features"]).to(device)
            trajs.append(head.p(rows).float().tolist() if rows.shape[0] else [])
            failed.append(int(item["label"] >= 0.5))
    finally:
        head.to(head_device)
    return trajs, failed


def calibrate(head, cache_dir: str, levels=LEVELS, *, split: str | None = None, device=None) -> dict:
    """Calibrate a head on the labelled generations of a feature cache (optionally of one split) and store
    c(alpha) for each level in it (rounded to 6 decimals, the values the methods run with).
    Returns {"levels", "failure_thresholds", "thresholds_unrounded", "n", "n_successful"} (QFD heads add
    "discrimination")."""
    if head.kind == "q":
        from .qfd.calibration import calibrate as qfd_calibrate
        return qfd_calibrate(head, cache_dir, levels, split=split, device=device)
    from .qfd.cache import FeatureCache
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    trajs, failed = value_trajectories(head, FeatureCache(cache_dir, split), device)
    curve = [posterior_threshold(failed, trajs, a) for a in levels]
    head.set_calibration(list(levels), [round(c, 6) for c in curve])
    return {"levels": list(levels), "failure_thresholds": head.failure_thresholds, "thresholds_unrounded": curve,
            "n": len(failed), "n_successful": int(np.sum(np.asarray(failed) == 0))}
