# SPDX-License-Identifier: Apache-2.0
"""Train and calibrate a QFD head.

The head is a matrix M [H, H], initialised at zero. With the model's output embedding E frozen, the logit
of "the generation fails" after sampling token a at hidden state h is <M h, e_a>. Training regresses the
logit of every sampled token of a rollout onto the rollout's failure label (binary cross-entropy; mean
over the tokens of a generation, then mean over the generations of a batch), on a feature cache
(value_steer.qfd.cache) whose index rows carry a split ("train" / "val"). The checkpoint of the epoch with
the lowest validation loss is kept and calibrated on the validation generations
(value_steer.qfd.calibration).
"""
from __future__ import annotations

import os
import random
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from . import cache, hub
from .calibration import calibration_curve, realized_logits
from .head import QHead

WEIGHT_DECAY = 1e-2
GRAD_CLIP = 1.0
MIN_IMPROVEMENT = 1e-4   # a validation loss must beat the best by this much to count
LR_FACTOR = 0.3          # learning-rate multiplier after `patience` epochs without improvement
MAX_LR_REDUCTIONS = 3    # training stops when a further reduction would be due


def collate(batch: list[dict]):
    """Right-pad generations: features [B, Lmax, H] float16, tokens [B, Lmax], mask [B, Lmax], labels [B]."""
    feats = [b["features"] for b in batch]
    lens = [f.shape[0] for f in feats]
    B, Lmax, H = len(feats), max(lens), feats[0].shape[1]
    padded = feats[0].new_zeros((B, Lmax, H))
    tokens = torch.zeros((B, Lmax), dtype=torch.long)
    mask = torch.zeros((B, Lmax), dtype=torch.long)
    for i, (b, n) in enumerate(zip(batch, lens)):
        padded[i, :n] = b["features"]
        tokens[i, :n] = b["tokens"].to(torch.long)
        mask[i, :n] = 1
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.float)
    return padded, tokens, mask, labels


class BatchLoader:
    """Batches of a FeatureCache in order, or in the permutation of numpy's default_rng(seed + epoch) where
    epoch counts the passes made so far. Batches are assembled by threads (a cache read does not hold the
    GIL) and yielded in order."""

    def __init__(self, ds, batch_size: int, shuffle: bool, threads: int = 4, prefetch: int = 2,
                 seed: int = 0):
        self.ds, self.batch_size, self.shuffle = ds, int(batch_size), shuffle
        self.threads, self.prefetch, self.seed = threads, prefetch, seed
        self.epoch = 0

    def __len__(self) -> int:
        return (len(self.ds) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = np.arange(len(self.ds))
        if self.shuffle:
            np.random.default_rng(self.seed + self.epoch).shuffle(order)
        self.epoch += 1
        batches = iter([order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)])

        def build(rows):
            return collate([self.ds[int(j)] for j in rows])

        with ThreadPoolExecutor(max_workers=self.threads) as pool:
            inflight = deque()
            for _ in range(self.threads * self.prefetch):
                rows = next(batches, None)
                if rows is None:
                    break
                inflight.append(pool.submit(build, rows))
            while inflight:
                first = inflight.popleft()
                rows = next(batches, None)
                if rows is not None:
                    inflight.append(pool.submit(build, rows))
                yield first.result()


def batch_loss(head, unembed, feats, tokens, mask, labels) -> torch.Tensor:
    """Binary cross-entropy of every sampled token's logit against the generation's failure label: mean over
    the positions of a generation, then mean over the batch."""
    pred = realized_logits(head.value_hidden(feats), unembed, tokens)
    valid = mask[:, :-1].float() * mask[:, 1:].float()
    target = labels.to(pred.dtype).view(-1, 1).expand_as(pred)
    per_token = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    return ((per_token * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)).mean()


def train_q_head(cache_dir: str, out: str | None = None, *, batch_size: int = 64, epochs: int = 30,
                 lr: float = 1e-4, warmup_steps: int = 1000, patience: int = 3, seed: int = 0,
                 levels=(0.05, 0.25, 0.45, 0.65, 0.85), state_path: str | None = None,
                 config: dict | None = None, log=print) -> QHead:
    """Train on the cache's "train" generations, select and calibrate on its "val" generations.

    Schedule: linear warm-up over warmup_steps, then linear decay to zero at epochs * steps_per_epoch;
    after `patience` epochs without a new best validation loss the rate is multiplied by LR_FACTOR (the
    count restarts), and training stops when that would happen a fourth time. The defaults are the
    settings of the paper's heads (its DeepMath and FaithEval heads used batch sizes 8 and 16).

    out: where to write the head: a path ending in ".bin" writes the original layout (head.bin +
    head.bin.meta.json), any other path a directory in the Hugging Face layout; None writes nothing.
    state_path: the training state after every epoch (default `out`.train_state.pt when `out` ends in
    ".bin"); a run interrupted between epochs continues from it, and it is removed at the end.
    config: descriptive keys of the head's config (base_model, sampling, task, ...).
    Returns the trained, calibrated head (thresholds rounded to 6 decimals, the values QFD runs with), with
    the original sidecar's meta in `head.train_meta` and the unrounded thresholds in
    `head.thresholds_unrounded`.
    """
    alphas = [float(a) for a in levels]
    if state_path is None and out is not None and out.endswith(".bin"):
        state_path = out + ".train_state.pt"

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Both operands of every product here were stored in float16; TF32 matmuls lose nothing they carry.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    unembed = cache.load_unembedding(cache_dir, device)
    train_set = cache.FeatureCache(cache_dir, "train")
    val_set = cache.FeatureCache(cache_dir, "val")
    train_batches = BatchLoader(train_set, batch_size, shuffle=True)
    val_batches = BatchLoader(val_set, batch_size, shuffle=False)
    head = QHead(train_set.H).to(device)
    log(f"# train={len(train_set)} val={len(val_set)} H={train_set.H} device={device}", flush=True)

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    decay = {"f": 1.0}
    warm = max(1, warmup_steps)
    total = max(warm + 1, epochs * len(train_batches))

    def lr_factor(step):
        base = (step + 1) / warm if step < warm else max(0.0, (total - step) / (total - warm))
        return base * decay["f"]

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    best, bad, best_state, step, reductions, first_epoch = float("inf"), 0, None, 0, 0, 0
    if state_path is not None and os.path.exists(state_path):
        st = torch.load(state_path, map_location=device, weights_only=False)
        head.net.load_state_dict(st["head"])
        opt.load_state_dict(st["opt"])
        decay["f"] = st["decay_f"]
        best, bad, reductions = st["best"], st["bad"], st["reductions"]
        step, best_state = st["step"], st["best_state"]
        first_epoch = st["epoch"] + 1
        for _ in range(step):
            sched.step()
        train_batches.epoch = first_epoch
        log(f"# resumed: epoch {first_epoch}, step {step}, best {best:.4f}, lr x{decay['f']:.3g}", flush=True)

    def to_device(batch):
        return [x.to(device) for x in batch]

    for epoch in range(first_epoch, epochs):
        head.train()
        t0 = time.perf_counter()
        running, n_batches = 0.0, 0
        for batch in train_batches:
            opt.zero_grad()
            loss = batch_loss(head, unembed, *to_device(batch))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
            step += 1
            running += float(loss.detach())
            n_batches += 1
        minutes = (time.perf_counter() - t0) / 60
        head.eval()
        val_total, val_n = 0.0, 0
        with torch.no_grad():
            for batch in val_batches:
                val_total += float(batch_loss(head, unembed, *to_device(batch)))
                val_n += 1
        val_loss = val_total / max(val_n, 1)
        is_best = val_loss < best - MIN_IMPROVEMENT
        if is_best:
            best, bad = val_loss, 0
            best_state = {k: t.detach().clone() for k, t in head.net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience and reductions < MAX_LR_REDUCTIONS:
                decay["f"] *= LR_FACTOR
                reductions += 1
                bad = 0
                log(f"  plateau -> lr x{LR_FACTOR} (reduction {reductions}/{MAX_LR_REDUCTIONS})", flush=True)
        log(f"epoch {epoch + 1}/{epochs} train={running / max(n_batches, 1):.4f} val={val_loss:.4f}"
            f" [{minutes:.1f}min, lr={opt.param_groups[0]['lr']:.1e}]"
            + (" *best" if is_best else f" (no-improve {bad}/{patience})"), flush=True)
        if state_path is not None:
            torch.save({"head": head.net.state_dict(), "opt": opt.state_dict(), "decay_f": decay["f"],
                        "best": best, "bad": bad, "reductions": reductions, "step": step, "epoch": epoch,
                        "best_state": best_state}, state_path + ".tmp")
            os.replace(state_path + ".tmp", state_path)
        if bad >= patience and reductions >= MAX_LR_REDUCTIONS:
            log(f"early stop at epoch {epoch + 1}", flush=True)
            break
    if best_state is not None:
        head.net.load_state_dict(best_state)

    exact, calibration, discrimination = calibration_curve(head, unembed, val_set, alphas, device)
    meta = {"loss": "bce", "val_loss": best, "seed": seed, "calibration": calibration,
            "discrimination": discrimination}
    threshold = exact[alphas.index(0.05)] if 0.05 in alphas else None
    head.config.update(config or {})
    head.set_calibration(calibration["alphas"], calibration["thresholds"])
    head.config["training"] = {**hub.training_info(meta), "batch_size": batch_size, "epochs": epochs,
                               "lr": lr, "warmup_steps": warmup_steps, "patience": patience}
    head.train_meta, head.thresholds_unrounded = meta, exact
    if out is not None and out.endswith(".bin"):
        head.save_legacy(out, threshold, meta)
    elif out is not None:
        head.save_pretrained(out, overwrite=True)
    if state_path is not None and os.path.exists(state_path):
        os.remove(state_path)
    log(f"[calibrate] c(alpha) = {' '.join(f'{c:.4f}' for c in exact)}", flush=True)
    log(f"[discrimination] AUC(mean)={discrimination['auc_traj_mean']:.3f} "
        f"AUC(max)={discrimination['auc_traj_max']:.3f}", flush=True)
    head.eval()
    head.requires_grad_(False)
    return head
