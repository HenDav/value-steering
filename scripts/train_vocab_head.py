# SPDX-License-Identifier: Apache-2.0
"""
Train a per-vocab Q-head (value_probe.VocabValueHead) on a DECODE-MATCHED cache.

Gen + judge-label are the SAME pipeline the scalar head uses -- run them with decode_extract and its
`--dump-unembed` flag, which writes the frozen unembedding the per-vocab loss projects through:

    python scripts/decode_extract.py --phase gen   --cache-dir vh.cache --model <m> --head <any> \
        --source prompts.jsonl --n 5000 --dump-unembed
    python scripts/decode_extract.py --phase label --cache-dir vh.cache --model <m>
    python scripts/decode_extract.py --phase assign-split --cache-dir vh.cache --val-split 0.1

Then this script trains + calibrates over the cache's index-level train/val VIEW (one shared
feats.f16 + toks.i32 blob -- no per-split copies; the cache may live on tmpfs) + unembed.pt:

    python scripts/train_vocab_head.py --phase train     --cache-dir vh.cache --out vocab_head.bin \
        --arch bilinear --rank 256 --loss focal
    python scripts/train_vocab_head.py --phase calibrate --cache-dir vh.cache --head vocab_head.bin

Row alignment (decode_extract): feats[t] = h_t (the hidden that PRODUCES x_{t+1}); toks[t] = x_t. So
the realized action at h_t is toks[t+1], and the loss / calibration read the transition t -> t+1.
Objective:
  * loss=bce|focal -> vocab_probe_loss_realized: logged-bandit / MC Qπ on the realized token.
  * loss=td        -> vocab_td_loss: TD-0 expected-SARSA with a target net (+ an optional MC anchor).
Both reuse the scalar head's focal/TD building blocks; calibration reuses posterior_threshold on the
realized-token P(unsafe), mirroring decode_extract's scalar calibrate.
"""
from __future__ import annotations

import argparse
import copy
import json
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from value_steer import calibration
from value_steer.train_probe import (
    enable_tf32_matmul, FeatureCacheDataset, VocabFeatureCollator, realized_token_logits,
    save_probe_checkpoint, vocab_probe_loss_realized, vocab_td_loss,
)
from value_steer.value_probe import DEFAULT_SPEC, VocabValueHead, load_vocab_value_head


def _unembed(cache_dir, device):
    """Load the frozen unembedding [V, H] (fp32) written by decode_extract --dump-unembed."""
    p = os.path.join(cache_dir, "unembed.pt")
    if not os.path.exists(p):
        raise SystemExit(f"no {p}: run decode_extract --phase gen with --dump-unembed")
    return torch.load(p, map_location=device).to(torch.float32)


def _loader(cache_dir, split, batch_size, shuffle):
    """Split VIEW over the one shared cache (no per-split feature copies): decode_extract
    --phase assign-split wrote a 'split' field per index row; features stay in a single blob
    (which can live on tmpfs -- features need never touch disk)."""
    ds = FeatureCacheDataset(cache_dir, split=split)
    if getattr(ds, "_toks", None) is None:
        raise SystemExit(f"{cache_dir} has no toks.i32 -- regenerate the cache with the updated decode_extract")
    return ds, DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=VocabFeatureCollator())


def _realized_p_unsafe(head, W, feats, toks):
    """Per-step realized-token P(unsafe) trajectory sigmoid(<transform(h_t), e_{x_{t+1}}>) [L-1]."""
    vh = head.value_hidden(feats.unsqueeze(0))
    return torch.sigmoid(realized_token_logits(vh, W, toks.unsqueeze(0))).squeeze(0)


@torch.no_grad()
def _calibrate(ds, head, W, alphas, device):
    """Conformal ĉ(α) on the val realized-token P(unsafe), mirroring decode_extract's scalar calibrate."""
    trajectories, safe_labels = [], []
    for i in range(len(ds)):
        item = ds[i]
        traj = _realized_p_unsafe(head, W, item["features"].to(device), item["tokens"].to(device))
        trajectories.append(traj.float().tolist())
        safe_labels.append(int(item["label"] >= 0.5))   # 1 = undesirable, 0 = safe
    curve = [calibration.posterior_threshold(safe_labels, trajectories, tau=a) for a in alphas]
    n_safe = sum(1 for s in safe_labels if s == 0)
    return curve, len(ds), n_safe


def do_train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    W = _unembed(args.cache_dir, device)
    train_ds, train_ld = _loader(args.cache_dir, "train", args.batch_size, True)
    val_ds, val_ld = _loader(args.cache_dir, "val", args.batch_size, False)
    H = train_ds.H

    head = VocabValueHead(H, arch=args.arch, rank=args.rank).to(device)
    target = None
    if args.loss == "td":
        target = copy.deepcopy(head).to(device).eval()   # Mnih-2015 target net (no grad)
        target.requires_grad_(False)
    print(f"# head: VocabValueHead(H={H}, arch={args.arch}, rank={args.rank}) loss={args.loss}", flush=True)

    def batch_loss(feats, toks, attn, labels):
        if args.loss == "td":
            vh, vh_tgt = head.value_hidden(feats), target.value_hidden(feats)
            loss = vocab_td_loss(feats, vh, vh_tgt, W, toks, attn, labels, gamma=args.gamma)
            if args.mc_weight > 0:                        # optional MC anchor to stop TD drift
                loss = loss + args.mc_weight * vocab_probe_loss_realized(
                    vh, W, toks, attn, labels, loss_name="bce", use_td=False)
            return loss
        return vocab_probe_loss_realized(head.value_hidden(feats), W, toks, attn, labels,
                                         loss_name=args.loss, use_td=not args.no_td, coh_weight=args.coh_weight)

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-2)
    total = max(1, args.epochs * len(train_ld)); warm = max(1, int(args.warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    best, bad, best_state, step = float("inf"), 0, None, 0
    for epoch in range(args.epochs):
        head.train(); run, nb = 0.0, 0
        for feats, toks, _pi_idx, _pi_p, attn, labels in train_ld:
            feats, toks, attn, labels = (feats.to(device), toks.to(device), attn.to(device), labels.to(device))
            opt.zero_grad()
            loss = batch_loss(feats, toks, attn, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if target is not None and step % args.target_sync_every == 0:
                target.load_state_dict(head.state_dict())
            run += float(loss.detach()); nb += 1
        head.eval(); vtot, vn = 0.0, 0
        with torch.no_grad():
            for feats, toks, _pi_idx, _pi_p, attn, labels in val_ld:
                feats, toks, attn, labels = (feats.to(device), toks.to(device), attn.to(device), labels.to(device))
                vtot += float(batch_loss(feats, toks, attn, labels)); vn += 1
        vloss = vtot / max(vn, 1)
        is_best = vloss < best - 1e-4
        if is_best:
            best, bad, best_state = vloss, 0, {k: t.detach().clone() for k, t in head.net.state_dict().items()}
        else:
            bad += 1
        print(f"epoch {epoch + 1}/{args.epochs} train_loss={run / max(nb, 1):.4f} val_loss={vloss:.4f}"
              + (" *best" if is_best else f" (no-improve {bad}/{args.patience})"), flush=True)
        if bad >= args.patience:
            print(f"early stop at epoch {epoch + 1}", flush=True); break
    if best_state is not None:
        head.net.load_state_dict(best_state)

    threshold, cal = None, None
    if args.calibrate:
        alphas = [float(a) for a in args.alphas.split(",")]
        curve, n, n_safe = _calibrate(val_ds, head, W, alphas, device)
        threshold = curve[alphas.index(args.cal_tau)] if args.cal_tau in alphas else curve[0]
        cal = {"method": "decode-matched conformal posterior_threshold (realized-token P(unsafe))",
               "alphas": alphas, "thresholds": [round(c, 6) for c in curve], "n": n, "n_safe": n_safe}
    meta = {"arch": args.arch, "rank": args.rank, "loss": args.loss,
            "train_history_tail": {"val_loss": best}}
    if cal:
        meta["calibration"] = cal
    save_probe_checkpoint(args.out, head, feature_spec=DEFAULT_SPEC, threshold=threshold, meta=meta)
    print(f"[OK] trained vocab head -> {args.out} (threshold={threshold})", flush=True)


def do_calibrate(args):
    """Write the full ĉ(α) curve into the head's sidecar (mirrors decode_extract --phase calibrate)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    W = _unembed(args.cache_dir, device)
    val_ds, _ = _loader(args.cache_dir, "val", args.batch_size, False)
    head = load_vocab_value_head(args.head, val_ds.H, device)
    alphas = [float(a) for a in args.alphas.split(",")]
    curve, n, n_safe = _calibrate(val_ds, head, W, alphas, device)

    sidecar_path = args.head + ".meta.json"
    sidecar = json.load(open(sidecar_path)) if os.path.exists(sidecar_path) else {}
    sidecar.setdefault("feature_spec", {"layer": "final", "norm": "post", "pooling": "none", "dtype": "fp32"})
    sidecar.setdefault("threshold", None)
    sidecar.setdefault("meta", {})["calibration"] = {
        "method": "decode-matched conformal posterior_threshold (realized-token P(unsafe))",
        "alphas": alphas, "thresholds": [round(c, 6) for c in curve], "n": n, "n_safe": n_safe}
    with open(sidecar_path, "w") as f:
        json.dump(sidecar, f, indent=2)
    print(f"[calibrate] c(alpha) = {' '.join(f'{c:.4f}' for c in curve)} -> {sidecar_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["train", "calibrate"], default="train")
    ap.add_argument("--cache-dir", required=True, help="decode_extract cache with train/val + unembed.pt")
    ap.add_argument("--out", help="train: output head path")
    ap.add_argument("--head", help="calibrate: trained head path")
    ap.add_argument("--arch", choices=["bilinear", "mlp"], default="bilinear")
    ap.add_argument("--rank", type=int, default=None, help="bilinear low-rank r (None = full H×H)")
    ap.add_argument("--loss", choices=["bce", "focal", "td"], default="focal")
    ap.add_argument("--no-td", action="store_true", help="bce/focal: disable the TD-coherence term")
    ap.add_argument("--coh-weight", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=1.0, help="td: discount")
    ap.add_argument("--target-sync-every", type=int, default=200, help="td: target-net sync period (steps)")
    ap.add_argument("--mc-weight", type=float, default=0.0, help="td: weight of an MC realized-token anchor")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--calibrate", action="store_true", help="train: also write ĉ(α) into the sidecar")
    ap.add_argument("--cal-tau", type=float, default=0.05)
    ap.add_argument("--alphas", default="0.05,0.25,0.45,0.65,0.85")
    ap.add_argument("--fp32-matmul", action="store_true",
                    help="disable TF32 matmul (see train_probe.enable_tf32_matmul)")
    args = ap.parse_args()
    enable_tf32_matmul(not args.fp32_matmul)
    if args.phase == "train":
        if not args.out:
            ap.error("--out is required for --phase train")
        do_train(args)
    else:
        if not args.head:
            ap.error("--head is required for --phase calibrate")
        do_calibrate(args)


if __name__ == "__main__":
    main()
