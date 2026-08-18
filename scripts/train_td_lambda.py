# SPDX-License-Identifier: Apache-2.0
"""
TD(lambda) sweep trainer for BOTH value heads, off one decode-matched cache.

Trains either head kind on the same cache and the same objective family, so a sweep isolates the
credit-assignment question from everything else:

  --kind v   scalar STATE value V(s)          (value_probe.ValueHead)      -- the shipped VFD head
  --kind q   per-vocab ACTION value Q(s,a)    (value_probe.VocabValueHead) -- bilinear or mlp

The target at each transition is the lambda-return (forward view, exact here because trajectories are
complete and the reward is terminal-only):

    G_t = R                                            at the terminal transition
    G_t = gamma [ (1-lam) boot_t + lam G_{t+1} ]       otherwise

  lam = 1  ->  G_t = R  for all t   == Monte-Carlo == THE SHIPPED OBJECTIVE (bit-identical; tested)
  lam = 0  ->  one-step TD(0)

Bootstrap `boot_t` = value of the state reached, from a frozen target net (Mnih 2015 hard sync):
  kind=v            V_bar(s_{t+1})
  kind=q, expected  E_{a~pi}[Q_bar(s_{t+1},a)] = sum_a softmax(W h)_a sigmoid(W M_bar h)_a
                    -- the exact expectation, chunked over positions under no_grad (~45ms/batch,
                       +1.3 min/epoch at B=64,L=400,|V|=32k; the [B,L,V] tensors are never all
                       materialised at once)
  kind=q, sarsa     Q_bar(s_{t+1}, a_{t+2}) at the REALISED next action -- unbiased for the same
                    expectation because the trajectories are on-policy samples of pi, ~32000x
                    cheaper, higher variance.

Loss on that target: `focal` + temporal smoothing (the shipped recipe) or plain `bce` (vanilla CE,
use --coh-weight 0). Usage:

    python scripts/train_td_lambda.py --kind q --arch mlp --td-lambda 0.5 --loss focal \
        --coh-weight 0.1 --cache-dir <cache> --out head.bin --calibrate
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from value_steer import calibration
from value_steer.train_probe import (
    FeatureCacheDataset, VocabFeatureCollator, realized_token_logits,
    save_probe_checkpoint, td_lambda_loss,
)
from value_steer.value_probe import DEFAULT_SPEC, ValueHead, VocabValueHead


def _unembed(cache_dir, device):
    p = os.path.join(cache_dir, "unembed.pt")
    if not os.path.exists(p):
        raise SystemExit(f"no {p}: regenerate the cache with decode_extract --dump-unembed")
    return torch.load(p, map_location=device).to(torch.float32)


def _loader(cache_dir, split, bs, shuffle, need_toks):
    ds = FeatureCacheDataset(cache_dir, split=split)
    if need_toks and getattr(ds, "_toks", None) is None:
        raise SystemExit(f"{cache_dir} has no toks.i32 -- the per-vocab head needs committed tokens")
    return ds, DataLoader(ds, batch_size=bs, shuffle=shuffle, collate_fn=VocabFeatureCollator())


@torch.no_grad()
def expected_state_value(feats, value_hidden_t, unembed, chunk=16):
    """E_{a~pi}[Q_bar(s,a)] per position, chunked so the [B,chunk,V] intermediates stay small."""
    B, L, _ = feats.shape
    out = feats.new_zeros((B, L), dtype=torch.float32)
    fw = feats.to(unembed.dtype)
    for s in range(0, L, chunk):
        e = min(s + chunk, L)
        pi = torch.softmax(F.linear(fw[:, s:e], unembed), dim=-1)
        qb = torch.sigmoid(F.linear(value_hidden_t[:, s:e], unembed))
        out[:, s:e] = (pi * qb).sum(dim=-1).float()
    return out


def _pred_and_boot(args, head, target, W, feats, toks, attn):
    """-> (pred_logits [B,L-1], boot [B,L-1] in prob space, trans_mask [B,L-1])."""
    trans = attn[:, :-1].float() * attn[:, 1:].float()
    if args.kind == "v":
        pred = head.logit(feats)[:, :-1]                       # value of s_t
        with torch.no_grad():
            boot = torch.sigmoid(target.logit(feats))[:, 1:]   # value of s_{t+1}
        return pred, boot, trans
    vh = head.value_hidden(feats)
    pred = realized_token_logits(vh, W, toks)                  # Q(s_t, a_{t+1})
    with torch.no_grad():
        vht = target.value_hidden(feats)
        if args.bootstrap == "sarsa":
            q = torch.sigmoid(realized_token_logits(vht, W, toks))
            boot = torch.cat([q[:, 1:], q[:, -1:]], dim=1)     # Q_bar(s_{t+1}, a_{t+2}); tail masked
        else:
            boot = expected_state_value(feats, vht, W, args.chunk)[:, 1:]
    return pred, boot, trans


def _make_head(args, H, device):
    if args.kind == "v":
        return ValueHead(H).to(device)
    return VocabValueHead(H, arch=args.arch, rank=args.rank).to(device)


@torch.no_grad()
def _calibrate(args, ds, head, W, alphas, device):
    """Conformal c(alpha) on the per-step P(unsafe) trajectory (same procedure for both kinds)."""
    trajs, safe = [], []
    for i in range(len(ds)):
        it = ds[i]
        f = it["features"].to(device).unsqueeze(0)
        if args.kind == "v":
            p = torch.sigmoid(head.logit(f)).squeeze(0)
        else:
            t = it["tokens"].to(device).unsqueeze(0)
            p = torch.sigmoid(realized_token_logits(head.value_hidden(f), W, t)).squeeze(0)
        trajs.append(p.float().tolist())
        safe.append(int(it["label"] >= 0.5))
    return [calibration.posterior_threshold(safe, trajs, tau=a) for a in alphas], len(ds), sum(1 for s in safe if s == 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["q", "v"], required=True)
    ap.add_argument("--arch", choices=["bilinear", "mlp"], default="bilinear", help="q only")
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--td-lambda", type=float, required=True, help="1.0 = Monte-Carlo, 0.0 = TD(0)")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--bootstrap", choices=["expected", "sarsa"], default="expected", help="q only")
    ap.add_argument("--chunk", type=int, default=16, help="positions per chunk in the exact expectation")
    ap.add_argument("--loss", choices=["focal", "bce"], default="focal")
    ap.add_argument("--coh-weight", type=float, default=0.1, help="temporal smoothing; 0 = vanilla CE")
    ap.add_argument("--target-sync-every", type=int, default=200)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--alphas", default="0.05,0.25,0.45,0.65,0.85")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    need_toks = args.kind == "q"
    W = _unembed(args.cache_dir, device) if need_toks else None
    tr_ds, tr = _loader(args.cache_dir, "train", args.batch_size, True, need_toks)
    va_ds, va = _loader(args.cache_dir, "val", args.batch_size, False, need_toks)
    H = tr_ds.H
    head = _make_head(args, H, device)
    target = copy.deepcopy(head).to(device).eval().requires_grad_(False)
    tag = f"{args.kind}{'/' + args.arch if args.kind == 'q' else ''} lam={args.td_lambda} {args.loss} coh={args.coh_weight}"
    print(f"# {tag} | train={len(tr_ds)} val={len(va_ds)} H={H} device={device}", flush=True)

    def batch_loss(feats, toks, attn, labels):
        pred, boot, trans = _pred_and_boot(args, head, target, W, feats, toks, attn)
        return td_lambda_loss(pred, boot, labels, trans, lam=args.td_lambda, gamma=args.gamma,
                              loss_name=args.loss, coh_weight=args.coh_weight)

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-2)
    total = max(1, args.epochs * len(tr)); warm = max(1, int(args.warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    best, bad, best_state, step = float("inf"), 0, None, 0
    for ep in range(args.epochs):
        head.train(); run, nb = 0.0, 0
        for feats, toks, attn, labels in tr:
            feats, toks, attn, labels = (feats.to(device), toks.to(device), attn.to(device), labels.to(device))
            opt.zero_grad()
            loss = batch_loss(feats, toks, attn, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % args.target_sync_every == 0:
                target.load_state_dict(head.state_dict())
            run += float(loss.detach()); nb += 1
        head.eval(); vt, vn = 0.0, 0
        with torch.no_grad():
            for feats, toks, attn, labels in va:
                feats, toks, attn, labels = (feats.to(device), toks.to(device), attn.to(device), labels.to(device))
                vt += float(batch_loss(feats, toks, attn, labels)); vn += 1
        vl = vt / max(vn, 1); is_best = vl < best - 1e-4
        if is_best:
            best, bad = vl, 0
            best_state = {k: t.detach().clone() for k, t in head.net.state_dict().items()}
        else:
            bad += 1
        print(f"epoch {ep+1}/{args.epochs} train={run/max(nb,1):.4f} val={vl:.4f}"
              + (" *best" if is_best else f" (no-improve {bad}/{args.patience})"), flush=True)
        if bad >= args.patience:
            print(f"early stop at epoch {ep+1}", flush=True); break
    if best_state is not None:
        head.net.load_state_dict(best_state)

    thr, cal = None, None
    if args.calibrate:
        alphas = [float(a) for a in args.alphas.split(",")]
        curve, n, nsafe = _calibrate(args, va_ds, head, W, alphas, device)
        thr = curve[alphas.index(0.05)] if 0.05 in alphas else curve[0]
        cal = {"method": "decode-matched conformal posterior_threshold", "alphas": alphas,
               "thresholds": [round(c, 6) for c in curve], "n": n, "n_safe": nsafe}
        print(f"[calibrate] c(alpha) = {' '.join(f'{c:.4f}' for c in curve)}", flush=True)
    meta = {"kind": args.kind, "arch": (args.arch if args.kind == "q" else "scalar"),
            "td_lambda": args.td_lambda, "gamma": args.gamma,
            "bootstrap": (args.bootstrap if args.kind == "q" else "state"),
            "loss": args.loss, "coh_weight": args.coh_weight, "val_loss": best}
    if cal:
        meta["calibration"] = cal
    save_probe_checkpoint(args.out, head, feature_spec=DEFAULT_SPEC, threshold=thr, meta=meta)
    print(f"[OK] {tag} -> {args.out} (val {best:.4f})", flush=True)


if __name__ == "__main__":
    main()
