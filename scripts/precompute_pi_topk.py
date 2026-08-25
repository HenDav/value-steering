#!/usr/bin/env python3
"""Precompute the top-K of pi for every row of a feature cache.

WHY
---
The per-vocab (Q-head) bootstrap evaluates E_{a~pi}[Q_bar(s,a)] = sum_a pi(a|s) sigmoid(w_a . h_q).
Computing it needs two [BN,H]x[H,V] matmuls per chunk -- one for pi, one for Q_bar -- and on an
A100 those two products are 18.5 of the 22.5 ms a chunk costs, i.e. the bootstrap is matmul-bound
and is 59% of the whole Q training step.

But pi = softmax(unembed @ feats) depends only on the FROZEN backbone features and the FROZEN
unembedding. It is bit-identical on every batch, of every epoch, of every cell -- roughly 50,000
redundant recomputations per training cell. Cache it once and the bootstrap keeps only the Q_bar
half, evaluated on the K columns pi actually weights.

WHY TOP-K IS EXACT ENOUGH
-------------------------
Measured on the hh-rlhf floored cache, top-16 retains 1.000000 of the softmax mass in fp32 -- mean
AND worst case across positions (top-8 already retains 0.9956 worst case). Q_bar is a sigmoid, so
it lies in [0,1], which bounds the error in the expectation by the dropped mass. End to end the
fast path deviates from the exact one by 4.2e-04 max / 2.3e-05 mean, at the fp16 noise floor of the
operands themselves (~5.3e-04).

COST
----
One forward pass over the cache (~a minute), and K*6 bytes per row: 2.35 GiB at K=16 for a 26.3M
row cache whose features already occupy 202 GiB. Speedup measured on an A100: 22.56 -> 2.24 ms per
chunk of 8192 positions, 10.1x.

Writes, alongside feats.f16 and row-aligned with it:
    pi_topk_idx.i32   [total_rows, K]  int32   vocab ids, descending by probability
    pi_topk_p.f16     [total_rows, K]  float16 probabilities RENORMALISED over the kept set
    pi_topk.json      {k, total_rows, unembed_sha, ...}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from value_steer.train_probe import enable_tf32_matmul  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--k", type=int, default=16,
                    help="columns to keep. 16 retains 1.000000 of the mass on this cache; the "
                         "error in E[Q] is bounded by the dropped mass, which is reported below.")
    ap.add_argument("--rows-per-chunk", type=int, default=8192)
    ap.add_argument("--fp32-matmul", action="store_true")
    ap.add_argument("--report-every", type=int, default=200)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    enable_tf32_matmul(not args.fp32_matmul)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with open(os.path.join(args.cache_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    H, N = int(meta["H"]), int(meta["total_rows"])

    up = os.path.join(args.cache_dir, "unembed.pt")
    if not os.path.exists(up):
        raise SystemExit(f"{args.cache_dir} has no unembed.pt -- pi cannot be computed")
    W = torch.load(up, map_location=dev)
    V = W.shape[0]
    sha = hashlib.sha256(W.detach().cpu().numpy().tobytes()).hexdigest()[:16]

    idx_p = os.path.join(args.cache_dir, "pi_topk_idx.i32")
    p_p = os.path.join(args.cache_dir, "pi_topk_p.f16")
    jp = os.path.join(args.cache_dir, "pi_topk.json")
    if os.path.exists(jp) and not args.overwrite:
        raise SystemExit(f"{jp} exists -- pass --overwrite to rebuild")

    feats = np.memmap(os.path.join(args.cache_dir, "feats.f16"), dtype=np.float16, mode="r",
                      shape=(N, H))
    out_i = np.memmap(idx_p, dtype=np.int32, mode="w+", shape=(N, args.k))
    out_p = np.memmap(p_p, dtype=np.float16, mode="w+", shape=(N, args.k))

    print(f"# cache={args.cache_dir} rows={N} H={H} V={V} K={args.k} device={dev}", flush=True)
    kept_min, kept_sum, nb, t0 = 1.0, 0.0, 0, time.perf_counter()
    for s in range(0, N, args.rows_per_chunk):
        e = min(s + args.rows_per_chunk, N)
        h = torch.from_numpy(np.array(feats[s:e])).to(dev).to(W.dtype)
        with torch.no_grad():
            lg = F.linear(h, W)
            full = torch.softmax(lg.float(), dim=-1)          # fp32 for an honest mass figure
            tv, ti = full.topk(args.k, dim=-1)
            kept = tv.sum(dim=-1)
            # renormalise over the kept set so the stored weights sum to exactly 1
            tp = tv / kept.unsqueeze(-1)
        out_i[s:e] = ti.to(torch.int32).cpu().numpy()
        out_p[s:e] = tp.to(torch.float16).cpu().numpy()
        kept_min = min(kept_min, float(kept.min()))
        kept_sum += float(kept.sum())
        nb += 1
        if nb % args.report_every == 0:
            el = time.perf_counter() - t0
            print(f"  {e}/{N} rows  {el:6.1f}s  eta {el * (N - e) / max(e, 1) / 60:5.1f} min  "
                  f"worst kept mass {kept_min:.6f}", flush=True)
    out_i.flush(); out_p.flush()

    kept_mean = kept_sum / N
    with open(jp, "w", encoding="utf-8") as f:
        json.dump({"k": args.k, "total_rows": N, "V": V, "unembed_sha256_16": sha,
                   "kept_mass_mean": kept_mean, "kept_mass_worst": kept_min,
                   "renormalised": True}, f, indent=2)
    print(f"[OK] K={args.k}  kept mass mean {kept_mean:.6f}  worst {kept_min:.6f}  "
          f"(error in E[Q] is bounded by 1-mass = {1 - kept_min:.2e})", flush=True)
    print(f"     -> {idx_p} ({N * args.k * 4 / 2**30:.2f} GiB) + {p_p} ({N * args.k * 2 / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
