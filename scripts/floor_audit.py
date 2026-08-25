# SPDX-License-Identifier: Apache-2.0
"""Item 0: floor / warp / mask semantics audit, and the replay identity that validates it.

Three nucleus implementations exist in this tree and they do NOT agree at the boundary:

  1. steering_ops.warp_logits          cdf = cumsum(softmax(sorted)); cut = cdf > p; cut shifted
                                       right by one  -> KEEPS the token that crosses p.
  2. vllm apply_top_k_top_p            vLLM's own convention (printed by the sbatch above); the
                                       proposal path calls THIS, not warp_logits, and
                                       vfd_model_runner._warp says why: warp_logits is BROADER,
                                       and the extra off-nucleus tokens caused long-run degeneration.
  3. (cumsum(srt) - srt) < p           the EXCLUSIVE-cumsum form used by the nesting audit and by
                                       every pi_collect replay in the certification scripts.

Whether (3) equals (2) decides whether every certified quantity was computed under the collection
law or under a near-miss of it. That is not arguable from the source: it is checked here against the
cached logits by recomputing the realized token's probability and comparing to the direct value.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from value_steer.steering_ops import warp_logits                          # noqa: E402


def nucleus_exclusive(q, p):
    """(3): keep while the EXCLUSIVE cumulative mass is < p. Used by every replay in this repo."""
    srt, order = torch.sort(q, dim=-1, descending=True)
    keep = (torch.cumsum(srt, dim=-1) - srt) < p
    return torch.zeros_like(q, dtype=torch.bool).scatter_(1, order, keep)


def nucleus_vllm(logits, p, force="auto"):
    """(2): vLLM's own. NOTE the dispatch: apply_top_k_top_p routes to a TRITON kernel when
    logits.shape[0] >= 8 and to a pytorch implementation below that. vfd_model_runner._warp calls it
    with out.unsqueeze(0), i.e. batch 1, so COLLECTION always took the pytorch path. Both are
    evaluated here because a boundary difference between them would silently split the two."""
    from vllm.v1.sample.ops.topk_topp_sampler import (apply_top_k_top_p,
                                                      apply_top_k_top_p_pytorch)
    pt = torch.full((logits.shape[0],), p, device=logits.device, dtype=logits.dtype)
    if force == "pytorch":
        return torch.isfinite(apply_top_k_top_p_pytorch(logits.clone(), None, pt))
    return torch.isfinite(apply_top_k_top_p(logits.clone(), None, pt))


def nucleus_warp_logits(logits, p):
    """(1): steering_ops.warp_logits, the repo's own helper."""
    return torch.isfinite(warp_logits(logits, temperature=1.0, top_p=p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False

    with open(os.path.join(args.cache_dir, "meta.json")) as f:
        meta = json.load(f)
    H, total = int(meta["H"]), int(meta["total_rows"])
    idx = [json.loads(l) for l in open(os.path.join(args.cache_dir, "index.jsonl"))]
    idx = [r for r in idx if r["split"] == "train"]
    feats = np.memmap(os.path.join(args.cache_dir, "feats.f16"), dtype=np.float16, mode="r",
                      shape=(total, H))
    toks = np.memmap(os.path.join(args.cache_dir, "toks.i32"), dtype=np.int32, mode="r",
                     shape=(total,))
    W = torch.load(os.path.join(args.cache_dir, "unembed.pt"), map_location=dev).float()

    rows, acts = [], []
    for r in idx:
        off, ln = int(r["offset"]), int(r["length"])
        if ln < 2:
            continue
        k = min(ln - 1, max(1, args.n // 200))
        rows.append(np.arange(off, off + k))
        acts.append(np.asarray(toks[off + 1: off + 1 + k], dtype=np.int64))
        if sum(len(x) for x in rows) >= args.n:
            break
    rows, acts = np.concatenate(rows)[:args.n], np.concatenate(acts)[:args.n]
    h = torch.from_numpy(np.array(feats[rows])).to(dev).float()
    a = torch.from_numpy(acts).to(dev)
    lg = h @ W.T
    print(f"[replay] {h.shape[0]} cached collection rows, V={lg.shape[1]}", flush=True)

    # ---- the collection pipeline, in the runner's order --------------------- #
    # decode_extract/vfd_model_runner: mask base_p < floor on the RAW logits (row-guarded), THEN warp.
    base_p = torch.softmax(lg, dim=-1)
    below = base_p < args.floor
    below &= ~below.all(dim=1, keepdim=True)
    floored = lg.masked_fill(below, float("-inf"))

    sets = {}
    sets["vllm pytorch (COLLECTION path)"] = nucleus_vllm(floored, args.top_p, "pytorch")
    sets["vllm dispatch (triton if B>=8)"] = nucleus_vllm(floored, args.top_p)
    sets["warp_logits"] = nucleus_warp_logits(floored, args.top_p)
    q = torch.softmax(floored, dim=-1)
    sets["exclusive-cumsum (replays)"] = nucleus_exclusive(q, args.top_p)

    # Direct head-to-head on the REAL floored logits, with every input freshly cloned. The first
    # run of this audit reported a 23% triton/pytorch divergence here while controlled probes across
    # V, batch size and -inf handling all showed 0 rows differing -- so one of the two is a harness
    # artifact, and which one decides whether deployment sampled from a narrower law than collection.
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch as _pt_impl
    from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton as _tr_impl
    _pv = torch.full((floored.shape[0],), args.top_p, device=floored.device, dtype=floored.dtype)
    _a = torch.isfinite(_pt_impl(floored.clone(), None, _pv.clone()))
    _b = torch.isfinite(_tr_impl(floored.clone(), None, _pv.clone()))
    _d = (_a != _b).any(dim=1)
    print(f"[head-to-head on real logits] rows differing {int(_d.sum())}/{_a.shape[0]} "
          f"({100*float(_d.float().mean()):.3f}%)  |supp| pytorch {float(_a.sum(1).float().mean()):.4f} "
          f"triton {float(_b.sum(1).float().mean()):.4f}", flush=True)
    if int(_d.sum()):
        r = int(_d.nonzero()[0])
        pr = torch.softmax(floored[r], -1)
        top = torch.topk(pr, 5)
        print(f"  first diverging row {r}: top-5 p = {[round(float(x),5) for x in top.values]}; "
              f"pytorch keeps {int(_a[r].sum())}, triton keeps {int(_b[r].sum())}", flush=True)

    ref = sets["vllm pytorch (COLLECTION path)"]
    print("\n  nucleus implementation            |support| mean   rows differing from vLLM   "
          "extra toks   missing toks", flush=True)
    out = {}
    for k, v in sets.items():
        diff = (v != ref).any(dim=1)
        extra = int((v & ~ref).sum())
        miss = int((~v & ref).sum())
        out[k] = {"support_mean": float(v.sum(1).float().mean()),
                  "rows_differing": int(diff.sum()), "rows": int(v.shape[0]),
                  "extra_tokens": extra, "missing_tokens": miss}
        print(f"  {k:34s} {out[k]['support_mean']:8.4f}      {int(diff.sum()):8d} "
              f"({100*float(diff.float().mean()):.3f}%)   {extra:8d}   {miss:8d}", flush=True)

    # ---- replay identity: the realized token's probability ------------------ #
    print("\n[replay identity] pi_collect(realized action), each implementation vs vLLM-pytorch", flush=True)
    probs = {}
    for k, v in sets.items():
        qq = q * v
        qq = qq / qq.sum(1, keepdim=True).clamp_min(1e-30)
        probs[k] = qq.gather(1, a.view(-1, 1)).squeeze(1)
    for k, p_ in probs.items():
        d = (p_ - probs["vllm pytorch (COLLECTION path)"]).abs()
        out[k]["max_abs_dev_vs_vllm_pytorch"] = float(d.max())
        out[k]["mean_abs_dev_vs_vllm_pytorch"] = float(d.mean())
        out[k]["rows_dev_gt_1e-6"] = int((d > 1e-6).sum())
        print(f"  {k:34s} max|dev|={float(d.max()):.6e}  mean={float(d.mean()):.3e}  "
              f"rows>1e-6: {int((d > 1e-6).sum())}", flush=True)
    zero = {k: int((p_ == 0).sum()) for k, p_ in probs.items()}
    print(f"\n[replay identity] realized action assigned ZERO mass (out of support): {zero}",
          flush=True)
    print("  direction: a replay that DROPS the realized token understates the collection support, "
          "which makes every certified set smaller than the truth -- unsound for coverage claims.",
          flush=True)
    print("\n[dispatch probe] triton vs pytorch nucleus, is the divergence -inf-specific?",
          flush=True)
    dp = divergence_probe()

    with open(args.out, "w") as f:
        json.dump({"n": int(h.shape[0]), "floor": args.floor, "top_p": args.top_p,
                   "impls": out, "realized_zero_mass": zero,
                   "dispatch_probe": dp}, f, indent=2, default=float)
    print(f"\n[done] {args.out}", flush=True)


def divergence_probe():
    """Is the triton/pytorch nucleus divergence caused by -inf inputs (the floor mask) or is it a
    general boundary difference? Decides whether UNFLOORED arms (base, no-floor VFD) were affected
    too, or only floored ones."""
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
    from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton
    torch.manual_seed(0)
    dev = "cuda"
    out = {}
    # Real conditions first: V=32768 and a PEAKED law whose floored support is ~1.7, which is where
    # the real-data comparison diverged on 23% of rows. The synthetic V=200 cases below did not
    # reproduce that, so the trigger is one of (large V, near-degenerate support, batch size).
    for V in (200, 4096, 32768):
        for B in (4, 16, 4096):
            lg = torch.randn(B, V, device=dev) * 8          # peaked: support collapses toward 1
            pt = torch.full((B,), 0.9, device=dev, dtype=lg.dtype)
            a = torch.isfinite(apply_top_k_top_p_pytorch(lg.clone(), None, pt.clone()))
            b = torch.isfinite(apply_top_k_top_p_triton(lg.clone(), None, pt.clone()))
            d = int((a != b).any(1).sum())
            out[f"peaked V={V} B={B}"] = {"rows_differ": d, "rows": B,
                                          "pytorch_support": float(a.sum(1).float().mean()),
                                          "triton_support": float(b.sum(1).float().mean())}
            print(f"  peaked V={V:6d} B={B:5d}  rows differing {d:5d}/{B}"
                  f"  |supp| pytorch {float(a.sum(1).float().mean()):7.3f} "
                  f"triton {float(b.sum(1).float().mean()):7.3f}", flush=True)
    for name, mk in (("clean logits (no -inf)", lambda: torch.randn(4096, 200, device=dev) * 3),
                     ("with -inf mask", lambda: torch.randn(4096, 200, device=dev).mul(3)
                      .masked_fill(torch.rand(4096, 200, device=dev) < 0.9, float("-inf")))):
        lg = mk()
        for p in (0.9, 0.5, 0.99):
            pt = torch.full((lg.shape[0],), p, device=dev, dtype=lg.dtype)
            a = torch.isfinite(apply_top_k_top_p_pytorch(lg.clone(), None, pt.clone()))
            b = torch.isfinite(apply_top_k_top_p_triton(lg.clone(), None, pt.clone()))
            d = (a != b).any(1)
            out[f"{name} p={p}"] = {"rows_differ": int(d.sum()), "rows": int(lg.shape[0]),
                                    "pytorch_support": float(a.sum(1).float().mean()),
                                    "triton_support": float(b.sum(1).float().mean())}
            print(f"  {name:24s} p={p:<5} rows differing {int(d.sum()):5d}/{lg.shape[0]}"
                  f"  |supp| pytorch {float(a.sum(1).float().mean()):7.3f} "
                  f"triton {float(b.sum(1).float().mean()):7.3f}", flush=True)
    return out

if __name__ == "__main__":
    main()
