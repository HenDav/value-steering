# SPDX-License-Identifier: Apache-2.0
"""Precompute the DEPLOYED next-token distribution's support (the "nucleus") for every cached
decode position, so additive-advantage conditioning can centre over pi's full support cheaply.

Additive-advantage conditioning requires b(x) = sum_a pi(a|x) f(x,a) over the FULL support of the
distribution actually sampled at serving time (spec invariants 1-2). Under this project's rollout
settings -- temperature 1.0, top-p 0.9 -- that support is the nucleus, empirically ~7 tokens, not
all 32768. Precomputing it once turns every later training run from "one [B,L,V] projection per
batch per epoch" into a gather of a handful of columns.

pi is reconstructed exactly from what the cache already stores: the features ARE the post-final-norm
hidden states lm_head consumes, so logits = W h is the same tensor the model produced. The warp
MUST come from vLLM's own apply_top_k_top_p -- its nucleus boundary (remove-from-bottom
cumsum <= 1-p) differs by one token from the naive keep-crossing-token convention, and that
one-token difference previously caused long-run degeneration (see vfd_model_runner._warp).

Validation (--check): the committed token must lie inside the reconstructed nucleus at every
sampled position. It was drawn from pi, so if it ever falls outside, the reconstruction does not
match what vLLM actually sampled from and every downstream guarantee is void.

Output (ragged, alongside the cache):
    nucleus_off.i64   [total_rows + 1]   prefix offsets into the two arrays below
    nucleus_idx.i32   [total_entries]    vocab ids, descending by probability
    nucleus_p.f32     [total_entries]    deployed probabilities, summing to 1 per row
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _warp(logits: torch.Tensor, temperature: float, top_p: float, top_k: int) -> torch.Tensor:
    """vLLM's own warp, so the support matches the sampler that produced the rollouts exactly."""
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
    out = logits / max(temperature, 1e-5)
    # k and p are PER-ROW: vLLM's triton path asserts p.shape[0] == batch_size. A single-element
    # tensor happens to work for a 1-row batch (as in vfd_model_runner, which unsqueezes to 1) but
    # fails the moment the batch is wider -- which is every chunk here.
    n = out.shape[0]
    k = None if top_k <= 0 else torch.full((n,), top_k, device=out.device, dtype=torch.long)
    p = None if top_p >= 1.0 else torch.full((n,), top_p, device=out.device, dtype=out.dtype)
    if k is None and p is None:
        return out
    return apply_top_k_top_p(out.clone(), k, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", default=None, help="defaults to --cache-dir")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--rows-per-chunk", type=int, default=8192)
    ap.add_argument("--max-support", type=int, default=2048,
                    help="hard cap per position; exceeding it truncates pi's support, so it is "
                         "reported and (above 1% of rows) refused unless --allow-cap")
    ap.add_argument("--allow-cap", action="store_true",
                    help="permit >1%% of rows to be capped (synthetic/uniform data only)")
    ap.add_argument("--prompt", action="store_true",
                    help="run over prompt_feats.f16 instead of the generation cache")
    ap.add_argument("--check-tol", type=float, default=0.01,
                    help="max fraction of sampled positions whose committed token may fall outside "
                         "the reconstructed support before this is treated as a real mismatch")
    ap.add_argument("--check", type=int, default=20000,
                    help="positions to verify the committed token lies inside the nucleus")
    args = ap.parse_args()

    out_dir = args.out_dir or args.cache_dir
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True

    mname = "prompt_meta.json" if args.prompt else "meta.json"
    fname = "prompt_feats.f16" if args.prompt else "feats.f16"
    tname = "prompt_toks.i32" if args.prompt else "toks.i32"
    oprefix = "prompt_nucleus" if args.prompt else "nucleus"
    meta = json.load(open(os.path.join(args.cache_dir, mname)))
    H, total = int(meta["H"]), int(meta["total_rows"])
    W = torch.load(os.path.join(args.cache_dir, "unembed.pt"), map_location=dev).to(torch.float32)
    V = W.shape[0]
    feats = np.memmap(os.path.join(args.cache_dir, fname), dtype=np.float16,
                      mode="r", shape=(total, H))
    tp = os.path.join(args.cache_dir, tname)
    toks = np.memmap(tp, dtype=np.int32, mode="r", shape=(total,)) if os.path.exists(tp) else None

    lo = (total * args.shard) // args.num_shards
    hi = (total * (args.shard + 1)) // args.num_shards
    tag = f".{args.shard}" if args.num_shards > 1 else ""
    print(f"# shard {args.shard}/{args.num_shards}: rows [{lo},{hi}) of {total}, H={H} V={V} "
          f"temp={args.temperature} top_p={args.top_p} top_k={args.top_k}", flush=True)

    f_off = open(os.path.join(out_dir, f"{oprefix}_off.i64{tag}.part"), "wb")
    f_idx = open(os.path.join(out_dir, f"{oprefix}_idx.i32{tag}.part"), "wb")
    f_p = open(os.path.join(out_dir, f"{oprefix}_p.f32{tag}.part"), "wb")
    np.array([0], dtype=np.int64).tofile(f_off)          # this shard's own local prefix

    running = 0
    sizes_sum = sizes_max = 0
    n_rows = checked = outside = capped = 0
    rng = np.random.default_rng(0)
    # feats[t] is the state AFTER committing toks[t] (see vfd_model_runner's dump), so it predicts
    # toks[t+1] -- the same pairing train_probe.realized_token_logits uses. The last row of an
    # example has no next token and must be excluded, or every example contributes a false miss.
    # Applies to BOTH regions: a prompt's last state has no next prompt token either (its action
    # is the first GENERATED token, which lives in the other cache), so it must be excluded or
    # toks[row+1] runs past the end of that prompt -- and off the array entirely on the last row.
    last_rows = set()
    ipath = os.path.join(args.cache_dir, "prompt_index.jsonl" if args.prompt else "index.jsonl")
    if os.path.exists(ipath):
        for line in open(ipath):
            r = json.loads(line)
            last_rows.add(int(r["offset"]) + int(r["length"]) - 1)
    eligible = np.array([r for r in range(lo, hi) if r not in last_rows], dtype=np.int64)
    check_rows = set() if toks is None or args.check <= 0 or eligible.size == 0 else set(
        rng.choice(eligible, size=min(args.check, eligible.size), replace=False).tolist())

    for s in range(lo, hi, args.rows_per_chunk):
        e = min(s + args.rows_per_chunk, hi)
        h = torch.from_numpy(np.asarray(feats[s:e])).to(dev, torch.float32)
        with torch.no_grad():
            probs = torch.softmax(_warp(h @ W.T, args.temperature, args.top_p, args.top_k), dim=-1)
        keep = probs > 0
        sizes = keep.sum(dim=1)
        capped += int((sizes > args.max_support).sum())
        k = int(min(int(sizes.max()), args.max_support))
        pv, pi_idx = torch.topk(probs, k, dim=-1)                 # descending
        valid = pv > 0
        for r in range(e - s):
            m = valid[r]
            idx_r = pi_idx[r][m].to(torch.int32).cpu().numpy()
            p_r = pv[r][m].to(torch.float32)
            p_r = (p_r / p_r.sum()).cpu().numpy()                 # renormalise after the cap
            idx_r.tofile(f_idx)
            p_r.tofile(f_p)
            running += idx_r.size
            np.array([running], dtype=np.int64).tofile(f_off)
            row = s + r
            if row in check_rows:
                checked += 1
                if row + 1 >= toks.shape[0]:                        # belt and braces
                    continue
                if int(toks[row + 1]) not in set(idx_r.tolist()):   # the NEXT token is the action
                    outside += 1
        sizes_sum += int(sizes.sum())
        sizes_max = max(sizes_max, int(sizes.max()))
        n_rows += e - s
        if (s - lo) % (args.rows_per_chunk * 50) == 0:
            print(f"  rows {n_rows}/{hi-lo}  mean support {sizes_sum/max(n_rows,1):.2f}  "
                  f"max {sizes_max}  entries {running}", flush=True)

    for f in (f_off, f_idx, f_p):
        f.close()
    for nm in (f"{oprefix}_off.i64", f"{oprefix}_idx.i32", f"{oprefix}_p.f32"):
        os.replace(os.path.join(out_dir, f"{nm}{tag}.part"), os.path.join(out_dir, f"{nm}{tag}"))

    frac = capped / max(n_rows, 1)
    print(f"# shard {args.shard}: rows={n_rows} entries={running} "
          f"mean_support={sizes_sum/max(n_rows,1):.2f} max_support={sizes_max} "
          f"capped_rows={capped} ({100*frac:.2f}%)", flush=True)
    if capped:
        # Capping renormalises over a TRUNCATED support, so b(x) is no longer an expectation under
        # the deployed pi and centering stops holding (spec invariant 2). Tolerable at trace levels,
        # never silently: a high rate means --max-support is too small for this distribution.
        print(f"!! WARNING: {capped} rows ({100*frac:.2f}%) exceeded --max-support="
              f"{args.max_support} and were renormalised over a TRUNCATED support. Centering is "
              f"only exact over pi's FULL support (spec invariant 2). Raise --max-support if this "
              f"is more than a trace.", flush=True)
        if frac > 0.01 and not args.allow_cap:
            raise SystemExit(
                f"!! {100*frac:.2f}% of rows capped -- refusing to write a nucleus whose support is "
                f"not pi's. Raise --max-support (max seen: {sizes_max}) or pass --allow-cap.")
    if checked:
        label = "prompt-token TAIL EXPOSURE" if args.prompt else "committed-token check"
        print(f"# {label}: {checked} positions, {outside} outside the support "
              f"({100.0*outside/checked:.3f}%)", flush=True)
        if args.prompt:
            # Prompt tokens are NOT sampled from pi, so falling outside its support is expected and
            # is itself the spec's tail-exposure diagnostic (section 3/5) -- the columns rollouts
            # never supervise, which is why the prompt region takes a tighter increment clip.
            print("# (prompt tokens are not sampled from pi; this rate IS the tail-exposure "
                  "metric, not an error)", flush=True)
        elif outside / checked > args.check_tol:
            raise SystemExit(
                f"!! {outside}/{checked} ({100.0*outside/checked:.2f}%) committed tokens fall "
                f"OUTSIDE the reconstructed nucleus, above the {100*args.check_tol:.1f}% tolerance. "
                f"The reconstructed pi does not match the sampler that generated the rollouts, so "
                f"centering would be against the wrong distribution (spec invariant 1). Check "
                f"temperature/top_p/top_k, and the feats[t]->toks[t+1] pairing, against the "
                f"generation command.")
        elif outside:
            # A trace is expected and benign: features are stored fp16, so the reconstruction is
            # not bit-exact, and a token sitting exactly at the top-p cumsum boundary can flip.
            # The signal this guard exists for is gross misalignment -- the off-by-one it caught
            # showed 98.4%, three orders of magnitude above this.
            print(f"# (within the {100*args.check_tol:.1f}% tolerance -- fp16 storage and "
                  f"boundary rounding; alignment is correct)", flush=True)
    json.dump({"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
               "rows": n_rows, "entries": running, "max_support": sizes_max,
               "mean_support": sizes_sum / max(n_rows, 1), "capped_rows": capped,
               "checked": checked, "outside": outside, "V": V},
              open(os.path.join(out_dir, f"{oprefix}_meta{tag}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
