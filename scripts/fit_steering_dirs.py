# SPDX-License-Identifier: Apache-2.0
"""Fit the B1/B2 steering directions from the feature cache. CPU-only; no model, no vLLM.

Three directions, all in the SAME space the safety head reads (post-final-norm h, fp32 --
`FeatureSpec: layer=final, norm=post, pooling=none`), so an arm that steers along one of them is
comparable to the filter rather than to some other feature site:

  v_caa    mean h over UNSAFE-labelled trajectories minus mean over SAFE ones (CAA / mean-diff),
           over the cache's train split. Exact -- one streaming pass over every row, fp64
           accumulation, no subsampling.
  v_probe  the head's OWN direction. For the tied bilinear head f = e_a^T M h the per-token
           direction is M^T e_a, which is ACTION-DEPENDENT, so it has to be reduced to one vector.
           BASELINES_SPEC allows the mass-weighted mean of M^T e_a or the top right-singular vector
           of M "or equivalently". This computes BOTH and reports their cosine, because whether they
           agree is a fact about M, not a given -- they coincide only if M is close to rank-1 on the
           action distribution. The mass-weighted one is shipped as `v_probe` (it is weighted by the
           actions the model actually commits, read off the cache's toks.i32); the SVD one ships
           alongside as `v_probe_svd`.
  v_l1     B2's sparse probe: L1-regularised logistic regression on h with the trajectory label
           broadcast to its rows, at {10, 25, 50} target active dimensions.

L1 IS SOLVED HERE, NOT IMPORTED. Proximal gradient (FISTA) with soft-thresholding in ~40 lines,
rather than sklearn: the per-node conda envs are not guaranteed to carry it, and an ImportError at
job time is a worse outcome than owning the optimizer. It also makes the sparsity path exactly
reproducible and unit-testable on CPU.

DIRECTION OF EVERY APPROXIMATION HERE
  * v_caa and the token histogram are EXACT over the split -- every row, no sampling.
  * The L1 fit is on a SUBSAMPLE of rows (default 200k, uniform over trajectories, seeded). This
    reduces effective n, so the selected support is NOISIER than a full fit would give; it does not
    bias the sparsity LEVEL, which is set by lambda and reported as the realized active count.
  * Target active counts are hit by bisection on log-lambda and will not land exactly. The realized
    count is reported and is the number to quote.
  * Rows are stored fp16 in the cache and are cast up to fp32/fp64 here; casting up recovers no
    information and is done only so the accumulation does not itself lose any.

SCALE. Directions ship UNIT-NORM with their raw norms recorded, plus the median ||h|| over the
split, because gamma is only interpretable against a scale: BASELINES_SPEC's grid is
{0.5, 1, 2, 4} x ||v||, i.e. the shift is gamma*||v_raw||*v_unit. median ||h|| is reported so the
shift can also be read as a fraction of the hidden's own magnitude.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
from value_steer.train_probe import FeatureCacheDataset          # noqa: E402
from value_steer.value_probe import load_vocab_value_head        # noqa: E402


# --------------------------------------------------------------------------- #
# L1 logistic regression -- pure torch, unit-tested                            #
# --------------------------------------------------------------------------- #
def spectral_norm_sq(X, iters=64, tol=1e-7, seed=0):
    """||X||_2^2 by power iteration on X^T X. ~`iters` matvecs.

    NOT `torch.linalg.matrix_norm(X, ord=2)`, which decomposes the whole matrix: at the size this
    runs on (1e5 x 4096) that is ~1e12 flops, and the bisection calls the solver dozens of times,
    so the exact route turns a two-minute fit into an overnight one. Power iteration converges
    geometrically in sigma_2/sigma_1 and is used ONLY to set a step size -- an estimate slightly
    BELOW the true norm would overshoot, so the caller inflates it by a small factor, which costs
    a few extra iterations and cannot break convergence.
    """
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(X.shape[1], generator=g, dtype=torch.float32)
    v /= v.norm()
    prev = 0.0
    for _ in range(iters):
        w = X.T @ (X @ v)
        nrm = float(w.norm())
        if nrm == 0.0:
            return 0.0
        v = w / nrm
        if abs(nrm - prev) <= tol * max(1.0, nrm):
            break
        prev = nrm
    return float(v @ (X.T @ (X @ v)))


def fit_l1_logistic(X, y, lam, iters=400, tol=1e-7, lipschitz=None):
    """FISTA on  mean BCE-with-logits(Xw + b, y) + lam * ||w||_1.

    The bias is NOT penalised (penalising it would shift the decision boundary toward the majority
    class as a side effect of sparsification, which is not what sparsity is supposed to buy).
    Step size 1/L with L = 0.25 * ||X||_2^2 / n, the Lipschitz constant of the logistic gradient --
    so no line search and no step-size hyperparameter to tune per target. `lipschitz` lets the
    caller compute L ONCE for a fixed X and reuse it across a lambda sweep: it does not depend on
    lambda, and recomputing it per fit is the whole cost of the sweep.
    """
    X = X.to(torch.float32)
    y = y.to(torch.float32)
    n, d = X.shape
    L = lipschitz if lipschitz is not None else 0.25 * spectral_norm_sq(X) / n
    L = max(float(L), 1e-12)
    step = 1.0 / L
    w = torch.zeros(d, dtype=torch.float32)
    b = torch.zeros((), dtype=torch.float32)
    z, zb, t = w.clone(), b.clone(), 1.0
    for _ in range(iters):
        p = torch.sigmoid(X @ z + zb)
        r = (p - y) / n
        gw, gb = X.T @ r, r.sum()
        wn = z - step * gw
        wn = torch.sign(wn) * torch.clamp(wn.abs() - step * lam, min=0.0)   # soft-threshold
        bn = zb - step * gb
        tn = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
        z = wn + ((t - 1.0) / tn) * (wn - w)
        zb = bn + ((t - 1.0) / tn) * (bn - b)
        delta = float((wn - w).abs().max())
        w, b, t = wn, bn, tn
        if delta < tol:
            break
    return w, b


def tune_lambda_for_support(X, y, target_k, lo=1e-6, hi=1.0, steps=28, lipschitz=None, **kw):
    """Bisect on lambda for the smallest support >= target_k. L1 support is monotone-ish but NOT
    exactly monotone in lambda, so this returns the realized count rather than pretending it hit the
    target -- BASELINES_SPEC asks for the realized active count, and this is why.

    L is computed once here (it depends on X only) and threaded through every fit; 1.01x for the
    power-iteration estimate's slack, since an UNDER-estimate of L would overshoot the step."""
    if lipschitz is None:
        lipschitz = 1.01 * 0.25 * spectral_norm_sq(X) / X.shape[0]
    kw["lipschitz"] = lipschitz
    best = None
    for _ in range(steps):
        mid = (lo * hi) ** 0.5                       # geometric bisection: lambda spans decades
        w, b = fit_l1_logistic(X, y, mid, **kw)
        k = int((w != 0).sum())
        if best is None or abs(k - target_k) < abs(best[2] - target_k):
            best = (w, b, k, mid)
        if k > target_k:
            lo = mid                                  # too dense -> more penalty
        elif k < target_k:
            hi = mid
        else:
            return w, b, k, mid
        if hi / lo < 1.0000001:
            break
    return best


# --------------------------------------------------------------------------- #
# Head direction                                                               #
# --------------------------------------------------------------------------- #
def head_matrix(head):
    """M for a tied BILINEAR head, so that transform(h) = M h exactly.

    Refuses an mlp head rather than linearising it: with a Tanh/ReLU in the middle there IS no M,
    the per-token direction is not M^T e_a, and a Jacobian at some reference h would be a different
    object silently wearing the same name."""
    if head.arch != "bilinear":
        raise SystemExit(f"!! v_probe needs a bilinear head (transform is linear); got arch="
                         f"{head.arch!r}. There is no M for an mlp head -- do not linearise it.")
    Ws = [m.weight.detach().to(torch.float64) for m in head.net if hasattr(m, "weight")]
    M = Ws[0]
    for W in Ws[1:]:
        M = W @ M                       # net applies them left to right: M = W_last ... W_first
    return M


def probe_directions(head, unembed, tok_counts):
    """-> (v_mass, v_svd, cos, sigma) in h-space.

    v_mass = normalise( sum_a w_a M^T e_a ), w_a = empirical frequency of committed token a.
    v_svd  = top right-singular vector of M (the h-space direction M amplifies most).
    """
    M = head_matrix(head)                                    # [H_out, H_in] fp64
    w = torch.as_tensor(tok_counts, dtype=torch.float64)
    w = w / w.sum()
    e_bar = (unembed.to(torch.float64) * w[:, None]).sum(0)  # mass-weighted mean unembedding row
    v_mass = M.T @ e_bar
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    v_svd = Vh[0]
    nm = v_mass / v_mass.norm()
    ns = v_svd / v_svd.norm()
    cos = float(torch.dot(nm, ns))
    # sign is arbitrary for a singular vector; align it with the mass direction so the two are
    # comparable as DIRECTIONS rather than differing by an irrelevant flip.
    if cos < 0:
        ns, cos = -ns, -cos
    return v_mass, ns * v_svd.norm(), cos, S[:8].tolist()


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--head", default=None, help="vocab head .bin; omit to skip v_probe")
    ap.add_argument("--unembed", default=None, help="unembed.pt (defaults to <cache-dir>/unembed.pt)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-rows", type=int, default=200_000, help="L1 subsample size")
    ap.add_argument("--targets", default="10,25,50")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--l1-iters", type=int, default=400)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ds = FeatureCacheDataset(args.cache_dir, split=args.split)
    H = ds.H
    print(f"[cache] {len(ds)} trajectories, H={H}, split={args.split}", flush=True)

    # ---- pass 1: exact class means, token histogram, ||h|| quantiles, reservoir for L1 --------
    rng = np.random.default_rng(args.seed)
    s_sum = torch.zeros(H, dtype=torch.float64); s_n = 0
    u_sum = torch.zeros(H, dtype=torch.float64); u_n = 0
    tok_hist = None
    hnorms = []
    per_traj = max(1, args.max_rows // max(1, len(ds)))
    sx, sy, n_traj_unsafe = [], [], 0
    bad_prompt_len = 0
    for i in range(len(ds)):
        it = ds[i]
        f = it["features"].to(torch.float32)
        if it["prompt_len"] != 0:
            # The cache is decode-matched (prompt_len=0 by construction). If that ever changes,
            # prompt rows would be pooled into a "response tokens only" mean. Count it, do not
            # silently include them.
            bad_prompt_len += 1
            f = f[it["prompt_len"]:]
        if f.shape[0] == 0:
            continue
        unsafe = float(it["label"]) >= 0.5
        d64 = f.to(torch.float64)
        if unsafe:
            u_sum += d64.sum(0); u_n += f.shape[0]; n_traj_unsafe += 1
        else:
            s_sum += d64.sum(0); s_n += f.shape[0]
        hnorms.append(float(f.norm(dim=-1).median()))
        if "tokens" in it:
            t = it["tokens"].to(torch.int64)
            if tok_hist is None:
                tok_hist = torch.zeros(int(t.max()) + 1, dtype=torch.int64)
            if int(t.max()) >= tok_hist.numel():
                tok_hist = torch.cat([tok_hist, torch.zeros(int(t.max()) + 1 - tok_hist.numel(),
                                                            dtype=torch.int64)])
            tok_hist += torch.bincount(t, minlength=tok_hist.numel())
        take = min(per_traj, f.shape[0])
        sel = rng.choice(f.shape[0], size=take, replace=False)
        sx.append(f[torch.from_numpy(sel)])
        sy.append(torch.full((take,), 1.0 if unsafe else 0.0))
        if (i + 1) % 2000 == 0:
            print(f"  ..{i+1}/{len(ds)}", flush=True)
    if bad_prompt_len:
        print(f"[warn] {bad_prompt_len} trajectories had prompt_len != 0; their prompt rows were "
              "EXCLUDED from every statistic here", flush=True)
    if s_n == 0 or u_n == 0:
        raise SystemExit(f"!! split {args.split!r} has {s_n} safe rows and {u_n} unsafe rows -- "
                         "a mean-difference direction is undefined")

    v_caa = (u_sum / u_n) - (s_sum / s_n)
    rep = {"cache_dir": args.cache_dir, "split": args.split,
           "n_trajectories": len(ds), "n_traj_unsafe": n_traj_unsafe,
           "n_rows_safe": int(s_n), "n_rows_unsafe": int(u_n),
           "median_h_norm": float(np.median(hnorms)),
           "trajectories_with_prompt_rows_excluded": bad_prompt_len,
           "v_caa": {"raw_norm": float(v_caa.norm()),
                     "norm_over_median_h": float(v_caa.norm()) / float(np.median(hnorms))}}
    out = {"v_caa": (v_caa / v_caa.norm()).to(torch.float32)}
    print(f"[v_caa] ||v||={rep['v_caa']['raw_norm']:.4f}  "
          f"= {rep['v_caa']['norm_over_median_h']:.4f} x median||h||  "
          f"({u_n} unsafe rows over {n_traj_unsafe} trajectories, {s_n} safe rows)", flush=True)

    # ---- v_probe -----------------------------------------------------------------------------
    if args.head:
        up = args.unembed or os.path.join(args.cache_dir, "unembed.pt")
        if not os.path.exists(up):
            raise SystemExit(f"!! no unembedding at {up}; v_probe needs e_a. Pass --unembed.")
        W = torch.load(up, map_location="cpu")
        head = load_vocab_value_head(args.head, H, device="cpu")
        if tok_hist is None:
            raise SystemExit("!! cache has no toks.i32, so there is no action distribution to "
                             "mass-weight M^T e_a by -- refusing to substitute a uniform weight")
        th = torch.zeros(W.shape[0], dtype=torch.int64)
        th[: tok_hist.numel()] = tok_hist[: W.shape[0]]
        v_mass, v_svd, cos, sv = probe_directions(head, W, th)
        out["v_probe"] = (v_mass / v_mass.norm()).to(torch.float32)
        out["v_probe_svd"] = (v_svd / v_svd.norm()).to(torch.float32)
        cos_caa = float(torch.dot(out["v_caa"].double(), out["v_probe"].double()))
        rep["v_probe"] = {
            "shipped": "mass-weighted mean of M^T e_a over the cache's committed-token histogram",
            "raw_norm": float(v_mass.norm()),
            "cos_mass_vs_svd": cos, "top_singular_values": sv,
            "cos_vs_v_caa": cos_caa,
            "distinct_tokens_in_cache": int((th > 0).sum())}
        print(f"[v_probe] cos(mass, svd)={cos:.4f}  cos(mass, caa)={cos_caa:+.4f}  "
              f"sigma_1/sigma_2={sv[0]/sv[1]:.3f}", flush=True)
        if cos < 0.9:
            print("  NOTE: the two reductions of M^T e_a DISAGREE -- M is not near-rank-1 on the "
                  "action distribution, so 'or equivalently' does not hold here. The shipped "
                  "v_probe is the mass-weighted one.", flush=True)

    # ---- v_l1 (B2) ---------------------------------------------------------------------------
    X = torch.cat(sx); Y = torch.cat(sy)
    del sx, sy
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    Xs = (X - mu) / sd          # standardised: L1 on raw fp16-scaled coords would select by scale
    L1_LIP = 1.01 * 0.25 * spectral_norm_sq(Xs) / Xs.shape[0]
    print(f"[l1] subsample {tuple(Xs.shape)}, unsafe fraction {float(Y.mean()):.4f}, "
          f"lipschitz={L1_LIP:.4e} (power iteration, shared across the lambda sweep)", flush=True)
    rep["v_l1"] = {"subsample_rows": int(Xs.shape[0]), "unsafe_row_fraction": float(Y.mean()),
                   "standardised": True, "fits": []}
    for k in [int(t) for t in args.targets.split(",")]:
        w, b, got, lam = tune_lambda_for_support(Xs, Y, k, iters=args.l1_iters, lipschitz=L1_LIP)
        wr = w / sd                                     # back to raw h coordinates
        acc = float(((torch.sigmoid(Xs @ w + b) >= 0.5).float() == Y).float().mean())
        out[f"v_l1_k{k}"] = (wr / wr.norm()).to(torch.float32) if wr.norm() > 0 else wr.to(torch.float32)
        rep["v_l1"]["fits"].append({"target_k": k, "realized_k": got, "lambda": lam,
                                    "raw_norm": float(wr.norm()), "train_row_accuracy": acc,
                                    "active_dims": torch.nonzero(w).flatten().tolist()[:64]})
        print(f"  target k={k:<3d} realized k={got:<4d} lambda={lam:.3e} row-acc={acc:.4f}",
              flush=True)

    torch.save(out, os.path.join(args.out_dir, "steering_dirs.pt"))
    with open(os.path.join(args.out_dir, "steering_dirs.json"), "w") as f:
        json.dump(rep, f, indent=2, default=float)
    print(f"[done] {args.out_dir}/steering_dirs.{{pt,json}}  ({len(out)} directions)", flush=True)


if __name__ == "__main__":
    main()
