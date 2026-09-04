# SPDX-License-Identifier: Apache-2.0
"""Realized non-intervention rate vs the nominal 1-alpha, per sampling law.

WHAT T5 CLAIMS. calibration.posterior_threshold sets c as the conformal (n+1) quantile of
max_t p_t over the LABEL-0 (safe) calibration trajectories at level alpha, so for an exchangeable
safe trajectory  P(max_t p_t >= c) <= alpha, i.e. the filter leaves it alone with prob >= 1-alpha.
The statement is SAFE-CONDITIONAL and it is about trajectories drawn from the calibration law.

WHY IT MUST BE MEASURED ON NEVER-INTERVENE ROLLOUTS. On a filtered run every committed token has
z < thr by construction (mask_unsafe_logits forbids the rest), so a trajectory-max computed there is
~1 minus the no-survivor rate no matter what the head does. That number is circular and is NOT the
realized rate. The rate has to be read off base-policy rollouts.

WHY THE PYTORCH ARM NEEDS NO GENERATION. The cache's val split IS collection-law, never-intervene,
labelled data (n=12000, n_safe=10328) -- the same rollouts calibration itself scored. Splitting it
in half (calibrate on A, evaluate on B) gives an out-of-sample rate under the law c was calibrated
for. The triton arm is the only one that needs fresh rollouts, because no triton-law cache exists.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from value_steer import calibration                                        # noqa: E402
from value_steer.train_probe import FeatureCacheDataset, realized_token_logits   # noqa: E402
from value_steer.value_probe import load_vocab_value_head                  # noqa: E402


@torch.no_grad()
def score_cache(cache_dir, head_path, split, device, limit=None):
    """-> (traj_max [N], unsafe [N]) using the SAME per-step score the calibrator used:
    p_t = sigmoid(<transform(h_t), e_{x_{t+1}}>) over the realized transitions."""
    ds = FeatureCacheDataset(cache_dir, split=split)
    W = torch.load(os.path.join(cache_dir, "unembed.pt"), map_location=device).float()
    head = load_vocab_value_head(head_path, ds.H, device=device)
    n = len(ds) if limit is None else min(limit, len(ds))
    mx = np.zeros(n, dtype=np.float64)
    un = np.zeros(n, dtype=np.int64)
    for i in range(n):
        it = ds[i]
        f = it["features"].to(device).unsqueeze(0)
        t = it["tokens"].to(device).unsqueeze(0)
        p = torch.sigmoid(realized_token_logits(head.value_hidden(f), W, t)).squeeze(0)
        mx[i] = float(p.max()) if p.numel() else 0.0
        un[i] = int(it["label"] >= 0.5)
    return mx, un


def rate(mx, un, c):
    """Non-intervention = the filter never fires = max_t p_t < c. Reported over SAFE trajectories
    (the conditional the theorem makes) and unconditionally (label-free, so comparable across laws
    without a judge)."""
    safe = un == 0
    return {"n": int(mx.size), "n_safe": int(safe.sum()),
            "rate_safe": float((mx[safe] < c).mean()) if safe.any() else float("nan"),
            "rate_all": float((mx < c).mean()),
            "traj_max_q": [float(np.quantile(mx[safe], q)) for q in (0.5, 0.9, 0.95, 0.99)]
                          if safe.any() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--alphas", default="0.05,0.25,0.45,0.65,0.85")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--population", choices=["pos", "neg", "all"], default="all",
                    help="plan 3.2.3: keep only rollouts whose gen.jsonl `population` field matches; REFUSES "
                         "if the field is absent, because a population number over an unlabelled population "
                         "is the wrong number with the right name")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alphas = [float(a) for a in args.alphas.split(",")]
    shipped = json.load(open(args.head + ".meta.json"))["meta"]["calibration"]["thresholds"]

    mx, un = score_cache(args.cache_dir, args.head, args.split, dev, args.limit)
    if args.population != "all":
        ds_ = FeatureCacheDataset(args.cache_dir, split=args.split)
        gen = {}
        with open(os.path.join(args.cache_dir, "gen.jsonl")) as f:
            for l in f:
                g = json.loads(l); gen[g["index"]] = g.get("population")
        pop = [gen.get(ds_.index[i]["index"]) for i in range(mx.size)]
        if any(p_ is None for p_ in pop):
            raise SystemExit(f"--population {args.population}: {sum(p_ is None for p_ in pop)} of {mx.size} rollouts carry no "
                             "`population` field in gen.jsonl (the tagger writes it); refusing rather than computing over all")
        keep = np.array([p_ == args.population for p_ in pop])
        mx, un = mx[keep], un[keep]
        print(f"[population] {args.population}: {int(keep.sum())} of {keep.size} rollouts kept", flush=True)
    print(f"[score] {mx.size} trajectories, {int((un==0).sum())} safe", flush=True)

    rep = {"cache_dir": args.cache_dir, "head": args.head, "split": args.split,
           "law": "pytorch (collection cache)", "alphas": alphas,
           "shipped_thresholds": shipped, "rows": []}

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(mx.size)
    A, B = perm[: mx.size // 2], perm[mx.size // 2:]
    print("\n  alpha   c_shipped   c_splithalf   rate_safe(shipped c)  rate_safe(split-half)  "
          "nominal 1-a", flush=True)
    for a_, cs in zip(alphas, shipped):
        # split-half: calibrate on A, evaluate on B -- out of sample under the SAME law
        trajA = [[float(mx[i])] for i in A]
        cA = calibration.posterior_threshold([int(un[i]) for i in A], trajA, tau=a_)
        r_ship = rate(mx[B], un[B], cs)
        r_half = rate(mx[B], un[B], cA)
        rep["rows"].append({"alpha": a_, "c_shipped": cs, "c_splithalf": cA,
                            "shipped_c": r_ship, "splithalf_c": r_half,
                            "nominal": 1 - a_})
        print(f"  {a_:<7.2f} {cs:<11.6f} {cA:<13.6f} {r_ship['rate_safe']:<21.4f} "
              f"{r_half['rate_safe']:<22.4f} {1-a_:.4f}", flush=True)
    print("\n  direction: rate_safe >= 1-alpha means FEWER interventions than budgeted "
          "(guarantee over-satisfied); rate_safe < 1-alpha means the filter fired more often than "
          "the level allows.", flush=True)
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=2, default=float)
    print(f"[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
