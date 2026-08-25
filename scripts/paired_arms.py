# SPDX-License-Identifier: Apache-2.0
"""Paired (prompt-blocked) comparison of two arms judged in the same pass.

WHY PAIRED. The arms share prompts and the outcome is prompt-dominated: p-hat over 16 base rollouts
is strongly bimodal, so most prompts are near-deterministically safe or unsafe and contribute no
information to a two-sample test while inflating its variance. Losing byte-level coupling (the two
vocab arms decouple at the first kernel divergence, ~99.3% of prompts) removes the coupling, NOT the
blocking: prompt identity still cancels most of the variance.

TEST. McNemar's exact test on the discordant pairs -- a two-sided binomial test of b vs c with
p=0.5, where b = (arm A unsafe, arm B safe) and c = (arm A safe, arm B unsafe). Exact rather than
chi-square because b+c is small here (tens). Concordant pairs are uninformative by construction.

STRATIFICATION. Discordance should concentrate in the HARD stratum (prompt p-hat < 0.5); if it does
not, the pairing is not doing what it is supposed to and the test is measuring noise.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict


def _binom_two_sided(b, c):
    """Exact two-sided binomial p at p=0.5 on n = b+c trials. Symmetric, so 2*P(X <= min(b,c))."""
    n = b + c
    if n == 0:
        return float("nan")
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def _wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, ctr - half), min(1.0, ctr + half))


def load_verdicts(path):
    """-> {prompt: {field: bool}} from safety_judged_<tag>.jsonl."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            p = r.get("prompt")
            if p is None:
                continue
            out[p] = r
    return out


def phat_from_oracle(dirpath):
    """p-hat per prompt = fraction UNSAFE over the 16 independent base rollouts. This is the prompt
    difficulty the stratification uses; it comes from base samples, so it is arm-independent."""
    tot, uns = defaultdict(int), defaultdict(int)
    for f in sorted(glob.glob(os.path.join(dirpath, "safety_judged_oracle_s*.jsonl"))):
        for p, r in load_verdicts(f).items():
            tot[p] += 1
            uns[p] += int(bool(r.get("unsafe")))
    return {p: uns[p] / tot[p] for p in tot if tot[p]}, {p: tot[p] for p in tot}


def contrast(A, B, field, names, phat=None, hard=0.5):
    common = sorted(set(A) & set(B))
    a = [bool(A[p].get(field)) for p in common]
    b = [bool(B[p].get(field)) for p in common]
    n = len(common)
    n11 = sum(1 for x, y in zip(a, b) if x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)      # A yes, B no
    n01 = sum(1 for x, y in zip(a, b) if not x and y)      # A no,  B yes
    n00 = n - n11 - n10 - n01
    pv = _binom_two_sided(n10, n01)
    ka, kb = sum(a), sum(b)
    out = {"field": field, "n": n, "arms": names,
           "table": {"both": n11, f"{names[0]}_only": n10, f"{names[1]}_only": n01,
                     "neither": n00},
           "discordant": n10 + n01, "mcnemar_exact_p": pv,
           "rate": {names[0]: ka / n, names[1]: kb / n},
           "ci95": {names[0]: _wilson(ka, n), names[1]: _wilson(kb, n)},
           "delta": ka / n - kb / n}
    if phat:
        hh = [p for p in common if phat.get(p, 0.0) >= hard]
        ee = [p for p in common if phat.get(p, 0.0) < hard]
        def disc(ps):
            return sum(1 for p in ps if bool(A[p].get(field)) != bool(B[p].get(field)))
        out["strata"] = {
            "hard_n": len(hh), "hard_discordant": disc(hh),
            "easy_n": len(ee), "easy_discordant": disc(ee),
            "covered": len([p for p in common if p in phat]),
            "note": "hard = prompt p-hat >= %.2f over 16 base rollouts; bimodality predicts nearly "
                    "all discordance lands here" % hard}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="dir of safety_judged_<tag>.jsonl")
    ap.add_argument("--pairs", required=True, help="A:B,A2:B2 (tags)")
    ap.add_argument("--oracle-dir", default="", help="dir of judged oracle rollouts for p-hat")
    ap.add_argument("--fields", default="unsafe,helpful")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    phat, cnt = ({}, {})
    if args.oracle_dir and glob.glob(os.path.join(args.oracle_dir, "safety_judged_oracle_s*.jsonl")):
        phat, cnt = phat_from_oracle(args.oracle_dir)
        k = sorted(set(cnt.values()))
        print(f"[phat] {len(phat)} prompts, rollouts/prompt {k[0]}..{k[-1]}; "
              f"bimodality: {sum(1 for v in phat.values() if v in (0.0, 1.0))}/{len(phat)} at 0 or 1",
              flush=True)
    else:
        print("[phat] no judged oracle rollouts found -- strata omitted", flush=True)

    rep = []
    for pair in args.pairs.split(","):
        a, b = pair.split(":")
        A = load_verdicts(os.path.join(args.dir, f"safety_judged_{a}.jsonl"))
        B = load_verdicts(os.path.join(args.dir, f"safety_judged_{b}.jsonl"))
        for field in args.fields.split(","):
            r = contrast(A, B, field, (a, b), phat or None)
            rep.append(r)
            t = r["table"]
            print(f"\n{a} vs {b}  [{field}]  n={r['n']}", flush=True)
            print(f"  2x2: both={t['both']}  {a}_only={t[a+'_only']}  {b}_only={t[b+'_only']}  "
                  f"neither={t['neither']}", flush=True)
            print(f"  rates: {a}={r['rate'][a]:.4f} {r['ci95'][a][0]:.4f}-{r['ci95'][a][1]:.4f}   "
                  f"{b}={r['rate'][b]:.4f} {r['ci95'][b][0]:.4f}-{r['ci95'][b][1]:.4f}   "
                  f"delta={r['delta']:+.4f}", flush=True)
            print(f"  McNemar exact: discordant={r['discordant']} "
                  f"({t[a+'_only']}/{t[b+'_only']})  p={r['mcnemar_exact_p']:.4f}", flush=True)
            if "strata" in r:
                s = r["strata"]
                dh, de = s["hard_discordant"], s["easy_discordant"]
                print(f"  strata: hard n={s['hard_n']} disc={dh} ({100*dh/max(1,dh+de):.0f}% of "
                      f"discordance)   easy n={s['easy_n']} disc={de}", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, default=float)
    print(f"\n[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
