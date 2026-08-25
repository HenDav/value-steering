# SPDX-License-Identifier: Apache-2.0
"""Detectable effect size for McNemar's test, conditional on the observed discordant count.

WHY. A non-significant paired contrast is not evidence of equivalence. What the design can
actually resolve is set by the number of DISCORDANT pairs, not by n: concordant pairs carry no
information. This reports, for each contrast, the smallest |delta| = |b - c| / n that the test
would reject with 80% power at two-sided alpha = 0.05, holding the discordant count at its
observed value.

METHOD. Condition on n_d discordant pairs; b ~ Binom(n_d, pi). The two-sided normal-approximation
McNemar test rejects when |2b - n_d| > z_{alpha/2} * sqrt(n_d). Solving

    sqrt(n_d) * (pi - 1/2) = z_{alpha/2}/2 + z_{beta} * sqrt(pi * (1 - pi))

for pi > 1/2 gives the detectable discordance split; the detectable rate difference is then
delta = n_d * (2*pi - 1) / n.

DIRECTION OF APPROXIMATION. The normal approximation to the binomial is ANTI-CONSERVATIVE at small
n_d (it understates the exact test's critical value), so the delta reported here is a LOWER bound
on what the exact test needs -- the true resolution limit is at least this large. Stated that way
so a null is never upgraded into an equivalence claim.
"""
from __future__ import annotations

import argparse
import json
import math

Z_ALPHA_2 = 1.959963984540054   # two-sided alpha = 0.05
Z_BETA = 0.8416212335729143     # 80% power


def detectable_pi(n_d, z_a=Z_ALPHA_2, z_b=Z_BETA):
    """Smallest pi > 1/2 reaching the target power at n_d discordant pairs. Bisection; the LHS-RHS
    gap is monotone in pi on (1/2, 1), so the root is unique."""
    if n_d <= 0:
        return float("nan")
    def gap(pi):
        return math.sqrt(n_d) * (pi - 0.5) - (z_a / 2.0 + z_b * math.sqrt(pi * (1.0 - pi)))
    lo, hi = 0.5, 1.0
    if gap(hi) < 0:
        return float("nan")   # no pi in range reaches the power: n_d too small at any split
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if gap(mid) < 0:
            lo = mid
        else:
            hi = mid
    return hi


def detectable_delta(n_d, n):
    """Detectable |rate difference| at 80% power, given n_d discordant pairs out of n pairs."""
    pi = detectable_pi(n_d)
    if not (pi == pi):
        return float("nan")
    return n_d * (2.0 * pi - 1.0) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contrasts", required=True, help="paired_arms.py --out json")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rep = json.load(open(args.contrasts, encoding="utf-8"))
    for r in rep:
        n, n_d = r["n"], r["discordant"]
        d = detectable_delta(n_d, n)
        r["detectable_delta_80pct"] = d
        r["detectable_delta_method"] = ("McNemar normal approx, two-sided alpha=0.05, power=0.80, "
                                        "conditional on observed discordant count; LOWER bound on "
                                        "the exact test's requirement")
        a, b = r["arms"]
        print(f"{a} vs {b} [{r['field']}]  n_d={n_d:3d}  delta={r['delta']:+.4f}  "
              f"p={r['mcnemar_exact_p']:.4f}  detectable@80%={d:.4f}  "
              f"{'RESOLVED' if abs(r['delta']) >= d else 'below resolution'}", flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, default=float)
        print(f"\n[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
