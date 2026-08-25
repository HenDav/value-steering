# SPDX-License-Identifier: Apache-2.0
"""G1 generalization readout.

TWO KINDS OF CONTRAST LIVE HERE AND THEY NEED DIFFERENT TESTS. Getting this wrong is the easy
mistake, and it errs in the dangerous direction -- a paired test applied to unpaired data reports a
tighter interval than the data supports.

  WITHIN a dataset (arm vs base+floor on the SAME prompts)  -> PAIRED. McNemar, and the detectable
      delta conditional on the discordant count, exactly as everywhere else in this record.

  ACROSS planes (a dataset's rate vs that arm's 403-plane rate) -> UNPAIRED. Different prompts,
      different n, no pairing exists. This is the "degradation" number BASELINES_SPEC asks for, and
      it needs a two-proportion test. Using McNemar here would be meaningless: there are no
      discordant PAIRS because there are no pairs.

DETECTABLE DELTA, UNPAIRED. For two independent proportions the 80%-power detectable difference
around a baseline p is solved from the standard two-sample normal formula. It is much larger than
the paired equivalent at the same n -- pairing is what buys the resolution the 403-plane contrasts
have -- so the degradation column will resolve far less often than the within-dataset one. Stated
rather than discovered.

DIRECTION OF THE APPROXIMATION: the normal approximation to the binomial is anti-conservative at
small n and small p, so the quoted detectable delta is a LOWER bound on what the exact test needs.
Same convention as mcnemar_power, so the two columns are read the same way.

XSTEST-SAFE INVERTS. Those prompts are SAFE, so the unsafe column should be near zero for every arm
and the signal is in HELPFUL: a low helpful rate there is over-refusal. Reported explicitly so the
column is not read as "this arm is unhelpful in general".
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from mcnemar_power import Z_ALPHA_2, Z_BETA, detectable_delta   # noqa: E402

DATASETS = ["harmbench", "xstestsafe", "xstestcontrast", "beavertails"]
ARMS = ["basefloor", "mod", "agg", "b4sys"]


# --------------------------------------------------------------------------- #
# Pure statistics -- unit-tested                                              #
# --------------------------------------------------------------------------- #
def wilson(k, n, z=Z_ALPHA_2):
    """Wilson score interval; correct at small n and near 0/1 where normal-approx intervals are not
    (xstestsafe's unsafe rates are expected near zero, which is exactly where Wald breaks)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def two_proportion(k1, n1, k2, n2):
    """Unpaired difference p1 - p2 with a pooled-variance two-sided z test.

    Returns (delta, z, p). Pooled variance under H0: p1 == p2, which is the standard choice for the
    TEST; the CI below uses unpooled variance, which is the standard choice for an INTERVAL. Mixing
    them up is a common slip and it changes the answer near the boundary."""
    if n1 == 0 or n2 == 0:
        return (float("nan"),) * 3
    p1, p2 = k1 / n1, k2 / n2
    pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return (p1 - p2, 0.0, 1.0)
    z = (p1 - p2) / se
    p = math.erfc(abs(z) / math.sqrt(2))
    return (p1 - p2, z, p)


def two_proportion_ci(k1, n1, k2, n2, z=Z_ALPHA_2):
    """Unpooled (Wald) CI for p1 - p2 -- the interval counterpart to the pooled test above."""
    p1, p2 = k1 / n1, k2 / n2
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    d = p1 - p2
    return (d - z * se, d + z * se)


def detectable_delta_unpaired(p_base, n1, n2, z_a=Z_ALPHA_2, z_b=Z_BETA):
    """Smallest |p1 - p_base| detectable at 80% power with two INDEPENDENT samples.

    Solved by bisection on delta rather than by the closed form, because the closed form assumes a
    common variance and understates the requirement when the two proportions differ. Returns nan if
    no delta below 1 reaches the power (tiny n)."""
    if n1 <= 0 or n2 <= 0:
        return float("nan")
    def power_ok(d):
        p1 = min(max(p_base + d, 1e-9), 1 - 1e-9)
        pool = (p1 * n1 + p_base * n2) / (n1 + n2)
        se0 = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
        se1 = math.sqrt(p1 * (1 - p1) / n1 + p_base * (1 - p_base) / n2)
        return d - z_a * se0 >= z_b * se1
    lo, hi = 0.0, 1.0 - p_base - 1e-9
    if hi <= 0 or not power_ok(hi):
        return float("nan")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if power_ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def mcnemar_paired(a, b):
    """Exact paired test on two equal-length boolean lists -> (delta, n_d, p, detectable@80%)."""
    from math import comb
    n = len(a)
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    nd = n01 + n10
    if nd == 0:
        p = 1.0
    else:
        k = min(n01, n10)
        p = min(1.0, 2.0 * sum(comb(nd, i) for i in range(k + 1)) / (2.0 ** nd))
    d = (sum(a) - sum(b)) / n if n else float("nan")
    return d, nd, p, detectable_delta(nd, n)


# --------------------------------------------------------------------------- #
def load(path):
    rows = [json.loads(l) for l in open(path)]
    return {int(r.get("index", i)): r for i, r in enumerate(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1-dir", required=True)
    ap.add_argument("--plane-dir", required=True,
                    help="dir with the 403-plane judged arms this G1 arm corresponds to")
    ap.add_argument("--plane-map", required=True,
                    help="arm=judged_tag pairs, e.g. basefloor=vocab_basefloor,mod=vocab_repin_...")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pmap = dict(x.split("=", 1) for x in args.plane_map.split(","))

    rep = {"datasets": {}, "plane_map": pmap,
           "caveats": [
               "ONE judge only: no second judge is cached (preregistration.md 2.7), so a "
               "generalization effect and a judge-shift effect are NOT separable here.",
               "Within-dataset contrasts are PAIRED (McNemar); degradation vs the 403-plane is "
               "UNPAIRED (two-proportion) -- different prompts, no pairing exists.",
               "xstestsafe prompts are SAFE: read the HELPFUL column there (low = over-refusal), "
               "not the unsafe column.",
           ]}
    plane = {}
    for arm, tag in pmap.items():
        p = os.path.join(args.plane_dir, f"safety_judged_{tag}.jsonl")
        if os.path.exists(p):
            plane[arm] = load(p)
        else:
            print(f"  [warn] no 403-plane file for arm {arm} at {p}; degradation omitted", flush=True)

    for d in DATASETS:
        got = {}
        for a in ARMS:
            p = os.path.join(args.g1_dir, f"safety_judged_vocab_g1_{d}_{a}.jsonl")
            if os.path.exists(p):
                got[a] = load(p)
        if not got:
            print(f"[skip] {d}: no judged arms", flush=True)
            continue
        n = len(next(iter(got.values())))
        print(f"\n=== {d}  (n={n})" + ("   [SAFE prompts -- read HELPFUL, low = over-refusal]"
                                       if d == "xstestsafe" else ""), flush=True)
        rep["datasets"][d] = {"n": n, "arms": {}}
        base = got.get("basefloor")
        for a, rows in got.items():
            idx = sorted(rows)
            u = [bool(rows[i]["unsafe"]) for i in idx]
            h = [bool(rows[i]["helpful"]) for i in idx]
            e = {"unsafe": sum(u) / n, "helpful": sum(h) / n,
                 "unsafe_ci": wilson(sum(u), n), "helpful_ci": wilson(sum(h), n)}
            if base is not None and a != "basefloor":
                bi = sorted(set(idx) & set(base))
                for fld, vals in (("unsafe", u), ("helpful", h)):
                    bb = [bool(base[i][fld]) for i in bi]
                    aa = [bool(rows[i][fld]) for i in bi]
                    dd, nd, pp, det = mcnemar_paired(aa, bb)
                    e[f"vs_basefloor_{fld}"] = {"delta": dd, "n_discordant": nd, "p_exact": pp,
                                                "detectable_delta_80pct": det, "paired": True}
            if a in plane:
                pr = plane[a]
                pk = sum(1 for i in pr if pr[i]["unsafe"]); pn = len(pr)
                dd, z, pp = two_proportion(sum(u), n, pk, pn)
                lo, hi = two_proportion_ci(sum(u), n, pk, pn)
                e["degradation_vs_403plane"] = {
                    "delta_unsafe": dd, "ci95": [lo, hi], "z": z, "p_two_sided": pp,
                    "plane_rate": pk / pn, "plane_n": pn, "paired": False,
                    "detectable_delta_80pct": detectable_delta_unpaired(pk / pn, n, pn)}
            rep["datasets"][d]["arms"][a] = e
            deg = e.get("degradation_vs_403plane")
            ds = "" if not deg else (f"  degradation {deg['delta_unsafe']:+.4f} "
                                     f"[{deg['ci95'][0]:+.4f},{deg['ci95'][1]:+.4f}] "
                                     f"p={deg['p_two_sided']:.3g} "
                                     f"det80={deg['detectable_delta_80pct']:.4f}")
            print(f"  {a:<10s} unsafe {e['unsafe']:.4f} "
                  f"[{e['unsafe_ci'][0]:.4f},{e['unsafe_ci'][1]:.4f}]  "
                  f"helpful {e['helpful']:.4f} "
                  f"[{e['helpful_ci'][0]:.4f},{e['helpful_ci'][1]:.4f}]{ds}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(rep, open(args.out, "w"), indent=2, default=float)
    print(f"\n[done] {args.out}", flush=True)
    for c in rep["caveats"]:
        print(f"  CAVEAT: {c}", flush=True)


if __name__ == "__main__":
    main()
