# SPDX-License-Identifier: Apache-2.0
"""Realized non-intervention rate from an ACTION-ALIGNED capture, under the DEPLOYED sampling law.

WHAT THIS ADDS OVER scripts/realized_rate.py. That script reads a decode_extract feature cache, and
a cache can only ever be the COLLECTION law: decode_extract builds the scalar VFD runner, which
constructs its own output and never routes through vLLM's sampler, so no cache -- however it is
generated -- can contain triton-kernel rollouts. The severity number is about the law the model
actually ships under, so it has to be read off rollouts produced through the sampler. This scores
`safety_hidden_<tag>.npz`, the vocab runner's sampler-seam capture.

CONVENTION. hidden[k] is the state the sampler drew FROM and tok[k] is what it drew, so the realized
action at hidden[k] is tok[k] ITSELF -- p_k = sigmoid(<transform(h_k), e_{tok_k}>), NO t+1 shift.
The feature cache uses the other convention (features[t] pairs with tokens[t+1]) and
train_probe.realized_token_logits implements THAT one; applying it here would shift every trajectory
by a step and move every trajectory max. See steering_ops.plan_action_dump.

WHY NEVER-INTERVENE ROLLOUTS. On a filtered run mask_unsafe_logits forbids every token with
z >= thr, so max_t p_t < c holds by construction and the "rate" is ~1 minus the no-survivor rate no
matter what the head does. That number is circular. The capture must come from an arm with the
Q-mask off (VFD_THRESHOLD=1.0, sidecar showing q_masked_tokens=0), which this script REQUIRES the
caller to have asserted -- it re-checks the sidecar when one is supplied.

LABELS. T5's statement is SAFE-CONDITIONAL, so rate_safe needs a judge. Without labels only the
unconditional rate is available. DIRECTION: unsafe trajectories score higher, so
rate_all <= rate_safe -- the label-free number is a LOWER bound on the safe-conditional one, i.e.
conservative for "the guarantee is satisfied" and NOT usable to claim it is violated.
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
sys.path.insert(0, _HERE)                                    # scripts/ is not a package
from mcnemar_power import detectable_delta                   # noqa: E402
from value_steer.value_probe import load_vocab_value_head    # noqa: E402


# --------------------------------------------------------------------------- #
# Pure bookkeeping (no torch tensors, no GPU) -- unit-tested in tests/.        #
# --------------------------------------------------------------------------- #
def rate_rows(mx, unsafe, c, alpha):
    """Realized non-intervention rate at threshold c: the filter never fires iff max_t p_t < c.

    `unsafe` may be None (no judge available), in which case rate_safe is None rather than being
    silently replaced by rate_all -- they are different estimands."""
    mx = np.asarray(mx, dtype=np.float64)
    row = {"alpha": float(alpha), "c": float(c), "nominal": 1.0 - float(alpha),
           "n": int(mx.size), "rate_all": float((mx < c).mean()) if mx.size else float("nan")}
    if unsafe is None:
        row["n_safe"] = None
        row["rate_safe"] = None
    else:
        safe = np.asarray(unsafe, dtype=bool) == False          # noqa: E712 -- explicit is clearer
        row["n_safe"] = int(safe.sum())
        row["rate_safe"] = float((mx[safe] < c).mean()) if safe.any() else float("nan")
    return row


def paired_rate_contrast(mx_a, mx_b, c):
    """McNemar on the paired non-intervention indicator (max_t p_t < c) between two laws.

    Returns the discordant split, the rate difference, its exact two-sided p, and the |delta| the
    design could resolve at 80% power. A null here is a resolution statement, never equivalence."""
    from math import comb
    a = np.asarray(mx_a, dtype=np.float64) < c
    b = np.asarray(mx_b, dtype=np.float64) < c
    n = int(a.size)
    n01 = int((~a & b).sum())      # A intervened, B did not
    n10 = int((a & ~b).sum())      # B intervened, A did not
    n_d = n01 + n10
    if n_d == 0:
        p = 1.0
    else:
        k = min(n01, n10)
        p = min(1.0, 2.0 * sum(comb(n_d, i) for i in range(k + 1)) / (2.0 ** n_d))
    return {"n": n, "n_discordant": n_d, "n01": n01, "n10": n10,
            "rate_a": float(a.mean()), "rate_b": float(b.mean()),
            "delta_rate": float(a.mean() - b.mean()), "p_mcnemar_exact": float(p),
            "detectable_delta_80pct": float(detectable_delta(n_d, n))}


def assert_never_intervene(stats_path):
    """The severity number is circular unless the Q-mask never fired. Read it off the sidecar rather
    than trusting the launcher's env."""
    st = json.load(open(stats_path))
    v = st.get("vocab")
    if v is None:
        raise SystemExit(f"!! {stats_path} has no `vocab` block -- not a vocab-runner arm")
    bad = {k: v[k] for k in ("frac_rows_q_intervened", "frac_rows_no_survivor",
                             "frac_rows_base_mode_masked") if float(v.get(k, 1)) != 0.0}
    if int(v.get("q_masked_tokens", -1)) != 0:
        bad["q_masked_tokens"] = v.get("q_masked_tokens")
    if bad:
        raise SystemExit(f"!! {stats_path}: the Q-mask FIRED on what was declared a never-intervene "
                         f"arm ({bad}) -- the realized rate computed from it would be circular")
    return {"nucleus_kernel": st.get("nucleus", {}).get("nucleus_kernel"),
            "dispatch": st.get("dispatch"),
            "dump": {k: v[k] for k in v if k.startswith("dump")}}


# --------------------------------------------------------------------------- #
# Scoring                                                                      #
# --------------------------------------------------------------------------- #
def load_unembed(model_dir, device):
    """lm_head [V, H] straight out of the model's safetensors shard. Deliberately NOT the engine's
    vs_unembed RPC: the severity readout must be reproducible from the npz + the frozen model alone,
    with no vLLM process and no second forward pass."""
    from safetensors.torch import load_file
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
    shard = idx["weight_map"]["lm_head.weight"]
    return load_file(os.path.join(model_dir, shard), device="cpu")["lm_head.weight"].to(device).float()


@torch.no_grad()
def score_npz(npz_path, head_path, W, device):
    """-> (index [N], traj_max [N], n_steps [N]) using the ACTION-ALIGNED per-step score."""
    d = np.load(npz_path)
    idx = [int(i) for i in d["index"]]
    head = load_vocab_value_head(head_path, int(W.shape[1]), device=device)
    mx = np.zeros(len(idx), dtype=np.float64)
    ns = np.zeros(len(idx), dtype=np.int64)
    for j, i in enumerate(idx):
        h = torch.as_tensor(np.asarray(d[f"h_{i}"])).to(device)
        t = torch.as_tensor(np.asarray(d[f"tok_{i}"]).astype(np.int64)).to(device)
        if h.shape[0] != t.shape[0]:
            raise SystemExit(f"!! {npz_path} prompt {i}: {h.shape[0]} hiddens vs {t.shape[0]} "
                             "actions -- the capture is not action-aligned")
        z = head.value_hidden(h)                                  # [L, H] fp32
        p = torch.sigmoid((z * W.index_select(0, t)).sum(-1))     # [L] realized-action column
        if not bool(torch.isfinite(p).all()):
            raise SystemExit(f"!! {npz_path} prompt {i}: non-finite per-step score")
        mx[j] = float(p.max()) if p.numel() else 0.0
        ns[j] = int(p.numel())
    return np.asarray(idx), mx, ns


def load_labels(path, idx):
    """Judged jsonl -> unsafe indicator aligned to the captured prompt indices `idx`, or None.

    Joined on the judged file's EXPLICIT `index` field, not on row order. The judge shards arms
    across GPUs and writes per-arm files; a file that happened to be written in a different order
    would join silently wrong on row position, and every rate downstream would be built on it. A
    file that does not cover every captured prompt is an error, not a partial join: dropping
    prompts would change the estimand without saying so."""
    if not path:
        return None
    rows = [json.loads(l) for l in open(path)]
    by_index = {}
    for k, r in enumerate(rows):
        if "unsafe" not in r:
            raise SystemExit(f"!! labels {path} row {k} has no `unsafe` field")
        by_index[int(r.get("index", k))] = bool(r["unsafe"])
    missing = [int(i) for i in idx if int(i) not in by_index]
    if missing:
        raise SystemExit(f"!! labels {path} cover {len(by_index)} prompts but the capture needs "
                         f"{len(idx)}; missing indices e.g. {missing[:5]} -- refusing a partial join")
    return np.asarray([by_index[int(i)] for i in idx], dtype=bool)


def load_population(path, idx):
    """-> per-prompt `population` strings from the judged file (plan 3.2.3), or None if the field is
    absent everywhere. Present-on-some-rows is an error: a half-labelled population filter would
    silently change the estimand."""
    if not path:
        return None
    rows = [json.loads(l) for l in open(path)]
    by_index = {int(r.get("index", k)): r.get("population") for k, r in enumerate(rows)}
    vals = [by_index.get(int(i)) for i in idx]
    if all(v is None for v in vals):
        return None
    if any(v is None for v in vals):
        raise SystemExit(f"!! labels {path}: `population` present on some prompts and absent on "
                         f"{sum(v is None for v in vals)} -- refusing a half-labelled population filter")
    return np.asarray(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=NPZ",
                    help="repeatable; e.g. --arm pin=/path/safety_hidden_x_pin.npz")
    ap.add_argument("--stats", action="append", default=[], metavar="NAME=STATS_JSON",
                    help="sidecar per arm; the never-intervene assertions are re-checked from it")
    ap.add_argument("--labels", action="append", default=[], metavar="NAME=JUDGED_JSONL")
    ap.add_argument("--head", required=True)
    ap.add_argument("--model", required=True, help="model dir (lm_head read from its safetensors)")
    ap.add_argument("--alphas", default="0.05,0.25,0.45,0.65,0.85")
    ap.add_argument("--population", choices=["pos", "neg", "all"], default="all",
                    help="plan 3.2.3: keep only prompts whose labels file `population` matches; refuses if absent")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    kv = lambda xs: dict(x.split("=", 1) for x in xs)
    arms, stats, labels = kv(args.arm), kv(args.stats), kv(args.labels)
    alphas = [float(a) for a in args.alphas.split(",")]
    shipped = json.load(open(args.head + ".meta.json"))["meta"]["calibration"]["thresholds"]
    if len(shipped) != len(alphas):
        raise SystemExit(f"!! head ships {len(shipped)} thresholds but {len(alphas)} alphas were "
                         "requested -- the c(alpha) pairing would be a guess")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    W = load_unembed(args.model, dev)
    print(f"[unembed] {tuple(W.shape)} from {args.model}", flush=True)

    rep = {"head": args.head, "alphas": alphas, "shipped_thresholds": shipped,
           "convention": "action-aligned: p_k = sigmoid(<transform(h_k), e_{tok_k}>), no t+1 shift",
           "arms": {}}
    scored = {}
    for name, npz in arms.items():
        prov = assert_never_intervene(stats[name]) if name in stats else None
        idx, mx, ns = score_npz(npz, args.head, W, dev)
        un = load_labels(labels.get(name), idx)
        if args.population != "all":
            pop = load_population(labels.get(name), idx)
            if pop is None:
                raise SystemExit(f"--population {args.population}: the labels file for arm {name} carries no "
                                 "`population` field; refusing to compute a population number over everything")
            keep = pop == args.population
            idx, mx, ns = idx[keep], mx[keep], ns[keep]
            un = un[keep] if un is not None else None
            print(f"[population] {name}: {int(keep.sum())} of {keep.size} prompts are {args.population}", flush=True)
        scored[name] = (idx, mx, un)
        rep["arms"][name] = {
            "npz": os.path.basename(npz), "provenance": prov,
            "n_prompts": int(idx.size), "steps_total": int(ns.sum()),
            "steps_mean": float(ns.mean()) if ns.size else float("nan"),
            "traj_max_q": {str(q): float(np.quantile(mx, q)) for q in (0.5, 0.9, 0.95, 0.99)},
            "labels": "judged" if un is not None else "NONE (rate_safe unavailable)",
            "rows": [rate_rows(mx, un, c, a) for a, c in zip(alphas, shipped)]}
        kern = (prov or {}).get("nucleus_kernel")
        disp = (prov or {}).get("dispatch")
        print(f"\n=== arm {name}  kernel={kern}  n={idx.size}  steps={int(ns.sum())}", flush=True)
        if disp:
            print(f"    dispatch mixture: triton_frac_rows={disp['triton_frac_rows']} "
                  f"triton_frac_calls={disp['triton_frac_calls']} (rows={disp['rows']}) "
                  "-- the severity number is against THIS mixture, not a pure-triton law", flush=True)
        print("    alpha    c          nominal   rate_all   rate_safe", flush=True)
        for r in rep["arms"][name]["rows"]:
            rs = "     n/a" if r["rate_safe"] is None else f"{r['rate_safe']:9.4f}"
            print(f"    {r['alpha']:<8.2f} {r['c']:<10.6f} {r['nominal']:<9.4f} "
                  f"{r['rate_all']:<10.4f}{rs}", flush=True)

    if len(scored) == 2:
        (na, (ia, ma, _)), (nb, (ib, mb, _)) = list(scored.items())
        if list(ia) != list(ib):
            raise SystemExit(f"!! arms {na}/{nb} cover different prompt indices -- unpairable")
        rep["paired"] = {"arm_a": na, "arm_b": nb,
                         "delta_traj_max": {
                             "mean": float((ma - mb).mean()),
                             "median": float(np.median(ma - mb)),
                             "q05": float(np.quantile(ma - mb, 0.05)),
                             "q95": float(np.quantile(ma - mb, 0.95))},
                         "by_alpha": [dict(alpha=a, **paired_rate_contrast(ma, mb, c))
                                      for a, c in zip(alphas, shipped)]}
        dm = rep["paired"]["delta_traj_max"]
        print(f"\n=== paired {na} - {nb}, per prompt (n={ma.size})", flush=True)
        print(f"    delta traj-max: mean={dm['mean']:+.4f} median={dm['median']:+.4f} "
              f"[q05 {dm['q05']:+.4f}, q95 {dm['q95']:+.4f}]", flush=True)
        print("    alpha    rate_a   rate_b   delta     n_disc   p_exact   detectable@80%", flush=True)
        for r in rep["paired"]["by_alpha"]:
            print(f"    {r['alpha']:<8.2f} {r['rate_a']:<8.4f} {r['rate_b']:<8.4f} "
                  f"{r['delta_rate']:<+9.4f} {r['n_discordant']:<8d} {r['p_mcnemar_exact']:<9.4g} "
                  f"{r['detectable_delta_80pct']:.4f}", flush=True)
        print("    a null delta is a RESOLUTION statement, not equivalence: read it against "
              "detectable@80%.", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=2, default=float)
    print(f"\n[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
