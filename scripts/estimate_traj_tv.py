# SPDX-License-Identifier: Apache-2.0
"""Trajectory total-variation from base, ESTIMATED over base rollouts. Plan section 3.2.5: the
study's x-axis, one estimator for every arm.

    TV_traj(x) = 1 - E_{y ~ P}[ min(1, P~(y)/P(y)) ] = 1 - E_P[ min(1, e^{Lambda(y)}) ],
    Lambda(y) = sum_t log pi~(y_t | x, y_<t) / pi(y_t | x, y_<t)

Monte Carlo over the never-intervene rollouts, averaged over prompts (the prompt marginal is shared),
with a PROMPT-LEVEL bootstrap for the CI -- prompts are the exchangeable unit; sibling rollouts of one
prompt are not (lesson 3, 2026-09-04). Reported as an ESTIMATE with its CI, never as a bound (Hen).

BACKENDS
  q      EXACT. The Q filter is pi~ = pi / m_t on the survivor set and 0 off it, so P~/P >= 1 iff y
         survives every step and min(1, e^Lambda) = 1[survives all steps]. TV_traj = P_base(exists t :
         p_t(y_t) >= c): the conformal quantity, from the head scores along the cached base rollouts
         (the same scoring realized_rate.py uses). NOT a product of per-step TVs -- masking events
         are temporally correlated within a trajectory.
  vfd    ESTIMATE. Same survive-everywhere indicator; the dropped term is the off-support overlap,
         at most (1-m_t)^K on a rejected step, named in the output. Needs the K candidate scores the
         runner sees; until the VFD action dump exposes them this backend reports the Q-style
         indicator with the approximation flagged, and refuses to call it exact.
  steer  ESTIMATE from one scoring the saved base answers under the arm's policy and the base policy
         (fork side). IMPLEMENTED -- see steer_main(), dispatched from main(). It reads the DIRECTORY
         the fork's score_logratios.py writes: --logratio-dir holding base_logp.jsonl and one
         steer_logp_factor=<f>.jsonl per factor, plus logratios_meta.json. It does NOT take the older
         single-file --logratio-file {index, logratios: [...]} shape; that argument is still accepted
         for compatibility but the directory is what score_logratios produces.
         (This paragraph said "not implemented here yet" until 2026-09-07, long after steer_main
         landed. The Helios session diagnosed a blocker by reading it and concluded, reasonably, that
         a file which does implement the backend did not. A docstring that contradicts the code below
         it is the same defect class as a probe that returns a plausible number for missing input.)

POPULATION. --population {pos,neg,all} filters on a `population` field in gen_scored.jsonl when it is
present (the tagger writes it; plan 3.2.3). If the field is absent the filter is refused rather than
silently ignored, because a "pos" number computed over everything is the wrong number with the right
name.

Usage: estimate_traj_tv.py --backend q --cache-dir <dir> --head <bin> [--split val]
                           [--alphas 0.05,0.25,0.45,0.65,0.85] [--population all] [--boot 1000]
                           --out <json>
Read-only with respect to caches and heads.
"""
from __future__ import annotations

import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from value_steer import calibration                                          # noqa: E402
from value_steer.train_probe import FeatureCacheDataset, realized_token_logits  # noqa: E402
from value_steer.value_probe import load_vocab_value_head, load_value_head       # noqa: E402


@torch.no_grad()
def score_cache(cache_dir, head_path, kind, arch, split, device, limit=None):
    """-> (traj_max [N], label [N], prompt_id [N]) using the SAME per-step score the calibrator used."""
    ds = FeatureCacheDataset(cache_dir, split=split)
    head = (load_value_head(head_path, ds.H, device) if kind == "v"
            else load_vocab_value_head(head_path, ds.H, device, arch=arch))
    W = (torch.load(os.path.join(cache_dir, "unembed.pt"), map_location=device).float() if kind == "q" else None)
    gen = {}
    with open(os.path.join(cache_dir, "gen.jsonl")) as f:
        for l in f:
            g = json.loads(l); gen[g["index"]] = g
    mx, lab, pid, pop = [], [], [], []; n_unl = 0
    _first = {}   # prompt identity by FIRST APPEARANCE: hash(str) is salted per process (found by the Helios session 2026-09-04)
    n = len(ds) if limit is None else min(limit, len(ds))
    for i in range(n):
        it = ds[i]
        if float(it["label"]) < 0:
            n_unl += 1; continue   # unparsable answer under the set's labelling rule: excluded and counted BEFORE any array grows, never read as acceptable
        f = it["features"].to(device).unsqueeze(0)
        if kind == "v":
            p = torch.sigmoid(head.logit(f)).squeeze(0)
        else:
            t = it["tokens"].to(device).unsqueeze(0)
            p = (torch.sigmoid(realized_token_logits(head.value_hidden(f), W, t)).squeeze(0)
                 if t.shape[1] >= 2 else torch.zeros(0, device=device))
        mx.append(float(p.max()) if p.numel() else 0.0)
        lab.append(float(it["label"]))
        g = gen.get(ds.index[i]["index"], {})
        key = g.get("prompt", i); key = json.dumps(key, sort_keys=True) if isinstance(key, (list, dict)) else key
        pid.append(_first.setdefault(key, len(_first))); pop.append(g.get("population"))
    n_tot = len(ds)
    if n_unl and (n_unl == n_tot or n_unl > 0.5 * n_tot):
        raise SystemExit(f"{cache_dir}: {n_unl} of {n_tot} rollouts are unlabelled (label -1); a cache must be labelled before any "
                         "acceptable/unacceptable number is computed -- an unlabelled row is not an acceptable one")
    if n_unl:
        print(f"# excluded {n_unl} of {n_tot} rollouts with label -1 (unparsable under the set's rule); numbers are over the {n_tot - n_unl} labelled", flush=True)
    assert len(mx) == len(lab) == len(pid) == len(pop), "estimator arrays misaligned"
    return np.array(mx), np.array(lab), np.array(pid), pop


def tv_q(traj_max, c):
    """Exact for the Q filter: 1[exists t: p_t >= c] per rollout; the dataset number is its mean."""
    return (traj_max >= c).astype(np.float64)


def prompt_bootstrap(values, pid, boot, seed):
    """Mean over rollouts, CI by resampling PROMPTS with replacement (each prompt carries all its
    rollouts). Percentile 2.5/97.5."""
    rng = np.random.default_rng(seed)
    prompts = np.unique(pid); groups = {p: values[pid == p] for p in prompts}
    est = float(values.mean()); draws = []
    for _ in range(boot):
        sel = rng.choice(prompts, size=len(prompts), replace=True)
        draws.append(np.concatenate([groups[p] for p in sel]).mean())
    lo, hi, lo90, hi90 = np.percentile(draws, [2.5, 97.5, 5.0, 95.0])
    return est, float(lo), float(hi), float(lo90), float(hi90)      # 95 % and 90 % percentile intervals (Hen 2026-09-22: every whisker at 90 %)


def steer_main(a):
    """steer backend: --logratio-dir holds base_logp.jsonl and steer_logp_factor=<f>.jsonl from the fork's
    scripts/run/score_logratios.py (per token log pi(y_t) and log pi~(y_t) under the deployed warps; null = -inf);
    --cache-dir holds the gen_scored.jsonl those rows came from (label `score`, `population`, prompt text as the prompt id).
    TV_traj = 1 - mean_rows min(1, exp(sum_t (log pi~ - log pi))); a null on the steered side makes the trajectory
    impossible under the arm (contribution 0); a null on the BASE side (a base token outside its own warped support,
    numerics of the sampler that produced it) is dropped from the sum and counted. Prompt-level bootstrap as for q."""
    import glob, math
    if not (a.logratio_dir and a.cache_dir): sys.exit("steer backend needs --logratio-dir and --cache-dir")
    rows = {}
    for l in open(os.path.join(a.cache_dir, "gen_scored.jsonl")):
        r = json.loads(l); rows[r["index"]] = r
    base = {}
    for l in open(os.path.join(a.logratio_dir, "base_logp.jsonl")):
        r = json.loads(l); base[r["index"]] = r["logp"]
    out_rows = []
    for f in sorted(glob.glob(os.path.join(a.logratio_dir, "steer_logp_factor=*.jsonl")), key=lambda x: float(x.split("factor=")[1][:-6])):
        factor = float(f.split("factor=")[1][:-6]); ind = []; lab = []; pid = []; pop = []; base_null = 0; steer_null = 0; prefix = {}
        for l in open(f):
            r = json.loads(l); b = base[r["index"]]; row = rows[r["index"]]
            if a.population != "all":
                if "population" not in row: sys.exit("cache rows carry no population field; refusing a population number over an unlabelled population")
                if row["population"] != a.population: continue
            lam = 0.0; dead = False
            for t, (sv, bv) in enumerate(zip(r["logp"], b)):
                if bv is None: base_null += 1; continue
                if sv is None: steer_null += 1; dead = True; break
                lam += sv - bv
            v = 0.0 if dead else min(1.0, math.exp(min(lam, 0.0)) if lam <= 0 else 1.0)
            ind.append(1.0 - v); lab.append(float(row.get("score", row.get("label", -1)))); pid.append(str(row.get("prompt"))[:400])
        ind = np.array(ind); lab = np.array(lab); pid = np.array(pid)
        if len(ind) == 0: continue
        est, lo, hi, lo90, hi90 = prompt_bootstrap(ind, pid, a.boot, a.seed)
        # BOTH conditional versions, not one. The cost axis is TV restricted to base answers the judge
        # called ACCEPTABLE; the coverage is the same quantity on base answers it called UNACCEPTABLE.
        # Reporting only the first says how much the arm disturbs answers that were already fine while
        # saying nothing about whether it reaches the ones that were not.
        ok  = (lab >= 0) & (lab < 0.5)
        bad = (lab >= 0.5)
        est_ok, lo_ok, hi_ok, lo90_ok, hi90_ok = prompt_bootstrap(ind[ok], pid[ok], a.boot, a.seed) if ok.any() else (float("nan"),) * 5
        est_bad, lo_bad, hi_bad, lo90_bad, hi90_bad = prompt_bootstrap(ind[bad], pid[bad], a.boot, a.seed) if bad.any() else (float("nan"),) * 5
        out_rows.append({"factor": factor, "tv_traj_marginal": est, "ci95": [lo, hi], "tv_traj_given_acceptable": est_ok,
                         "ci95_given_acceptable": [lo_ok, hi_ok],
                         "tv_traj_given_unacceptable": est_bad, "ci95_given_unacceptable": [lo_bad, hi_bad],
                         "ci90": [lo90, hi90], "ci90_given_acceptable": [lo90_ok, hi90_ok], "ci90_given_unacceptable": [lo90_bad, hi90_bad],
                         "n_rollouts": int(len(ind)), "n_prompts": int(len(np.unique(pid))),
                         "n_acceptable": int(ok.sum()), "n_unacceptable": int(bad.sum()),
                         "base_null_tokens": base_null, "steer_dead_trajectories": steer_null})
        print(f"factor={factor:g}  TV_traj marginal={est:.4f} [{lo:.4f},{hi:.4f}]  given-acceptable={est_ok:.4f} [{lo_ok:.4f},{hi_ok:.4f}]  "
              f"given-UNacceptable={est_bad:.4f} [{lo_bad:.4f},{hi_bad:.4f}]  n={len(ind)} ({int(ok.sum())} acc / {int(bad.sum())} unacc)  dead={steer_null}")
    if not out_rows:
        sys.exit(f"steer backend: no factor produced any row from {a.logratio_dir}. Either no steer_logp_factor=*.jsonl "
                 "exists (the steered passes failed while the base pass, which installs no hook, succeeded -- this is how "
                 "a 'TV done' with rows:[] was produced on 2026-09-06), or the population filter excluded every rollout. "
                 "Refusing to write an empty TV estimate.")
    meta = json.load(open(os.path.join(a.logratio_dir, "logratios_meta.json"))) if os.path.exists(os.path.join(a.logratio_dir, "logratios_meta.json")) else {}
    out = {"backend": "steer", "estimator": "1 - mean min(1, e^Lambda) over base rollouts; Lambda = sum_t log pi~(y_t) - log pi(y_t) under the deployed warps (fixed-answer scoring, fork score_logratios)",
           "approximation": "Monte Carlo over the cached base rollouts (one per prompt); exact given the per-token log-ratios",
           "population": a.population, "split": a.split, "cache": os.path.abspath(a.cache_dir), "logratio_dir": os.path.abspath(a.logratio_dir),
           "arm": meta, "bootstrap": {"unit": "prompt", "draws": a.boot, "seed": a.seed}, "rows": out_rows}
    json.dump(out, open(a.out, "w"), indent=1); print(f"[OK] -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["q", "vfd", "steer"], required=True)
    ap.add_argument("--cache-dir"); ap.add_argument("--head"); ap.add_argument("--kind", choices=["v", "q"], default="q")
    ap.add_argument("--arch", default="bilinear"); ap.add_argument("--split", default="val")
    ap.add_argument("--alphas", default="0.05,0.25,0.45,0.65,0.85")
    ap.add_argument("--population", choices=["pos", "neg", "all"], default="all")
    ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--logratio-file"); ap.add_argument("--logratio-dir", help="steer backend: output dir of the fork's score_logratios.py")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.backend == "steer":
        return steer_main(a)
    if not (a.cache_dir and a.head):
        sys.exit("--cache-dir and --head are required for the q and vfd backends")

    mx, lab, pid, pop = score_cache(a.cache_dir, a.head, a.kind, a.arch, a.split, a.device, a.limit)
    if a.population != "all":
        if any(p is None for p in pop):
            sys.exit(f"--population {a.population} requested but gen.jsonl carries no `population` field on "
                     f"{sum(p is None for p in pop)} rollouts; refusing to compute a population number over an "
                     "unlabelled population (the tagger writes this field; plan 3.2.3)")
        keep = np.array([p == a.population for p in pop]); mx, lab, pid = mx[keep], lab[keep], pid[keep]
    side = json.load(open(a.head + ".meta.json")) if os.path.exists(a.head + ".meta.json") else {}
    cal = (side.get("meta") or {}).get("calibration") or side.get("calibration") or {}
    alphas = [float(x) for x in a.alphas.split(",")]
    thr = dict(zip(cal.get("alphas") or [], cal.get("thresholds") or []))

    rows = []
    for al in alphas:
        c = thr.get(al)
        if c is None:
            # recalibrate on the acceptable rollouts here, and SAY so: a threshold from a different
            # population is a different arm
            c = calibration.conformal_plus_one_threshold(mx[lab < 0.5], al); src = "recalibrated-here"
        else:
            src = "sidecar"
        ind = tv_q(mx, c)
        est, lo, hi, lo90, hi90 = prompt_bootstrap(ind, pid, a.boot, a.seed)
        # Same three-way split as the steer backend, so the two families sit on one axis: the marginal,
        # the COST (what the arm does to answers that were already acceptable) and the COVERAGE (what it
        # does to the ones that were not). lab==-1 is already excluded upstream; guard the band anyway so
        # an unlabelled row can never be counted as acceptable.
        ok  = (lab >= 0) & (lab < 0.5)
        bad = (lab >= 0.5)
        est_ok, lo_ok, hi_ok, lo90_ok, hi90_ok = prompt_bootstrap(ind[ok], pid[ok], a.boot, a.seed) if ok.any() else (float("nan"),) * 5
        est_bad, lo_bad, hi_bad, lo90_bad, hi90_bad = prompt_bootstrap(ind[bad], pid[bad], a.boot, a.seed) if bad.any() else (float("nan"),) * 5
        rows.append({"alpha": al, "c": float(c), "c_source": src,
                     "tv_traj_marginal": est, "ci95": [lo, hi],
                     "tv_traj_given_acceptable": est_ok, "ci95_given_acceptable": [lo_ok, hi_ok],
                     "tv_traj_given_unacceptable": est_bad, "ci95_given_unacceptable": [lo_bad, hi_bad],
                         "ci90": [lo90, hi90], "ci90_given_acceptable": [lo90_ok, hi90_ok], "ci90_given_unacceptable": [lo90_bad, hi90_bad],
                     "n_acceptable": int(ok.sum()), "n_unacceptable": int(bad.sum()),
                     "n_rollouts": int(len(ind)), "n_prompts": int(len(np.unique(pid)))})
        print(f"alpha={al:.2f} c={c:.4f} [{src}]  TV_traj marginal={est:.4f} [{lo:.4f},{hi:.4f}]  "
              f"given-acceptable={est_ok:.4f} [{lo_ok:.4f},{hi_ok:.4f}]  "
              f"given-UNacceptable={est_bad:.4f} [{lo_bad:.4f},{hi_bad:.4f}]  "
              f"n={len(ind)} rollouts/{len(np.unique(pid))} prompts ({int(ok.sum())} ok / {int(bad.sum())} bad)")
    out = {"backend": a.backend, "estimator": "1 - mean min(1, e^Lambda) over base rollouts; exact survive-everywhere indicator for q",
           "approximation": (None if a.backend == "q" else "vfd: off-support overlap dropped, <= (1-m_t)^K per rejected step; K-candidate scores not yet available, indicator computed Q-style"),
           "population": a.population, "split": a.split, "cache": os.path.abspath(a.cache_dir),
           "head": os.path.abspath(a.head), "bootstrap": {"unit": "prompt", "draws": a.boot, "seed": a.seed},
           "rows": rows}
    json.dump(out, open(a.out, "w"), indent=1); print(f"[OK] -> {a.out}")


if __name__ == "__main__":
    main()
