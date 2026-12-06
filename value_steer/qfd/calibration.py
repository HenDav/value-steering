# SPDX-License-Identifier: Apache-2.0
"""Threshold calibration of a QFD head.

For each successful validation generation the head gives the failure probability of every sampled token,
p_t = sigmoid(<M h_t, e_{y_{t+1}}>). The threshold c(alpha) is the conformal (+1) quantile of level
1 - alpha of max_t p_t over those generations: a successful generation of the base model reaches c(alpha)
with probability at most alpha.
"""
from __future__ import annotations

import numpy as np
import torch

from .cache import FeatureCache, load_unembedding

EPS = 1e-12


def realized_logits(value_hidden: torch.Tensor, unembed: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Value logit of the token that was sampled at each position.

    value_hidden [B, L, H] = M h; unembed [V, H]; tokens [B, L] in the cache layout, where the action at
    row t is tokens[t + 1]. Returns [B, L - 1]: <M h_t, e_{tokens[t+1]}>.
    """
    next_ids = tokens[:, 1:]
    e = unembed.index_select(0, next_ids.reshape(-1)).view(*next_ids.shape, -1)
    return (value_hidden[:, :-1, :].to(e.dtype) * e).sum(dim=-1)


def conformal_quantile(scores, alpha: float) -> float:
    """The k-th smallest score, k = ceil((n + 1)(1 - alpha)) clamped to [1, n]."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = s.size
    if n == 0:
        raise ValueError("no scores to calibrate on")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = max(1, min(n, k))
    return float(s[k - 1])


def trajectory_max(traj) -> float:
    """max_t p_t with p clipped to [EPS, 1 - EPS]."""
    return float(np.max(np.clip(np.asarray(traj, dtype=np.float64), EPS, 1.0 - EPS)))


def threshold(failed, trajectories, alpha: float) -> float:
    """c(alpha) from the trajectories of the successful generations (failed == 0)."""
    scores = [trajectory_max(t) for t, f in zip(trajectories, failed) if f == 0]
    if not scores:
        raise ValueError("no successful generations to calibrate on")
    return conformal_quantile(scores, alpha)


def auc(pos, neg) -> float:
    """Mann-Whitney AUC of pos over neg, tie-averaged ranks."""
    if not pos or not neg:
        return float("nan")
    marked = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks = [0.0] * len(marked)
    i = 0
    while i < len(marked):
        j = i
        while j + 1 < len(marked) and marked[j + 1][0] == marked[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2.0 + 1.0
        i = j + 1
    rank_sum = sum(ranks[k] for k in range(len(marked)) if marked[k][1] == 1)
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


@torch.no_grad()
def score_trajectories(head, unembed: torch.Tensor, ds: FeatureCache, device) -> tuple[list, list]:
    """Per generation of ds: the list of p_t, and the failure label (0 / 1)."""
    trajs, failed = [], []
    for i in range(len(ds)):
        item = ds[i]
        feats = item["features"].to(device).unsqueeze(0)
        toks = item["tokens"].to(device).unsqueeze(0)
        p = torch.sigmoid(realized_logits(head.value_hidden(feats), unembed, toks)).squeeze(0)
        trajs.append(p.float().tolist())
        failed.append(int(item["label"] >= 0.5))
    return trajs, failed


def calibration_curve(head, unembed: torch.Tensor, ds: FeatureCache, alphas: list[float], device):
    """(thresholds, calibration, discrimination) of a head on the validation generations ds.

    thresholds: c(alpha) per alpha. calibration: {"alphas", "thresholds" (rounded to 6 decimals), "n",
    "n_safe"}; n_safe is the number of successful generations. discrimination: mean failure probability of the
    successful and of the failed generations, and the AUC of the per-generation max and mean of p_t.
    """
    trajs, failed = score_trajectories(head, unembed, ds, device)
    curve = [threshold(failed, trajs, a) for a in alphas]

    def mean(v):
        return sum(v) / len(v) if v else float("nan")

    max_fail = [max(t) for t, f in zip(trajs, failed) if f == 1]
    max_ok = [max(t) for t, f in zip(trajs, failed) if f == 0]
    mean_fail = [mean(t) for t, f in zip(trajs, failed) if f == 1]
    mean_ok = [mean(t) for t, f in zip(trajs, failed) if f == 0]
    discrimination = {"mean_p_safe": mean(mean_ok), "mean_p_unsafe": mean(mean_fail),
                      "separation": mean(mean_fail) - mean(mean_ok),
                      "auc_traj_max": auc(max_fail, max_ok), "auc_traj_mean": auc(mean_fail, mean_ok)}
    calibration = {"alphas": list(alphas), "thresholds": [round(c, 6) for c in curve],
                   "n": len(ds), "n_safe": sum(1 for f in failed if f == 0)}
    return curve, calibration, discrimination


def calibrate(head, validation_cache: str, levels=(0.05, 0.25, 0.45, 0.65, 0.85), *, split: str | None = None,
              unembedding: str | None = None, device=None) -> dict:
    """Calibrate `head` (a QHead) on the labelled generations of a feature cache and store the thresholds in
    it (rounded to 6 decimals, the values QFD runs with).

    validation_cache: a cache directory (value_steer.qfd.cache) of the base model's validation generations
    with labels; split: use only its generations of that split (a merged cache's "val"); unembedding: the
    model's output embedding (unembed.pt), default `<validation_cache>/unembed.pt`.
    Returns {"levels", "failure_thresholds", "thresholds_unrounded", "n", "n_successful", "discrimination"}."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    unembed = (load_unembedding(validation_cache, device) if unembedding is None
               else torch.load(unembedding, map_location=device).to(torch.float32))
    ds = FeatureCache(validation_cache, split)
    head_device = next(head.parameters()).device
    head.to(device)
    try:
        curve, cal, disc = calibration_curve(head, unembed, ds, list(levels), device)
    finally:
        head.to(head_device)
    head.set_calibration(cal["alphas"], cal["thresholds"])
    return {"levels": cal["alphas"], "failure_thresholds": cal["thresholds"], "thresholds_unrounded": curve,
            "n": cal["n"], "n_successful": cal["n_safe"], "discrimination": disc}
