# SPDX-License-Identifier: Apache-2.0
"""Pure tensor helpers of the sampler: the sampling-law warp on a candidate set."""
from __future__ import annotations

import torch


def candidate_count(V: int, k: int) -> int:
    """Number of top candidates the warp is decided on: k + 32 spare slots for ties at the k-th value under
    top-k, else 1024."""
    return min(V, k + 32 if k > 0 else 1024)


def candidate_warp(vals: torch.Tensor, idx: torch.Tensor, k: int, p: float, V: int,
                   lse: torch.Tensor | None = None):
    """vLLM's top-k / top-p warp decided on a top-M candidate set instead of a full-vocabulary sort.

    vals [R, M]: temperature-scaled float32 logits in descending order (torch.topk order); idx: their token
    ids; lse [R, 1]: the full-row logsumexp of the scaled logits (needed only without top-k).
    Returns (asc, idx_asc, keep, redo): the candidates re-sorted into vLLM's order (value ascending, ties by
    ascending token id, as its stable full sort gives), the kept flags in that order, and the rows the
    candidates cannot decide exactly (ties at the k-th value or a nucleus that may reach past the candidates).

    vLLM's rules: top-k keeps every logit >= the k-th largest (ties included); top-p takes the softmax over
    the top-k survivors, accumulates in ascending order, removes positions whose cumulative mass is <= 1 - p,
    and never removes the largest."""
    R, M = vals.shape
    redo = torch.zeros(R, dtype=torch.bool, device=vals.device)
    kth = vals[:, k - 1:k] if 0 < k < V else None
    if kth is not None and M < V:
        redo |= vals[:, M - 1] >= kth.squeeze(1)
    # torch.topk orders ties arbitrarily: re-sort by (value ascending, id ascending) with two stable sorts
    idx, o = torch.sort(idx, dim=1)
    vals = vals.gather(1, o)
    asc, o = torch.sort(vals, dim=1, stable=True)
    idx = idx.gather(1, o)
    keep = torch.ones_like(asc, dtype=torch.bool)
    if kth is not None:
        keep = asc >= kth
    if p < 1.0:
        if k > 0:
            pr = asc.masked_fill(~keep, float("-inf")).softmax(dim=-1)
            rest = torch.zeros(R, 1, device=vals.device, dtype=pr.dtype)
        else:
            pr = (asc - lse).exp()
            rest = (1.0 - pr.sum(dim=1, keepdim=True)).clamp_min(0.0)        # mass outside the candidates
            redo |= rest.squeeze(1) > (1.0 - p) * (1.0 - 1e-4)
        cs = torch.cumsum(pr, dim=-1) + rest
        rm = cs <= 1.0 - p
        rm[:, -1] = False
        keep = keep & ~rm
        if k <= 0:
            # nucleus reaches the lowest candidate
            redo |= keep[:, 0]
    return asc, idx, keep, redo
