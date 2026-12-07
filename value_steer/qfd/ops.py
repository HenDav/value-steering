# SPDX-License-Identifier: Apache-2.0
"""Pure tensor helpers of the sampler: the sampling-law warp on a candidate set, and activation addition."""
from __future__ import annotations

import torch


# ---------------------------------------------------------------- candidate warp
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


# ---------------------------------------------------------------- activation addition
# Activation addition (CAA, DIM, LAT) adds `factor * direction` to the input of decoder layer L at the steered
# positions: from the first post-instruction token on (CAA, DIM), or everywhere (LAT, which adds each layer's
# own direction on a range of layers). The input of layer L is the output of layer L - 1, where the hook sits.
# Everything data-dependent is written outside the CUDA graph into one persistent buffer of per-token
# coefficients; inside the graph each hooked layer only computes x + coef[:n, None] * d. Rows with coefficient
# 0 get +0.0, which leaves the values unchanged.

def steering_layer_map(directions: dict, n_layers: int) -> dict:
    """{layer whose input is steered: vector or None} -> {index of the layer whose output is hooked:
    vector}."""
    out = {}
    for L, v in directions.items():
        L = int(L)
        if v is None:
            continue
        if not 1 <= L <= n_layers - 1:
            raise ValueError(f"steering layer {L} outside [1, {n_layers - 1}]")
        out[L - 1] = v
    if not out:
        raise ValueError("no steering vectors")
    return out


def fill_steering_coef(out, positions, req_idx, start, factor, n):
    """Write the per-token coefficients into the persistent buffer `out` [>= padded token count] (in place).

    positions [>= n]: absolute positions of the flat token batch; req_idx [>= n]: request index of each token;
    start [R]: first steered position per request (-1 = never); factor [R]: signed coefficient per request;
    n: number of real token rows (padding rows get 0)."""
    out.zero_()
    if n <= 0:
        return out
    ri = req_idx[:n].long()
    st = start[ri]
    on = (st >= 0) & (positions[:n].long() >= st)
    out[:n] = torch.where(on, factor[ri].to(out.dtype), torch.zeros((), dtype=out.dtype, device=out.device))
    return out


def add_steering(x, coef, d):
    """x + coef[:n, None] * d, with the product formed in x's dtype."""
    return x + coef[:x.shape[0]].to(x.dtype).unsqueeze(-1) * d
