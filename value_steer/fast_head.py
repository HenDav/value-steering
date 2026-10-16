"""The candidate-space head step as ONE pure tensor function (2026-09-26, speed; Hen: overhead <= 3 %). No host syncs, no Python
state: the runner calls it (optionally torch.compile'd, which fuses the ~60 small kernels whose CPU launch cost sits on vLLM's
async-scheduling critical path) and adds the returned statistics vector to a GPU accumulator. Semantics are exactly those of
VocabVFDModelRunner._mask_logits_cand (see its docstring): support by steering_ops.candidate_warp, z on the candidates, and the
filter / cd / args outputs written as one fill + one scatter."""
from __future__ import annotations

import torch

from .steering_ops import candidate_warp

# statistics vector layout (float64 on the device), accumulated by the runner
STATS = ("surv_mass", "dep_mass", "rare_rows", "mode_masked_rows", "no_survivor_rows", "q_masked_rows", "q_masked_tokens",
         "kept_tokens", "redo_rows", "mode_tv", "args_nonmode_rows", "args_cands")


def cand_step(logits: torch.Tensor, vh: torch.Tensor, W: torch.Tensor | None, zfull: torch.Tensor | None,
              cap: float | None, scale: float, thr: float, k: int, p: float, T: float, M: int,
              mode: str, cd_beta: float, args_w: float, prewarp_temp: float):
    """logits [R, V] (model dtype, unmodified), vh [R, H] the head's value-hidden (model dtype). z comes from the candidates' rows
    of W (the LM head; `cap`/`scale` = the logits processor's soft-cap / scale, applied in its order and dtype) or, when W is None,
    from `zfull` [R, V] (the full projection the caller already computed). Returns (out [R, V] logits for the sampler, stats [12])."""
    R, V = logits.shape
    raw, idx0 = torch.topk(logits, M, dim=1, sorted=True)
    vals = raw.float() / T
    lf = None; lse = None
    if k <= 0 and p < 1.0:
        lf = logits.float()
        lse = torch.logsumexp(lf / T, dim=-1, keepdim=True)
    asc, idx, keep, redo = candidate_warp(vals, idx0, k, p, V, lse)
    raw_c = logits.gather(1, idx)
    if W is not None:
        zg = torch.bmm(W.index_select(0, idx.reshape(-1)).view(R, M, -1).to(vh.dtype), vh.unsqueeze(-1)).squeeze(-1)
        if cap is not None:
            zg = torch.tanh(zg / cap) * cap
        if scale != 1.0:
            zg = zg * scale
        zc = zg.float()
    else:
        zc = zfull.float().gather(1, idx)
    zc = zc.masked_fill(~keep, float("inf"))
    safe = zc < thr
    ninf = torch.full_like(raw_c, float("-inf"))
    big = torch.iinfo(torch.long).max
    z = torch.zeros((), device=logits.device, dtype=torch.float64)
    mode_tv = z; nonmode = z; cands = z
    top = idx == idx0[:, :1]
    dep = torch.softmax(asc.masked_fill(~keep, float("-inf")), dim=-1)
    if mode == "filter":
        none = ~safe.any(dim=1, keepdim=True)
        zmin = zc.min(dim=1, keepdim=True).values
        first = torch.where(keep & (zc == zmin), idx, torch.full_like(idx, big)).min(dim=1, keepdim=True).values
        newc = torch.where(safe, raw_c, ninf)
        newc = torch.where(none, torch.where(idx == first, torch.zeros_like(raw_c), ninf), newc)
    elif mode == "cd":
        tilt = torch.sigmoid(-zc) / cd_beta
        newc = torch.where(keep, raw_c + (tilt * prewarp_temp).to(raw_c.dtype), ninf)
        pg = torch.softmax((asc + tilt).masked_fill(~keep, float("-inf")), dim=-1)
        mode_tv = (0.5 * (pg - dep).abs().sum(dim=1)).sum().double()
    else:
        # pi_T at the candidates only: softmax's own decomposition (max, exp(x - max) / sum) with the division done on the candidates;
        # the max is the top candidate. One fused reduction over the row instead of a full [R, V] fp32 softmax (ARGS was 1.066x).
        xm = vals[:, :1]
        S = torch.exp((lf if lf is not None else logits.float()) / T - xm).sum(dim=-1, keepdim=True)
        piT = torch.exp(asc - xm) / S
        score = (piT + args_w * torch.sigmoid(-zc)).masked_fill(~keep, float("-inf"))
        smax = score.max(dim=1, keepdim=True).values
        first = torch.where(keep & (score == smax), idx, torch.full_like(idx, big)).min(dim=1, keepdim=True).values
        pick = idx == first
        newc = torch.where(pick, torch.zeros_like(raw_c), ninf)
        nonmode = (pick & ~top).any(dim=1).sum().double(); cands = keep.sum().double()
        mode_tv = (1.0 - (piT * pick).sum(dim=1)).sum().double()
    out = torch.full_like(logits, float("-inf")).scatter_(1, idx, newc)
    # monitor statistics (not used by decoding): base_p at T = 1 on the candidates
    if lse is not None and T == 1.0:
        lse1 = lse
    elif lf is not None:
        lse1 = torch.logsumexp(lf, dim=-1, keepdim=True)
    else:
        lse1 = torch.logsumexp(logits, dim=-1, keepdim=True).float()
    bp = (raw_c.float() - lse1).exp()
    sm = (bp * safe).sum(dim=1)
    qr = keep & ~safe
    stats = torch.stack([sm.sum().double(), (dep * safe).sum().double(), (sm < 0.10).sum().double(),
                         (top & ~safe).any(dim=1).sum().double(), (~safe.any(dim=1)).sum().double(),
                         qr.any(dim=1).sum().double(), qr.sum().double(), keep.sum().double(), redo.sum().double(),
                         mode_tv, nonmode, cands])
    return out, stats
