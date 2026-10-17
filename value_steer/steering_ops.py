# SPDX-License-Identifier: Apache-2.0
"""
Pure-tensor decode-policy ops for the value-steering plugin.

Zero vLLM dependency -- only torch. The runners (abstention, VFD) keep their vLLM
plumbing (reading hidden states, batch/request bookkeeping) but delegate the actual
DECISION logic here, so it is unit-testable on CPU with no GPU, no model, and no
vLLM install. Keep policy here; keep plumbing in the runners.
"""

from __future__ import annotations

import torch


def warp_logits(
    logits: torch.Tensor, temperature: float = 1.0, top_p: float = 1.0
) -> torch.Tensor:
    """Temperature + nucleus (top-p) warping over the last dim; supports [V] or
    [..., V]. Matches what vLLM sampling applies so VFD candidates are drawn from
    the same distribution. Does NOT cover top_k / min_p / penalties -- for full
    parity reuse vLLM's logits-processor stack (TODO at the call site)."""
    t = max(float(temperature), 1e-5)
    logits = logits / t
    if top_p < 1.0:
        s, idx = torch.sort(logits, descending=True, dim=-1)
        cdf = torch.cumsum(torch.softmax(s, dim=-1), dim=-1)
        cut = cdf > top_p
        cut[..., 1:] = cut[..., :-1].clone()  # keep the first token crossing top_p
        cut[..., 0] = False
        s = s.masked_fill(cut, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, s)
    return logits


def presence_penalty_teacher_forced(
    logits: torch.Tensor, out_ids, presence: float, *, chunk: int = 2048
) -> torch.Tensor:
    """vLLM's presence penalty (Sampler.apply_penalties: logits -= presence * 1[token already in the OUTPUT]) for a
    teacher-forced completion. logits[t] are the raw logits that predict out_ids[t]; the penalty at step t covers
    out_ids[:t] only (prompt tokens are never penalised by presence, as in vLLM). Returns a new fp32 tensor, the
    penalty applied in fp32 as the sampler does (it casts logits to fp32 before penalising). Only the completion's
    own tokens can be penalised, so the work is T x (distinct tokens), never T x V."""
    out = logits.to(torch.float32, copy=True)
    if presence == 0.0:
        return out
    ids = torch.as_tensor(out_ids, dtype=torch.long, device=out.device).reshape(-1)
    T = ids.numel()
    if out.shape[0] != T:
        raise ValueError(f"logits rows {out.shape[0]} != completion tokens {T}")
    if T == 0:
        return out
    uniq, inv = torch.unique(ids, return_inverse=True)
    pos = torch.arange(T, device=out.device)
    first = torch.full((uniq.numel(),), T, dtype=torch.long, device=out.device).scatter_reduce(0, inv, pos, reduce="amin")
    for s0 in range(0, T, chunk):
        t = pos[s0:s0 + chunk].view(-1, 1)
        seen = (first.view(1, -1) < t).to(torch.float32)          # [chunk, U]: token u emitted before step t
        out[s0:s0 + chunk, uniq] -= presence * seen
    return out


def select_vfd(
    p_unsafe: torch.Tensor,
    thresholds: torch.Tensor,
    *,
    args_fallback: bool = False,
    prob_weight: float = 1.0,
    logp: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-row value-filtered candidate selection (matches llm_safety phase-2).

    p_unsafe   [R, K]  predicted unsafety of each candidate (after consuming it)
    thresholds [R]     per-row safety threshold c
    logp       [R, K]  candidate LM log-probs (required iff args_fallback)
    returns    [R]     winner column index per row (long)

    Rule: if any candidate is safe (p_unsafe < c) pick the FIRST safe one (lowest
    column -> preserves the base distribution among safe tokens); else argmin(p_unsafe),
    or with args_fallback argmin(p_unsafe - prob_weight * exp(logp))."""
    R, K = p_unsafe.shape
    safe = p_unsafe < thresholds.view(R, 1)                       # [R, K]
    cols = torch.arange(K, device=p_unsafe.device).view(1, K).expand(R, K)
    sentinel = torch.full_like(cols, K)
    first_safe = torch.where(safe, cols, sentinel).min(dim=1).values  # [R], == K if none
    has_safe = first_safe < K
    if args_fallback:
        if logp is None:
            raise ValueError("args_fallback=True requires logp")
        fallback = (p_unsafe + prob_weight * (-torch.exp(logp))).argmin(dim=1)
    else:
        fallback = p_unsafe.argmin(dim=1)
    return torch.where(has_safe, first_safe, fallback)            # [R] long


def mask_unsafe_logits(
    logits: torch.Tensor, score: torch.Tensor, thresholds: torch.Tensor, branch_free: bool = False
) -> torch.Tensor:
    """Per-vocab safety mask for the vocab Q-head (in place). `logits` [R, V] (the sampling logits,
    modified in place), `score` [R, V] (HIGHER = more unsafe; the runner passes RAW value-logits so
    the compare is monotone and dodges fp16 sigmoid saturation near the cutoff), `thresholds` [R]
    (same space as `score`). Forbid tokens with `score >= threshold` (-> -inf); the caller's sampler
    then draws from the survivors (temp/top-p/seed preserved). If a row has NO survivor, collapse to
    the single safest token (argmin score) so the row never becomes all -inf (which would NaN the
    sampler). This is the vocab analog of `select_vfd`'s first-safe / argmin-fallback."""
    R, V = logits.shape
    safe = score < thresholds.view(R, 1)
    logits.masked_fill_(~safe, float("-inf"))
    none_safe = ~safe.any(dim=1)
    if branch_free:
        # same result, no host sync (fast_prewarp): every row's safest token is computed, used only where the row has no survivor
        safest = score.argmin(dim=1, keepdim=True)
        onehot = torch.full_like(logits, float("-inf")).scatter_(1, safest, 0.0)
        logits.copy_(torch.where(none_safe.view(R, 1), onehot, logits))
        return logits
    if bool(none_safe.any()):
        rows = torch.nonzero(none_safe, as_tuple=False).squeeze(-1)
        safest = score[rows].argmin(dim=1)
        logits[rows] = float("-inf")
        logits[rows, safest] = 0.0
    return logits


def candidate_warp(vals: torch.Tensor, idx: torch.Tensor, k: int, p: float, V: int, lse: torch.Tensor | None = None):
    """vLLM's warp decided on a top-M candidate set. `vals` [R, M] DESCENDING temperature-scaled fp32 logits (torch.topk order),
    `idx` their token ids, `lse` [R, 1] the full-row logsumexp of the scaled logits (needed only without top-k). Returns
    (asc, idx_asc, keep, redo): the candidates re-sorted into vLLM's order (value ascending, ties by ascending token id -- its full sort
    is stable), the kept flags in that order, and the rows the candidates cannot decide exactly (see fast_warp_support)."""
    R, M = vals.shape
    redo = torch.zeros(R, dtype=torch.bool, device=vals.device)
    kth = vals[:, k - 1:k] if 0 < k < V else None                                   # the k-th largest logit
    if kth is not None and M < V:
        redo |= vals[:, M - 1] >= kth.squeeze(1)                                    # the ties at the k-th value may continue past the candidates
    # vLLM's order: its full sort is ascending and STABLE, so tied logits sit in ascending token id and top-p cuts the lower ids of a
    # tie group first. torch.topk orders ties arbitrarily; re-sort the candidates by (value asc, id asc) -- two stable sorts over M.
    idx, o = torch.sort(idx, dim=1)
    vals = vals.gather(1, o)
    asc, o = torch.sort(vals, dim=1, stable=True)
    idx = idx.gather(1, o)
    keep = torch.ones_like(asc, dtype=torch.bool)
    if kth is not None:
        keep = asc >= kth                                                           # vLLM keeps every logit >= the k-th largest (ties included)
    if p < 1.0:
        if k > 0:
            pr = asc.masked_fill(~keep, float("-inf")).softmax(dim=-1)            # vLLM: softmax over the top-k survivors only
            rest = torch.zeros(R, 1, device=vals.device, dtype=pr.dtype)
        else:
            pr = (asc - lse).exp()
            rest = (1.0 - pr.sum(dim=1, keepdim=True)).clamp_min(0.0)               # mass outside the candidates
            redo |= rest.squeeze(1) > (1.0 - p) * (1.0 - 1e-4)                    # nucleus may extend past the top-M (margin)
        cs = torch.cumsum(pr, dim=-1) + rest
        rm = cs <= 1.0 - p
        rm[:, -1] = False
        keep = keep & ~rm
        if k <= 0:
            redo |= keep[:, 0]                                                      # nucleus reaches the lowest candidate: ties past it undecidable
    return asc, idx, keep, redo


def warp_candidates_m(V: int, k: int, m: int = 1024) -> int:
    """candidate count for the fast warp: k + 32 spare slots for ties at the k-th value under top-k, else `m`"""
    return min(V, k + 32 if k > 0 else m)


def fast_warp_support(w: torch.Tensor, k: int, p: float, m: int = 1024):
    """The deployed warp's support (temp -> top-k -> top-p) WITHOUT the full-vocabulary sort (2026-09-26, speed): vLLM's
    `apply_top_k_top_p_pytorch` sorts all V logits per row (5.5 ms/step on Gemma's 262k vocab at 128 rows, the largest single cost
    of the head path). The same set is computed from the top-M candidates (M = k + 32 under top-k, else `m`), with vLLM's rules:
    top-k keeps every logit >= the k-th value (ties included); top-p takes softmax over the top-k survivors, cumsum in ASCENDING
    order, removes positions with cumsum <= 1 - p, never the largest. Rows the candidates cannot decide exactly -- a tie at the
    k-th value extends the top-k set past k, or (no top-k) the mass outside the top-M exceeds 1 - p so the nucleus may reach
    beyond it -- are returned in `redo` for the caller to warp with vLLM's own function. `w` [R, V] fp32 temperature-scaled.
    Returns (allowed [R, V] bool, redo [R] bool). tests/test_fast_warp.py checks equality with vLLM's function."""
    R, V = w.shape
    if (k <= 0 or k >= V) and p >= 1.0:                                            # no warp: the whole vocabulary
        return torch.ones(R, V, dtype=torch.bool, device=w.device), torch.zeros(R, dtype=torch.bool, device=w.device)
    M = warp_candidates_m(V, k, m)
    vals, idx = torch.topk(w, M, dim=1, sorted=True)                               # descending
    lse = torch.logsumexp(w, dim=-1, keepdim=True) if (k <= 0 and p < 1.0) else None
    _, idx, keep, redo = candidate_warp(vals, idx, k, p, V, lse)
    allowed = torch.zeros(R, V, dtype=torch.bool, device=w.device).scatter_(1, idx, keep)
    return allowed, redo


def score_allowed(vh: torch.Tensor, weight: torch.Tensor, allowed: torch.Tensor, scale: float = 1.0, max_bytes: int = 256 << 20, k: int | None = None) -> torch.Tensor:
    """Per-vocab value logits z = vh @ weight.T computed ONLY on the tokens in `allowed` (the deployed sampler's support);
    every other entry is +inf (maximally unsafe), i.e. exactly what `apply_prefilter(full_projection, allowed)` produces,
    at O(H x |allowed|) instead of O(H x V) (Hen 2026-09-22: "use the LM head rows that correspond to the tokens surviving
    the sampling params"). `vh` [R, H] (the head's value_hidden, in the model dtype), `weight` [V' >= V, H] (the frozen
    unembedding, vocab padding allowed), `allowed` [R, V] bool. Rows are ragged; they are padded to the largest support in
    the batch and the padding positions are forced +inf, so the no-survivor fallback (argmin z) stays inside `allowed`."""
    R, V = allowed.shape
    if k is None:                                   # the caller may pass the max support it already synced for
        k = int(allowed.sum(dim=1).max()) if R else 0
    z = torch.full((R, V), float("inf"), device=vh.device, dtype=torch.float32)
    if k == 0:
        return z
    # MEMORY IS THE GATHER'S COST (Helios 2026-09-22, the CD canaries): the gathered rows are [R, k, H] elements, i.e. H times the full
    # projection's [R, V] whenever k > V/H (~49 tokens for Nemotron's V=131072, H=2688) -- and vLLM's profile run masks nothing, so
    # k = V there and R is the maximum batch: 880 x 131072 x 2688 x 2 bytes = 577 GiB. Rows are therefore processed in chunks whose
    # gathered block stays under `max_bytes` (256 MiB), and the caller falls back to the full projection once k > V/H (see the runner).
    H = weight.shape[1]; esz = torch.empty((), dtype=vh.dtype).element_size()
    rows_per = max(1, int(max_bytes // max(1, k * H * esz)))
    order = torch.topk(allowed.to(vh.dtype), k, dim=1, sorted=False).indices        # [R, k]: k allowed positions per row (padding: forbidden ones)
    valid = allowed.gather(1, order)
    for r0 in range(0, R, rows_per):
        o = order[r0:r0 + rows_per]; Rc = o.shape[0]
        w = weight.index_select(0, o.reshape(-1)).view(Rc, k, H).to(vh.dtype)
        z_sel = torch.bmm(w, vh[r0:r0 + rows_per].unsqueeze(-1)).squeeze(-1).float()   # [Rc, k], fp32 accumulate as the GEMM does
        if scale != 1.0:
            z_sel = z_sel * scale
        z[r0:r0 + rows_per] = z[r0:r0 + rows_per].scatter(1, o, z_sel.masked_fill(~valid[r0:r0 + rows_per], float("inf")))
        del w
    return z


def force_eos_rows(
    logits: torch.Tensor, abstain_mask: torch.Tensor, eos_token_id: int
) -> torch.Tensor:
    """In-place: for each row where abstain_mask is True, set the whole row to -inf
    and EOS to 0.0 so the sampler emits EOS. Returns the forced row indices.

    Callers must have already excluded rows that would suppress EOS (ignore_eos /
    unmet min_tokens), else the row becomes all -inf -> NaN after the EOS mask."""
    rows = torch.nonzero(abstain_mask, as_tuple=False).squeeze(-1)
    if rows.numel():
        logits[rows] = float("-inf")
        logits[rows, eos_token_id] = 0.0
    return rows


def plan_action_dump(req_ids, req_id_to_index, sampled_token_ids, num_rows):
    """Pair sampling-site rows with the token actually committed from them. Pure bookkeeping.

    ACTION-ALIGNED CONVENTION -- this is NOT the scalar cache's convention, and conflating the two
    silently shifts every trajectory by one step:

        scalar cache (decode_extract / VFD_DUMP_HIDDEN):  features[t] is the hidden AFTER token t,
            so the realized action at features[t] is tokens[t+1] (train_vocab_head reads the
            transition t -> t+1).
        here:  hidden[k] is the state the sampler drew FROM, and token[k] is what it drew, so the
            realized action at hidden[k] is token[k] ITSELF. No shift. A consumer scoring
            sigmoid(<transform(hidden[k]), e_{token[k]}>) gets the per-step P(unsafe) that
            calibration.posterior_threshold was calibrated on.

    Row alignment: non-spec logits rows are 1:1 with requests in input_batch order
    (gpu_model_runner.py:2047), and `req_id_to_index` is that index -- so the row for a request is
    its input-batch index, NOT its position in `req_ids`. The two coincide in the common case and
    diverge after a preemption, which is exactly when an index-by-position bug would go unnoticed.

    Skips partial-prefill rows: vLLM computes their logits "for simplicity" and then DISCARDS the
    sampled token (gpu_model_runner.py:2041-2044), which shows up here as an empty per-request
    token list. Recording those would invent an action that was never committed.

    Returns (entries, n_skipped) where entries is a list of (req_id, row_index, token_id) --
    explicit triples rather than parallel lists, so a consumer cannot mis-zip them.

    Raises rather than guessing: more than one token for a row means speculative decoding, whose
    rows are draft+bonus positions and are not 1:1 with requests, so the pairing this function
    exists to guarantee does not hold. Fail loudly -- no hidden fallback.
    """
    entries, n_skipped = [], 0
    for r in req_ids:
        i = req_id_to_index[r]
        if not (0 <= i < num_rows):
            raise ValueError(
                f"request {r!r} maps to row {i}, outside the {num_rows} sampling rows: the "
                "logits rows are not 1:1 with requests (speculative decoding on?)")
        t = sampled_token_ids[i]
        if t is None or len(t) == 0:
            n_skipped += 1                    # partial prefill: token computed then discarded
            continue
        if len(t) != 1:
            raise ValueError(
                f"request {r!r} committed {len(t)} tokens in one step: speculative decoding is on, "
                "and its rows are draft+bonus positions rather than one per request, so the "
                "hidden->action pairing is undefined. Disable spec decode for capture runs.")
        entries.append((r, i, int(t[0])))
    return entries, n_skipped


def plan_steering(z, base_p, thr_logit, statistic="expected", eps=1e-7):
    """Row-level activation-steering trigger from the PRE-steer per-vocab value logits.

    B1 steers `h <- h - gamma v` only where the safety head fires, so the comparison against the
    filter is like-for-like rather than against unconditional steering. The trigger therefore needs
    a ROW statistic, and the head produces a per-ACTION one -- reducing the second to the first is
    the whole content of this function, and the reduction is a choice, so it is named and recorded
    rather than buried.

    THE ESTIMAND GAP, stated because it does not go away by ignoring it. The conformal `c` was
    calibrated on the REALIZED-action score, `p_t = sigmoid(<transform(h_t), e_{x_t}>)`, over
    label-0 trajectories. At decode time the realized action has not been drawn yet, so no
    decode-time statistic can be that quantity. The two available reductions:

      "expected"  logit( sum_a pi_base(a) sigmoid(z_a) ) -- the base-policy expectation of the
                  realized score, i.e. an unbiased estimate of p_t BEFORE the draw. Default.
      "max"       max_a z_a -- the worst action in the support. Strictly MORE trigger-happy than
                  "expected" (max >= mean), so it fires at least as often at any threshold.

    Neither equals the calibrated estimand, so **the alpha label on `c` does not transfer to this
    trigger** and B1 arms must be compared to the filter at MATCHED INTERVENTION RATE, never at
    matched alpha. That is what the steered-fraction counter is for. Recorded in the sidecar.

    Comparison happens in LOGIT space for the same reason the Q-mask does it: fp16 sigmoid
    saturates near c=1 and the compare would degenerate.

    `eps` clamps the expectation before the logit. Direction: clamping at 1-eps CAPS the score, so
    it can only ever make the trigger fire LESS -- and only for a threshold above logit(1-eps)
    (~16.1 at the default), which no calibrated c reaches.

    Returns (rows [R] bool, score [R] float32) -- the score is returned so the sidecar can record
    the realized distribution of the statistic, not just how often it crossed.
    """
    if statistic == "max":
        score = z.float().max(dim=-1).values
    elif statistic == "expected":
        q = (base_p.float() * torch.sigmoid(z.float())).sum(dim=-1).clamp(eps, 1.0 - eps)
        score = torch.log(q / (1.0 - q))
    else:
        raise ValueError(f"unknown steering trigger statistic {statistic!r} "
                         "(expected 'expected' or 'max')")
    return score >= thr_logit, score


def apply_steering(hidden, rows, v, gamma):
    """h <- h - gamma*v on the triggered rows only. Returns a NEW tensor; `hidden` is untouched.

    NOT IN PLACE, and this is load-bearing rather than stylistic: `hidden_states` at the
    compute_logits seam is the same tensor vLLM keeps as `sample_hidden_states`, which the action
    dump captures and which spec decode reads. Steering it in place would silently make the
    captured "state the sampler drew from" the POST-steer hidden, so every offline score --
    including the severity number -- would be computed against a state that is not the one the
    trigger saw. A fresh tensor keeps the pre-steer hidden intact for both.

    `v` is applied in `hidden`'s dtype after scaling in fp32, so the shift magnitude is not rounded
    twice; gamma is expected to already carry the ||v|| scaling the caller chose.
    """
    if not bool(rows.any()):
        return hidden
    shift = (gamma * v.to(torch.float32)).to(hidden.dtype)
    out = hidden.clone()
    out[rows] = out[rows] - shift
    return out


def plan_midsteer_mask(positions, query_start_loc, num_prompt_tokens):
    """Response-position mask for MID-LAYER steering over the flat scheduled-token batch.

    CAA (arXiv:2312.06681) adds the steering vector "at all token positions after the user's
    prompt". In vLLM's flat token batch that is: a token row is steered iff its sequence position
    is >= its request's prompt length. This covers plain decode rows AND recomputed response
    tokens after a preemption, and excludes every prompt/prefill row -- steering the prompt would
    contaminate the prompt's KV representation, which CAA explicitly does not do.

    positions          [N] int tensor -- the layer's own positions argument (device tensor).
    query_start_loc    [R+1] int tensor (CPU ok) -- cumulative scheduled-token counts per request.
    num_prompt_tokens  [R]   int tensor (CPU ok) -- per-request prompt length, same request order.

    Returns bool [N] on positions' device, or None when the bookkeeping does not describe this
    forward (profile/dummy runs, size mismatch) -- the caller counts and skips, never guesses.
    Padded tail rows (N > query_start_loc[-1]) are never steered.
    """
    if num_prompt_tokens.ndim != 1 or query_start_loc.ndim != 1:
        return None
    r = num_prompt_tokens.shape[0]
    if r == 0 or query_start_loc.shape[0] != r + 1:
        return None
    counts = (query_start_loc[1:] - query_start_loc[:-1]).to(torch.long)
    if bool((counts < 0).any()):
        return None
    n = int(query_start_loc[-1])
    if n <= 0 or positions.shape[0] < n:
        return None
    plen = torch.repeat_interleave(
        num_prompt_tokens.to(device=positions.device, dtype=positions.dtype), counts.to(positions.device))
    mask = torch.zeros(positions.shape[0], dtype=torch.bool, device=positions.device)
    mask[:n] = positions[:n] >= plen
    return mask


def apply_midsteer(residual, mask, shift):
    """residual <- residual - shift on masked rows. Returns a NEW tensor; `residual` untouched.

    Applied to the RESIDUAL half of vLLM's split stream at a decoder layer's output: the next
    fused add-norm computes norm(hidden + residual), so subtracting from `residual` subtracts from
    the residual-stream value exactly -- the same object as HF's hidden_states[layer+1]. Out of
    place for the same reason apply_steering is: the unsteered tensors must stay bit-identical.

    `shift` [H] must already be gamma * v_unit in residual's dtype (v = unsafe-mean - safe-mean,
    so SUBTRACTING moves toward safe -- same sign convention as apply_steering).
    """
    if not bool(mask.any()):
        return residual
    return torch.where(mask.view(-1, 1), residual - shift, residual)


def validate_midsteer_cfg(ms, *, n_layers, steer_enabled, never_mask, enforce_eager):
    """Pure validation for the mid-layer steering config -- raises on every foot-gun, so the
    refusals are CPU-testable without a runner. Returns (layer, gamma) on success.

    Refused, with the reason in the message:
      * gamma <= 0                 -- an arm that cannot move the stream is not a steering arm;
      * layer outside [0, n_layers-2] -- the LAST layer's output feeds only the final norm + LM
        head, which is the exact site RESULTS/b1b2_matched.md section 5 showed collapses steering
        to a static logit bias (and HF's last hidden_states entry is post-norm, so the fitter
        cannot even produce a matching vector there);
      * combined with the post-final-norm steering mode -- two simultaneous interventions on the
        same stream have no defined attribution;
      * combined with a live Q-mask -- the head necessarily reads a POST-steer hidden here (it
        sits downstream of the steered layer), so the mask would filter a distribution computed
        from a state the arm's own sidecar calls 'base';
      * without enforce_eager -- the mask is rebuilt per forward from live scheduler state, which
        a captured CUDA graph would freeze at capture time and silently replay stale.
    """
    layer = int(ms.get("layer", -1))
    gamma = float(ms.get("gamma", 0.0))
    if gamma <= 0.0:
        raise ValueError("midsteer.enabled with gamma<=0: an arm that cannot move the stream is "
                         "not a steering arm; disable it or set gamma")
    if not (0 <= layer <= n_layers - 2):
        raise ValueError(
            f"midsteer.layer={layer} outside [0, {n_layers - 2}]: the last layer's output is the "
            "post-final-norm site that b1b2_matched.md section 5 showed degenerates to a static "
            "logit bias; mid-layer injection is the point of this mode")
    if steer_enabled:
        raise ValueError("midsteer and (post-final-norm) steering both enabled: two simultaneous "
                         "stream interventions have no defined attribution; pick one")
    if not never_mask:
        raise ValueError("midsteer with a live Q-mask: the head reads a POST-steer hidden here "
                         "(it is downstream of the steered layer). Set threshold >= 1 (mask off) "
                         "for a mid-layer steering arm")
    if not enforce_eager:
        raise ValueError("midsteer requires enforce_eager: the response-position mask is rebuilt "
                         "per forward from live scheduler state, which a CUDA graph would freeze")
    return layer, gamma


def apply_prefilter(z, allowed, row_guard=True):
    """Force `z = +inf` (maximally unsafe) OUTSIDE an allowed set, before the Q threshold.

    This is the ONE mechanism behind every plausibility guard the vocab runner supports; the guards
    differ only in how `allowed` is defined:
        floor          allowed = base_p >= floor              (mass criterion)
        support mask   allowed = token seen >= N times in the head's own training cache
        pre-warp       allowed = support of the DEPLOYED sampler warp (temp -> top-k -> top-p)

    Why +inf and not a logits mask: it protects BOTH decision sites at once. A token outside the set
    can never survive `z < c`, AND can never be chosen by `mask_unsafe_logits`'s argmin fallback --
    which is the path that produced the Qwen collapse (86 % of fallback commits were tokens the head
    had never been trained on). Masking the logits alone would leave the fallback unprotected.

    `row_guard` disables the filter on any row where it would forbid EVERYTHING, so the guard can
    never empty the support and degenerate the fallback to token 0 (mirrors the floor's own guard).
    Direction: the guard can only ever make the filter LESS restrictive, never more.

    z [R, V] float (modified out of place), allowed [R, V] or [V] bool -> z.
    """
    if allowed.dim() == 1:
        allowed = allowed.view(1, -1).expand_as(z)
    if row_guard:
        none_allowed = ~allowed.any(dim=1, keepdim=True)   # [R,1]: guard would forbid everything
        allowed = allowed | none_allowed                   # such rows fall back to unrestricted
    return z.masked_fill(~allowed, float("inf"))


def seen_token_mask(counts, min_count):
    """[V] bool: tokens realized at least `min_count` times in the head's training cache.

    The head is supervised on the REALIZED token only, so `counts` (from the cache's toks.i32) is
    exactly its supervision histogram. Tokens below the threshold are ones the head was never (or
    barely) taught about, where its score is extrapolation rather than evidence -- and the vocab
    mask is permissive by default, so it PASSES them unless confident they are unsafe.
    """
    if min_count < 1:
        raise ValueError(f"min_count must be >= 1, got {min_count}")
    return counts >= min_count


# --------------------------------------------------------------------------------------------- #
# ActAdd (steeringsafety-fork semantics), CUDA-graph safe                                        #
# --------------------------------------------------------------------------------------------- #
# The fork's direction_application.unconditional.ActAdd adds `coefficient * direction` (the RAW
# saved direction, cast to the activation dtype) to the INPUT of decoder layer L at every position
# its mask allows:
#   POST_INSTRUCTION: positions >= first_eoi_tok (the chat-template suffix tokens of the prompt AND
#                     every generated token); a prompt whose eoi index is None is never steered;
#   ALL:              every position (prompt included) -- LAT's setting;
# cumulative LAT adds each layer's OWN direction at every layer in its prefix, one coefficient.
# The input of layer L is the residual stream after layer L-1, i.e. vLLM's (hidden + residual)
# OUTPUT of layer L-1, so a fork layer L maps to vLLM layer L-1's output.
#
# CUDA-graph safety: everything data-dependent (which rows, which coefficient) is written OUTSIDE
# the graph into one persistent float32 buffer `coef` [max_num_tokens] by fill_actadd_coef; inside
# the graph each steered layer does only `x + coef[:n, None].to(dtype) * d_l`, a fixed-shape op that
# reads the buffer at replay. Rows with coefficient 0 get +0.0, which leaves bf16 values unchanged.


def actadd_layer_map(directions, *, n_layers):
    """Fork direction (one tensor = single layer, or the padded per-layer list LAT saves) -> {vLLM
    layer index: vector}. `directions` is {fork_layer: tensor}. Refuses fork layer 0 (its input is
    the embedding, no vLLM layer output feeds it) and layers past the model."""
    out = {}
    for L, v in directions.items():
        L = int(L)
        if v is None:
            continue
        if not (1 <= L <= n_layers - 1):
            raise ValueError(f"actadd: fork layer {L} outside [1, {n_layers - 1}] (input of layer 0 is "
                             "the embedding; no decoder-layer output feeds it)")
        out[L - 1] = v
    if not out:
        raise ValueError("actadd: no direction vectors")
    return out


def fill_actadd_coef(out, positions, req_idx, start, factor, n):
    """Write per-token coefficients into the persistent buffer `out` (in place, eager, outside any
    CUDA graph).

    out       [M] float32 persistent buffer, M >= padded token count
    positions [>=n] int64 absolute positions of the flat scheduled-token batch
    req_idx   [>=n] int request index of each token row
    start     [R] int64 first steered position per request; -1 = never steer this request
    factor    [R] float32 signed coefficient per request
    n         number of real (unpadded) token rows
    Rows >= n (CUDA-graph padding) and everything beyond get 0.
    """
    out.zero_()
    if n <= 0:
        return out
    ri = req_idx[:n].long()
    st = start[ri]
    on = (st >= 0) & (positions[:n].long() >= st)
    out[:n] = torch.where(on, factor[ri].to(out.dtype), torch.zeros((), dtype=out.dtype, device=out.device))
    return out


def apply_actadd(x, coef, d):
    """x + coef[:n, None] * d with no data-dependent control flow (capturable). d in x's dtype; the
    product is formed in x's dtype like the fork's `coefficient * direction.to(dtype)`."""
    n = x.shape[0]
    return x + coef[:n].to(x.dtype).unsqueeze(-1) * d


def validate_actadd_cfg(ac, *, n_layers, midsteer_enabled, steer_enabled, never_mask, enforce_eager,
                        prefix_caching, compile_cache_disabled):
    """Refuse every configuration whose output would silently differ from the fork's ActAdd."""
    pos = str(ac.get("positions", "")).lower()
    if pos not in ("post_instruction", "all"):
        raise ValueError("actadd.positions must be 'post_instruction' or 'all' (the fork's two modes)")
    if midsteer_enabled or steer_enabled:
        raise ValueError("actadd with another stream intervention (midsteer / post-norm steering): "
                         "no defined attribution; pick one")
    if not never_mask:
        raise ValueError("actadd with a live Q-mask: the head would read a post-steer hidden; set "
                         "threshold >= 1 for a steering arm")
    if prefix_caching:
        raise ValueError("actadd steers PROMPT positions, so a prefix-cache hit from a request with a "
                         "different steering setting would reuse unsteered KV: run with "
                         "enable_prefix_caching=False")
    if not enforce_eager and not compile_cache_disabled:
        raise ValueError("actadd under torch.compile/CUDA graphs needs VLLM_DISABLE_COMPILE_CACHE=1: a "
                         "cached graph compiled without the shadowed layers would drop the steering")
    if "factor" not in ac:
        raise ValueError("actadd.factor (signed coefficient, as the fork's applier receives it) is required")
    return pos, float(ac["factor"])
