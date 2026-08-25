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
    logits: torch.Tensor, score: torch.Tensor, thresholds: torch.Tensor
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
    if bool(none_safe.any()):
        rows = torch.nonzero(none_safe, as_tuple=False).squeeze(-1)
        safest = score[rows].argmin(dim=1)
        logits[rows] = float("-inf")
        logits[rows, safest] = 0.0
    return logits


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
