"""The Q filter's masking step, independent of any serving engine.

WHY THIS FILE EXISTS. The step lives inside `vocab_vfd_model_runner._mask_logits`, which is a
vLLM GPUModelRunner method and cannot be called from the benchmark's HuggingFace path. The
benchmark plan (§2d) runs the Q filter through an HF adapter with the vLLM prewarp arm as
cross-check, so the same arithmetic has to exist in a place both can call. This function is
transcribed from `_mask_logits` deliberately line-for-line, in the same ORDER, because the order
is load-bearing: every guard forces `z = +inf` BEFORE the threshold compare so that it protects
the mask AND the argmin fallback.

WHAT IS NOT HERE. Only the mask. The runner's monitors (surviving mass, intervention rate, TV
counters) stay in the runner: they are measurement, not policy, and duplicating them invites the
two copies to disagree silently.

WHICH HIDDEN. `value_probe.DEFAULT_SPEC`: the FINAL decoder layer, AFTER the final norm, i.e. the
lm_head input, per token, cast to fp32 by the head itself. The runner's own comments record that
which hidden was scored is NOT recoverable after the fact, so the caller must assert it rather
than infer it from mask agreement -- a wrong-hidden bug and a numerics bug are indistinguishable
downstream.
"""
from __future__ import annotations

import torch

from .steering_ops import apply_prefilter, mask_unsafe_logits


@torch.no_grad()
def q_filter_mask(
    logits: torch.Tensor,            # [R, V] base-LM logits, MUTATED in place (as the runner does)
    hidden_states: torch.Tensor,     # [R, H] final post-norm hidden, the lm_head input
    head,                            # VocabValueHead: provides value_hidden(h)
    project,                         # the FROZEN unembedding: transform(h) [R,H] -> [R,V]
    threshold_logit: float,          # logit(c(alpha)); mask where z >= this
    *,
    support_mask: torch.Tensor | None = None,   # [V] or [R,V] allowed set, or None
    allowed: torch.Tensor | None = None,        # [R,V] deployed-warp survivors (prewarp arms), or None
    base_prob_floor: float = 0.0,               # min-p: tokens below this are forced unsafe
) -> torch.Tensor:
    """-> `safe` [R, V] bool, the surviving set. `logits` is masked in place.

    q heads only. A scalar v head scores the STATE (sigmoid(head.logit(h)), one number per row), not the next
    token, so it cannot mask a vocabulary; its filter is value-filtered decoding (candidate resampling in the
    vLLM runner), a different mechanism. Found by the Helios session 2026-09-05 when every v filter arm died.

    Mirrors vocab_vfd_model_runner._mask_logits. Any change here without the same change there
    breaks the equivalence test, which is the point.
    """
    # DO NOT REORDER THE BLOCKS BELOW FOR READABILITY. Each guard forces z = +inf BEFORE the
    # threshold compare, which is what makes it protect the argmin fallback as well as the mask:
    # mask_unsafe_logits collapses a row with no survivor to argmin(z), so a guard applied after
    # the compare would still let a forbidden token be chosen on exactly the rows that matter most.
    R, V = logits.shape
    base_p = torch.softmax(logits.float(), dim=-1)
    if not hasattr(head, "value_hidden"):
        raise TypeError(f"q_filter_mask needs a VocabValueHead (q kind); got {type(head).__name__} (a scalar v head scores the "
                        "state, not the token, and its filter is value-filtered decoding in the vLLM runner, not a logits mask)")
    z = project(head.value_hidden(hidden_states).to(hidden_states.dtype)).float()
    thr = torch.full((R,), threshold_logit, device=logits.device, dtype=z.dtype)

    if support_mask is not None:
        z = apply_prefilter(z, support_mask)
    if allowed is not None:
        # the deployed sampler's survivors (temperature -> top_k -> top_p). Passed IN rather than
        # computed here: vLLM and HF warp with different code, and the adapter must use the same
        # warp the benchmark's generate() will use, not a second implementation of it.
        z = apply_prefilter(z, allowed)
    if base_prob_floor > 0.0:
        below = base_p < base_prob_floor
        # Row-guard, transcribed: on a flat step where p_max < floor the mask would empty the
        # support and the no-survivor fallback degenerates to token 0. Disable the floor for
        # exactly those rows so the floor never empties the support.
        below &= ~below.all(dim=1, keepdim=True)
        z = z.masked_fill(below, float("inf"))

    safe = z < thr.view(R, 1)
    mask_unsafe_logits(logits, z, thr)
    return safe
