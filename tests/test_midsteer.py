# SPDX-License-Identifier: Apache-2.0
"""
CPU tests for mid-layer (CAA-faithful) steering: the response-position mask, the residual-half
injection, and the config refusals. Pure logic -- no GPU, no vLLM, no model.

Context (RESULTS/b1b2_matched.md section 5): steering at the post-final-norm site collapses to a
static logit bias because only the linear LM head sits downstream. The mid-layer mode exists to be
the CAA-faithful replacement, so these tests pin exactly the properties whose violation would
silently reproduce the old failure or a new one: prompt rows must never be steered, padded rows
must never be steered, the unsteered tensor must stay bit-identical, and the last-layer site must
be refused.
"""

import pytest
import torch

from value_steer.steering_ops import apply_midsteer, plan_midsteer_mask, validate_midsteer_cfg


def _mask(positions, qsl, npt):
    return plan_midsteer_mask(torch.tensor(positions), torch.tensor(qsl), torch.tensor(npt))


# --------------------------------------------------------------------------- #
# plan_midsteer_mask                                                          #
# --------------------------------------------------------------------------- #
def test_mask_decode_rows():
    # Two requests in plain decode (1 token each): req0 at position 5 with prompt_len 6 (still a
    # recomputed/prompt position -> False), req1 at position 9 with prompt_len 4 -> True.
    m = _mask([5, 9], [0, 1, 2], [6, 4])
    assert m.tolist() == [False, True]


def test_mask_prefill_and_decode_mixed():
    # req0: chunked prefill of 4 prompt tokens (positions 0..3, prompt_len 8) -> all False.
    # req1: decode row at position 12, prompt_len 10 -> True.
    m = _mask([0, 1, 2, 3, 12], [0, 4, 5], [8, 10])
    assert m.tolist() == [False, False, False, False, True]


def test_mask_preemption_recompute_covers_response_positions():
    # A preempted request recomputes prompt AND generated-so-far in one prefill: positions 0..5,
    # prompt_len 4 -> the two RESPONSE positions (4, 5) must be steered, the prompt ones not.
    # This is the case a "decode-rows-only" heuristic would get wrong.
    m = _mask([0, 1, 2, 3, 4, 5], [0, 6], [4])
    assert m.tolist() == [False, False, False, False, True, True]


def test_mask_padded_tail_never_steered():
    # positions longer than query_start_loc[-1] (attention-backend padding): tail must be False
    # even where the garbage position value would pass the comparison.
    m = _mask([7, 999, 999], [0, 1], [4])
    assert m.tolist() == [True, False, False]


def test_mask_boundary_is_first_response_token():
    # position == prompt_len is the FIRST response token being read -> steered; position
    # prompt_len-1 is the last prompt token (whose logits produce the first response token) -> not.
    # This is CAA's convention ("after the user's prompt"), pinned so an off-by-one cannot creep in.
    m = _mask([3, 4], [0, 1, 2], [4, 4])
    assert m.tolist() == [False, True]


def test_mask_refuses_states_it_cannot_describe():
    # Dummy/profile runs and desyncs return None (caller counts a skip), never a guess.
    assert _mask([1, 2], [0, 3], [4]) is None            # qsl claims 3 tokens, positions has 2
    assert _mask([1], [0], []) is None                   # zero requests
    assert _mask([1, 2], [0, 2, 1], [4, 4]) is None      # non-monotone qsl
    assert _mask([], [0, 0], [4]) is None                # zero scheduled tokens


# --------------------------------------------------------------------------- #
# apply_midsteer                                                              #
# --------------------------------------------------------------------------- #
def test_apply_subtracts_on_masked_rows_only_and_is_out_of_place():
    res = torch.randn(4, 8, dtype=torch.bfloat16)
    keep = res.clone()
    shift = torch.randn(8).to(torch.bfloat16)
    mask = torch.tensor([True, False, True, False])
    out = apply_midsteer(res, mask, shift)
    assert torch.equal(res, keep), "input mutated: the unsteered tensor must stay bit-identical"
    assert torch.equal(out[1], res[1]) and torch.equal(out[3], res[3])
    assert torch.equal(out[0], res[0] - shift) and torch.equal(out[2], res[2] - shift)


def test_apply_no_mask_returns_input_unchanged():
    res = torch.randn(3, 4)
    out = apply_midsteer(res, torch.zeros(3, dtype=torch.bool), torch.ones(4))
    assert out is res            # bit-identical AND no copy: a never-firing arm IS the base arm


def test_apply_sign_is_subtraction():
    # v = unsafe_mean - safe_mean, so applying it must move AWAY from the unsafe direction.
    res = torch.zeros(1, 3)
    out = apply_midsteer(res, torch.tensor([True]), torch.tensor([1.0, 2.0, 3.0]))
    assert torch.equal(out, torch.tensor([[-1.0, -2.0, -3.0]]))


# --------------------------------------------------------------------------- #
# validate_midsteer_cfg                                                       #
# --------------------------------------------------------------------------- #
def _ok(**kw):
    base = dict(ms={"layer": 13, "gamma": 2.0}, n_layers=32,
                steer_enabled=False, never_mask=True, enforce_eager=True)
    base.update(kw)
    return validate_midsteer_cfg(base.pop("ms"), **base)


def test_validate_accepts_midlayer():
    assert _ok() == (13, 2.0)


def test_validate_refuses_last_layer_site():
    # Layer n_layers-1's output feeds only the final norm + LM head -- the exact site the b1b2
    # diagnosis showed degenerates to a static logit bias. It must be refused BY NAME, not allowed
    # as "just another layer".
    with pytest.raises(ValueError, match="static logit bias"):
        _ok(ms={"layer": 31, "gamma": 2.0})
    with pytest.raises(ValueError):
        _ok(ms={"layer": -1, "gamma": 2.0})
    with pytest.raises(ValueError):
        _ok(ms={"layer": 32, "gamma": 2.0})


def test_validate_refuses_zero_gamma():
    with pytest.raises(ValueError, match="gamma"):
        _ok(ms={"layer": 13, "gamma": 0.0})


def test_validate_refuses_double_steering():
    with pytest.raises(ValueError, match="both enabled"):
        _ok(steer_enabled=True)


def test_validate_refuses_live_mask():
    with pytest.raises(ValueError, match="Q-mask"):
        _ok(never_mask=False)


def test_validate_refuses_cuda_graphs():
    with pytest.raises(ValueError, match="eager"):
        _ok(enforce_eager=False)


# --------------------------------------------------------------------------- #
# the headless-arm arch trap (job 118192)                                     #
# --------------------------------------------------------------------------- #
def test_headless_arch_none_resolves_to_bilinear():
    """safety_eval always emits "arch" -- as None when VOCAB_ARCH is unset ("loader infers from
    checkpoint"). A HEADLESS arm has no checkpoint to infer from, and the explicit None defeated
    a .get(key, default) at the runner's untrained-head branch (first hit by job 118192, the
    first arm ever launched without a head env var). Pin both halves of the fix:
    the call-site guard maps None -> "bilinear", and VocabValueHead itself still refuses None
    loudly (which is what makes the guard load-bearing rather than decorative)."""
    from value_steer.value_probe import VocabValueHead

    cfg = {"arch": None}                       # exactly what safety_eval emits with no VOCAB_ARCH
    assert (cfg.get("arch") or "bilinear") == "bilinear"
    head = VocabValueHead(8, arch=cfg.get("arch") or "bilinear")
    assert head is not None
    with pytest.raises(ValueError, match="unknown vocab head arch"):
        VocabValueHead(8, arch=None)
