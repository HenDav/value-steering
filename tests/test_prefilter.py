# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the unified plausibility-guard mechanism (steering_ops.apply_prefilter).

Context (RESULTS/qwen_topk_vs_floor.md): the per-vocab Q mask is PERMISSIVE BY DEFAULT -- it removes
a token only where the head is confident it is unsafe -- so on the ~77 % of vocabulary the head was
never supervised on it passes them, and `mask_unsafe_logits`'s argmin fallback then commits one on
86 % of no-survivor rows. Every guard (floor / training-support / pre-warp) is the same fix: force
z=+inf outside an allowed set so those tokens can be neither a survivor NOR the fallback. These
tests pin exactly that, since a guard that protected only the mask would leave the collapse path open.
"""
import pytest
import torch

from value_steer.steering_ops import apply_prefilter, mask_unsafe_logits, seen_token_mask


def test_outside_allowed_becomes_plus_inf():
    z = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    allowed = torch.tensor([[True, False, True, False]])
    out = apply_prefilter(z, allowed)
    assert out[0, 0] == 0.0 and out[0, 2] == 2.0
    assert torch.isinf(out[0, 1]) and out[0, 1] > 0
    assert torch.isinf(out[0, 3]) and out[0, 3] > 0


def test_input_not_mutated():
    z = torch.zeros(1, 4); keep = z.clone()
    apply_prefilter(z, torch.tensor([[True, False, False, False]]))
    assert torch.equal(z, keep), "prefilter must not modify the caller's z in place"


def test_blocks_the_fallback_path_not_just_the_mask():
    """THE point of +inf. A forbidden token must never be the argmin-safest fallback either --
    that path is what produced the Qwen collapse."""
    # token 3 looks safest to the head (lowest z) but is outside the allowed set
    z = torch.tensor([[5.0, 6.0, 7.0, -9.0]])
    allowed = torch.tensor([[True, True, True, False]])
    zf = apply_prefilter(z, allowed)
    logits = torch.zeros(1, 4)
    # threshold below every real score -> no survivor -> argmin fallback fires
    mask_unsafe_logits(logits, zf, torch.tensor([-100.0]))
    assert logits[0].argmax().item() == 0, "fallback must pick the safest ALLOWED token, not token 3"


def test_row_guard_lets_a_fully_forbidden_row_through():
    z = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    allowed = torch.tensor([[False, False], [True, False]])   # row 0 forbids everything
    out = apply_prefilter(z, allowed, row_guard=True)
    assert torch.equal(out[0], z[0]), "row guard: an all-forbidden row must be left unrestricted"
    assert torch.isinf(out[1, 1]), "other rows still filtered"


def test_row_guard_off_forbids_everything():
    z = torch.tensor([[1.0, 2.0]])
    out = apply_prefilter(z, torch.tensor([[False, False]]), row_guard=False)
    assert torch.isinf(out).all()


def test_vector_allowed_broadcasts_over_rows():
    """The training-support mask is a single [V] vector shared by every row."""
    z = torch.zeros(3, 4)
    out = apply_prefilter(z, torch.tensor([True, False, True, False]))
    assert out.shape == (3, 4)
    assert torch.isinf(out[:, 1]).all() and (out[:, 0] == 0).all()


def test_seen_token_mask_thresholds_counts():
    counts = torch.tensor([0, 1, 3, 4, 100])
    assert seen_token_mask(counts, 1).tolist() == [False, True, True, True, True]
    assert seen_token_mask(counts, 4).tolist() == [False, False, False, True, True]
    with pytest.raises(ValueError):
        seen_token_mask(counts, 0)


def test_guards_compose_as_intersection():
    """Two guards applied in sequence == the intersection of their allowed sets, so combining
    (e.g. support mask AND pre-warp) can only ever be more restrictive, never less."""
    z = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    a1 = torch.tensor([[True, True, False, False]])
    a2 = torch.tensor([[True, False, True, False]])
    seq = apply_prefilter(apply_prefilter(z, a1), a2)
    both = apply_prefilter(z, a1 & a2)
    assert torch.equal(seq, both)


# --------------------------------------------------------------------------- #
# init-ordering trap: a guard that only fires on the first arm that uses it    #
# --------------------------------------------------------------------------- #
def test_config_checks_read_only_assigned_attributes():
    """The prewarp/runner_top_p consistency check READS runner_top_p, so it must be placed AFTER
    that assignment in __init__. It was originally written above it: `self.prewarp and ...`
    short-circuits whenever prewarp is off, so the whole suite passed while the check would have
    raised AttributeError at engine init on the FIRST prewarp arm -- after a queue wait, on exactly
    the arms it exists to protect. Same shape as the arch=None trap.

    Reads the SOURCE rather than importing: the runner imports vLLM, which the CPU-only test
    environment does not have, and the ordering is what actually broke.
    """
    import os
    src = open(os.path.join(os.path.dirname(__file__), "..", "value_steer",
                            "vocab_vfd_model_runner.py")).read().split("\n")

    def first(pred):
        return next((i for i, l in enumerate(src) if pred(l)), None)

    assign_rtp = first(lambda l: "self.runner_top_p: float" in l)
    assign_pw = first(lambda l: "self.prewarp: bool" in l)
    read = first(lambda l: "if self.prewarp and self.runner_top_p" in l
                 and not l.strip().startswith("#"))
    assert assign_rtp is not None, "runner_top_p assignment not found"
    assert assign_pw is not None, "prewarp assignment not found"
    assert read is not None, "prewarp/runner_top_p consistency check not found"
    assert read > assign_rtp, "check runs BEFORE runner_top_p is assigned (AttributeError on prewarp arms)"
    assert read > assign_pw, "check runs BEFORE prewarp is assigned"
