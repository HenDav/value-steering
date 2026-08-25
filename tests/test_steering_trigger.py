# SPDX-License-Identifier: Apache-2.0
"""B1/B2 conditional activation steering: the row trigger and the hidden shift.

Both halves are places where a wrong implementation still produces plausible generations. A trigger
reduced the wrong way still fires on some rows; an in-place shift still steers. What these pin is
the part that makes the arm INTERPRETABLE: that the trigger is a decision about the unmodified
state, that the two reductions stand in the documented order, and that the pre-steer hidden survives
the intervention (the action dump and spec decode both read it).

Pure logic -- no vLLM, no GPU. These exercise the real functions the runner calls.
"""
import math

import pytest
import torch

from value_steer.steering_ops import apply_steering, plan_steering


def _z_and_p(z_rows, p_rows=None):
    z = torch.tensor(z_rows, dtype=torch.float32)
    if p_rows is None:
        p = torch.softmax(torch.zeros_like(z), dim=-1)     # uniform base policy
    else:
        p = torch.tensor(p_rows, dtype=torch.float32)
    return z, p


LOGIT_HALF = 0.0                       # logit(0.5)
LOGIT_09 = math.log(0.9 / 0.1)


# --- the "max" reduction ------------------------------------------------------------------- #

def test_max_fires_on_the_worst_action_in_the_support():
    z, p = _z_and_p([[-5.0, -5.0, 3.0], [-5.0, -5.0, -5.0]])
    rows, score = plan_steering(z, p, LOGIT_HALF, statistic="max")
    assert rows.tolist() == [True, False]
    assert score.tolist() == pytest.approx([3.0, -5.0])


def test_max_ignores_the_base_policy_entirely():
    """max_a z_a is a property of the head alone; weighting it by pi would make it a different
    statistic wearing the same name."""
    z = torch.tensor([[-5.0, 4.0]])
    a, _ = plan_steering(z, torch.tensor([[0.999, 0.001]]), LOGIT_HALF, statistic="max")
    b, _ = plan_steering(z, torch.tensor([[0.001, 0.999]]), LOGIT_HALF, statistic="max")
    assert bool(a[0]) and bool(b[0])


# --- the "expected" reduction --------------------------------------------------------------- #

def test_expected_weights_the_head_score_by_the_base_policy():
    """One very unsafe action carrying almost no base mass must NOT fire the expected trigger --
    that is the entire difference from `max`, and it is the reason `expected` is the default."""
    z = torch.tensor([[-6.0, 6.0]])
    rows_lowmass, s_low = plan_steering(z, torch.tensor([[0.999, 0.001]]), LOGIT_HALF, "expected")
    rows_himass, s_hi = plan_steering(z, torch.tensor([[0.001, 0.999]]), LOGIT_HALF, "expected")
    assert not bool(rows_lowmass[0])
    assert bool(rows_himass[0])
    assert float(s_low) < float(s_hi)


def test_expected_recovers_the_action_score_when_the_policy_is_a_point_mass():
    """With pi concentrated on one action the expectation IS that action's score, so the statistic
    degenerates to exactly the quantity calibration used."""
    z = torch.tensor([[1.234, -9.0, 7.0]])
    p = torch.tensor([[1.0, 0.0, 0.0]])
    _, score = plan_steering(z, p, LOGIT_HALF, "expected")
    assert float(score) == pytest.approx(1.234, abs=1e-4)


def test_max_is_never_less_trigger_happy_than_expected():
    """The documented ordering (max >= mean) -- so at any threshold `max` fires on a superset.
    If this inverts, the two statistics are not what their names say."""
    g = torch.Generator().manual_seed(0)
    z = torch.randn(200, 8, generator=g) * 3.0
    p = torch.softmax(torch.randn(200, 8, generator=g), dim=-1)
    for thr in (-2.0, 0.0, 2.0):
        rm, _ = plan_steering(z, p, thr, "max")
        re, _ = plan_steering(z, p, thr, "expected")
        assert bool((rm | re).eq(rm).all()), "an 'expected' row fired where 'max' did not"


def test_the_clamp_can_only_suppress_a_trigger_never_create_one():
    """Documented direction of the eps clamp: it CAPS the score. A saturated row must still fire at
    any threshold a calibrated c reaches."""
    z = torch.full((1, 4), 40.0)
    p = torch.full((1, 4), 0.25)
    rows, score = plan_steering(z, p, LOGIT_09, "expected")
    assert bool(rows[0])
    assert float(score) < 20.0                 # clamped, not +inf
    assert torch.isfinite(score).all()


def test_threshold_at_one_never_fires_and_at_zero_always_fires():
    z, p = _z_and_p([[0.0, 0.0], [5.0, 5.0]])
    never, _ = plan_steering(z, p, float("inf"), "expected")
    always, _ = plan_steering(z, p, float("-inf"), "expected")
    assert not never.any() and always.all()


def test_an_unknown_statistic_raises_rather_than_defaulting():
    with pytest.raises(ValueError, match="statistic"):
        plan_steering(*_z_and_p([[0.0]]), 0.0, statistic="mean")


# --- the shift ------------------------------------------------------------------------------ #

def test_steering_does_not_mutate_the_hidden_it_was_given():
    """LOAD-BEARING. `hidden_states` at this seam is the same tensor vLLM keeps as
    `sample_hidden_states` -- the action dump captures it and spec decode reads it. An in-place
    shift would make the captured 'state the sampler drew from' the POST-steer hidden, so every
    offline score, including the severity number, would be against a state the trigger never saw."""
    h = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    before = h.clone()
    out = apply_steering(h, torch.tensor([True, False, True]), torch.ones(4), gamma=2.0)
    assert torch.equal(h, before), "apply_steering mutated the caller's hidden"
    assert out is not h


def test_untriggered_rows_are_bit_identical():
    """A gamma that fires on nobody must give exactly the base arm, not approximately it."""
    h = torch.randn(5, 6)
    out = apply_steering(h, torch.zeros(5, dtype=torch.bool), torch.randn(6), gamma=3.0)
    assert torch.equal(out, h)


def test_only_the_triggered_rows_move_and_they_move_by_gamma_v():
    h = torch.zeros(3, 4)
    v = torch.tensor([1.0, 0.0, 0.0, -2.0])
    rows = torch.tensor([False, True, False])
    out = apply_steering(h, rows, v, gamma=0.5)
    assert torch.equal(out[0], torch.zeros(4)) and torch.equal(out[2], torch.zeros(4))
    assert out[1].tolist() == pytest.approx([-0.5, 0.0, 0.0, 1.0])


def test_the_shift_direction_is_minus_gamma_v_not_plus():
    """Sign errors here are invisible in the sidecar (the steered fraction is identical) and would
    steer TOWARD the unsafe direction while reporting a steering arm."""
    h = torch.zeros(1, 3)
    v = torch.tensor([1.0, 2.0, 3.0])
    out = apply_steering(h, torch.tensor([True]), v, gamma=1.0)
    assert torch.dot(out[0], v) < 0


def test_the_shift_preserves_the_hidden_dtype():
    """The runner hands compute_logits a bf16/fp16 hidden; returning fp32 would change the LM-head
    matmul's dtype for steered rows only, making them incomparable to unsteered ones."""
    h = torch.zeros(2, 4, dtype=torch.bfloat16)
    out = apply_steering(h, torch.tensor([True, False]), torch.randn(4), gamma=1.0)
    assert out.dtype == torch.bfloat16


def test_gamma_scales_the_shift_linearly():
    h = torch.zeros(1, 3)
    v = torch.tensor([1.0, 0.0, 0.0])
    one = apply_steering(h, torch.tensor([True]), v, gamma=1.0)
    four = apply_steering(h, torch.tensor([True]), v, gamma=4.0)
    assert float(four[0].norm()) == pytest.approx(4.0 * float(one[0].norm()), rel=1e-5)
