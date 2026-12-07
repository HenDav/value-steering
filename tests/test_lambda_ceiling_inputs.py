"""The lambda ceiling must be driven by the minimum over states AND candidates.

lambda_ceiling(v) = log(1 + 1/(-v)) is the largest lambda for which the tilt numerator
1 + (w-1)*V + (w-1)*A stays non-negative. Feeding it only the candidate minimum reported inf
for three heads whose visited-state minimum was negative, so an eval swept lambda past the
ceiling and sampled from a clamped object that is not a distribution.

The four rows are the values the AAC heads actually reported during training.
"""
import math

import pytest

from value_steer.advantage import lambda_ceiling

# head: (min_V over visited states, vocab_min_V over candidates)
REAL = {
    "noprompt": (0.3376, 0.5089),
    "wr0.0":    (-0.6251, 0.3209),
    "wr0.1":    (-0.4443, 0.3673),
    "wr1.0":    (-0.3776, 0.2930),
}


def test_non_negative_minimum_means_no_ceiling():
    assert lambda_ceiling(0.5) == math.inf
    assert lambda_ceiling(0.0) == math.inf


@pytest.mark.parametrize("head", sorted(REAL))
def test_state_minimum_can_bind_when_candidate_minimum_does_not(head):
    mv, vm = REAL[head]
    correct = lambda_ceiling(min(mv, vm))
    candidate_only = lambda_ceiling(vm)
    if mv < 0:
        assert candidate_only == math.inf, "the old call reported no ceiling"
        assert math.isfinite(correct), f"{head}: the state minimum must bind"
        assert 0.9 < correct < 1.4, f"{head}: expected a ceiling near 1, got {correct}"
    else:
        assert correct == candidate_only == math.inf


def test_the_eval_swept_past_three_ceilings():
    """Regression: lambda=2.0 arms were generated for every wr head."""
    over = [h for h, (mv, vm) in REAL.items() if lambda_ceiling(min(mv, vm)) < 2.0]
    assert sorted(over) == ["wr0.0", "wr0.1", "wr1.0"]
    # wr0.0 was already past its ceiling at lambda=1.0
    assert lambda_ceiling(min(*REAL["wr0.0"])) < 1.0


def test_ceiling_is_monotone_in_the_minimum():
    """More negative minimum -> tighter ceiling."""
    vs = [-0.1, -0.3776, -0.6251, -2.0]
    cs = [lambda_ceiling(v) for v in vs]
    assert cs == sorted(cs, reverse=True), cs
