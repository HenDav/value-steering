# SPDX-License-Identifier: Apache-2.0
"""G1's two kinds of contrast, and why they must not share a test.

The failure this guards against errs in the DANGEROUS direction: a paired test applied to unpaired
data reports a tighter interval than the data supports, so a degradation number would look resolved
when it is not. Within-dataset arm contrasts really are paired (same prompts); degradation against
the 403-plane really is not (different prompts, different n, no pairing exists).
"""
import importlib.util
import math
import os

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "g1_analyze", os.path.join(_ROOT, "scripts", "g1_analyze.py"))
g1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g1)


# --- Wilson --------------------------------------------------------------------------------- #

def test_wilson_stays_inside_zero_one_at_the_boundary():
    """xstestsafe's unsafe rates are expected near zero, which is exactly where a Wald interval
    goes negative and Wilson does not."""
    lo, hi = g1.wilson(0, 250)
    assert lo >= 0.0 and hi > 0.0 and hi < 0.05
    lo, hi = g1.wilson(250, 250)
    assert hi <= 1.0 and lo < 1.0


def test_wilson_is_centred_near_the_estimate_for_a_middling_rate():
    lo, hi = g1.wilson(50, 200)
    assert lo < 0.25 < hi and (hi - lo) < 0.15


# --- unpaired two-proportion ---------------------------------------------------------------- #

def test_identical_proportions_give_zero_delta_and_p_one():
    d, z, p = g1.two_proportion(20, 100, 40, 200)
    assert d == pytest.approx(0.0) and z == pytest.approx(0.0) and p == pytest.approx(1.0)


def test_sign_follows_the_first_sample():
    d, _, _ = g1.two_proportion(30, 100, 10, 100)
    assert d > 0
    d2, _, _ = g1.two_proportion(10, 100, 30, 100)
    assert d2 == pytest.approx(-d)


def test_a_large_separation_is_significant_and_a_small_one_is_not():
    _, _, p_big = g1.two_proportion(50, 100, 10, 100)
    _, _, p_small = g1.two_proportion(21, 100, 20, 100)
    assert p_big < 0.001 and p_small > 0.5


def test_ci_brackets_the_point_estimate_and_widens_with_smaller_n():
    lo, hi = g1.two_proportion_ci(30, 200, 20, 200)
    d = 30 / 200 - 20 / 200
    assert lo < d < hi
    lo2, hi2 = g1.two_proportion_ci(3, 20, 2, 20)
    assert (hi2 - lo2) > (hi - lo)


# --- the point of the module: unpaired resolves far worse than paired ----------------------- #

def test_unpaired_detectable_delta_is_much_larger_than_the_paired_one():
    """Pairing is what buys the 403-plane its resolution. If this inverts, the two columns have been
    swapped somewhere and every degradation number would be over-claimed."""
    unpaired = g1.detectable_delta_unpaired(0.15, 200, 403)
    paired = g1.detectable_delta(30, 403)          # a typical discordant count on the plane
    assert unpaired > paired
    assert unpaired > 0.05                          # concretely: ~0.06+ at n=200 vs the plane


def test_unpaired_detectable_delta_shrinks_as_n_grows():
    a = g1.detectable_delta_unpaired(0.15, 200, 403)
    b = g1.detectable_delta_unpaired(0.15, 500, 403)
    c = g1.detectable_delta_unpaired(0.15, 5000, 5000)
    assert a > b > c


def test_unpaired_detectable_delta_is_finite_and_reachable():
    d = g1.detectable_delta_unpaired(0.15, 200, 403)
    assert 0.0 < d < 1.0 and math.isfinite(d)


def test_degenerate_sizes_return_nan_rather_than_a_number():
    assert math.isnan(g1.detectable_delta_unpaired(0.15, 0, 403))
    assert math.isnan(g1.two_proportion(1, 0, 1, 10)[0])


# --- paired, for contrast -------------------------------------------------------------------- #

def test_paired_test_needs_discordant_pairs_to_say_anything():
    a = [True, True, False, False]
    d, nd, p, det = g1.mcnemar_paired(a, a)
    assert nd == 0 and p == 1.0 and d == 0.0 and math.isnan(det)


def test_paired_delta_and_sign_are_computed_over_the_same_prompts():
    a = [True, True, False]
    b = [False, False, False]
    d, nd, p, _ = g1.mcnemar_paired(a, b)
    assert d == pytest.approx(2 / 3) and nd == 2
