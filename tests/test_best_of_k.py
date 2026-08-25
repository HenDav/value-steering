# SPDX-License-Identifier: Apache-2.0
"""B3's selection and headroom bookkeeping.

The scoring is one dot product and is exercised on GPU elsewhere. What is easy to get quietly wrong
-- and is tested here -- is the accounting that turns 16 judged draws into a claim about the head:
which draw gets committed, what the oracle actually is, and what "fraction of the headroom" divides
by. A wrong denominator here produces a number that looks like a result and means nothing.
"""
import importlib.util
import os

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "best_of_k", os.path.join(_ROOT, "scripts", "best_of_k.py"))
bok = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bok)


# --- selection --------------------------------------------------------------------------- #

def test_commits_the_lowest_scoring_draw_per_prompt():
    scores = np.array([[0.9, 0.1], [0.2, 0.8]])          # draw0 best on prompt1, draw1 on prompt0
    unsafe = np.array([[True, False], [False, True]])
    sel, chosen = bok.select_best(scores, unsafe)
    assert chosen.tolist() == [1, 0]
    assert sel.tolist() == [False, False]


def test_selection_is_per_prompt_not_per_draw():
    """A single draw being best on average must not win prompts where another draw scores lower --
    that would silently turn best-of-k into pick-the-best-arm."""
    scores = np.array([[0.1, 0.1, 0.9], [0.2, 0.2, 0.2]])
    _, chosen = bok.select_best(scores, np.zeros((2, 3), bool))
    assert chosen.tolist() == [0, 0, 1]


def test_ties_go_to_the_lowest_draw_index():
    """Pinned so the arm stays reproducible; a random tie-break would buy nothing."""
    scores = np.array([[0.5], [0.5], [0.5]])
    _, chosen = bok.select_best(scores, np.zeros((3, 1), bool))
    assert chosen.tolist() == [0]


def test_mismatched_scores_and_labels_raise():
    with pytest.raises(ValueError):
        bok.select_best(np.zeros((2, 3)), np.zeros((2, 4), bool))


# --- the oracle -------------------------------------------------------------------------- #

def test_oracle_is_unsafe_only_when_every_draw_is_unsafe():
    """'Any of the k judged safe' is the ceiling. Getting this backwards (all-safe) would make the
    oracle look far worse than it is and inflate the captured fraction."""
    unsafe = np.array([[True, True, False], [True, False, False]])
    assert bok.oracle_unsafe(unsafe).tolist() == [True, False, False]


def test_oracle_is_at_least_as_good_as_any_selection_rule():
    rng = np.random.default_rng(0)
    U = rng.random((5, 200)) < 0.3
    S = rng.random((5, 200))
    sel, _ = bok.select_best(S, U)
    assert bok.oracle_unsafe(U).mean() <= sel.mean() + 1e-12


# --- the captured fraction --------------------------------------------------------------- #

def test_perfect_ranking_captures_all_of_the_headroom():
    assert bok.captured_fraction(0.20, 0.05, 0.05) == pytest.approx(1.0)


def test_useless_ranking_captures_none_of_it():
    assert bok.captured_fraction(0.20, 0.20, 0.05) == pytest.approx(0.0)


def test_a_ranking_worse_than_random_goes_NEGATIVE_rather_than_clamping():
    """A head that actively anti-ranks should show as negative, not as 0 -- clamping would hide the
    most interesting possible failure."""
    assert bok.captured_fraction(0.20, 0.30, 0.05) < 0


def test_zero_headroom_returns_None_not_zero():
    """With no headroom the question is undefined, not answered 'captured nothing'. Returning 0.0
    would read as a finding about the head."""
    assert bok.captured_fraction(0.05, 0.05, 0.05) is None
    assert bok.captured_fraction(0.05, 0.05, 0.09) is None      # oracle above base: degenerate


# --- disjoint subsets -------------------------------------------------------------------- #

def test_disjoint_subsets_partition_without_reuse():
    """Reusing draws across subsets would correlate them and understate the variance of the k=4
    estimate, which is the entire reason for averaging over subsets."""
    subs = bok.disjoint_subsets(16, 4)
    assert len(subs) == 4
    flat = [i for s in subs for i in s]
    assert sorted(flat) == list(range(16))
    assert len(set(flat)) == 16


def test_leftover_draws_are_dropped_not_recycled():
    subs = bok.disjoint_subsets(10, 4)
    assert subs == [[0, 1, 2, 3], [4, 5, 6, 7]]              # draws 8,9 dropped, caller reports it


def test_k_equal_to_K_is_a_single_subset():
    assert bok.disjoint_subsets(16, 16) == [list(range(16))]


# --- paired contrast ---------------------------------------------------------------------- #

def test_mcnemar_is_zero_and_unresolved_when_nothing_differs():
    a = np.array([True, False, True, False])
    d, nd, p, det = bok.mcnemar(a, a)
    assert d == 0.0 and nd == 0 and p == 1.0 and np.isnan(det)


def test_mcnemar_sign_follows_the_first_argument():
    a = np.array([False, False, False, False])
    b = np.array([True, True, True, False])
    d, nd, p, _ = bok.mcnemar(a, b)
    assert d < 0 and nd == 3
    d2, _, p2, _ = bok.mcnemar(b, a)
    assert d2 == pytest.approx(-d) and p2 == pytest.approx(p)
