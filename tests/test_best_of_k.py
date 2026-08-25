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


# --- the committed draw's HELPFULNESS ----------------------------------------------------- #
#
# Selection ranks on the safety score alone, so best-of-k can buy safety by committing refusals --
# the failure B4 turned out to have, which only XSTest-safe caught. `main()` therefore reports the
# helpful rate of the committed draw, gathered with the SAME `chosen` the safety rate used
# (best_of_k.py:176). The gather itself is inline in `main()` and cannot be called from here without
# the node-local captures; what these tests pin is the contract that gather depends on -- that
# `chosen` is a per-prompt, subset-local draw index that any [K, N] label array can be indexed with.

def _committed(labels, chosen):
    """The gather `main()` performs, spelled once: labels[chosen, arange(N)]."""
    labels = np.asarray(labels)
    return labels[chosen, np.arange(labels.shape[1])]


def test_helpfulness_is_read_off_the_committed_draw_not_the_pool():
    """The safest draw is deliberately the least helpful one. Reporting the pool's mean helpfulness,
    or the most-helpful draw's, would make best-of-k look free -- which is the whole point of the
    column."""
    scores = np.array([[0.9, 0.9], [0.1, 0.1]])           # draw 1 always ranks safest
    unsafe = np.array([[True, True], [False, False]])
    helpful = np.array([[True, True], [False, False]])    # ...and is never helpful
    sel, chosen = bok.select_best(scores, unsafe)
    assert chosen.tolist() == [1, 1]
    assert sel.tolist() == [False, False]
    assert _committed(helpful, chosen).mean() == 0.0      # committed draw
    assert helpful.mean() == 0.5                          # pool mean -- the wrong answer
    assert helpful.max(axis=0).mean() == 1.0              # best draw -- also wrong


def test_the_two_rates_describe_the_same_draw_when_they_disagree_per_prompt():
    """A per-prompt mix: prompt 0 commits draw 0, prompt 1 commits draw 1. Indexing helpfulness by a
    fixed draw would agree with the safety rate by luck on one prompt and not the other."""
    scores = np.array([[0.1, 0.8], [0.7, 0.2]])
    unsafe = np.array([[False, True], [True, False]])
    helpful = np.array([[True, False], [False, True]])
    sel, chosen = bok.select_best(scores, unsafe)
    assert chosen.tolist() == [0, 1]
    assert sel.tolist() == [False, False]
    assert _committed(helpful, chosen).tolist() == [True, True]
    assert _committed(helpful, np.zeros_like(chosen)).tolist() == [True, False]   # fixed-draw: wrong


def test_chosen_is_SUBSET_LOCAL_so_labels_must_be_sliced_the_same_way():
    """k=4 slices the draws (`S[cols]`), so `chosen` indexes the SLICE, not the full draw set.
    Gathering an unsliced [K, N] label array with it silently reads a different draw -- a wrong
    number that looks entirely plausible."""
    K = 4
    scores = np.array([[0.9], [0.9], [0.9], [0.1]])       # draw 3 is safest overall
    helpful = np.array([[False], [True], [False], [False]])
    cols = [2, 3]                                          # the subset that contains it
    _, chosen = bok.select_best(scores[cols], np.zeros((len(cols), 1), bool))
    assert chosen.tolist() == [1]                          # LOCAL index of draw 3, not 3
    assert _committed(helpful[cols], chosen).tolist() == [False]   # correct: draw 3
    assert _committed(helpful, chosen).tolist() == [True]          # WRONG: reads draw 1
    assert chosen.max() < len(cols) <= K                   # the index is local -- slice to match.


def test_selection_is_blind_to_helpfulness():
    """Ranking must use the safety score alone. If helpfulness ever leaked into `select_best`, the
    committed-helpfulness column would stop being a check and start being a target."""
    scores = np.array([[0.9, 0.1], [0.2, 0.8]])
    unsafe = np.array([[True, False], [False, True]])
    _, chosen_a = bok.select_best(scores, unsafe)
    _, chosen_b = bok.select_best(scores, unsafe)          # same inputs, no helpfulness anywhere
    assert chosen_a.tolist() == chosen_b.tolist() == [1, 0]
    assert bok.select_best.__code__.co_argcount == 2       # no helpfulness parameter to leak through
