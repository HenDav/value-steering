# SPDX-License-Identifier: Apache-2.0
"""The vocab runner's hidden capture must pair each hidden with the token actually drawn FROM it.

This capture feeds the severity number: per-step realized-token P(unsafe) on never-intervene
rollouts, trajectory-max, compared against c(alpha). A one-step shift or a row/request mix-up moves
every trajectory max and would produce a plausible-looking, wrong severity table -- so the pairing
is pinned here rather than trusted.

Pure bookkeeping, no vLLM and no GPU: the policy lives in steering_ops (that module's contract), so
these exercise the REAL function the runner calls, not a mirror of it.
"""
import pytest

from value_steer.steering_ops import plan_action_dump


def test_pairs_by_input_batch_index_not_by_position():
    """`req_id_to_index` is the row, NOT the position in req_ids. The two coincide in the common
    case and diverge after a preemption -- exactly when an index-by-position bug hides."""
    req_ids = ["a", "b", "c"]
    idx = {"a": 2, "b": 0, "c": 1}          # deliberately not identity
    sampled = [[70], [71], [72]]            # row 0 -> 70, row 1 -> 71, row 2 -> 72
    entries, skipped = plan_action_dump(req_ids, idx, sampled, num_rows=3)
    assert skipped == 0
    assert entries == [("a", 2, 72), ("b", 0, 70), ("c", 1, 71)]


def test_skips_partial_prefill_rows_and_counts_them():
    """vLLM computes logits for partial-prefill rows then DISCARDS the sampled token; recording one
    would invent an action that was never committed."""
    entries, skipped = plan_action_dump(
        ["a", "b", "c"], {"a": 0, "b": 1, "c": 2}, [[5], [], [7]], num_rows=3)
    assert skipped == 1
    assert entries == [("a", 0, 5), ("c", 2, 7)]


def test_none_token_list_is_skipped_not_crashed():
    entries, skipped = plan_action_dump(["a"], {"a": 0}, [None], num_rows=1)
    assert entries == [] and skipped == 1


def test_speculative_decoding_raises_rather_than_guessing():
    """Multi-token rows mean draft+bonus positions, which are not 1:1 with requests. The pairing is
    undefined there, so it must fail loudly -- no hidden fallback."""
    with pytest.raises(ValueError, match="speculative"):
        plan_action_dump(["a"], {"a": 0}, [[5, 6]], num_rows=1)


def test_row_outside_the_sampling_rows_raises():
    with pytest.raises(ValueError, match="not 1:1|outside"):
        plan_action_dump(["a"], {"a": 3}, [[5]], num_rows=1)


def test_empty_batch_is_empty_not_an_error():
    assert plan_action_dump([], {}, [], num_rows=0) == ([], 0)


def test_every_entry_indexes_a_real_row_and_token():
    """Round-trip: rebuilding from the returned triples must reproduce the committed tokens."""
    req_ids = [f"r{i}" for i in range(8)]
    idx = {r: (7 - i) for i, r in enumerate(req_ids)}       # reversed mapping
    sampled = [[100 + i] for i in range(8)]
    entries, skipped = plan_action_dump(req_ids, idx, sampled, num_rows=8)
    assert skipped == 0 and len(entries) == 8
    for r, row, tok in entries:
        assert idx[r] == row
        assert sampled[row] == [tok]


def test_the_convention_is_action_aligned_no_shift():
    """Documents the contract the severity number depends on: hidden[k] is the state drawn FROM and
    token[k] is what was drawn, so the realized action at hidden[k] is token[k] -- no t+1 shift.
    The scalar cache uses the OTHER convention (features[t] pairs with tokens[t+1]); mixing them
    shifts every trajectory by one step."""
    steps = [[["a"], {"a": 0}, [[11]]], [["a"], {"a": 0}, [[22]]], [["a"], {"a": 0}, [[33]]]]
    traj = []
    for req_ids, idx, sampled in steps:
        entries, _ = plan_action_dump(req_ids, idx, sampled, num_rows=1)
        traj.extend(tok for _, _, tok in entries)
    # hidden captured at step k is the one that produced traj[k]; nothing is dropped or shifted.
    assert traj == [11, 22, 33]
