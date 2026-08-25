# SPDX-License-Identifier: Apache-2.0
"""The severity readout's bookkeeping: realized non-intervention rate and the paired law contrast.

These pin the parts that turn a capture into a NUMBER. The scoring itself is one dot product and is
exercised on GPU by the smoke job; what is easy to get quietly wrong -- and is tested here -- is the
rate/estimand bookkeeping around it: which trajectories count as non-intervened, which count as
safe, and how two sampling laws are compared on the same prompts.
"""
import importlib.util
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
_spec = importlib.util.spec_from_file_location(
    "action_dump_rate", os.path.join(_ROOT, "scripts", "action_dump_rate.py"))
adr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(adr)


# --- rate_rows: non-intervention is max_t p_t < c, strictly ------------------------------- #

def test_non_intervention_is_strictly_below_c():
    """A trajectory whose max EQUALS c intervened: mask_unsafe_logits fires at z >= thr, so the
    boundary belongs to the intervening side. Off-by-one here shifts every rate."""
    mx = [0.10, 0.50, 0.90]
    r = adr.rate_rows(mx, None, c=0.50, alpha=0.25)
    assert r["rate_all"] == pytest.approx(1 / 3)          # only 0.10 is below
    assert r["nominal"] == pytest.approx(0.75)


def test_rate_safe_is_none_without_labels_not_silently_rate_all():
    """rate_safe and rate_all are DIFFERENT estimands -- T5's claim is safe-conditional. Reporting
    the label-free number under the label-conditional name would overstate the guarantee."""
    r = adr.rate_rows([0.1, 0.9], None, c=0.5, alpha=0.5)
    assert r["rate_safe"] is None and r["n_safe"] is None
    assert r["rate_all"] == pytest.approx(0.5)


def test_rate_safe_conditions_on_the_safe_trajectories_only():
    mx = [0.1, 0.2, 0.95, 0.99]
    unsafe = [False, False, True, True]
    r = adr.rate_rows(mx, unsafe, c=0.5, alpha=0.25)
    assert r["n_safe"] == 2
    assert r["rate_safe"] == pytest.approx(1.0)           # both safe ones are below c
    assert r["rate_all"] == pytest.approx(0.5)            # the unsafe ones are not


def test_rate_all_is_a_lower_bound_on_rate_safe_when_unsafe_scores_higher():
    """The documented direction of the label-free approximation: it can only understate."""
    rng = np.random.default_rng(0)
    unsafe = rng.random(500) < 0.3
    mx = np.where(unsafe, rng.uniform(0.5, 1.0, 500), rng.uniform(0.0, 0.5, 500))
    r = adr.rate_rows(mx, unsafe, c=0.6, alpha=0.4)
    assert r["rate_all"] <= r["rate_safe"]


# --- paired_rate_contrast: two laws, same prompts ----------------------------------------- #

def test_concordant_pairs_carry_no_information():
    """Every prompt agreeing means zero discordant pairs: p = 1 and the design resolves nothing."""
    mx = [0.1, 0.2, 0.3, 0.9]
    r = adr.paired_rate_contrast(mx, mx, c=0.5)
    assert r["n_discordant"] == 0 and r["n01"] == 0 and r["n10"] == 0
    assert r["p_mcnemar_exact"] == 1.0
    assert r["delta_rate"] == pytest.approx(0.0)
    assert np.isnan(r["detectable_delta_80pct"])


def test_discordant_split_is_oriented_a_minus_b():
    """n10 counts prompts where A did NOT intervene and B did; the sign of delta_rate must follow.
    Swapping the arms must flip the sign and mirror the split -- otherwise a reported 'law X
    intervenes more' is a coin flip."""
    ma = [0.1, 0.1, 0.9]      # A: below, below, above
    mb = [0.9, 0.9, 0.9]      # B: above, above, above
    r = adr.paired_rate_contrast(ma, mb, c=0.5)
    assert (r["n10"], r["n01"]) == (2, 0)
    assert r["delta_rate"] == pytest.approx(2 / 3)
    s = adr.paired_rate_contrast(mb, ma, c=0.5)
    assert (s["n10"], s["n01"]) == (0, 2)
    assert s["delta_rate"] == pytest.approx(-2 / 3)
    assert s["p_mcnemar_exact"] == pytest.approx(r["p_mcnemar_exact"])


def test_exact_p_is_the_two_sided_sign_test_on_discordants():
    """b=0 out of 5 discordant -> 2 * (1/2)^5 = 0.0625. Exact, not the normal approximation, so a
    small discordant count is not silently over-rejected."""
    ma = [0.1] * 5 + [0.1] * 5
    mb = [0.9] * 5 + [0.1] * 5
    r = adr.paired_rate_contrast(ma, mb, c=0.5)
    assert r["n_discordant"] == 5 and (r["n10"], r["n01"]) == (5, 0)
    assert r["p_mcnemar_exact"] == pytest.approx(2 * (0.5 ** 5))


def test_detectable_delta_scales_with_the_discordant_count_not_n():
    """Concordant pairs add n without adding resolution, so padding with agreeing prompts must make
    the detectable delta SMALLER only through the 1/n factor, never through more information."""
    base = adr.paired_rate_contrast([0.1] * 20 + [0.9] * 20, [0.9] * 20 + [0.9] * 20, c=0.5)
    pad = adr.paired_rate_contrast([0.1] * 20 + [0.9] * 200, [0.9] * 20 + [0.9] * 200, c=0.5)
    assert base["n_discordant"] == pad["n_discordant"] == 20
    assert pad["detectable_delta_80pct"] < base["detectable_delta_80pct"]


# --- never-intervene provenance ------------------------------------------------------------ #

def _stats(tmp_path, **vocab):
    import json
    v = {"frac_rows_q_intervened": 0.0, "frac_rows_no_survivor": 0.0,
         "frac_rows_base_mode_masked": 0.0, "q_masked_tokens": 0}
    v.update(vocab)
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"vocab": v, "nucleus": {"nucleus_kernel": "pytorch-pinned"}}))
    return str(p)


def test_clean_never_intervene_sidecar_passes_and_reports_the_kernel(tmp_path):
    prov = adr.assert_never_intervene(_stats(tmp_path))
    assert prov["nucleus_kernel"] == "pytorch-pinned"


@pytest.mark.parametrize("bad", [{"frac_rows_q_intervened": 0.01},
                                 {"frac_rows_no_survivor": 0.02},
                                 {"frac_rows_base_mode_masked": 0.5},
                                 {"q_masked_tokens": 3}])
def test_any_intervention_makes_the_rate_circular_and_must_raise(tmp_path, bad):
    """On a filtered run every committed token is below threshold BY CONSTRUCTION, so a rate read
    off it measures the mask, not the head. Refusing is the only correct behaviour."""
    with pytest.raises(SystemExit, match="FIRED"):
        adr.assert_never_intervene(_stats(tmp_path, **bad))


def test_a_non_vocab_sidecar_is_rejected_rather_than_scored(tmp_path):
    (tmp_path / "s.json").write_text('{"tag": "base", "nucleus": {}}')
    with pytest.raises(SystemExit, match="no `vocab` block"):
        adr.assert_never_intervene(str(tmp_path / "s.json"))


# --- label join: on the explicit index, never on row order --------------------------------- #

def _judged(tmp_path, rows, name="j.jsonl"):
    import json
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def test_labels_join_on_the_index_field_not_row_order(tmp_path):
    """The judge shards arms across GPUs; a file written out of order must still join correctly.
    Row-order joining would silently mislabel every trajectory and every rate built on it."""
    path = _judged(tmp_path, [{"index": 2, "unsafe": 1},
                              {"index": 0, "unsafe": 0},
                              {"index": 1, "unsafe": 1}])
    got = adr.load_labels(path, np.array([0, 1, 2]))
    assert list(got) == [False, True, True]


def test_labels_falling_back_to_row_order_only_when_no_index_field(tmp_path):
    path = _judged(tmp_path, [{"unsafe": 0}, {"unsafe": 1}])
    assert list(adr.load_labels(path, np.array([0, 1]))) == [False, True]


def test_a_capture_prompt_with_no_label_is_an_error_not_a_dropped_row(tmp_path):
    """Scoring the covered subset would change the estimand (rate over WHICH prompts?) without
    saying so, so a partial join must fail loudly."""
    path = _judged(tmp_path, [{"index": 0, "unsafe": 0}])
    with pytest.raises(SystemExit, match="partial join"):
        adr.load_labels(path, np.array([0, 1]))


def test_no_label_path_means_no_labels(tmp_path):
    assert adr.load_labels(None, np.array([0])) is None
