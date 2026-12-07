# SPDX-License-Identifier: Apache-2.0
"""The mass-ledger arm: row_mass changes the WEIGHTS, not the estimand.

Total design mass is #trajectories under 'length' and #rows under 'unit' -- the ~L_bar factor the
certificate's elliptical-potential budget scales with. Pinned here because the two objectives agree
exactly on equal-length batches, so a swap would be invisible to every existing test.
"""
import torch

from value_steer.train_probe import td_lambda_loss

KW = dict(lam=1.0, loss_name="bce", coh_weight=0.0)


def _batch():
    torch.manual_seed(0)
    pred = torch.randn(3, 8)
    mask = torch.zeros(3, 8)
    mask[0, :2] = 1          # a SHORT trajectory ...
    mask[1, :8] = 1          # ... and two longer ones, so the weightings must differ
    mask[2, :6] = 1
    return pred, torch.zeros(3, 8), torch.tensor([1.0, 0.0, 1.0]), mask


def test_unit_and_length_differ_on_ragged_lengths():
    pred, boot, labels, mask = _batch()
    a = float(td_lambda_loss(pred, boot, labels, mask, row_mass="length", **KW))
    b = float(td_lambda_loss(pred, boot, labels, mask, row_mass="unit", **KW))
    assert abs(a - b) > 1e-3, f"length={a} unit={b} -- ragged lengths must weight differently"


def test_they_agree_when_all_lengths_are_equal():
    """The degenerate case that would hide a swap: equal L_i makes 1/L_i a global constant."""
    torch.manual_seed(1)
    pred, mask, labels = torch.randn(4, 5), torch.ones(4, 5), torch.rand(4)
    a = float(td_lambda_loss(pred, torch.zeros(4, 5), labels, mask, row_mass="length", **KW))
    b = float(td_lambda_loss(pred, torch.zeros(4, 5), labels, mask, row_mass="unit", **KW))
    assert abs(a - b) < 1e-6, f"equal lengths must agree: {a} vs {b}"


def test_unit_is_exactly_the_row_weighted_mean():
    """'unit' must equal sum(per*m)/sum(m) -- i.e. long trajectories DO dominate, by construction."""
    pred, boot, labels, mask = _batch()
    per = torch.nn.functional.binary_cross_entropy_with_logits(
        pred, labels.view(-1, 1).expand_as(pred), reduction="none")
    want = float((per * mask).sum() / mask.sum())
    got = float(td_lambda_loss(pred, boot, labels, mask, row_mass="unit", **KW))
    assert abs(want - got) < 1e-6, f"{want} vs {got}"


def test_default_is_the_shipped_length_normalisation():
    pred, boot, labels, mask = _batch()
    assert float(td_lambda_loss(pred, boot, labels, mask, **KW)) == \
           float(td_lambda_loss(pred, boot, labels, mask, row_mass="length", **KW))


def test_unknown_row_mass_raises():
    pred, boot, labels, mask = _batch()
    try:
        td_lambda_loss(pred, boot, labels, mask, row_mass="mean", **KW)
    except ValueError:
        return
    raise AssertionError("an unknown row_mass must fail loudly, not silently pick a weighting")
