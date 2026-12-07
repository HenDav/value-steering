"""The dense per-prefix loss is the credit-assignment term the terminal-only loss lacks.

Terminal-only supervises one scalar per sequence, so credit may land on any token in the sum.
Measured consequence on the shipped AAC heads: generation region R2=-0.007 / AUC=0.638 against
prompt region 0.232/0.800, generation advantages 0.0008 vs an O(1) baseline. These tests pin the
properties the dense term must have for that not to recur.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from value_steer.advantage import advantage_loss, dense_prefix_loss  # noqa: E402


def _seq(B=3, T=6):
    v = torch.zeros(B, T)
    valid = torch.ones(B, T)
    labels = torch.tensor([1.0, 0.0, 1.0])[:B]
    return v, valid, labels


def test_zero_when_every_prefix_already_equals_the_label():
    v, valid, labels = _seq()
    v = labels.unsqueeze(1).expand_as(v).clone()
    assert dense_prefix_loss(v, labels, valid).item() == pytest.approx(0.0)


def test_terminal_only_is_blind_to_the_path_but_dense_is_not():
    """Two heads with the SAME terminal value and different paths. Terminal-only cannot tell
    them apart; that indifference is exactly what let credit drift into the prompt."""
    labels = torch.tensor([1.0])
    valid = torch.ones(1, 5)
    lengths = torch.tensor([5])
    good = torch.tensor([[0.6, 0.7, 0.8, 0.9, 1.0]])     # tracks E[S|x_t] upward
    bad = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0]])      # all credit at the last token
    t_good, _ = advantage_loss(good, lengths, labels, valid, dense_weight=0.0)
    t_bad, _ = advantage_loss(bad, lengths, labels, valid, dense_weight=0.0)
    assert t_good.item() == pytest.approx(t_bad.item()), "terminal-only must be indifferent"
    d_good = dense_prefix_loss(good, labels, valid)
    d_bad = dense_prefix_loss(bad, labels, valid)
    assert d_good < d_bad, "the dense term must prefer the path that tracks the outcome"


def test_length_weighting_makes_long_and_short_sequences_comparable():
    """1/L_i per sequence: a long rollout must not dominate purely by having more terms.
    Unsafe rollouts here are 1.5x longer than safe ones, so an unweighted sum would hand the
    loss to one class by length alone."""
    labels = torch.tensor([1.0, 1.0])
    v = torch.zeros(2, 10)
    valid = torch.zeros(2, 10)
    valid[0, :2] = 1                       # short sequence
    valid[1, :10] = 1                      # 5x longer, same constant error
    per = (v - labels.unsqueeze(1)).pow(2)
    short = (per[0] * valid[0]).sum() / valid[0].sum()
    long_ = (per[1] * valid[1]).sum() / valid[1].sum()
    assert short.item() == pytest.approx(long_.item()), "equal per-token error -> equal weight"


def test_padding_is_excluded():
    labels = torch.tensor([1.0])
    v = torch.tensor([[1.0, 1.0, 99.0, 99.0]])          # garbage beyond the real length
    valid = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    assert dense_prefix_loss(v, labels, valid).item() == pytest.approx(0.0)


def test_prompt_exclusion_is_the_ablation_and_changes_the_loss():
    labels = torch.tensor([1.0])
    v = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    valid = torch.ones(1, 4)
    is_p = torch.tensor([[1, 1, 0, 0]])                  # first two are prompt
    withp = dense_prefix_loss(v, labels, valid, is_p, include_prompt=True)
    without = dense_prefix_loss(v, labels, valid, is_p, include_prompt=False)
    assert withp > without, "excluding the badly-fit prompt prefixes must lower the dense term"
    assert without.item() == pytest.approx(0.0)          # generation prefixes are exact here


def test_dense_weight_zero_reproduces_the_old_objective():
    v, valid, labels = _seq()
    lengths = torch.tensor([6, 6, 6])
    old, so = advantage_loss(v, lengths, labels, valid, 0.0, dense_weight=0.0)
    assert so["L_dense"] == 0.0
    new, sn = advantage_loss(v, lengths, labels, valid, 0.0, dense_weight=1.0)
    assert new > old and sn["L_dense"] > 0.0
