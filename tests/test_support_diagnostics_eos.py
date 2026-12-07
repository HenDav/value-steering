"""_support_diagnostics returns FOUR values and eos_share means what it claims.

The arity matters: it previously returned three and the caller unpacked three. Adding the
shortening monitor without updating the caller is a runtime break that no unit test would have
caught, because the function only runs under --want-diag.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from train_advantage import _support_diagnostics  # noqa: E402

B, T, K, H, EOS = 2, 4, 3, 5, 2


def _fix(eos_everywhere=False):
    torch.manual_seed(0)
    vh = torch.randn(B, T, H)
    W = torch.randn(8, H)
    nidx = torch.full((B, T, K), 7, dtype=torch.long)
    if eos_everywhere:
        nidx[..., 0] = EOS
    npv = torch.full((B, T, K), 1 / K)
    nmask = torch.ones(B, T, K)
    b = torch.zeros(B, T)
    v_run = torch.full((B, T), 0.8)
    return vh, W, nidx, npv, nmask, b, v_run


def test_returns_four_values():
    out = _support_diagnostics(*_fix(), eos_id=EOS)
    assert len(out) == 4, "caller unpacks four; changing this breaks training at runtime"


def test_eos_share_is_zero_when_eos_is_absent_from_the_support():
    *_, eos = _support_diagnostics(*_fix(eos_everywhere=False), eos_id=EOS)
    assert eos == pytest.approx(0.0)


def test_eos_share_is_positive_when_eos_is_in_the_support():
    *_, eos = _support_diagnostics(*_fix(eos_everywhere=True), eos_id=EOS)
    assert eos > 0.0


def test_eos_share_is_zero_when_no_eos_id_is_given():
    *_, eos = _support_diagnostics(*_fix(eos_everywhere=True), eos_id=None)
    assert eos == pytest.approx(0.0)


def test_prompt_positions_are_excluded_from_the_share():
    """The monitor is about the GENERATION region -- prompt tokens are not decoded."""
    fix = _fix(eos_everywhere=True)
    all_prompt = torch.ones(B, T, dtype=torch.long)
    *_, eos = _support_diagnostics(*fix, eos_id=EOS, is_prompt=all_prompt)
    assert eos == pytest.approx(0.0), "with every position marked prompt there is nothing to count"
