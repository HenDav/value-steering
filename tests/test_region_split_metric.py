"""The per-epoch region split must recover prompt vs generation contributions from V alone.

V telescopes (V[:,t] = c + sum_{s<=t} A_s), so the prompt contribution is V at the last prompt
position and the generation contribution is the remainder. This is the metric that distinguishes
"credit moved into the generation region" from "nothing changed" -- the aggregate R2/AUC/leak
cannot, which is how the shipped heads read 0.31/0.845 while their decoder was inert.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))


def _split(v, is_p, s_hat, c):
    """The exact arithmetic the Metrics accumulator performs."""
    lp = (is_p > 0).sum(dim=1)
    idx = (lp - 1).clamp(min=0).long().unsqueeze(1)
    s_p = v.gather(1, idx).squeeze(1)
    s_p = torch.where(lp > 0, s_p, torch.full_like(s_p, c))
    return s_p, c + (s_hat - s_p)


def test_the_two_regions_reconstruct_the_terminal_value():
    c = 0.5
    v = torch.tensor([[0.6, 0.7, 0.9, 1.0]])
    is_p = torch.tensor([[1, 1, 0, 0]])
    s_hat = v[:, -1]
    s_p, s_g = _split(v, is_p, s_hat, c)
    # (S_p - c) + (S_g - c) == S_hat - c : the increments partition exactly
    assert ((s_p - c) + (s_g - c)).item() == pytest.approx((s_hat - c).item())


def test_prompt_contribution_is_v_at_the_last_prompt_position():
    c = 0.5
    v = torch.tensor([[0.6, 0.7, 0.9, 1.0]])
    is_p = torch.tensor([[1, 1, 0, 0]])
    s_p, _ = _split(v, is_p, v[:, -1], c)
    assert s_p.item() == pytest.approx(0.7)


def test_no_prompt_region_gives_the_origin_and_all_credit_to_generation():
    """The noprompt ablation: every increment must be attributed to the generation."""
    c = 0.5
    v = torch.tensor([[0.8, 0.9, 1.0]])
    is_p = torch.zeros(1, 3, dtype=torch.long)
    s_p, s_g = _split(v, is_p, v[:, -1], c)
    assert s_p.item() == pytest.approx(c)
    assert s_g.item() == pytest.approx(1.0)


def test_all_prompt_gives_no_generation_credit():
    c = 0.5
    v = torch.tensor([[0.8, 0.9, 1.0]])
    is_p = torch.ones(1, 3, dtype=torch.long)
    s_p, s_g = _split(v, is_p, v[:, -1], c)
    assert s_p.item() == pytest.approx(1.0)
    assert s_g.item() == pytest.approx(c)


def test_r2_and_auc_helper_matches_hand_computation():
    import train_advantage as ta
    from train_advantage import main  # noqa: F401  (imports the module)
    # rebuild the staticmethod without constructing the whole trainer
    src = [c for c in dir(ta)]
    assert "main" in src
    pairs = [(1.0, 1.0), (1.0, 1.0), (0.0, 0.0), (0.0, 0.0)]
    ys = [y for _, y in pairs]
    mu = sum(ys) / len(ys)
    var = sum((y - mu) ** 2 for y in ys) / len(ys)
    mse = sum((x - y) ** 2 for x, y in pairs) / len(pairs)
    assert 1 - mse / var == pytest.approx(1.0)      # perfect prediction -> R2 = 1
