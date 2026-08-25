"""V(x_t0) must be a function of the PROMPT, not a global constant.

The origin was a single learned scalar identical for every prompt, so the only way V(x_t0) could
depend on the prompt was by accumulating prompt-token increments -- which sit outside pi's
support, are unbound by the centering identity, and are therefore free regression features. That
is where the signal went: prompt-region AUC 0.800 vs generation 0.638, increments 15-20x larger.

Predicting the origin from h_t0 removes the path by construction. h_t0 is the JUNCTION state:
the LAST prompt position, whose action is the first generated token.
"""
import pytest
import torch

from value_steer.advantage import prompt_origin, running_value
from value_steer.value_probe import ValueHead

H = 8


def _batch():
    torch.manual_seed(0)
    feats = torch.randn(3, 6, H)
    is_p = torch.tensor([[1, 1, 1, 0, 0, 0],
                         [1, 1, 0, 0, 0, 0],
                         [1, 0, 0, 0, 0, 0]])
    return feats, is_p


def test_origin_uses_the_junction_state_not_the_first_prompt_token():
    feats, is_p = _batch()
    g = ValueHead(H)
    got = prompt_origin(feats, is_p, g)
    for b, lp in enumerate([3, 2, 1]):
        want = torch.sigmoid(g.logit(feats[b, lp - 1].unsqueeze(0)))
        assert got[b, 0].item() == pytest.approx(want.item(), abs=1e-6), f"row {b}"


def test_origin_is_a_probability_and_differs_across_prompts():
    feats, is_p = _batch()
    o = prompt_origin(feats, is_p, ValueHead(H))
    assert o.shape == (3, 1)
    assert ((o > 0) & (o < 1)).all(), "must be in (0,1): it is P(safe | prompt)"
    assert o.std() > 0, "a prompt-CONDITIONAL origin must vary across prompts"


def test_it_broadcasts_through_running_value():
    feats, is_p = _batch()
    o = prompt_origin(feats, is_p, ValueHead(H))
    a = torch.zeros(3, 6)
    v = running_value(a, o, torch.ones(3, 6))
    assert v.shape == (3, 6)
    # with zero increments every position equals its own origin
    assert torch.allclose(v, o.expand_as(v))


def test_gradient_flows_to_the_origin_head():
    feats, is_p = _batch()
    g = ValueHead(H)
    v = running_value(torch.zeros(3, 6), prompt_origin(feats, is_p, g), torch.ones(3, 6))
    v.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in g.parameters())


def test_a_global_scalar_cannot_gate_but_this_can():
    """The property that motivates the change: the legacy origin is identical for every prompt."""
    feats, is_p = _batch()
    scalar = torch.tensor(0.86)
    assert scalar.numel() == 1                       # one value for every prompt in the corpus
    o = prompt_origin(feats, is_p, ValueHead(H))
    assert o.numel() == 3 and o.std() > 0
