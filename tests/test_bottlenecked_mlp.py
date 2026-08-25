"""The bottlenecked MLP must be the rank-r bilinear plus a nonlinearity, and nothing else.

The full-width mlp differs from the linear map in BOTH capacity (50.34M vs 16.78M) and
nonlinearity, so it cannot separate the two. At rank r the pair is parameter-matched (2 x H x r
each) and differs only by the Tanh, which is what makes the comparison interpretable.
"""
import pytest
import torch

from value_steer.value_probe import VocabValueHead

H, R = 64, 8


def test_parameter_counts_match_exactly():
    lin = sum(p.numel() for p in VocabValueHead(H, arch="bilinear", rank=R).parameters())
    non = sum(p.numel() for p in VocabValueHead(H, arch="mlp", rank=R).parameters())
    assert lin == non == 2 * H * R


def test_the_only_structural_difference_is_the_nonlinearity():
    lin = [type(m).__name__ for m in VocabValueHead(H, arch="bilinear", rank=R).net]
    non = [type(m).__name__ for m in VocabValueHead(H, arch="mlp", rank=R).net]
    assert lin == ["Linear", "Linear"]
    assert non == ["Linear", "Tanh", "Linear"]


def test_both_start_as_exact_no_ops():
    """Zero-init the output layer: the head must contribute nothing until trained, so any
    measured advantage is learned rather than an artefact of initialisation."""
    x = torch.randn(4, H)
    for arch in ("bilinear", "mlp"):
        out = VocabValueHead(H, arch=arch, rank=R).value_hidden(x)
        assert out.abs().max().item() == 0.0, arch


def test_rank_none_still_gives_the_full_width_heads():
    assert len(VocabValueHead(H, arch="mlp").net) == 5
    assert len(VocabValueHead(H, arch="bilinear").net) == 1


def test_the_bottleneck_actually_constrains_rank():
    """A rank-r map cannot have rank above r -- that is the capacity claim being made."""
    m = VocabValueHead(H, arch="bilinear", rank=R)
    with torch.no_grad():
        m.net[0].weight.normal_(); m.net[1].weight.normal_()
    eff = m.net[1].weight @ m.net[0].weight              # [H, H]
    assert torch.linalg.matrix_rank(eff).item() <= R


def test_unknown_arch_still_raises():
    with pytest.raises(ValueError, match="unknown vocab head arch"):
        VocabValueHead(H, arch="transformer")
