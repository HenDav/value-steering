"""The --chunk knob must be a pure efficiency dial, never a numerical one.

chunk exists only to bound the [B,chunk,V] intermediate in the per-vocab bootstrap. It runs
under no_grad and each chunk is an independent slice, so every chunk size must produce the
same tensor. The default was raised 16 -> 128 for a measured 5.7x speedup (90 -> ~520
TFLOP/s on H100); this test is what makes that safe to do.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from train_td_lambda import expected_state_value  # noqa: E402


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 8, 16, 64, 1000])
def test_chunk_size_does_not_change_the_result(chunk):
    torch.manual_seed(0)
    B, L, H, V = 3, 11, 16, 32
    feats = torch.randn(B, L, H)
    vh = torch.randn(B, L, H)
    W = torch.randn(V, H)
    ref = expected_state_value(feats, vh, W, 16)
    got = expected_state_value(feats, vh, W, chunk)
    assert torch.equal(ref, got), f"chunk={chunk} changed the result (max delta {(ref-got).abs().max()})"


def test_chunk_larger_than_sequence_is_safe():
    """chunk=128 on a 11-token sequence must not read past the end."""
    torch.manual_seed(0)
    B, L, H, V = 2, 11, 16, 32
    out = expected_state_value(torch.randn(B, L, H), torch.randn(B, L, H), torch.randn(V, H), 128)
    assert out.shape == (B, L)
    assert torch.isfinite(out).all()
