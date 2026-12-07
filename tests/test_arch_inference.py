"""Checkpoints must be self-describing: all four head shapes round-trip through the loader.

The bottlenecked MLP (Linear->Tanh->Linear, bias=False) has keys '0.weight'/'2.weight' -- no
bias and no '1.weight' -- so before it got its own branch it was inferred as a FULL bilinear and
the strict load raised on a shape mismatch. That would have silently cost two of the five
architecture-ladder arms at evaluation time, since nothing records rank in the sidecar.
"""
import os
import tempfile

import pytest
import torch

from value_steer.value_probe import VocabValueHead, _vocab_arch_from_state, load_vocab_value_head

H, R = 32, 8


@pytest.mark.parametrize("arch,rank", [("mlp", None), ("mlp", R), ("bilinear", R), ("bilinear", None)])
def test_arch_and_rank_round_trip(arch, rank):
    m = VocabValueHead(H, arch=arch, rank=rank)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "h.bin")
        torch.save(m.net.state_dict(), p)
        got = load_vocab_value_head(p, H, "cpu")
    assert got.arch == arch and got.rank == rank


def test_the_four_shapes_are_distinguishable_by_keys():
    keys = {}
    for arch, rank in [("mlp", None), ("mlp", R), ("bilinear", R), ("bilinear", None)]:
        keys[(arch, rank)] = tuple(sorted(VocabValueHead(H, arch=arch, rank=rank).net.state_dict()))
    assert len(set(keys.values())) == 4, f"shapes collide: {keys}"


def test_bottlenecked_mlp_is_not_read_as_a_bilinear():
    """The specific regression."""
    st = VocabValueHead(H, arch="mlp", rank=R).net.state_dict()
    assert "0.bias" not in st and "1.weight" not in st, "the keys that made it ambiguous"
    assert _vocab_arch_from_state(st) == ("mlp", R)


def test_loading_is_strict_so_a_wrong_inference_would_raise_not_mis_score():
    """Safety property: a bad inference must fail loudly, never silently score with wrong shapes."""
    m = VocabValueHead(H, arch="bilinear", rank=R)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "h.bin")
        torch.save(m.net.state_dict(), p)
        with pytest.raises(RuntimeError):
            load_vocab_value_head(p, H, "cpu", arch="mlp")   # forced wrong arch
