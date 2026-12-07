"""The rank-local dataset view must be an exact partition.

Under data-parallel training each rank trains on _Shard(ds, rank, world). If the shards overlap,
examples are double-counted in the averaged gradient; if they miss any, part of the training set
is silently never seen. Either failure is invisible in the loss curve, so it is pinned here.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from train_td_lambda import _Shard  # noqa: E402


class _FakeDS:
    H = 4096
    pi_k = 16

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)
        return {"id": i}


@pytest.mark.parametrize("n,world", [(100, 4), (101, 4), (7, 8), (1, 1), (12000, 4), (12001, 3)])
def test_shards_partition_the_dataset(n, world):
    ds = _FakeDS(n)
    seen = []
    for r in range(world):
        sh = _Shard(ds, r, world)
        got = [sh[i]["id"] for i in range(len(sh))]
        assert len(got) == len(sh)
        seen.extend(got)
    assert sorted(seen) == list(range(n)), "shards must cover every example exactly once"


@pytest.mark.parametrize("n,world", [(100, 4), (101, 4), (12001, 3)])
def test_shard_sizes_are_balanced(n, world):
    """Ranks must not differ by more than one batch of work, or the fast ranks idle at the barrier."""
    sizes = [len(_Shard(_FakeDS(n), r, world)) for r in range(world)]
    assert max(sizes) - min(sizes) <= 1, sizes


def test_attributes_proxy_to_the_real_dataset():
    """_loader reads .H and .pi_k off whatever it is handed."""
    sh = _Shard(_FakeDS(10), 0, 2)
    assert sh.H == 4096 and sh.pi_k == 16


def test_world_one_is_the_identity():
    ds = _FakeDS(5)
    sh = _Shard(ds, 0, 1)
    assert [sh[i]["id"] for i in range(len(sh))] == [0, 1, 2, 3, 4]
