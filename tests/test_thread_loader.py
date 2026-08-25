# SPDX-License-Identifier: Apache-2.0
"""ThreadBatchLoader: coverage, order, shuffling and bounded memory.

Worth testing directly because it replaced the process-based DataLoader after two distinct
/dev/shm failures, and a loader that silently drops or duplicates examples would corrupt training
without ever raising.
"""
import threading
import time

import pytest

from value_steer.train_probe import ThreadBatchLoader


class _DS:
    def __init__(self, n): self.n = n
    def __len__(self): return self.n
    def __getitem__(self, i): return i


def _collate(items): return list(items)


@pytest.mark.parametrize("n,bs", [(100, 7), (64, 64), (5, 8), (1, 4), (0, 4)])
def test_covers_every_example_once_in_order(n, bs):
    dl = ThreadBatchLoader(_DS(n), bs, _collate, shuffle=False, threads=4, prefetch=2)
    assert [x for b in dl for x in b] == list(range(n))
    assert len(dl) == (n + bs - 1) // bs


def test_shuffle_covers_everything_and_varies_by_epoch():
    dl = ThreadBatchLoader(_DS(1000), 16, _collate, shuffle=True, threads=4, prefetch=2, seed=3)
    e1 = [x for b in dl for x in b]
    e2 = [x for b in dl for x in b]
    assert sorted(e1) == list(range(1000)) and sorted(e2) == list(range(1000))
    assert e1 != e2, "successive epochs must differ"
    assert e1 != list(range(1000)), "shuffle did nothing"


def test_reproducible_under_a_fixed_seed():
    mk = lambda: ThreadBatchLoader(_DS(200), 8, _collate, shuffle=True, threads=4, seed=11)
    assert [x for b in mk() for x in b] == [x for b in mk() for x in b]


def test_in_flight_batches_are_bounded():
    """A slow collate must not let the whole dataset materialise in host memory."""
    live = peak = 0
    lock = threading.Lock()

    def slow(items):
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        time.sleep(0.002)
        with lock:
            live -= 1
        return list(items)

    for _ in ThreadBatchLoader(_DS(400), 8, slow, threads=4, prefetch=2):
        time.sleep(0.001)
    assert peak <= 8, f"in-flight batches unbounded: peak={peak}"
