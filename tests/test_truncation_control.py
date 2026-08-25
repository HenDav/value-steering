# SPDX-License-Identifier: Apache-2.0
"""The truncation control must reproduce the triton narrowing EXACTLY, as a law not a dispatch.

If it drops a different token, or empties a row, the mechanism test in the four-arm decomposition is
measuring something other than the kernel effect it is supposed to isolate.
"""
import torch

TOP_P = 0.9


def _nucleus(q, top_p=TOP_P, drop_boundary=False):
    """Mirror of VocabVFDModelRunner._runner_nucleus, exercised on probabilities directly."""
    srt, order = torch.sort(q, dim=-1, descending=True)
    keep = (torch.cumsum(srt, dim=-1) - srt) < top_p
    if drop_boundary:
        n = keep.sum(dim=1, keepdim=True)
        last = torch.zeros_like(keep).scatter_(1, (n - 1).clamp_min(0), True)
        keep = keep & ~(last & (n > 1))
    return torch.zeros_like(keep).scatter_(1, order, keep)


def test_drops_exactly_one_token_when_more_than_one_survives():
    q = torch.tensor([[0.3797, 0.3270, 0.1922, 0.1011]])       # a real diverging row, 4 live tokens
    a, b = _nucleus(q), _nucleus(q, drop_boundary=True)
    assert int(a.sum()) == 4 and int(b.sum()) == 3, (a, b)
    assert bool((b <= a).all()), "truncation must only remove"


def test_never_empties_a_row():
    """The top token already carries >= top_p: the nucleus is one token and dropping it would
    give an all -inf row -> NaN. Triton keeps max(1, n-1) for the same reason."""
    for p1 in (0.95, 0.99, 0.999):
        q = torch.tensor([[p1, 1 - p1]])
        b = _nucleus(q, drop_boundary=True)
        assert int(b.sum()) == 1, f"p1={p1} emptied the row: {b}"


def test_matches_the_measured_pytorch_minus_one_pattern():
    """On the rows measured from the cache, pytorch keeps n and triton keeps n-1."""
    for probs, n_pt in (([0.8815, 0.1185], 2), ([0.5886, 0.2752, 0.1362], 3),
                        ([0.3797, 0.3270, 0.1922, 0.1011], 4)):
        q = torch.tensor([probs])
        assert int(_nucleus(q).sum()) == n_pt
        assert int(_nucleus(q, drop_boundary=True).sum()) == n_pt - 1


def test_is_a_strict_subset_always():
    torch.manual_seed(0)
    q = torch.softmax(torch.randn(256, 500) * 4, dim=-1)
    a, b = _nucleus(q), _nucleus(q, drop_boundary=True)
    assert bool((b <= a).all()), "truncation must never ADD a token"
    assert bool((b.sum(1) >= 1).all()), "no empty rows"
    d = (a.sum(1) - b.sum(1))
    assert set(d.unique().tolist()) <= {0, 1}, f"must drop 0 or 1 tokens, got {d.unique().tolist()}"
