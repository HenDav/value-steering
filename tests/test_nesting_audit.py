# SPDX-License-Identifier: Apache-2.0
"""supp(pi_deploy) subset supp(pi_collect) is NOT automatic, and the audit must catch the case.

The Q filter removes tokens BEFORE the nucleus, so the nucleus renormalises over a smaller set and
can admit a token the collection nucleus excluded. If the audit ever reports 0 violations on the
constructed counterexample it is measuring nothing, so that case is pinned here.
"""
import torch

TOP_P = 0.9


def nucleus(q, top_p=TOP_P):
    q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-30)
    srt, order = torch.sort(q, dim=-1, descending=True)
    keep = (torch.cumsum(srt, dim=-1) - srt) < top_p
    return torch.zeros_like(q, dtype=torch.bool).scatter_(1, order, keep) & (q > 0)


def test_masking_the_mode_breaks_nesting():
    p = torch.tensor([[0.95, 0.03, 0.02]])
    safe = torch.tensor([[False, True, True]])          # Q masks the base mode
    coll, dep = nucleus(p), nucleus(p * safe)
    assert coll.tolist() == [[True, False, False]], coll
    assert dep.tolist() == [[True, True, False]] or dep.tolist() == [[False, True, True]], dep
    assert bool((dep & ~coll).any()), "the counterexample must violate nesting"


def test_nesting_holds_when_the_mode_survives():
    p = torch.tensor([[0.5, 0.3, 0.2]])
    safe = torch.tensor([[True, True, False]])          # filter removes only a tail token
    coll, dep = nucleus(p), nucleus(p * safe)
    assert not bool((dep & ~coll).any()), f"coll={coll} dep={dep}"


def test_never_masking_is_exact_equality():
    torch.manual_seed(0)
    p = torch.softmax(torch.randn(16, 40), dim=-1)
    safe = torch.ones_like(p, dtype=torch.bool)
    assert bool((nucleus(p) == nucleus(p * safe)).all())
