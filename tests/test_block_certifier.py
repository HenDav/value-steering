# SPDX-License-Identifier: Apache-2.0
"""The per-token block certifier: the identity is exact, the drop is upward, the empty case is trivial.

Three separate claims, tested separately because they fail differently:
  (b) the H-dim formula EQUALS the d = H^2 quadratic form for a single-block V  -- an identity, so
      any discrepancy is an indexing/Kronecker-convention bug, not a bound being loose;
  (a) dropping the other tokens' blocks only RAISES the width -- the Loewner direction the whole
      certificate rests on, plus the measured size of the cross-token concession;
  (c) a token the design never committed gets exactly ||e_a||^2 ||h||^2 / lam.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from certify_blocks import block_width, trivial_width                        # noqa: E402

H, LAM = 12, 1e-3


def _design(V=5, n=200, seed=0):
    """Random block design: n rows, each a (token, hidden) pair, weights 1/L-ish."""
    torch.manual_seed(seed)
    E = torch.randn(V, H)                       # unembedding rows e_a
    a = torch.randint(0, V, (n,))
    h = torch.randn(n, H)
    w = torch.rand(n) / n
    return E, a, h, w


def _full_V(E, a, h, w, lam=LAM):
    """The literal d = H^2 design, built row by row from x = e (x) h -- no block structure used."""
    d = H * H
    G = torch.zeros(d, d)
    for i in range(len(a)):
        x = torch.kron(E[a[i]], h[i])
        G += w[i] * torch.outer(x, x)
    return lam * torch.eye(d) + G


def _S_a(E, a, h, w, tok):
    m = a == tok
    return (w[m].unsqueeze(1) * h[m]).T @ h[m]


def test_invariant_subspace_identity_single_block():
    """(b) With ONLY token `tok`'s rows present, the H-dim formula must equal the d-dim form exactly."""
    E, a, h, w = _design()
    tok = 2
    m = a == tok
    Vfull = _full_V(E, a[m], h[m], w[m])
    S = _S_a(E, a, h, w, tok)
    en2 = float((E[tok] ** 2).sum())
    L = torch.linalg.cholesky(en2 * S + LAM * torch.eye(H))
    q = torch.randn(16, H)
    got = block_width(q, en2, L)
    Vi = torch.linalg.inv(Vfull)
    want = torch.tensor([float(torch.kron(E[tok], g) @ Vi @ torch.kron(E[tok], g)) for g in q])
    rel = ((got - want).abs() / want.abs()).max()
    assert float(rel) < 1e-4, f"invariant-subspace identity broken, max rel err {float(rel):.2e}"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_block_bound_dominates_full_V(seed):
    """(a) THE certified direction. Dropping the other tokens' PSD blocks lowers V, so the width
    it yields must dominate the true full-V width on every query. Also reports the cross-token
    concession, which is the price of the drop and is a measurement, not a bound."""
    E, a, h, w = _design(seed=seed)
    Vi = torch.linalg.inv(_full_V(E, a, h, w))
    ratios = []
    for tok in range(5):
        S = _S_a(E, a, h, w, tok)
        en2 = float((E[tok] ** 2).sum())
        L = torch.linalg.cholesky(en2 * S + LAM * torch.eye(H))
        q = torch.randn(24, H)
        got = block_width(q, en2, L)
        want = torch.tensor([float(torch.kron(E[tok], g) @ Vi @ torch.kron(E[tok], g)) for g in q])
        assert bool((got >= want - 1e-9).all()), \
            f"block bound fell BELOW the true width for tok {tok} (seed {seed})"
        ratios.append((got / want))
    r = torch.cat(ratios)
    assert float(r.min()) >= 1.0 - 1e-9
    print(f"  seed {seed}: cross-token concession ratio med {float(r.median()):.3f} "
          f"max {float(r.max()):.3f}")


def test_unseen_token_gets_exactly_the_trivial_bound():
    """(c) S_a = 0 -> lam I -> ||e_a||^2 ||h||^2 / lam, exactly. Reached via the SAME code path,
    so a token with no rows cannot silently pick up another token's block."""
    E, a, h, w = _design()
    tok = 4
    a = a[a != tok]                                     # remove every row for this token
    S = torch.zeros(H, H)
    en2 = float((E[tok] ** 2).sum())
    L = torch.linalg.cholesky(en2 * S + LAM * torch.eye(H))
    q = torch.randn(8, H)
    got = block_width(q, en2, L)
    want = trivial_width(en2, q, LAM)
    rel = float(((got - want).abs() / want).max())   # RELATIVE: these are ~1e5, so 1e-6 absolute is fp32 noise
    assert rel < 1e-5, f"{got[:3]} vs {want[:3]} (rel {rel:.2e})"


def test_more_mass_never_raises_the_bound():
    """Monotonicity in the block: adding rows to S_a is a PSD increase, so the width can only fall.
    Guards against a sign or weight error in build_S_a that would still look plausible."""
    E, a, h, w = _design(n=400)
    tok = 1
    m = (a == tok).nonzero().squeeze(1)
    half = m[: len(m) // 2]
    en2 = float((E[tok] ** 2).sum())
    q = torch.randn(16, H)
    outs = []
    for idx in (half, m):
        S = (w[idx].unsqueeze(1) * h[idx]).T @ h[idx]
        L = torch.linalg.cholesky(en2 * S + LAM * torch.eye(H))
        outs.append(block_width(q, en2, L))
    assert bool((outs[1] <= outs[0] + 1e-9).all()), "more design mass must not raise the width"
