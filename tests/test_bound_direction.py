# SPDX-License-Identifier: Apache-2.0
"""Every approximation in the certification accumulators, and which Loewner direction it moves.

A width bound is only a certificate if it errs UPWARD. Two of the three approximations we use do;
one does not, and the one that does not is the one whose direction is counter-intuitive -- so it is
pinned here rather than reasoned about at the call site.
"""
import sys, os, torch, pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from certify_geometry import nystrom_solve                                    # noqa: E402

D_, N_, LAM = 160, 400, 1e-3


def _problem(seed=0):
    torch.manual_seed(seed)
    X = torch.randn(N_, D_) / D_ ** 0.5
    w = torch.rand(N_) / N_
    G = (X * w[:, None]).T @ X
    Q = torch.randn(48, D_) / D_ ** 0.5
    Vi = torch.linalg.inv(LAM * torch.eye(D_) + G)
    return X, w, G, Q, ((Q @ Vi) * Q).sum(-1)


def test_subsampling_rows_is_an_upper_bound():
    """Dropping rows removes PSD mass: V_sub <= V, so V_sub^-1 >= V^-1 and widths only grow."""
    X, w, G, Q, u2 = _problem()
    k = torch.arange(0, N_, 2)
    Gs = (X[k] * w[k][:, None]).T @ X[k]
    u2s = ((Q @ torch.linalg.inv(LAM * torch.eye(D_) + Gs)) * Q).sum(-1)
    assert bool((u2s >= u2 - 1e-10).all()), "subsampling must not lower a width"


@pytest.mark.parametrize("orth", [False, True])
def test_jl_sketch_is_a_LOWER_bound_not_a_certificate(orth):
    """The counter-intuitive one. A JL sketch also projects the QUERY, and by
    u^2 = max_th [2 th^T x - th^T V th] that restricts the maximisation to range(S^T), which LOWERS
    it -- dominating the mass removal that would raise it. Labelling a JL width "certified upper"
    would overstate confidence by ~5x, so this asserts the direction rather than trusting it."""
    r = 32
    X, w, G, Q, u2 = _problem()
    S = (torch.linalg.qr(torch.randn(D_, r))[0].T if orth
         else torch.randn(r, D_) / r ** 0.5)
    Z = Q @ S.T
    u2s = ((Z @ torch.linalg.inv(LAM * torch.eye(r) + S @ G @ S.T)) * Z).sum(-1)
    assert bool((u2s <= u2 + 1e-10).all()), "JL sketch unexpectedly exceeded the true width"
    assert float((u2s / u2).median()) < 0.6, "JL sketch should be markedly below the true width"


def _nystrom_ratio(r):
    """Gt = C W^+ C^T = G^{1/2} P G^{1/2} <= G, so the width it yields dominates the true one.
    Exercises the SHIPPED nystrom_solve/Woodbury path, not a reimplementation of it."""
    X, w, G, Q, u2 = _problem()
    torch.manual_seed(7)
    Sm = torch.randn(D_, r) / r ** 0.5
    C = (G @ Sm).T.reshape(r, D_, 1)                       # C_k as a D_ x 1 "block"
    # nystrom_solve wants C [r,H,H] with W_{kl} = a_k^T C_l b_k; emulate with H=D_ via rank-1 s_k
    Cb = torch.zeros(r, D_, 1)
    Cb[:, :, 0] = (G @ Sm).T
    A = Sm.T.contiguous()                                   # a_k = S[:,k]
    B = torch.ones(r, 1)
    Kinv, Wm = nystrom_solve(Cb, A, B, LAM)
    ctx = (Q @ Cb[:, :, 0].T).double()                      # (C^T x)
    x2 = (Q * Q).sum(-1).double()
    u2n = ((x2 - ((ctx @ Kinv.double()) * ctx).sum(-1)).clamp_min(0) / LAM)
    assert bool((u2n >= u2.double() - 1e-8).all()), "Nystrom width fell below the true width"
    return float((u2n / u2.double()).median())


@pytest.mark.parametrize("r", [16, 32, 64])
def test_nystrom_is_an_upper_bound(r):
    assert _nystrom_ratio(r) >= 1.0


def test_nystrom_tightens_monotonically():
    """r -> 2r is the tightness indicator: a bound that does not tighten is not tracking the
    spectrum, and its gap to the JL estimate cannot be read as remaining uncertainty."""
    med = [_nystrom_ratio(r) for r in (16, 32, 64)]
    assert med[0] >= med[1] >= med[2], f"Nystrom should tighten with r, got {med}"
