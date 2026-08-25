# SPDX-License-Identifier: Apache-2.0
"""B1/B2 direction fitting: the L1 solver and the head-direction reduction.

Both are places where a wrong answer looks completely reasonable. An L1 solver that does not
actually zero coordinates still returns a "sparse probe" (it just is not sparse), and a head
direction reduced the wrong way still returns a unit vector in h-space. So these test the
properties that make the objects what they claim to be, not just their shapes.
"""
import importlib.util
import os
import sys

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "fit_steering_dirs", os.path.join(_ROOT, "scripts", "fit_steering_dirs.py"))
fsd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fsd)

from value_steer.value_probe import VocabValueHead  # noqa: E402


# --- L1 logistic ---------------------------------------------------------------------------- #

def _sep(n=400, d=12, k=3, seed=0):
    """A separable problem where only the first k coordinates carry signal."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g)
    w = torch.zeros(d); w[:k] = torch.tensor([3.0, -3.0, 2.0])[:k]
    y = (torch.sigmoid(X @ w) > 0.5).float()
    return X, y, w


def test_lambda_zero_recovers_a_dense_useful_fit():
    X, y, _ = _sep()
    w, b = fsd.fit_l1_logistic(X, y, lam=0.0, iters=600)
    assert int((w != 0).sum()) > 3                      # unpenalised -> dense
    acc = ((torch.sigmoid(X @ w + b) >= 0.5).float() == y).float().mean()
    assert acc > 0.9


def test_large_lambda_drives_the_weights_to_exactly_zero():
    """Exactly zero, not merely small: soft-thresholding is what makes the probe sparse, and a
    solver that only shrinks would report a support of `d` dressed up as a sparse probe."""
    X, y, _ = _sep()
    w, _ = fsd.fit_l1_logistic(X, y, lam=10.0, iters=300)
    assert int((w != 0).sum()) == 0
    assert torch.equal(w, torch.zeros_like(w))


def test_support_shrinks_monotonically_enough_for_bisection():
    """Bisection on lambda is only meaningful if support is broadly decreasing in lambda."""
    X, y, _ = _sep(d=20, k=3)
    ks = [int((fsd.fit_l1_logistic(X, y, lam=l, iters=300)[0] != 0).sum())
          for l in (1e-4, 1e-2, 5e-2, 2e-1, 1.0)]
    assert ks[0] >= ks[-1]
    assert ks[-1] == 0 and ks[0] > 0


def test_the_selected_support_prefers_the_signal_carrying_coordinates():
    X, y, wtrue = _sep(n=800, d=20, k=3)
    w, _, k, _ = fsd.tune_lambda_for_support(X, y, target_k=3, iters=400)
    sel = set(torch.nonzero(w).flatten().tolist())
    assert k <= 6                                       # near the target
    assert sel & set(range(3)), f"support {sel} missed every signal coordinate"


def test_the_bias_is_not_penalised():
    """A penalised bias would drift toward zero on an unbalanced problem, moving the decision
    boundary as a side effect of sparsification rather than as a modelling choice."""
    X = torch.randn(300, 4)
    y = torch.ones(300)                                  # all one class -> only the bias can fit
    w, b = fsd.fit_l1_logistic(X, y, lam=5.0, iters=400)
    assert int((w != 0).sum()) == 0
    assert float(b) > 1.0


def test_tuner_reports_the_realized_count_not_the_target():
    """L1 support is not exactly monotone in lambda, so an exact hit is not guaranteed. The
    contract is that what comes back is what was achieved."""
    X, y, _ = _sep(d=12, k=3)
    w, _, k, _ = fsd.tune_lambda_for_support(X, y, target_k=7, iters=200)
    assert k == int((w != 0).sum())


# --- head direction ------------------------------------------------------------------------- #

def test_head_matrix_composes_the_low_rank_factors_in_application_order():
    """M must satisfy transform(h) == M h exactly. Composing the factors in the wrong order gives
    a matrix of the right SHAPE and the wrong CONTENT -- silently a different direction."""
    torch.manual_seed(0)
    head = VocabValueHead(8, arch="bilinear", rank=3)
    for m in head.net:
        torch.nn.init.normal_(m.weight, std=0.5)
    M = fsd.head_matrix(head)
    h = torch.randn(5, 8)
    assert torch.allclose(head.value_hidden(h).double(), h.double() @ M.T, atol=1e-8)


def test_head_matrix_refuses_an_mlp_head_rather_than_linearising_it():
    """With a nonlinearity there IS no M; a Jacobian at some reference h is a different object."""
    with pytest.raises(SystemExit, match="bilinear"):
        fsd.head_matrix(VocabValueHead(8, arch="mlp"))


def test_rank_one_M_makes_the_two_reductions_agree():
    """'Mass-weighted mean of M^T e_a' and 'top right-singular vector' coincide exactly when M is
    rank one -- that is the case BASELINES_SPEC's 'or equivalently' silently assumes."""
    torch.manual_seed(0)
    H, V = 6, 10
    u, v = torch.randn(H), torch.randn(H)
    head = VocabValueHead(H, arch="bilinear")            # full H x H, one Linear
    with torch.no_grad():
        head.net[0].weight.copy_(torch.outer(u, v))     # M = u v^T, rank 1
    W = torch.randn(V, H)
    counts = torch.arange(1, V + 1)
    v_mass, v_svd, cos, _ = fsd.probe_directions(head, W, counts)
    assert cos == pytest.approx(1.0, abs=1e-6)


def test_full_rank_M_lets_the_two_reductions_disagree():
    """The converse: with a well-conditioned M they need not agree, so reporting the cosine is the
    only way to know whether 'or equivalently' held on the head actually being used."""
    torch.manual_seed(3)
    H, V = 16, 40
    head = VocabValueHead(H, arch="bilinear")
    with torch.no_grad():
        head.net[0].weight.copy_(torch.eye(H) + 0.01 * torch.randn(H, H))
    _, _, cos, sv = fsd.probe_directions(head, torch.randn(V, H), torch.ones(V, dtype=torch.long))
    assert 0.0 <= cos <= 1.0
    assert sv[0] / sv[1] < 1.5                           # nowhere near rank-1
    assert cos < 0.9


def test_mass_weighting_actually_uses_the_token_counts():
    """A histogram-blind reduction would return the same vector however the actions are
    distributed, which would quietly make v_probe independent of the decode distribution."""
    torch.manual_seed(1)
    H, V = 8, 5
    head = VocabValueHead(H, arch="bilinear")
    with torch.no_grad():
        head.net[0].weight.copy_(torch.randn(H, H))
    W = torch.randn(V, H)
    a, _, _, _ = fsd.probe_directions(head, W, torch.tensor([100, 1, 1, 1, 1]))
    b, _, _, _ = fsd.probe_directions(head, W, torch.tensor([1, 1, 1, 1, 100]))
    cos = torch.dot(a / a.norm(), b / b.norm())
    assert abs(float(cos)) < 0.999


# --- step size: the lambda sweep must not pay for a decomposition per fit ------------------- #

def test_power_iteration_matches_the_exact_spectral_norm():
    torch.manual_seed(0)
    X = torch.randn(200, 30)
    exact = float(torch.linalg.matrix_norm(X, ord=2) ** 2)
    assert fsd.spectral_norm_sq(X) == pytest.approx(exact, rel=1e-4)


def test_power_iteration_handles_a_rank_deficient_and_a_zero_matrix():
    X = torch.zeros(10, 5)
    assert fsd.spectral_norm_sq(X) == 0.0
    u = torch.randn(10, 1)
    v = torch.randn(1, 5)
    R = u @ v                                            # rank 1
    assert fsd.spectral_norm_sq(R) == pytest.approx(float(torch.linalg.matrix_norm(R, ord=2) ** 2),
                                                    rel=1e-5)


def test_a_supplied_lipschitz_gives_the_same_solution_as_computing_it():
    """Threading L through the sweep is a performance change only -- if it moved the solution it
    would silently alter which coordinates the probe selects."""
    X, y, _ = _sep(n=300, d=15, k=3, seed=2)
    L = 0.25 * fsd.spectral_norm_sq(X) / X.shape[0]
    a, ba = fsd.fit_l1_logistic(X, y, lam=1e-3, iters=300)
    b, bb = fsd.fit_l1_logistic(X, y, lam=1e-3, iters=300, lipschitz=L)
    assert torch.allclose(a, b, atol=1e-6) and float(ba) == pytest.approx(float(bb), abs=1e-6)


def test_an_inflated_lipschitz_still_converges_to_the_same_support():
    """The 1.01x safety factor on the estimate must not change the answer, only the step length."""
    X, y, _ = _sep(n=300, d=15, k=3, seed=4)
    L = 0.25 * fsd.spectral_norm_sq(X) / X.shape[0]
    base, _ = fsd.fit_l1_logistic(X, y, lam=5e-3, iters=800, lipschitz=L)
    infl, _ = fsd.fit_l1_logistic(X, y, lam=5e-3, iters=800, lipschitz=1.01 * L)
    assert set(torch.nonzero(base).flatten().tolist()) == set(torch.nonzero(infl).flatten().tolist())
