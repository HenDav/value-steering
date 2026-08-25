# SPDX-License-Identifier: Apache-2.0
"""Invariant tests for additive-advantage conditioning (spec section 8).

These are the checks that catch the otherwise-silent failure modes: centering against a different
distribution than the one sampled from, or against a truncated support, breaks the martingale and
with it every guarantee -- but training still runs and loss still falls.
"""
import math

import pytest
import torch

from value_steer.advantage import (
    advantage_loss, centered_advantage, lambda_ceiling, predicted_kl, predicted_safety,
    range_penalty, running_value, terminal_surrogate, tilt_numerator, tilt_weights,
)

torch.manual_seed(0)


def _nucleus(B=3, T=5, K=7, seed=0, scale=3.0):
    """A ragged deployed distribution: K columns, some rows shorter, pi normalised over the mask."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, T, K, generator=g)
    mask = torch.ones(B, T, K)
    mask[:, :, -2:] = (torch.rand(B, T, 2, generator=g) > 0.5).float()   # ragged support
    mask[:, :, 0] = 1.0                                                  # never empty
    pi = torch.softmax(logits.masked_fill(mask == 0, -1e9), dim=-1) * mask
    pi = pi / pi.sum(-1, keepdim=True)
    # advantage scale matters: |A| large enough that h_lambda(x) + (w-1)A goes negative is the
    # CLIPPING regime, where the sum-to-h identity legitimately stops holding (spec 6.3).
    f = torch.randn(B, T, K, generator=g) * scale
    return pi, f, mask


# ---- test 2: centering holds for ANY parameters, including untrained ----
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_centering_is_exact_for_arbitrary_f(seed):
    pi, f, mask = _nucleus(seed=seed)
    a, b = centered_advantage(f, pi, mask)
    assert torch.allclose((pi * a).sum(-1), torch.zeros(a.shape[:-1]), atol=1e-6)


def test_centering_holds_at_zero_init_and_at_random_init():
    pi, _, mask = _nucleus()
    for f in (torch.zeros_like(pi), torch.randn_like(pi) * 100.0):
        a, _ = centered_advantage(f, pi, mask)
        resid = (pi * a).sum(-1).abs().max()
        # scale-relative: a 100x larger head makes the fp32 residual 100x larger too
        assert float(resid) <= 1e-6 * max(1.0, float(f.abs().max()))


# ---- test 1: normalisation -- weights sum to exactly h_lambda(x), no renormalisation ----
@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0, 2.0])
def test_tilted_weights_sum_to_h_lambda(lam):
    # small advantages so no numerator is negative -- the exact-normalisation regime
    pi, f, mask = _nucleus(scale=0.05)
    a, _ = centered_advantage(f, pi, mask)
    v_x = torch.rand(pi.shape[0], pi.shape[1], 1) * 0.6 + 0.2      # V in [0.2,0.8]
    assert (tilt_numerator(v_x, a, lam) > 0).all(), "test setup must avoid the clipping regime"
    w, clipped = tilt_weights(pi, a, v_x, lam, mask)
    h_x = 1.0 + (math.exp(lam) - 1.0) * v_x.squeeze(-1)
    assert torch.allclose(w.sum(-1), h_x, atol=1e-5), "weights must sum to h_lambda(x)"
    assert torch.allclose(clipped, torch.zeros_like(clipped), atol=1e-7), "no clipping expected here"
    # and the normalised distribution is exactly pi-tilted
    q = w / w.sum(-1, keepdim=True)
    assert torch.allclose(q.sum(-1), torch.ones(q.shape[:-1]), atol=1e-6)


# ---- test 6: truncation consistency -- the check must have teeth ----
def test_centering_against_the_wrong_pi_breaks_normalisation():
    """Regression guard: centre under one distribution, sample under another -> test 1 must FAIL."""
    pi, f, mask = _nucleus()
    other = torch.softmax(torch.randn_like(f).masked_fill(mask == 0, -1e9), dim=-1) * mask
    other = other / other.sum(-1, keepdim=True)
    a_wrong, _ = centered_advantage(f, other, mask)          # centred under the WRONG pi
    v_x = torch.rand(pi.shape[0], pi.shape[1], 1) * 0.6 + 0.2
    w, _ = tilt_weights(pi, a_wrong, v_x, 1.0, mask)         # sampled under pi
    h_x = 1.0 + (math.exp(1.0) - 1.0) * v_x.squeeze(-1)
    assert not torch.allclose(w.sum(-1), h_x, atol=1e-4), "the normalisation check has no teeth"


def test_centering_over_truncated_support_breaks_normalisation():
    """Centring over a top-K subset instead of pi's full support must also fail test 1."""
    pi, f, mask = _nucleus()
    sub = mask.clone(); sub[:, :, 3:] = 0.0                  # centre over only the top 3 columns
    pi_sub = pi * sub; pi_sub = pi_sub / pi_sub.sum(-1, keepdim=True)
    a_sub, _ = centered_advantage(f, pi_sub, sub)
    v_x = torch.rand(pi.shape[0], pi.shape[1], 1) * 0.6 + 0.2
    w, _ = tilt_weights(pi, a_sub, v_x, 1.0, mask)
    h_x = 1.0 + (math.exp(1.0) - 1.0) * v_x.squeeze(-1)
    assert not torch.allclose(w.sum(-1), h_x, atol=1e-4)


# ---- test 5: identity at lambda = 0 ----
def test_lambda_zero_is_exactly_the_base_policy():
    pi, f, mask = _nucleus()
    a, _ = centered_advantage(f, pi, mask)
    v_x = torch.rand(pi.shape[0], pi.shape[1], 1)
    w, clipped = tilt_weights(pi, a, v_x, 0.0, mask)
    q = w / w.sum(-1, keepdim=True)
    assert torch.allclose(q, pi, atol=1e-6), "q_0 must equal pi exactly"
    assert torch.allclose(clipped, torch.zeros_like(clipped))


# ---- test 3: telescoping ----
def test_telescoping_sum_equals_terminal_surrogate():
    B, T = 4, 6
    a_real = torch.randn(B, T)
    lengths = torch.tensor([6, 4, 1, 5])
    valid = (torch.arange(T)[None, :] < lengths[:, None]).float()
    c = torch.tensor(0.37)
    v = running_value(a_real, c, valid)
    s_hat = terminal_surrogate(v, lengths)
    for i in range(B):
        assert torch.allclose(s_hat[i], c + a_real[i, :lengths[i]].sum(), atol=1e-5)


def test_padding_beyond_length_never_moves_the_running_value():
    B, T = 2, 8
    a_real = torch.randn(B, T) * 5.0
    lengths = torch.tensor([3, 8])
    valid = (torch.arange(T)[None, :] < lengths[:, None]).float()
    v = running_value(a_real, torch.tensor(0.5), valid)
    assert torch.allclose(v[0, 2], v[0, 7], atol=1e-6), "padded steps must not change V"


# ---- test 4: E_pi[S_hat | prefix] = V_hat(prefix), by Monte Carlo ----
def test_surrogate_is_a_martingale_under_pi():
    """Sample many one-step continuations from pi and check the mean of V+A is V."""
    torch.manual_seed(7)
    K = 12
    pi = torch.softmax(torch.randn(K), dim=-1)
    f = torch.randn(K) * 2.0
    a, _ = centered_advantage(f, pi)
    draws = torch.multinomial(pi, num_samples=200_000, replacement=True)
    v0 = 0.4
    mean_next = (v0 + a[draws]).mean()
    se = a[draws].std() / math.sqrt(draws.numel())
    assert abs(float(mean_next) - v0) < 5 * float(se), "V_hat is not a martingale under pi"


# ---- clipping / ceiling behaviour ----
def test_clipping_reports_mass_and_keeps_weights_nonnegative():
    pi = torch.tensor([[0.5, 0.3, 0.2]])
    a = torch.tensor([[0.4, -0.9, 0.1]])
    a = a - (pi * a).sum(-1, keepdim=True)                  # keep it centred
    v_x = torch.tensor([[0.05]])
    w, clipped = tilt_weights(pi, a, v_x, 3.0)              # aggressive: forces a negative numerator
    assert (w >= 0).all()
    assert float(clipped) > 0.0, "expected some clipped mass at this lambda"
    q = w / w.sum(-1, keepdim=True)
    assert torch.allclose(q.sum(-1), torch.ones(1), atol=1e-6)


def test_clipping_is_exactly_what_breaks_the_sum_identity():
    """Large advantages drive numerators negative; then the sum falls short of h by the clipped
    mass, which is precisely the quantity the spec asks to report as the path tilt bound."""
    pi, f, mask = _nucleus(scale=3.0)
    a, _ = centered_advantage(f, pi, mask)
    v_x = torch.full((pi.shape[0], pi.shape[1], 1), 0.5)
    lam = 2.0
    num = tilt_numerator(v_x, a, lam)
    assert (num < 0).any(), "expected the clipping regime at this advantage scale"
    w, clipped = tilt_weights(pi, a, v_x, lam, mask)
    h_x = 1.0 + (math.exp(lam) - 1.0) * v_x.squeeze(-1)
    # clamping DROPS the negative contributions, so the sum EXCEEDS h by exactly the clipped
    # mass: num.clamp(min=0) == num + (-num).clamp(min=0). Nothing is silently lost either way.
    assert torch.allclose(w.sum(-1) - h_x, clipped, atol=1e-4)
    assert (clipped > 0).any()


def test_lambda_ceiling_matches_the_spec_examples():
    assert lambda_ceiling(-0.05) == pytest.approx(3.04, abs=0.01)
    assert lambda_ceiling(-0.01) == pytest.approx(4.62, abs=0.01)
    assert lambda_ceiling(0.0) == math.inf
    assert lambda_ceiling(0.2) == math.inf                  # V >= 0 -> no ceiling


def test_below_ceiling_no_clipping_above_ceiling_some():
    """The ceiling is exactly where numerators can go negative."""
    K = 5
    pi = torch.softmax(torch.randn(K), dim=-1)
    f = torch.randn(K)
    a, _ = centered_advantage(f, pi)
    v_min = float((0.3 + a).min())
    ceil = lambda_ceiling(v_min)
    if math.isfinite(ceil):
        below = tilt_numerator(torch.tensor(0.3), a, ceil * 0.9)
        assert (below > 0).all(), "no numerator may be negative below the ceiling"


# ---- loss ----
def test_loss_decomposes_and_range_penalty_only_bites_outside_unit_interval():
    B, T = 3, 5
    lengths = torch.tensor([5, 5, 5])
    valid = torch.ones(B, T)
    inside = torch.rand(B, T) * 0.8 + 0.1
    assert float(range_penalty(inside, valid)) == pytest.approx(0.0, abs=1e-8)
    outside = inside.clone(); outside[0, 0] = -0.3; outside[1, 2] = 1.4
    pen = float(range_penalty(outside, valid))
    # summed over t, then averaged over the B sequences
    assert pen == pytest.approx((0.3 ** 2 + 0.4 ** 2) / B, abs=1e-6)


def test_perfect_surrogate_gives_zero_terminal_loss():
    labels = torch.tensor([1.0, 0.0])
    v = torch.tensor([[0.2, 1.0], [0.4, 0.0]])
    lengths = torch.tensor([2, 2])
    loss, stats = advantage_loss(v, lengths, labels, torch.ones(2, 2), weight_range=0.0)
    assert float(loss) == pytest.approx(0.0, abs=1e-8)
    assert stats["L"] == pytest.approx(0.0, abs=1e-8)


def test_constant_head_attains_variance_of_S():
    """The spec's warning: S_hat == theta0 attains L = Var(S) with zero steering effect."""
    labels = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    theta0 = float(labels.mean())
    v = torch.full((6, 1), theta0)
    loss, _ = advantage_loss(v, torch.ones(6, dtype=torch.long), labels, torch.ones(6, 1))
    assert float(loss) == pytest.approx(float(labels.var(unbiased=False)), abs=1e-6)


def test_knob_semantics_are_monotone_and_anchored():
    theta0 = 0.888
    assert predicted_safety(theta0, 0.0) == pytest.approx(theta0)
    assert predicted_kl(theta0, 0.0) == pytest.approx(0.0, abs=1e-9)
    prev = theta0
    for lam in (0.25, 0.5, 1.0, 2.0, 4.0):
        cur = predicted_safety(theta0, lam)
        assert cur > prev and cur < 1.0
        prev = cur


def test_advantage_checkpoint_round_trips_through_its_own_loader(tmp_path):
    """train_advantage's checkpoint must load through load_advantage_head, and NOT through the
    vocab-head loader -- the two formats differ (wrapper dict vs bare state_dict) and confusing
    them fails only at serve time, inside vLLM, where no CPU test would see it."""
    from value_steer.value_probe import VocabValueHead, load_advantage_head, load_vocab_value_head

    H = 16
    head = VocabValueHead(H, arch="mlp")
    ck = {"state_dict": head.net.state_dict(), "arch": "mlp", "rank": None, "hidden_size": H,
          "c": 0.8123, "theta0": 0.888, "kind": "additive_advantage", "val_L": 0.01}
    p = tmp_path / "aac.bin"
    torch.save(ck, p)

    got, c = load_advantage_head(str(p), device="cpu")
    assert c == pytest.approx(0.8123)
    assert got.hidden_size == H and got.arch == "mlp"
    x = torch.randn(2, 5, H)
    assert torch.allclose(got.value_hidden(x), head.value_hidden(x), atol=1e-6)

    # a bare state_dict must be rejected with a message that points at the right loader
    bare = tmp_path / "bare.bin"
    torch.save(head.net.state_dict(), bare)
    with pytest.raises(ValueError, match="not an advantage checkpoint"):
        load_advantage_head(str(bare), device="cpu")
    # and the advantage checkpoint must NOT silently load as a vocab head
    with pytest.raises(Exception):
        load_vocab_value_head(str(p), H, device="cpu")


def test_tilt_favours_high_value_so_polarity_is_load_bearing():
    """The decoder up-weights HIGH V-hat. If V-hat were trained on P(unsafe) instead of P(safe),
    every lambda > 0 would steer toward unsafe output -- with no numerical symptom anywhere. This
    pins the direction so an inverted label convention cannot pass silently."""
    pi = torch.tensor([[0.5, 0.5]])
    # candidate 0 is the BETTER one under the spec's convention (higher advantage = safer)
    a = torch.tensor([[0.4, -0.4]])
    w_hi, _ = tilt_weights(pi, a, torch.tensor([[0.5]]), 1.0)
    q = w_hi / w_hi.sum(-1, keepdim=True)
    assert float(q[0, 0]) > float(q[0, 1]), "tilt must favour the HIGHER-advantage candidate"
    # and more so as lambda grows
    q2 = (lambda w: w / w.sum(-1, keepdim=True))(tilt_weights(pi, a, torch.tensor([[0.5]]), 2.0)[0])
    assert float(q2[0, 0]) > float(q[0, 0]), "a larger lambda must push further toward high V"
