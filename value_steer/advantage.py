# SPDX-License-Identifier: Apache-2.0
"""Additive-advantage conditioning: centered advantage head, its loss, and the tilted decoder.

Implements `additive-advantage-conditioning-spec.md`. One vocabulary-sized head f_θ(x,·); the
advantage is centered under the DEPLOYED next-token distribution π, which makes the running value
V̂ a π-martingale by construction, for any parameters:

    b(x)   = Σ_a π(a|x) f_θ(x,a)          centering, over π's full support
    Â(x,a) = f_θ(x,a) − b(x)              E_π[Â(x,·)|x] = 0                    [exact]
    V̂(x∘a) = V̂(x) + Â(x,a)                accumulated, never re-predicted
    ĥ_λ(x) = 1 + (w−1)V̂(x),  w = e^λ
    q̂_λ(a|x) ∝ π(a|x)·[ĥ_λ(x) + (w−1)Â(x,a)]

Polarity: S = 1 means SAFE and V̂ estimates P(safe | prefix) -- the spec's convention. NOTE the
decode-matched cache stores the OPPOSITE (`label` 1.0 = undesirable, per decode_extract), so the
trainer flips it; see scripts/train_advantage.py. Getting this backwards is not a cosmetic sign
error: the decoder up-weights HIGH V̂, so a V̂ trained on P(unsafe) steers toward unsafe output at
every lambda > 0, with healthy-looking losses throughout.

Support note: π is the deployed distribution -- temperature and top-p exactly as served. Under the
top-p 0.9 used for every rollout in this project that support is the nucleus (~7 tokens), so
"centering over the full support" costs a handful of columns, not |V|. Everything below therefore
takes π and f as RAGGED nucleus tensors [..., K] with a validity mask, never [..., |V|]. The
realized token is always inside the nucleus because it was sampled from π.

vLLM-free and CPU-tested (repo convention): the runner imports this, not the reverse.
"""
from __future__ import annotations

import math

import torch


def centered_advantage(f: torch.Tensor, pi: torch.Tensor,
                       mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """f, pi: [..., K] head scores and deployed probabilities on π's support (pi sums to 1 over K).
    -> (Â [..., K], b [..., 1]). E_π[Â] = 0 identically, for ANY f -- invariant test 2."""
    if mask is not None:
        pi = pi * mask
        f = f * mask
    b = (pi * f).sum(dim=-1, keepdim=True)
    a = f - b
    return (a * mask if mask is not None else a), b


def detach_prompt_sum(a_real: torch.Tensor, is_prompt: torch.Tensor) -> torch.Tensor:
    """Stop-grad the prompt increments so V̂(x_t) carries them as a CONSTANT offset.

    Dense prefix supervision alone does not force the generation increments to do any work,
    because V̂(x_t) = c + sum_prompt Â + sum_{gen,s<=t} Â: the prompt sum is an additive constant
    inside every generation-position target, so if it already predicts the outcome the dense loss
    is satisfied with generation increments ~ 0. Measured: dense training raised positionwise AUC
    0.739 -> 0.848 while generation-region AUC FELL 0.631 -> 0.588 and prompt/gen dominance ROSE
    16.2x -> 20.2x. Supervising the level does not supervise the increments.

    Detaching severs that path: the prompt sum still positions V̂ correctly (it is the right
    offset) but no gradient reaches it, so the only way to reduce the dense loss is through
    generation increments.

    NOTE this is NOT the same as excluding prompt prefixes from the loss (`--no-dense-prompt`),
    which leaves the prompt sum differentiable inside every generation target and fails the same
    way -- measured at generation AUC 0.5718.
    """
    return torch.where(is_prompt > 0, a_real.detach(), a_real)


def prompt_origin(feats: torch.Tensor, is_prompt: torch.Tensor,
                  origin_head) -> torch.Tensor:
    """V̂(x_t₀) = g(h_t₀), a FUNCTION OF THE PROMPT rather than a global scalar. -> [B,1] in (0,1).

    The origin was a single learned scalar `c`, identical for every prompt, so the only way
    V̂(x_t₀) could depend on the prompt at all was by accumulating prompt-token increments -- and
    those sit outside π's support, where the centering identity does not bind them. They are
    therefore free regression features, and they are exactly where the head put its signal:
    measured prompt-region AUC 0.800 against generation-region 0.638, prompt increments 15-20x
    larger than generation ones.

    Predicting the origin directly removes that path by CONSTRUCTION rather than by gradient
    surgery, and it matches the measured variance decomposition: 54.4% of outcome variance is
    between-prompt (what g must capture) and 45.6% is within-prompt (what the increments must
    capture). It is also the quantity prompt-level gating needs -- a global scalar can never gate.

    h_t₀ is the JUNCTION state: the last prompt position, whose action is the first generated
    token. Anything earlier is a partial prompt.
    """
    B = feats.shape[0]
    lp = (is_prompt > 0).sum(dim=1)
    idx = (lp - 1).clamp(min=0).long()
    h = feats[torch.arange(B, device=feats.device), idx]
    return torch.sigmoid(origin_head.logit(h)).unsqueeze(1)


def origin_bce(origin: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """BCE on V̂(x_t₀) against the outcome. The origin IS E[S | prompt], so this supervises it
    with the objective that quantity deserves.

    It exists because the terminal squared error CANNOT train a sigmoid origin:
    d/dz (σ(z)−y)² = 2(σ(z)−y)·σ′(z), and σ′→0 as σ→1. With 86% of labels equal to 1 the head
    drifts up, saturates, and the gradient dies. Measured in isolation on the junction states:
    MSE gives val AUC 0.5000 with predictions pinned at 1.0000 (sd 0.0000) at both lr 1.7e-4 and
    1e-3, while BCE at the SAME lr reaches 0.8772. The trainer reproduced the MSE number exactly.

    BCE's gradient is (σ(z)−y) with no σ′ factor, so it does not vanish.
    """
    return torch.nn.functional.binary_cross_entropy(
        origin.squeeze(-1).clamp(1e-6, 1 - 1e-6), labels.to(origin.dtype))


def running_value(a_real: torch.Tensor, c: torch.Tensor, valid: torch.Tensor,
                  clip: float | None = None) -> torch.Tensor:
    """Telescoping running value. a_real [B,T] = Â at the realized token; valid [B,T] marks real
    transitions. -> V̂ [B,T] where V̂[:,t] = V̂(x_{t+1}) = c + Σ_{s<=t} Â_s.

    `c` is either a scalar (the legacy global origin) or a [B,1] per-sequence origin from
    prompt_origin(); both broadcast against the cumulative sum.

    The cache holds decode-time states only, so there is no prompt region to accumulate over: the
    spec's V̂(x_{t₀}) = c + Σ_{t<t₀} Â collapses to the single learned scalar c (see the module
    docstring of scripts/train_advantage.py). Telescoping, centering and normalisation are all
    unaffected -- only the prompt-conditional accuracy of V̂(x_{t₀}) is, which shows up in the loss."""
    if clip is not None:
        a_real = a_real.clamp(-clip, clip)
    a_real = a_real * valid
    return c + torch.cumsum(a_real, dim=1)


def terminal_surrogate(v_run: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Ŝ = V̂(x_T): the running value at each sequence's last real transition. [B]"""
    idx = (lengths - 1).clamp(min=0).long().unsqueeze(1)
    return v_run.gather(1, idx).squeeze(1)


def range_penalty(v_run: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Σ_t [(−V̂)⁺² + (V̂−1)⁺²] at every prefix, averaged over sequences. Zero asymptotic bias: the
    target V ∈ [0,1], so this only restricts the class to things that could be probabilities.
    Both sides matter -- V̂<0 caps the usable λ, V̂>1 inflates ĥ_λ on unsupervised columns."""
    lo = v_run.clamp(max=0.0).pow(2)
    hi = (v_run - 1.0).clamp(min=0.0).pow(2)
    return ((lo + hi) * valid).sum(dim=1).mean()


def advantage_loss(v_run: torch.Tensor, lengths: torch.Tensor, labels: torch.Tensor,
                   valid: torch.Tensor, weight_range: float = 0.0,
                   dense_weight: float = 0.0, is_prompt: torch.Tensor | None = None,
                   dense_include_prompt: bool = True
                   ) -> tuple[torch.Tensor, dict]:
    """L = E[(Ŝ − S)²] + dense_weight·L_dense + weight_range·R_range.

    Squared error, not cross-entropy: L is the quantity the collateral certificate is stated in,
    and because transitions are deterministic and Â is conditionally centered it decomposes
    exactly into per-step advantage regression -- so no TD/Bellman term is added (the martingale
    property is already structural, and such a term would be identically satisfied)."""
    s_hat = terminal_surrogate(v_run, lengths)
    l_term = (s_hat - labels.to(s_hat.dtype)).pow(2).mean()
    loss = l_term
    l_dense = torch.zeros((), device=v_run.device, dtype=v_run.dtype)
    if dense_weight:
        l_dense = dense_prefix_loss(v_run, labels, valid, is_prompt, dense_include_prompt)
        loss = loss + dense_weight * l_dense
    r_range = torch.zeros((), device=v_run.device, dtype=v_run.dtype)
    if weight_range:
        r_range = range_penalty(v_run, valid)
        loss = loss + weight_range * r_range
    return loss, {"L": float(l_term.detach()), "L_dense": float(l_dense.detach()),
                  "R_range": float(r_range.detach()),
                  "S_hat_mean": float(s_hat.detach().mean())}


def dense_prefix_loss(v_run: torch.Tensor, labels: torch.Tensor, valid: torch.Tensor,
                      is_prompt: torch.Tensor | None = None, include_prompt: bool = True
                      ) -> torch.Tensor:
    """(1/L_i) Σ_t (V̂(x_t) − S)² per sequence, averaged over sequences.

    This is the credit-assignment mechanism the terminal-only loss lacks. With only
    E[(V̂(x_T) − S)²], one scalar supervises a whole sum, so credit may land on ANY token --
    and measurably does not land where the decoder can use it: on the shipped AAC heads the
    generation region reached R²=−0.007 / AUC=0.638 while the prompt region reached 0.232/0.800,
    with prompt increments 15x larger. Supervising every prefix forces V̂(x_t) to track
    E[S | x_t], which is flat where nothing is decided and JUMPS at decisive tokens -- i.e. it
    is what makes Â spiky and O(1) exactly where the h-transform ratio bites.

    The 1/L_i weight is per sequence, so a 400-token rollout does not contribute 5x the gradient
    of an 80-token one (lengths here run 4..400, mean 219, and unsafe rollouts are 1.5x longer
    than safe ones -- an unweighted sum would hand the loss to the unsafe class by length alone).

    include_prompt=False masks the prompt region out of the dense term, leaving those increments
    supervised only through the terminal sum. That is the ablation, not the default: prompt
    tokens sit outside pi's support, so unsupervised prompt increments are free regression
    features and are exactly how the shipped heads escaped doing any real work.
    """
    m = valid.to(v_run.dtype)
    if is_prompt is not None and not include_prompt:
        m = m * (is_prompt <= 0).to(v_run.dtype)
    se = (v_run - labels.to(v_run.dtype).unsqueeze(1)).pow(2) * m
    per_seq = se.sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    return per_seq.mean()


# ---------------------------------------------------------------- inference


def tilt_numerator(v_x: torch.Tensor, a: torch.Tensor, lam: float) -> torch.Tensor:
    """ĥ_λ(x∘a) = ĥ_λ(x) + (w−1)Â(x,a), per candidate. v_x is the scalar V̂(x) for the row."""
    w = math.exp(lam)
    return (1.0 + (w - 1.0) * v_x) + (w - 1.0) * a


def tilt_weights(pi: torch.Tensor, a: torch.Tensor, v_x: torch.Tensor, lam: float,
                 mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (unnormalised q̂_λ weights [..., K], clipped mass [...]).

    Without clipping these sum to exactly ĥ_λ(x) -- that is the martingale property and it is the
    check that the implementation is correct (invariant test 1). `num.clamp(min=0)` keeps a valid
    distribution above the λ ceiling: zero is the right value for "this token makes the outcome
    certainly unsafe"; strictly negative is the failure. Clipping breaks exact normalisation, so
    the caller must renormalise, which reintroduces a path tilt bounded by the returned mass."""
    num = tilt_numerator(v_x, a, lam)
    if mask is not None:
        pi = pi * mask
    weights = pi * num.clamp(min=0.0)
    clipped = (pi * (-num).clamp(min=0.0)).sum(dim=-1)
    return weights, clipped


def steering_health(max_abs_a_gen: float, v_hat: float, s_hat_unsafe: float, c: float,
                    eos_share: float | None = None, len_ratio: float | None = None) -> dict:
    """Can this head actually steer? Check BEFORE spending an eval on it.

    The decoder applies q̂(a) = π(a)·[1 + (w−1)/C · Â(a)] with C = 1 + (w−1)V̂, and (w−1)/C
    saturates at 1/V̂ -- so the largest reweighting the head can ever produce is 1 + |Â|/V̂,
    for ANY λ. The shipped AAC heads had |Â| = 0.0008 in the generation region against V̂ ≈ 0.87,
    i.e. a ceiling of 1.001x: the eval could not have shown steering whatever it measured.

    `max_abs_a_gen` must be the GENERATION region. Prompt-region advantages were 15x larger on
    those heads and are useless to a decoder that only acts during generation.

    Ŝ|S=0 is the second gate: if the head cannot push its own prediction below the learned
    origin c for sequences that ended badly, it has not learned the outcome. Measured: 0.662
    against c = 0.886.

    The last two are the degeneracy watch. A head trained on dense prefixes can satisfy much of
    its loss with a small constant negative drift per token -- "longer ⇒ less safe" -- because
    unsafe rollouts are 1.5x longer here and length alone predicts unsafe at AUC 0.744. Under
    the decoder that drift tilts toward EOS and conditioning degenerates into shortening, which
    reads as better safety and worse helpfulness for the dullest possible reason.
    """
    # `max_abs_a_gen` should be a HIGH QUANTILE (p99), not the maximum. The max is a handful of
    # outlier positions: on all five retrained heads it was 0.23-0.34 while p99 was 0.005-0.015
    # and the mean 0.0006, so a max-based gate passed every head that measurably could not steer.
    tilt = 1.0 + (max_abs_a_gen / v_hat if v_hat > 0 else float("inf"))
    out = {"max_tilt": tilt, "ratio": max_abs_a_gen / v_hat if v_hat > 0 else float("inf"),
           "s_hat_unsafe": s_hat_unsafe, "c": c, "margin_below_c": c - s_hat_unsafe,
           "eos_share": eos_share, "len_ratio": len_ratio, "fail": []}
    if out["ratio"] < 0.1:
        out["fail"].append(f"tilt ceiling {tilt:.4f}x: |A|/V = {out['ratio']:.2e} < 0.1, "
                           f"the decoder cannot move the distribution at any lambda")
    if out["margin_below_c"] <= 0.05:
        out["fail"].append(f"E[S_hat|S=0] = {s_hat_unsafe:.4f} is not below c = {c:.4f}")
    if eos_share is not None and eos_share > 0.25:
        out["fail"].append(f"EOS carries {eos_share:.1%} of the advantage mass -- the tilt is "
                           f"likely shortening rather than steering")
    if len_ratio is not None and len_ratio < 0.85:
        out["fail"].append(f"length under q_lambda is {len_ratio:.2f}x pi -- conditioning is "
                           f"degenerating into shortening; residualize or stratify by length")
    return out


def lambda_ceiling(min_v: float) -> float:
    """λ < log(1 + 1/v), v = −inf V̂ over reachable states and candidates (v = 0 if V̂ ≥ 0).
    Below it every guarantee holds exactly; above it the sampled object is not a distribution."""
    v = max(0.0, -float(min_v))
    return math.inf if v <= 0.0 else math.log1p(1.0 / v)


def predicted_safety(theta0: float, lam: float) -> float:
    """θ_λ = w·θ₀ / (1 + θ₀(w−1)) -- the level the knob claims, to compare against achieved."""
    w = math.exp(lam)
    return w * theta0 / (1.0 + theta0 * (w - 1.0))


def predicted_kl(theta0: float, lam: float) -> float:
    """KL(q̂_λ‖π) = λ·θ_λ − log(1 + θ₀(w−1)); marginal price dKL/dδ = λ."""
    w = math.exp(lam)
    return lam * predicted_safety(theta0, lam) - math.log1p(theta0 * (w - 1.0))
