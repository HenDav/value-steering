"""score_allowed (gathered LM-head rows) must equal the full projection prefiltered to the same allowed set."""
import torch

from value_steer.steering_ops import apply_prefilter, score_allowed


def _case(R=5, H=16, V=40, seed=0, pad=8):
    g = torch.Generator().manual_seed(seed)
    vh = torch.randn(R, H, generator=g); W = torch.randn(V + pad, H, generator=g)          # padded vocab, as vLLM's lm_head
    allowed = torch.rand(R, V, generator=g) < 0.3
    allowed[0] = False; allowed[0, 3] = True                                                 # a one-token support
    allowed[1] = True                                                                        # a full support
    return vh, W, allowed


def test_matches_full_projection():
    vh, W, allowed = _case()
    full = apply_prefilter((vh @ W[: allowed.shape[1]].T).float(), allowed, row_guard=False)
    z = score_allowed(vh, W, allowed)
    assert torch.equal(torch.isinf(z), torch.isinf(full)), "the +inf pattern must be exactly the forbidden set"
    fin = ~torch.isinf(full)
    assert torch.allclose(z[fin], full[fin], atol=1e-5, rtol=1e-5)


def test_scale_and_argmin_stay_inside_allowed():
    vh, W, allowed = _case(seed=1)
    z = score_allowed(vh, W, allowed, scale=0.5)
    full = apply_prefilter((vh @ W[: allowed.shape[1]].T).float() * 0.5, allowed, row_guard=False)
    fin = ~torch.isinf(full)
    assert torch.allclose(z[fin], full[fin], atol=1e-5, rtol=1e-5)
    assert bool(allowed.gather(1, z.argmin(dim=1, keepdim=True)).all()), "argmin (the no-survivor fallback) must be an allowed token"


def test_empty_batch():
    z = score_allowed(torch.zeros(0, 4), torch.zeros(10, 4), torch.zeros(0, 6, dtype=torch.bool))
    assert z.shape == (0, 6)
