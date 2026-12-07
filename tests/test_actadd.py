"""CPU tests for the fork-faithful, CUDA-graph-safe ActAdd ops (steering_ops ActAdd section)."""
import pytest
import torch

from value_steer.steering_ops import (
    actadd_layer_map,
    apply_actadd,
    fill_actadd_coef,
    validate_actadd_cfg,
)


def _fill(positions, req_idx, start, factor, n, m=16):
    out = torch.full((m,), 7.0)                         # stale garbage must be cleared
    return fill_actadd_coef(out, torch.tensor(positions), torch.tensor(req_idx),
                            torch.tensor(start), torch.tensor(factor, dtype=torch.float32), n)


def test_post_instruction_mask_matches_fork():
    # req0: prompt of 6, eoi at 3, prefill rows 0..5 -> steer 3,4,5; req1: decode row at pos 9, eoi 4 -> steer
    c = _fill([0, 1, 2, 3, 4, 5, 9], [0, 0, 0, 0, 0, 0, 1], [3, 4], [2.0, -1.5], n=7)
    assert c[:7].tolist() == [0, 0, 0, 2.0, 2.0, 2.0, -1.5]
    assert c[7:].abs().sum() == 0                     # padding rows zero


def test_never_steer_request_and_all_mode():
    c = _fill([0, 1, 2, 0, 1], [0, 0, 0, 1, 1], [-1, 0], [3.0, 3.0], n=5)
    assert c[:5].tolist() == [0, 0, 0, 3.0, 3.0]


def test_padding_rows_beyond_n_zero():
    c = _fill([5, 6, 0, 0], [0, 0, 0, 0], [0], [1.0], n=2)
    assert c.tolist()[:4] == [1.0, 1.0, 0, 0]


def test_apply_actadd_zero_rows_bit_identical_bf16():
    x = torch.randn(5, 8).to(torch.bfloat16)
    d = torch.randn(8).to(torch.bfloat16)
    coef = torch.tensor([0, 2.0, 0, -1.0, 0, 9.0])     # longer than x: graph-padded buffer
    y = apply_actadd(x, coef, d)
    assert torch.equal(y[[0, 2, 4]], x[[0, 2, 4]])
    # steered rows equal the fork's formula: x + (coef * d.to(dtype)) in bf16
    assert torch.equal(y[1], x[1] + 2.0 * d)
    assert torch.equal(y[3], x[3] + (-1.0) * d)


def test_layer_map_shifts_by_one_and_skips_none():
    m = actadd_layer_map({4: torch.ones(3), 5: None, 6: torch.zeros(3)}, n_layers=36)
    assert sorted(m) == [3, 5]
    with pytest.raises(ValueError):
        actadd_layer_map({0: torch.ones(3)}, n_layers=36)
    with pytest.raises(ValueError):
        actadd_layer_map({5: None}, n_layers=36)


def _cfg(**kw):
    base = dict(n_layers=36, midsteer_enabled=False, steer_enabled=False, never_mask=True,
                enforce_eager=False, prefix_caching=False, compile_cache_disabled=True)
    base.update(kw)
    return base


def test_validator_refusals():
    ok = {"positions": "all", "factor": 2.0}
    assert validate_actadd_cfg(ok, **_cfg()) == ("all", 2.0)
    for bad, kw in [({"positions": "x", "factor": 1}, {}), (ok, {"prefix_caching": True}),
                    (ok, {"never_mask": False}), (ok, {"midsteer_enabled": True}),
                    (ok, {"compile_cache_disabled": False}), ({"positions": "all"}, {})]:
        with pytest.raises(ValueError):
            validate_actadd_cfg(bad, **_cfg(**kw))
    assert validate_actadd_cfg(ok, **_cfg(compile_cache_disabled=False, enforce_eager=True))[0] == "all"


def test_presence_penalty_teacher_forced_matches_stepwise_loop():
    import torch

    from value_steer.steering_ops import presence_penalty_teacher_forced
    g = torch.Generator().manual_seed(0)
    T, V = 37, 50
    logits = torch.randn(T, V, generator=g).to(torch.bfloat16)
    ids = torch.randint(0, 12, (T,), generator=g)          # small range: plenty of repeats
    got = presence_penalty_teacher_forced(logits, ids, 1.5, chunk=5)
    ref = logits.float().clone()
    for t in range(T):
        seen = torch.zeros(V, dtype=torch.bool)
        seen[ids[:t]] = True
        ref[t] -= 1.5 * seen.float()
    assert got.dtype == torch.float32
    assert torch.equal(got, ref)
    assert torch.equal(presence_penalty_teacher_forced(logits, ids, 0.0), logits.float())
    assert torch.equal(got[0], logits[0].float())           # nothing emitted before the first step
