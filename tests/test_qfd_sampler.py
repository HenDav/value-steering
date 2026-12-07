"""QFD sampler, pure parts (CPU): the counter noise, the candidate warp, the coupled step, activation addition.

The reference numbers (KEYS, UNIFORM_BITS, COLUMNS, RECORDS) are the values of the implementation that
produced the paper's generations, on the same inputs."""
import json
import math

import pytest
import torch

from value_steer.qfd import coupled as C
from value_steer.qfd.ops import (
    add_steering,
    candidate_count,
    candidate_warp,
    fill_steering_coef,
    steering_layer_map,
)

SEEDS = [0, 1, 5956668931626113155, (1 << 63) - 1]
POSITIONS = [0, 7, 2062, 40959]
TOKENS = [0, 1, 106, 262143]
KEYS = [937260802, 912895345, 2931670201, 2591799387]
UNIFORM_BITS = [[1055099302, 1057991925, 1050516858, 1048753718],
                [1062658721, 1057822639, 1054979186, 1031754288],
                [1045051996, 1048155484, 1060793959, 1061219251],
                [1050754782, 1063268715, 1049396138, 1058453985]]


def test_counter_noise():
    keys = C.row_keys(torch.tensor(SEEDS), torch.tensor(POSITIONS))
    assert keys.tolist() == KEYS
    u = C.uniforms(keys, torch.tensor([TOKENS] * 4))
    assert u.view(torch.int32).tolist() == UNIFORM_BITS
    assert torch.equal(C.gumbel(keys, torch.tensor([TOKENS] * 4)), -torch.log(-torch.log(u)))


def test_noise_is_finite_and_independent_of_the_batch():
    g = torch.Generator().manual_seed(0)
    seed = torch.randint(0, 2 ** 62, (50,), generator=g)
    pos = torch.randint(0, 40000, (50,), generator=g)
    tok = torch.randint(0, 262144, (50, 1024), generator=g)
    noise = C.gumbel(C.row_keys(seed, pos), tok)
    assert torch.isfinite(noise).all()
    perm = torch.randperm(50, generator=g)
    assert torch.equal(C.gumbel(C.row_keys(seed[perm], pos[perm]), tok[perm]), noise[perm])
    assert torch.equal(C.gumbel(C.row_keys(seed[:3], pos[:3]), tok[:3, :7]), noise[:3, :7])


def test_ties_go_to_the_smallest_token_id():
    s = torch.tensor([[1.0, 3.0, 3.0, 3.0]])
    assert C.argmax_min_id(s, torch.tensor([[9, 7, 2, 5]])).tolist() == [2]


def _vllm_warp(logits, k, p):
    """The support of vLLM's top-k / top-p filter on the full vocabulary (its PyTorch implementation)."""
    srt, order = logits.sort(dim=-1, descending=False, stable=True)
    if k > 0:
        cutoff = srt[:, logits.shape[1] - k].unsqueeze(1)
        srt = srt.masked_fill(srt < cutoff, float("-inf"))
    if p < 1.0:
        mask = torch.cumsum(srt.softmax(dim=-1), dim=-1) <= 1 - p
        mask[:, -1] = False
        srt = srt.masked_fill(mask, float("-inf"))
    return torch.isfinite(torch.empty_like(srt).scatter_(1, order, srt))


@pytest.mark.parametrize("k,p", [(64, 0.95), (20, 0.95), (10, 1.0)])
def test_candidate_warp_equals_the_full_sort_under_top_k(k, p):
    g = torch.Generator().manual_seed(k)
    V = 5000
    for scale in (0.5, 2.0, 8.0):
        # bfloat16 values: many exact ties, as in a real model's logits
        logits = (torch.randn(32, V, generator=g) * scale).to(torch.bfloat16).float()
        M = candidate_count(V, k)
        vals, idx0 = torch.topk(logits, M, dim=1, sorted=True)
        _, idx, keep, redo = candidate_warp(vals, idx0, k, p, V)
        support = torch.zeros(32, V, dtype=torch.bool).scatter_(1, idx, keep)
        rows = ~redo
        assert rows.any()
        assert torch.equal(support[rows], _vllm_warp(logits, k, p)[rows])


def test_candidate_warp_nucleus_without_top_k():
    g = torch.Generator().manual_seed(1)
    V, p = 5000, 0.95
    logits = (torch.randn(32, V, generator=g) * 6).to(torch.bfloat16).float()
    vals, idx0 = torch.topk(logits, candidate_count(V, -1), dim=1, sorted=True)
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    asc, idx, keep, redo = candidate_warp(vals, idx0, -1, p, V, lse)
    prob = (asc - lse).exp()
    mass = (prob * keep).sum(dim=1)
    smallest = torch.where(keep, prob, torch.ones_like(prob)).min(dim=1).values
    rows = ~redo
    assert rows.any()
    assert (mass[rows] >= p - 1e-4).all() and (mass[rows] - smallest[rows] < p + 1e-4).all()
    # vLLM's order: values ascending, ties by ascending token id
    assert (asc[:, 1:] >= asc[:, :-1]).all()
    assert ((asc[:, 1:] > asc[:, :-1]) | (idx[:, 1:] > idx[:, :-1])).all()


def test_candidate_warp_flags_undecidable_rows():
    V, k = 200, 4
    logits = torch.zeros(1, V)                          # every logit ties at the k-th value
    vals, idx0 = torch.topk(logits, candidate_count(V, k), dim=1, sorted=True)
    assert candidate_warp(vals, idx0, k, 0.95, V)[3].tolist() == [True]
    flat = torch.zeros(1, 5000)                         # the nucleus reaches past 1024 candidates
    vals, idx0 = torch.topk(flat, 1024, dim=1, sorted=True)
    lse = torch.logsumexp(flat, dim=-1, keepdim=True)
    assert candidate_warp(vals, idx0, -1, 0.95, 5000, lse)[3].tolist() == [True]


# ---------------------------------------------------------------- a hand-made two-request batch
THRESHOLDS = [1.0, -1.0]
BETAS = [1.0, 0.1]
WS = [0.5, 2.0]
VALID = [[True, True], [True, False], [True, True]]


def _step(t):
    """Step t on four candidates (token ids 3, 5, 8, 13); request b's second step is one vLLM discards."""
    idx = torch.tensor([[13, 8, 5, 3], [3, 5, 8, 13]])
    keep = torch.tensor([[False, True, True, True], [True, True, True, False]])
    raw = torch.tensor([[-2.0, 0.0, 0.5, 1.0], [1.5, 1.0, -0.5, -3.0]]) + 0.25 * t
    z = torch.tensor([[0.0, 2.0, -2.0, 0.5], [3.0, 2.0, 1.5, -4.0]]) - 1.5 * t
    s = torch.where(keep, raw, torch.tensor(float("-inf")))
    g = C.gumbel(C.row_keys(torch.tensor([11, 12]), torch.tensor([20 + t, 30 + t])), idx)
    pi = torch.softmax(raw, dim=1) * 0.9
    return idx, keep, z, raw, s, g, pi


COLUMNS = [[3, 1], [2, 2], [3, 0]]
RECORDS = json.loads("""{
 "a": {
  "lpi": -2.5408090353012085,
  "own_lmu": 0.0,
  "n_fallback": 0,
  "steps": 3,
  "chk": -2905576631158439936,
  "redo_steps": 0,
  "vasq": [
   {
    "d": 0.07594245672225952,
    "L": 0.6483641862869263,
    "mis_gen": -1
   },
   {
    "d": -2.9614136815071106,
    "L": 2.762802839279175,
    "mis_gen": 0
   }
  ],
  "args": [
   {
    "d": -Infinity,
    "L": 2.5408090353012085,
    "mis_gen": 0
   },
   {
    "d": -Infinity,
    "L": 3.0408090949058533,
    "mis_gen": 0
   }
  ],
  "qfd": [
   {
    "forked": false,
    "fork_gen": -1,
    "fork_tok": -1,
    "lmu": -2.3346163630485535,
    "lpi_at_fork": 0.0,
    "fork_lmu_tok": 0.0,
    "fork_lpi_tok": 0.0,
    "mis_gen": -1
   },
   {
    "forked": true,
    "fork_gen": 0,
    "fork_tok": 5,
    "lmu": 0.0,
    "lpi_at_fork": 0.0,
    "fork_lmu_tok": 0.0,
    "fork_lpi_tok": -1.180269718170166,
    "mis_gen": 0
   }
  ],
  "prev": {
   "lpi": -1.8605393767356873,
   "own_lmu": 0.0,
   "n_fallback": 0,
   "steps": 2,
   "chk": -4674808280493588480,
   "redo_steps": 0,
   "vasq": [
    {
     "d": 0.06516796350479126,
     "L": 0.5684243440628052,
     "mis_gen": -1
    },
    {
     "d": -2.8242838382720947,
     "L": 2.2082793712615967,
     "mis_gen": 0
    }
   ],
   "args": [
    {
     "d": -Infinity,
     "L": 1.8605393767356873,
     "mis_gen": 0
    },
    {
     "d": -Infinity,
     "L": 2.360539436340332,
     "mis_gen": 0
    }
   ],
   "qfd": [
    {
     "forked": false,
     "fork_gen": -1,
     "fork_tok": -1,
     "lmu": -1.6543467044830322,
     "lpi_at_fork": 0.0,
     "fork_lmu_tok": 0.0,
     "fork_lpi_tok": 0.0,
     "mis_gen": -1
    },
    {
     "forked": true,
     "fork_gen": 0,
     "fork_tok": 5,
     "lmu": 0.0,
     "lpi_at_fork": 0.0,
     "fork_lmu_tok": 0.0,
     "fork_lpi_tok": -1.180269718170166,
     "mis_gen": 0
    }
   ]
  }
 },
 "b": {
  "lpi": -1.6099138855934143,
  "own_lmu": 0.0,
  "n_fallback": 0,
  "steps": 2,
  "chk": 3502309462704652288,
  "redo_steps": 0,
  "vasq": [
   {
    "d": -0.07762086391448975,
    "L": 0.3031761646270752,
    "mis_gen": -1
   },
   {
    "d": -1.5269104838371277,
    "L": 2.2810596227645874,
    "mis_gen": -1
   }
  ],
  "args": [
   {
    "d": -Infinity,
    "L": 1.109913945198059,
    "mis_gen": 0
   },
   {
    "d": -Infinity,
    "L": 1.6099138855934143,
    "mis_gen": 0
   }
  ],
  "qfd": [
   {
    "forked": true,
    "fork_gen": 0,
    "fork_tok": 8,
    "lmu": 0.0,
    "lpi_at_fork": 0.0,
    "fork_lmu_tok": 0.0,
    "fork_lpi_tok": -2.5549569129943848,
    "mis_gen": 0
   },
   {
    "forked": true,
    "fork_gen": 0,
    "fork_tok": 8,
    "lmu": 0.0,
    "lpi_at_fork": 0.0,
    "fork_lmu_tok": 0.0,
    "fork_lpi_tok": -2.5549569129943848,
    "mis_gen": 0
   }
  ],
  "prev": {
   "lpi": -1.0549569129943848,
   "own_lmu": 0.0,
   "n_fallback": 0,
   "steps": 1,
   "chk": -1114678910856986624,
   "redo_steps": 0,
   "vasq": [
    {
     "d": 0.035308241844177246,
     "L": 0.09853076934814453,
     "mis_gen": -1
    },
    {
     "d": 0.2555616497993469,
     "L": 0.8877878189086914,
     "mis_gen": -1
    }
   ],
   "args": [
    {
     "d": -Infinity,
     "L": 0.5549569725990295,
     "mis_gen": 0
    },
    {
     "d": -Infinity,
     "L": 0.5549569725990295,
     "mis_gen": 0
    }
   ],
   "qfd": [
    {
     "forked": true,
     "fork_gen": 0,
     "fork_tok": 8,
     "lmu": 0.0,
     "lpi_at_fork": 0.0,
     "fork_lmu_tok": 0.0,
     "fork_lpi_tok": -2.5549569129943848,
     "mis_gen": 0
    },
    {
     "forked": true,
     "fork_gen": 0,
     "fork_tok": 8,
     "lmu": 0.0,
     "lpi_at_fork": 0.0,
     "fork_lmu_tok": 0.0,
     "fork_lpi_tok": -2.5549569129943848,
     "mis_gen": 0
    }
   ]
  }
 }
}""")


def _close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return a == b or math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6)
    return a == b


def _trunk():
    st = C.CoupledState("cpu", THRESHOLDS, vasq_betas=BETAS, args_ws=WS, args_k=2)
    slots = torch.tensor([st.slot("a"), st.slot("b")])
    columns = []
    for t in range(3):
        idx, keep, z, raw, s, g, pi = _step(t)
        col = C.trunk_step(st, slots, torch.tensor(VALID[t]), torch.full((2,), t), idx, keep,
                           z.masked_fill(~keep, float("inf")), raw, 1.0, s, g, z_all=z, pi_full=pi)
        columns.append(col.tolist())
    return columns, st.dump()


def test_trunk_step_reference():
    columns, records = _trunk()
    assert columns == COLUMNS
    assert _close(records, RECORDS)


def test_trunk_step_by_hand():
    _, records = _trunk()
    a, b = records["a"], records["b"]
    # request a: threshold logit 1.0 keeps tokens 5 and 3 at step 0 (z = -2, 0.5; token 8 has z = 2), and the
    # base token (id 3, the last column) survives at every step, so QFD never forks there
    assert not a["qfd"][0]["forked"] and a["qfd"][0]["mis_gen"] == -1
    # threshold logit -1.0 keeps only token 5 at step 0: QFD's token is 5, a fork at the first step
    assert a["qfd"][1]["forked"] and (a["qfd"][1]["fork_gen"], a["qfd"][1]["fork_tok"]) == (0, 5)
    assert math.isclose(a["qfd"][1]["fork_lpi_tok"], math.log(math.exp(0.5) / (1 + math.exp(0.5) + math.e)),
                        rel_tol=1e-6)
    # request b at step 0: no candidate on the support has z < 1, so the filter falls back to its smallest-z
    # token on the support (id 8, z = 1.5) at both thresholds
    assert [(q["forked"], q["fork_tok"]) for q in b["qfd"]] == [(True, 8), (True, 8)]
    # a discarded step leaves the record untouched: b has two counted steps, and the state before its last one
    assert (a["steps"], b["steps"], b["prev"]["steps"]) == (3, 2, 1)
    assert C.resolve(b, 2) is b and C.resolve(b, 1) is b["prev"]
    with pytest.raises(ValueError):
        C.resolve(b, 4)
    # log pi of the base tokens: on the support {8, 5, 3} the logits are (0, 0.5, 1) + 0.25 t, and request a
    # draws ids 3, 5, 3
    lse = math.log(1 + math.exp(0.5) + math.e)
    assert math.isclose(a["lpi"], (1 - lse) + (0.5 - lse) + (1 - lse), rel_tol=1e-6)
    # ARGS (K = 2) picks by pi + w V, never the base token here, so its log-ratio is -inf from step 0 on
    assert all(x["d"] == float("-inf") and x["mis_gen"] == 0 for x in a["args"])


def test_own_step_and_filter_fallback_count():
    st = C.CoupledState("cpu", [])
    slots = torch.tensor([st.slot("r")])
    idx = torch.tensor([[4, 9, 2]])
    keep = torch.tensor([[True, True, True]])
    raw = torch.tensor([[0.0, 1.0, 2.0]])
    s = torch.tensor([[float("-inf"), 0.0, float("-inf")]])      # the filter's point mass on token 9
    g = C.gumbel(C.row_keys(torch.tensor([5]), torch.tensor([3])), idx)
    col = C.own_step(st, slots, torch.tensor([True]), idx, keep, raw, 1.0, s, g,
                     fallback_rows=torch.tensor([True]))
    r = st.dump()["r"]
    assert col.tolist() == [1] and r["n_fallback"] == 1 and r["own_lmu"] == 0.0
    assert math.isclose(r["lpi"], 1.0 - math.log(1 + math.e + math.e ** 2), rel_tol=1e-6)


def test_replay_step_null_setting_and_zero():
    st = C.CoupledState("cpu", [], n_replay=2)
    slots = torch.tensor([st.slot("r")])
    idx = torch.tensor([[1, 2, 3]])
    keep = torch.ones(1, 3, dtype=torch.bool)
    raw = torch.tensor([[0.0, 1.0, 3.0]])
    keys = C.row_keys(torch.tensor([5]), torch.tensor([3]))
    g = C.gumbel(keys, idx)
    valid, gen = torch.tensor([True]), torch.tensor([0])
    col = C.trunk_step(st, slots, valid, gen, idx, keep, raw, raw, 1.0, raw, g)
    y = int(idx[0, col[0]])
    law = lambda s: (idx, torch.log_softmax(s, dim=1), torch.tensor([False]), s)
    without_y = raw.masked_fill(idx == y, float("-inf"))            # a law that gives the base token no mass
    C.replay_step(st, slots, valid, gen, idx, col, law(raw), [law(raw), law(without_y)], V=8, keys=keys)
    r = st.dump()["r"]
    assert r["replay_base_mis_gen"] == -1
    null, zero = r["replay"]
    assert null == {"d": 0.0, "L": 0.0, "zeros": 0, "redo_steps": 0, "log_survival": 0.0,
                    "max_step_log_survival": 0.0, "mis_gen": -1}
    assert zero["d"] == float("-inf") and zero["zeros"] == 1 and zero["log_survival"] == float("-inf")
    assert zero["mis_gen"] == 0


def test_steering_helpers():
    assert steering_layer_map({3: "v", 5: None}, n_layers=8) == {2: "v"}
    with pytest.raises(ValueError):
        steering_layer_map({0: "v"}, n_layers=8)
    out = torch.ones(6)
    positions = torch.tensor([0, 1, 2, 5, 6, 0])
    req = torch.tensor([0, 0, 0, 1, 1, 0])
    fill_steering_coef(out, positions, req, start=torch.tensor([2, -1]), factor=torch.tensor([3.0, 7.0]), n=5)
    assert out.tolist() == [0.0, 0.0, 3.0, 0.0, 0.0, 0.0]
    x = torch.zeros(3, 2)
    assert add_steering(x, out, torch.tensor([1.0, -1.0])).tolist() == [[0.0, 0.0], [0.0, 0.0], [3.0, -3.0]]
