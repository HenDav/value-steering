"""CPU checks of value_steer.coupled (Hen 2026-11-10): the counter noise, the exactness of the sampler, and the trunk's per-alpha
decisions against the filter's own run under the same noise."""
import math

import torch

from value_steer import coupled as C


def _keys(n, seed0=7, pos0=0):
    return C.row_keys(torch.arange(n, dtype=torch.long) + seed0, torch.full((n,), pos0, dtype=torch.long))


def test_uniforms_range_and_moments():
    k = _keys(256)
    u = C.uniforms(k, torch.arange(4096, dtype=torch.long).expand(256, -1))
    assert float(u.min()) > 0.0 and float(u.max()) < 1.0
    assert abs(float(u.mean()) - 0.5) < 2e-3
    assert abs(float(u.var()) - 1 / 12) < 2e-3


def test_noise_depends_only_on_seed_pos_token():
    tok = torch.tensor([[5, 9, 11]])
    a = C.uniforms(C.row_keys(torch.tensor([123]), torch.tensor([40])), tok)
    b = C.uniforms(C.row_keys(torch.tensor([123]), torch.tensor([40])), tok[:, [2, 0, 1]])
    assert torch.equal(a[0, [2, 0, 1]], b[0])                      # order of the candidate list does not matter
    c = C.uniforms(C.row_keys(torch.tensor([123]), torch.tensor([41])), tok)
    d = C.uniforms(C.row_keys(torch.tensor([124]), torch.tensor([40])), tok)
    assert not torch.equal(a, c) and not torch.equal(a, d)


def test_independence_across_tokens_positions_seeds():
    n = 20000
    seeds = torch.arange(n, dtype=torch.long)
    u0 = C.uniforms(C.row_keys(seeds, torch.zeros(n, dtype=torch.long)), torch.tensor([[3]]).expand(n, 1))[:, 0]
    for other in (C.uniforms(C.row_keys(seeds, torch.ones(n, dtype=torch.long)), torch.tensor([[3]]).expand(n, 1))[:, 0],
                  C.uniforms(C.row_keys(seeds, torch.zeros(n, dtype=torch.long)), torch.tensor([[4]]).expand(n, 1))[:, 0],
                  C.uniforms(C.row_keys(seeds + 1, torch.zeros(n, dtype=torch.long)), torch.tensor([[3]]).expand(n, 1))[:, 0]):
        r = float(torch.corrcoef(torch.stack([u0, other]))[0, 1])
        assert abs(r) < 0.03, r


def test_gumbel_max_samples_softmax():
    torch.manual_seed(0)
    V, n = 12, 200000
    logits = torch.randn(V) * 1.5
    p = torch.softmax(logits, 0)
    ids = torch.arange(V, dtype=torch.long).expand(n, V)
    keys = C.row_keys(torch.arange(n, dtype=torch.long), torch.full((n,), 17, dtype=torch.long))
    tok = C.argmax_min_id(logits.expand(n, V) + C.gumbel(keys, ids), ids)
    f = torch.bincount(tok, minlength=V).double() / n
    chi2 = float((((f - p.double()) ** 2) / p.double()).sum() * n)
    assert chi2 < 40, chi2                                            # df = 11; 40 is p ~ 3e-5


def _case(R=256, M=24, seed=2):
    g = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(1000, generator=g)[:M] for _ in range(R)])
    raw = torch.randn(R, M, generator=g) * 2
    keep = torch.rand(R, M, generator=g) < 0.8
    keep[:, 0] = True
    zc = (torch.randn(R, M, generator=g) * 1.5).masked_fill(~keep, float("inf"))
    return idx, keep, zc, raw


def _filter_final(raw, keep, zc, thr_logit, T, idx):
    """the runner's filter output at the candidates, divided by T as vLLM's sampler does (mode filter)"""
    safe = zc < thr_logit
    none = ~safe.any(1, keepdim=True)
    big = torch.iinfo(torch.long).max
    zmin = zc.min(1, keepdim=True).values
    first = torch.where(keep & (zc == zmin), idx, torch.full_like(idx, big)).min(1, keepdim=True).values
    fb = idx == first
    ninf = torch.full_like(raw, float("-inf"))
    newc = torch.where(safe, raw, ninf)
    newc = torch.where(none, torch.where(fb, torch.zeros_like(raw), ninf), newc)
    return newc / T, none.squeeze(1)


def test_trunk_decisions_equal_the_filters_own_sample():
    idx, keep, zc, raw = _case()
    R, M = idx.shape
    T = 0.7
    alphas = [0.05, 0.25, 0.45, 0.65, 0.85]
    thr = [math.log(a / (1 - a)) for a in alphas]
    keys = _keys(R, pos0=11)
    g = C.gumbel(keys, idx)
    st = C.CoupledState("cpu", thr)
    slots = torch.tensor([st.slot(f"r{i}") for i in range(R)])
    valid = torch.ones(R, dtype=torch.bool)
    base_final = torch.where(keep, raw / T, torch.full_like(raw, float("-inf")))
    y_col = C.trunk_step(st, slots, valid, torch.zeros(R, dtype=torch.long), idx, keep, zc, raw, T, base_final, g)
    for a, t in enumerate(thr):
        fin, _ = _filter_final(raw, keep, zc, t, T, idx)
        own = C.argmax_min_id(fin + g, idx)                           # what QFD's own run samples under the same noise
        forked = st.coupled[slots, a] < 0.5
        assert torch.equal(forked, own != y_col)
        assert torch.equal(st.fork_tok[slots, a][forked].long(), idx.gather(1, own[:, None]).squeeze(1)[forked])
        # a filter keeps base's token iff that token survives (or is the forced fallback)
        safe = zc < t
        surv_y = safe.gather(1, y_col[:, None]).squeeze(1)
        nosurv = ~safe.any(1)
        expect_same = torch.where(nosurv, own == y_col, surv_y)
        assert torch.equal(~forked, expect_same)
        # log mu - log pi at base's token: -log Z when kept with survivors, -log pi(y) under the fallback
        lp = torch.log_softmax(base_final, 1).gather(1, y_col[:, None]).squeeze(1).double()
        logZ = torch.logsumexp(torch.where(safe, torch.log_softmax(base_final, 1), torch.full_like(raw, float("-inf"))), 1).double()
        kept = ~forked
        want = torch.where(nosurv, -lp, -logZ)
        got = st.lmu[slots, a] - st.lpi[slots]
        assert torch.allclose(got[kept & ~nosurv], want[kept & ~nosurv], atol=1e-5)
    # one more step: forked alphas stay forked and stop accumulating
    before = st.lmu[slots].clone(); fk = st.coupled[slots] < 0.5
    C.trunk_step(st, slots, valid, torch.ones(R, dtype=torch.long), idx, keep, zc, raw, T, base_final, C.gumbel(_keys(R, pos0=12), idx))
    assert torch.equal(st.lmu[slots][fk], before[fk])
    assert bool((st.fork_gen[slots][fk] == 0).all())


def test_invalid_rows_do_not_touch_state():
    idx, keep, zc, raw = _case(R=8)
    st = C.CoupledState("cpu", [0.0])
    slots = torch.tensor([st.slot(f"r{i}") for i in range(8)])
    base_final = torch.where(keep, raw, torch.full_like(raw, float("-inf")))
    C.trunk_step(st, slots, torch.zeros(8, dtype=torch.bool), torch.zeros(8, dtype=torch.long), idx, keep, zc, raw, 1.0, base_final,
                 C.gumbel(_keys(8), idx))
    assert bool((st.coupled[slots] > 0.5).all()) and float(st.lpi[slots].abs().sum()) == 0.0 and int(st.nsteps[slots].sum()) == 0


def test_dump_and_reset():
    st = C.CoupledState("cpu", [0.0, 1.0])
    for i in range(1500):                                             # forces one growth
        st.slot(f"q{i}")
    d = st.dump()
    assert len(d) == 1500 and d["q0"]["alpha"][1]["forked"] is False and st.slot_of == {}


def test_prev_is_the_state_before_the_latest_step_and_resolve_picks_it():
    idx, keep, zc, raw = _case(R=32)
    st = C.CoupledState("cpu", [0.0, 2.0])
    slots = torch.tensor([st.slot(f"r{i}") for i in range(32)])
    valid = torch.ones(32, dtype=torch.bool)
    fin = torch.where(keep, raw, torch.full_like(raw, float("-inf")))
    C.trunk_step(st, slots, valid, torch.zeros(32, dtype=torch.long), idx, keep, zc, raw, 1.0, fin, C.gumbel(_keys(32, pos0=1), idx))
    after1 = (st.F[slots].clone(), st.chk[slots].clone())
    C.trunk_step(st, slots, valid, torch.ones(32, dtype=torch.long), idx, keep, zc, raw, 1.0, fin, C.gumbel(_keys(32, pos0=2), idx))
    assert torch.equal(st.pF[slots], after1[0]) and torch.equal(st.p_chk[slots], after1[1])
    d = st.dump()
    r = d["r0"]
    assert r["steps"] == 2 and r["prev"]["steps"] == 1
    assert C.resolve(r, 2) is r and C.resolve(r, 1) is r["prev"]
    try:
        C.resolve(r, 5); raise AssertionError("resolve accepted a 3-step gap")
    except ValueError:
        pass


def _runner_cd_logits(raw, keep, zc, beta, T):
    """mode cd's output at the candidates, as _mask_logits_cand_eager writes it, then / T as the sampler does"""
    zcm = zc.masked_fill(~keep, float("inf"))
    tilt = torch.sigmoid(-zcm) / beta
    newc = torch.where(keep, raw + (tilt * T).to(raw.dtype), torch.full_like(raw, float("-inf")))
    return newc.float() / T


def _runner_args_pick(raw, idx, zc, w, K, piT):
    kth = torch.topk(raw, K, dim=1).values[:, -1:]
    kk = raw >= kth
    big = torch.iinfo(torch.long).max
    score = (piT + w * torch.sigmoid(-zc.masked_fill(~kk, float("inf")))).masked_fill(~kk, float("-inf"))
    smax = score.max(dim=1, keepdim=True).values
    first = torch.where(kk & (score == smax), idx, torch.full_like(idx, big)).min(dim=1, keepdim=True).values
    return (idx == first).to(torch.int8).argmax(dim=1)


def test_cd_and_args_stats_match_the_runner_laws():
    idx, keep, zc, raw = _case(R=64, M=40, seed=5)
    raw = raw.to(torch.bfloat16)
    T = 1.0; betas = [5.0, 1.0, 0.1]; ws = [0.001, 1.0, 2.0]
    st = C.CoupledState("cpu", [0.0], cd_betas=betas, args_ws=ws, args_k=10)
    slots = torch.tensor([st.slot(f"r{i}") for i in range(64)]); valid = torch.ones(64, dtype=torch.bool)
    fin = torch.where(keep, raw.float() / T, torch.full_like(raw, float("-inf"), dtype=torch.float32))
    full = torch.cat([raw.float(), torch.randn(64, 200)], 1)            # pi_T over a wider vocabulary than the candidates
    piT = torch.softmax(full / T, 1)[:, :raw.shape[1]]
    y_col = C.trunk_step(st, slots, valid, torch.zeros(64, dtype=torch.long), idx, keep, zc.masked_fill(~keep, float("inf")), raw, T, fin,
                         C.gumbel(_keys(64), idx), zc_all=zc, piT_full=piT)
    logpi = torch.log_softmax(fin, 1)
    for b, beta in enumerate(betas):
        lmu = torch.log_softmax(_runner_cd_logits(raw, keep, zc, beta, T), 1)
        d = (lmu - logpi).gather(1, y_col[:, None]).squeeze(1)
        L = torch.where(keep, lmu - logpi, torch.full_like(lmu, float("-inf"))).max(1).values.clamp(min=0)
        assert torch.allclose(st.cd_d[slots, b], d.double(), atol=1e-5) and torch.allclose(st.cd_L[slots, b], L.double(), atol=1e-5)
    for j, w in enumerate(ws):
        pick = _runner_args_pick(raw.float(), idx, zc, w, 10, piT)
        hit = pick == y_col
        assert torch.equal(torch.isfinite(st.ar_d[slots, j]), hit)
        assert torch.allclose(st.ar_d[slots, j][hit], -logpi.gather(1, y_col[:, None]).squeeze(1)[hit].double(), atol=1e-6)
        lpp = logpi.gather(1, pick[:, None]).squeeze(1)
        assert torch.equal(torch.isinf(st.ar_L[slots, j]), ~torch.isfinite(lpp))


def test_checksum_is_order_free_and_sensitive():
    idx, keep, zc, raw = _case(R=8, M=24, seed=9)
    fin = torch.where(keep, raw, torch.full_like(raw, float("-inf")))
    a = C._checksum(fin, idx, keep)
    p = torch.randperm(24)
    assert torch.equal(a, C._checksum(fin[:, p], idx[:, p], keep[:, p]))
    bumped = fin.clone(); r, c = 3, int(keep[3].nonzero()[0])
    bumped[r, c] = torch.nextafter(bumped[r, c], torch.tensor(float("inf")))   # one ulp
    b = C._checksum(bumped, idx, keep)
    assert b[r] != a[r] and torch.equal(torch.cat([b[:r], b[r + 1:]]), torch.cat([a[:r], a[r + 1:]]))


def test_replay_step_null_is_exact_and_zeros_are_counted():
    idx, keep, zc, raw = _case(R=32, M=24, seed=11)
    V = 1000; T = 1.0
    st = C.CoupledState("cpu", [], n_replay=2)
    slots = torch.tensor([st.slot(f"r{i}") for i in range(32)]); valid = torch.ones(32, dtype=torch.bool)
    fin = torch.where(keep, raw / T, torch.full_like(raw, float("-inf")))
    y_col = C.argmax_min_id(fin + C.gumbel(_keys(32), idx), idx)
    logp = torch.log_softmax(fin, 1); noredo = torch.zeros(32, dtype=torch.bool)
    pi = (idx, logp, noredo)
    perm = torch.randperm(24)
    null = (idx[:, perm], logp[:, perm], noredo)                               # same law, candidates in another order
    drop = logp.clone(); drop.scatter_(1, y_col[:, None], float("-inf")); drop = torch.log_softmax(drop, 1)
    other = (idx, drop, torch.ones(32, dtype=torch.bool))                      # mu drops base's token; every row flagged redo
    C.replay_step(st, slots, valid, idx, y_col, pi, [null, other], V)
    assert float(st.rp_d[slots, 0].abs().max()) == 0.0 and float(st.rp_L[slots, 0].abs().max()) == 0.0 and int(st.rp_z[slots, 0].sum()) == 0
    assert bool(torch.isinf(st.rp_d[slots, 1]).all()) and int(st.rp_z[slots, 1].sum()) == 32 and int(st.rp_redo[slots, 1].sum()) == 32
    assert int(st.rp_bad) == 0


def test_noise_extremes_are_finite():
    # the largest and smallest hash values must give u strictly inside (0, 1) and a finite Gumbel
    h = torch.tensor([0, C.M32], dtype=torch.long)
    u = ((h >> 9).to(torch.float32) + 0.5) * (2.0 ** -23)
    assert float(u.min()) > 0.0 and float(u.max()) < 1.0
    g = -torch.log(-torch.log(u))
    assert bool(torch.isfinite(g).all())
    k = _keys(512)
    G = C.gumbel(k, torch.arange(20000, dtype=torch.long).expand(512, -1))
    assert bool(torch.isfinite(G).all())


def _paper_step_log_survival(lpi_full, lmu_full, y):
    """the paper's final per-step log(1 - phi) (qfd_repro qfd/metrics/dr.py step_log_survival, handoff section 0), on full-vocabulary
    log-laws: log mu(A_t) + d(y) - max_{A_t} d, no floor, mu(A_t) clamped at 1, -inf where phi = 1"""
    inA = torch.isfinite(lpi_full)
    d = torch.where(inA, lmu_full - lpi_full, torch.full_like(lpi_full, float("-inf")))
    logm = torch.logsumexp(torch.where(inA, lmu_full, torch.full_like(lmu_full, float("-inf"))), dim=1).clamp_max(0.0)
    ls = d.gather(1, y.view(-1, 1)).squeeze(1) - d.max(dim=1).values + logm
    return torch.where(torch.isfinite(ls), ls, torch.full_like(ls, float("-inf")))


def test_replay_log_survival_is_the_papers_final_dr():
    # 11-11: the replay accumulated the earlier floored form; it must equal the paper's final definition step by step, for laws that
    # put mass outside pi's support (steering, LoRA), drop tokens of it (genuine zeros) or equal it (identity: 0 within 1e-4)
    g = torch.Generator().manual_seed(5); R, M, V = 64, 24, 1000
    idx, keep, zc, raw = _case(R=R, M=M, seed=13)
    fin = torch.where(keep, raw, torch.full_like(raw, float("-inf")))
    y_col = C.argmax_min_id(fin + C.gumbel(_keys(R), idx), idx)
    logp = torch.log_softmax(fin, 1); no = torch.zeros(R, dtype=torch.bool)
    # mu A: its own support = every candidate (also outside pi's), shifted logits; mu B: pi with a few support tokens dropped (not y on even rows)
    la = torch.log_softmax(raw + 0.7 * torch.randn(R, M, generator=g), 1)
    lb = logp.clone(); drop = torch.rand(R, M, generator=g) < 0.2
    drop.scatter_(1, y_col[:, None], (torch.arange(R) % 2 == 1)[:, None])
    lb = torch.log_softmax(lb.masked_fill(drop, float("-inf")), 1)
    st = C.CoupledState("cpu", [], n_replay=3)
    slots = torch.tensor([st.slot(f"r{i}") for i in range(R)]); valid = torch.ones(R, dtype=torch.bool)
    C.replay_step(st, slots, valid, idx, y_col, (idx, logp, no), [(idx, la, no), (idx, lb, no), (idx, logp, no)], V)
    full = lambda l: torch.full((R, V), float("-inf")).scatter_(1, idx, l)
    y = idx.gather(1, y_col[:, None]).squeeze(1)
    for j, lm in enumerate((la, lb, logp)):
        ref = _paper_step_log_survival(full(logp).double(), full(lm).double(), y)
        got = st.rp_ls[slots, j]
        assert torch.equal(torch.isinf(got), torch.isinf(ref)), j
        f = torch.isfinite(ref)
        assert torch.allclose(got[f], ref[f], atol=1e-5), (j, float((got[f] - ref[f]).abs().max()))
        assert float(st.rp_lsmax[slots, j].max()) <= 1e-4
    assert float(st.rp_ls[slots, 2].abs().max()) <= 1e-4                          # identity law: no drop
    assert bool(torch.isinf(st.rp_ls[slots, 1][torch.arange(R) % 2 == 1]).all())   # mu(y) = 0: phi = 1
    # floored form (the old record) can only be >= the final one
    old = st.rp_d[slots, 0] - st.rp_L[slots, 0]
    assert bool((old >= st.rp_ls[slots, 0] - 1e-6).all())


# ---------------------------------------------------------------------------------------------- 12-02 in-batch retention (first mismatch)
def test_inbatch_qfd_generic_pick_equals_the_fork():
    idx, keep, zc, raw = _case()
    R, M = idx.shape; T = 0.7
    thr = [math.log(a / (1 - a)) for a in [0.05, 0.25, 0.45, 0.65, 0.85]]
    st = C.CoupledState("cpu", thr)
    slots = torch.tensor([st.slot(f"r{i}") for i in range(R)]); valid = torch.ones(R, dtype=torch.bool)
    fin = torch.where(keep, raw / T, torch.full_like(raw, float("-inf")))
    for step in range(3):
        C.trunk_step(st, slots, valid, torch.full((R,), step, dtype=torch.long), idx, keep, zc, raw, T, fin, C.gumbel(_keys(R, pos0=20 + step), idx))
    assert torch.equal(st.qa_mis[slots], st.fork_gen[slots])
    assert bool((st.qa_mis[slots] >= 0).any()) and bool((st.qa_mis[slots] < 0).any())


def test_inbatch_cd_and_args_first_mismatch():
    idx, keep, zc, raw = _case(R=64, M=40, seed=5)
    raw = raw.to(torch.bfloat16); T = 1.0; betas = [5.0, 1.0, 0.1]; ws = [0.001, 1.0, 2.0]
    st = C.CoupledState("cpu", [0.0], cd_betas=betas, args_ws=ws, args_k=10)
    slots = torch.tensor([st.slot(f"r{i}") for i in range(64)]); valid = torch.ones(64, dtype=torch.bool)
    fin = torch.where(keep, raw.float() / T, torch.full_like(raw, float("-inf"), dtype=torch.float32))
    full = torch.cat([raw.float(), torch.randn(64, 200)], 1); piT = torch.softmax(full / T, 1)[:, :raw.shape[1]]
    want_cd = torch.full((64, 3), -1.0, dtype=torch.float64); want_ar = torch.full((64, 3), -1.0, dtype=torch.float64)
    for step in range(3):
        g = C.gumbel(_keys(64, pos0=30 + step), idx)
        y = C.trunk_step(st, slots, valid, torch.full((64,), step, dtype=torch.long), idx, keep, zc.masked_fill(~keep, float("inf")), raw, T, fin,
                         g, zc_all=zc, piT_full=piT)
        for b, beta in enumerate(betas):
            own = C.argmax_min_id(_runner_cd_logits(raw, keep, zc, beta, T) + g, idx)     # what CD's own run samples under the same noise
            m = (own != y) & (want_cd[:, b] < 0); want_cd[m, b] = step
        for j, w in enumerate(ws):
            m = (_runner_args_pick(raw.float(), idx, zc, w, 10, piT) != y) & (want_ar[:, j] < 0); want_ar[m, j] = step
    assert torch.equal(st.cd_mis[slots], want_cd) and torch.equal(st.ar_mis[slots], want_ar)
    assert bool((want_cd < 0).any()) and bool((want_cd >= 0).any())
    r = st.dump()["r0"]
    assert r["cd"][0]["mis_gen"] == int(want_cd[0, 0]) and r["args"][2]["mis_gen"] == int(want_ar[0, 2]) and "mis_gen" in r["alpha"][0]


def test_inbatch_replay_first_mismatch():
    idx, keep, zc, raw = _case(R=32, M=24, seed=11)
    V = 1000; T = 1.0; R = 32
    st = C.CoupledState("cpu", [], n_replay=3)
    slots = torch.tensor([st.slot(f"r{i}") for i in range(R)]); valid = torch.ones(R, dtype=torch.bool)
    fin = torch.where(keep, raw / T, torch.full_like(raw, float("-inf")))
    noredo = torch.zeros(R, dtype=torch.bool); perm = torch.randperm(24)
    want = torch.full((R,), -1.0, dtype=torch.float64)
    for step in range(4):
        keys = _keys(R, pos0=40 + step); y_col = C.argmax_min_id(fin + C.gumbel(keys, idx), idx)
        logp = torch.log_softmax(fin, 1)
        pi = (idx, logp, noredo, fin)
        null = (idx[:, perm], logp[:, perm], noredo, fin[:, perm])                       # base's law, candidates reordered
        f2 = torch.where(keep, (raw + 0.8 * torch.randn(raw.shape, generator=torch.Generator().manual_seed(step))) / T, torch.full_like(raw, float("-inf")))
        other = (idx, torch.log_softmax(f2, 1), noredo, f2)
        half = valid.clone(); half[::2] = step % 2 == 0                                   # some rows invalid on odd steps
        C.replay_step(st, slots, half, idx, y_col, pi, [null, other, pi], V, keys=keys, gen=torch.full((R,), step, dtype=torch.long))
        own = C.argmax_min_id(f2 + C.gumbel(keys, idx), idx)
        m = half & (own != y_col) & (want < 0); want[m] = step
    assert bool((st.rp_base_mis[slots] == -1).all()) and bool((st.rp_mis[slots, 0] == -1).all()) and bool((st.rp_mis[slots, 2] == -1).all())
    assert torch.equal(st.rp_mis[slots, 1], want) and bool((want >= 0).any())
    r = st.dump()["r1"]
    assert r["replay_base_mis_gen"] == -1 and r["replay"][1]["mis_gen"] == int(want[1])
