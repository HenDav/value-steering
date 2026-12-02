"""COUPLED SAMPLING (Hen 2026-11-10): one sampler for every method, so that QFD reproduces the base draw exactly whenever it
keeps the base token, plus the per-request statistics FR, DR and TV need, recorded during generation.

1. COUNTER NOISE. The sampler's last step is Gumbel-max on the final logits (after penalties, temperature, top-k/top-p and the
   runner's filter): token = argmax_i (l_i + G_i), G_i = Gumbel(u), u = hash(seed, position, token id). This is an exact sample from
   softmax(l), the same law vLLM's own exponential race samples, so nothing about the method changes. The noise depends only on
   (request seed, absolute position in the sequence, token id): never on the batch, the row, the step or the engine. Ties go to the
   smallest token id on every path.
2. TRUNK. In mode "trunk" the runner emits base's warped logits and, in the same step and on the same logits and noise, evaluates
   QFD at every calibrated threshold in `trunk_thresholds` with the filter's own rule (survivors = support with z < logit(alpha); no survivor ->
   the smallest-z token, ties smallest id). Per request and alpha it records the first step at which QFD's token differs from base's
   (the fork) and QFD's token there, and the sums of log pi (base law) and log mu_alpha (QFD law) at base's tokens up to the fork.
   For a filter, QFD keeps the base token iff base's Gumbel winner survives, so before the fork QFD's trajectory IS base's: the
   coupling is the maximal one, exactly, whatever the numerics of other runs.
3. OWN SUMS. In mode "filter" (QFD's own run, e.g. a branch continuing from a fork) it records the sums of log pi and log mu at the
   request's own tokens.
Everything stays on the GPU; the driver reads it once, after generation, through the worker-extension call vs_coupled_dump."""
from __future__ import annotations

import torch

M32 = 0xFFFFFFFF


def _fmix32(x: torch.Tensor) -> torch.Tensor:
    """murmur3's 32-bit finaliser on uint32 values held in int64 (products wrap; the low 32 bits are what is kept)"""
    x = x & M32
    x = x ^ (x >> 16)
    x = (x * 0x85EBCA6B) & M32
    x = x ^ (x >> 13)
    x = (x * 0xC2B2AE35) & M32
    x = x ^ (x >> 16)
    return x


def row_keys(seed: torch.Tensor, pos: torch.Tensor, stream: int = 0) -> torch.Tensor:
    """[R] int64 seeds and absolute positions -> [R] uint32 keys"""
    lo = seed & M32
    hi = (seed >> 32) & M32
    k = _fmix32(_fmix32(lo ^ 0x9E3779B9) ^ hi)
    k = _fmix32(k ^ ((stream * 0x632BE5AB) & M32))
    return _fmix32(k ^ (pos & M32))


def uniforms(keys: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    """keys [R] (uint32 in int64), tok [R, M] int64 -> u [R, M] float32 strictly inside (0, 1).
    23 bits, not 24: (2^24 - 1 + 0.5) * 2^-24 = 1 - 2^-25 is not a float32 and rounds to 1.0, so the top hash value gave u = 1,
    Gumbel = +inf, and -inf + inf = NaN on an off-support candidate (seen once in 11k Nemotron steps, 2026-11-10). With 23 bits the
    extremes 2^-24 and 1 - 2^-24 are exact float32 values and the Gumbel noise is always finite."""
    t = _fmix32((tok * 0x9E3779B1 + 0x7F4A7C15) & M32)
    h = _fmix32(keys.unsqueeze(1) ^ t)
    return ((h >> 9).to(torch.float32) + 0.5) * (2.0 ** -23)


def gumbel(keys: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    return -torch.log(-torch.log(uniforms(keys, tok)))


def argmax_min_id(s: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """column of the row maximum of s [R, M]; ties -> the column holding the smallest token id (ids [R, M])"""
    big = torch.iinfo(torch.long).max
    smax = s.max(dim=1, keepdim=True).values
    first = torch.where(s == smax, ids, torch.full_like(ids, big)).min(dim=1, keepdim=True).values
    return (ids == first).to(torch.int8).argmax(dim=1)


def coupled_pick(score: torch.Tensor, ids: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """12-02: the token id the coupled sampler draws from final logits `score` [R, M] (-inf off the support) at candidate ids [R, M], under the
    row's counter noise: argmax (score + G(keys, ids)), ties smallest id -- the sampler's own rule (trunk_step / own_step)"""
    col = argmax_min_id(score + gumbel(keys, ids), ids)
    return ids.gather(1, col[:, None]).squeeze(1)


def first_mismatch(field: torch.Tensor, slots, valid, gen, miss: torch.Tensor) -> None:
    """12-02: field[slots] [R, K] (or [R]) holds -1 until the first valid step with miss [R, K]; then that step's generated-token index"""
    if field.dim() == 1:
        cur = field[slots]; m = valid & miss & (cur < 0)
        field[slots] = torch.where(m, gen.double(), cur)
        return
    cur = field[slots]; m = valid.unsqueeze(1) & miss & (cur < 0)
    field[slots] = torch.where(m, gen.double().unsqueeze(1).expand_as(cur), cur)


class CoupledState:
    """per-request statistics on the GPU, in slots that are never reused within an engine's life (dumped, then cleared).
    PACKED: every field is a column (or column block) of ONE float64 matrix F (counts, flags and token ids are exact in float64), plus the
    int64 logits checksum; the named attributes are views into F. The per-step snapshot of the pre-step state is therefore two copies."""

    def __init__(self, device, alphas_logit, cd_betas=(), args_ws=(), args_k=10, n_replay=0):
        self.device = device
        self.thr = torch.tensor(list(alphas_logit), dtype=torch.float32, device=device)   # [A], logit space (z < thr survives)
        self.A = int(self.thr.numel())
        # TR/DR inputs for the head-based reweightings, accumulated along base's own tokens in the trunk (no forks for them)
        self.cd_beta = torch.tensor(list(cd_betas), dtype=torch.float32, device=device); self.B = int(self.cd_beta.numel())
        self.args_w = torch.tensor(list(args_ws), dtype=torch.float32, device=device); self.W = int(self.args_w.numel())
        self.args_k = int(args_k)
        self.S = int(n_replay)                                                 # replay settings: model-changing methods scored in base's own step
        self.rp_bad = torch.zeros((), dtype=torch.long, device=device)       # replay rows whose own token fell outside base's rebuilt support
        self.samp_bad = torch.zeros((), dtype=torch.long, device=device)     # sampled tokens outside the support they were drawn from: always 0
        # column layout: (name, width, initial value)
        A, B, W, S = max(self.A, 1), max(self.B, 1), max(self.W, 1), max(self.S, 1)
        self._layout = [("lpi", 1, 0.0), ("own_lmu", 1, 0.0), ("nfb", 1, 0.0), ("nsteps", 1, 0.0), ("redo", 1, 0.0),
                        ("coupled", A, 1.0), ("fork_gen", A, -1.0), ("fork_tok", A, -1.0), ("lmu", A, 0.0), ("lpi_at_fork", A, 0.0),
                        ("fork_lmu_tok", A, 0.0), ("fork_lpi_tok", A, 0.0),
                        ("cd_d", B, 0.0), ("cd_L", B, 0.0), ("ar_d", W, 0.0), ("ar_L", W, 0.0),
                        ("rp_d", S, 0.0), ("rp_L", S, 0.0), ("rp_z", S, 0.0), ("rp_redo", S, 0.0),
                        ("rp_ls", S, 0.0), ("rp_lsmax", S, float("-inf")),
                        # 12-02 IN-BATCH RETENTION: first generated-token index at which the token the coupled sampler would pick from a
                        # method's law (same counter noise as base's step) differs from base's token; -1 = never (retained in batch).
                        # cd / args / replay settings / QFD through the same generic pick (qa_mis), and base's own law rebuilt by the
                        # replay (rp_base_mis, must stay -1: the check that the pick reproduces base's sampler)
                        ("cd_mis", B, -1.0), ("ar_mis", W, -1.0), ("rp_mis", S, -1.0), ("qa_mis", A, -1.0), ("rp_base_mis", 1, -1.0)]
        self.C = sum(w for _, w, _ in self._layout)
        self.slot_of: dict[str, int] = {}
        self.F = None; self.cap = 0
        self._grow(1024)

    def _views(self, F, prefix=""):
        c = 0
        for name, w, _ in self._layout:
            setattr(self, prefix + name, F[:, c] if w == 1 and name in ("lpi", "own_lmu", "nfb", "nsteps", "redo", "rp_base_mis") else F[:, c:c + w])
            c += w

    def _grow(self, n):
        init = torch.cat([torch.full((w,), v, dtype=torch.float64) for _, w, v in self._layout]).to(self.device)
        F = init.repeat(n, 1); pF = init.repeat(n, 1)
        chk = torch.zeros(n, dtype=torch.long, device=self.device); pchk = torch.zeros(n, dtype=torch.long, device=self.device)
        if self.F is not None:
            m = self.F.shape[0]; F[:m] = self.F; pF[:m] = self.pF; chk[:m] = self.chk; pchk[:m] = self.p_chk
        self.F, self.pF, self.chk, self.p_chk = F, pF, chk, pchk
        self._views(F); self._views(pF, "p_")
        self.cap = n

    def snapshot(self, slots, valid):
        """keep the pre-step state of this step's valid rows (called before every update): two copies, F and the checksum"""
        self.pF[slots] = torch.where(valid.unsqueeze(1), self.F[slots], self.pF[slots])
        self.p_chk[slots] = torch.where(valid, self.chk[slots], self.p_chk[slots])

    def slot(self, rid: str) -> int:
        s = self.slot_of.get(rid)
        if s is None:
            s = len(self.slot_of)
            if s >= self.cap:
                self._grow(2 * self.cap)
            self.slot_of[rid] = s
        return s

    def _records(self, F, chk, s):
        col = {}; c = 0
        for name, w, _ in self._layout:
            col[name] = F[s, c:c + w].tolist(); c += w
        r = {"lpi": col["lpi"][0], "own_lmu": col["own_lmu"][0], "n_fallback": int(col["nfb"][0]), "steps": int(col["nsteps"][0]),
             "chk": int(chk[s]), "redo_steps": int(col["redo"][0])}
        if self.S:
            r["replay_base_mis_gen"] = int(col["rp_base_mis"][0])
        if self.B:
            r["cd"] = [{"d": col["cd_d"][b], "L": col["cd_L"][b], "mis_gen": int(col["cd_mis"][b])} for b in range(self.B)]
        if self.S:
            r["replay"] = [{"d": col["rp_d"][j], "L": col["rp_L"][j], "zeros": int(col["rp_z"][j]), "redo_steps": int(col["rp_redo"][j]),
                            "log_survival": col["rp_ls"][j], "max_step_log_survival": col["rp_lsmax"][j], "mis_gen": int(col["rp_mis"][j])}
                           for j in range(self.S)]
        if self.W:
            r["args"] = [{"d": col["ar_d"][w], "L": col["ar_L"][w], "mis_gen": int(col["ar_mis"][w])} for w in range(self.W)]
        if self.A:
            r["alpha"] = [{"forked": col["coupled"][a] < 0.5, "fork_gen": int(col["fork_gen"][a]), "fork_tok": int(col["fork_tok"][a]),
                           "lmu": col["lmu"][a], "lpi_at_fork": col["lpi_at_fork"][a], "fork_lmu_tok": col["fork_lmu_tok"][a],
                           "fork_lpi_tok": col["fork_lpi_tok"][a], "mis_gen": int(col["qa_mis"][a])} for a in range(self.A)]
        return r

    def dump(self) -> dict:
        """host copy of every request seen since the last dump, each with its state before its latest step under "prev"; clears the state"""
        n = len(self.slot_of)
        if n == 0:
            return {}
        sb = int(self.samp_bad); self.samp_bad.zero_()
        if sb:
            raise RuntimeError(f"coupled sampler: {sb} sampled tokens lay outside the support they were drawn from (the sampler is wrong)")
        bad = int(self.rp_bad); self.rp_bad.zero_()
        if bad:
            raise RuntimeError(f"replay: {bad} rows had base's own token outside base's support rebuilt in the same step (warp mismatch)")
        F, pF, chk, pchk = self.F[:n].cpu(), self.pF[:n].cpu(), self.chk[:n].cpu(), self.p_chk[:n].cpu()
        out = {}
        for rid, s in self.slot_of.items():
            r = self._records(F, chk, s); r["prev"] = self._records(pF, pchk, s)
            out[rid] = r
        self.slot_of = {}; self.F = None
        self._grow(1024)
        return out


def resolve(rec: dict, length: int) -> dict:
    """the record that matches a request's real output length: its current state, or its state before a discarded extra step"""
    if rec["steps"] == length:
        return rec
    if rec["steps"] == length + 1 and rec["prev"]["steps"] == length:
        return rec["prev"]
    raise ValueError(f"coupled record has {rec['steps']} steps for an output of {length} tokens: not 0 or 1 discarded step")


def _checksum(s_final, idx, keep):
    """order-independent integer hash of a row's final logits at its support (bit patterns x token-id weights, int64 wraparound)"""
    bits = s_final.float().contiguous().view(torch.int32).long() & M32
    w = ((idx * 0x9E3779B1) & M32) | 1
    return torch.where(keep, bits * w, torch.zeros_like(bits)).sum(dim=1)


def _reweight_stats(st, slots, valid, idx, keep, zc_all, raw, T, logpi, y_col, piT_full, g=None, gen=None):
    """CD (beta) and ARGS (w) along base's own token: Delta_t = log mu(y) - log pi(y) and log Lambda_t, with each method's law built
    exactly as the runner's cd / args modes build it (CD: raw + (T V / beta) in the logits' dtype, then / T; ARGS: top-K of the
    untruncated pi_T, argmax pi_T + w V, ties smallest id). V = sigmoid(-z) at the candidates (z unmasked)."""
    V = torch.sigmoid(-zc_all)
    neg = torch.full_like(logpi, float("-inf"))
    lpy = logpi.gather(1, y_col[:, None])                                              # [R,1]
    if st.B:
        tilt = (V.unsqueeze(2) / st.cd_beta.view(1, 1, -1) * T).to(raw.dtype)            # [R,M,B]
        s_cd = torch.where(keep.unsqueeze(2), (raw.unsqueeze(2) + tilt).float() / T, float("-inf"))
        lmu = torch.log_softmax(s_cd, dim=1)
        d = lmu.gather(1, y_col.view(-1, 1, 1).expand(-1, 1, st.B)).squeeze(1) - lpy     # [R,B]
        rat = torch.where(keep.unsqueeze(2), lmu - logpi.unsqueeze(2), float("-inf"))
        L = rat.max(dim=1).values.clamp(min=0.0)
        v = valid.unsqueeze(1)
        st.cd_d[slots] = st.cd_d[slots] + torch.where(v, d.double(), torch.zeros_like(d, dtype=torch.float64))
        st.cd_L[slots] = st.cd_L[slots] + torch.where(v, L.double(), torch.zeros_like(L, dtype=torch.float64))
        if g is not None:
            # 12-02: CD's coupled pick on its own final logits s_cd (the law its own run samples), base's noise
            miss = torch.stack([argmax_min_id(s_cd[:, :, b] + g, idx) != y_col for b in range(st.B)], dim=1)
            first_mismatch(st.cd_mis, slots, valid, gen, miss)
    if st.W:
        K = min(st.args_k, raw.shape[1])
        kth = torch.topk(raw, K, dim=1).values[:, -1:]
        kk = raw >= kth                                                                    # top-K with ties, as vLLM's top-k keeps them
        big = torch.iinfo(torch.long).max
        sc = torch.where(kk.unsqueeze(2), piT_full.unsqueeze(2) + st.args_w.view(1, 1, -1) * V.unsqueeze(2), float("-inf"))  # [R,M,W]
        smax = sc.max(dim=1, keepdim=True).values
        ida = idx.unsqueeze(2).expand_as(sc)
        first = torch.where((sc == smax) & kk.unsqueeze(2), ida, torch.full_like(ida, big)).min(dim=1, keepdim=True).values
        pick = (ida == first).to(torch.int8).argmax(dim=1)                               # [R,W] column of ARGS's token
        hit = pick == y_col.unsqueeze(1)
        d = torch.where(hit, -lpy.expand_as(hit.float()).to(torch.float64), torch.full(hit.shape, float("-inf"), dtype=torch.float64, device=hit.device))
        lp_pick = logpi.gather(1, pick).double()                                           # -inf when the pick lies outside pi's support
        L = torch.where(torch.isfinite(lp_pick), (-lp_pick).clamp(min=0.0), torch.full_like(lp_pick, float("inf")))
        v = valid.unsqueeze(1)
        st.ar_d[slots] = st.ar_d[slots] + torch.where(v, d, torch.zeros_like(d))
        st.ar_L[slots] = st.ar_L[slots] + torch.where(v, L, torch.zeros_like(L))
        if gen is not None:
            first_mismatch(st.ar_mis, slots, valid, gen, ~hit)                      # 12-02: ARGS is greedy: its pick is its token


def trunk_step(st: CoupledState, slots, valid, gen, idx, keep, zc, raw, T, s_final, g, zc_all=None, piT_full=None):
    """one trunk step on the candidates. raw [R,M]: logits before the filter at the candidates (penalised as the sampler sees them);
    s_final [R,M] = final logits at the candidates (base's warp: raw/T on the support, -inf off it); g [R,M] Gumbel noise.
    Returns the column base samples (y_col). All alphas share s_final + g, so their decisions use base's exact numbers."""
    st.snapshot(slots, valid)
    neg = torch.full_like(s_final, float("-inf"))
    logpi = torch.log_softmax(torch.where(keep, raw.float() / T, neg), dim=1)        # deployed pi on the support
    sc = s_final + g
    y_col = argmax_min_id(sc, idx)
    st.samp_bad += (valid & ~torch.isfinite(s_final.gather(1, y_col[:, None]).squeeze(1))).sum()
    st.chk[slots] = torch.where(valid, st.chk[slots] * 1000003 + _checksum(s_final, idx, keep), st.chk[slots])
    if st.B or st.W:
        if zc_all is None or (st.W and piT_full is None):
            raise RuntimeError("trunk_step: CD/ARGS statistics need the unmasked z and (ARGS) the untruncated pi_T at the candidates")
        _reweight_stats(st, slots, valid, idx, keep, zc_all, raw, T, logpi, y_col, piT_full, g=g, gen=gen)
    if st.A == 0:
        _own_update(st, slots, valid, logpi.gather(1, y_col[:, None]).squeeze(1).double(), None, None)
        return y_col
    safe = zc.unsqueeze(2) < st.thr.view(1, 1, -1)                                   # [R,M,A]; zc is +inf off the support
    none = ~safe.any(dim=1)                                                           # [R,A]
    big = torch.iinfo(torch.long).max
    zmin = zc.min(dim=1, keepdim=True).values
    fbid = torch.where(keep & (zc == zmin), idx, torch.full_like(idx, big)).min(dim=1, keepdim=True).values
    fb_col = (idx == fbid).to(torch.int8).argmax(dim=1)                               # [R]: the filter's fallback token
    sa = torch.where(safe, sc.unsqueeze(2), torch.full_like(safe, float("-inf"), dtype=sc.dtype))   # [R,M,A]
    smax = sa.max(dim=1, keepdim=True).values
    ida = idx.unsqueeze(2).expand_as(sa)
    first = torch.where((sa == smax) & safe, ida, torch.full_like(ida, big)).min(dim=1, keepdim=True).values
    surv_col = (ida == first).to(torch.int8).argmax(dim=1)                           # [R,A]
    tok_col = torch.where(none, fb_col.unsqueeze(1), surv_col)                       # QFD's token under the same noise
    # 12-02: the same decision through coupled_pick on QFD's final logits (check 2 of the in-batch retention: must equal the fork)
    cols_ = torch.arange(idx.shape[1], device=idx.device).view(1, -1)
    qmiss = []
    for a in range(st.A):
        sq = torch.where(safe[:, :, a], s_final, torch.full_like(s_final, float("-inf")))
        sq = torch.where(none[:, a:a + 1], torch.where(cols_ == fb_col.view(-1, 1), torch.zeros_like(s_final), torch.full_like(s_final, float("-inf"))), sq)
        qmiss.append(argmax_min_id(sq + g, idx) != y_col)
    first_mismatch(st.qa_mis, slots, valid, gen, torch.stack(qmiss, dim=1))
    same = tok_col == y_col.unsqueeze(1)
    # mu_alpha on the support: pi renormalised over the survivors, or a point mass on the fallback
    lpa = torch.where(safe, logpi.unsqueeze(2), torch.full_like(safe, float("-inf"), dtype=logpi.dtype))
    logZ = torch.logsumexp(lpa, dim=1, keepdim=True)
    lmu = torch.where(safe, lpa - logZ, torch.full_like(lpa, float("-inf")))
    cols = torch.arange(idx.shape[1], device=idx.device).view(1, -1, 1)
    lmu = torch.where(none.unsqueeze(1), torch.where(cols == fb_col.view(-1, 1, 1), torch.zeros_like(lmu), torch.full_like(lmu, float("-inf"))), lmu)
    lmu_y = lmu.gather(1, y_col.view(-1, 1, 1).expand(-1, 1, st.A)).squeeze(1).double()      # [R,A]
    lmu_t = lmu.gather(1, tok_col.unsqueeze(1)).squeeze(1).double()
    lpi_t = logpi.gather(1, tok_col).double()
    lpi_y = logpi.gather(1, y_col[:, None]).squeeze(1).double()                         # [R]
    v = valid.unsqueeze(1)
    c = st.coupled[slots] > 0.5
    fork = c & ~same & v
    stay = c & same & v
    st.lmu[slots] = st.lmu[slots] + torch.where(stay, lmu_y, torch.zeros_like(lmu_y))
    st.fork_gen[slots] = torch.where(fork, gen.unsqueeze(1).expand_as(fork).double(), st.fork_gen[slots])
    st.fork_tok[slots] = torch.where(fork, idx.gather(1, tok_col).double(), st.fork_tok[slots])
    st.lpi_at_fork[slots] = torch.where(fork, st.lpi[slots].unsqueeze(1).expand_as(fork), st.lpi_at_fork[slots])
    st.fork_lmu_tok[slots] = torch.where(fork, lmu_t, st.fork_lmu_tok[slots])
    st.fork_lpi_tok[slots] = torch.where(fork, lpi_t, st.fork_lpi_tok[slots])
    st.coupled[slots] = (c & ~fork).double()
    _own_update(st, slots, valid, lpi_y, None, None)
    return y_col


def replay_step(st: CoupledState, slots, valid, idx, y_col, pi, mus, V, keys=None, gen=None):
    """one replay step. Base's row is bit-identical to its recorded pass (checksums), and each setting ran its own forward on the same
    prefix in the same step. pi and every mu are (cand idx [R,M], logp [R,M] (-inf off the support), redo [R]) from ONE function, the
    candidate path the trunk samples base from. Accumulates Delta = log mu(y) - log pi(y), log Lambda over pi's support, genuine zeros
    (base's token outside mu's support), and rows whose nucleus the candidates could not decide."""
    pidx, plogp = pi[0], pi[1]
    y_tok = idx.gather(1, y_col[:, None])                                               # [R,1] base's sampled token id
    hit = pidx == y_tok
    lpy = torch.where(hit, plogp, torch.full_like(plogp, float("-inf"))).max(dim=1).values.double()
    st.rp_bad += (valid & torch.isinf(lpy)).sum()                                      # must stay 0: base's token is in its own support
    supp = torch.isfinite(plogp)
    if keys is not None:
        # 12-02 check 1: base's own law rebuilt here (final logits pi[3]) through the same pick must give base's token at every step
        first_mismatch(st.rp_base_mis, slots, valid, gen, coupled_pick(pi[3], pidx, keys) != y_tok.squeeze(1))
    for j, mu in enumerate(mus):
        midx, mlogp, mredo = mu[0], mu[1], mu[2]
        if keys is not None:
            first_mismatch(st.rp_mis[:, j], slots, valid, gen, coupled_pick(mu[3], midx, keys) != y_tok.squeeze(1))
        full = torch.full((midx.shape[0], V), float("-inf"), dtype=mlogp.dtype, device=mlogp.device).scatter_(1, midx, mlogp)
        lmy = full.gather(1, y_tok).squeeze(1).double()
        zero = torch.isinf(lmy)
        d = lmy - lpy                                                                    # -inf at a genuine zero, and it stays -inf
        gm = torch.where(supp, full.gather(1, pidx), torch.full_like(plogp, float("-inf")))           # log mu on pi's support A_t
        dA = torch.where(supp, gm - plogp, torch.full_like(plogp, float("-inf")))
        L = dA.max(dim=1).values.clamp(min=0.0).double()
        # THE PAPER'S FINAL DR (handoff section 0, qfd_repro qfd/metrics/dr.py step_log_survival; fixed 11-11, the replay had the earlier floored
        # form d - max(0, max d) without the mu(A_t) term): log(1 - phi_t) = log mu(A_t) + d_t(y_t) - max_{A_t} d_t, no floor, mu(A_t) <= 1;
        # phi_t = 1 (-inf) where mu(A_t) = 0 or mu(y_t) = 0
        logm = torch.logsumexp(gm, dim=1).clamp(max=0.0).double()
        ls = d - dA.max(dim=1).values.double() + logm
        ls = torch.where(torch.isfinite(ls), ls, torch.full_like(ls, float("-inf")))
        st.rp_ls[slots, j] = st.rp_ls[slots, j] + torch.where(valid, ls, torch.zeros_like(ls))
        st.rp_lsmax[slots, j] = torch.where(valid, torch.maximum(st.rp_lsmax[slots, j], ls), st.rp_lsmax[slots, j])   # must stay <= 1e-4 (the paper's step check)
        st.rp_d[slots, j] = st.rp_d[slots, j] + torch.where(valid, d, torch.zeros_like(d))
        st.rp_L[slots, j] = st.rp_L[slots, j] + torch.where(valid, L, torch.zeros_like(L))
        st.rp_z[slots, j] = st.rp_z[slots, j] + (valid & zero).double()
        st.rp_redo[slots, j] = st.rp_redo[slots, j] + (valid & mredo).double()


def own_step(st: CoupledState, slots, valid, idx, keep, raw, T, s_final, g, fallback_rows=None):
    """one step of a method's own run on the candidates (mode filter): sample, and add log pi / log mu at the sampled token"""
    st.snapshot(slots, valid)
    neg = torch.full_like(s_final, float("-inf"))
    logpi = torch.log_softmax(torch.where(keep, raw.float() / T, neg), dim=1)
    logmu = torch.log_softmax(s_final, dim=1)
    col = argmax_min_id(s_final + g, idx)
    st.samp_bad += (valid & ~torch.isfinite(s_final.gather(1, col[:, None]).squeeze(1))).sum()
    _own_update(st, slots, valid, logpi.gather(1, col[:, None]).squeeze(1).double(), logmu.gather(1, col[:, None]).squeeze(1).double(),
                fallback_rows)
    return col


def _own_update(st, slots, valid, lpi, lmu, fb):
    z = torch.zeros_like(lpi)
    st.lpi[slots] = st.lpi[slots] + torch.where(valid, lpi, z)
    if lmu is not None:
        st.own_lmu[slots] = st.own_lmu[slots] + torch.where(valid, lmu, z)
    if fb is not None:
        st.nfb[slots] = st.nfb[slots] + (valid & fb).double()
    st.nsteps[slots] = st.nsteps[slots] + valid.double()
