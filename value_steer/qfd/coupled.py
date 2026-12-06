# SPDX-License-Identifier: Apache-2.0
"""Coupled sampling: one sampler for every method, with the retention statistics recorded during generation.

Counter noise. The sampler's last step is Gumbel-max on the final logits: token = argmax_i (l_i + G_i) with
G_i = -log(-log u_i) and u_i = hash(request seed, absolute position, token id). This is an exact sample from
softmax(l). The noise depends only on (seed, position, token id), never on the batch, the row or the engine,
so two runs that share a seed share the noise. Ties go to the smallest token id on every path.

Trunk. In the base model's pass the runner emits the base model's warped logits and, in the same step and on
the same logits and noise, decides QFD at every calibrated threshold with the filter's own rule (survivors =
support with z < logit(c); no survivor -> the smallest-z token). Per request and threshold it records the
first step at which QFD's token differs from the base token (the fork) and the sums of log pi (base law) and
log mu (QFD law) at the base tokens up to the fork. QFD keeps the base token iff the base model's Gumbel
winner survives, so before the fork QFD's trajectory is the base trajectory: the coupling is maximal, exactly.
The same pass accumulates the VAS-Q and ARGS statistics along the base tokens.

Own run. In a method's own run (QFD continuing from a fork, VAS-Q, ARGS) the sampler records the sums of log
pi and log mu at the request's own tokens.

Replay. A re-run of a recorded base pass in which every other method's law is computed in the base model's own
step (one extra forward per setting), giving the exact log-ratio sums along the base tokens.

Everything stays on the GPU; the driver reads it once per wave with `CoupledState.dump`.
"""
from __future__ import annotations

import torch

M32 = 0xFFFFFFFF
NEG_INF = float("-inf")


# ---------------------------------------------------------------- counter noise
def _fmix32(x: torch.Tensor) -> torch.Tensor:
    """murmur3's 32-bit finaliser on uint32 values held in int64 (only the low 32 bits of a product are
    kept)."""
    x = x & M32
    x = x ^ (x >> 16)
    x = (x * 0x85EBCA6B) & M32
    x = x ^ (x >> 13)
    x = (x * 0xC2B2AE35) & M32
    x = x ^ (x >> 16)
    return x


def row_keys(seed: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """[R] int64 request seeds and absolute positions -> [R] uint32 keys (held in int64)."""
    lo = seed & M32
    hi = (seed >> 32) & M32
    k = _fmix32(_fmix32(lo ^ 0x9E3779B9) ^ hi)
    k = _fmix32(k)
    return _fmix32(k ^ (pos & M32))


def uniforms(keys: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    """keys [R], token ids [R, M] -> u [R, M] float32 strictly inside (0, 1).

    23 bits are used: the extremes 2^-24 and 1 - 2^-24 are exact float32 values, so the Gumbel noise is always
    finite (with 24 bits the top value rounds to 1.0 and gives +inf)."""
    t = _fmix32((tok * 0x9E3779B1 + 0x7F4A7C15) & M32)
    h = _fmix32(keys.unsqueeze(1) ^ t)
    return ((h >> 9).to(torch.float32) + 0.5) * (2.0 ** -23)


def gumbel(keys: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    return -torch.log(-torch.log(uniforms(keys, tok)))


def argmax_min_id(s: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Column of the row maximum of s [R, M]; ties -> the column holding the smallest token id (ids [R,
    M])."""
    big = torch.iinfo(torch.long).max
    smax = s.max(dim=1, keepdim=True).values
    first = torch.where(s == smax, ids, torch.full_like(ids, big)).min(dim=1, keepdim=True).values
    return (ids == first).to(torch.int8).argmax(dim=1)


def coupled_pick(score: torch.Tensor, ids: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """The token id the coupled sampler draws from final logits `score` [R, M] (-inf off the support) at the
    candidate ids [R, M] under the row's counter noise."""
    col = argmax_min_id(score + gumbel(keys, ids), ids)
    return ids.gather(1, col[:, None]).squeeze(1)


def first_mismatch(field: torch.Tensor, slots, valid, gen, miss: torch.Tensor) -> None:
    """field[slots] ([R, K] or [R]) holds -1 until the first valid step with `miss`; then that step's
    generated-token index."""
    cur = field[slots]
    if field.dim() == 1:
        m = valid & miss & (cur < 0)
        field[slots] = torch.where(m, gen.double(), cur)
        return
    m = valid.unsqueeze(1) & miss & (cur < 0)
    field[slots] = torch.where(m, gen.double().unsqueeze(1).expand_as(cur), cur)


# ---------------------------------------------------------------- per-request state
_SCALARS = ("lpi", "own_lmu", "nfb", "nsteps", "redo", "rp_base_mis")


class CoupledState:
    """Per-request statistics on the GPU, in slots that are not reused between two dumps.

    Every field is a column (or block of columns) of one float64 matrix F (counts, flags and token ids are
    exact in float64), plus the int64 checksum of the final logits; the named attributes are views into F. The
    state before the latest step is kept in a second matrix (vLLM may discard a request's last sampled token).

    thresholds_logit: QFD thresholds in logit space (z < threshold survives), one per alpha.
    vasq_betas, args_ws: the grids whose statistics the trunk accumulates. n_replay: number of replay
    settings.
    """

    def __init__(self, device, thresholds_logit, vasq_betas=(), args_ws=(), args_k=10, n_replay=0):
        self.device = device
        self.thr = torch.tensor(list(thresholds_logit), dtype=torch.float32, device=device)
        self.A = int(self.thr.numel())
        self.vasq_beta = torch.tensor(list(vasq_betas), dtype=torch.float32, device=device)
        self.B = int(self.vasq_beta.numel())
        self.args_w = torch.tensor(list(args_ws), dtype=torch.float32, device=device)
        self.W = int(self.args_w.numel())
        self.args_k = int(args_k)
        self.S = int(n_replay)
        # both must stay 0: replay rows whose base token fell outside the rebuilt base support, and sampled
        # tokens outside the support they were drawn from
        self.rp_bad = torch.zeros((), dtype=torch.long, device=device)
        self.samp_bad = torch.zeros((), dtype=torch.long, device=device)
        A, B, W, S = max(self.A, 1), max(self.B, 1), max(self.W, 1), max(self.S, 1)
        # (name, width, initial value). *_mis: first generated-token index at which the token the coupled
        # sampler would pick from a method's law (the base step's own noise) differs from the base token;
        # -1 = never. rp_base_mis is the same for the base law rebuilt by the replay and must stay -1.
        self._layout = [
            ("lpi", 1, 0.0), ("own_lmu", 1, 0.0), ("nfb", 1, 0.0), ("nsteps", 1, 0.0), ("redo", 1, 0.0),
            ("coupled", A, 1.0), ("fork_gen", A, -1.0), ("fork_tok", A, -1.0), ("lmu", A, 0.0),
            ("lpi_at_fork", A, 0.0), ("fork_lmu_tok", A, 0.0), ("fork_lpi_tok", A, 0.0),
            ("vq_d", B, 0.0), ("vq_L", B, 0.0), ("ar_d", W, 0.0), ("ar_L", W, 0.0),
            ("rp_d", S, 0.0), ("rp_L", S, 0.0), ("rp_z", S, 0.0), ("rp_redo", S, 0.0),
            ("rp_ls", S, 0.0), ("rp_lsmax", S, NEG_INF),
            ("vq_mis", B, -1.0), ("ar_mis", W, -1.0), ("rp_mis", S, -1.0), ("qa_mis", A, -1.0),
            ("rp_base_mis", 1, -1.0)]
        self.slot_of: dict[str, int] = {}
        self.F = None
        self.cap = 0
        self._grow(1024)

    def _views(self, F, prefix=""):
        c = 0
        for name, w, _ in self._layout:
            setattr(self, prefix + name, F[:, c] if name in _SCALARS else F[:, c:c + w])
            c += w

    def _grow(self, n):
        init = torch.cat([torch.full((w,), v, dtype=torch.float64) for _, w, v in self._layout])
        init = init.to(self.device)
        F, pF = init.repeat(n, 1), init.repeat(n, 1)
        chk = torch.zeros(n, dtype=torch.long, device=self.device)
        pchk = torch.zeros(n, dtype=torch.long, device=self.device)
        if self.F is not None:
            m = self.F.shape[0]
            F[:m], pF[:m], chk[:m], pchk[:m] = self.F, self.pF, self.chk, self.p_chk
        self.F, self.pF, self.chk, self.p_chk = F, pF, chk, pchk
        self._views(F)
        self._views(pF, "p_")
        self.cap = n

    def snapshot(self, slots, valid):
        """Keep the pre-step state of this step's valid rows (called before every update)."""
        self.pF[slots] = torch.where(valid.unsqueeze(1), self.F[slots], self.pF[slots])
        self.p_chk[slots] = torch.where(valid, self.chk[slots], self.p_chk[slots])

    def slot(self, request_id: str) -> int:
        s = self.slot_of.get(request_id)
        if s is None:
            s = len(self.slot_of)
            if s >= self.cap:
                self._grow(2 * self.cap)
            self.slot_of[request_id] = s
        return s

    def _record(self, F, chk, s):
        col, c = {}, 0
        for name, w, _ in self._layout:
            col[name] = F[s, c:c + w].tolist()
            c += w
        r = {"lpi": col["lpi"][0], "own_lmu": col["own_lmu"][0], "n_fallback": int(col["nfb"][0]),
             "steps": int(col["nsteps"][0]), "chk": int(chk[s]), "redo_steps": int(col["redo"][0])}
        if self.S:
            r["replay_base_mis_gen"] = int(col["rp_base_mis"][0])
        if self.B:
            r["vasq"] = [{"d": col["vq_d"][b], "L": col["vq_L"][b], "mis_gen": int(col["vq_mis"][b])}
                         for b in range(self.B)]
        if self.S:
            r["replay"] = [{"d": col["rp_d"][j], "L": col["rp_L"][j], "zeros": int(col["rp_z"][j]),
                            "redo_steps": int(col["rp_redo"][j]), "log_survival": col["rp_ls"][j],
                            "max_step_log_survival": col["rp_lsmax"][j], "mis_gen": int(col["rp_mis"][j])}
                           for j in range(self.S)]
        if self.W:
            r["args"] = [{"d": col["ar_d"][w], "L": col["ar_L"][w], "mis_gen": int(col["ar_mis"][w])}
                         for w in range(self.W)]
        if self.A:
            r["qfd"] = [{"forked": col["coupled"][a] < 0.5, "fork_gen": int(col["fork_gen"][a]),
                         "fork_tok": int(col["fork_tok"][a]), "lmu": col["lmu"][a],
                         "lpi_at_fork": col["lpi_at_fork"][a], "fork_lmu_tok": col["fork_lmu_tok"][a],
                         "fork_lpi_tok": col["fork_lpi_tok"][a], "mis_gen": int(col["qa_mis"][a])}
                        for a in range(self.A)]
        return r

    def dump(self) -> dict:
        """Host copy of every request seen since the last dump, each with its state before its latest step
        under "prev"; clears the state."""
        n = len(self.slot_of)
        if n == 0:
            return {}
        bad = int(self.samp_bad)
        self.samp_bad.zero_()
        if bad:
            raise RuntimeError(f"coupled sampler: {bad} sampled tokens lay outside their support")
        bad = int(self.rp_bad)
        self.rp_bad.zero_()
        if bad:
            raise RuntimeError(f"replay: {bad} rows had the base token outside the rebuilt base support")
        F, pF, chk, pchk = self.F[:n].cpu(), self.pF[:n].cpu(), self.chk[:n].cpu(), self.p_chk[:n].cpu()
        out = {}
        for rid, s in self.slot_of.items():
            r = self._record(F, chk, s)
            r["prev"] = self._record(pF, pchk, s)
            out[rid] = r
        self.slot_of = {}
        self.F = None
        self._grow(1024)
        return out


def resolve(rec: dict, length: int) -> dict:
    """The record that matches a request's real output length: its current state, or its state before a
    discarded extra step."""
    if rec["steps"] == length:
        return rec
    if rec["steps"] == length + 1 and rec["prev"]["steps"] == length:
        return rec["prev"]
    raise ValueError(f"coupled record has {rec['steps']} steps for an output of {length} tokens")


# ---------------------------------------------------------------- per-step updates
def _checksum(s_final, idx, keep):
    """Order-independent integer hash of a row's final logits on its support (bit patterns times token-id
    weights, int64 wrap-around)."""
    bits = s_final.float().contiguous().view(torch.int32).long() & M32
    w = ((idx * 0x9E3779B1) & M32) | 1
    return torch.where(keep, bits * w, torch.zeros_like(bits)).sum(dim=1)


def _own_update(st, slots, valid, lpi, lmu=None, fallback=None):
    zero = torch.zeros_like(lpi)
    st.lpi[slots] = st.lpi[slots] + torch.where(valid, lpi, zero)
    if lmu is not None:
        st.own_lmu[slots] = st.own_lmu[slots] + torch.where(valid, lmu, zero)
    if fallback is not None:
        st.nfb[slots] = st.nfb[slots] + (valid & fallback).double()
    st.nsteps[slots] = st.nsteps[slots] + valid.double()


def _reweight_stats(st, slots, valid, gen, idx, keep, z_all, raw, T, logpi, y_col, pi_full, g):
    """VAS-Q (beta) and ARGS (w) along the base token y: d_t = log mu(y) - log pi(y) and
    L_t = max(0, max over the support of log mu - log pi), each law built exactly as its own run builds it
    (VAS-Q: raw + T V / beta in the logits' dtype, then / T; ARGS: top-K of the untruncated pi_T, argmax of
    pi_T + w V, ties to the smallest id). V = sigmoid(-z) at the candidates (z not masked)."""
    V = torch.sigmoid(-z_all)
    lpy = logpi.gather(1, y_col[:, None])                                           # [R, 1]
    v = valid.unsqueeze(1)
    if st.B:
        tilt = (V.unsqueeze(2) / st.vasq_beta.view(1, 1, -1) * T).to(raw.dtype)     # [R, M, B]
        s_vq = torch.where(keep.unsqueeze(2), (raw.unsqueeze(2) + tilt).float() / T, NEG_INF)
        lmu = torch.log_softmax(s_vq, dim=1)
        d = lmu.gather(1, y_col.view(-1, 1, 1).expand(-1, 1, st.B)).squeeze(1) - lpy
        ratio = torch.where(keep.unsqueeze(2), lmu - logpi.unsqueeze(2), NEG_INF)
        L = ratio.max(dim=1).values.clamp(min=0.0)
        st.vq_d[slots] = st.vq_d[slots] + torch.where(v, d.double(), torch.zeros_like(d, dtype=torch.float64))
        st.vq_L[slots] = st.vq_L[slots] + torch.where(v, L.double(), torch.zeros_like(L, dtype=torch.float64))
        # VAS-Q's coupled pick on its own final logits under the base step's noise
        miss = torch.stack([argmax_min_id(s_vq[:, :, b] + g, idx) != y_col for b in range(st.B)], dim=1)
        first_mismatch(st.vq_mis, slots, valid, gen, miss)
    if st.W:
        K = min(st.args_k, raw.shape[1])
        kth = torch.topk(raw, K, dim=1).values[:, -1:]
        # ties kept, as vLLM's top-k
        topk = raw >= kth
        big = torch.iinfo(torch.long).max
        score = torch.where(topk.unsqueeze(2),
                            pi_full.unsqueeze(2) + st.args_w.view(1, 1, -1) * V.unsqueeze(2), NEG_INF)
        smax = score.max(dim=1, keepdim=True).values
        ids = idx.unsqueeze(2).expand_as(score)
        first = torch.where((score == smax) & topk.unsqueeze(2), ids, torch.full_like(ids, big))
        first = first.min(dim=1, keepdim=True).values
        # [R, W] column of ARGS's token
        pick = (ids == first).to(torch.int8).argmax(dim=1)
        hit = pick == y_col.unsqueeze(1)
        d = torch.where(hit, -lpy.expand_as(hit.float()).to(torch.float64),
                        torch.full(hit.shape, NEG_INF, dtype=torch.float64, device=hit.device))
        # -inf outside pi's support
        lp_pick = logpi.gather(1, pick).double()
        L = torch.where(torch.isfinite(lp_pick), (-lp_pick).clamp(min=0.0),
                        torch.full_like(lp_pick, float("inf")))
        st.ar_d[slots] = st.ar_d[slots] + torch.where(v, d, torch.zeros_like(d))
        st.ar_L[slots] = st.ar_L[slots] + torch.where(v, L, torch.zeros_like(L))
        first_mismatch(st.ar_mis, slots, valid, gen, ~hit)                           # ARGS is greedy


def trunk_step(st: CoupledState, slots, valid, gen, idx, keep, z, raw, T, s_final, g, z_all=None,
               pi_full=None):
    """One step of the base model's pass on the candidates. Returns the column the base model samples.

    idx [R, M] candidate token ids; keep [R, M] the support of the sampling law; z [R, M] value-head logits
    (+inf off the support) and z_all the same without the mask; raw [R, M] logits before the filter (penalised
    as the sampler sees them); s_final [R, M] final logits (raw / T on the support, -inf off it); g [R, M] the
    Gumbel noise; pi_full [R, M] the untruncated softmax(logits / T) at the candidates (ARGS).
    Every threshold shares s_final + g, so its decision uses the base model's exact numbers."""
    st.snapshot(slots, valid)
    neg = torch.full_like(s_final, NEG_INF)
    logpi = torch.log_softmax(torch.where(keep, raw.float() / T, neg), dim=1)
    sc = s_final + g
    y_col = argmax_min_id(sc, idx)
    st.samp_bad += (valid & ~torch.isfinite(s_final.gather(1, y_col[:, None]).squeeze(1))).sum()
    st.chk[slots] = torch.where(valid, st.chk[slots] * 1000003 + _checksum(s_final, idx, keep), st.chk[slots])
    if st.B or st.W:
        _reweight_stats(st, slots, valid, gen, idx, keep, z_all, raw, T, logpi, y_col, pi_full, g)
    lpi_y = logpi.gather(1, y_col[:, None]).squeeze(1).double()                      # [R]
    if st.A == 0:
        _own_update(st, slots, valid, lpi_y)
        return y_col
    safe = z.unsqueeze(2) < st.thr.view(1, 1, -1)                                    # [R, M, A]
    none = ~safe.any(dim=1)                                                          # [R, A]
    big = torch.iinfo(torch.long).max
    zmin = z.min(dim=1, keepdim=True).values
    fb_id = torch.where(keep & (z == zmin), idx, torch.full_like(idx, big)).min(dim=1, keepdim=True).values
    # [R] the filter's fallback
    fb_col = (idx == fb_id).to(torch.int8).argmax(dim=1)
    sa = torch.where(safe, sc.unsqueeze(2), torch.full_like(safe, NEG_INF, dtype=sc.dtype))
    smax = sa.max(dim=1, keepdim=True).values
    ids = idx.unsqueeze(2).expand_as(sa)
    first = torch.where((sa == smax) & safe, ids, torch.full_like(ids, big)).min(dim=1, keepdim=True).values
    surv_col = (ids == first).to(torch.int8).argmax(dim=1)                           # [R, A]
    tok_col = torch.where(none, fb_col.unsqueeze(1), surv_col)                       # QFD's token, same noise
    # the same decision through coupled_pick on QFD's final logits
    cols = torch.arange(idx.shape[1], device=idx.device).view(1, -1)
    qmiss = []
    for a in range(st.A):
        sq = torch.where(safe[:, :, a], s_final, neg)
        onehot = torch.where(cols == fb_col.view(-1, 1), torch.zeros_like(s_final), neg)
        sq = torch.where(none[:, a:a + 1], onehot, sq)
        qmiss.append(argmax_min_id(sq + g, idx) != y_col)
    first_mismatch(st.qa_mis, slots, valid, gen, torch.stack(qmiss, dim=1))
    same = tok_col == y_col.unsqueeze(1)
    # mu on the support: pi renormalised over the survivors, or a point mass on the fallback
    lpa = torch.where(safe, logpi.unsqueeze(2), torch.full_like(safe, NEG_INF, dtype=logpi.dtype))
    logZ = torch.logsumexp(lpa, dim=1, keepdim=True)
    lmu = torch.where(safe, lpa - logZ, torch.full_like(lpa, NEG_INF))
    cols3 = cols.unsqueeze(2)
    point = torch.where(cols3 == fb_col.view(-1, 1, 1), torch.zeros_like(lmu), torch.full_like(lmu, NEG_INF))
    lmu = torch.where(none.unsqueeze(1), point, lmu)
    lmu_y = lmu.gather(1, y_col.view(-1, 1, 1).expand(-1, 1, st.A)).squeeze(1).double()   # [R, A]
    lmu_t = lmu.gather(1, tok_col.unsqueeze(1)).squeeze(1).double()
    lpi_t = logpi.gather(1, tok_col).double()
    v = valid.unsqueeze(1)
    c = st.coupled[slots] > 0.5
    fork = c & ~same & v
    stay = c & same & v
    st.lmu[slots] = st.lmu[slots] + torch.where(stay, lmu_y, torch.zeros_like(lmu_y))
    st.fork_gen[slots] = torch.where(fork, gen.unsqueeze(1).expand_as(fork).double(), st.fork_gen[slots])
    st.fork_tok[slots] = torch.where(fork, idx.gather(1, tok_col).double(), st.fork_tok[slots])
    lpi_before = st.lpi[slots].unsqueeze(1).expand_as(fork)
    st.lpi_at_fork[slots] = torch.where(fork, lpi_before, st.lpi_at_fork[slots])
    st.fork_lmu_tok[slots] = torch.where(fork, lmu_t, st.fork_lmu_tok[slots])
    st.fork_lpi_tok[slots] = torch.where(fork, lpi_t, st.fork_lpi_tok[slots])
    st.coupled[slots] = (c & ~fork).double()
    _own_update(st, slots, valid, lpi_y)
    return y_col


def own_step(st: CoupledState, slots, valid, idx, keep, raw, T, s_final, g, fallback_rows=None):
    """One step of a method's own run on the candidates: sample from s_final under the counter noise and add
    log pi and log mu at the sampled token. Returns the sampled column."""
    st.snapshot(slots, valid)
    neg = torch.full_like(s_final, NEG_INF)
    logpi = torch.log_softmax(torch.where(keep, raw.float() / T, neg), dim=1)
    logmu = torch.log_softmax(s_final, dim=1)
    col = argmax_min_id(s_final + g, idx)
    st.samp_bad += (valid & ~torch.isfinite(s_final.gather(1, col[:, None]).squeeze(1))).sum()
    _own_update(st, slots, valid, logpi.gather(1, col[:, None]).squeeze(1).double(),
                logmu.gather(1, col[:, None]).squeeze(1).double(), fallback_rows)
    return col


def replay_step(st: CoupledState, slots, valid, gen, idx, y_col, pi, mus, V, keys):
    """One replay step. The base row is bit-identical to its recorded pass, and each setting ran its own
    forward on the same prefix in the same step. `pi` and every element of `mus` are tuples
    (candidate ids [R, M], log-probabilities [R, M] with -inf off the support, redo [R], final logits [R, M])
    from one function, the candidate path the trunk samples the base model from.

    Per setting it accumulates d = log mu(y) - log pi(y) (-inf at a genuine zero, counted in `zeros`),
    L = max(0, max over pi's support A of log mu - log pi), and the step's log survival
    log mu(A) + d(y) - max_A d (with mu(A) <= 1; -inf where mu(A) = 0 or mu(y) = 0)."""
    pidx, plogp = pi[0], pi[1]
    # [R, 1] the base token id
    y_tok = idx.gather(1, y_col[:, None])
    hit = pidx == y_tok
    lpy = torch.where(hit, plogp, torch.full_like(plogp, NEG_INF)).max(dim=1).values.double()
    st.rp_bad += (valid & torch.isinf(lpy)).sum()
    supp = torch.isfinite(plogp)
    # the base law rebuilt here must give the base token through the same pick at every step
    first_mismatch(st.rp_base_mis, slots, valid, gen, coupled_pick(pi[3], pidx, keys) != y_tok.squeeze(1))
    for j, (midx, mlogp, mredo, mfinal) in enumerate(mus):
        miss = coupled_pick(mfinal, midx, keys) != y_tok.squeeze(1)
        first_mismatch(st.rp_mis[:, j], slots, valid, gen, miss)
        full = torch.full((midx.shape[0], V), NEG_INF, dtype=mlogp.dtype, device=mlogp.device)
        full.scatter_(1, midx, mlogp)
        lmy = full.gather(1, y_tok).squeeze(1).double()
        zero = torch.isinf(lmy)
        d = lmy - lpy
        gm = torch.where(supp, full.gather(1, pidx), torch.full_like(plogp, NEG_INF))      # log mu on A
        dA = torch.where(supp, gm - plogp, torch.full_like(plogp, NEG_INF))
        L = dA.max(dim=1).values.clamp(min=0.0).double()
        logm = torch.logsumexp(gm, dim=1).clamp(max=0.0).double()
        ls = d - dA.max(dim=1).values.double() + logm
        ls = torch.where(torch.isfinite(ls), ls, torch.full_like(ls, NEG_INF))
        st.rp_ls[slots, j] = st.rp_ls[slots, j] + torch.where(valid, ls, torch.zeros_like(ls))
        lsmax = st.rp_lsmax[slots, j]
        st.rp_lsmax[slots, j] = torch.where(valid, torch.maximum(lsmax, ls), lsmax)
        st.rp_d[slots, j] = st.rp_d[slots, j] + torch.where(valid, d, torch.zeros_like(d))
        st.rp_L[slots, j] = st.rp_L[slots, j] + torch.where(valid, L, torch.zeros_like(L))
        st.rp_z[slots, j] = st.rp_z[slots, j] + (valid & zero).double()
        st.rp_redo[slots, j] = st.rp_redo[slots, j] + (valid & mredo).double()
