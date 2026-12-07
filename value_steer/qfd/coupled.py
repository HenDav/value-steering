# SPDX-License-Identifier: Apache-2.0
"""Coupled sampling: the base model and QFD at every level share one sampler, with QFD's fork recorded during
generation.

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

Own run. In an own run (QFD continuing from a fork under the filter) the sampler records the sums of log pi
and log mu at the request's own tokens.

Everything stays on the GPU; the driver reads it once per wave with `CoupledState.dump`. A subclass adds its
own per-request fields (`extra_fields`) and record entries (`record_extra`).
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
class CoupledState:
    """Per-request statistics on the GPU, in slots that are not reused between two dumps.

    Every field is a column (or block of columns) of one float64 matrix F (counts, flags and token ids are
    exact in float64), plus the int64 checksum of the final logits; the named attributes are views into F. The
    state before the latest step is kept in a second matrix (vLLM may discard a request's last sampled token).

    thresholds_logit: QFD thresholds in logit space (z < threshold survives), one per alpha.
    extra_fields: a subclass's own fields, (name, width, initial value); width None is one column read as a
    vector [n], an int a block [n, width].
    """

    def __init__(self, device, thresholds_logit, extra_fields=()):
        self.device = device
        self.thr = torch.tensor(list(thresholds_logit), dtype=torch.float32, device=device)
        self.A = int(self.thr.numel())
        # must stay 0: sampled tokens outside the support they were drawn from
        self.samp_bad = torch.zeros((), dtype=torch.long, device=device)
        A = max(self.A, 1)
        # qa_mis: first generated-token index at which coupled_pick on QFD's final logits (the base step's own
        # noise) differs from the base token; -1 = never
        self._layout = [
            ("lpi", None, 0.0), ("own_lmu", None, 0.0), ("nfb", None, 0.0), ("nsteps", None, 0.0),
            ("redo", None, 0.0),
            ("coupled", A, 1.0), ("fork_gen", A, -1.0), ("fork_tok", A, -1.0), ("lmu", A, 0.0),
            ("lpi_at_fork", A, 0.0), ("fork_lmu_tok", A, 0.0), ("fork_lpi_tok", A, 0.0), ("qa_mis", A, -1.0),
            *extra_fields]
        self.slot_of: dict[str, int] = {}
        self.F = None
        self.cap = 0
        self._grow(1024)

    def _views(self, F, prefix=""):
        c = 0
        for name, w, _ in self._layout:
            setattr(self, prefix + name, F[:, c] if w is None else F[:, c:c + w])
            c += w or 1

    def _grow(self, n):
        init = torch.cat([torch.full((w or 1,), v, dtype=torch.float64) for _, w, v in self._layout])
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
            col[name] = F[s, c:c + (w or 1)].tolist()
            c += w or 1
        r = {"lpi": col["lpi"][0], "own_lmu": col["own_lmu"][0], "n_fallback": int(col["nfb"][0]),
             "steps": int(col["nsteps"][0]), "chk": int(chk[s]), "redo_steps": int(col["redo"][0])}
        self.record_extra(col, r)
        if self.A:
            r["qfd"] = [{"forked": col["coupled"][a] < 0.5, "fork_gen": int(col["fork_gen"][a]),
                         "fork_tok": int(col["fork_tok"][a]), "lmu": col["lmu"][a],
                         "lpi_at_fork": col["lpi_at_fork"][a], "fork_lmu_tok": col["fork_lmu_tok"][a],
                         "fork_lpi_tok": col["fork_lpi_tok"][a], "mis_gen": int(col["qa_mis"][a])}
                        for a in range(self.A)]
        return r

    def record_extra(self, col: dict, r: dict) -> None:
        """A subclass's entries of a request's record: `col` maps each field to its values (a list)."""

    def check(self) -> None:
        """Raise if a step broke an invariant since the last dump (called by `dump` before reading)."""
        bad = int(self.samp_bad)
        self.samp_bad.zero_()
        if bad:
            raise RuntimeError(f"coupled sampler: {bad} sampled tokens lay outside their support")

    def dump(self) -> dict:
        """Host copy of every request seen since the last dump, each with its state before its latest step
        under "prev"; clears the state."""
        n = len(self.slot_of)
        if n == 0:
            return {}
        self.check()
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


def trunk_step(st: CoupledState, slots, valid, gen, idx, keep, z, raw, T, s_final, g):
    """One step of the base model's pass on the candidates. Returns the column the base model samples.

    idx [R, M] candidate token ids; keep [R, M] the support of the sampling law; z [R, M] value-head logits
    (+inf off the support); raw [R, M] logits before the filter (penalised as the sampler sees them); s_final
    [R, M] final logits (raw / T on the support, -inf off it); g [R, M] the Gumbel noise.
    Every threshold shares s_final + g, so its decision uses the base model's exact numbers."""
    st.snapshot(slots, valid)
    neg = torch.full_like(s_final, NEG_INF)
    logpi = torch.log_softmax(torch.where(keep, raw.float() / T, neg), dim=1)
    sc = s_final + g
    y_col = argmax_min_id(sc, idx)
    st.samp_bad += (valid & ~torch.isfinite(s_final.gather(1, y_col[:, None]).squeeze(1))).sum()
    st.chk[slots] = torch.where(valid, st.chk[slots] * 1000003 + _checksum(s_final, idx, keep), st.chk[slots])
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
    """One step of an own run on the candidates: sample from s_final under the counter noise and add log pi and
    log mu at the sampled token. Returns the sampled column."""
    st.snapshot(slots, valid)
    neg = torch.full_like(s_final, NEG_INF)
    logpi = torch.log_softmax(torch.where(keep, raw.float() / T, neg), dim=1)
    logmu = torch.log_softmax(s_final, dim=1)
    col = argmax_min_id(s_final + g, idx)
    st.samp_bad += (valid & ~torch.isfinite(s_final.gather(1, col[:, None]).squeeze(1))).sum()
    _own_update(st, slots, valid, logpi.gather(1, col[:, None]).squeeze(1).double(),
                logmu.gather(1, col[:, None]).squeeze(1).double(), fallback_rows)
    return col
