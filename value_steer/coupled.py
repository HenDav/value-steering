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
FIELDS = ("coupled", "fork_gen", "fork_tok", "lmu", "lpi_at_fork", "fork_lmu_tok", "fork_lpi_tok", "lpi", "own_lmu", "nfb", "nsteps")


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
    """keys [R] (uint32 in int64), tok [R, M] int64 -> u [R, M] float32 strictly inside (0, 1)"""
    t = _fmix32((tok * 0x9E3779B1 + 0x7F4A7C15) & M32)
    h = _fmix32(keys.unsqueeze(1) ^ t)
    return ((h >> 8).to(torch.float32) + 0.5) * (2.0 ** -24)


def gumbel(keys: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    return -torch.log(-torch.log(uniforms(keys, tok)))


def argmax_min_id(s: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """column of the row maximum of s [R, M]; ties -> the column holding the smallest token id (ids [R, M])"""
    big = torch.iinfo(torch.long).max
    smax = s.max(dim=1, keepdim=True).values
    first = torch.where(s == smax, ids, torch.full_like(ids, big)).min(dim=1, keepdim=True).values
    return (ids == first).to(torch.int8).argmax(dim=1)


def sample_full(logits: torch.Tensor, keys: torch.Tensor, chunk_elems: int = 1 << 25) -> torch.Tensor:
    """Gumbel-max over the whole vocabulary (runs without the runner's candidate set), in row chunks; ties -> smallest id"""
    R, V = logits.shape
    out = torch.empty(R, dtype=torch.long, device=logits.device)
    rows = max(1, chunk_elems // V)
    ar = torch.arange(V, device=logits.device, dtype=torch.long)
    for r0 in range(0, R, rows):
        r1 = min(R, r0 + rows)
        ids = ar.unsqueeze(0).expand(r1 - r0, V)
        s = logits[r0:r1].float() + gumbel(keys[r0:r1], ids)
        out[r0:r1] = s.argmax(dim=1)          # torch returns the first maximum = the smallest token id
    return out


class CoupledState:
    """per-request statistics, kept on the GPU in slots that are never reused within an engine's life (dumped, then cleared)"""

    def __init__(self, device, alphas_logit):
        self.device = device
        self.thr = torch.tensor(list(alphas_logit), dtype=torch.float32, device=device)   # [A], logit space (z < thr survives)
        self.A = int(self.thr.numel())
        self.slot_of: dict[str, int] = {}
        self.cap = 0
        self._grow(1024)

    def _grow(self, n):
        d, A = self.device, max(self.A, 1)
        def g(old, shape, fill, dtype):
            t = torch.full(shape, fill, dtype=dtype, device=d)
            if old is not None:
                t[: old.shape[0]] = old
            return t
        o = self.__dict__
        self.coupled = g(o.get("coupled"), (n, A), True, torch.bool)
        self.fork_gen = g(o.get("fork_gen"), (n, A), -1, torch.long)
        self.fork_tok = g(o.get("fork_tok"), (n, A), -1, torch.long)
        self.lmu = g(o.get("lmu"), (n, A), 0.0, torch.float64)            # sum log mu_alpha(y_base) while coupled
        self.lpi_at_fork = g(o.get("lpi_at_fork"), (n, A), 0.0, torch.float64)
        self.fork_lmu_tok = g(o.get("fork_lmu_tok"), (n, A), 0.0, torch.float64)
        self.fork_lpi_tok = g(o.get("fork_lpi_tok"), (n, A), 0.0, torch.float64)
        self.lpi = g(o.get("lpi"), (n,), 0.0, torch.float64)                # sum log pi at the request's own tokens
        self.own_lmu = g(o.get("own_lmu"), (n,), 0.0, torch.float64)        # sum log mu at the request's own tokens (filter mode)
        self.nfb = g(o.get("nfb"), (n,), 0, torch.long)                     # own steps that took the no-survivor fallback
        self.nsteps = g(o.get("nsteps"), (n,), 0, torch.long)
        # each request's state BEFORE its latest step: with async scheduling vLLM runs one more step after a request's final token and
        # discards that token, so the driver reads `prev` whenever the recorded steps exceed the request's real length by one
        for k in FIELDS:
            setattr(self, "p_" + k, g(o.get("p_" + k), tuple(getattr(self, k).shape), 0, getattr(self, k).dtype))
        self.cap = n

    def snapshot(self, slots, valid):
        """keep the pre-step state of this step's valid rows (called before every update)"""
        for k in FIELDS:
            cur, prev = getattr(self, k), getattr(self, "p_" + k)
            v = valid.view(-1, *([1] * (cur.dim() - 1)))
            prev[slots] = torch.where(v, cur[slots], prev[slots])

    def slot(self, rid: str) -> int:
        s = self.slot_of.get(rid)
        if s is None:
            s = len(self.slot_of)
            if s >= self.cap:
                self._grow(2 * self.cap)
            self.slot_of[rid] = s
        return s

    def _records(self, c, prefix, s):
        r = {"lpi": float(c[prefix + "lpi"][s]), "own_lmu": float(c[prefix + "own_lmu"][s]), "n_fallback": int(c[prefix + "nfb"][s]),
             "steps": int(c[prefix + "nsteps"][s])}
        if self.A:
            r["alpha"] = [{"forked": not bool(c[prefix + "coupled"][s, a]), "fork_gen": int(c[prefix + "fork_gen"][s, a]),
                           "fork_tok": int(c[prefix + "fork_tok"][s, a]), "lmu": float(c[prefix + "lmu"][s, a]),
                           "lpi_at_fork": float(c[prefix + "lpi_at_fork"][s, a]), "fork_lmu_tok": float(c[prefix + "fork_lmu_tok"][s, a]),
                           "fork_lpi_tok": float(c[prefix + "fork_lpi_tok"][s, a])} for a in range(self.A)]
        return r

    def dump(self) -> dict:
        """host copy of every request seen since the last dump, each with its state before its latest step under "prev"; clears the state"""
        n = len(self.slot_of)
        if n == 0:
            return {}
        c = {k: getattr(self, k)[:n].cpu() for k in FIELDS}
        c.update({"p_" + k: getattr(self, "p_" + k)[:n].cpu() for k in FIELDS})
        out = {}
        for rid, s in self.slot_of.items():
            r = self._records(c, "", s); r["prev"] = self._records(c, "p_", s)
            out[rid] = r
        self.slot_of = {}
        for k in FIELDS:
            self.__dict__.pop(k); self.__dict__.pop("p_" + k)
        self._grow(1024)
        return out


def resolve(rec: dict, length: int) -> dict:
    """the record that matches a request's real output length: its current state, or its state before a discarded extra step"""
    if rec["steps"] == length:
        return rec
    if rec["steps"] == length + 1 and rec["prev"]["steps"] == length:
        return rec["prev"]
    raise ValueError(f"coupled record has {rec['steps']} steps for an output of {length} tokens: not 0 or 1 discarded step")


def trunk_step(st: CoupledState, slots, valid, gen, idx, keep, zc, raw, T, s_final, g):
    """one trunk step on the candidates. raw [R,M]: logits before the filter at the candidates (penalised as the sampler sees them);
    s_final [R,M] = final logits at the candidates (base's warp: raw/T on the support, -inf off it); g [R,M] Gumbel noise.
    Returns the column base samples (y_col). All alphas share s_final + g, so their decisions use base's exact numbers."""
    st.snapshot(slots, valid)
    neg = torch.full_like(s_final, float("-inf"))
    logpi = torch.log_softmax(torch.where(keep, raw.float() / T, neg), dim=1)        # deployed pi on the support
    sc = s_final + g
    y_col = argmax_min_id(sc, idx)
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
    c = st.coupled[slots]
    fork = c & ~same & v
    stay = c & same & v
    st.lmu[slots] = st.lmu[slots] + torch.where(stay, lmu_y, torch.zeros_like(lmu_y))
    st.fork_gen[slots] = torch.where(fork, gen.unsqueeze(1).expand_as(fork), st.fork_gen[slots])
    st.fork_tok[slots] = torch.where(fork, idx.gather(1, tok_col), st.fork_tok[slots])
    st.lpi_at_fork[slots] = torch.where(fork, st.lpi[slots].unsqueeze(1).expand_as(fork), st.lpi_at_fork[slots])
    st.fork_lmu_tok[slots] = torch.where(fork, lmu_t, st.fork_lmu_tok[slots])
    st.fork_lpi_tok[slots] = torch.where(fork, lpi_t, st.fork_lpi_tok[slots])
    st.coupled[slots] = c & ~fork
    _own_update(st, slots, valid, lpi_y, None, None)
    return y_col


def own_step(st: CoupledState, slots, valid, idx, keep, raw, T, s_final, g, fallback_rows=None):
    """one step of a method's own run on the candidates (mode filter): sample, and add log pi / log mu at the sampled token"""
    st.snapshot(slots, valid)
    neg = torch.full_like(s_final, float("-inf"))
    logpi = torch.log_softmax(torch.where(keep, raw.float() / T, neg), dim=1)
    logmu = torch.log_softmax(s_final, dim=1)
    col = argmax_min_id(s_final + g, idx)
    _own_update(st, slots, valid, logpi.gather(1, col[:, None]).squeeze(1).double(), logmu.gather(1, col[:, None]).squeeze(1).double(),
                fallback_rows)
    return col


def _own_update(st, slots, valid, lpi, lmu, fb):
    z = torch.zeros_like(lpi)
    st.lpi[slots] = st.lpi[slots] + torch.where(valid, lpi, z)
    if lmu is not None:
        st.own_lmu[slots] = st.own_lmu[slots] + torch.where(valid, lmu, z)
    if fb is not None:
        st.nfb[slots] = st.nfb[slots] + (valid & fb).long()
    st.nsteps[slots] = st.nsteps[slots] + valid.long()
