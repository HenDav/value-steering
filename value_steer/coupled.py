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
FIELDS = ("coupled", "fork_gen", "fork_tok", "lmu", "lpi_at_fork", "fork_lmu_tok", "fork_lpi_tok", "lpi", "own_lmu", "nfb", "nsteps",
          "chk", "cd_d", "cd_L", "ar_d", "ar_L", "rp_d", "rp_L", "rp_z", "redo", "rp_redo")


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
        self.strict_support = True; self.last_support_violations = 0             # diagnostics may set strict_support False to read the count
        self.samp_bad = torch.zeros((), dtype=torch.long, device=device)     # sampled tokens outside the support they were drawn from: always 0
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
        self.chk = g(o.get("chk"), (n,), 0, torch.long)                       # running hash of base's final logits at its candidates (replay check)
        B, W = max(self.B, 1), max(self.W, 1)
        self.cd_d = g(o.get("cd_d"), (n, B), 0.0, torch.float64)              # Delta = sum log mu_beta(y) - log pi(y) along base's tokens
        self.cd_L = g(o.get("cd_L"), (n, B), 0.0, torch.float64)              # sum log Lambda_t, Lambda_t = max(1, max_supp mu/pi)
        self.ar_d = g(o.get("ar_d"), (n, W), 0.0, torch.float64)              # the same for ARGS (-inf once base leaves the greedy path)
        self.ar_L = g(o.get("ar_L"), (n, W), 0.0, torch.float64)              # (+inf when ARGS picks a token outside pi's support)
        S = max(self.S, 1)
        self.rp_d = g(o.get("rp_d"), (n, S), 0.0, torch.float64)              # replay: sum log mu_s(y) - log pi(y) (-inf after a genuine zero)
        self.rp_L = g(o.get("rp_L"), (n, S), 0.0, torch.float64)              # replay: sum log Lambda_t over pi's support
        self.rp_z = g(o.get("rp_z"), (n, S), 0, torch.long)                   # replay: base tokens outside mu_s's support (genuine zeros)
        self.redo = g(o.get("redo"), (n,), 0, torch.long)                     # own steps whose nucleus the candidate set could not decide
        self.rp_redo = g(o.get("rp_redo"), (n, S), 0, torch.long)             # the same for each replay setting's law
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
             "steps": int(c[prefix + "nsteps"][s]), "chk": int(c[prefix + "chk"][s]), "redo_steps": int(c[prefix + "redo"][s])}
        if self.B:
            r["cd"] = [{"d": float(c[prefix + "cd_d"][s, b]), "L": float(c[prefix + "cd_L"][s, b])} for b in range(self.B)]
        if self.S:
            r["replay"] = [{"d": float(c[prefix + "rp_d"][s, j]), "L": float(c[prefix + "rp_L"][s, j]), "zeros": int(c[prefix + "rp_z"][s, j]),
                            "redo_steps": int(c[prefix + "rp_redo"][s, j])} for j in range(self.S)]
        if self.W:
            r["args"] = [{"d": float(c[prefix + "ar_d"][s, w]), "L": float(c[prefix + "ar_L"][s, w])} for w in range(self.W)]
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
        sb = int(self.samp_bad); self.samp_bad.zero_()
        if sb:
            raise RuntimeError(f"coupled sampler: {sb} sampled tokens lay outside the support they were drawn from (the sampler is wrong)")
        bad = int(self.rp_bad); self.rp_bad.zero_()
        if bad and self.strict_support:
            raise RuntimeError(f"replay: {bad} rows had base's own token outside base's support rebuilt in the same step (warp mismatch)")
        self.last_support_violations = bad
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


def _checksum(s_final, idx, keep):
    """order-independent integer hash of a row's final logits at its support (bit patterns x token-id weights, int64 wraparound)"""
    bits = s_final.float().contiguous().view(torch.int32).long() & M32
    w = ((idx * 0x9E3779B1) & M32) | 1
    return torch.where(keep, bits * w, torch.zeros_like(bits)).sum(dim=1)


def _reweight_stats(st, slots, valid, idx, keep, zc_all, raw, T, logpi, y_col, piT_full):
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
        _reweight_stats(st, slots, valid, idx, keep, zc_all, raw, T, logpi, y_col, piT_full)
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


DIAG = {"rows": 0, "set_diff": 0, "keep_diff": 0, "viol": 0, "viol_set_diff": 0, "viol_keep_diff": 0, "viol_redo": 0, "logit_diff_rows": 0}


def replay_diag(idx, keep, raw, pi, y_col, redo, raw_reb):
    """DIAGNOSTIC ONLY (syncs): compare the trunk's candidate law with its rebuild from the same hidden rows"""
    pidx, plogp, _ = pi
    a = torch.sort(torch.where(keep, idx, -1), 1).values; b = torch.sort(torch.where(torch.isfinite(plogp), pidx, -1), 1).values
    sd = (torch.sort(idx, 1).values != torch.sort(pidx, 1).values).any(1); kd = (a != b).any(1)
    y_tok = idx.gather(1, y_col[:, None]); viol = ~((pidx == y_tok) & torch.isfinite(plogp)).any(1)
    DIAG["rows"] += int(idx.shape[0]); DIAG["set_diff"] += int(sd.sum()); DIAG["keep_diff"] += int(kd.sum()); DIAG["viol"] += int(viol.sum())
    DIAG["viol_set_diff"] += int((viol & sd).sum()); DIAG["viol_keep_diff"] += int((viol & kd).sum()); DIAG["viol_redo"] += int((viol & redo).sum())
    DIAG["logit_diff_rows"] += int((raw_reb != raw).any(1).sum())
    for r in torch.nonzero(viol).flatten().tolist()[:6]:
        DIAG.setdefault("viol_rows", []).append({"n_keep": int(keep[r].sum()), "nan_raw": int(torch.isnan(raw[r].float()).sum()),
            "inf_raw": int(torch.isinf(raw[r].float()).sum()), "y_col": int(y_col[r]), "y_in_keep": bool(keep[r, int(y_col[r])]),
            "raw_y": float(raw[r, int(y_col[r])].float()), "raw_max": float(raw[r].float().max()), "redo": bool(redo[r])})


def replay_step(st: CoupledState, slots, valid, idx, y_col, pi, mus, V):
    """one replay step. Base's row is bit-identical to its recorded pass (checksums), and each setting ran its own forward on the same
    prefix in the same step. pi and every mu are (cand idx [R,M], logp [R,M] (-inf off the support), redo [R]) from ONE function, the
    candidate path the trunk samples base from. Accumulates Delta = log mu(y) - log pi(y), log Lambda over pi's support, genuine zeros
    (base's token outside mu's support), and rows whose nucleus the candidates could not decide."""
    pidx, plogp, _ = pi
    y_tok = idx.gather(1, y_col[:, None])                                               # [R,1] base's sampled token id
    hit = pidx == y_tok
    lpy = torch.where(hit, plogp, torch.full_like(plogp, float("-inf"))).max(dim=1).values.double()
    st.rp_bad += (valid & torch.isinf(lpy)).sum()                                      # must stay 0: base's token is in its own support
    supp = torch.isfinite(plogp)
    for j, (midx, mlogp, mredo) in enumerate(mus):
        full = torch.full((midx.shape[0], V), float("-inf"), dtype=mlogp.dtype, device=mlogp.device).scatter_(1, midx, mlogp)
        lmy = full.gather(1, y_tok).squeeze(1).double()
        zero = torch.isinf(lmy)
        d = lmy - lpy                                                                    # -inf at a genuine zero, and it stays -inf
        L = torch.where(supp, full.gather(1, pidx) - plogp, torch.full_like(plogp, float("-inf"))).max(dim=1).values.clamp(min=0.0).double()
        st.rp_d[slots, j] = st.rp_d[slots, j] + torch.where(valid, d, torch.zeros_like(d))
        st.rp_L[slots, j] = st.rp_L[slots, j] + torch.where(valid, L, torch.zeros_like(L))
        st.rp_z[slots, j] = st.rp_z[slots, j] + (valid & zero).long()
        st.rp_redo[slots, j] = st.rp_redo[slots, j] + (valid & mredo).long()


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
        st.nfb[slots] = st.nfb[slots] + (valid & fb).long()
    st.nsteps[slots] = st.nsteps[slots] + valid.long()
