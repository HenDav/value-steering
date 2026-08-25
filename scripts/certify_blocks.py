# SPDX-License-Identifier: Apache-2.0
"""Per-token block certifier: an EXACT 4096-dim certified upper bound on the decode width.

The design is exactly block-structured by token. With x_i = e_{a_i} (x) h_i (Kronecker, so that
<x_i, M> = e^T M h), we have x_i x_i^T = (e_{a_i} e_{a_i}^T) (x) (h_i h_i^T), hence

    V = lam I + sum_{a'} e_{a'} e_{a'}^T (x) S_{a'},     S_{a'} = sum_{i : a_i = a'} w_i h_i h_i^T

with one H x H block per DISTINCT TOKEN (21,282 of them in this cache), not one per row.

Two steps, both sound:

  (1) LOEWNER DROP. Every block is PSD, so keeping only the query token's block can only DECREASE V:
      V >= lam I + e_a e_a^T (x) S_a  =>  V^{-1} <= (...)^{-1}  =>  the width can only go UP.
      This is the certified direction. The concession is cross-token: rows committed to OTHER tokens
      constrain h-directions this bound then pretends are unconstrained. Measured, not assumed, by
      tests/test_block_certifier.py::test_block_bound_dominates_full_V.

  (2) INVARIANT SUBSPACE, exact -- no approximation, no direction. A := lam I + e_a e_a^T (x) S_a
      maps e_a (x) g to e_a (x) (lam g + ||e_a||^2 S_a g), so span(e_a) (x) R^H is A-invariant.
      Solving there and using <e_a (x) h, e_a (x) g> = ||e_a||^2 h^T g gives

          u(s,a)^2  <=  ||e_a||^2 * h^T ( lam I_H + ||e_a||^2 S_a )^{-1} h

      an H x H solve, never a d = H^2 one. A token with no rows has S_a = 0 and the bound collapses
      to ||e_a||^2 ||h||^2 / lam -- the trivial bound, which is the correct answer for a token the
      design never committed.

This REPLACES the global-sketch certified width, which at d = H^2 = 16.78M was vacuous by five
orders of magnitude (Nystrom r=16 gave u-bar ~ 1.9e4 against a trivial bound of 2.4e4, tightening
1.2% per doubling of r). The JL sketch survives only as an ESTIMATE and is a LOWER bound.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from certify_opt import Design                                          # noqa: E402


def token_stats(cache_dir, split, max_traj=None):
    """-> (counts [V], mass [V]) per token id. Reads only toks.i32 + the index, never the features:
    a_i and w_i = 1/L_i are both known without touching a single hidden state."""
    with open(os.path.join(cache_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    total = int(meta["total_rows"])
    with open(os.path.join(cache_dir, "index.jsonl"), encoding="utf-8") as f:
        index = [json.loads(l) for l in f]
    index = [r for r in index if r["split"] == split]
    if max_traj:
        index = index[:max_traj]
    toks = np.memmap(os.path.join(cache_dir, "toks.i32"), dtype=np.int32, mode="r", shape=(total,))
    V = 32768
    counts = np.zeros(V, dtype=np.int64)
    mass = np.zeros(V, dtype=np.float64)
    for r in index:
        off, ln = int(r["offset"]), int(r["length"])
        Li = ln - 1
        if Li <= 0:
            continue
        a = np.asarray(toks[off + 1: off + ln], dtype=np.int64)
        np.add.at(counts, a, 1)
        np.add.at(mass, a, 1.0 / Li)
    return counts, mass


class BlockStore:
    """S_a blocks with an LRU on GPU and a spill directory.

    Spill goes to NODE-LOCAL scratch, not NFS: 200 blocks x 67 MB = 13.4 GiB and the NFS home is
    capped at 60 GB. Blocks are disposable (one pass regenerates them), so they belong on scratch."""

    def __init__(self, H, device, budget, spill_dir):
        self.H, self.device, self.budget = H, device, budget
        self.spill = spill_dir
        os.makedirs(spill_dir, exist_ok=True)
        # NOTE ON BUDGET: S_a must be stored fp64 -- rounding it to fp32 reintroduces ~0.15 absolute
        # error on eigenvalues of ~1.5e6, which is >> lam = 1.6e-5 and breaks positive-definiteness.
        # So a block is 4096^2 x 8 B = 134 MiB and a 13 GiB budget holds ~100 blocks, not 200.
        self.lru = OrderedDict()          # tok -> (S, chol_or_None, lam_of_chol)
        self.hits = self.misses = self.spills = 0

    def _evict(self):
        while len(self.lru) > self.budget:
            tok, (S, _, _) = self.lru.popitem(last=False)
            torch.save(S.cpu(), os.path.join(self.spill, f"S_{tok}.pt"))
            self.spills += 1
            del S

    def put(self, tok, S):
        self.lru[tok] = (S, None, None)
        self.lru.move_to_end(tok)
        self._evict()

    def get(self, tok):
        if tok in self.lru:
            self.hits += 1
            self.lru.move_to_end(tok)
            return self.lru[tok]
        p = os.path.join(self.spill, f"S_{tok}.pt")
        if os.path.exists(p):
            self.misses += 1
            S = torch.load(p, map_location=self.device)
            self.lru[tok] = (S, None, None)
            self.lru.move_to_end(tok)
            self._evict()
            return self.lru[tok]
        return None

    def chol(self, tok, en2, lam):
        """Cached Cholesky of (lam I + ||e_a||^2 S_a), in FLOAT64.

        Not an optimisation -- a requirement. ||e_a||^2 S_a reaches eigenvalues ~1e7 while lam is
        1.6e-5, so A has condition ~1e12; in fp32 (eps ~1e-7) the factorisation sees a matrix that
        is not positive-definite and fails outright, which is what happened the first time this ran.
        fp64 (eps ~2e-16) has the headroom.

        There is deliberately NO jitter fallback. Adding eps*I to rescue a failed factorisation
        RAISES A, which LOWERS A^{-1}, which LOWERS the width -- i.e. it would silently turn a
        certificate into a non-certificate. A failure here must be loud."""
        got = self.get(tok)
        if got is None:
            return None
        S, L, lam0 = got
        if L is None or lam0 != lam:
            A = en2 * S.to(torch.float64) + lam * torch.eye(self.H, device=S.device,
                                                                dtype=torch.float64)
            L = torch.linalg.cholesky(A)
            self.lru[tok] = (S, L, lam)
        return self.lru[tok][1]


@torch.no_grad()
def build_S_a(D, tokens, device, N, store=None, H=None):
    """One streamed pass -> {tok: S_a}. Only the REQUESTED tokens are materialised.

    S_a = sum_{i: a_i = a} w_i h_i h_i^T with w_i = 1/L_i (the shipped loss's per-row weight with
    the global 1/N removed, so total design mass is #trajectories -- the ledger convention).
    Total GEMM work is sum_a n_a * H^2 <= n * H^2, i.e. one gradient pass, regardless of |tokens|."""
    H = H or D.H
    toks = torch.as_tensor(sorted(tokens), device=device)
    S = {int(t): torch.zeros((H, H), dtype=torch.float64, device=device) for t in toks}
    # FLOAT64, and TF32 explicitly off for the duration. S_a reaches eigenvalues ~1.5e6; a TF32 GEMM
    # carries ~1e-3 relative error, so the accumulated Gram is not PSD to within ~1e3 and the
    # Cholesky of (lam I + ||e_a||^2 S_a) fails outright at lam = 1.6e-5 -- which is exactly what
    # happened. fp32 is not enough either (eps 1.2e-7 x 1.5e6 = 0.2 >> lam). This is a correctness
    # requirement, not a precision preference: the certificate needs A to be genuinely PD.
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    for h, a, y, w, _ in D:
        hf = h.double()
        wt = (w * N).double()                                   # 1/L_i
        for t in toks:
            m = a == t
            if not bool(m.any()):
                continue
            hm = hf[m]
            S[int(t)] += (wt[m].unsqueeze(1) * hm).T @ hm
        del hf
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    if store is not None:
        for t, s in S.items():
            store.put(t, s)
    return S


def block_width(h, en2, L):
    """u^2 <= ||e_a||^2 * h^T (lam I + ||e_a||^2 S_a)^{-1} h  = ||e_a||^2 * || L^{-1} h ||^2.

    EXACT given the block (the invariant-subspace identity); the only inequality is the Loewner drop
    that produced S_a, and that one is UPWARD. Solve in the factor's dtype (fp64) for the same
    conditioning reason as the factorisation."""
    z = torch.linalg.solve_triangular(L, h.to(L.dtype).T.contiguous(), upper=False)   # [H, nq]
    return en2 * (z * z).sum(0)


def trivial_width(en2, h, lam):
    """S_a = 0 (token never committed by the design) -> the bound is exactly ||e_a||^2||h||^2/lam."""
    return en2 * (h * h).sum(-1) / lam


# Row-chunk for the [rows, V] state replay. 4096 x 32768 fp32 is ~0.5 GiB per tensor, and sort
# needs values + int64 indices, so peak stays a few GiB against the ~10 GiB free at this point in
# the job. Env-overridable because vocab size and free memory are both machine-dependent.
STATE_CHUNK = int(os.environ.get("VS_STATE_CHUNK", "4096"))


@torch.no_grad()
def sample_states(D, W, n_target, floor, top_p, device, oversample=3):
    """Stratified state sample + pi_collect replay.

    Strata: pi_max deciles x trajectory-position terciles (30 cells), filled from a uniform
    oversample. pi_collect is the EXACT collection law: absolute floor on the RAW base probs with
    the row guard, renormalise, then nucleus top_p."""
    hs, aas, pm, pos, sup_i, sup_p = [], [], [], [], [], []
    want = n_target * oversample
    got = 0
    for h, a, y, w, tr in D:
        if got >= want:
            break
        step = max(1, h.shape[0] // max(1, (want - got) // 8 + 1))
        idx = torch.arange(0, h.shape[0], step, device=h.device)
        # CHUNKED over rows. The [rows, V] softmax/sort is the peak allocation and `h` here is a
        # design CHUNK (~2.3e5 rows), not one trajectory: at V=32768 the sort alone asked for
        # 28.28 GiB and OOMed the full-scale run. Chunking is EXACT -- every row's pi_collect is a
        # function of that row alone, so slicing changes peak memory and nothing else. The per-chunk
        # K differs, which the existing cross-item padding below already handles.
        for c0 in range(0, idx.numel(), STATE_CHUNK):
            if got >= want:
                break
            cidx = idx[c0:c0 + STATE_CHUNK]
            hh, aa = h.index_select(0, cidx).float(), a.index_select(0, cidx)
            p = torch.softmax(hh @ W.T, dim=-1)
            below = p < floor
            below &= ~below.all(dim=1, keepdim=True)
            q = p.masked_fill(below, 0.0); q = q / q.sum(1, keepdim=True)
            srt, order = torch.sort(q, dim=-1, descending=True)
            keep = (torch.cumsum(srt, -1) - srt) < top_p
            q = torch.zeros_like(q).scatter_(1, order, srt * keep); q = q / q.sum(1, keepdim=True)
            K = int((q > 0).sum(1).max())
            pk, ak = torch.topk(q, K, dim=-1)
            hs.append(hh.half().cpu()); aas.append(aa.cpu())
            pm.append(p.max(dim=-1).values.cpu())
            # position within the trajectory, as a fraction
            pos.append((cidx.float() / max(1, h.shape[0])).cpu())
            sup_i.append(ak.cpu()); sup_p.append(pk.cpu())
            got += cidx.numel()
            del p, q, srt, order, keep, hh, aa, pk, ak
    K = max(x.shape[1] for x in sup_i)
    pad = lambda x, v: torch.nn.functional.pad(x, (0, K - x.shape[1]), value=v)
    hs = torch.cat(hs); aas = torch.cat(aas); pm = torch.cat(pm); pos = torch.cat(pos)
    sup_i = torch.cat([pad(x, 0) for x in sup_i]); sup_p = torch.cat([pad(x, 0.0) for x in sup_p])
    # stratify: pi_max decile x position tercile
    dec = torch.clamp((pm * 10).long(), 0, 9)
    ter = torch.clamp((pos * 3).long(), 0, 2)
    cell = dec * 3 + ter
    per = max(1, n_target // 30)
    sel = []
    for c in range(30):
        ix = (cell == c).nonzero().squeeze(1)
        if ix.numel():
            sel.append(ix[torch.randperm(ix.numel())[:per]])
    sel = torch.cat(sel)
    counts = torch.bincount(cell[sel], minlength=30).tolist()
    return (hs[sel], aas[sel], sup_i[sel], sup_p[sel], pm[sel], cell[sel], counts)


@torch.no_grad()
def certify_map(hs, sup_i, sup_p, store, en, lam, device, chunk=4096):
    """Certified per-state u-bar under pi_collect, token by token.

    DIRECTION: every entry is an UPPER bound. Tokens with a materialised block use the exact
    invariant-subspace formula on the dropped-block V (drop is upward); tokens WITHOUT a block get
    the trivial ||e_a||^2||h||^2/lam, which is the correct bound for a token whose rows were never
    accumulated -- it is not a fallback, it is the S_a = 0 case."""
    n, K = sup_i.shape
    u2 = torch.zeros((n, K), dtype=torch.float64)
    covered = torch.zeros((n, K), dtype=torch.bool)
    toks = torch.unique(sup_i[sup_p > 0])
    for t in toks.tolist():
        m = (sup_i == t) & (sup_p > 0)
        if not bool(m.any()):
            continue
        rows = m.any(dim=1).nonzero().squeeze(1)
        en2 = float(en[t])
        L = store.chol(t, en2, lam)
        for s0 in range(0, rows.numel(), chunk):
            r = rows[s0:s0 + chunk]
            hq = hs[r].to(device).float()
            v = (block_width(hq, en2, L) if L is not None
                 else trivial_width(en2, hq.double(), lam))
            mm = m[r]
            cols = mm.float().argmax(dim=1)
            u2[r, cols] = v.cpu().double()
            covered[r, cols] = L is not None
    ub = (sup_p.double() * u2).sum(1)
    return ub, u2, covered, toks.numel()


@torch.no_grad()
def delta_in_span(M0, M1, store, en, W, tokens, counts, mass, trace_frac=0.99):
    """Decompose dM = M1 - M0 per token into the IDENTIFIED and UNIDENTIFIED parts of its effect on
    that token's score: dz(s,a) = e_a^T dM h, so the vector that matters is v_a = dM^T e_a in R^H,
    split against range(S_a).

    P_par^(a) projects onto the top-k eigenvectors of S_a with k the smallest count covering
    `trace_frac` of trace(S_a). The identified component ||P_par v_a|| is the part of the
    optimization slack the design can actually see; ||P_perp v_a|| lands where the score functional
    is unidentified, where the error term is ||e_a|| ||h_perp|| ||M_*|| and lambda-independent.

    DIRECTION OF BOUND AT THE THRESHOLD, and it cuts both ways: shrinking range(S_a) (smaller
    trace_frac) SHRINKS ||P_par v_a||, making the identified slack look smaller, and GROWS
    ||P_perp v_a||, making the unidentified term larger. So a small k is conservative for B's
    beta*u_par term and anti-conservative for nothing -- the mass it removes reappears in the
    omega term, which is the term that certifies the unidentified direction. Both are printed at
    several trace_frac so the choice is visible rather than buried."""
    dM = (M1 - M0)
    out = []
    for t in tokens:
        L = store.chol(int(t), 1.0, 0.0) if False else None
        got = store.get(int(t))
        if got is None:
            continue
        S = got[0].to(torch.float64)
        ev, U = torch.linalg.eigh(S)
        ev = ev.flip(0).clamp_min(0.0)
        U = U.flip(1)
        tot = float(ev.sum())
        if tot <= 0:
            continue
        c = torch.cumsum(ev, 0) / tot
        k = int((c < trace_frac).sum()) + 1
        v = (dM.T.double() @ W[int(t)].double())            # dM^T e_a  in R^H
        par = U[:, :k].T @ v
        npar, nv = float(par.norm()), float(v.norm())
        out.append({"tok": int(t), "k": k, "rows": int(counts[t]), "mass": float(mass[t]),
                    "v_norm": nv, "in_span": npar,
                    "off_span": float((nv ** 2 - npar ** 2) ** 0.5) if nv >= npar else 0.0,
                    "frac_in_span": (npar / nv) if nv > 0 else float("nan")})
    return out


@torch.no_grad()
def energy_profile(M, store, W, tokens, counts, mass, nbins=40):
    """Where does the shipped function live, spectrum-resolved? For each token with a block:

        E_a(j) = ( v_j^(a) . (M^T e_a) )^2        v_j = j-th eigenvector of S_a, descending nu

    i.e. how much of the score functional's energy sits on each eigen-direction of the design. Paired
    with the CERTIFIED-WIDTH contribution of the same direction, which for the block certifier is
    ||e_a||^2 / (lam + ||e_a||^2 nu_j) -- large where nu_j is small, i.e. exactly where the design
    constrains least.

    The two curves answer c1-c3 before any training: if energy concentrates on high-nu directions,
    projecting away the rest (c1) costs little and c2/c3 are worth training; if energy is spread or
    sits on the low-nu tail, the function lives where the design cannot see it and projection will
    collapse AUC.

    Mass-weighted across tokens by the design mass sum_i w_i of each token, so a token the decoder
    almost never emits does not dominate the profile.

    DIRECTION: no bound here -- both curves are exact given the block. The only approximation is the
    Loewner drop that produced S_a, which is upward for the width and irrelevant for the energy."""
    H = M.shape[0]
    dev = M.device
    e_acc = torch.zeros(nbins, dtype=torch.float64, device=dev)
    w_acc = torch.zeros(nbins, dtype=torch.float64, device=dev)
    tot_mass = 0.0
    per_tok = []
    for t in tokens:
        got = store.get(int(t))
        if got is None:
            continue
        S = got[0].to(torch.float64)
        ev, U = torch.linalg.eigh(S)
        ev = ev.flip(0).clamp_min(0.0)
        U = U.flip(1)
        e_a = W[int(t)].double()
        en2 = float((e_a * e_a).sum())
        c = (U.T @ (M.T.double() @ e_a)) ** 2                      # E_a(j)
        wid = en2 / (1.5864e-5 + en2 * ev)                         # certified width contribution
        m = float(mass[t]); tot_mass += m
        idx = (torch.arange(H, dtype=torch.float64, device=dev) / max(1, H - 1))
        b = torch.clamp((idx * nbins).long(), 0, nbins - 1)
        e_acc.index_add_(0, b, c * m)
        w_acc.index_add_(0, b, wid * m)
        cc = torch.cumsum(c, 0) / c.sum().clamp_min(1e-300)
        ww = torch.cumsum(wid, 0) / wid.sum().clamp_min(1e-300)
        # rank at which the function has 50/90/99% of its energy, as a FRACTION of H
        r = [float((cc < f).sum()) / H for f in (0.5, 0.9, 0.99)]
        per_tok.append({"tok": int(t), "rows": int(counts[t]), "mass": m,
                        "energy_rank_frac": r,
                        "width_share_at_energy90": float(ww[min(H - 1, int(r[1] * H))]),
                        "nu_at_energy90": float(ev[min(H - 1, int(r[1] * H))]),
                        "nu_max": float(ev[0]), "nu_min": float(ev[-1])})
    e_acc /= max(tot_mass, 1e-300); w_acc /= max(tot_mass, 1e-300)
    ce = torch.cumsum(e_acc, 0) / e_acc.sum().clamp_min(1e-300)
    cw = torch.cumsum(w_acc, 0) / w_acc.sum().clamp_min(1e-300)
    return {"n_tokens": len(per_tok), "nbins": nbins,
            "cum_energy": ce.cpu().tolist(), "cum_width": cw.cpu().tolist(),
            "per_token": per_tok[:40]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--top-tokens", type=int, default=200)
    ap.add_argument("--block-rows", type=int, default=131072)
    ap.add_argument("--max-traj", type=int, default=None)
    ap.add_argument("--lam", type=float, default=1.5864e-5)
    ap.add_argument("--spill-dir", required=True,
                    help="node-local scratch for S_a spill (~134 MiB/block, fp64); NOT a shared "
                         "filesystem -- blocks are disposable and one pass regenerates them")
    ap.add_argument("--head0", default="",
                    help="reference head for the dM decomposition (the unpolished one)")
    ap.add_argument("--delta-head", default="", help="polished head; prints the per-token in-span "
                                                     "decomposition of dM that replaces eps_opt")
    ap.add_argument("--trace-frac", default="0.9,0.99,0.999")
    ap.add_argument("--energy-profile", action="store_true",
                    help="4a: spectrum-resolved energy of the shipped M vs certified-width share")
    ap.add_argument("--map-states", type=int, default=0,
                    help="item 9: stratified certified u-bar map over this many states (0 = skip)")
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--top-p", type=float, default=0.9)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    counts, mass = token_stats(args.cache_dir, args.split, args.max_traj)
    counts_tok = counts
    nz = int((counts > 0).sum())
    order = np.argsort(-counts)
    top = order[:args.top_tokens]
    cov_rows = counts[top].sum() / max(counts.sum(), 1)
    cov_mass = mass[top].sum() / max(mass.sum(), 1e-30)
    print(f"[tokens] {nz} distinct; top-{args.top_tokens} cover {100*cov_rows:.2f}% of rows, "
          f"{100*cov_mass:.2f}% of design mass ({time.time()-t0:.0f}s, no feature reads)", flush=True)
    print(f"[tokens] row counts: max={counts.max()} median(nonzero)="
          f"{int(np.median(counts[counts>0]))} min(nonzero)={int(counts[counts>0].min())}", flush=True)
    rep = {"split": args.split, "distinct_tokens": nz, "lam": args.lam,
           "top_tokens": int(args.top_tokens), "cov_rows": float(cov_rows),
           "cov_mass": float(cov_mass),
           "counts_top": {int(t): int(counts[t]) for t in top[:20]},
           "mass_top": {int(t): float(mass[t]) for t in top[:20]}}

    D = Design(args.cache_dir, args.split, dev, args.max_traj, args.block_rows, resident=False)
    W = torch.load(os.path.join(args.cache_dir, "unembed.pt"), map_location=dev).float()
    store = BlockStore(D.H, dev, args.top_tokens, args.spill_dir)
    t0 = time.time()
    S = build_S_a(D, [int(t) for t in top], dev, D.n_traj, store=store)
    print(f"[blocks] built {len(S)} S_a blocks in one pass ({time.time()-t0:.0f}s); "
          f"spills={store.spills}", flush=True)
    en = (W * W).sum(-1)
    tr = []
    for t in top[:20]:
        Lm = store.chol(int(t), float(en[int(t)]), args.lam)
        ev = torch.linalg.eigvalsh(S[int(t)])
        tr.append({"tok": int(t), "rows": int(counts[t]), "mass": float(mass[t]),
                   "e_norm2": float(en[int(t)]),
                   "S_eig_max": float(ev[-1]), "S_eig_min": float(ev[0]),
                   "S_psd_ok": bool(float(ev[0]) >= 0.0),
                   "S_trace": float(torch.diagonal(S[int(t)]).sum()),
                   "S_rank_eff": float((ev.clamp_min(0).sum() ** 2 / (ev.clamp_min(0) ** 2).sum()))})
        print(f"  tok {int(t):6d} rows={int(counts[t]):8d} mass={float(mass[t]):9.2f} "
              f"eig(S) [{float(ev[0]):.3e}, {float(ev[-1]):.3e}] eff_rank={tr[-1]['S_rank_eff']:.1f}",
              flush=True)
    rep["blocks"] = tr
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, default=float)

    if args.energy_profile:
        ep = energy_profile(torch.load(args.head0, map_location=dev)["0.weight"].float(),
                            store, W, [int(t) for t in top], counts, mass)
        rep["energy_profile"] = ep
        pt = ep["per_token"]
        import statistics as stx
        for i, f in enumerate((0.5, 0.9, 0.99)):
            v = sorted(r["energy_rank_frac"][i] for r in pt)
            print(f"[energy] {int(100*f)}% of the function's energy sits within the top "
                  f"{100*v[len(v)//2]:.2f}% of eigen-directions (median over tokens; "
                  f"[{100*v[0]:.2f}%, {100*v[-1]:.2f}%])", flush=True)
        ws = sorted(r["width_share_at_energy90"] for r in pt)
        print(f"[energy] at the 90%-energy rank, the certified WIDTH accumulated so far is "
              f"{100*ws[len(ws)//2]:.3f}% of the token's total (median) -- small means the function "
              f"lives where the design is TIGHT", flush=True)
        nu = sorted(r["nu_at_energy90"] for r in pt)
        print(f"[energy] eigenvalue at the 90%-energy rank: med={nu[len(nu)//2]:.4e} "
              f"(nu_max med={sorted(r['nu_max'] for r in pt)[len(pt)//2]:.4e})", flush=True)
        ce, cw = ep["cum_energy"], ep["cum_width"]
        print("  bin(frac of H)  cum energy  cum certified width", flush=True)
        for j in (0, 1, 3, 7, 15, 23, 31, 39):
            print(f"    {100*(j+1)/len(ce):6.1f}%      {ce[j]:.4f}      {cw[j]:.4f}", flush=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, default=float)

    if args.delta_head:
        M0 = torch.load(args.head0, map_location=dev)["0.weight"].float()
        M1 = torch.load(args.delta_head, map_location=dev)["0.weight"].float()
        print(f"\n[dM] ||M1-M0||_F = {(M1-M0).norm():.6f}  ({100*float((M1-M0).norm()/M0.norm()):.3f}%"
              f" of ||M0||)", flush=True)
        rep["delta_in_span"] = {}
        for tf in [float(x) for x in args.trace_frac.split(",")]:
            rows = delta_in_span(M0, M1, store, en, W, [int(t) for t in top], counts, mass, tf)
            if not rows:
                continue
            import statistics as st
            fr = sorted(r["frac_in_span"] for r in rows)
            ins = sorted(r["in_span"] for r in rows)
            ks = sorted(r["k"] for r in rows)
            q = lambda v, f: v[min(len(v) - 1, int(f * (len(v) - 1)))]
            rep["delta_in_span"][f"{tf}"] = {"n_tokens": len(rows), "rows": rows[:40],
                                             "k": {"med": q(ks, .5), "min": ks[0], "max": ks[-1]},
                                             "frac_in_span": {"med": q(fr, .5), "min": fr[0],
                                                              "max": fr[-1]},
                                             "in_span_norm": {"med": q(ins, .5), "max": ins[-1]}}
            print(f"  trace_frac={tf}: k med={q(ks,.5)} [{ks[0]},{ks[-1]}]   "
                  f"||P_par dM^T e_a|| med={q(ins,.5):.4e} max={ins[-1]:.4e}   "
                  f"frac in span med={q(fr,.5):.4f} [{fr[0]:.4f},{fr[-1]:.4f}]  "
                  f"({len(rows)} tokens)", flush=True)
        print("  direction: smaller trace_frac shrinks the identified term and grows the "
              "unidentified one; the mass does not vanish, it moves into B's omega term.", flush=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, default=float)

    if args.map_states:
        t0 = time.time()
        hs, aas, sup_i, sup_p, pmax, cell, counts = sample_states(
            D, W, args.map_states, args.floor, args.top_p, dev)
        print(f"\n[map] {hs.shape[0]} states, 30 strata (pi_max decile x position tercile), "
              f"counts min/med/max = {min(counts)}/{sorted(counts)[15]}/{max(counts)} "
              f"({time.time()-t0:.0f}s)", flush=True)
        # token demand of the sampled supports, so blocks are built for what is actually queried
        demand = torch.bincount(sup_i[sup_p > 0].flatten(), minlength=32768)
        need = torch.argsort(-demand)[: args.top_tokens]
        cov = float(demand[need].sum()) / float(demand.sum())
        print(f"[map] support demands {int((demand > 0).sum())} distinct tokens; "
              f"top-{args.top_tokens} cover {100*cov:.2f}% of (state,token) pairs", flush=True)
        if set(need[demand[need] > 0].tolist()) - set(int(x) for x in top):
            t0 = time.time()
            build_S_a(D, [int(t) for t in need if demand[t] > 0], dev, D.n_traj, store=store)
            print(f"[map] rebuilt blocks for the demanded tokens ({time.time()-t0:.0f}s)", flush=True)
        t0 = time.time()
        ub, u2, covered, ntok = certify_map(hs, sup_i, sup_p, store, en, args.lam, dev)
        u = ub.clamp_min(0).sqrt()
        triv = (en.cpu()[sup_i].double() * (hs.double() ** 2).sum(1, keepdim=True) / args.lam)
        frac_block = float(covered[sup_p > 0].double().mean())
        # PER-STATE COVERAGE AND LEAKAGE (reporting only -- no numerics touched; `covered`, `u2` and
        # the bound are exactly as computed above). BASELINES_SPEC G2 slices generalization
        # degradation by COVERAGE QUARTILE, and that is only a test if coverage actually varies: the
        # aggregate mean above cannot say whether it does. Per state:
        #     coverage = |support tokens with a materialised block| / |support|
        #     leakage  = 1 - coverage   (those fall back to the trivial ||e_a||^2||h||^2 / lam)
        # plus the pi_collect-mass-weighted version, since one uncovered token carrying most of the
        # step's mass is a different situation from one carrying almost none.
        #
        # DIRECTION, and it is what makes this decisive: G2 slices on a PER-PROMPT MEDIAN over
        # steps, and a median over steps is strictly less dispersed than the per-step values it
        # summarises. So the spread reported here is an UPPER BOUND on the spread G2 would have to
        # slice on -- if the IQR is already degenerate at state level, it is degenerate per prompt
        # too, and G2's pre-registered prediction is untestable rather than false.
        _supp = sup_p > 0
        _nsup = _supp.sum(1).clamp_min(1).double()
        _cov_state = (covered & _supp).sum(1).double() / _nsup
        _mass = (sup_p.double() * _supp).sum(1).clamp_min(1e-12)
        _cov_mass = (sup_p.double() * (covered & _supp)).sum(1) / _mass
        _q = lambda t, a: float(torch.quantile(t, a))
        _iqr = _q(_cov_state, 0.75) - _q(_cov_state, 0.25)
        rep_cov = {
            "per_state_coverage": {"min": float(_cov_state.min()), "q25": _q(_cov_state, 0.25),
                                   "median": _q(_cov_state, 0.5), "q75": _q(_cov_state, 0.75),
                                   "max": float(_cov_state.max()), "mean": float(_cov_state.mean()),
                                   "iqr": _iqr},
            "per_state_leakage_median": 1.0 - _q(_cov_state, 0.5),
            "per_state_coverage_mass_weighted": {"q25": _q(_cov_mass, 0.25),
                                                 "median": _q(_cov_mass, 0.5),
                                                 "q75": _q(_cov_mass, 0.75)},
            "frac_states_fully_covered": float((_cov_state >= 1.0).double().mean()),
            "support_size": {"mean": float(_supp.sum(1).double().mean()),
                             "median": float(torch.quantile(_supp.sum(1).double(), 0.5))},
            "g2_sliceable": bool(_iqr >= 0.05),
            "g2_note": ("IQR is an UPPER bound on the per-prompt spread G2 slices on (a median over "
                        "steps is less dispersed than the steps). IQR < 0.05 => G2's coverage-"
                        "quartile prediction is UNTESTABLE on this design, not false."),
        }
        gain = (u2[sup_p > 0] / triv[sup_p > 0]).double()
        qs = lambda t: [float(torch.quantile(t.double(), q)) for q in (0.5, 0.9, 0.99)]
        rep["map"] = {"n_states": int(u.numel()), "lam": args.lam, "strata_counts": counts,
                      "tokens_queried": int(ntok), "frac_pairs_with_block": frac_block,
                      "ubar_certified": {"med": qs(u)[0], "q90": qs(u)[1], "q99": qs(u)[2],
                                         "max": float(u.max())},
                      "block_gain_vs_trivial": {"med": qs(gain)[0], "q90": qs(gain)[1],
                                                "min": float(gain.min())},
                      "direction": "UPPER bound throughout (PSD block drop + exact invariant "
                                   "subspace); the trivial entries are the exact S_a = 0 case",
                      **rep_cov}
        print(f"[map] certified u-bar: med={qs(u)[0]:.4e} q90={qs(u)[1]:.4e} q99={qs(u)[2]:.4e} "
              f"max={float(u.max()):.4e}   ({time.time()-t0:.0f}s)", flush=True)
        print(f"[map] pairs with a materialised block: {100*frac_block:.2f}%", flush=True)
        _c = rep_cov["per_state_coverage"]
        print(f"[map] per-state coverage: min={_c['min']:.4f} q25={_c['q25']:.4f} "
              f"med={_c['median']:.4f} q75={_c['q75']:.4f} max={_c['max']:.4f}  IQR={_c['iqr']:.4f}",
              flush=True)
        print(f"[map] states fully covered: {100*rep_cov['frac_states_fully_covered']:.2f}%   "
              f"support size mean={rep_cov['support_size']['mean']:.2f}", flush=True)
        print(f"[map] G2 SLICEABLE (coverage IQR >= 0.05): "
              f"{'YES' if rep_cov['g2_sliceable'] else 'NO -- prediction is UNTESTABLE, not false'}"
              f"   [IQR is an UPPER bound on the per-prompt spread]", flush=True)
        print(f"[map] block gain u2_block/u2_trivial: med={qs(gain)[0]:.4e} q90={qs(gain)[1]:.4e} "
              f"min={float(gain.min()):.4e}   (1.0 = the block bought NOTHING)", flush=True)
        print(f"[map] ACCEPTANCE certified median <= 1: "
              f"{'PASS' if qs(u)[0] <= 1.0 else 'FAIL'} ({qs(u)[0]:.4e})", flush=True)
        flat = (u2 * (sup_p > 0)).flatten()
        worst = torch.argsort(-flat)[:20]
        rep["map"]["worst_pairs"] = []
        print("  worst (state, token) pairs:  tok   rows      mass    u^2          "
              "u2/u2_trivial", flush=True)
        for w_ in worst.tolist():
            si, ki = w_ // sup_i.shape[1], w_ % sup_i.shape[1]
            t_ = int(sup_i[si, ki])
            row = {"state": int(si), "tok": t_, "rows": int(counts_tok[t_]),
                   "mass": float(mass[t_]), "u2": float(u2[si, ki]),
                   "gain": float(u2[si, ki] / triv[si, ki]), "pi": float(sup_p[si, ki])}
            rep["map"]["worst_pairs"].append(row)
            print(f"    {t_:6d} {int(counts_tok[t_]):8d} {float(mass[t_]):9.2f} "
                  f"{float(u2[si, ki]):.4e}  {row['gain']:.4e}", flush=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, default=float)
    print(f"[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
