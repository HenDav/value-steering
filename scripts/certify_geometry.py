# SPDX-License-Identifier: Apache-2.0
"""Design geometry for the full-rank bilinear Q head: the elliptical fixed-point test, a sketched
C_traj, and the u-bar(s) map under the collection law.

Three things the a-posteriori optimization certificate (scripts/certify_opt.py) does not answer.

(A) ELLIPTICAL FIXED POINT -- is the shipped head the minimiser of BCE + (1/2)||w||_Lambda^2?
    AdamW's update is  w <- w - lr*( mhat/(sqrt(vhat)+eps) + wd*w ), so a stationary point satisfies
    mhat = -wd*(sqrt(vhat)+eps) * w coordinate-wise, i.e. grad BCE = -Lambda w with the DIAGONAL,
    POSITIVE Lambda = wd*diag(sqrt(vhat)+eps). That is a strong, parameter-free prediction:

        sign(grad BCE_k) = -sign(M_k)  for EVERY coordinate k.

    save_probe_checkpoint writes only head.net.state_dict(), so vhat is not recoverable from the
    shipped artifact and Lambda cannot be read off. But the sign test needs no optimizer state, and
    it is decisive: at ~100% agreement the elliptical route is worth a retrain that saves vhat; near
    50% it is dead whatever vhat was.

    The test must be the sign one, NOT a fit: the best diagonal Lambda_k = max(0, -g_k/M_k) zeroes
    the residual on every sign-agreeing coordinate by construction -- d free parameters against d
    equations. A FITTED Lambda certifies nothing; only a Lambda read from the optimizer does. Both
    are computed here so the gap between them is visible rather than argued.

(B) C_traj = ||Vtil^{1/2} V^{-1} Vtil^{1/2}||, with V = Lambda + sum_j w_j x_j x_j^T over rows and
    Vtil = Lambda + sum_i sum_e X_{i,e} X_{i,e}^T over trajectory PREFIX sums X_{i,e} = sum_{t<=e}
    w_{i,t} x_{i,t}. The 1/L_i weighting caps ||X|| at single-row scale, but that bounds the noise
    COEFFICIENTS, not the accumulated matrices: in the coherent limit (all rows of a trajectory
    equal) V gets 1*xx^T while Vtil gets sum_t (t/L)^2 xx^T ~= (L/3) xx^T. Adjacent decode hidden
    states are strongly correlated, so the coherent limit is the relevant one and C_traj ~ L/3 ~ 72
    is the number to beat, not 1.

    d = H^2 = 16.78M, so V is 2.8e14 entries and is never formed. The design is exactly Kronecker --
    x = e_a h^T -- so the natural sketch is too: z = vec( (A e_a)(B h)^T ) with A, B in R^{r x H}.
    That keeps the bilinear structure and costs one pass. Because a sketch maximises the Rayleigh
    quotient over the SKETCH IMAGE rather than all of R^d, the result is a LOWER BOUND on C_traj.

(C) u-bar(s)^2 = E_{a ~ pi_collect}[ x^T V^{-1} x ], evaluated under the law the data was actually
    collected from, which decode_extract makes printable: an ABSOLUTE base-probability restriction
    (pi_base(a) >= floor, row-guarded) followed by nucleus top-p -- not the relative min-p the
    literature discusses.

    DIRECTION, and it is the opposite of the intuitive one. A JL sketch does not merely remove PSD
    mass from the design; it projects the QUERY too. By the variational form
    u^2 = max_th [2 th^T x - th^T V th], sketching restricts that maximisation to range(S^T), and
    restricting a max LOWERS it. Measured: the JL width was BELOW the true width on 100% of queries
    (median ratio 0.16-0.23), so a JL u-bar is a LOWER bound and is NOT a valid certificate.

    The construction that is Loewner-dominated is Nystrom: Gt = C W^+ C^T with C = G S, W = S^T G S
    equals G^{1/2} P G^{1/2} for the orthogonal projection P onto range(G^{1/2} S), and P <= I gives
    Gt <= G, hence (lam I + Gt)^{-1} >= (lam I + G)^{-1} and a certified UPPER bound on u^2.
    Measured: above the true width on 100% of queries, tightening monotonically in r. Both are
    computed and printed; only the Nystrom one may be quoted as a certificate.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from certify_opt import Design, loss_and_grad                    # noqa: E402


def elliptical(g, M, wd=1e-2, eps=1e-8):
    """AdamW stationarity is grad BCE = -Lambda M with Lambda = wd*diag(sqrt(vhat)+eps) > 0.
    Report the sign agreement it predicts, and -- separately -- the residual a FITTED Lambda leaves,
    so the degeneracy of fitting is on the record next to the test that is not degenerate."""
    gf, Mf = g.flatten().double(), M.flatten().double()
    live = Mf.abs() > 1e-12
    agree = (torch.sign(gf[live]) == -torch.sign(Mf[live]))
    frac = float(agree.double().mean())
    lam_imp = (-gf[live] / Mf[live])                       # implied Lambda_k, signed
    pos = lam_imp[lam_imp > 0]
    # isotropic residual for reference, and the residual a NONNEGATIVE fitted diagonal leaves
    lam_fit = torch.clamp(lam_imp, min=0.0)
    resid_fit = float(((gf[live] + lam_fit * Mf[live]) ** 2).sum().sqrt())
    out = {
        "wd_assumed": wd, "n_live": int(live.sum()),
        "sign_agreement": frac,
        "sign_agreement_null": 0.5,
        "implied_Lambda_positive_frac": float((lam_imp > 0).double().mean()),
        "implied_Lambda_pos_quantiles": [float(torch.quantile(pos.float(), q))
                                         for q in (0.01, 0.5, 0.99)] if pos.numel() else None,
        "implied_sqrt_vhat_median": (float(torch.quantile(pos.float(), 0.5)) / wd - eps)
                                    if pos.numel() else None,
        "grad_norm": float(gf.norm()), "M_norm": float(Mf.norm()),
        "fitted_diag_residual": resid_fit,
        "fitted_diag_residual_note": "a free nonnegative diagonal has d parameters for d equations, "
                                     "so this is ~0 by construction and is NOT evidence",
    }
    return out


@torch.no_grad()
def sketch_pass(D, W, r1, r2, seed, device, N):
    """One pass -> (V_r, Vtil_r, distinct-token count). z = vec((A e_a)(B h)^T), r = r1*r2.

    Weights are w_t = 1/L_i (the loss's per-row weight with the global 1/N removed): the ledger
    quantity is total design mass = #trajectories, and the 1/N would scale V by 1/N and Vtil by
    1/N^2, i.e. would not cancel from the ratio."""
    H = D.H
    gcpu = torch.Generator().manual_seed(seed)
    A = (torch.randn(r1, H, generator=gcpu) / (r1 ** 0.5)).to(device)
    B = (torch.randn(r2, H, generator=gcpu) / (r2 ** 0.5)).to(device)
    AW = (W @ A.T).contiguous()                       # [V, r1] -- e_a sketch is a gather
    r = r1 * r2
    Vr = torch.zeros((r, r), dtype=torch.float64, device=device)
    Vt = torch.zeros((r, r), dtype=torch.float64, device=device)
    seen = torch.zeros(W.shape[0], dtype=torch.bool, device=device)
    for h, a, y, w, tr in D:
        seen[a] = True
        ae = AW.index_select(0, a)                                  # [n, r1]
        bh = h.float() @ B.T                                        # [n, r2]
        z = (ae.unsqueeze(2) * bh.unsqueeze(1)).reshape(-1, r)      # [n, r]
        wt = (w * N).unsqueeze(1)                                   # 1/L_i
        wz = wt * z
        Vr += (wz.T @ z).double()
        # prefix sums WITHIN each trajectory: rows of a trajectory are contiguous by construction
        cz = torch.cumsum(wz, dim=0)
        t = tr.to(device)
        new = torch.ones_like(t, dtype=torch.bool)
        new[1:] = t[1:] != t[:-1]
        seg = torch.cumsum(new.long(), 0) - 1
        st = torch.nonzero(new).squeeze(1)
        base = torch.zeros((int(seg[-1]) + 1, r), device=device, dtype=cz.dtype)
        if st.numel() > 1:
            base[1:] = cz.index_select(0, st[1:] - 1)
        S = cz - base.index_select(0, seg)
        Vt += (S.T @ S).double()
        del z, wz, cz, S, base
    return Vr, Vt, int(seen.sum()), A, B, AW


def gen_eig_max(Vt, Vr, ridge):
    """||Vtil^{1/2} V^{-1} Vtil^{1/2}||, computed as the spectrum of the SYMMETRIC V^{-1/2} Vtil
    V^{-1/2} (same eigenvalues, real by construction). Cholesky is avoided deliberately: V is only
    positive-DEFINITE once the design spans the sketch image, which a small or degenerate design
    need not do, and a failed factorisation there is a numerical accident rather than a result."""
    r = Vr.shape[0]
    Vp = Vr + ridge * torch.eye(r, dtype=Vr.dtype, device=Vr.device)
    ev, U = torch.linalg.eigh(Vp)
    ev = ev.clamp_min(float(ev.max()) * 1e-14)
    iS = (U * ev.rsqrt()) @ U.T                           # V^{-1/2}
    w = torch.linalg.eigvalsh(iS @ Vt @ iS)
    return float(w.max()), float(w.median())


@torch.no_grad()
def ubar_map(D, W, A, B, AW, Vinv, floor, top_p, n_states, device):
    """u-bar(s)^2 = E_{a~pi_collect}[ z^T Vinv z ] on a subsample of states.

    pi_collect reproduces decode_extract's floor_proposal EXACTLY: mask on the RAW base
    probabilities (absolute floor, row-guarded so it never empties the support), renormalise, then
    nucleus top_p. Also returns u^2 at the REALIZED action and the support size, so the on-region
    width can be read against how many actions the region contains."""
    r1, r2 = A.shape[0], B.shape[0]
    ub, ur, ns, got = [], [], [], 0
    for h, a, y, w, tr in D:
        if got >= n_states:
            break
        step = max(1, h.shape[0] // max(1, (n_states - got) // 8 + 1))
        idx = torch.arange(0, h.shape[0], step, device=h.device)
        hh, aa = h.index_select(0, idx).float(), a.index_select(0, idx)
        p = torch.softmax(hh @ W.T, dim=-1)
        below = p < floor
        below &= ~below.all(dim=1, keepdim=True)              # row guard
        q = p.masked_fill(below, 0.0)
        q = q / q.sum(dim=1, keepdim=True)
        srt, order = torch.sort(q, dim=-1, descending=True)   # nucleus on the floored law
        keep = (torch.cumsum(srt, dim=-1) - srt) < top_p
        q = torch.zeros_like(q).scatter_(1, order, srt * keep)
        q = q / q.sum(dim=1, keepdim=True)
        ns.append((q > 0).sum(dim=1).cpu())
        bh = hh @ B.T                                          # [n, r2]
        # u^2(s,a) = z^T Vinv z with z = vec((A e_a)(B h)^T). Only the support is ever needed, and
        # the support is ~2 tokens, so gather it rather than sweeping the vocabulary.
        K = int((q > 0).sum(dim=1).max())
        pk, ak = torch.topk(q, K, dim=-1)
        u2 = torch.zeros_like(pk)
        for k in range(K):
            ae = AW.index_select(0, ak[:, k])                  # [n, r1]
            z = (ae.unsqueeze(2) * bh.unsqueeze(1)).reshape(ae.shape[0], -1)
            u2[:, k] = ((z @ Vinv) * z).sum(-1)
        ub.append((pk * u2).sum(-1).cpu())
        zr = (AW.index_select(0, aa).unsqueeze(2) * bh.unsqueeze(1)).reshape(aa.shape[0], -1)
        ur.append(((zr @ Vinv) * zr).sum(-1).cpu())
        got += idx.numel()
        del p, q, srt, order, keep
    ub, ur, ns = torch.cat(ub), torch.cat(ur), torch.cat(ns)
    qq = (0.5, 0.9, 0.99, 0.999)
    f = lambda t: {"mean": float(t.float().mean()), "max": float(t.float().max()),
                   "q": [float(torch.quantile(t.float(), x)) for x in qq]}
    return {"n_states": int(ub.numel()), "ubar_sq": f(ub), "ubar": f(ub.clamp_min(0).sqrt()),
            "u_sq_realized_action": f(ur), "support_size": f(ns)}


@torch.no_grad()
def nystrom_pass(D, W, r, seed, device, N):
    """One pass -> C in R^{r,H,H} with C_k = sum_j w_j <x_j, s_k> x_j, i.e. C = G S for the
    Kronecker sketch directions s_k = a_k b_k^T.

    <x_j, s_k> = (e_{a_j} . a_k)(h_j . b_k) because x_j = e_{a_j} h_j^T, so the coefficient is two
    gathers and a dot; the accumulation C_k += E^T diag(c_k) H is one [H,n]x[n,H] GEMM per k --
    the SAME GEMM the gradient pass does, r times over. Memory is r*H*H*4 bytes (4.3 GiB at r=64).

    LOEWNER DIRECTION: this exists only to make the width bound sound. Gt = C W^+ C^T <= G always,
    so (lam I + Gt)^{-1} >= (lam I + G)^{-1} and every width computed from it is an UPPER bound on
    the true width. Nothing here is an approximation whose error could flip that sign."""
    H = D.H
    gcpu = torch.Generator().manual_seed(seed)
    A = (torch.randn(r, H, generator=gcpu) / (H ** 0.5)).to(device)
    B = (torch.randn(r, H, generator=gcpu) / (H ** 0.5)).to(device)
    AW = (W @ A.T).contiguous()                                   # [V, r]
    C = torch.zeros((r, H, H), dtype=torch.float32, device=device)
    for h, a, y, w, _ in D:
        hf = h.float()
        ea = W.index_select(0, a)
        c = (AW.index_select(0, a) * (hf @ B.T)) * (w * N).unsqueeze(1)   # [n, r]
        for k in range(r):
            C[k] += (c[:, k].unsqueeze(1) * ea).T @ hf
        del hf, ea, c
    return C, A, B, AW


@torch.no_grad()
def nystrom_solve(C, A, B, lam):
    """-> (Kinv, W) for  u^2_upper(x) = (1/lam)[ ||x||^2 - (C^T x)^T Kinv (C^T x) ].

    Woodbury on the Nystrom-regularised inverse, with D = W^+ so (W^+)^{-1} = W:
        (lam I + C W^+ C^T)^{-1} = lam^{-1}[ I - C (lam W + C^T C)^{-1} C^T ],   K := lam W + C^T C.
    W_{kl} = <s_k, C_l> = a_k^T C_l b_k, one einsum over the r stacked H x H blocks.

    LOEWNER DIRECTION: unchanged from nystrom_pass -- Gt <= G, so this inverse DOMINATES the true
    one and every width it produces is an upper bound. The eigenvalue clamp below can only make K
    larger, which can only make the subtracted term smaller, which can only RAISE the bound: the
    numerical guard is on the safe side of the certificate."""
    r, H, _ = C.shape
    Cf = C.reshape(r, -1)
    CtC = (Cf @ Cf.T).double()
    Wm = torch.einsum("ki,lij,kj->kl", A, C, B).double()
    Wm = 0.5 * (Wm + Wm.T)                       # symmetrise: <s_k, G s_l> is symmetric in exact math
    K = lam * Wm + CtC
    ev, U = torch.linalg.eigh(K)
    ev = ev.clamp_min(float(ev.max()) * 1e-12)   # raises K => lowers the subtraction => raises u^2
    return ((U / ev) @ U.T).float(), Wm


@torch.no_grad()
def ubar_nystrom(D, W, C, AW_unused, Kinv, lam, floor, top_p, n_states, device, chunk=1024):
    """Certified UPPER bound on u-bar(s)^2 = E_{a~pi_collect}[u^2(s,a)], same pi_collect replay as
    ubar_map. Every quantity here is an upper bound on the true one; none is an estimate."""
    r, H, _ = C.shape
    Cf = C.reshape(r * H, H)
    en2 = (W * W).sum(-1)
    ub, ur, ns, got = [], [], [], 0
    for h, a, y, w, tr in D:
        if got >= n_states:
            break
        step = max(1, h.shape[0] // max(1, (n_states - got) // 8 + 1))
        idx = torch.arange(0, h.shape[0], step, device=h.device)
        hh, aa = h.index_select(0, idx).float(), a.index_select(0, idx)
        p = torch.softmax(hh @ W.T, dim=-1)
        below = p < floor
        below &= ~below.all(dim=1, keepdim=True)
        q = p.masked_fill(below, 0.0); q = q / q.sum(1, keepdim=True)
        srt, order = torch.sort(q, dim=-1, descending=True)
        keep = (torch.cumsum(srt, -1) - srt) < top_p
        q = torch.zeros_like(q).scatter_(1, order, srt * keep); q = q / q.sum(1, keepdim=True)
        ns.append((q > 0).sum(1).cpu())
        K = int((q > 0).sum(1).max())
        pk, ak = torch.topk(q, K, dim=-1)
        hn2 = (hh * hh).sum(-1)
        u2 = torch.zeros_like(pk, dtype=torch.float64)
        for s0 in range(0, hh.shape[0], chunk):
            e0 = min(s0 + chunk, hh.shape[0])
            Ch = (Cf @ hh[s0:e0].T).view(r, H, e0 - s0)                # C_k h  -> [r, H, nq]
            for k in range(K):
                ea = W.index_select(0, ak[s0:e0, k])                   # [nq, H]
                ctx = torch.einsum("rhn,nh->nr", Ch, ea).double()      # (C^T x)
                x2 = (en2.index_select(0, ak[s0:e0, k]) * hn2[s0:e0]).double()
                u2[s0:e0, k] = (x2 - ((ctx @ Kinv.double()) * ctx).sum(-1)).clamp_min(0) / lam
            del Ch
        ub.append((pk.double() * u2).sum(-1).cpu())
        # realized action
        for s0 in range(0, hh.shape[0], chunk):
            e0 = min(s0 + chunk, hh.shape[0])
            Ch = (Cf @ hh[s0:e0].T).view(r, H, e0 - s0)
            ea = W.index_select(0, aa[s0:e0])
            ctx = torch.einsum("rhn,nh->nr", Ch, ea).double()
            x2 = (en2.index_select(0, aa[s0:e0]) * hn2[s0:e0]).double()
            ur.append(((x2 - ((ctx @ Kinv.double()) * ctx).sum(-1)).clamp_min(0) / lam).cpu())
            del Ch
        got += idx.numel()
        del p, q, srt, order, keep
    ub, ur, ns = torch.cat(ub), torch.cat(ur), torch.cat(ns)
    qq = (0.5, 0.9, 0.99, 0.999)
    f = lambda t: {"mean": float(t.double().mean()), "max": float(t.double().max()),
                   "q": [float(torch.quantile(t.double(), x)) for x in qq]}
    return {"n_states": int(ub.numel()), "ubar_sq_upper": f(ub),
            "ubar_upper": f(ub.clamp_min(0).sqrt()),
            "u_sq_realized_upper": f(ur), "support_size": f(ns),
            "direction": "UPPER bound on the true width (Nystrom Gt <= G); a valid certificate"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--r1", type=int, default=32)
    ap.add_argument("--r2", type=int, default=32)
    ap.add_argument("--sketch-seed", type=int, default=0)
    ap.add_argument("--sketches", type=int, default=2, help="independent sketches (spread = error bar)")
    ap.add_argument("--ridge", default="1e-6,1e-4,1e-2,1.0")
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--ubar-states", type=int, default=50_000)
    ap.add_argument("--block-rows", type=int, default=131072)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--nystrom-r", default="", help="comma list of Nystrom ranks for the CERTIFIED "
                                                    "upper bound on u-bar; empty = skip")
    ap.add_argument("--nystrom-lam", type=float, default=1.586e-5,
                    help="ridge the certificate is stated at (the deployment lambda)")
    ap.add_argument("--ubar-states-nystrom", type=int, default=20000)
    ap.add_argument("--max-traj", type=int, default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    state = torch.load(args.head, map_location="cpu")
    if sorted(state) != ["0.weight"]:
        raise SystemExit(f"{args.head} is not the full-rank bilinear head (keys {sorted(state)})")
    M = state["0.weight"].to(dev).float()
    W = torch.load(os.path.join(args.cache_dir, "unembed.pt"), map_location=dev).float()
    tr = Design(args.cache_dir, "train", dev, args.max_traj, args.block_rows, resident=False)
    rep = {"head": args.head, "d": int(M.numel()), "n_rows": tr.n_rows, "n_traj": tr.n_traj}

    # ---- (A) elliptical fixed point --------------------------------------- #
    t0 = time.time()
    l, g = loss_and_grad(M, tr, W, lam=0.0)
    print(f"[grad] BCE={float(l):.8f} ||grad||={g.norm():.6e} ({time.time()-t0:.0f}s)", flush=True)
    el = elliptical(g, M, wd=args.weight_decay)
    rep["elliptical"] = el
    print(f"\n[elliptical] sign(grad_k) == -sign(M_k) on {100*el['sign_agreement']:.3f}% of "
          f"{el['n_live']:,} coordinates   (null = 50%)", flush=True)
    print(f"[elliptical] implied Lambda_k = -g_k/M_k positive on "
          f"{100*el['implied_Lambda_positive_frac']:.3f}%; positive quantiles "
          f"[q01,med,q99] = {[f'{x:.3e}' for x in el['implied_Lambda_pos_quantiles']]}", flush=True)
    print(f"[elliptical] a FITTED nonneg diagonal leaves residual {el['fitted_diag_residual']:.3e} "
          f"vs ||grad|| {el['grad_norm']:.3e} -- degenerate by construction, not evidence", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, default=float)

    # ---- (B) sketched C_traj ---------------------------------------------- #
    ridges = [float(x) for x in args.ridge.split(",")]
    rep["C_traj"] = {"r1": args.r1, "r2": args.r2, "r": args.r1 * args.r2, "d": int(M.numel()),
                     "note": "JL-sketched; measured at/below truth on 12/12 sketches, so read as C_traj >= x. "
                             "weights are 1/L_i so total design mass = n_traj",
                     "sketches": []}
    keep = None
    for s in range(args.sketches):
        t0 = time.time()
        Vr, Vt, ntok, A, B, AW = sketch_pass(tr, W, args.r1, args.r2, args.sketch_seed + s, dev,
                                             tr.n_traj)
        rows = []
        for rg in ridges:
            mx, md = gen_eig_max(Vt, Vr, rg * float(torch.diagonal(Vr).mean()))
            rows.append({"ridge_rel": rg, "C_traj_max": mx, "C_traj_median_eig": md})
            print(f"[C_traj] sketch {s} ridge={rg:.0e}*mean(diag V): C_traj >= {mx:.3f} "
                  f"(median gen-eig {md:.3f})", flush=True)
        ev = torch.linalg.eigvalsh(Vr.float()).flip(0)
        rep["C_traj"]["sketches"].append({
            "seed": args.sketch_seed + s, "rows": rows, "distinct_tokens": ntok,
            "V_eig": {"max": float(ev[0]), "min": float(ev[-1]),
                      "q": [float(ev[int(q * (ev.numel() - 1))]) for q in (0.5, 0.9, 0.99)],
                      "cond": float(ev[0] / ev[-1].clamp_min(1e-30))},
            "sec": time.time() - t0})
        print(f"[C_traj] sketch {s}: {ntok} distinct tokens in the design; sketched V spectrum "
              f"max={ev[0]:.4e} med={rep['C_traj']['sketches'][-1]['V_eig']['q'][0]:.4e} "
              f"min={ev[-1]:.4e} cond={ev[0]/ev[-1].clamp_min(1e-30):.3e} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if keep is None:
            keep = (Vr, A, B, AW)
        del Vt
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, default=float)

    # ---- (C) u-bar(s) under the collection law ----------------------------- #
    Vr, A, B, AW = keep
    rep["ubar"] = {"floor": args.floor, "top_p": args.top_p,
                   "collection_law": "absolute base-prob restriction pi_base(a) >= floor "
                                     "(row-guarded), then nucleus top_p -- NOT relative min-p",
                   "note": "sketched V, hence a LOWER bound on u-bar", "rows": []}
    for rg in ridges:
        rd = rg * float(torch.diagonal(Vr).mean())
        Vinv = torch.linalg.inv(Vr + rd * torch.eye(Vr.shape[0], dtype=Vr.dtype,
                                                    device=Vr.device)).float()
        t0 = time.time()
        m = ubar_map(tr, W, A, B, AW, Vinv, args.floor, args.top_p, args.ubar_states, dev)
        m["ridge_rel"] = rg
        rep["ubar"]["rows"].append(m)
        print(f"[ubar] ridge={rg:.0e}: u-bar med={m['ubar']['q'][0]:.4e} q99={m['ubar']['q'][2]:.4e} "
              f"max={m['ubar']['max']:.4e}; |support| mean={m['support_size']['mean']:.2f}; "
              f"u(realized)^2 med={m['u_sq_realized_action']['q'][0]:.4e} "
              f"({m['n_states']} states, {time.time()-t0:.0f}s)", flush=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, default=float)

    # ---- (C2) CERTIFIED upper bound on u-bar via Nystrom -------------------- #
    if args.nystrom_r:
        rep["ubar_certified"] = {"lam": args.nystrom_lam, "rows": [],
                                 "direction": "UPPER bound on the true width (Gt <= G): a valid "
                                              "certificate. The JL rows above are LOWER bounds and "
                                              "are not."}
        for rn in [int(x) for x in str(args.nystrom_r).split(",")]:
            t0 = time.time()
            Cn, An, Bn, AWn = nystrom_pass(tr, W, rn, args.sketch_seed, dev, tr.n_traj)
            Kinv, Wm = nystrom_solve(Cn, An, Bn, args.nystrom_lam)
            m = ubar_nystrom(tr, W, Cn, AWn, Kinv, args.nystrom_lam, args.floor, args.top_p,
                             args.ubar_states_nystrom, dev)
            m["r"] = rn
            m["sec"] = time.time() - t0
            rep["ubar_certified"]["rows"].append(m)
            print(f"[ubar-cert] r={rn} lam={args.nystrom_lam:.3e}: u-bar_UPPER med="
                  f"{m['ubar_upper']['q'][0]:.4e} q99={m['ubar_upper']['q'][2]:.4e} "
                  f"max={m['ubar_upper']['max']:.4e}  ({m['n_states']} states, {m['sec']:.0f}s)",
                  flush=True)
            del Cn, Kinv
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(rep, f, indent=2, default=float)
        rows = rep["ubar_certified"]["rows"]
        if len(rows) > 1:
            a0, a1 = rows[0]["ubar_upper"]["q"][0], rows[1]["ubar_upper"]["q"][0]
            print(f"[ubar-cert] r->2r tightening: median {a0:.4e} -> {a1:.4e} "
                  f"({100*(1-a1/a0):.1f}% tighter)", flush=True)

    print(f"\n[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
