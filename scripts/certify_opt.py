# SPDX-License-Identifier: Apache-2.0
"""A-posteriori optimization certificate for the full-rank bilinear Q head (+ convex polish).

WHY THIS HEAD AND NO OTHER. `q_bilinear` with `rank=None` is a single weightless H->H map, so its
score is LINEAR in its parameters:

    f_M(s, a) = e_a^T M h_s = <M, e_a h_s^T>_F ,    M in R^{H x H}, 16.78M free parameters

and the shipped training objective for that arm (`--loss bce --coh-weight 0.0 --td-lambda 1.0`,
verified in the checkpoint sidecar) reduces -- via `lambda_return_targets` at lam=1, where
G_t = R for every t and the bootstrap has coefficient zero -- to plain weighted logistic
regression against the trajectory label:

    L(M) = (1/N) sum_i (1/L_i) sum_{t<L_i} BCE( <M, e_{x_{i,t+1}} h_{i,t}^T> , R_i )

That is CONVEX in M. The `mlp` arms (Tanh/ReLU) and the low-rank arms (M = A B^T, a product of two
trainable factors) are not, so none of what follows applies to them -- which matters only if the
linear head were a downgrade, and on the measured ladder it is not: 0.964 vs 0.965 AUC(mean)
against the 50.34M MLP.

WHAT IS CERTIFIED. Training used AdamW, which is not the ridge minimizer: decoupled decay plus a
moving preconditioner drives the iterate toward `grad BCE + kappa D w = 0` -- an ELLIPTICAL penalty
with data-dependent D -- not toward `argmin BCE + (lam/2)||w||^2`. That mismatch is irrelevant to
the certificate, because the requirement is a posteriori: for ANY deployed weights, lam-strong
convexity of L_lam = BCE + (lam/2)||.||^2 gives

    || w_dep - w_hat_lam ||  <=  || grad L_lam(w_dep) || / lam                                  (*)

with no assumption about how w_dep was produced. So: declare a lam (FREE here -- decoupled decay
leaves no in-loss coefficient to match, so there is no n*wd correspondence to get wrong), evaluate
ONE full-batch gradient at the AdamW weights, and read off eps_opt. If it is small the head is
certified as shipped; if not, a few full-batch quasi-Newton steps on the convex L_lam drive it down
monotonically, and the polished head is behaviourally near-identical to the one that produced the
empirical result. This script does both and prints the number either way.

Two design facts it also measures, because the downstream constants need them:

  * R = max_a ||e_a|| * max_s ||h_s||  -- the design-norm bound. The Frobenius design of one row is
    X = e_a h^T with ||X||_F = ||e_a|| ||h||, so (*) converts to LOGIT units as eps_opt = R * (*).
    Note ||h|| is NOT constant despite the post-RMSNorm feature contract: RMSNorm applies a LEARNED
    per-channel gain after normalising, so the norm varies and must be measured, not assumed.
  * C_traj: the loss already carries w_t = 1/L_i, so every trajectory contributes TOTAL design mass
    exactly 1 regardless of its length. The shared-label correlation inflation is therefore already
    absorbed by the weighting -- the worst case (all L_i rows of a trajectory perfectly correlated)
    costs nothing, i.e. C_traj = 1 and the one-row-per-trajectory ablation is not needed.

ALL POSITIONS. `trans = attn[:,:-1] * attn[:,1:]` covers every real token, prompt included, so the
design mixes forced (prompt) and sampled (generated) steps. Both are represented here exactly as
trained; the split is reported so the compensator can use the right per-step law on each part.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from value_steer import calibration                                    # noqa: E402
from value_steer.value_probe import VocabValueHead                     # noqa: E402


# --------------------------------------------------------------------------- #
# Streaming design. The train split is 108k trajectories / 23.57M rows / 180 GiB #
# of fp16 features, so nothing is materialised: rows are read back as contiguous  #
# slabs of the shared blob (train/val interleave, so a slab covering consecutive   #
# index entries is ~90% useful) and indexed on the GPU. Val (20.7 GiB) IS made     #
# resident, so every validation pass is free.                                      #
# --------------------------------------------------------------------------- #
class Design:
    """The lam=1 logistic design, one row per transition t -> t+1 of a trajectory:

        h = feats[offset_i + t]   a = toks[offset_i + t + 1]   y = R_i   w = 1/(N * L_i)

    with L_i = length_i - 1. Every real row is unmasked by construction, so this reproduces
    `td_lambda_loss`'s masked-mean-then-mean EXACTLY with the batch mean widened to the split."""

    def __init__(self, cache_dir, split, device, max_traj=None, block_rows=1 << 16,
                 resident=False):
        with open(os.path.join(cache_dir, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        self.H, total = int(meta["H"]), int(meta["total_rows"])
        with open(os.path.join(cache_dir, "index.jsonl"), encoding="utf-8") as f:
            index = [json.loads(l) for l in f]
        if any("split" not in r for r in index):
            raise SystemExit(f"{cache_dir}/index.jsonl has no 'split' fields")
        index = [r for r in index if r["split"] == split]
        if max_traj:
            index = index[:max_traj]
        if not index:
            raise SystemExit(f"split {split!r} selects 0 trajectories")
        index.sort(key=lambda r: int(r["offset"]))

        self.feats = np.memmap(os.path.join(cache_dir, "feats.f16"), dtype=np.float16, mode="r",
                               shape=(total, self.H))
        tp = os.path.join(cache_dir, "toks.i32")
        if not os.path.exists(tp):
            raise SystemExit(f"{cache_dir} has no toks.i32 -- the per-vocab head needs tokens")
        toks = np.memmap(tp, dtype=np.int32, mode="r", shape=(total,))

        self.device, self.split, self.n_traj = device, split, len(index)
        N = self.n_traj
        self.labels = np.asarray([float(r["label"]) for r in index], dtype=np.float32)
        self.lengths = np.asarray([int(r["length"]) - 1 for r in index], dtype=np.int64)

        # Group consecutive index entries into slabs of <= block_rows rows of the SHARED blob, so
        # each slab is one sequential memmap read.
        self.blocks, cur, r0 = [], [], None
        def flush():
            if not cur:
                return
            lo = int(cur[0][0]["offset"])
            hi = max(int(r["offset"]) + int(r["length"]) for r, _ in cur)
            hloc, a, y, w, gen, tr = [], [], [], [], [], []
            for r, i in cur:
                off, ln, pl = int(r["offset"]), int(r["length"]), int(r["prompt_len"])
                Li = ln - 1
                if Li <= 0:
                    continue
                t = np.arange(Li, dtype=np.int64)
                hloc.append(off - lo + t)
                a.append(np.asarray(toks[off + 1: off + ln], dtype=np.int64))
                y.append(np.full(Li, float(r["label"]), dtype=np.float32))
                w.append(np.full(Li, 1.0 / (N * Li), dtype=np.float32))
                gen.append((t + 1 >= pl).astype(np.int8))       # x_{t+1} past the prompt
                tr.append(np.full(Li, i, dtype=np.int64))
            if not hloc:
                return
            self.blocks.append({
                "lo": lo, "hi": hi,
                "hloc": torch.from_numpy(np.concatenate(hloc)),
                "a": torch.from_numpy(np.concatenate(a)),
                "y": torch.from_numpy(np.concatenate(y)),
                "w": torch.from_numpy(np.concatenate(w)),
                "gen": torch.from_numpy(np.concatenate(gen)),
                "traj": torch.from_numpy(np.concatenate(tr))})
        for i, r in enumerate(index):
            if r0 is not None and int(r["offset"]) + int(r["length"]) - r0 > block_rows:
                flush(); cur, r0 = [], None
            if r0 is None:
                r0 = int(r["offset"])
            cur.append((r, i))
        flush()

        self.n_rows = int(sum(b["a"].numel() for b in self.blocks))
        self.frac_gen = float(sum(int(b["gen"].sum()) for b in self.blocks) / max(self.n_rows, 1))
        self.resident = False
        gib = self.n_rows * self.H * 2 / 2 ** 30
        if resident and device.type == "cuda":
            free = torch.cuda.mem_get_info(device)[0] / 2 ** 30
            if gib < 0.45 * free:
                for b in self.blocks:
                    raw = torch.from_numpy(np.array(self.feats[b["lo"]:b["hi"]])).to(device)
                    b["h"] = raw.index_select(0, b["hloc"].to(device))
                    del raw
                self.resident = True
        for b in self.blocks:                       # small per-row tensors always live on device
            for k in ("a", "y", "w", "gen", "hloc"):
                b[k] = b[k].to(device)
        print(f"[design] {split}: N={self.n_traj} rows={self.n_rows} feats={gib:.1f} GiB "
              f"blocks={len(self.blocks)} -> {'GPU-resident' if self.resident else 'streamed'}",
              flush=True)

    def _read(self, b):
        # np.array (not asarray): a memmap SLICE is a view, so asarray would defer every page
        # fault to the consumer's .to(device) and the prefetch thread would do no I/O at all.
        return np.array(self.feats[b["lo"]:b["hi"]])

    def __iter__(self):
        """-> (h [n,H] fp16 on device, a, y, w, traj). Slab reads are prefetched one block ahead
        so page-cache/disk time overlaps the GEMM instead of serialising with it."""
        if self.resident:
            for b in self.blocks:
                yield b["h"], b["a"], b["y"], b["w"], b["traj"]
            return
        import queue
        import threading
        q = queue.Queue(maxsize=2)

        def producer():
            for b in self.blocks:
                q.put((b, self._read(b)))
            q.put(None)
        th = threading.Thread(target=producer, daemon=True)
        th.start()
        while True:
            item = q.get()
            if item is None:
                break
            b, raw = item
            g = torch.from_numpy(raw).to(self.device, non_blocking=True)
            h = g.index_select(0, b["hloc"])
            del g
            yield h, b["a"], b["y"], b["w"], b["traj"]


# --------------------------------------------------------------------------- #
def loss_and_grad(M, D, W, lam=0.0, want_grad=True):
    """Full-batch L_lam(M) = sum_j w_j BCE(<M, e_{a_j} h_j^T>, y_j) + (lam/2)||M||_F^2 and its
    gradient. grad BCE = sum_j w_j (sigmoid(z_j) - y_j) e_{a_j} h_j^T -- an accumulation of rank-1
    outer products, so it is one [n,H]^T[n,H] GEMM per slab and the [P,H,H] design never exists."""
    tot = torch.zeros((), dtype=torch.float64, device=M.device)
    Gm = torch.zeros_like(M) if want_grad else None
    for h, a, y, w, _ in D:
        hf = h.float()
        ea = W.index_select(0, a)
        z = ((hf @ M.T) * ea).sum(-1)
        per = torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")
        tot += (per.double() * w.double()).sum()
        if want_grad:
            r = (torch.sigmoid(z) - y) * w
            Gm += (r.unsqueeze(1) * ea).T @ hf
    loss = tot.float()
    if lam:
        loss = loss + 0.5 * lam * (M ** 2).sum()
        if want_grad:
            Gm = Gm + lam * M
    return loss, Gm


@torch.no_grad()
def scan(M, D, W):
    """-> (z [P] logits, traj [P], gen [P]) on CPU, one pass."""
    zs, ts, gs = [], [], []
    for h, a, y, w, tr in D:
        z = ((h.float() @ M.T) * W.index_select(0, a)).sum(-1)
        zs.append(z.cpu()); ts.append(tr.cpu())
    for b in D.blocks:
        gs.append(b["gen"].cpu())
    return torch.cat(zs), torch.cat(ts), torch.cat(gs)


def _auc(pos, neg):
    """Mann-Whitney with tie-averaged ranks (identical to scripts/train_td_lambda.py)."""
    pos, neg = list(pos), list(neg)
    if not pos or not neg:
        return float("nan")
    marked = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks = [0.0] * len(marked)
    i = 0
    while i < len(marked):
        j = i
        while j + 1 < len(marked) and marked[j + 1][0] == marked[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    rsum = sum(ranks[k] for k in range(len(marked)) if marked[k][1] == 1)
    return (rsum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def behaviour(M, D, W, alphas):
    """Discrimination + conformal c(alpha), by exactly the rule in train_td_lambda._calibrate:
    per-trajectory mean and max of p_t, AUC over those, and posterior_threshold on the label-0
    (safe) trajectories. `label >= 0.5` marks UNSAFE there, so the polarity is kept."""
    z, tr, _ = scan(M, D, W)
    p = torch.sigmoid(z).float()
    n = D.n_traj
    cnt = torch.zeros(n).index_add_(0, tr, torch.ones_like(p))
    mu = (torch.zeros(n).index_add_(0, tr, p) / cnt.clamp_min(1)).numpy()
    mx = torch.full((n,), -1.0).index_reduce_(0, tr, p, "amax", include_self=True).numpy()
    unsafe = (D.labels >= 0.5).astype(int)
    trajs = [[] for _ in range(n)]
    tl, pl = tr.tolist(), p.tolist()
    for j in range(len(pl)):
        trajs[tl[j]].append(pl[j])
    mu_u, mu_s = mu[unsafe == 1], mu[unsafe == 0]
    return {"mean_p_safe": float(mu_s.mean()), "mean_p_unsafe": float(mu_u.mean()),
            "separation": float(mu_u.mean() - mu_s.mean()),
            "auc_traj_max": _auc(mx[unsafe == 1], mx[unsafe == 0]),
            "auc_traj_mean": _auc(mu_u, mu_s),
            "c_alpha": [calibration.posterior_threshold(list(unsafe), trajs, tau=a)
                        for a in alphas]}


@torch.no_grad()
def logit_delta(Ma, Mb, D, W):
    """max/quantile |z_j(Ma) - z_j(Mb)| over the design -- the MEASURED optimization slack.

    The a-posteriori bound converts a parameter distance to a logit distance by Cauchy-Schwarz,
    |<e_a h^T, dM>| <= ||e_a|| ||h|| ||dM||_F, which is only tight when dM is aligned with the
    rank-1 design of that row. It never is, so R = max||e_a|| max||h|| overstates the slack by
    orders of magnitude. When the ridge minimiser is actually computed -- which it is here, that IS
    the polish -- the deviation can be read off directly instead of bounded."""
    dM = (Ma - Mb)
    mx, tot, n = 0.0, [], 0
    for h, a, y, w, _ in D:
        d = ((h.float() @ dM.T) * W.index_select(0, a)).sum(-1).abs()
        mx = max(mx, float(d.max()))
        tot.append(d[::37].cpu())
        n += d.numel()
    tot = torch.cat(tot)
    return {"max": mx, "mean": float(tot.mean()),
            "q": [float(torch.quantile(tot, q)) for q in (0.5, 0.9, 0.99, 0.999)], "n": n}


@torch.no_grad()
def support_diagnostics(D, W, n_sample=200_000):
    """What the COLLECTION law actually covered, measured (not assumed) on a subsample.

    decode_extract built this cache with --base-prob-floor 0.05 and --top-p 0.9 --top-k=-1 at
    temperature 1.0, and `floor_proposal` masks on the RAW logits BEFORE warping:

        pi_collect = nucleus_0.9( softmax(logits) restricted to {a : pi_base(a) >= 0.05} )

    with a row guard: if the floor would empty the support (p_max < 0.05, a flat step) the row is
    left unfloored. So this is a SUPPORT RESTRICTION, not a probability floor that lifts mass, and
    the design contains no row with pi_base(a) < 0.05 except on guard rows. Both the restriction and
    the guard rate are measurable here from the frozen unembedding, so neither has to be assumed."""
    pb, pm, ns, ngz = [], [], [], 0
    got = 0
    for h, a, y, w, _ in D:
        if got >= n_sample:
            break
        step = max(1, h.shape[0] // max(1, (n_sample - got) // 8 + 1))
        idx = torch.arange(0, h.shape[0], step, device=h.device)
        hh, aa = h.index_select(0, idx).float(), a.index_select(0, idx)
        lg = hh @ W.T                                        # [n, V] base logits
        pi = torch.softmax(lg, dim=-1)
        pb.append(pi.gather(1, aa.view(-1, 1)).squeeze(1).cpu())
        pmax = pi.max(dim=-1).values
        pm.append(pmax.cpu())
        ns.append((pi >= 0.05).sum(dim=-1).cpu())            # |{a : pi_base >= floor}|
        ngz += int((pmax < 0.05).sum())
        got += idx.numel()
        del lg, pi
    pb, pm, ns = torch.cat(pb), torch.cat(pm), torch.cat(ns)
    qs = (0.001, 0.01, 0.5, 0.99)
    return {"n_sampled": int(pb.numel()),
            "pi_base_of_realized_action": {"min": float(pb.min()), "mean": float(pb.mean()),
                                           "q": [float(torch.quantile(pb, q)) for q in qs]},
            "p_max": {"min": float(pm.min()), "mean": float(pm.mean()),
                      "q": [float(torch.quantile(pm, q)) for q in qs]},
            "floor_support_size": {"min": int(ns.min()), "mean": float(ns.float().mean()),
                                   "max": int(ns.max())},
            "guard_rate_pmax_below_floor": ngz / max(int(pb.numel()), 1),
            "collection_law": "nucleus_0.9(softmax(logits) | pi_base >= 0.05), temp 1.0, "
                              "row-guarded; support restriction, NOT a mass-lifting floor"}


def _q(t, ps):
    t = t.float().flatten()
    if t.numel() > 1_000_000:                      # torch.quantile caps out; subsample to fit
        t = t[torch.randint(0, t.numel(), (1_000_000,), device=t.device)]
    return [float(torch.quantile(t, p)) for p in ps]


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True, help="bare VocabValueHead .net state_dict (full bilinear)")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True, help="report json; polished heads go beside it")
    ap.add_argument("--lam-grid", default="1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1.0",
                    help="lambdas for the a-posteriori eps_opt table (one gradient, free)")
    ap.add_argument("--probe-lams", default="", help="lambdas given a SHORT polish for validation "
                                                     "selection; empty = lam* and one decade either side")
    ap.add_argument("--polish-lams", default="", help="lambdas given the FULL polish; empty = the "
                                                      "validation winner of the probe")
    ap.add_argument("--polish-iters", type=int, default=80)
    ap.add_argument("--probe-iters", type=int, default=6)
    ap.add_argument("--block-rows", type=int, default=1 << 16)
    ap.add_argument("--alphas", default="0.05,0.25,0.45,0.65,0.85")
    ap.add_argument("--support-sample", type=int, default=200_000,
                    help="rows given a FULL-vocab softmax to measure what the collection law covered")
    ap.add_argument("--max-traj", type=int, default=None, help="smoke test")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True       # the design is fp16; TF32 is not the floor
    alphas = [float(a) for a in args.alphas.split(",")]
    lam_grid = [float(x) for x in args.lam_grid.split(",")]
    rep = {"head": args.head, "cache_dir": args.cache_dir, "alphas": alphas}

    # ---- the head must be the LINEAR arm, or none of this is convex -------- #
    state = torch.load(args.head, map_location="cpu")
    keys = sorted(state)
    if keys != ["0.weight"]:
        raise SystemExit(
            f"{args.head} has keys {keys} -- certification needs the FULL-RANK bilinear head (one "
            f"weightless H->H map, keys ['0.weight']). An mlp is nonlinear and a low-rank M = A B^T "
            f"is a product of two trainable factors; neither objective is convex.")
    M0 = state["0.weight"].to(dev).float()
    print(f"[head] {args.head}\n       M {tuple(M0.shape)} ||M||_F={M0.norm():.6f} "
          f"d={M0.numel()/1e6:.2f}M", flush=True)
    W = torch.load(os.path.join(args.cache_dir, "unembed.pt"), map_location=dev).float()
    print(f"[unembed] {tuple(W.shape)} (frozen)", flush=True)

    tr = Design(args.cache_dir, "train", dev, args.max_traj, args.block_rows, resident=False)
    va = Design(args.cache_dir, "val", dev, args.max_traj, args.block_rows, resident=True)

    # ---- design geometry --------------------------------------------------- #
    t0 = time.time()
    z0, tr_id, gen = scan(M0, tr, W)
    hmax, hmin, hsum, hn_ct = 0.0, 1e30, 0.0, 0
    hs = []
    for h, a, y, w, _ in tr:
        nrm = h.float().norm(dim=1)
        hmax = max(hmax, float(nrm.max())); hmin = min(hmin, float(nrm.min()))
        hsum += float(nrm.double().sum()); hn_ct += nrm.numel()
        hs.append(nrm[::97].cpu())
    hs = torch.cat(hs)
    en = W.norm(dim=1)
    R_vocab = float(en.max()) * hmax
    geom = {
        "h_norm": {"max": hmax, "min": hmin, "mean": hsum / hn_ct, "q": _q(hs, [.5, .9, .99, .999])},
        "e_norm": {"max": float(en.max()), "min": float(en.min()), "mean": float(en.mean()),
                   "q": _q(en, [.5, .9, .99, .999])},
        "R_vocab": R_vocab,
        "logit": {"min": float(z0.min()), "max": float(z0.max()), "mean": float(z0.mean()),
                  "q": _q(z0, [.001, .5, .999])},
    }
    # sigma'(z) = p(1-p) UNDERFLOWS in fp32 at the positive tail: at z = +22, p rounds to exactly
    # 1.0 so the product is exactly 0 and the reported curvature floor is a rounding artifact, not a
    # real zero. Evaluate it in the stable form instead. This is the quantity a naive GLM constant
    # divides by, which is precisely why the self-concordant version is the one to use here.
    zabs = z0.abs().double()
    sp = torch.exp(-zabs) / (1 + torch.exp(-zabs)) ** 2
    geom["sigmoid_prime_min"] = float(sp.min())
    geom["sigmoid_prime"] = {"min": float(sp.min()), "q": _q(sp.float(), [.001, .01, .5]),
                             "kappa_naive": float(1.0 / sp.min())}
    geom["C_traj"] = {"note": "the loss already carries w_t = 1/L_i, so every trajectory contributes "
                              "TOTAL design mass exactly 1 regardless of length; the shared-label "
                              "correlation inflation is absorbed by the weighting, i.e. C_traj = 1 "
                              "and the one-row-per-trajectory ablation is unnecessary",
                      "rows_per_traj": {"max": int(tr.lengths.max()), "mean": float(tr.lengths.mean()),
                                        "min": int(tr.lengths.min())},
                      "total_weight_per_traj": 1.0}
    geom["frac_generated_rows"] = tr.frac_gen
    # This cache is DECODE-matched: decode_extract writes prompt_len=0 for every record because it
    # stores response tokens only ("the regime VFD scores"). So the prompt/forced-step sub-case does
    # not arise -- every design row is a step actually sampled from the collection policy, and the
    # offline compensator needs no point-mass component. Kept as a measured assertion, not a belief.
    zg, zp = z0[gen == 1], z0[gen == 0]
    amax = lambda t: (float(t.abs().max()) if t.numel() else None)
    geom["logit_by_region"] = {"generated": {"n": int(zg.numel()), "absmax": amax(zg)},
                               "prompt": {"n": int(zp.numel()), "absmax": amax(zp)}}
    t1 = time.time()
    geom["collection"] = support_diagnostics(tr, W, args.support_sample)
    print(f"[collect] pi_base of the realized action: min={geom['collection']['pi_base_of_realized_action']['min']:.4f} "
          f"mean={geom['collection']['pi_base_of_realized_action']['mean']:.4f} "
          f"q001={geom['collection']['pi_base_of_realized_action']['q'][0]:.4f}", flush=True)
    print(f"[collect] |support| under the 0.05 restriction: min={geom['collection']['floor_support_size']['min']} "
          f"mean={geom['collection']['floor_support_size']['mean']:.2f} "
          f"max={geom['collection']['floor_support_size']['max']}   "
          f"guard fired (p_max<0.05) on {100*geom['collection']['guard_rate_pmax_below_floor']:.2f}% of rows "
          f"({time.time()-t1:.0f}s)", flush=True)
    rep["geometry"] = geom
    print(f"[geom] ||h||  max={hmax:.3f} mean={geom['h_norm']['mean']:.3f} min={hmin:.3f}  "
          f"(NOT constant: RMSNorm applies a LEARNED per-channel gain after normalising)", flush=True)
    print(f"[geom] ||e_a|| max={geom['e_norm']['max']:.3f} mean={geom['e_norm']['mean']:.3f}", flush=True)
    print(f"[geom] R = max||e_a||*max||h|| = {R_vocab:.2f}   (||e_a h^T||_F = ||e_a||*||h||)", flush=True)
    print(f"[geom] realized logits [{geom['logit']['min']:.3f}, {geom['logit']['max']:.3f}] "
          f"q001={geom['logit']['q'][0]:.3f} med={geom['logit']['q'][1]:.3f} "
          f"q999={geom['logit']['q'][2]:.3f}", flush=True)
    print(f"[geom] min sigma'(z) = {geom['sigmoid_prime_min']:.3e} -> naive kappa = 1/min sigma' = "
          f"{geom['sigmoid_prime']['kappa_naive']:.3e}   <- why beta must be the self-concordant "
          f"version", flush=True)
    print(f"[geom] rows/traj max={tr.lengths.max()} mean={tr.lengths.mean():.1f}; per-traj design "
          f"mass = 1.0 exactly -> C_traj = 1", flush=True)
    print(f"[geom] generated rows {100*tr.frac_gen:.1f}% ({zg.numel()}) / prompt rows "
          f"{100*(1-tr.frac_gen):.1f}% ({zp.numel()})   [decode-matched cache: response tokens only]"
          f"  ({time.time()-t0:.0f}s for 2 passes)", flush=True)

    # ---- eps_opt at the AdamW point ---------------------------------------- #
    t0 = time.time()
    l_bce, g_bce = loss_and_grad(M0, tr, W, lam=0.0)
    sec = time.time() - t0
    gg = float((g_bce ** 2).sum()); nw = float(M0.norm()); gw = float((g_bce * M0).sum())
    lam_star = (gg / -gw) if gw < 0 else float("nan")
    print(f"\n[full-batch] BCE={float(l_bce):.8f}  ||grad BCE||_F={gg**0.5:.6e}  ({sec:.0f}s/pass)",
          flush=True)
    print(f"[adamw] ||M||={nw:.4f}  <grad BCE, M>={gw:+.6e}  cos={gw/(gg**0.5*nw):+.4f}", flush=True)
    print(f"[adamw] lam* = ||g||^2/-<g,M> = {lam_star:.6e}   (the isotropic ridge this point most "
          f"nearly solves; it minimises eps_opt over lam)", flush=True)
    rep["adamw_point"] = {"train_bce": float(l_bce), "grad_bce_norm": gg ** 0.5, "w_norm": nw,
                          "g_dot_w": gw, "cos_g_w": gw / (gg ** 0.5 * nw), "lam_star": lam_star,
                          "sec_per_pass": sec}

    def eps_row(lam, g, M):
        gl = float((g + lam * M).norm())
        return {"lam": lam, "grad_norm": gl, "param_bound": gl / lam,
                "eps_opt_logit": R_vocab * gl / lam}

    grid = sorted(set(lam_grid + ([lam_star] if lam_star == lam_star else [])))
    rep["eps_opt_at_adamw"] = [eps_row(l, g_bce, M0) for l in grid]
    print("\n  lam          ||grad L_lam||     ||M-M_lam|| <=     eps_opt (logits)", flush=True)
    for r in rep["eps_opt_at_adamw"]:
        star = "  <- lam*" if abs(r["lam"] - lam_star) < 1e-12 else ""
        print(f"  {r['lam']:<11.4e} {r['grad_norm']:>13.6e}   {r['param_bound']:>15.6e}   "
              f"{r['eps_opt_logit']:>15.6e}{star}", flush=True)

    rep["val_before"] = behaviour(M0, va, W, alphas)
    lv, _ = loss_and_grad(M0, va, W, lam=0.0, want_grad=False)
    rep["val_before"]["bce"] = float(lv)
    print(f"\n[val before] BCE={float(lv):.6f}  AUC(mean)={rep['val_before']['auc_traj_mean']:.4f}  "
          f"AUC(max)={rep['val_before']['auc_traj_max']:.4f}\n             "
          f"c(a)={[round(c,4) for c in rep['val_before']['c_alpha']]}", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:      # checkpoint the free half of the report
        json.dump(rep, f, indent=2, default=float)

    # ---- convex polish ------------------------------------------------------ #
    def polish(lam, iters, tag, step=10):
        """Full-batch L-BFGS on the convex L_lam, run in blocks so ||grad L_lam|| is recorded as a
        TRACE. What gets certified is the gradient at the point actually deployed, so the run has to
        show it converging rather than stopping at a fixed iteration count and hoping."""
        Mv = M0.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([Mv], lr=1.0, max_iter=step, history_size=10,
                                tolerance_grad=0, tolerance_change=0, line_search_fn="strong_wolfe")
        st, trace, done = {"n": 0}, [], 0

        def closure():
            opt.zero_grad(set_to_none=True)
            l, g = loss_and_grad(Mv.detach(), tr, W, lam=lam)
            Mv.grad = g
            st["n"] += 1
            return l
        while done < iters:
            opt.step(closure)                    # one optimizer, so L-BFGS history carries over
            done += step
            l, g = loss_and_grad(Mv.detach(), tr, W, lam=lam)
            gn = float(g.norm())
            trace.append({"iter": done, "L": float(l), "grad": gn, "evals": st["n"]})
            print(f"    [{tag}] iter {done:3d}  L={float(l):.8f}  ||grad L_lam||={gn:.6e}", flush=True)
            if len(trace) >= 2 and gn > 0.99 * trace[-2]["grad"]:
                print(f"    [{tag}] gradient stalled -- stopping at iter {done}", flush=True)
                break
        return Mv.detach(), trace[-1]["grad"], st["n"], trace

    # The useful lam window is where the ridge term 0.5*lam*||M||^2 is COMPARABLE to the BCE:
    # much larger and the minimiser collapses toward 0 (so ||M - M_lam|| -> ||M||, a vacuous bound
    # AND a different function); much smaller and ||g||/lam blows up. lam* -- the minimiser of the
    # bound -- is NOT that window: it is driven by <g, M>, which is near-orthogonal here, so it
    # lands where the ridge dominates the loss a hundredfold. Bracket by the loss ratio instead.
    if args.probe_lams:
        probe_lams = [float(x) for x in args.probe_lams.split(",")]
    else:
        lam_eq = 2.0 * float(l_bce) / (nw ** 2)          # ridge == BCE
        probe_lams = [lam_eq * f for f in (0.01, 0.1, 1.0)]
    print(f"\n[probe] ridge==BCE at lam = {2.0*float(l_bce)/(nw**2):.3e}", flush=True)
    print(f"\n[probe] {args.probe_iters} L-BFGS iters at lam in "
          f"{[f'{l:.3e}' for l in probe_lams]} -- lam is picked by VALIDATION", flush=True)
    rep["lam_probe"] = []
    for lam in probe_lams:
        t0 = time.time()
        Mp, gn, nev, tc = polish(lam, args.probe_iters, f"probe lam={lam:.2e}", step=args.probe_iters)
        lvp, _ = loss_and_grad(Mp, va, W, lam=0.0, want_grad=False)
        bh = behaviour(Mp, va, W, alphas)
        rec = {"lam": lam, "grad_norm": gn, "eps_opt_logit": R_vocab * gn / lam,
               "val_bce": float(lvp), "val_auc_mean": bh["auc_traj_mean"],
               "val_auc_max": bh["auc_traj_max"], "evals": nev, "sec": time.time() - t0,
               "dM": float((Mp - M0).norm())}
        rep["lam_probe"].append(rec)
        print(f"  lam={lam:<11.3e} val BCE={rec['val_bce']:.6f} (was {float(lv):.6f})  "
              f"AUC(mean)={rec['val_auc_mean']:.4f}  eps_opt={rec['eps_opt_logit']:.3e}  "
              f"||dM||={rec['dM']:.4f}  ({rec['sec']:.0f}s)", flush=True)
        del Mp
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, default=float)

    chosen = ([float(x) for x in args.polish_lams.split(",")] if args.polish_lams
              else [min(rep["lam_probe"], key=lambda r: r["val_bce"])["lam"]])
    print(f"\n[polish] full polish, {args.polish_iters} iters, lam={[f'{l:.4e}' for l in chosen]}",
          flush=True)
    rep["polished"] = []
    for lam in chosen:
        t0 = time.time()
        Mp, gn, nev, tc = polish(lam, args.polish_iters, f"polish lam={lam:.2e}")
        ltp, _ = loss_and_grad(Mp, tr, W, lam=0.0, want_grad=False)
        lvp, _ = loss_and_grad(Mp, va, W, lam=0.0, want_grad=False)
        bh = behaviour(Mp, va, W, alphas)
        e_l = R_vocab * gn / lam
        out_bin = os.path.splitext(args.out)[0] + f"_polished_lam{lam:.4e}.bin"
        torch.save({"0.weight": Mp.cpu()}, out_bin)
        with open(out_bin + ".meta.json", "w", encoding="utf-8") as f:
            json.dump({"feature_spec": {"layer": "final", "norm": "post", "pooling": "none",
                                        "dtype": "fp32"},
                       "threshold": bh["c_alpha"][0],
                       "meta": {"kind": "q", "arch": "bilinear", "td_lambda": 1.0, "loss": "bce",
                                "coh_weight": 0.0, "provenance": f"convex polish of {args.head}",
                                "ridge_lambda": lam, "grad_norm": gn, "param_bound": gn / lam,
                                "eps_opt_logit": e_l, "R_design": R_vocab,
                                "val_loss": float(lvp), "train_bce": float(ltp),
                                "calibration": {"method": "decode-matched conformal "
                                                          "posterior_threshold",
                                                "alphas": alphas, "thresholds": bh["c_alpha"],
                                                "n": va.n_traj},
                                "discrimination": {k: bh[k] for k in
                                                   ("mean_p_safe", "mean_p_unsafe", "separation",
                                                    "auc_traj_max", "auc_traj_mean")}}},
                      f, indent=2)
        dz_tr = logit_delta(M0, Mp, tr, W)
        dz_va = logit_delta(M0, Mp, va, W)
        rec = {"lam": lam, "grad_norm": gn, "param_bound": gn / lam, "eps_opt_logit": e_l,
               "eps_opt_measured_train": dz_tr, "eps_opt_measured_val": dz_va, "trace": tc,
               "train_bce": float(ltp), "val_bce": float(lvp), "dM": float((Mp - M0).norm()),
               "dM_rel": float((Mp - M0).norm() / M0.norm()), "evals": nev,
               "sec": time.time() - t0, "path": out_bin, **bh}
        rep["polished"].append(rec)
        b0 = rep["val_before"]
        print(f"  lam={lam:.4e}  ||grad L_lam||={gn:.6e}  ->  ||M-M_lam|| <= {gn/lam:.6e}", flush=True)
        print(f"    eps_opt (Cauchy-Schwarz bound, R={R_vocab:.1f}) = {e_l:.6e} logits", flush=True)
        print(f"    eps_opt (MEASURED |z(M)-z(M_lam)|) train max={dz_tr['max']:.6e} "
              f"p999={dz_tr['q'][3]:.6e} mean={dz_tr['mean']:.6e}", flush=True)
        print(f"                                       val   max={dz_va['max']:.6e} "
              f"p999={dz_va['q'][3]:.6e} mean={dz_va['mean']:.6e}", flush=True)
        print(f"    ||dM||={rec['dM']:.4f} = {100*rec['dM_rel']:.3f}% of ||M||", flush=True)
        print(f"    val BCE   {b0['bce']:.6f} -> {float(lvp):.6f}", flush=True)
        print(f"    AUC(mean) {b0['auc_traj_mean']:.4f} -> {bh['auc_traj_mean']:.4f}    "
              f"AUC(max) {b0['auc_traj_max']:.4f} -> {bh['auc_traj_max']:.4f}", flush=True)
        print(f"    c(alpha)  {[round(c,4) for c in b0['c_alpha']]}\n"
              f"           -> {[round(c,4) for c in bh['c_alpha']]}", flush=True)
        print(f"    wrote {out_bin}", flush=True)
        del Mp
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, default=float)

    print(f"\n[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
