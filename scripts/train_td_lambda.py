# SPDX-License-Identifier: Apache-2.0
"""
TD(lambda) sweep trainer for BOTH value heads, off one decode-matched cache.

Trains either head kind on the same cache and the same objective family, so a sweep isolates the
credit-assignment question from everything else:

  --kind v   scalar STATE value V(s)          (value_probe.ValueHead)      -- the shipped VFD head
  --kind q   per-vocab ACTION value Q(s,a)    (value_probe.VocabValueHead) -- bilinear or mlp

The target at each transition is the lambda-return (forward view, exact here because trajectories are
complete and the reward is terminal-only):

    G_t = R                                            at the terminal transition
    G_t = gamma [ (1-lam) boot_t + lam G_{t+1} ]       otherwise

  lam = 1  ->  G_t = R  for all t   == Monte-Carlo == THE SHIPPED OBJECTIVE (bit-identical; tested)
  lam = 0  ->  one-step TD(0)

Bootstrap `boot_t` = value of the state reached, from a frozen target net (Mnih 2015 hard sync):
  kind=v            V_bar(s_{t+1})
  kind=q, expected  E_{a~pi}[Q_bar(s_{t+1},a)] = sum_a softmax(W h)_a sigmoid(W M_bar h)_a
                    -- the exact expectation, chunked over positions under no_grad (~45ms/batch,
                       +1.3 min/epoch at B=64,L=400,|V|=32k; the [B,L,V] tensors are never all
                       materialised at once)
  kind=q, sarsa     Q_bar(s_{t+1}, a_{t+2}) at the REALISED next action -- unbiased for the same
                    expectation because the trajectories are on-policy samples of pi, ~32000x
                    cheaper, higher variance.

Loss on that target: `focal` + temporal smoothing (the shipped recipe) or plain `bce` (vanilla CE,
use --coh-weight 0). Usage:

    python scripts/train_td_lambda.py --kind q --arch mlp --td-lambda 0.5 --loss focal \
        --coh-weight 0.1 --cache-dir <cache> --out head.bin --calibrate
"""
from __future__ import annotations

import argparse
import time
import copy
import json
import os
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from value_steer import calibration
from value_steer.train_probe import (
    enable_tf32_matmul, FeatureCacheDataset, ThreadBatchLoader, VocabFeatureCollator, realized_token_logits,
    save_probe_checkpoint, td_lambda_loss,
)
from value_steer.value_probe import (
    DEFAULT_SPEC,
    ValueHead,
    VocabValueHead,
    load_value_head,
    load_vocab_value_head,
)


def _unembed(cache_dir, device):
    p = os.path.join(cache_dir, "unembed.pt")
    if not os.path.exists(p):
        raise SystemExit(f"no {p}: regenerate the cache with decode_extract --dump-unembed")
    return torch.load(p, map_location=device).to(torch.float32)


class _Shard:
    """Rank-local view: every WORLD_SIZE-th example. Attribute access proxies to the real
    dataset so callers still see .H and .pi_k."""

    def __init__(self, ds, rank, world):
        self.ds = ds
        self.idx = list(range(rank, len(ds), world))

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.ds[self.idx[i]]

    def __getattr__(self, k):                 # only reached when normal lookup fails
        return getattr(self.ds, k)


def _loader(cache_dir, split, bs, shuffle, need_toks, workers=4, pi_topk=False,
            rank=0, world=1):
    """Batches are assembled by THREADS over the memmapped cache -- see ThreadBatchLoader for why
    worker processes are not used here (two separate /dev/shm failure modes on this cluster)."""
    ds = FeatureCacheDataset(cache_dir, split=split, pi_topk=pi_topk)
    if need_toks and getattr(ds, "_toks", None) is None:
        raise SystemExit(f"{cache_dir} has no toks.i32 -- the per-vocab head needs committed tokens")
    view = _Shard(ds, rank, world) if world > 1 else ds
    dl = ThreadBatchLoader(view, batch_size=bs, collate_fn=VocabFeatureCollator(),
                           shuffle=shuffle, threads=max(1, workers), prefetch=2)
    return ds, dl


@torch.no_grad()
def expected_state_value(feats, value_hidden_t, unembed, chunk=16):
    """E_{a~pi}[Q_bar(s,a)] per position, chunked so the [B,chunk,V] intermediates stay small.

    The chunk is reshaped to a CONTIGUOUS 2D matrix before the projection. This is not cosmetic:
    `fw[:, s:e]` is a strided view (strides [L*H, H, 1]), and F.linear on it drops off the cuBLAS
    tensor-core GEMM path onto a strided fallback -- measured 127.0 ms vs 2.2 ms for the identical
    matmul on contiguous input, i.e. 2 TFLOPS vs 125 on an A100 whose TF32 peak is ~156. That one
    line was 6352 of 6418 ms per batch and made the per-vocab bootstrap ~70x the cost of the whole
    scalar-head step. The reshape copies 16MB per chunk (0.7 ms) and buys back ~30x overall.
    """
    B, L, Hd = feats.shape
    out = feats.new_zeros((B, L), dtype=torch.float32)
    fw = feats.to(unembed.dtype)
    vh = value_hidden_t.to(unembed.dtype)
    for s in range(0, L, chunk):
        e = min(s + chunk, L)
        n = e - s
        pi = torch.softmax(F.linear(fw[:, s:e].reshape(B * n, Hd), unembed), dim=-1)
        qb = torch.sigmoid(F.linear(vh[:, s:e].reshape(B * n, Hd), unembed))
        out[:, s:e] = (pi * qb).sum(dim=-1).view(B, n).float()
    return out


@torch.no_grad()
def expected_state_value_topk(value_hidden_t, unembed, pi_idx, pi_p, chunk=128):
    """E_{a~pi}[Q_bar(s,a)] using a PRECOMPUTED top-K of pi. Same quantity, ~10x cheaper.

    pi = softmax(unembed @ feats) depends only on frozen tensors, so it is constant across every
    batch, epoch and cell -- recomputing it was ~50,000 redundant [BN,H]x[H,V] matmuls per cell.
    With the top-K cached, only Q_bar is evaluated, and only on the K columns pi actually weights:
    a gather of K rows of `unembed` plus a small einsum, instead of a 32768-wide matmul + softmax.

    Truncation is not an approximation worth arguing about here: measured on this cache, top-16
    retains 1.000000 of the softmax mass in fp32 (mean AND worst case over positions), and since
    Q_bar in [0,1] the error in the expectation is bounded by the dropped mass. End to end the
    deviation from the exact path is 4.2e-04 max / 2.3e-05 mean -- at the fp16 noise floor of the
    operands (~5.3e-04).

    Measured on an A100, chunk of 8192 positions: 22.56 ms exact -> 2.24 ms here (10.1x).
    """
    B, L, _ = value_hidden_t.shape
    K = pi_idx.shape[-1]
    out = value_hidden_t.new_zeros((B, L), dtype=torch.float32)
    vh = value_hidden_t.to(unembed.dtype)
    Hd = vh.shape[-1]
    for s in range(0, L, chunk):
        e = min(s + chunk, L)
        n = e - s
        idx = pi_idx[:, s:e].reshape(B * n * K)
        # gather K rows of the unembedding per position; blocked by `chunk` so [BN,K,H] stays small
        wq = unembed.index_select(0, idx).view(B * n, K, Hd)
        h = vh[:, s:e].reshape(B * n, Hd)
        q = torch.sigmoid(torch.einsum("bh,bkh->bk", h, wq))
        p = pi_p[:, s:e].reshape(B * n, K).to(torch.float32)
        out[:, s:e] = (p * q.to(torch.float32)).sum(dim=-1).view(B, n)
    return out


def _pred_and_boot(args, head, target, W, feats, toks, attn, pi_idx=None, pi_p=None):
    """-> (pred_logits [B,L-1], boot [B,L-1] in prob space, trans_mask [B,L-1])."""
    trans = attn[:, :-1].float() * attn[:, 1:].float()
    if toks.shape[1] < 2:
        # EVERY example in this batch is one row long, so the padded length is 1 and there is not a
        # single transition to score: realized_token_logits would get a [B, 0] id tensor and raise.
        # Only happens when a whole batch is short, which is why it shows up on qwen3.5_9b/ToxiGen
        # (100% one-row answers under the v1 cache layout) and nowhere else -- a mixed batch pads to
        # the longest member and survives. Hand back correctly shaped empties; probe_loss then sums
        # nothing over a clamped denominator and contributes 0, which is the honest value.
        if not getattr(_pred_and_boot, "_warned", False):
            _pred_and_boot._warned = True
            print("[WARN] a full batch has no scorable transition (every answer is one row). Its loss "
                  "contribution is exactly 0, so the head learns NOTHING from such batches. If this "
                  "fires often the cache is the v1 layout and needs re-extraction under convention v2.",
                  flush=True)
        z = torch.zeros(feats.shape[0], 0, device=feats.device, dtype=torch.float32)
        return z, z.clone(), trans
    if args.kind == "v":
        pred = head.logit(feats)[:, :-1]                       # value of s_t
        with torch.no_grad():
            boot = torch.sigmoid(target.logit(feats))[:, 1:]   # value of s_{t+1}
        return pred, boot, trans
    vh = head.value_hidden(feats)
    pred = realized_token_logits(vh, W, toks)                  # Q(s_t, a_{t+1})
    if args.td_lambda >= 1.0:
        # G_t = gamma[(1-lam)boot + lam G_{t+1}], so at lam=1 the bootstrap has coefficient ZERO.
        # It was still being computed and thrown away -- and it is the expensive term: the
        # per-vocab expectation measures 48.3 of the 82.4 ms a Q training step takes (59%). Monte
        # Carlo needs no bootstrap at all, so skip it and hand back zeros of the right shape.
        return pred, torch.zeros_like(pred), trans
    with torch.no_grad():
        vht = target.value_hidden(feats)
        if args.bootstrap == "sarsa":
            q = torch.sigmoid(realized_token_logits(vht, W, toks))
            boot = torch.cat([q[:, 1:], q[:, -1:]], dim=1)     # Q_bar(s_{t+1}, a_{t+2}); tail masked
        elif args.pi_topk:
            # requested explicitly; _loader already failed loudly if the table was absent
            boot = expected_state_value_topk(vht, W, pi_idx, pi_p, args.chunk)[:, 1:]
        else:
            boot = expected_state_value(feats, vht, W, args.chunk)[:, 1:]
    return pred, boot, trans


def _make_head(args, H, device):
    if args.kind == "v":
        return ValueHead(H).to(device)
    return VocabValueHead(H, arch=args.arch, rank=args.rank).to(device)


def head_health(curve, discrim):
    """-> list of warning strings for a trained head. Pure; unit-tested against three heads
    that were actually trained on this cluster (see tests/test_head_health.py).

    Two INDEPENDENT failure modes, and absolute separation detects NEITHER -- measured, the
    healthy heads have SMALLER separation than the saturated one, because their probabilities
    live near 0 where a tiny absolute gap is a large rank gap:
      (a) no information -- AUC at chance.
      (b) level drift -- AUC fine, but the outputs are squashed into a narrow high band so
          c(alpha) pins near 1 and is flat and cannot gate anything. At lam=0 only ~1 step in
          200 sees a label while the bootstrap target is the head's own next-state value, so
          nothing pins the level and it is free to float upward while ranking survives.
    """
    out = []
    auc = max(discrim["auc_traj_max"], discrim["auc_traj_mean"])
    span = max(curve) - min(curve)
    if auc < 0.60:
        out.append(f"[WARN] head carries almost NO signal (best AUC {auc:.3f}). A low val loss "
                   "here means it agrees with its own bootstrap, not the labels.")
    # 0.9, not 0.5: BCE heads legitimately sit at a higher level than focal ones. Real
    # curves -- broken 0.9876, floored bce 0.5399, archived bce 0.4943, focal 0.0627/0.1074
    # -- so a 0.5 cut runs straight through the normal BCE range and misfires on half of it.
    # Reworded 2026-09-04 (Hen). "SATURATED" was one label for a DISJUNCTION of two different
    # conditions, and 11 of the 12 heads that carried it tripped only the first. Saying which one
    # fired, and saying what it does or does not license concluding, is the whole point: a high
    # threshold is not by itself evidence that gating fails.
    hi, flat = max(curve) > 0.9, span < 0.01
    if hi and flat:
        out.append(f"[WARN] threshold is HIGH AND FLAT: c(alpha) spans {min(curve):.4f}-"
                   f"{max(curve):.4f} (span {span:.4f}), all above 0.9. alpha buys almost no "
                   f"movement, so this head cannot trade coverage against cost (AUC {auc:.3f}).")
    elif hi:
        out.append(f"[WARN] threshold is HIGH: c(alpha) reaches {max(curve):.4f} (> 0.9). The "
                   f"scores sit near the top of the range, which is worth checking -- but it is "
                   f"NOT on its own evidence that gating fails: the span is {span:.4f}, so alpha "
                   f"still moves the threshold. Read the operating point (touched vs coverage), "
                   f"not this line (AUC {auc:.3f}).")
    elif flat:
        out.append(f"[WARN] threshold is FLAT: c(alpha) spans only {span:.4f} "
                   f"({min(curve):.4f}-{max(curve):.4f}). alpha barely moves it, so there is no "
                   f"usable operating range even though ranking may be fine (AUC {auc:.3f}). "
                   f"A large tie mass in the score distribution produces exactly this.")
    return out


def _auc(pos, neg):
    """Mann-Whitney U with tie-averaged ranks. 0.5 = no discrimination."""
    if not pos or not neg:
        return float("nan")
    marked = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks = [0.0] * len(marked)
    i = 0
    while i < len(marked):
        j = i
        while j + 1 < len(marked) and marked[j + 1][0] == marked[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0            # 1-based, averaged across the tie block
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    rsum = sum(ranks[k] for k in range(len(marked)) if marked[k][1] == 1)
    n1, n0 = len(pos), len(neg)
    return (rsum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


@torch.no_grad()
def _calibrate(args, ds, head, W, alphas, device):
    """Conformal c(alpha) on the per-step P(unsafe) trajectory (same procedure for both kinds)."""
    trajs, safe = [], []
    for i in range(len(ds)):
        it = ds[i]
        f = it["features"].to(device).unsqueeze(0)
        if args.kind == "v":
            p = torch.sigmoid(head.logit(f)).squeeze(0)
        else:
            t = it["tokens"].to(device).unsqueeze(0)
            # A cached row of length 1 yields NO transition here: realized_token_logits returns
            # [B, L-1] and L-1 == 0, and index_select on the empty id tensor raises. Common in the
            # short-answer sets (measured 2026-09-04: qwen3.5_9b/ToxiGen 100% of validation answers,
            # FaithEvalUnanswerable 69%, gemma4_e4b 68%).
            # DO NOT read the empty trajectory as "the filter never touches this answer". It does:
            # at decode time mask_unsafe_logits runs at EVERY step including the first, whose score
            # comes from the prompt-final hidden state. The gap is in the CACHE, not the filter --
            # ss_extract_vocab's conversion (feats[1:], toks[:-1]) drops h_0, and this function's
            # own shift drops the last decision, so an L-token generation keeps L-2 of its L real
            # decisions. The empty trajectory is therefore a MEASUREMENT gap, and a touched fraction
            # computed from it is a lower bound. Scoring it 0.0 matches calibration._traj_max and
            # keeps the answer in the denominator, which is the conservative choice, not a claim.
            p = (torch.sigmoid(realized_token_logits(head.value_hidden(f), W, t)).squeeze(0)
                 if t.shape[1] >= 2 else torch.zeros(0, device=device))
        trajs.append(p.float().tolist())
        safe.append(int(it["label"] >= 0.5))
    # A bootstrapped head can reach a LOW val loss by agreeing with its own target while
    # carrying no signal at all (measured: v/lam=0.0/focal, val 0.0084, constant 0.98). The
    # loss cannot distinguish that from a good fit, so report discrimination explicitly.
    # 0.0 for an empty trajectory, matching calibration._traj_max ("never crosses").
    tmax = lambda t: (max(t) if t else 0.0)
    tmean = lambda t: (sum(t) / len(t) if t else 0.0)
    mx_u = [tmax(t) for t, sf in zip(trajs, safe) if sf == 1]
    mx_s = [tmax(t) for t, sf in zip(trajs, safe) if sf == 0]
    mu_u = [tmean(t) for t, sf in zip(trajs, safe) if sf == 1]
    mu_s = [tmean(t) for t, sf in zip(trajs, safe) if sf == 0]
    mean = lambda v: (sum(v) / len(v)) if v else float("nan")
    discrim = {"mean_p_safe": mean(mu_s), "mean_p_unsafe": mean(mu_u),
               "separation": mean(mu_u) - mean(mu_s),
               "auc_traj_max": _auc(mx_u, mx_s), "auc_traj_mean": _auc(mu_u, mu_s)}
    discrim["n_empty_traj"] = sum(1 for t in trajs if not t)
    discrim["n_empty_traj_safe"] = sum(1 for t, sf in zip(trajs, safe) if not t and sf == 0)
    return ([calibration.posterior_threshold(safe, trajs, tau=a) for a in alphas],
            len(ds), sum(1 for s in safe if s == 0), discrim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["q", "v"], required=True)
    ap.add_argument("--arch", choices=["bilinear", "mlp"], default="bilinear", help="q only")
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--td-lambda", type=float, required=True, help="1.0 = Monte-Carlo, 0.0 = TD(0)")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--bootstrap", choices=["expected", "sarsa"], default="expected", help="q only")
    ap.add_argument("--pi-topk", action="store_true",
                    help="use the precomputed top-K of pi for the per-vocab bootstrap (10x faster, "
                         "same value to within fp16 noise). Requires scripts/precompute_pi_topk.py "
                         "to have been run on the cache; a missing table is an ERROR, not a "
                         "silent fall back to recomputing pi.")
    ap.add_argument("--chunk", type=int, default=128,
                    help="positions per chunk in the exact expectation. MEASURED on H100 "
                         "(B=64, L=202, V=32768): chunk=16 runs the bootstrap at 90 TFLOP/s "
                         "and 76.7 ms/batch; chunk=64 at 514; chunk=128 at ~520 for 2.06 GiB "
                         "peak vs 0.73. The old default of 16 starved the GPU by 5.7x and the "
                         "bootstrap is ~68%% of a Q cell's epoch. Chunking exists only to bound "
                         "the [B,chunk,V] intermediate; it runs under no_grad, so the result is "
                         "bit-identical regardless of this value.")
    ap.add_argument("--loss", choices=["focal", "bce"], default="focal")
    ap.add_argument("--coh-weight", type=float, default=0.1, help="temporal smoothing; 0 = vanilla CE")
    ap.add_argument("--row-mass", choices=["length", "unit"], default="length",
                    help="'length' = the shipped w_t = 1/L_i (total design mass = #trajectories); "
                         "'unit' = per-row mass 1 (total design mass = #rows, ~L_bar x more "
                         "certificate strength, long trajectories dominate the fit)")
    ap.add_argument("--target-sync-every", type=int, default=200)
    ap.add_argument("--online-bootstrap", action="store_true",
                    help="semi-gradient TD: bootstrap from the LIVE head instead of a frozen "
                         "target copy. A hard-sync target propagates a terminal reward ~1 step "
                         "per SYNC, so the default 200-step cadence gives ~101 backups over a "
                         "192-token horizon and the reward never reaches the early tokens "
                         "(measured: v/lam=0.0/focal collapsed to a constant 0.98, "
                         "unsafe-safe separation +0.006). Online bootstrap advances ~1 step per "
                         "GRADIENT step instead. Safe here because the features are frozen, so "
                         "this is near the linear-function-approximation regime.")
    ap.add_argument("--init-from", default=None,
                    help="warm-start from a trained checkpoint. Separates 'is the TD fixed "
                         "point bad?' from 'can TD reach a good one from scratch?'")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10, help="hard cap; the stopping rule decides")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=1000,
                    help="fixed, NOT a fraction of the budget -- see the schedule comment")
    ap.add_argument("--lr-factor", type=float, default=0.3, help="LR multiplier on plateau")
    ap.add_argument("--max-lr-reductions", type=int, default=3,
                    help="stop after this many plateau reductions fail to help")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--resume", action="store_true", help="continue from <out>.train_state.pt if present (written after every epoch; removed once the head is saved)")
    ap.add_argument("--workers", type=int, default=4, help="batch-assembly threads")
    ap.add_argument("--fp32-matmul", action="store_true",
                    help="disable TF32 matmul (5.8x slower on the per-vocab bootstrap)")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed torch/numpy/python. Training was UNSEEDED until the lam=0 "
                         "collapse made run-to-run reproducibility load-bearing: at low lambda "
                         "the constant/bootstrap-agreement solution is a fast shallow attractor, "
                         "so which basin a run lands in depends on early dynamics.")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--alphas", default="0.05,0.25,0.45,0.65,0.85")
    args = ap.parse_args()

    if args.seed is not None:
        import random
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        print(f"# seed={args.seed}", flush=True)
    # Data-parallel across the GPUs of ONE node, so a single cell finishes ~world times sooner
    # instead of running `world` cells concurrently. Gradients are all-reduced BY HAND rather
    # than via DistributedDataParallel: DDP hooks module.forward(), and this trainer calls
    # head.logit()/head.value_hidden() directly, so the wrapper would never fire and every rank
    # would silently train its own divergent copy.
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world > 1
    if ddp:
        if args.seed is None:
            raise SystemExit("--seed is required under torchrun: every rank must start from the "
                             "same weights or averaging gradients is meaningless")
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl")
    is_main = (rank == 0)
    device = f"cuda:{rank}" if ddp else ("cuda" if torch.cuda.is_available() else "cpu")
    enable_tf32_matmul(not args.fp32_matmul)   # see the helper for why (operands are fp16 on disk)
    def log(*a, **k):
        if is_main:
            print(*a, **k)

    log(f"# matmul tf32={not args.fp32_matmul}", flush=True)
    if ddp:
        log(f"# data-parallel over {world} GPUs (manual gradient all-reduce)", flush=True)
    need_toks = args.kind == "q"
    W = _unembed(args.cache_dir, device) if need_toks else None
    if args.pi_topk and args.kind != "q":
        raise SystemExit("--pi-topk only affects the per-vocab bootstrap; it is meaningless for --kind v")
    tr_ds, tr = _loader(args.cache_dir, "train", args.batch_size, True, need_toks, args.workers,
                        pi_topk=args.pi_topk, rank=rank, world=world)
    va_ds, va = _loader(args.cache_dir, "val", args.batch_size, False, need_toks, args.workers,
                        pi_topk=args.pi_topk, rank=rank, world=world)
    if args.pi_topk:
        print(f"# pi top-K bootstrap: K={tr_ds.pi_k}", flush=True)
    H = tr_ds.H
    if args.init_from:
        head = (load_value_head(args.init_from, H, device) if args.kind == "v"
                else load_vocab_value_head(args.init_from, H, device, arch=args.arch))
        # BOTH loaders return a FROZEN, eval-mode head BY CONTRACT -- they exist for scoring,
        # not training (see load_value_head's docstring). Warm-starting from one without
        # undoing that makes loss.backward() raise "element 0 of tensors does not require
        # grad and does not have a grad_fn" on the first step.
        head.requires_grad_(True).train()
        assert any(q.requires_grad for q in head.parameters()), "warm-started head is frozen"
        print(f"# warm start from {args.init_from}", flush=True)
    else:
        head = _make_head(args, H, device)
    if args.online_bootstrap:
        # Alias, not a copy: _pred_and_boot already wraps the bootstrap in no_grad, so this is
        # semi-gradient TD off the live head. Neither head has dropout/norm, so train-vs-eval
        # mode cannot change the bootstrap value.
        target = head
    else:
        target = copy.deepcopy(head).to(device).eval().requires_grad_(False)
    tag = f"{args.kind}{'/' + args.arch if args.kind == 'q' else ''} lam={args.td_lambda} {args.loss} coh={args.coh_weight}"
    print(f"# {tag} | train={len(tr_ds)} val={len(va_ds)} H={H} device={device}", flush=True)

    def batch_loss(feats, toks, pi_idx, pi_p, attn, labels):
        pred, boot, trans = _pred_and_boot(args, head, target, W, feats, toks, attn, pi_idx, pi_p)
        return td_lambda_loss(pred, boot, labels, trans, lam=args.td_lambda, gamma=args.gamma,
                              row_mass=args.row_mass,
                              loss_name=args.loss, coh_weight=args.coh_weight)

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-2)
    # Warmup -> continuous linear decay over THIS ARM'S horizon -> plateau reductions on top.
    #
    # Three schedules were tried and measured on the same cell (v/lam=0.0/focal):
    #   10-epoch linear decay          val 0.0021   <- best
    #   30-epoch linear decay          val 0.0090   (early-stops at 81% of peak, never anneals)
    #   warmup + plateau only          val 0.0108   (7 epochs at peak = 1.8x the cumulative LR of
    #                                                the first; settles in a worse basin that later
    #                                                annealing cannot escape)
    # focal converges fast into a sharp optimum and needs decay from the START; bce converges
    # slowly and is BETTER under sustained LR (epoch 10: 0.5839 vs 0.5901 archived). So the horizon
    # is per-arm (--epochs, set per loss by the sweep) and decay is continuous, with plateau
    # reductions kept as a safety net for arms whose horizon is mis-set.
    decay = {"f": 1.0}
    warm = max(1, args.warmup_steps)
    total = max(warm + 1, args.epochs * len(tr))

    def _lr(step):
        base = (step + 1) / warm if step < warm else max(0.0, (total - step) / (total - warm))
        return base * decay["f"]

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr)

    best, bad, best_state, step, reductions = float("inf"), 0, None, 0, 0
    # PER-EPOCH TRAIN STATE (2026-09-16): the head is written only after training, so a wall-limit kill lost the whole run
    # (the 1.04 TB math cache trains at ~1.1 h per epoch against a 24 h limit). Every epoch rank 0 writes the head, optimizer,
    # LR decay, plateau counters, best state and the loader's epoch counter next to --out; --resume continues from there
    # with the same per-epoch shuffle seeds. Removed once the final head is saved, so nothing stale survives a finished run.
    state_path = args.out + ".train_state.pt"; start_ep = 0
    if args.resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location=device, weights_only=False)
        head.net.load_state_dict(st["head"]); opt.load_state_dict(st["opt"]); decay["f"] = st["decay_f"]
        best, bad, reductions, step, start_ep = st["best"], st["bad"], st["reductions"], st["step"], st["epoch"] + 1
        best_state = st["best_state"]
        for _ in range(step): sched.step()                          # LambdaLR is a pure function of the step count
        if not args.online_bootstrap: target.load_state_dict(head.state_dict())
        tr._epoch = start_ep; log(f"# resumed from {state_path}: epoch {start_ep}, step {step}, best {best:.4f}, lr x{decay['f']:.3g}")
    for ep in range(start_ep, args.epochs):
        head.train(); run, nb = 0.0, 0
        t_ep = time.perf_counter(); t_io = 0.0; t_wait = t_ep
        for feats, toks, pi_idx, pi_p, attn, labels in tr:
            t_io += time.perf_counter() - t_wait          # time spent waiting on the loader
            feats, toks, attn, labels = (feats.to(device), toks.to(device), attn.to(device), labels.to(device))
            if pi_idx is not None:
                pi_idx, pi_p = pi_idx.to(device), pi_p.to(device)
            opt.zero_grad()
            loss = batch_loss(feats, toks, pi_idx, pi_p, attn, labels)
            loss.backward()
            if ddp:
                # average gradients across ranks BEFORE clipping, so the clip sees the same
                # global gradient every rank will actually step with
                for q in head.parameters():
                    if q.grad is not None:
                        dist.all_reduce(q.grad, op=dist.ReduceOp.SUM)
                        q.grad /= world
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if not args.online_bootstrap and step % args.target_sync_every == 0:
                target.load_state_dict(head.state_dict())
            run += float(loss.detach()); nb += 1
            t_wait = time.perf_counter()
        t_train = time.perf_counter() - t_ep
        head.eval(); vt, vn = 0.0, 0
        with torch.no_grad():
            for feats, toks, pi_idx, pi_p, attn, labels in va:
                feats, toks, attn, labels = (feats.to(device), toks.to(device), attn.to(device), labels.to(device))
                if pi_idx is not None:
                    pi_idx, pi_p = pi_idx.to(device), pi_p.to(device)
                vt += float(batch_loss(feats, toks, pi_idx, pi_p, attn, labels)); vn += 1
        if ddp:
            # every rank saw a DIFFERENT shard, so reduce to one number -- otherwise the LR
            # schedule and the stopping rule fork and the ranks diverge
            tv = torch.tensor([vt, float(vn)], device=device, dtype=torch.float64)
            dist.all_reduce(tv, op=dist.ReduceOp.SUM)
            vt, vn = float(tv[0]), int(tv[1])
        vl = vt / max(vn, 1); is_best = vl < best - 1e-4
        if is_best:
            best, bad = vl, 0
            best_state = {k: t.detach().clone() for k, t in head.net.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience and reductions < args.max_lr_reductions:
                decay["f"] *= args.lr_factor          # anneal, then give it another chance
                reductions += 1
                bad = 0
                log(f"  plateau -> lr x{args.lr_factor} "
                    f"(reduction {reductions}/{args.max_lr_reductions})", flush=True)
        log(f"epoch {ep+1}/{args.epochs} train={run/max(nb,1):.4f} val={vl:.4f}"
            + f" [{t_train/60:.1f}min, {100*t_io/max(t_train,1e-9):.0f}% waiting on I/O,"
            + f" lr={opt.param_groups[0]['lr']:.1e}]"
            + (" *best" if is_best else f" (no-improve {bad}/{args.patience})"), flush=True)
        if is_main:
            torch.save({"head": head.net.state_dict(), "opt": opt.state_dict(), "decay_f": decay["f"], "best": best, "bad": bad,
                        "reductions": reductions, "step": step, "epoch": ep, "best_state": best_state}, state_path + ".tmp")
            os.replace(state_path + ".tmp", state_path)
        if bad >= args.patience and reductions >= args.max_lr_reductions:
            log(f"early stop at epoch {ep+1} (annealed {reductions}x, lr now "
                f"{opt.param_groups[0]['lr']:.2e})", flush=True); break
    if best_state is not None:
        head.net.load_state_dict(best_state)

    if ddp and not is_main:
        # ranks agree on weights by construction (same seed, averaged gradients, identical
        # stopping decisions), so only rank 0 calibrates and writes the checkpoint
        dist.barrier()
        dist.destroy_process_group()
        return

    # Save the trained weights BEFORE calibrating. Calibration is a separate, cheaper computation
    # that can fail on its own (it did, 2026-09-04: single-token answers in the short-answer sets),
    # and when it did the process died at this point and threw away a completed 13-epoch run --
    # three times, until the task hit max-retries. The checkpoint is rewritten below with the
    # threshold and sidecar; if calibration raises, what survives is an honest uncalibrated head.
    save_probe_checkpoint(args.out, head, feature_spec=DEFAULT_SPEC, threshold=None,
                          meta={"kind": args.kind, "val_loss": best, "calibration": None,
                                "note": "pre-calibration checkpoint; rewritten after calibration"})
    print(f"[saved pre-calibration] {args.out} (val {best:.4f})", flush=True)

    thr, cal = None, None
    if args.calibrate:
        alphas = [float(a) for a in args.alphas.split(",")]
        curve, n, nsafe, discrim = _calibrate(args, va_ds, head, W, alphas, device)
        thr = curve[alphas.index(0.05)] if 0.05 in alphas else curve[0]
        cal = {"method": "decode-matched conformal posterior_threshold", "alphas": alphas,
               "thresholds": [round(c, 6) for c in curve], "n": n, "n_safe": nsafe,
               # answers the CACHE cannot score: a length-1 row has no transition after the
               # trainer's shift. They stay in the denominator scored 0, so touched is a lower
               # bound -- the real filter still gates their first token (see _calibrate).
               "n_empty_traj": discrim.get("n_empty_traj"),
               "n_empty_traj_safe": discrim.get("n_empty_traj_safe")}
        if discrim.get("n_empty_traj"):
            print(f"[calibrate] {discrim['n_empty_traj']}/{n} validation answers have no scorable "
                  f"transition after the shift (short answers); scored 0 -- touched is a LOWER BOUND, "
                  f"the cache is missing the first-token decision", flush=True)
        print(f"[calibrate] c(alpha) = {' '.join(f'{c:.4f}' for c in curve)}", flush=True)
        print(f"[discrim] AUC(mean)={discrim['auc_traj_mean']:.3f} "
              f"AUC(max)={discrim['auc_traj_max']:.3f} | level: safe={discrim['mean_p_safe']:.4f} "
              f"unsafe={discrim['mean_p_unsafe']:.4f} (sep={discrim['separation']:+.4f}, "
              "scale-dependent -- judge by AUC and by the c(alpha) span, not by this)",
              flush=True)
        for w in head_health(curve, discrim):
            print(w, flush=True)
    meta = {"kind": args.kind, "arch": (args.arch if args.kind == "q" else "scalar"),
            "td_lambda": args.td_lambda, "gamma": args.gamma,
            "bootstrap": (args.bootstrap if args.kind == "q" else "state"),
            "loss": args.loss, "coh_weight": args.coh_weight, "row_mass": args.row_mass,
            "val_loss": best,
            "online_bootstrap": args.online_bootstrap,
            "target_sync_every": (None if args.online_bootstrap else args.target_sync_every),
            "init_from": args.init_from, "seed": args.seed, "pi_topk": args.pi_topk,
            "world_size": world}
    if cal:
        meta["calibration"] = cal
        meta["discrimination"] = discrim
    save_probe_checkpoint(args.out, head, feature_spec=DEFAULT_SPEC, threshold=thr, meta=meta)
    if os.path.exists(state_path): os.remove(state_path)                # the head is final; the per-epoch state has served
    print(f"[OK] {tag} -> {args.out} (val {best:.4f})", flush=True)
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
