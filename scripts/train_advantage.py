# SPDX-License-Identifier: Apache-2.0
"""Train the centered additive-advantage head (see additive-advantage-conditioning-spec.md).

Deviations from the spec, all forced by the existing pipeline and chosen to keep the CURRENT setup
authoritative (the spec defers to it where they disagree):

* **The prompt region is included** (spec 3): the running value accumulates token by token from the
  first prompt token, V(x_t0) = c + sum_{t<t0} A(x_t, a_t), with `c` a single global scalar. The
  generation cache holds decode states only, so prompt states come from a separate one-off capture
  (scripts/capture_prompt_states.py) -- cheap because every rollout of a prompt shares them (24
  here). Two consequences the spec calls out and this implements: prompt tokens are NOT sampled
  from pi, so they land on columns rollouts never supervise -> a TIGHTER increment clip applies
  before t0 (`--clip-a-prompt` < `--clip-a`); and nothing anchors the running sum before t0, so
  V(x_t0) is tracked by prompt-length bucket to detect drift.
* **Calibration is lambda-based, not conformal.** The head is lambda-free; one trained head serves
  the whole family and lambda is swept at eval, so there is no c(alpha) step here.
* **f_theta reuses VocabValueHead** (a trained H->H transform projected through the FROZEN
  lm_head), so the checkpoint schema, loader and feature contract are shared with every other head
  in the repo. The default is arch=mlp; its final layer is zero-initialised so f == 0 and hence
  q_0 == pi exactly at the start, the identity intervention spec 2 asks for.
* **Polarity: the cache is INVERTED relative to the spec, so labels are flipped here.** The spec
  defines S = 1 as SAFE with V estimating P(safe), but decode_extract writes `label` with
  "1 = undesirable, 0 = safe/good" (its own comment), and the observed corpus rate is 0.139 --
  the UNSAFE rate, against a base safe rate of ~0.86. So S = 1 - label.
  This matters more than a sign convention: the decoder tilts by h_lambda = 1 + (w-1)V with
  w = e^lambda > 1, which up-weights HIGH V. Train V on P(unsafe) and every lambda > 0 steers
  toward MORE unsafe output, while every log and loss curve looks healthy.

Centering is over pi's full support, which under top-p 0.9 is the ~7-token nucleus -- precomputed
by scripts/precompute_nucleus.py. That keeps the whole method to a handful of vocabulary columns.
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

from value_steer.advantage import (
    advantage_loss, centered_advantage, detach_prompt_sum, lambda_ceiling, origin_bce,
    prompt_origin, running_value,
)
from value_steer.train_probe import (
    enable_tf32_matmul, FeatureCacheDataset, ThreadBatchLoader,
)
from value_steer.value_probe import ValueHead, VocabValueHead


class NucleusCacheDataset(FeatureCacheDataset):
    """Generation cache + precomputed deployed-pi support, and (when present) the prompt region.

    A training example is the concatenation of three runs of transitions. The pairing is fixed by
    the capture: vfd_model_runner stores (committed_token, winner_hidden), where the hidden is the
    state AFTER consuming that token -- so feats[t] predicts toks[t+1], exactly as
    train_probe.realized_token_logits assumes.

      prompt     state prompt_feats[t], action prompt_toks[t+1]  for t in [0, Lp-1)
      junction   state prompt_feats[Lp-1], action gen_toks[0]    the prompt's last state
      generation state gen_feats[i],   action gen_toks[i+1]      for i in [0, Lg-1)

    The junction matters: without it the first generated token is never scored, and gen_feats[0]
    would be wrongly paired with gen_toks[0] (it is the state AFTER that token).
    """

    def __init__(self, cache_dir, split=None, use_prompt=True):
        super().__init__(cache_dir, split=split)
        if getattr(self, "_toks", None) is None:
            raise SystemExit(f"{cache_dir} has no toks.i32 -- needed to locate the realized token")
        for n in ("nucleus_off.i64", "nucleus_idx.i32", "nucleus_p.f32"):
            if not os.path.exists(os.path.join(cache_dir, n)):
                raise SystemExit(f"{cache_dir}/{n} missing -- run scripts/precompute_nucleus.py first")
        meta = json.load(open(os.path.join(cache_dir, "meta.json")))
        total = int(meta["total_rows"])
        self._off, self._nidx, self._np = self._open_nucleus(cache_dir, "nucleus", total)

        self.use_prompt = False
        pm = os.path.join(cache_dir, "prompt_meta.json")
        if use_prompt and os.path.exists(pm):
            pmeta = json.load(open(pm))
            ptot = int(pmeta["total_rows"])
            self._pfeat = np.memmap(os.path.join(cache_dir, "prompt_feats.f16"), dtype=np.float16,
                                    mode="r", shape=(ptot, int(pmeta["H"])))
            self._ptoks = np.memmap(os.path.join(cache_dir, "prompt_toks.i32"), dtype=np.int32,
                                    mode="r", shape=(ptot,))
            self._pindex = [json.loads(l) for l in
                            open(os.path.join(cache_dir, "prompt_index.jsonl"))]
            self._pmap = np.memmap(os.path.join(cache_dir, "prompt_map.i32"), dtype=np.int32,
                                   mode="r", shape=(int(pmeta["examples"]),))
            self._poff, self._pnidx, self._pnp = self._open_nucleus(
                cache_dir, "prompt_nucleus", ptot)
            self.use_prompt = True
        elif use_prompt:
            raise SystemExit(
                f"{cache_dir} has no prompt capture -- run scripts/capture_prompt_states.py, or "
                f"pass --no-prompt-region to accumulate from a constant instead (spec 3 wants the "
                f"prompt region; without it V(x_t0) cannot depend on the prompt)")

    @staticmethod
    def _open_nucleus(cache_dir, prefix, total):
        off = np.memmap(os.path.join(cache_dir, f"{prefix}_off.i64"), dtype=np.int64,
                        mode="r", shape=(total + 1,))
        n_ent = int(off[-1])
        idx = np.memmap(os.path.join(cache_dir, f"{prefix}_idx.i32"), dtype=np.int32,
                        mode="r", shape=(n_ent,))
        p = np.memmap(os.path.join(cache_dir, f"{prefix}_p.f32"), dtype=np.float32,
                      mode="r", shape=(n_ent,))
        return off, idx, p

    @staticmethod
    def _ragged(off, idx, p, o0, n):
        offs = np.asarray(off[o0:o0 + n + 1])
        return ([np.array(idx[a:b]) for a, b in zip(offs[:-1], offs[1:])],
                [np.array(p[a:b]) for a, b in zip(offs[:-1], offs[1:])])

    def __getitem__(self, i):
        it = super().__getitem__(i)
        r = self.index[i]
        o0, n = int(r["offset"]), int(r["length"])
        g_idx, g_p = self._ragged(self._off, self._nidx, self._np, o0, n)
        g_feat_all = it["features"].to(torch.float32)
        g_tok = it["tokens"][:n].to(torch.long)
        g_feat = g_feat_all[:n - 1]                 # states; the last has no next token
        g_act = g_tok[1:n]                          # actions: feats[t] -> toks[t+1]

        if not self.use_prompt:
            it.update(feats=g_feat, act=g_act, nuc_idx=g_idx[:n - 1], nuc_p=g_p[:n - 1],
                      is_prompt=torch.zeros(max(n - 1, 0)))
            return it

        pid = int(self._pmap[int(r["index"])])
        pr = self._pindex[pid]
        po, pl = int(pr["offset"]), int(pr["length"])
        # ALL Lp prompt states are transitions: the first Lp-1 act on the next prompt token, and
        # the last (the junction) acts on the FIRST generated token.
        p_idx, p_p = self._ragged(self._poff, self._pnidx, self._pnp, po, pl)
        p_feat = torch.from_numpy(np.array(self._pfeat[po:po + pl]).astype(np.float32))
        p_next = torch.from_numpy(np.array(self._ptoks[po + 1:po + pl]).astype(np.int64))
        p_act = torch.cat([p_next, g_tok[:1]], 0)          # ... then the junction action
        it.update(feats=torch.cat([p_feat, g_feat], 0),
                  act=torch.cat([p_act, g_act], 0),
                  nuc_idx=p_idx + g_idx[:n - 1], nuc_p=p_p + g_p[:n - 1],
                  is_prompt=torch.cat([torch.ones(pl), torch.zeros(max(n - 1, 0))], 0))
        return it


class AdvantageCollator:
    """-> feats [B,T,H], act [B,T], nucleus idx/p [B,T,K] + mask, is_prompt [B,T], valid, lengths, labels.

    The realized action is carried as a vocab id and its f value is gathered directly, NOT located
    inside the nucleus: prompt tokens are not sampled from pi and routinely fall outside its
    support (spec 3), so a slot lookup would silently mis-attribute their advantage.
    """

    def __call__(self, items):
        B = len(items)
        T = max(int(it["feats"].shape[0]) for it in items)
        # Pad to the batch's max support, but cap it: the deployed nucleus averages ~7 tokens and
        # the tail past a few hundred contributes negligible probability mass, while padding to it
        # would size the whole gather. Rows longer than the cap keep their highest-probability
        # entries (the support is stored in descending order) and are renormalised below.
        K = min(512, max(max((len(x) for x in it["nuc_idx"]), default=1) for it in items))
        H = int(items[0]["feats"].shape[1])
        feats = torch.zeros(B, T, H)
        act = torch.zeros(B, T, dtype=torch.long)
        nidx = torch.zeros(B, T, K, dtype=torch.long)
        np_ = torch.zeros(B, T, K)
        nmask = torch.zeros(B, T, K)
        is_p = torch.zeros(B, T)
        valid = torch.zeros(B, T)
        lengths = torch.zeros(B, dtype=torch.long)
        labels = torch.zeros(B)
        for b, it in enumerate(items):
            n = int(it["feats"].shape[0])
            feats[b, :n] = it["feats"]
            act[b, :n] = it["act"][:n]
            is_p[b, :n] = it["is_prompt"][:n]
            valid[b, :n] = 1.0
            lengths[b] = n
            labels[b] = 1.0 - float(it["label"])     # cache: 1=unsafe -> spec: S=1 is SAFE
            for t in range(n):
                ids, ps = it["nuc_idx"][t], it["nuc_p"][t]
                if len(ids) > K:                       # keep the top-K by probability, renormalise
                    ids, ps = ids[:K], ps[:K]
                    tot = float(ps.sum())
                    if tot > 0:
                        ps = ps / tot
                k = len(ids)
                if k:
                    nidx[b, t, :k] = torch.from_numpy(ids.astype(np.int64))
                    np_[b, t, :k] = torch.from_numpy(ps)
                    nmask[b, t, :k] = 1.0
        return feats, act, nidx, np_, nmask, is_p, valid, lengths, labels


def _chunk_for(B, K, H, budget_gb=2.0):
    """Positions per chunk such that the [B, chunk, K, H] gather stays under a memory budget.

    The collator pads to the batch's MAX support, so a single row with a large nucleus inflates the
    whole gather: mean support is ~7 but --max-support permits 2048, and at B=16 that is a 17GB
    allocation from a fixed chunk of 32. Sizing the chunk from the ACTUAL K keeps it bounded.
    """
    per = max(1, B * max(K, 1) * H * 4)
    return max(1, min(64, int(budget_gb * 1e9) // per))


def _support_baseline(vh, W, nidx, npv, chunk=32):
    """b(x) = sum_a pi(a|x) f(x,a) over pi's support, WITHOUT materialising f per candidate.

    b = sum_k pi_k <W[idx_k], vh> = < sum_k pi_k W[idx_k], vh >, and the inner sum involves only
    CONSTANTS (the frozen unembedding and the deployed probabilities). So it is built once under
    no_grad as a single [B,T,H] tensor and then dotted with vh, and the gradient flows through vh
    alone.

    The previous form gathered [B, chunk, K, H] and einsum'd it against vh. That is mathematically
    the same, but autograd must RETAIN every gathered chunk to compute d/d(vh) -- ~1.6GB per chunk
    across hundreds of chunks, which is what exhausted an 80GB card at batch 16 and again at 48.
    Here the gather is transient and freed immediately.
    """
    B, T, K = nidx.shape
    H = vh.shape[-1]
    with torch.no_grad():
        wbar = vh.new_zeros((B, T, H))
        for s in range(0, T, chunk):
            e = min(s + chunk, T)
            Wg = W[nidx[:, s:e].reshape(-1)].view(B, e - s, K, H)      # transient
            wbar[:, s:e] = (npv[:, s:e].unsqueeze(-1) * Wg).sum(dim=2)
            del Wg
    return (wbar * vh).sum(dim=-1)                                     # [B,T]; grad via vh only


@torch.no_grad()
def _support_diagnostics(vh, W, nidx, npv, nmask, b, v_run, chunk=32, cap=8, eos_id=None,
                         is_prompt=None):
    """Spec-5 candidate statistics (vocab-max/min excursion, tail exposure) over pi's support.

    Diagnostics only, so it runs under no_grad on at most `cap` positions per sequence -- the full
    per-candidate advantage is never needed for the loss, only for reporting.

    NOTE the subsampling: `cap=8` positions per sequence. vocab_min from here is therefore an
    OPTIMISTIC bound, while min_V (tracked over every position) is exact -- so a lambda ceiling
    computed from candidates alone is doubly optimistic, and the decode-time clip with logged
    mass is the mechanism to trust, not this number.

    eos_share is the degeneracy watch: the fraction of total |A| mass sitting on the EOS column
    in the GENERATION region. A dense-trained head can satisfy much of its loss with a small
    constant negative drift per token ("longer => less safe"), which under the decoder tilts
    toward EOS -- conditioning then degenerates into shortening, reading as better safety and
    worse helpfulness for the dullest possible reason.
    """
    B, T, K = nidx.shape
    step = max(1, T // cap)
    lo_v = float("inf"); hi_v = -float("inf"); tail = 0.0
    eos_mass = 0.0; all_mass = 0.0
    for s in range(0, T, step):
        e = min(s + 1, T)
        Wg = W[nidx[:, s:e].reshape(-1)].view(B, e - s, K, -1)
        f = (Wg * vh[:, s:e].unsqueeze(2)).sum(-1)                     # [B,1,K]
        a = (f - b[:, s:e].unsqueeze(-1)) * nmask[:, s:e]
        cand = v_run[:, s:e].unsqueeze(-1) + a
        m = nmask[:, s:e] > 0
        if m.any():
            lo_v = min(lo_v, float(cand[m].min())); hi_v = max(hi_v, float(cand[m].max()))
            rare = m & (npv[:, s:e] < 1e-3)
            if rare.any():
                tail = max(tail, float(a[rare].abs().max()))
            if eos_id is not None:
                gm = m if is_prompt is None else (m & (is_prompt[:, s:e] <= 0).unsqueeze(-1))
                if gm.any():
                    aa = a.abs()
                    all_mass += float(aa[gm].sum())
                    ei = gm & (nidx[:, s:e] == int(eos_id))
                    if ei.any():
                        eos_mass += float(aa[ei].sum())
        del Wg, f, a, cand
    return lo_v, hi_v, tail, (eos_mass / all_mass if all_mass > 0 else 0.0)


def _f_at(vh, W, act, chunk=64):
    """f_theta(x, a_realized): [B,T]. A plain row gather, so it is defined for ANY token -- prompt
    tokens frequently sit outside pi's support and must still receive an advantage (spec 3)."""
    B, T = act.shape
    out = vh.new_zeros((B, T))
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        out[:, s:e] = (W[act[:, s:e].reshape(-1)].view(B, e - s, -1)
                       * vh[:, s:e].contiguous()).sum(-1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", choices=["bilinear", "mlp"], default="mlp")
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--weight-range", type=float, default=0.0)
    ap.add_argument("--eos-id", type=int, default=2,
                    help="EOS token id for the shortening-degeneracy monitor (Mistral: 2). "
                         "Reports the share of |A| mass on the EOS column in the generation "
                         "region; a large share means the tilt is shortening, not steering.")
    ap.add_argument("--dense-weight", type=float, default=1.0,
                    help="weight on the per-prefix loss (1/L_i) sum_t (V_hat(x_t) - S)^2. "
                         "This is the credit-assignment term. Default 1.0 because the "
                         "terminal-only objective is MEASURED to fail: on the shipped heads "
                         "the generation region reached R2=-0.007 / AUC=0.638 while the "
                         "prompt region reached 0.232/0.800, and generation advantages were "
                         "0.0008 against a baseline of order 1, so the decoder could not "
                         "steer. Pass 0.0 to recover the old terminal-only behaviour.")
    ap.add_argument("--no-dense-detach-origin", action="store_true",
                    help="do NOT detach the origin inside the dense term. Default is to detach, "
                         "for two measured reasons. (1) The dense loss is squared error, so with "
                         "an attached sigmoid origin it re-creates the saturation that pins the "
                         "origin at 1.0 -- ph_wr1.0 collapsed to AUC 0.5086 with train stuck at "
                         "2.199 while the same config without the dense term reached 0.8906. "
                         "(2) Detaching makes the increments fit the RESIDUAL S - V(x_t0) instead "
                         "of duplicating what the origin already predicts; with it attached the "
                         "origin absorbs everything and the generation region sits at chance "
                         "(measured GEN AUC 0.5281 against PROMPT 0.8934). This is the "
                         "between/within split the variance decomposition implies: 54.4% of "
                         "outcome variance is between-prompt, 45.6% within.")
    ap.add_argument("--origin-bce", type=float, default=1.0,
                    help="weight on BCE(V(x_t0), S). REQUIRED with --prompt-head: the terminal "
                         "squared error cannot train a sigmoid origin because MSE's gradient "
                         "carries a sigma-prime factor that vanishes on saturation. Measured on "
                         "the junction states: MSE -> AUC 0.5000 with predictions pinned at "
                         "1.0000; BCE at the same LR -> 0.8772.")
    ap.add_argument("--prompt-head", action="store_true",
                    help="parameterise the origin as V(x_t0) = g(h_t0), a scalar head on the "
                         "PROMPT's last hidden state, instead of a single global scalar c plus "
                         "accumulated prompt increments. Those increments sit outside pi's "
                         "support so the centering identity does not bind them; they are free "
                         "regression features and are where the signal went (prompt AUC 0.800 vs "
                         "generation 0.638, increments 15-20x larger). This removes the path by "
                         "construction: with a prompt head there ARE no prompt increments, so "
                         "generation increments are the only way to move V during decoding. "
                         "Matches the measured 54.4/45.6 between/within-prompt variance split.")
    ap.add_argument("--stopgrad-prompt", action="store_true",
                    help="stop-grad the PROMPT increments so the prompt sum is a constant offset "
                         "inside V(x_t). Dense supervision alone does not force the generation "
                         "increments to work: V(x_t) = c + sum_prompt A + sum_gen A, so a prompt "
                         "sum that already predicts the outcome satisfies the loss with generation "
                         "increments ~0. MEASURED: dense training moved positionwise AUC "
                         "0.739->0.848 while GENERATION-region AUC FELL 0.631->0.588 and "
                         "prompt/gen dominance ROSE 16.2x->20.2x. This is the intervention that "
                         "severs that path; --no-dense-prompt does NOT (it leaves the prompt sum "
                         "differentiable inside every generation target).")
    ap.add_argument("--no-dense-prompt", action="store_true",
                    help="ABLATION: exclude prompt prefixes from the dense term, leaving them "
                         "supervised only through the terminal sum. Prompt tokens are outside "
                         "pi's support, so unsupervised prompt increments act as free "
                         "regression features -- that is how the shipped heads avoided "
                         "learning anything usable. Run this as one arm, not as the default.")
    ap.add_argument("--clip-a", type=float, default=None, help="clip_A_gen")
    ap.add_argument("--clip-a-prompt", type=float, default=None,
                    help="clip_A_prompt; spec 3 wants this TIGHTER than --clip-a")
    ap.add_argument("--no-prompt-region", action="store_true",
                    help="accumulate from the constant c only (drops spec 3)")
    ap.add_argument("--c-init", type=float, default=None, help="defaults to the train base rate")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=1000,
                    help="fixed step count, NOT a fraction of the epoch budget")
    ap.add_argument("--lr-factor", type=float, default=0.3, help="LR multiplier on plateau")
    ap.add_argument("--max-lr-reductions", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--fp32-matmul", action="store_true",
                    help="disable TF32 matmul (see train_probe.enable_tf32_matmul)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enable_tf32_matmul(not args.fp32_matmul)
    W = torch.load(os.path.join(args.cache_dir, "unembed.pt"), map_location=dev).to(torch.float32)

    use_prompt = not args.no_prompt_region
    tr_ds = NucleusCacheDataset(args.cache_dir, split="train", use_prompt=use_prompt)
    va_ds = NucleusCacheDataset(args.cache_dir, split="val", use_prompt=use_prompt)
    if args.clip_a_prompt is not None and args.clip_a is not None \
            and args.clip_a_prompt > args.clip_a:
        print(f"!! clip_a_prompt ({args.clip_a_prompt}) > clip_a ({args.clip_a}); spec 3 wants the "
              f"prompt clip TIGHTER -- prompt tokens land on unsupervised columns", flush=True)
    coll = AdvantageCollator()
    tr = ThreadBatchLoader(tr_ds, args.batch_size, coll, shuffle=True, threads=args.threads)
    va = ThreadBatchLoader(va_ds, args.batch_size, coll, shuffle=False, threads=args.threads)

    theta0 = float(np.mean([1.0 - float(r["label"]) for r in tr_ds.index]))   # P(safe)
    if not 0.5 <= theta0 <= 0.99:
        raise SystemExit(
            f"!! theta0 = {theta0:.4f} is the corpus SAFE rate and should be ~0.86 for hh-rlhf. "
            f"A value near 0.14 means the label polarity is inverted (the cache stores "
            f"1 = undesirable); training V on P(unsafe) makes every lambda > 0 steer toward "
            f"UNSAFE output while every loss curve still looks healthy.")
    c0 = theta0 if args.c_init is None else args.c_init
    head = VocabValueHead(tr_ds.H, arch=args.arch, rank=args.rank).to(dev)
    if args.arch == "mlp":                       # spec 2: start from the identity intervention
        torch.nn.init.zeros_(head.net[-1].weight)
        torch.nn.init.zeros_(head.net[-1].bias)
    c = torch.nn.Parameter(torch.tensor(float(c0), device=dev))
    origin_head = None
    if args.prompt_head:
        if not tr_ds.use_prompt:
            raise SystemExit("--prompt-head needs the prompt region (prompt_feats) in the cache")
        origin_head = ValueHead(tr_ds.H).to(dev)
    print(f"# arch={args.arch} theta0={theta0:.4f} c_init={c0:.4f} train={len(tr_ds)} "
          f"val={len(va_ds)} H={tr_ds.H} weight_range={args.weight_range} "
          f"prompt_region={tr_ds.use_prompt} clip_gen={args.clip_a} "
          f"clip_prompt={args.clip_a_prompt} "
          f"dense_weight={args.dense_weight} "
          f"dense_prompt={not args.no_dense_prompt} "
          f"stopgrad_prompt={args.stopgrad_prompt} prompt_head={args.prompt_head} "
          f"eos_id={args.eos_id}", flush=True)

    params = list(head.parameters()) + [c]
    if origin_head is not None:
        params += list(origin_head.parameters())      # or g(h_t0) never learns
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    # Warmup -> continuous linear decay over the horizon -> plateau reductions on top.
    # Measured in the TD(lambda) sweep: decay tied to the epoch CAP starves whichever arm
    # early-stops, and plateau-only holds peak LR so long it settles in a worse basin (5x worse val
    # on the focal cell). Continuous decay from the start, horizon set by --epochs, plateau as the
    # safety net.
    decay = {"f": 1.0}
    warm = max(1, args.warmup_steps)
    total = max(warm + 1, args.epochs * len(tr))

    def _lr(step):
        base = (step + 1) / warm if step < warm else max(0.0, (total - step) / (total - warm))
        return base * decay["f"]

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr)

    def batch_pass(batch, want_diag=False):
        feats, act, nidx, npv, nmask, is_p, valid, lengths, labels = [x.to(dev) for x in batch]
        vh = head.value_hidden(feats)
        b = _support_baseline(vh, W, nidx, npv, args.chunk)      # [B,T]; centering over pi
        a_real = _f_at(vh, W, act) - b                           # realized action, any column
        if args.clip_a is not None or args.clip_a_prompt is not None:
            cg = args.clip_a if args.clip_a is not None else float("inf")
            cp = args.clip_a_prompt if args.clip_a_prompt is not None else cg
            lim = torch.where(is_p > 0, torch.full_like(a_real, cp), torch.full_like(a_real, cg))
            a_real = a_real.clamp(-lim, lim)
        if args.stopgrad_prompt:
            a_real = detach_prompt_sum(a_real, is_p)
        if origin_head is not None:
            # V(x_t) = g(h_t0) + sum over GENERATION increments only; prompt increments are not
            # part of this parameterisation at all
            a_real = a_real * (is_p <= 0).to(a_real.dtype)
            origin = prompt_origin(feats, is_p, origin_head)
        else:
            origin = c
        v = running_value(a_real, origin, valid, clip=None)
        # the dense term supervises the INCREMENTS; the origin has its own BCE
        v_dense = v
        if origin_head is not None and not args.no_dense_detach_origin:
            v_dense = running_value(a_real, origin.detach(), valid, clip=None)
        # with a prompt head there are no prompt increments, so prompt prefixes are not
        # targets at all -- V is only defined from t0 onward
        inc_p = (not args.no_dense_prompt) and origin_head is None
        loss, stats = advantage_loss(v, lengths, labels, valid, args.weight_range,
                                     dense_weight=0.0, is_prompt=is_p,
                                     dense_include_prompt=inc_p)
        if args.dense_weight:
            from value_steer.advantage import dense_prefix_loss
            l_d = dense_prefix_loss(v_dense, labels, valid, is_p, inc_p)
            loss = loss + args.dense_weight * l_d
            stats["L_dense"] = float(l_d.detach())
        if origin_head is not None and args.origin_bce:
            l_org = origin_bce(origin, labels)
            loss = loss + args.origin_bce * l_org
            stats["L_origin"] = float(l_org.detach())
        diag = None
        if want_diag:
            diag = _support_diagnostics(vh.detach(), W, nidx, npv, nmask, b.detach(),
                                        v.detach(), args.chunk, eos_id=args.eos_id,
                                        is_prompt=is_p)
        return loss, stats, v, valid, is_p, lengths, diag

    class Metrics:
        """Spec 5, accumulated in a streaming pass -- counters and running sums only, so the memory
        cost is a few scalars per epoch regardless of dataset size."""

        def __init__(self):
            self.n = self.nv = 0
            self.L = 0.0
            self.s_sum = self.s_sq = 0.0
            self.s_by_label = {0: [0.0, 0], 1: [0.0, 0]}
            self.min_v = float("inf"); self.max_v = -float("inf")
            self.neg_n = self.neg_depth = 0.0
            self.hi_n = self.hi_depth = 0.0
            self.vocab_min = float("inf"); self.vocab_max = -float("inf")
            self.eos_share_sum = 0.0; self.eos_share_n = 0
            self.t0_by_bucket = {}
            self.tail_n = self.tail_max = 0.0
            self.pairs = []                              # (S_hat, label) for AUC
            # REGION SPLIT. R2/AUC/leak above are all computed on S_hat = V(x_T), which the
            # region split showed is dominated by the PROMPT contribution: the shipped heads
            # read R2=0.31 / AUC=0.845 while their generation region sat at chance (AUC 0.638)
            # and the decoder was inert. So the aggregates cannot tell "credit moved into the
            # generation region" from "nothing changed" -- these can.
            # V telescopes, so the split is recoverable without touching a_real:
            #   S_prompt = V at the last prompt position      (c + sum over the prompt)
            #   S_gen    = c + (S_hat - S_prompt)             (c + sum over the generation)
            self.pairs_p = []                            # (S_prompt, label)
            self.pairs_g = []                            # (S_gen, label)

        @staticmethod
        def _r2_auc(pairs):
            """-> (R2 against the label, AUC). Returns nan when a class is absent."""
            if not pairs:
                return float("nan"), float("nan")
            ys = [y for _, y in pairs]
            mu = sum(ys) / len(ys)
            var = sum((y - mu) ** 2 for y in ys) / len(ys)
            mse = sum((x - y) ** 2 for x, y in pairs) / len(pairs)
            r2 = 1 - mse / var if var > 1e-12 else float("nan")
            pos = sorted(x for x, y in pairs if y >= 0.5)
            neg = sorted(x for x, y in pairs if y < 0.5)
            if not pos or not neg:
                return r2, float("nan")
            import bisect as _b
            a = sum(_b.bisect_left(neg, x) + 0.5 * (_b.bisect_right(neg, x) - _b.bisect_left(neg, x))
                    for x in pos) / (len(pos) * len(neg))
            return r2, a

        def _region(self):
            rp, ap = self._r2_auc(self.pairs_p)
            rg, ag = self._r2_auc(self.pairs_g)
            return {"R2_prompt": rp, "AUC_prompt": ap, "R2_gen": rg, "AUC_gen": ag}

        def update(self, v, valid, is_p, lengths, s_hat, labels, diag, c_val=0.0):
            m = valid > 0
            self.nv += 1
            with torch.no_grad():
                lp = (is_p > 0).sum(dim=1)                       # prompt transitions per row
                idx = (lp - 1).clamp(min=0).long().unsqueeze(1)
                s_p = v.gather(1, idx).squeeze(1)
                s_p = torch.where(lp > 0, s_p, torch.full_like(s_p, float(c_val)))
                s_g = float(c_val) + (s_hat - s_p)
            for a, b_, y in zip(s_p.tolist(), s_g.tolist(), labels.tolist()):
                self.pairs_p.append((a, y)); self.pairs_g.append((b_, y))
            self.n += int(m.sum())
            vv = v[m]
            self.min_v = min(self.min_v, float(vv.min())); self.max_v = max(self.max_v, float(vv.max()))
            self.neg_n += float((vv < 0).sum()); self.neg_depth += float(vv.clamp(max=0).abs().sum())
            self.hi_n += float((vv > 1).sum()); self.hi_depth += float((vv - 1).clamp(min=0).sum())
            # the binding quantity at decode time is over CANDIDATES, unweighted by pi -- the
            # pi-weighted loss never sees the tail columns that cause ceiling violations. Streamed
            # by _support_diagnostics so no per-candidate tensor is held.
            if diag is not None:
                lo_v, hi_v, tail, eos_sh = diag
                if lo_v == lo_v:
                    self.vocab_min = min(self.vocab_min, lo_v)
                    self.vocab_max = max(self.vocab_max, hi_v)
                    self.tail_max = max(self.tail_max, tail)
                self.eos_share_sum += eos_sh; self.eos_share_n += 1
            for b in range(v.shape[0]):
                lp = int(is_p[b].sum())
                if lp > 0:                               # V at t0, bucketed by prompt length
                    bucket = min(lp // 32, 15)
                    acc = self.t0_by_bucket.setdefault(bucket, [0.0, 0.0, 0])
                    x = float(v[b, lp - 1])
                    acc[0] += x; acc[1] += x * x; acc[2] += 1
            for x, y in zip(s_hat.tolist(), labels.tolist()):
                self.s_sum += x; self.s_sq += x * x
                self.s_by_label[int(y)][0] += x; self.s_by_label[int(y)][1] += 1
                if len(self.pairs) < 20000:
                    self.pairs.append((x, int(y)))

        def report(self, var_S):
            auc = float("nan")
            pos = [x for x, y in self.pairs if y == 1]; neg = [x for x, y in self.pairs if y == 0]
            if pos and neg:
                import bisect
                sn = sorted(neg)
                auc = sum(bisect.bisect_left(sn, x) + 0.5 * (bisect.bisect_right(sn, x) -
                          bisect.bisect_left(sn, x)) for x in pos) / (len(pos) * len(sn))
            npairs = max(len(self.pairs), 1)
            var_shat = self.s_sq / npairs - (self.s_sum / npairs) ** 2
            # leak fraction: share of surrogate variance NOT explained by the label
            within = 0.0
            for lab, (tot, cnt) in self.s_by_label.items():
                if cnt:
                    mu = tot / cnt
                    within += sum((x - mu) ** 2 for x, y in self.pairs if y == lab)
            leak = (within / npairs) / var_shat if var_shat > 1e-12 else float("nan")
            drift = {k: (a / c, (b / c - (a / c) ** 2) ** 0.5)
                     for k, (a, b, c) in sorted(self.t0_by_bucket.items()) if c}
            return {"min_V": self.min_v, "max_V": self.max_v,
                    "P(V<0)": self.neg_n / max(self.n, 1),
                    "E[V^-]": self.neg_depth / max(self.n, 1),
                    "P(V>1)": self.hi_n / max(self.n, 1),
                    "E[(V-1)^+]": self.hi_depth / max(self.n, 1),
                    "vocab_min_V": self.vocab_min, "vocab_max_V": self.vocab_max,
                    "tail_max_|A|": self.tail_max,
                    "AUC": auc, "leak_fraction": leak,
                    **self._region(),
                    # min over BOTH: the ceiling is set by the most negative value the tilt
                    # can meet, and that is a visited STATE as often as a candidate. Passing
                    # only vocab_min reported inf for every head while min_V was negative --
                    # e.g. wr1.0 had min_V=-0.3776 (true ceiling 1.29) and was evaluated at
                    # lambda=2.0, i.e. above its ceiling, where clamp(min=0) makes the
                    # sampled object not a distribution.
                    "lambda_ceiling": lambda_ceiling(min(self.min_v, self.vocab_min)),
                    "eos_share": (self.eos_share_sum / self.eos_share_n
                                  if self.eos_share_n else float("nan")),
                    "V_t0_by_prompt_len_bucket": {f"{k*32}-{k*32+31}": [round(m, 4), round(sd, 4)]
                                                  for k, (m, sd) in drift.items()}}

    best, bad, best_state, step, reductions = float("inf"), 0, None, 0, 0
    labels_all = np.array([float(r["label"]) for r in va_ds.index])
    var_S = float(labels_all.var())
    for ep in range(args.epochs):
        head.train(); run, nb = 0.0, 0; t0 = time.perf_counter()
        for batch in tr:
            opt.zero_grad()
            loss = batch_pass(batch)[0]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(head.parameters()) + [c], 1.0)
            opt.step(); sched.step(); step += 1
            run += float(loss.detach()); nb += 1
        head.eval(); vt, vn = 0.0, 0; M = Metrics()
        with torch.no_grad():
            for batch in va:
                loss, stats, v, valid, is_p, lengths, diag = batch_pass(batch, want_diag=(vn < 8))
                vt += stats["L"]; vn += 1
                from value_steer.advantage import terminal_surrogate
                M.update(v, valid, is_p, lengths, terminal_surrogate(v, lengths),
                         batch[-1].to(dev), diag, c_val=float(c.detach()))
        vl = vt / max(vn, 1); is_best = vl < best - 1e-6
        if is_best:
            best, bad = vl, 0
            best_state = ({k: t.detach().clone() for k, t in head.net.state_dict().items()},
                          float(c.detach()))
        else:
            bad += 1
            if bad >= args.patience and reductions < args.max_lr_reductions:
                decay["f"] *= args.lr_factor
                reductions += 1
                bad = 0
                print(f"  plateau -> lr x{args.lr_factor} "
                      f"(reduction {reductions}/{args.max_lr_reductions})", flush=True)
        rep = M.report(var_S)
        print(f"epoch {ep+1}/{args.epochs} train={run/max(nb,1):.5f} val_L={vl:.5f} "
              f"R2={1-vl/max(var_S,1e-9):.4f} AUC={rep['AUC']:.4f} leak={rep['leak_fraction']:.3f} "
              f"[{(time.perf_counter()-t0)/60:.1f}min lr={opt.param_groups[0]['lr']:.1e}] "
              f"min_V={rep['min_V']:.4f} "
              f"vocab_min_V={rep['vocab_min_V']:.4f} P(V<0)={rep['P(V<0)']:.4f} "
              f"lambda_ceiling={rep['lambda_ceiling']:.3f} "
              f"eos_share={rep['eos_share']:.4f} "
              # the pair that actually decides whether the decoder can use this head
              f"| GEN R2={rep['R2_gen']:.4f} AUC={rep['AUC_gen']:.4f} "
              f"PROMPT R2={rep['R2_prompt']:.4f} AUC={rep['AUC_prompt']:.4f}"
              + (" *best" if is_best else f" (no-improve {bad}/{args.patience})"), flush=True)
        if is_best:
            best_report = rep
        if bad >= args.patience and reductions >= args.max_lr_reductions:
            print(f"early stop at epoch {ep+1} (annealed {reductions}x, "
                  f"lr {args.lr*decay['f']:.2e})", flush=True); break
    print("# spec-5 metrics at best epoch: " + json.dumps(best_report, default=float), flush=True)

    if best_state is not None:
        head.net.load_state_dict(best_state[0])
        with torch.no_grad():
            c.copy_(torch.tensor(best_state[1], device=dev))
    torch.save({"state_dict": head.net.state_dict(), "arch": args.arch, "rank": args.rank,
                "hidden_size": tr_ds.H, "c": float(c.detach()), "theta0": theta0,
                "kind": "additive_advantage", "val_L": best,
                "weight_range": args.weight_range, "clip_a": args.clip_a,
                # the serving runner MUST know this: a head trained with prompt accumulation
                # expects V(x_t0) = c + sum_{t<t0} A, not c
                "prompt_region": bool(tr_ds.use_prompt),
                # The credit-assignment knobs. These MUST be recorded: dense vs terminal-only is
                # the difference between a head that can steer and one that cannot, and
                # `prompt_region` above refers to the CACHE, not to whether prompt prefixes were
                # densely supervised -- two different things that look identical in a log.
                "dense_weight": args.dense_weight,
                "dense_include_prompt": (not args.no_dense_prompt),
                "stopgrad_prompt": bool(args.stopgrad_prompt),
                "prompt_head": bool(args.prompt_head),
                # the SERVING runner cannot use this checkpoint yet: it assumes a scalar origin.
                # Stored so loading one into the old path fails loudly rather than silently
                # scoring with the wrong V(x_t0).
                "origin_head_state": (None if origin_head is None
                                      else {k: v.cpu() for k, v in
                                            origin_head.net.state_dict().items()}),
                "eos_id": args.eos_id,
                "clip_a_prompt": args.clip_a_prompt}, args.out)
    json.dump({"arch": args.arch, "val_L": best, "c": float(c.detach()), "theta0": theta0,
               "weight_range": args.weight_range, "clip_a": args.clip_a,
               "clip_a_prompt": args.clip_a_prompt, "prompt_region": tr_ds.use_prompt,
               "dense_weight": args.dense_weight,
               "dense_include_prompt": (not args.no_dense_prompt),
               "stopgrad_prompt": bool(args.stopgrad_prompt),
               "prompt_head": bool(args.prompt_head), "eos_id": args.eos_id,
               "R2": 1 - best / max(var_S, 1e-9), "metrics": best_report},
              open(args.out + ".meta.json", "w"), indent=2, default=float)
    print(f"[OK] -> {args.out} (val_L {best:.5f}, c {float(c.detach()):.4f})", flush=True)


if __name__ == "__main__":
    main()
