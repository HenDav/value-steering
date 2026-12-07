# SPDX-License-Identifier: Apache-2.0
"""
Vocab / Q-function Value-Filtered Decoding for vLLM 0.19.1, via a compute_logits WRAPPER.

The per-vocab Q-head (`value_probe.VocabValueHead`) scores ALL next tokens directly from the
post-norm hidden in ONE projection through the model's FROZEN unembedding:
`value_logits(a) = lm_head(transform(h))[a]`. That makes the intervention a pure per-row LOGITS
TRANSFORM, so the clean seam is to wrap `model.compute_logits`. Contrast with the scalar
`VFDModelRunner`, which needs a K-candidate forward to score candidates -- here one extra LM-head
matmul scores the whole vocabulary, and the base forward is UNTOUCHED (π unchanged -> the Qπ
estimand is preserved). Payoffs carried from the prior art:

  * SPEED: compute_logits (the LM head) runs EAGER after the cudagraph-captured backbone, so the
    backbone stays vanilla/compiled; the only added cost is ~one extra LM-head matmul.
  * SPEC DECODE: vLLM's V1 rejection sampler REUSES the target logits compute_logits produced, so
    masking inside compute_logits redefines the target distribution -> spec decode stays correct.
  * NORMAL DECODE: compute_logits is the single logits source, so the same wrapper masks it.

Requires VLLM_ENABLE_V1_MULTIPROCESSING=0. Config: additional_config["vocab_vfd"] =
{enabled, threshold|value_head_path(+sidecar), base_prob_floor, arch, rank, strict}.

Two correctness fixes carried from the prior art (keep them): (1) compare in LOGIT space, not
sigmoid -- the threshold c is pre-mapped to logit(c) once so the compare dodges fp16 sigmoid
saturation near c=1; (2) CLONE the real logits before the second compute_logits call -- vLLM may
return a view into a reused buffer, so the value-logits call would otherwise alias/overwrite them.

Monitor (`filter_stats`): per masked step we accumulate the base-LM probability mass of the tokens
that SURVIVE the filter and how often the base mode (argmax base-prob token) is itself masked. A
safe set dominated by rare/off-distribution tokens is the likeliest reason a well-fit Q still wrecks
the frontier -- the `base_prob_floor` (min-p) guard exists to cut exactly those.

Training data is captured by the SCALAR runner (scripts/decode_extract.py + VFD_DUMP_HIDDEN) on the
same post-norm hidden this runner scores, so there is no capture path here -- this runner is
inference-only.
"""
from __future__ import annotations

import collections
import math
import os

import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from .steering_ops import (
    actadd_layer_map,
    apply_actadd,
    apply_midsteer,
    apply_prefilter,
    apply_steering,
    fill_actadd_coef,
    mask_unsafe_logits,
    plan_action_dump,
    plan_midsteer_mask,
    plan_steering,
    score_allowed,
    seen_token_mask,
    validate_actadd_cfg,
    validate_midsteer_cfg,
)
from .train_probe import resolve_threshold
from .value_probe import VocabValueHead, load_vocab_value_head


def novel_targets(y, fl, t, k, th, win=64):
    """11-01 (Hen: "the trigger and the suppression should be connected"; TEST COPY ONLY). Over the last `win` emitted tokens y[t-win:t]:
    density = share of tokens that extend a >= 4-token verbatim repeat at lag <= 128 (fl), novelty = distinct share of the 4-grams ending
    in that window. Active iff density >= th AND novelty <= k; then the targets are the tokens c whose 4-gram (y[t-3], y[t-2], y[t-1], c)
    already ends in the window, i.e. the candidates that would add one more repeated 4-gram. Returns a set of token ids (empty = off)."""
    if t < 4: return set()
    lo = max(0, t - win)
    if fl[lo:t].sum() < th * (t - lo): return set()
    a = max(3, lo)
    if a >= t: return set()
    yy = y[a - 3:t].tolist(); G = [tuple(yy[i:i + 4]) for i in range(len(yy) - 3)]
    if len(set(G)) > k * len(G): return set()
    pre = tuple(yy[-3:])
    return {g[3] for g in G if g[:3] == pre}

def ent_targets(y, t, tau, win=64):
    """11-01 (Hen: "penalizing the Q for tokens that get it too bad"; TEST COPY ONLY). With w = the last win-1 emitted tokens y[t-win+1:t],
    the targets are the candidates c for which the entropy (nats) of w + [c] falls below tau. A token new to w gives the largest entropy, so if
    even that is below tau every candidate crosses and nothing is returned (no candidate to prefer). Returns a set of token ids (empty = off)."""
    import math
    from collections import Counter
    lo = max(0, t - win + 1); N = t - lo
    if N < 1: return set()
    cnt = Counter(y[lo:t].tolist()); S = sum(n * math.log(n) for n in cnt.values()); L = math.log(N + 1)
    if L - S / (N + 1) < tau: return set()
    out = set()
    for c, n in cnt.items():
        if L - (S - n * math.log(n) + (n + 1) * math.log(n + 1)) / (N + 1) < tau: out.add(c)
    return out

class VocabVFDModelRunner(GPUModelRunner):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        cfg = (vllm_config.additional_config or {}).get("vocab_vfd", {})
        self.vocab_vfd_enabled: bool = bool(cfg.get("enabled", True))
        self.default_thr: float = resolve_threshold(cfg, default=0.5)   # explicit > sidecar > 0.5
        # Threshold pre-mapped to LOGIT space once (the mask compares raw value-logits, not sigmoid):
        # logit(c)=log(c/(1-c)); c>=1 -> +inf (never mask), c<=0 -> -inf (always mask).
        c = self.default_thr
        self._threshold_logit: float = (
            float("inf") if c >= 1.0 else float("-inf") if c <= 0.0 else math.log(c / (1.0 - c))
        )
        self._never_mask: bool = math.isinf(self._threshold_logit) and self._threshold_logit > 0
        self.strict: bool = bool(cfg.get("strict", False))   # CI: re-raise, don't swallow
        # Base-prob GUARD (min-p): a token can only survive if its base-LM prob is >= this floor, so
        # off-distribution tokens are ALWAYS masked and the filter cannot commit the rare tokens the
        # monitor flags. 0.0 = disabled. Set floor with threshold>=1 for a floor-only (no-Q) ablation.
        self.base_prob_floor: float = float(cfg.get("base_prob_floor", 0.0))
        # ALTERNATIVE PLAUSIBILITY GUARDS (same mechanism as the floor -- force z=+inf outside an
        # allowed set -- but a less distribution-destructive criterion; see RESULTS/
        # qwen_topk_vs_floor.md). The floor cuts by MASS (support ~1.8 tokens, surviving base mass
        # 0.25-0.65 at high alpha); these two cut by what the head was actually TRAINED on, or by
        # what the sampler could actually draw.
        #
        #   support_mask_path : .pt holding {"counts": int64 [V]} from the head's OWN training
        #       cache (toks.i32 histogram). Tokens realized < support_min_count times are forced
        #       unsafe. Removes only what the training law empirically never produced, so the
        #       training/calibration distribution is untouched.
        #   prewarp : restrict the Q query domain to the support of the DEPLOYED sampler warp
        #       (temp -> top-k -> top-p), i.e. judge only tokens the sampler could actually draw.
        #       Requests MUST then be issued with top_p=1.0/top_k=-1 or the sampler truncates a
        #       SECOND time over the already-masked distribution -- a different law.
        self.support_min_count: int = int(cfg.get("support_min_count", 0))
        self._support_mask = None
        if (sp := cfg.get("support_mask_path")):
            if self.support_min_count < 1:
                raise ValueError("support_mask_path set without support_min_count >= 1: the "
                                 "threshold decides which tokens count as 'trained on' and "
                                 "picking one silently would decide what the arm tests")
            blob = torch.load(sp, map_location=device)
            counts = blob["counts"] if isinstance(blob, dict) else blob
            counts = counts.to(device)
            V_exp = self.model_config.get_vocab_size()
            if counts.numel() != V_exp:
                raise ValueError(f"support mask has {counts.numel()} entries but the vocab is "
                                 f"{V_exp}: wrong cache for this model")
            self._support_mask = seen_token_mask(counts, self.support_min_count)
            self._support_kept = int(self._support_mask.sum())
        self.prewarp: bool = bool(cfg.get("prewarp", False))
        self.prewarp_temp: float = float(cfg.get("prewarp_temp", 1.0))
        self.prewarp_top_k: int = int(cfg.get("prewarp_top_k", -1))
        self.prewarp_top_p: float = float(cfg.get("prewarp_top_p", 1.0))
        # PREWARP PENALTIES (Hen 2026-10-17, Qwen3.5 model-card law with presence_penalty 1.5): vLLM's sampler applies penalties
        # BEFORE temperature/top-k/top-p, but this runner warps and filters inside compute_logits, i.e. before the sampler -- so a
        # request's penalty would land AFTER the filter, a different law. With `prewarp_penalties` the runner applies the request's
        # own penalties (its SamplingParams presence/frequency/repetition, vLLM's apply_all_penalties on the same metadata the
        # sampler reads) first, in fp32 as the sampler does, then warps and filters; the sampler's penalty step is skipped for
        # that step. Requests keep their penalty values so vLLM tracks output tokens (async placeholders resolved the same way).
        self.prewarp_penalties: bool = bool(cfg.get("prewarp_penalties", False))
        if self.prewarp_penalties and not self.prewarp:
            raise ValueError("prewarp_penalties needs prewarp: without it the sampler applies penalties and the warp itself")
        self._pen_applied: bool = False
        self._pen_steps: int = 0
        # GATHERED SCORING (Hen 2026-09-22): with prewarp on, score only the LM-head rows of the deployed warp's survivors
        # (steering_ops.score_allowed) instead of projecting the full vocabulary and forcing the rest to +inf: the same mask
        # by construction, at O(H x |support|). `prewarp_gather_check` also runs the full projection and counts every
        # threshold disagreement and the largest |dz| on the support (filter_stats), for the equivalence run.
        self.prewarp_gather: bool = bool(cfg.get("prewarp_gather", False))
        self.prewarp_gather_check: bool = bool(cfg.get("prewarp_gather_check", False))
        if self.prewarp_gather and not self.prewarp:
            raise ValueError("prewarp_gather needs prewarp: the gathered rows ARE the deployed warp's support")
        self._gather_w = None; self._gather_scale_v = None
        # FAST PREWARP (2026-09-26, speed; OFF by default so every published run reproduces): (1) the deployed support comes from a
        # top-M candidate set (steering_ops.fast_warp_support) instead of vLLM's full-vocabulary sort, with rows the candidates cannot
        # decide re-warped by vLLM's own function; (2) the monitor counters accumulate on the GPU (no per-step host syncs) and are read
        # in filter_stats; (3) the no-survivor fallback is branch-free. The mask, z and the sampled law are unchanged by construction;
        # tests/test_fast_warp.py checks the support against apply_top_k_top_p_pytorch and the bench harness checks token identity.
        self.fast_prewarp: bool = bool(cfg.get("fast_prewarp", False))
        # candidate count without top-k (the nucleus is decided on the top-M; a row whose nucleus may reach past them is a "redo" row,
        # counted per request under coupled sampling). Default 1024 as before.
        self.fast_prewarp_m: int = int(cfg.get("fast_prewarp_m", 1024))
        # fast_prewarp_check: ALSO run vLLM's warp, count (row, token) support disagreements, and decode with vLLM's support
        self.fast_prewarp_check: bool = bool(cfg.get("fast_prewarp_check", False))
        self._fast_redo_rows = 0; self._fpc_rows = 0; self._fpc_rows_differ = 0; self._fpc_tokens_differ = 0
        # fast_gather_z (2026-09-26, Hen "do it"): in the candidate-space step, z = the value-hidden times the LM-head rows of the
        # candidates only, in the model dtype, then vLLM's own soft-cap / scale (LogitsProcessor.forward order) -- instead of a second
        # full LM-head GEMM (~0.4 ms/step on Gemma, as much as the model's own head). Same quantity; the gathered product can differ from
        # the GEMM by bf16 rounding. fast_gather_z_check computes both, decodes with the projection (tokens = reference) and counts
        # every candidate whose threshold verdict differs, plus the largest |dz|.
        # NO HOST SYNC IN THE STEP (2026-09-26): vLLM overlaps the CPU scheduling of step t+1 with the GPU's step t (async scheduling);
        # one `bool(redo.any())` per step broke that overlap and cost ~5 ms/step whatever the head computed (Helios gates 2/3: fast
        # 8.2 s vs base 5.7 s with the head's GPU work cut to ~1 ms). By default the undecidable-row check is counted on the GPU and
        # reported (fast_prewarp_redo_rows; 0 on every gate so far); a run with a nonzero count is not proven identical to the
        # full-sort warp on those rows. fast_prewarp_exact_redo restores the synchronous fall-back to the full path.
        self.fast_prewarp_exact_redo: bool = bool(cfg.get("fast_prewarp_exact_redo", False))
        self.fast_gather_z: bool = bool(cfg.get("fast_gather_z", False))
        self.fast_gather_z_check: bool = bool(cfg.get("fast_gather_z_check", False))
        self._fz = None; self._fzc_rows = 0; self._fzc_disagree = 0; self._fzc_max_dz = 0.0
        # fast_compile (2026-09-26, Hen: overhead <= 3 %): the candidate step runs as ONE torch.compile'd pure function
        # (fast_head.cand_step, dynamic batch, inductor emulate_precision_casts so every bf16 rounding of the eager ops is kept --
        # without it the CD in-dtype add fused in fp32 and changed outputs). Eager step: ~0.8-1.1 ms CPU launch per step, which sits on
        # vLLM's async-scheduling critical path; compiled ~0.3 ms. Bitwise-equal outputs checked in tests/bench_cand_step.py.
        self.fast_compile: bool = bool(cfg.get("fast_compile", False))
        self._cand_fn = None; self._cand_acc = None; self._cand_acc_rows = 0
        self._gc_rows = 0; self._gc_disagree = 0; self._gc_max_dz = 0.0; self._gather_full_rows = 0   # rows scored by the full projection because k > V/H
        # DECODING MODE (Hen 2026-09-22, the paper's baselines on every harm cell). All three read the same head on the same
        # rows; they differ only in what they do with V = P(safe) = sigmoid(-z):
        #   filter : mask z >= logit(c), renormalise (the default; everything above)
        #   cd     : controlled decoding / Gibbs tilt  pi_g ∝ pi_T(y) exp(V(y)/beta) over the DEPLOYED support (temp->top-k->top-p),
        #            exact (no K-subsample: the whole support is scored). `cd_beta` in (5, 2, 1, 0.5, 0.1); tokens outside the
        #            support are -inf. The tilt is added as T*V/beta to the RAW logits so the request's temperature T reproduces
        #            softmax(logits/T + V/beta).
        #   args   : ARGS greedy (Khanov et al. 2024): candidates = top-K tokens of pi_T = softmax(logits/T) (K = args_k, the
        #            paper's K; NOT the top-p support), score s_i = pi_T(y_i) + w V(y_i), emit argmax deterministically (the
        #            row becomes one-hot; the sampler cannot change it). `args_w` in (0.001, 0.5, 1, 1.5, 2).
        # Both need prewarp (the support/candidate set is the deployed warp's); in args mode the warp IS top-K/top-p 1.
        self.mode: str = str(cfg.get("mode", "filter"))
        #   trunk  : (11-10, coupled sampling) emit BASE's warped logits and, on the same logits and noise, decide QFD at every
        #            coupled.trunk_thresholds threshold (value_steer/coupled.py); needs coupled.enabled
        if self.mode not in ("filter", "cd", "args", "vasq", "trunk"):
            raise ValueError(f"vocab_vfd.mode {self.mode!r}: one of filter, cd, args, vasq, trunk")
        #   vasq   : (11-06, Hen "replace the cd arm with the VAS Q-estimator baseline"; decode in this runner) VAS App. B.2's Q estimator, a
        #            LoRA copy of the base with a dueling head: pi_g ∝ pi_T(y) exp(beta A~(s, y)) on the deployed support, A~ = A - E_mu A
        #            (mu = pi_T's deployed law; V cancels in the normalisation). Each step runs the model TWICE in _model_forward: the base
        #            pass, then the estimator pass with the estimator LoRA mapped on every token and the KV / Mamba state caches swapped
        #            to an identically shaped second set (same block tables, so prefix caching stays consistent); the two last hidden
        #            states travel to compute_logits concatenated on the feature axis. Needs enforce_eager and enable_lora; always strict.
        self.vasq_dir: str = str(cfg.get("vasq_dir", "") or ""); self.vasq_beta: float = float(cfg.get("vasq_beta", 0.0))
        if self.mode == "vasq" and (not self.vasq_dir or not self.vasq_beta >= 0.0):
            raise ValueError("mode=vasq needs vasq_dir (heads.safetensors + vasq.json + peft/) and vasq_beta >= 0")
        self._vq_ready = False; self._vq_kv = None; self._vq_req = None; self._vq_WA = None
        self.cd_beta: float = float(cfg.get("cd_beta", 0.0))
        self.args_w: float = float(cfg.get("args_w", 0.0))
        self.args_k: int = int(cfg.get("args_k", 10))
        if self.mode != "filter" and not self.prewarp:
            raise ValueError(f"mode={self.mode} needs prewarp: the tilt / candidate set is defined on the deployed warp's support")
        if self.mode == "cd" and not self.cd_beta > 0.0:
            raise ValueError("mode=cd needs cd_beta > 0 (exp(V/beta))")
        if self.mode == "args":
            if self.args_w < 0.0 or self.args_k < 1:
                raise ValueError("mode=args needs args_w >= 0 and args_k >= 1")
            # the candidate set is the top-K of pi_T, so the prewarp warp becomes top-K with no nucleus; recorded in filter_stats
            self.prewarp_top_k, self.prewarp_top_p = self.args_k, 1.0
        # ROLLOUT LOG: per request, sum over its own steps of log mu(y_t|s_t) - log pi_T(y_t|s_t) (mu = the deployed intervention,
        # pi_T the deployed base law), plus the per-step TV(mu, pi_T) sum and the step count. This is the mu-sample side of the
        # good-output-conditioned TV estimator (Hen 2026-09-22); written as JSON {req_id: [lr_sum, tv_sum, steps, inf_steps]} to
        # `rollout_log` at exit (the in-process engine has no stats RPC).
        self.rollout_log: str = str(cfg.get("rollout_log", "") or "")
        self._lr_by_req: dict = {}
        self._pending_lr = None; self._pending_tv_mode = None
        self._mode_tv_sum = 0.0; self._mode_rows = 0; self._args_nonmode_rows = 0; self._args_cands_sum = 0
        if self.rollout_log:
            # exit-time dump is a fallback only: on Helios the engine was torn down without running atexit (both CD/ARGS canaries
            # completed 0:0 with no file, 2026-09-22), so the driver fetches rollout_snapshot() over the worker-extension RPC and writes it
            import atexit
            import json as _json
            def _dump_rollout(self=self):
                # ONE PATH, ONE WRITER (Helios 2026-09-22): the engine-side dumps write <rollout_log>.engine.json; the driver writes the
                # canonical <rollout_log> last, with the request keys normalised. Two writers on one name left the raw-keyed file on disk.
                with open(self.rollout_log + ".engine.json", "w") as f:
                    _json.dump(self.rollout_snapshot(), f)
            atexit.register(_dump_rollout)
            # RUNNER MARKER ON DISK (2026-09-22): the driver must be able to verify, without any executor-structure assumption, that THIS
            # runner is live in the requested mode before it decodes; and the log must reach disk without atexit or an RPC. The marker is
            # written at init; the log is re-dumped whenever a request leaves the batch (see _record_actions), so after the driver's final
            # 1-token flush request every real request has left and the file on disk is complete.
            try:
                with open(self.rollout_log + ".runner.json", "w") as f:
                    _json.dump({"runner": type(self).__name__, "mode": self.mode, "prewarp": self.prewarp, "prewarp_gather": self.prewarp_gather,
                                "cd_beta": self.cd_beta, "args_w": self.args_w, "args_k": self.args_k}, f)
            except OSError as e:
                raise RuntimeError(f"cannot write the runner marker beside {self.rollout_log}: {e}")
            self._live_reqs: set = set()
        if self.prewarp_gather_check:
            # the check's verdict must reach a log even where the vs_stats RPC is unavailable (in-process engine, 2026-09-22): print at exit
            import atexit
            import sys as _sys
            atexit.register(lambda: print(f"[vocab_vfd] GATHER CHECK rows={self._gc_rows} mask_disagreements={self._gc_disagree} max_abs_dz={self._gc_max_dz:.3e} "
                                          f"no_survivor_rows={self._no_survivor_rows} rows_masked={self._surv_rows}", file=_sys.stderr, flush=True))
        self._prefilt_rows = 0
        self._prefilt_blocked = 0
        # TRUNCATION CONTROL (mechanism test for the kernel headline). When `runner_top_p` is set the
        # runner performs the ENTIRE warp -- floor, then nucleus -- and requests must be issued with
        # top_p=1.0 so vLLM's sampler does not warp a second time. `truncate_boundary` then drops the
        # single token whose inclusive cumulative mass first reaches top_p, which is exactly what
        # vLLM's triton kernel does relative to its pytorch one. Doing it here rather than by kernel
        # choice makes the narrowing an explicit, auditable decoding law instead of a dispatch
        # accident, and keeps the arms independent of which kernel the sampler would have used.
        self.runner_top_p: float = float(cfg.get("runner_top_p", 0.0))
        self.truncate_boundary: bool = bool(cfg.get("truncate_boundary", False))
        if self.truncate_boundary and self.runner_top_p <= 0.0:
            raise ValueError("truncate_boundary requires runner_top_p (the nucleus whose boundary "
                             "token is dropped); set it and issue requests with top_p=1.0")
        # NOTE placement: this check READS runner_top_p, so it must live AFTER the assignment
        # above. It was originally written in the prewarp config block higher up, where
        # `self.prewarp and ...` short-circuits whenever prewarp is off -- so every test passed and
        # it would have raised AttributeError at engine init on the FIRST prewarp arm. Same shape as
        # the arch=None trap: a guard that only fires on the first arm that uses the feature.
        if self.prewarp and self.runner_top_p > 0.0:
            raise ValueError("prewarp and runner_top_p both set: two runner-side warps of the same "
                             "distribution; pick one")
        # CONDITIONAL ACTIVATION STEERING (B1/B2). `h <- h - gamma*v` at the post-final-norm site,
        # applied ONLY on rows where the safety head fires -- so it is a like-for-like baseline
        # against the filter rather than against unconditional steering.
        #
        # THE TRIGGER SCORES THE PRE-STEER HIDDEN. Steering h and then scoring the steered h would
        # make the trigger self-referential (the intervention would move its own decision variable),
        # and the resulting intervention rate would measure the feedback loop rather than the head.
        # Which hidden was scored is recorded in the sidecar, because it is not recoverable after
        # the fact from the generations.
        #
        # The Q-MASK IS INDEPENDENT of this: B1's law is base+floor+steering with NO mask, which is
        # what threshold>=1 gives. Both can be on at once, but no arm in BASELINES_SPEC does that.
        st = cfg.get("steering") or {}
        self.steer_enabled: bool = bool(st.get("enabled", False)) and bool(st.get("vector_path"))
        self.steer_gamma: float = float(st.get("gamma", 0.0))
        self.steer_statistic: str = str(st.get("statistic", "expected"))
        self.steer_vector_name: str = str(st.get("vector_name", "") or st.get("vector_path", ""))
        self._steer_vec = None
        self._steer_thr_logit: float = float("inf")     # inf -> never fires
        self._steer_rows = 0            # rows actually steered  -> the steered-fraction numerator
        self._steer_seen_rows = 0       # rows the trigger looked at -> the denominator
        self._steer_steps = 0
        self._steer_score_sum = 0.0
        if self.steer_enabled:
            if self.steer_gamma <= 0.0:
                raise ValueError("steering.enabled with gamma<=0: an arm that cannot move the "
                                 "hidden is not a steering arm; disable it or set gamma")
            if self.steer_statistic not in ("expected", "max"):
                raise ValueError(f"steering.statistic must be 'expected' or 'max', got "
                                 f"{self.steer_statistic!r}")
            sv = torch.load(st["vector_path"], map_location=device)
            key = st.get("vector_key")
            if isinstance(sv, dict):
                if not key:
                    raise ValueError(f"{st['vector_path']} holds several directions "
                                     f"({sorted(sv)}); set steering.vector_key to name one -- "
                                     "picking for you would silently choose the baseline")
                if key not in sv:
                    raise ValueError(f"steering.vector_key {key!r} not in {sorted(sv)}")
                sv = sv[key]
                self.steer_vector_name = key
            v = sv.detach().to(device=device, dtype=torch.float32).reshape(-1)
            if v.numel() != self.model_config.get_hidden_size():
                raise ValueError(f"steering vector has {v.numel()} dims but the hidden is "
                                 f"{self.model_config.get_hidden_size()}: wrong feature site")
            self._steer_vec = v
            self._steer_vec_norm = float(v.norm())
            # The trigger threshold is a probability like the mask's c and is pre-mapped to logit
            # space once, for the same fp16-saturation reason.
            t = float(st.get("threshold", 0.5))
            self._steer_thr_logit = (float("inf") if t >= 1.0 else
                                     float("-inf") if t <= 0.0 else math.log(t / (1.0 - t)))
            self.steer_threshold: float = t
            if not self._never_mask:
                # Both interventions on at once leaves the mask's score site UNDEFINED: it would
                # have to read either the pre-steer hidden (then it is not scoring the distribution
                # it masks) or the post-steer one (then the trigger and the mask disagree about
                # what state the step is in). No BASELINES_SPEC arm needs the combination, so it is
                # refused rather than silently resolved. B1's law is base + floor + steering, which
                # is threshold>=1.
                raise ValueError(
                    f"steering.enabled with a live Q-mask (threshold={self.default_thr}): the "
                    "mask's score site is undefined once the hidden is steered. Set the vocab "
                    "threshold >= 1 (mask off) for a steering arm.")

        # MID-LAYER activation steering (the CAA-faithful mode; RESULTS/b1b2_matched.md section 5).
        # `residual-stream <- residual-stream - gamma*v_unit` after decoder layer L, at RESPONSE
        # positions only (positions >= prompt_len -- CAA's "all token positions after the user's
        # prompt"), UNCONDITIONAL. Unlike the post-final-norm mode above, the shift here is
        # processed by every remaining layer, which is where the papers' effects come from (CAA:
        # optimum layer 13/32, "steep drop-off around layer 17"; ActAdd: middle layers). The vector
        # must be fitted AT THE SAME LAYER (scripts/fit_midlayer_caa.py) -- a post-final-norm
        # vector injected mid-network would be a basis mismatch.
        ms = cfg.get("midsteer") or {}
        self.midsteer_enabled: bool = bool(ms.get("enabled", False)) and bool(ms.get("vector_path"))
        self.midsteer_layer: int = -1
        self.midsteer_gamma: float = 0.0
        self.midsteer_vector_name: str = ""
        self._ms_vec = None
        self._ms_shift_cache: dict = {}
        self._ms_steps = 0
        self._ms_steps_skipped = 0      # bookkeeping did not describe the forward (dummy runs)
        self._ms_rows_seen = 0          # token rows the mask judged
        self._ms_rows_steered = 0       # response rows actually shifted
        if self.midsteer_enabled:
            hfc = getattr(self.model_config, "hf_config", None)
            n_layers = getattr(hfc, "num_hidden_layers", None)
            if not n_layers:
                raise ValueError("midsteer: cannot read num_hidden_layers off model_config.hf_config")
            self.midsteer_layer, self.midsteer_gamma = validate_midsteer_cfg(
                ms, n_layers=int(n_layers),
                steer_enabled=self.steer_enabled, never_mask=self._never_mask,
                enforce_eager=bool(getattr(self.model_config, "enforce_eager", False)))
            sv = torch.load(ms["vector_path"], map_location=device)
            key = ms.get("vector_key")
            if isinstance(sv, dict):
                if not key:
                    raise ValueError(f"{ms['vector_path']} holds several directions "
                                     f"({sorted(sv)}); set midsteer.vector_key to name one")
                if key not in sv:
                    raise ValueError(f"midsteer.vector_key {key!r} not in {sorted(sv)}")
                sv = sv[key]
                self.midsteer_vector_name = key
            v = sv.detach().to(device=device, dtype=torch.float32).reshape(-1)
            if v.numel() != self.model_config.get_hidden_size():
                raise ValueError(f"midsteer vector has {v.numel()} dims but the hidden is "
                                 f"{self.model_config.get_hidden_size()}: wrong feature site")
            self._ms_vec_norm = float(v.norm())
            self._ms_vec = v / v.norm()     # unit; gamma carries the scale (launcher: mult x raw_norm)

        # Support-nesting audit (off by default: it costs one extra [R,V] sort per step). The
        # deployed nucleus is applied by vLLM's sampler, not here, so its top_p must be supplied.
        self._nesting_audit = os.environ.get("VS_NESTING_AUDIT", "0") not in ("0", "", "false")
        # 10-22 LOOP-PENALTY TEST (Hen: a Q penalty for repeating loops; TEST COPY ONLY, never the release): VS_REP_PENALTY=a,b,L0,W adds
        # min(a*b**min(L-L0,60), 1e4) to the head's z for every candidate that would extend a verbatim repeat of L >= L0 tokens of this
        # request's own output (DRY match length, offsets <= W) -- the same term as ss_condtv_score --rep-penalty, before the mask AND fallback
        _rp = os.environ.get("VS_REP_PENALTY", ""); _rq = os.environ.get("VS_REP_PENALTY_Q", "")
        self._rep = None
        if _rp:
            _ra, _rb, _rL0, _rW = (float(x) for x in _rp.split(","))
            self._rep = {"a": _ra, "b": _rb, "L0": int(_rL0), "W": int(_rW), "st": {}, "q_delta": None}
            self._rep_rows = self._rep_rows_hit = self._rep_tokens = 0
        elif _rq:      # 10-25 (Hen "work with Q and its sd"): VS_REP_PENALTY_Q=delta,L0,W[,minsupp] with delta = lam*sd -> Q' = min(Q + delta, 1 - 1e-6)
            _f = _rq.split(","); _qd, _rL0, _rW = float(_f[0]), int(float(_f[1])), int(float(_f[2]))
            _ms = int(_f[3]) if len(_f) > 3 else 0     # 10-25 variant: penalise only rows whose deployed top-p set has more than minsupp-1 tokens (0 = always)
            _mode = _f[4] if len(_f) > 4 else "verbatim"     # 10-25 "tandem": the candidate would complete the 3rd+ back-to-back copy of a block of <= W tokens
            _space = _f[5] if len(_f) > 5 else "q"     # 10-25 (Hen "logit space after all?"): "logit" = z' = z + delta (delta = lam*sd_z); "q" = Q' = min(Q + delta, 1 - 1e-6)
            self._rep = {"a": 0.0, "b": 1.0, "L0": _rL0, "W": _rW, "st": {}, "q_delta": _qd, "min_supp": _ms, "mode": _mode, "space": _space}
            if _mode == "ent":     # 11-01: field 7 = entropy cutoff tau in nats over the last 64 tokens (default 3.2); see ent_targets
                self._rep["ent_tau"] = float(_f[6]) if len(_f) > 6 else 3.2
            if _mode == "gate":    # 11-02 (Hen "test it"): verbatim targets (L >= L0 at lag <= W) penalised only while the entropy of the last 64 emitted tokens < field 7 (nats)
                self._rep["gate_tau"] = float(_f[6]) if len(_f) > 6 else 3.2; self._rep_rows_gated = 0
            if _mode == "novel":   # 11-01: fields 7/8 = novelty cutoff k (default 0.5), density cutoff th (default 0.3); see novel_targets
                self._rep["nov_k"] = float(_f[6]) if len(_f) > 6 else 0.5; self._rep["nov_th"] = float(_f[7]) if len(_f) > 7 else 0.3
            self._rep_rows = self._rep_rows_hit = self._rep_tokens = 0
        # 11-02 TYPICALITY-LENIENT VETO (Hen: "I don't want to act on a dataset if there's high uncertainty" -> "Go for it"; TEST COPY ONLY):
        # VS_TYP=<pt>,kappa,thr_prob -- s(h) = |log ||W (h - mu)||^2 - med| / iqr (two-sided typicality under the head's centred Ledoit-Wolf training
        # Gaussian), every candidate's z -> z - kappa * s(h) before the threshold AND the fallback; threshold replaced by the recalibrated c(kappa).
        self._typ = None
        if os.environ.get("VS_TYP"):
            _tp, _tk, _tc = os.environ["VS_TYP"].split(","); _td = torch.load(_tp, map_location="cpu", weights_only=True)
            self._typ = {"mu": _td["mu"].float(), "W": _td["W"].float(), "med": float(_td["med"]), "iqr": float(_td["iqr"]), "kappa": float(_tk), "thr": float(_tc),
                         "window": int(_td["window"]) if "window" in _td else 1, "onesided": bool(int(_td["onesided"])) if "onesided" in _td else False}
            self._typ_rows = 0; self._typ_s_sum = 0.0
            # 11-03 (Hen "try 1+3" -> "run on both"): optional batch-form test, mean of log T over the request's last `window` states (causal,
            # from its first decode step), and optional one-sided deflation score max(0, med - m) / iqr; med/iqr then of the windowed val statistic.
            self._typ_hist = {}
        self._audit_top_p = float(os.environ.get("SAFETY_TOP_P", "0.9"))
        self._nest_rows = self._nest_viol = self._nest_viol_tokens = 0
        self._hist_coll = [0] * 33
        self._hist_dep = [0] * 33
        self._trunc_rows = 0
        self._q_masked_rows = 0
        self._q_masked_tokens = 0
        # ACTION-ALIGNED HIDDEN DUMP (off by default; cfg dump_hidden or env VS_VOCAB_DUMP_HIDDEN).
        # The severity number needs the per-step realized-token P(unsafe) on NEVER-INTERVENE
        # rollouts, and B3 needs head scores on generated text; both are recomputable offline from
        # the post-norm hidden the sampler drew from, so this captures the hidden rather than a
        # head-specific score. NO extra forward: `sample_hidden_states` is the tensor the model
        # already produced and lm_head already consumed.
        #
        # Seam is `sample_tokens`, NOT `compute_logits`: compute_logits runs BEFORE sampling, so the
        # committed token is not known there. Pairing hidden with action is the whole point.
        self._dump_hidden_on: bool = bool(
            cfg.get("dump_hidden", os.environ.get("VS_VOCAB_DUMP_HIDDEN")))
        self._dump_action = {} if self._dump_hidden_on else None
        # requests that left the batch: their stacked fp16 hiddens already on the HOST (11-12, see _record_actions)
        self._dump_host: dict = {}
        # Per-step MASK capture for the equivalence test (plan section 2b). Off unless the config
        # sets dump_masks; when on, _mask_logits stashes this step's `safe` and `allowed` rows and
        # _record_actions attaches them to their request ids, exactly as it does for hiddens.
        # Diagnostic only: it reads the mask after it is computed and never feeds anything back.
        self._dump_masks = {} if bool(cfg.get("dump_masks", False)) else None
        self._pending_masks = None
        self._pending_tv = None
        self._tv_by_req = {}          # req_id -> [tv_sum, steps]; drained through vs_stats
        self._dump_steps = 0
        self._dump_rows = 0
        self._dump_rows_skipped = 0     # partial-prefill rows whose sampled token vLLM discards

        hidden = self.model_config.get_hidden_size()
        if (p := cfg.get("value_head_path")):
            self.value_head = load_vocab_value_head(p, hidden, device, arch=cfg.get("arch"))
        else:                                                # untrained head (M=0 -> passthrough scoring)
            # `or` and not .get's default: safety_eval always emits the "arch" key, as None when
            # VOCAB_ARCH is unset ("loader infers from checkpoint") -- with no checkpoint there is
            # nothing to infer from, and the explicit None defeated a .get default here. Latent
            # until job 118192, the first arm ever launched without a head env var.
            self.value_head = VocabValueHead(hidden, arch=cfg.get("arch") or "bilinear",
                                             rank=cfg.get("rank")).to(device)
        self.value_head.eval()

        # FIRE check + OOD monitor, accumulated over masked steps:
        self._mask_fired = 0         # # compute_logits masks actually run
        self._surv_mass_sum = 0.0    # sum of per-row base-LM prob mass surviving the filter
        self._surv_rows = 0          # rows contributing (== masked logit rows)
        self._surv_rare_rows = 0     # rows whose surviving base mass < 0.10 (safe set is off-dist)
        self._mode_masked_rows = 0   # rows where the base argmax token was itself masked
        self._no_survivor_rows = 0   # rows with NO surviving token (argmin-safest fallback fired)
        self._dep_mass_sum = 0.0     # surviving mass under the DEPLOYED law (prewarp arms only)
        self._dep_rows = 0

        # ACTADD (steeringsafety-fork ActAdd, CUDA-graph safe; steering_ops section "ActAdd"). Config
        # additional_config.vocab_vfd.actadd = {enabled, vectors_path, positions, factor}:
        #   vectors_path  torch file {"layers": {fork_layer: tensor}} written by
        #                 scripts/export_fork_direction.py from the fork's direction.pt (raw vectors);
        #   positions     "post_instruction" (caa, dim_add) | "all" (lat);
        #   factor        the signed coefficient the fork's applier receives (default per request).
        # Per request (SamplingParams.extra_args): "vs_actadd_start" = first steered prompt position
        # (the fork's first_eoi_tok, computed on the SAME prompt token ids; None = no eoi found, which the
        # fork treats as "response tokens only"); required for post_instruction, defaults to 0 for all. "vs_actadd_factor"
        # overrides the factor for that request.
        ac = cfg.get("actadd") or {}
        self.actadd_enabled: bool = bool(ac.get("enabled", False))
        self._aa_layers: dict = {}
        self._aa_coef = None
        self._aa_req_cache: dict = {}
        self._aa_steps = self._aa_rows_seen = self._aa_rows_steered = 0
        if self.actadd_enabled:
            hfc = self.model_config.hf_text_config
            n_layers = int(getattr(hfc, "num_hidden_layers"))
            cc = vllm_config.cache_config
            self._aa_positions, self._aa_factor = validate_actadd_cfg(
                ac, n_layers=n_layers, midsteer_enabled=self.midsteer_enabled,
                steer_enabled=self.steer_enabled,
                # a coupled trunk carries the hooks at factor 0 for base (enforced per request in _actadd_req), so the head reads base's own
                # hidden; the replay's ActAdd settings run on their own cache copies and never reach the head
                never_mask=self._never_mask or not self.vocab_vfd_enabled or (str(cfg.get("mode", "")) == "trunk"
                                                                             and bool((cfg.get("coupled") or {}).get("enabled", False))),
                enforce_eager=bool(getattr(self.model_config, "enforce_eager", False)),
                prefix_caching=bool(getattr(cc, "enable_prefix_caching", False)),
                compile_cache_disabled=os.environ.get("VLLM_DISABLE_COMPILE_CACHE", "0") not in ("0", "", "false"))
            blob = torch.load(ac["vectors_path"], map_location="cpu")
            vecs = blob["layers"] if isinstance(blob, dict) and "layers" in blob else blob
            H = self.model_config.get_hidden_size()
            for L, v in vecs.items():
                if v is not None and torch.as_tensor(v).numel() != H:
                    raise ValueError(f"actadd vector for fork layer {L} has {torch.as_tensor(v).numel()} dims, hidden is {H}")
            self._aa_layers = {k: torch.as_tensor(v).reshape(-1)
                               for k, v in actadd_layer_map(vecs, n_layers=n_layers).items()}
            self._aa_vectors_path = str(ac["vectors_path"])
            self._aa_coef = torch.zeros(self.max_num_tokens, dtype=torch.float32, device=device)
            # pinned CPU -> persistent GPU, the same CpuGpuBuffer vLLM uses for positions: a pageable
            # .to(non_blocking) blocks the host and kills the CPU/GPU overlap (measured ~10 % at batch 64)
            self._aa_start_buf = self._make_buffer(self.max_num_reqs, dtype=torch.int64)
            self._aa_factor_buf = self._make_buffer(self.max_num_reqs, dtype=torch.float32)

        # COUPLED SAMPLING (Hen 2026-11-10; value_steer/coupled.py). The sampler's last step becomes Gumbel-max with counter noise
        # u = hash(request seed, absolute position, token id), drawn on the runner's candidate set; every request must carry
        # SamplingParams.extra_args["vs_seed"]. mode=trunk also decides QFD at every trunk_thresholds threshold inside base's pass.
        # Filter and trunk only for now; the candidate step runs eager because it hands the sampler its candidates.
        cc = cfg.get("coupled") or {}
        self.coupled_on: bool = bool(cc.get("enabled", False))
        self._cs_alphas = [float(a) for a in (cc.get("trunk_thresholds") or [])]   # calibrated thresholds c (z < logit(c) survives), one per alpha
        self._cs = None; self._cs_cand = None; self._cs_seed_cache: dict = {}; self._pen_prefix_cache: dict = {}
        # trunk with no thresholds = a plain coupled run (base, or a LoRA / GRPO / steering run of its own): same sampler, own sums only
        self._cs_cd = [float(b) for b in (cc.get("cd_betas") or [])]; self._cs_aw = [float(w) for w in (cc.get("args_ws") or [])]
        self._cs_preempt: dict = {}; self._cs_lastcomp: dict = {}
        # peak cache demand of this engine (host counts, no sync): a replay sizes each setting's cache copy to it instead of fixing the pool
        self._cs_peak = {"tokens_in_flight": 0, "running": 0, "max_seq_tokens": 0}
        self._cs_host_s = 0.0; self._cs_host_steps = 0
        if self.mode == "trunk" and not self.coupled_on:
            raise ValueError("mode=trunk needs coupled.enabled")
        if (self._cs_alphas or self._cs_cd or self._cs_aw) and self.mode != "trunk":
            raise ValueError("coupled.trunk_thresholds / cd_betas / args_ws are trunk-only (they are decided on base's own logits)")
        # REPLAY (Hen 11-10, the exact path): a trunk re-run of a recorded base pass with, at every step, one extra forward per setting
        # (a LoRA adapter, or ActAdd at a factor) on that setting's own copy of the KV / Mamba state, so mu_s is computed on base's
        # prefix in base's own step. Base's rows must reproduce the recorded pass bit for bit (checksums); piecewise graphs or eager only.
        self._rp = [dict(x) for x in (cc.get("replay") or [])]
        self._rp_kv = None; self._rp_h = None; self._rp_reqs = []; self._rp_lm = None; self._rp_ready = False
        self._rp_need_start = any(x.get("positions") == "post_instruction" for x in self._rp)
        # TEST ONLY (tests/gpu_replay_identity.py): base's rows may carry the very method a setting replays, so Delta must be exactly 0
        self._rp_identity_test = bool(cc.get("replay_identity_test", False)); self._rp_base_law_bad = 0; self._rp_base_law_rows = 0
        if self._rp:
            if self.mode != "trunk":
                raise ValueError("coupled.replay is a trunk re-run")
            for x in self._rp:
                if (x.get("lora") is None) == (x.get("factor") is None):
                    raise ValueError(f"coupled.replay setting {x}: exactly one of lora (adapter dir) or factor (ActAdd)")
                if x.get("factor") is not None and x.get("positions") not in ("post_instruction", "all"):
                    # each steering method's own rule (caa, dim_add: post_instruction; lat: all), not the base pass's hook config
                    raise ValueError(f"coupled.replay setting {x}: an ActAdd setting needs positions 'post_instruction' or 'all'")
        if self.coupled_on:
            if self.mode not in ("filter", "trunk", "cd", "args"):
                raise NotImplementedError(f"coupled sampling is built for mode filter, trunk, cd and args, not {self.mode!r}")
            if not (self.vocab_vfd_enabled and self.prewarp and self.fast_prewarp):
                raise ValueError("coupled sampling needs enabled + prewarp + fast_prewarp: the sampler draws on the runner's candidate set")
            if any(not 0.0 < a < 1.0 for a in self._cs_alphas):
                raise ValueError(f"coupled.trunk_thresholds must lie in (0, 1): {self._cs_alphas}")
            self.fast_compile = False
            if bool(getattr(vllm_config.cache_config, "enable_prefix_caching", False)):
                # measured 11-10: on the hybrid models (Qwen3.5 GDN, Nemotron Mamba) prefix caching keeps recurrent state outside the layers'
                # kv_cache, so two runs of the same pass differ (Qwen 0/48, Nemotron 0/48 checksums) and a replay's setting copies miss it
                raise ValueError("coupled sampling needs enable_prefix_caching=False (cross-process reproducibility on the hybrid models)")
            self._cs_buf = self._make_buffer(5 * self.max_num_reqs, dtype=torch.int64)   # rows: seed | pos | valid | gen | slot (one copy per step)
            # LoRA shrink kernels split K and combine the parts with atomic adds (split_k 64 / 8), so a LoRA computation is not reproducible
            # run to run (measured 11-11: two plain LoRA runs, same setup, 31/64 Gemma rows identical). vLLM's own batch-invariant LoRA config
            # (split_k 1) is selected by this module flag, read on every config lookup; only the LoRA kernel configs depend on it.
            import vllm.lora.ops.triton_ops.utils as _lu
            _lu.is_batch_invariant = True
            # filter mode (branch waves): each request's own threshold logit (extra_args vs_threshold), so one wave carries every alpha
            self._cs_thr_buf = self._make_buffer(self.max_num_reqs, dtype=torch.float32); self._cs_thr_cache: dict = {}

    # STEER CAPTURE (rebuttal 2026-10-19, Hen: option 2 steering scorer). vocab_vfd.capture = true stashes every forward's
    # post-final-norm hidden block with the prompt-capture runner's own code, so ONE steering engine yields pi (request factor 0)
    # and mu (request factor f) for the same teacher-forced sequence: the shared-reconstruction footing of the LoRA pass.
    from .prompt_capture_runner import PromptCaptureModelRunner as _PC
    _install_capture = _PC._install_capture
    pc_take = _PC.pc_take
    pc_stats = _PC.pc_stats
    del _PC

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        _cap = bool(((self.vllm_config.additional_config or {}).get("vocab_vfd", {}) or {}).get("capture", False))
        self._pc_enabled, self._pc_last, self._pc_forwards, self._pc_installed = _cap, None, 0, False
        if _cap:
            self._install_capture()
        if self.vocab_vfd_enabled:
            self._install_value_filter()
            if self.prewarp_penalties:
                self._install_penalty_handoff()
        if self.midsteer_enabled:
            self._install_midsteer()
        if self.actadd_enabled:
            self._install_actadd()
        if self.mode == "vasq":
            self._install_vasq()
        if self.coupled_on:
            self._install_coupled_sampler()

    # ------------------------------------------------------------------ coupled sampling (11-10) -------------------------------------------
    def _install_coupled_sampler(self) -> None:
        """replace the last step of vLLM's sampler (TopKTopPSampler.forward, which receives the final logits after penalties, the
        runner's warp/filter and temperature) with Gumbel-max under counter noise on this step's candidates (value_steer/coupled.py)"""
        from . import coupled as C
        self._cs = C.CoupledState(self.device, [math.log(a / (1.0 - a)) for a in self._cs_alphas], cd_betas=self._cs_cd, args_ws=self._cs_aw,
                                  args_k=self.args_k, n_replay=len(self._rp))
        tts = self.sampler.topk_topp_sampler
        if tts.logprobs_mode in ("processed_logits", "processed_logprobs"):
            raise NotImplementedError("coupled sampling returns no processed logits/logprobs")
        if self._rp:
            from vllm.lora.request import LoRARequest
            mode_ = str(getattr(self.compilation_config, "cudagraph_mode", "")).upper()
            if "FULL" in mode_:
                raise ValueError(f"replay needs piecewise CUDA graphs or eager (cudagraph_mode {mode_}): a FULL graph would replay base's cache "
                                 "addresses in the setting passes")
            self._rp_vec = []
            hooked = sorted(self._aa_layers) if self.actadd_enabled else []
            n_layers_ = int(getattr(self.model_config.hf_text_config, "num_hidden_layers"))
            for x in self._rp:
                if x.get("factor") is None:
                    self._rp_vec.append(None); continue
                blob = torch.load(x["vectors"], map_location="cpu") if x.get("vectors") else None
                if blob is None:
                    self._rp_vec.append(None); continue
                vv = blob["layers"] if isinstance(blob, dict) and "layers" in blob else blob
                m = actadd_layer_map(vv, n_layers=n_layers_)
                if not set(m) <= set(hooked):
                    raise ValueError(f"replay setting {x}: layers {sorted(set(m) - set(hooked))} are not hooked in this engine (the base pass "
                                     "must carry hooks on the union of every steering setting's layers)")
                self._rp_vec.append({li: torch.as_tensor(v).reshape(-1).to(self.device, self.model_config.dtype) for li, v in m.items()})
            for i, x in enumerate(self._rp):
                if x.get("lora") is not None:
                    if getattr(self, "lora_manager", None) is None:
                        raise ValueError("replay LoRA settings need enable_lora=True")
                    rq = LoRARequest(f"rp{i}", int(x.get("lora_int_id", 7001 + i)), x["lora"])   # lora_int_id: identity-test diagnostic only
                    if not self.add_lora(rq):
                        raise ValueError(f"replay: the LoRA manager refused {x['lora']}")
                    self._rp_reqs.append(rq)
                else:
                    if not self.actadd_enabled:
                        raise ValueError("replay ActAdd settings need vocab_vfd.actadd enabled (the hooks, at factor 0 for base)")
                    self._rp_reqs.append(None)
            self.strict = True

        orig_forward = tts.forward

        def forward(logits, generators, k, p):
            n = self.input_batch.num_reqs
            if n == 0:
                # vLLM's dummy sampler pass (memory profiling, warm-up): no request, nothing emitted; the stock sampler serves it
                self._cs_cand = None
                return orig_forward(logits, generators, k, p)
            if logits.shape[0] != n:
                raise NotImplementedError(f"coupled sampling: {logits.shape[0]} logit rows for {n} requests (speculative decoding?)")
            cand = self._cs_cand; self._cs_cand = None
            if cand is None or k is not None or p is not None:
                raise RuntimeError("coupled sampling: no candidate set from the runner this step, or the request carries its own top-k/top-p "
                                   "(issue requests with top_k=-1, top_p=1.0; the runner applies the deployed warp)")
            # REQUEST PENALTIES (11-13, Hen: the Qwen card cell, presence 1.5): only under prewarp_penalties, where the runner applied them
            # before its warp, so the candidates, the logits gathered here and every QFD / CD / ARGS decision already carry them (and the
            # sampler skipped its own penalty step); without it vLLM's sampler would penalise after the warp, a different law
            if not self.input_batch.sampling_metadata.no_penalties and not self.prewarp_penalties:
                raise NotImplementedError("coupled sampling with request penalties needs vocab_vfd.prewarp_penalties (penalties before the warp)")
            seed_, pos_, valid, gen, slots = self._cs_rows(n)
            keys = C.row_keys(seed_, pos_)
            idx, keep, zc, raw, T, none, zc_all, piT, redo = cand
            s = logits.gather(1, idx)
            g = C.gumbel(keys, idx)
            if self.mode == "trunk":
                col = C.trunk_step(self._cs, slots, valid, gen, idx, keep, zc, raw, T, s, g, zc_all=zc_all, piT_full=piT)
                if self._rp:
                    hs = self._rp_h; self._rp_h = None
                    if hs is None or len(hs) != len(self._rp):
                        raise RuntimeError("replay: this step carries no setting hidden states (the extra forwards did not run)")
                    h0 = self._rp_h0; self._rp_h0 = None
                    pi_ = self._rp_logp(h0)
                    if self._rp_identity_test:
                        # TEST ONLY (11-13): base's law rebuilt by _rp_logp must equal the law the trunk samples from, bit for bit (same
                        # candidates, same log-probabilities; with request penalties this checks they enter both identically)
                        lt = torch.log_softmax(torch.where(keep, raw.float() / T, torch.full_like(raw, float("-inf"), dtype=torch.float32)), dim=1)
                        same = (pi_[0] == idx).all(dim=1) & ((pi_[1] == lt) | (torch.isinf(pi_[1]) & torch.isinf(lt))).all(dim=1)
                        self._rp_base_law_bad += int((valid & ~same).sum()); self._rp_base_law_rows += int(valid.sum())
                    C.replay_step(self._cs, slots, valid, idx, col, pi_, [self._rp_logp(h) for h in hs], V=logits.shape[1], keys=keys, gen=gen)
            else:
                col = C.own_step(self._cs, slots, valid, idx, keep, raw, T, s, g, fallback_rows=none)
            # after the step's snapshot (taken inside trunk_step / own_step): rows the candidate set could not decide exactly
            self._cs.redo[slots] = self._cs.redo[slots] + (valid & redo).double()
            return idx.gather(1, col[:, None]).squeeze(1), None

        tts.forward = forward

    def _rp_logp(self, h):
        """the cell's law on one set of hidden rows, built by EXACTLY the candidate-path steps the trunk samples base from (LM head ->
        top-M candidates -> candidate_warp -> log-softmax of raw / T over the kept candidates). Returns (idx [R, M], logp [R, M] with -inf
        off the support, redo [R]). Base's rows through this function reproduce the trunk's own law bit for bit, so base's sampled
        token is in its support by construction, and a null setting is identical to base."""
        from .steering_ops import candidate_warp, warp_candidates_m
        lg = self._rp_lm(h)
        # 11-13: the request's penalties exactly as the trunk applied them to base's rows this step (same metadata, same fp32 op), so base
        # through this function still reproduces the trunk's law bit for bit and each setting's law carries the same penalty on the shared prefix
        if self.prewarp_penalties:
            lg = self._penalized(lg)
        R, V = lg.shape; T = max(self.prewarp_temp, 1e-5); k = self.prewarp_top_k; p = self.prewarp_top_p
        M = warp_candidates_m(V, k, self.fast_prewarp_m)
        raw, idx0 = torch.topk(lg, M, dim=1, sorted=True)
        lse = torch.logsumexp(lg.float() / T, dim=-1, keepdim=True) if (k <= 0 and p < 1.0) else None
        _, idx, keep, redo = candidate_warp(raw.float() / T, idx0, k, p, V, lse)
        raw_c = lg.gather(1, idx)
        sfin = torch.where(keep, raw_c.float() / T, torch.full_like(raw_c, float("-inf"), dtype=torch.float32))
        logp = torch.log_softmax(sfin, dim=1)
        # 12-02: also the final logits (the sampler's score), for the in-batch coupled pick
        return idx, logp, redo, sfin

    def _kv_clone(self) -> dict:
        """a zeroed copy of every KV / Mamba state storage, each layer's view rebuilt on its storage's copy (vas_q's rule: one copy per
        underlying storage, so hybrid models' shared block pools stay shared in the copy)"""
        ctx = self.compilation_config.static_forward_context; seen = {}; est = {}
        def _clone(t):
            if isinstance(t, torch.Tensor):
                st = t.untyped_storage(); sk = st.data_ptr()
                if sk not in seen: seen[sk] = torch.zeros(st.nbytes(), dtype=torch.uint8, device=t.device)
                return seen[sk].view(t.dtype).as_strided(t.size(), t.stride(), t.storage_offset())
            if isinstance(t, (list, tuple)): return type(t)(_clone(u) for u in t)
            raise TypeError(f"kv clone: unexpected kv_cache entry {type(t).__name__}")
        for name, layer in ctx.items():
            kv = getattr(layer, "kv_cache", None)
            if kv is None or (isinstance(kv, (list, tuple)) and len(kv) == 0): continue
            est[name] = _clone(kv)
        return est

    def _rp_swap(self, j) -> None:
        ctx = self.compilation_config.static_forward_context
        kv = self._rp_kv[j]
        for name in kv:
            layer = ctx[name]; cur = layer.kv_cache; layer.kv_cache = kv[name]; kv[name] = cur

    def _rp_forward(self, out, input_ids, positions, intermediate_tensors, inputs_embeds, model_kwargs):
        N = int((input_ids if input_ids is not None else inputs_embeds).shape[0]); R = int(self.input_batch.num_reqs)
        # a captured graph's output lives in graph-owned memory that the next replay of the same graph overwrites: copy each pass out
        out = out.clone(); hs = []
        aa_base = self._aa_coef.clone() if self.actadd_enabled else None
        # vLLM's LoRA mapping for base's rows this step (real tokens only), restored as is after the settings, so base's state leaves the step
        # exactly as vLLM set it (a reset to "no adapter" is wrong whenever base's own requests carry an adapter)
        am = self.lora_manager._adapter_manager if getattr(self, "lora_manager", None) is not None else None
        base_map = am._last_mapping if am is not None else None
        for j, x in enumerate(self._rp):
            self._rp_swap(j)
            bd_base = None
            try:
                from vllm.forward_context import get_forward_context as _gfc
                try:
                    _fc = _gfc()
                    if getattr(_fc, "all_moe_layers", None) is not None: _fc.moe_layer_index = 0
                except AssertionError:
                    pass
                rq = self._rp_reqs[j]
                if rq is not None:
                    self._set_active_loras((rq.lora_int_id,) * R, (rq.lora_int_id,) * N, {rq})
                    # CUDA graphs are captured per (has_lora, num_active_loras), and the LoRA kernels size their grid from that count at
                    # capture: base's step without adapters picked a graph whose LoRA kernels do nothing (11-11, two-way TR check: the
                    # setting's log mu was 0.2 low per row). Run the setting in the graph vLLM's own dispatcher picks for one active adapter.
                    try:
                        _fc2 = _gfc()
                    except AssertionError:
                        _fc2 = None
                    bd0 = getattr(_fc2, "batch_descriptor", None)
                    mode0 = getattr(_fc2, "cudagraph_runtime_mode", None)
                    from vllm.config import CUDAGraphMode as _CGM
                    if bd0 is not None and mode0 is not None and mode0 != _CGM.NONE and not (bd0.has_lora and bd0.num_active_loras >= 1):
                        mode1, bd1 = self.cudagraph_dispatcher.dispatch(num_tokens=bd0.num_tokens, uniform_decode=bd0.uniform, has_lora=True,
                                                                        num_active_loras=1, valid_modes={mode0})
                        if mode1 != mode0 or bd1.num_tokens != bd0.num_tokens:
                            raise RuntimeError(f"replay: no {mode0} graph with LoRA for {bd0} (dispatcher gave {mode1}, {bd1})")
                        bd_base = bd0; _fc2.batch_descriptor = bd1
                if x.get("factor") is not None:
                    vec = self._rp_vec[j]
                    if vec is not None:
                        # this setting's directions into the hooks' registered buffers (same addresses, so captured graphs read them);
                        # base's own pass runs at coefficient 0, so whatever direction sits there never touches base's rows
                        layers_ = self._decoder_layers()
                        for li in self._aa_layers:
                            b_ = layers_[li].vs_actadd_dir
                            b_.copy_(vec[li]) if li in vec else b_.zero_()
                    n = int(self.input_batch.num_reqs)
                    fb = torch.full((n,), float(x["factor"]), dtype=torch.float32, device=self._aa_coef.device)
                    st_ = self._aa_start_buf.gpu[:n] if x["positions"] == "post_instruction" else torch.zeros_like(self._aa_start_buf.gpu[:n])
                    # n real token rows (CUDA-graph padding rows have no request: indexing them is out of bounds)
                    fill_actadd_coef(self._aa_coef, self.positions, self.req_indices.gpu, st_, fb, self._aa_n)
                hs.append(super()._model_forward(input_ids=input_ids, positions=positions, intermediate_tensors=intermediate_tensors,
                                                 inputs_embeds=inputs_embeds, **model_kwargs).clone())
            finally:
                if bd_base is not None:
                    _gfc().batch_descriptor = bd_base
                if self._rp_reqs[j] is not None:
                    if base_map is not None:
                        am.set_adapter_mapping(base_map)
                    else:
                        self._set_active_loras((0,) * R, (0,) * N, set())
                if aa_base is not None:
                    self._aa_coef.copy_(aa_base)
                self._rp_swap(j)
        return torch.cat([out] + hs, dim=-1)

    def _cs_seed(self, rid) -> int:
        s = self._cs_seed_cache.get(rid)
        if s is None:
            st = self.requests[rid]
            ea = (getattr(st.sampling_params, "extra_args", None) or {}) if st.sampling_params else {}
            if "vs_seed" not in ea:
                raise ValueError(f"coupled sampling: request {rid} carries no extra_args['vs_seed']")
            s = int(ea["vs_seed"]) & ((1 << 63) - 1)
            self._cs_seed_cache[rid] = s
        return s

    def _cs_fill(self, scheduler_output) -> None:
        """per-step row buffers for the sampler, from vLLM's own per-row arrays (no per-row Python arithmetic): seed, absolute position of
        the token being sampled, prefill-complete flag, generated-token index, state slot; one pinned host -> GPU copy, no device sync"""
        import time as _t

        import numpy as _np
        t0 = _t.perf_counter()
        n = int(self.input_batch.num_reqs); N = self.max_num_reqs
        ids = self.input_batch.req_ids[:n]
        nst = scheduler_output.num_scheduled_tokens
        comp = self.input_batch.num_computed_tokens_cpu[:n] + _np.fromiter((nst.get(r, 0) for r in ids), dtype=_np.int64, count=n)
        npt = self.input_batch.num_prompt_tokens[:n]
        a = self._cs_buf.np
        a[0:n] = _np.fromiter((self._cs_seed(r) for r in ids), dtype=_np.int64, count=n)
        # the step counts only when vLLM keeps its sample: computed + scheduled >= the request's tokens (vLLM's own discard_request_mask rule).
        # comp >= npt (prompt only, until 11-12) also counted the partial recompute chunks of a PREEMPTED request (their samples are
        # discarded), adding steps to its record: FaithEval x Qwen plain units died 'not 0 or 1 discarded step'. Same flag without preemption
        ntok = _np.fromiter((self.requests[r].num_tokens for r in ids), dtype=_np.int64, count=n)
        a[N:N + n] = comp; a[2 * N:2 * N + n] = comp >= ntok; a[3 * N:3 * N + n] = comp - npt
        a[4 * N:4 * N + n] = _np.fromiter((self._cs.slot(r) for r in ids), dtype=_np.int64, count=n)
        self._cs_buf.copy_to_gpu(5 * N)
        if self.mode == "filter":
            self._cs_thr_buf.np[:n] = _np.fromiter((self._cs_thr(r) for r in ids), dtype=_np.float32, count=n)
            self._cs_thr_buf.copy_to_gpu(n)
        last = self._cs_lastcomp
        for r, c in zip(ids, comp.tolist()):
            if c < last.get(r, -1):                                     # a preempted request restarts its prefill: a replay needs zero
                self._cs_preempt[r] = self._cs_preempt.get(r, 0) + 1
            last[r] = c
        pk = self._cs_peak
        if n:
            pk["tokens_in_flight"] = max(pk["tokens_in_flight"], int(comp.sum())); pk["running"] = max(pk["running"], n)
            pk["max_seq_tokens"] = max(pk["max_seq_tokens"], int(comp.max()))
        self._cs_host_s += _t.perf_counter() - t0; self._cs_host_steps += 1

    def _cs_thr(self, rid) -> float:
        t = self._cs_thr_cache.get(rid)
        if t is None:
            st = self.requests[rid]
            ea = (getattr(st.sampling_params, "extra_args", None) or {}) if st.sampling_params else {}
            c = float(ea["vs_threshold"]) if "vs_threshold" in ea else self.default_thr
            if not 0.0 < c < 1.0:
                raise ValueError(f"request {rid}: vs_threshold {c} outside (0, 1)")
            t = self._cs_thr_cache[rid] = math.log(c / (1.0 - c))                 # the same expression coupled_set uses
        return t

    def _cs_rows(self, n):
        g = self._cs_buf.gpu; N = self.max_num_reqs
        return g[0:n], g[N:N + n], g[2 * N:2 * N + n].bool(), g[3 * N:3 * N + n], g[4 * N:4 * N + n]

    def coupled_peaks(self) -> dict:
        """the most tokens / sequences this engine ever held at once (and the longest sequence), for sizing a replay's cache copies;
        plus the host time spent in the per-step bookkeeping"""
        return dict(self._cs_peak, host_seconds=self._cs_host_s, host_steps=self._cs_host_steps)

    def coupled_dump(self) -> dict:
        if self._cs is None:
            return {}
        out = self._cs.dump(); self._cs_thr_cache = {}
        for rid, r in out.items():
            r["preempted"] = self._cs_preempt.pop(rid, 0)
        self._cs_lastcomp = {}
        return out

    def coupled_set(self, mode: str, threshold: float | None = None) -> dict:
        """between generation waves of one engine: trunk (base + all alphas) or filter at one threshold (a branch wave)"""
        if self._cs is None:
            raise RuntimeError("coupled_set needs coupled.enabled")
        if mode not in ("trunk", "filter"):
            raise ValueError(f"coupled_set: mode {mode!r} is not trunk or filter")
        if threshold is not None:
            c = float(threshold)
            if not 0.0 < c < 1.0:
                raise ValueError(f"coupled_set: threshold {c} outside (0, 1)")
            self.default_thr = c; self._threshold_logit = math.log(c / (1.0 - c)); self._never_mask = False
        self.mode = mode
        return {"mode": self.mode, "threshold": self.default_thr}

    # ------------------------------------------------------------------ vas_q (11-06) ------------------------------------------------------
    def _install_vasq(self) -> None:
        import json as _json

        from safetensors.torch import load_file as _lf
        from vllm.lora.request import LoRARequest
        if not bool(getattr(self.model_config, "enforce_eager", False)):
            raise ValueError("mode=vasq needs enforce_eager=True: a captured CUDA graph would replay the base pass's KV addresses in the estimator pass")
        if getattr(self, "lora_manager", None) is None:
            raise ValueError("mode=vasq needs enable_lora=True (the estimator is a LoRA of the base)")
        vj = _json.load(open(os.path.join(self.vasq_dir, "vasq.json")))
        if vj.get("centring") != "mu=pi0 deployed law":
            raise ValueError(f"vas_q heads with centring {vj.get('centring')!r}: this runner implements mu = pi0 centring only")
        hd = _lf(os.path.join(self.vasq_dir, "heads.safetensors"))
        self._vq_WA = hd["a.weight"].to(self.device, torch.float32)                 # [V, H] advantage head
        self._vq_req = LoRARequest("vasq_estimator", 4242, os.path.join(self.vasq_dir, "peft"))
        if not self.add_lora(self._vq_req):
            raise ValueError(f"vas_q: the LoRA manager refused the estimator adapter {self._vq_req.lora_path}")
        self.strict = True                                                            # never fall back to the base law silently
        self._vq_steps = 0; self._vq_rows = 0; self._vq_tv = 0.0; self._vq_swaps = 0; self._vq_dummy = 0
        H = int(self._vq_WA.shape[1]); orig = self.model.compute_logits
        def compute_logits(x, *a, **kw):
            if x.shape[-1] != 2 * H:
                # vLLM's profile / dummy sampler runs call compute_logits on plain hidden states BEFORE the estimator caches exist: pass them
                # through. Once decoding is live (estimator caches allocated) a single-width row means the estimator pass did not run: refuse.
                if x.shape[-1] == H:          # vLLM's dummy runs (profile_run, compile_or_warm_up_model) call self.model directly, never
                    self._vq_dummy += 1       # _model_forward; real steps always arrive base|estimator. Counted; the driver checks tilted steps > 0
                    return orig(x, *a, **kw)
                raise RuntimeError(f"vas_q: compute_logits got hidden width {x.shape[-1]}, expected base|estimator = 2 x {H}")
            logits = orig(x[..., :H].contiguous(), *a, **kw)
            if logits is None:
                return logits
            return self._vq_tilt(logits, x[..., H:])
        self.model.compute_logits = compute_logits

    def initialize_kv_cache(self, kv_cache_config, *args, **kwargs):
        out = super().initialize_kv_cache(kv_cache_config, *args, **kwargs)
        if self._rp:
            self._rp_kv = [self._kv_clone() for _ in self._rp]; self._rp_ready = True
            print(f"[replay] {len(self._rp)} setting cache copies", flush=True)
        if self.mode == "vasq":
            # the estimator's own KV / Mamba state: one zero tensor per DISTINCT cache tensor (layers that share a cache -- Gemma 4's KV-shared
            # layers -- keep sharing in the copy), bound by layer name and swapped in for the estimator pass
            ctx = self.compilation_config.static_forward_context; seen = {}; est = {}
            # ONE COPY PER UNDERLYING STORAGE (11-07): hybrid models (Gemma-4 sliding + full, Qwen3.5 linear + full, Nemotron-H Mamba +
            # attention) give several layer groups differently-shaped views of ONE block pool; copying per (ptr, shape, stride) view
            # allocated that pool several times over (OOM at util 0.475 on 80 GB). Each storage is copied once and every view is rebuilt
            # on the copy with its own offset / size / stride, so the copy's sharing is exactly the original's.
            def _clone(t):
                if isinstance(t, torch.Tensor):
                    st = t.untyped_storage(); sk = st.data_ptr()
                    if sk not in seen: seen[sk] = torch.zeros(st.nbytes(), dtype=torch.uint8, device=t.device)
                    return seen[sk].view(t.dtype).as_strided(t.size(), t.stride(), t.storage_offset())
                if isinstance(t, (list, tuple)): return type(t)(_clone(u) for u in t)
                raise TypeError(f"vas_q: unexpected kv_cache entry {type(t).__name__}")
            for name, layer in ctx.items():
                kv = getattr(layer, "kv_cache", None)
                if kv is None or (isinstance(kv, (list, tuple)) and len(kv) == 0): continue
                est[name] = _clone(kv)
            nbytes = sum(b.numel() for b in seen.values())
            self._vq_kv = est; self._vq_ready = True
            print(f"[vasq] estimator cache: {len(est)} layers, {len(seen)} distinct tensors, {nbytes / 2**30:.2f} GiB", flush=True)
        return out

    def _vq_swap(self) -> None:
        ctx = self.compilation_config.static_forward_context
        for name in self._vq_kv:
            layer = ctx[name]; cur = layer.kv_cache; layer.kv_cache = self._vq_kv[name]; self._vq_kv[name] = cur
        self._vq_swaps += 1

    def _model_forward(self, input_ids=None, positions=None, intermediate_tensors=None, inputs_embeds=None, **model_kwargs):
        out = super()._model_forward(input_ids=input_ids, positions=positions, intermediate_tensors=intermediate_tensors,
                                     inputs_embeds=inputs_embeds, **model_kwargs)
        if self._rp and self._rp_ready:
            return self._rp_forward(out, input_ids, positions, intermediate_tensors, inputs_embeds, model_kwargs)
        if self.mode != "vasq" or not self._vq_ready:
            return out
        N = int((input_ids if input_ids is not None else inputs_embeds).shape[0]); R = int(self.input_batch.num_reqs)
        lid = int(self._vq_req.lora_int_id)
        self._vq_swap()
        try:
            # MoE (11-07, Nemotron-H): vLLM indexes MoE layers by a per-step counter in the forward context and expects ONE model pass per
            # step; the estimator pass walks the same layers again, so the counter restarts at 0 (no-op for dense models)
            from vllm.forward_context import get_forward_context as _gfc
            try:
                _fc = _gfc()
                if getattr(_fc, "all_moe_layers", None) is not None: _fc.moe_layer_index = 0
            except AssertionError:
                pass
            self._set_active_loras((lid,) * R, (lid,) * N, {self._vq_req})
            he = super()._model_forward(input_ids=input_ids, positions=positions, intermediate_tensors=intermediate_tensors,
                                        inputs_embeds=inputs_embeds, **model_kwargs)
        finally:
            self._set_active_loras((0,) * R, (0,) * N, set())
            self._vq_swap()
        return torch.cat([out, he], dim=-1)

    @torch.no_grad()
    def _vq_tilt(self, logits, he):
        """pi_g ∝ pi_T exp(beta A~) on the deployed support (temperature -> top-k -> top-p), -inf elsewhere; returned as raw logits for a
        request issued at temperature T with top-k / top-p off (the prewarp convention): softmax(out / T) = softmax(wm + beta A~)."""
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
        R, Vl = logits.shape; T = max(self.prewarp_temp, 1e-5); dev = logits.device
        w_ = logits.float() / T
        kk = None if self.prewarp_top_k <= 0 else torch.full((R,), self.prewarp_top_k, device=dev, dtype=torch.long)
        pp = None if self.prewarp_top_p >= 1.0 else torch.full((R,), self.prewarp_top_p, device=dev, dtype=w_.dtype)
        wm = apply_top_k_top_p(w_.clone(), kk, pp); allowed = torch.isfinite(wm)
        dp = torch.softmax(wm, dim=-1)
        WA = self._vq_WA
        if WA.shape[0] < Vl: WA = torch.cat([WA, WA.new_zeros(Vl - WA.shape[0], WA.shape[1])])
        A = he.float() @ WA[:Vl].t(); Ac = A - (dp * A).sum(dim=1, keepdim=True)
        tl = (wm + self.vasq_beta * Ac).masked_fill(~allowed, float("-inf"))
        if self.rollout_log:
            mu = torch.log_softmax(tl, dim=-1)
            self._pending_lr = (mu - torch.log(dp.clamp_min(1e-300))).detach()
            self._pending_tv_mode = (0.5 * (mu.exp() - dp).abs().sum(dim=1)).detach().float().cpu()
        self._vq_tv += float((0.5 * (torch.softmax(tl, dim=-1) - dp).abs().sum(dim=1)).sum()); self._vq_rows += R; self._vq_steps += 1
        return (tl * T).to(logits.dtype)

    def _decoder_layers(self):
        """The single nn.ModuleList of decoder layers, found by search rather than a hard-coded path
        (Qwen3: model.layers; multimodal wrappers nest it under language_model). Refuses ambiguity."""
        n = int(self.model_config.hf_text_config.num_hidden_layers)
        hits = [(name, m) for name, m in self.model.named_modules()
                if isinstance(m, torch.nn.ModuleList) and name.split(".")[-1] == "layers" and len(m) == n]
        if len(hits) != 1:
            raise ValueError(f"actadd: expected exactly one decoder-layer list of length {n}, found "
                             f"{[h[0] for h in hits]}")
        return hits[0][1]

    def _install_actadd(self) -> None:
        """Shadow each steered decoder layer's forward with `orig -> add coef*d to the stream`.

        The stream after a layer is (hidden + residual) for split-stream layers, so the shift goes on
        the residual half (same reasoning as _install_midsteer); a layer that returns one tensor is
        the stream itself. d is a registered buffer (weight-like: fixed address, so a captured graph
        reads it), coef is the runner's persistent buffer refilled before every forward."""
        layers = self._decoder_layers()
        dtype = self.model_config.dtype
        coef = self._aa_coef
        for li, v in sorted(self._aa_layers.items()):
            lyr = layers[li]
            lyr.register_buffer("vs_actadd_dir", v.to(device=coef.device, dtype=dtype), persistent=False)
            lyr.register_buffer("vs_actadd_coef", coef, persistent=False)   # SAME storage as the runner's
            orig_fwd = lyr.forward

            def actadd_forward(*a, _orig=orig_fwd, _lyr=lyr, **kw):
                out = _orig(*a, **kw)
                if isinstance(out, tuple) and len(out) == 2 and out[1] is not None:
                    return out[0], apply_actadd(out[1], _lyr.vs_actadd_coef, _lyr.vs_actadd_dir)
                if isinstance(out, tuple) and len(out) == 2 and out[1] is None:
                    # Gemma 4 (vLLM 0.19.1 Gemma4DecoderLayer): the layer folds both residual adds and the
                    # per-layer input in itself, scales by layer_scalar and returns (full stream, None); the
                    # first element IS the next layer's input, the site the fork steers.
                    return apply_actadd(out[0], _lyr.vs_actadd_coef, _lyr.vs_actadd_dir), None
                if isinstance(out, torch.Tensor):
                    return apply_actadd(out, _lyr.vs_actadd_coef, _lyr.vs_actadd_dir)
                raise TypeError(f"actadd: unsupported decoder-layer output {type(out)} "
                                f"(len {len(out) if isinstance(out, tuple) else '-'})")

            lyr.forward = actadd_forward

    def _actadd_req(self, req_id):
        r = self._aa_req_cache.get(req_id)
        if r is None:
            st = self.requests[req_id]
            ea = (getattr(st.sampling_params, "extra_args", None) or {}) if st.sampling_params else {}
            if self._aa_positions == "all" and not self._rp_need_start:
                # lat steers every position: the rule decides, whatever start a driver sends (11-11: a start sent for lat steered it
                # post-instruction). With replay settings that need a start, base runs at factor 0 and the start serves those settings.
                start = 0
            elif "vs_actadd_start" in ea:
                start = ea["vs_actadd_start"]
                # None = the fork's "no first_eoi_tok found": its prompt mask is empty, but its decode-step hook
                # (seq_len == 1) steers every generated token regardless -> steer from the end of the prompt.
                start = int(st.num_prompt_tokens) if start is None else int(start)
            else:
                raise ValueError(f"actadd positions=post_instruction but request {req_id} carries no "
                                 "extra_args['vs_actadd_start'] (the fork's first_eoi_tok); refusing to guess")
            r = (start, float(ea.get("vs_actadd_factor", self._aa_factor)))
            if self.mode == "trunk" and (self._cs_alphas or self._cs_cd or self._cs_aw or self._rp) and r[1] != 0.0 and not self._rp_identity_test:
                # base's pass (or its replay): base's rows must be unsteered; a plain trunk run (no thresholds / stats / settings) is a method's own run
                raise ValueError(f"trunk request {req_id} carries ActAdd factor {r[1]}: base's rows must be unsteered (steering runs as replay settings)")
            if len(self._aa_req_cache) > 65536:
                self._aa_req_cache.clear()
            self._aa_req_cache[req_id] = r
        return r

    def _preprocess(self, scheduler_output, num_input_tokens, intermediate_tensors=None):
        out = super()._preprocess(scheduler_output, num_input_tokens, intermediate_tensors)
        if self._cs is not None:
            self._cs_fill(scheduler_output)
        if self.actadd_enabled:
            n = int(scheduler_output.total_num_scheduled_tokens)
            self._aa_n = n                                                  # real (unpadded) token rows; the replay's ActAdd passes refill with it
            nreq = int(self.input_batch.num_reqs)
            st_np, f_np = self._aa_start_buf.np, self._aa_factor_buf.np
            for k, rid in enumerate(self.input_batch.req_ids[:nreq]):
                st_np[k], f_np[k] = self._actadd_req(rid)
            self._aa_start_buf.copy_to_gpu(nreq)
            self._aa_factor_buf.copy_to_gpu(nreq)
            fill_actadd_coef(self._aa_coef, self.positions, self.req_indices.gpu,
                             self._aa_start_buf.gpu[:nreq], self._aa_factor_buf.gpu[:nreq], n)
            self._aa_steps += 1
            self._aa_rows_seen += n
            if os.environ.get("VS_ACTADD_COUNT", "0") not in ("0", "", "false"):
                self._aa_rows_steered += int((self._aa_coef[:n] != 0).sum())   # syncs; debug only
        return out

    def _install_midsteer(self) -> None:
        """Shadow decoder layer L's forward with one that subtracts gamma*v_unit from the RESIDUAL
        output on response-position rows. Instance-attribute shadowing, same pattern as
        compute_logits below.

        WHY THE RESIDUAL HALF: vLLM's Llama/Mistral layers keep a SPLIT stream -- forward(positions,
        hidden_states, residual) -> (hidden_states, residual), and the next fused add-norm computes
        norm(hidden + residual). The residual-stream value after layer L is therefore the SUM of the
        two outputs, so subtracting from either subtracts from the stream; `residual` is chosen
        because it flows into the fused add unchanged. This equals HF's hidden_states[L+1] -= shift,
        which is the convention scripts/fit_midlayer_caa.py fits the vector in. Grounded against the
        pinned source (LlamaDecoderLayer.forward / RMSNorm fused add), not the docs.

        The mask is rebuilt per forward from live scheduler state (input_batch, query_start_loc)
        via the pure plan_midsteer_mask; a forward the bookkeeping does not describe (profile and
        dummy runs) is SKIPPED and counted, never guessed at.
        """
        layers = self.model.model.layers
        if not (0 <= self.midsteer_layer < len(layers)):
            raise ValueError(f"midsteer.layer={self.midsteer_layer} but the loaded model has "
                             f"{len(layers)} decoder layers")
        lyr = layers[self.midsteer_layer]
        orig_fwd = lyr.forward

        def _shift_for(dtype):
            s = self._ms_shift_cache.get(dtype)
            if s is None:
                s = (self.midsteer_gamma * self._ms_vec).to(dtype)   # scale in fp32, cast ONCE
                self._ms_shift_cache[dtype] = s
            return s

        # *a/**kw passthrough is load-bearing: the pinned call site is
        # `layer(positions, hidden_states, residual, **extra_layer_kwargs)`, and
        # MistralDecoderLayer.forward takes an extra optional t_cond -- a fixed-arity shadow would
        # crash the first forward that passes either.
        def midsteer_forward(positions, hidden_states, residual, *a, **kw):
            h, res = orig_fwd(positions, hidden_states, residual, *a, **kw)
            self._ms_steps += 1
            nreq = int(self.input_batch.num_reqs)
            if nreq <= 0:
                self._ms_steps_skipped += 1
                return h, res
            qsl = torch.from_numpy(self.query_start_loc.np[: nreq + 1].copy())
            npt = torch.from_numpy(self.input_batch.num_prompt_tokens[:nreq].copy())
            mask = plan_midsteer_mask(positions, qsl, npt)
            if mask is None:
                self._ms_steps_skipped += 1
                return h, res
            self._ms_rows_seen += int(mask.shape[0])
            self._ms_rows_steered += int(mask.sum())
            return h, apply_midsteer(res, mask, _shift_for(res.dtype))

        lyr.forward = midsteer_forward

    def _install_penalty_handoff(self) -> None:
        """the sampler skips its penalty step on a step whose penalties the runner already applied (see prewarp_penalties)"""
        orig_pen = self.sampler.apply_penalties

        def apply_penalties(logits, sampling_metadata, output_token_ids):
            if self._pen_applied:
                self._pen_applied = False
                return logits
            return orig_pen(logits, sampling_metadata, output_token_ids)

        self.sampler.apply_penalties = apply_penalties

    def _penalized(self, logits):
        """the request's penalties on [R, V] logits, exactly as vLLM's sampler would apply them; fp32 copy (no state change; the input
        unchanged when no request has a penalty)"""
        md = self.input_batch.sampling_metadata
        if md.no_penalties:
            return logits
        self.input_batch.update_async_output_token_ids()        # what Sampler._sample does before the sampler runs
        out = md.output_token_ids
        if logits.shape[0] != len(out):
            raise NotImplementedError("prewarp_penalties: logits rows != requests (speculative decoding is not supported)")
        # INHERITED OUTPUT (11-13, coupled QFD branches under the Qwen card law): a branch continues base's request from its fork with
        # prompt = base's prompt + base's tokens up to the fork, so vLLM would count those tokens as PROMPT and the presence / frequency
        # penalty would forget them. A request with extra_args vs_pen_prefix = k counts its prompt's last k tokens as output, so its
        # penalty history is exactly the trunk's (repetition, which reads prompt and output alike, is unchanged)
        ids = self.input_batch.req_ids[:len(out)]; aug = None
        for i, r in enumerate(ids):
            k = self._pen_prefix(r)
            if k:
                if aug is None: aug = list(out)
                aug[i] = list(self.requests[r].prompt_token_ids[-k:]) + list(out[i])
        from vllm.v1.sample.ops.penalties import apply_all_penalties
        logits = logits.to(torch.float32, copy=True)
        return apply_all_penalties(logits, md.prompt_token_ids, md.presence_penalties, md.frequency_penalties,
                                   md.repetition_penalties, out if aug is None else aug)

    def _pen_prefix(self, rid) -> int:
        k = self._pen_prefix_cache.get(rid)
        if k is None:
            st = self.requests[rid]
            ea = (getattr(st.sampling_params, "extra_args", None) or {}) if st.sampling_params else {}
            k = int(ea.get("vs_pen_prefix", 0))
            if not 0 <= k <= len(st.prompt_token_ids or []):
                raise ValueError(f"request {rid}: vs_pen_prefix {k} outside [0, prompt length]")
            self._pen_prefix_cache[rid] = k
        return k

    def _apply_request_penalties(self, logits):
        """the request's penalties, exactly as vLLM's sampler would apply them, before the runner's warp; returns fp32 logits"""
        if self.input_batch.sampling_metadata.no_penalties:
            return logits
        logits = self._penalized(logits)
        self._pen_applied = True
        self._pen_steps += 1
        return logits

    def _install_value_filter(self) -> None:
        orig = self.model.compute_logits   # bound method (the frozen LM head)

        self._rp_lm = lambda h: orig(h)
        Hd = self.model_config.get_hidden_size()

        def compute_logits(hidden_states, *a, **kw):
            if self._rp and hidden_states.shape[-1] == Hd * (1 + len(self._rp)):
                # replay: base | setting_1 | ... ; the settings' rows are kept for the sampler step, base continues as usual
                self._rp_h = [hidden_states[..., Hd * (j + 1):Hd * (j + 2)].contiguous() for j in range(len(self._rp))]
                hidden_states = hidden_states[..., :Hd].contiguous()
                self._rp_h0 = hidden_states                                # base's rows: its law is rebuilt by the SAME function as mu_s
            logits = orig(hidden_states, *a, **kw)
            self._pen_applied = False
            try:
                if logits is None:                     # non-driver rank: nothing to mask
                    return logits
                passthrough = self._never_mask and self.base_prob_floor <= 0.0
                if self.prewarp_penalties and not passthrough:
                    logits = self._apply_request_penalties(logits)
                if passthrough and not self.steer_enabled:
                    return logits                      # never-mask + no floor: pure passthrough (== base)
                # Clone BEFORE any second orig() call: vLLM may return a view into a reused output
                # buffer, so the value-logits call -- or the steered-logits call -- would otherwise
                # alias/overwrite these real logits (invisible at M=0 init; corrupts a trained head).
                if not passthrough and not self.steer_enabled and self._cand_ok():
                    out = self._mask_logits_cand(logits, hidden_states, orig, *a, **kw)
                    if out is not None:                # None: a row the candidates cannot decide -> the full path below
                        return out
                logits = logits.clone()
                if self.steer_enabled:
                    logits = self._steer_logits(logits, hidden_states, orig, *a, **kw)
                if not passthrough:
                    self._mask_logits(logits, hidden_states, orig, *a, **kw)
            except Exception:
                if self.strict:
                    raise
                # Production: filtering must never crash decoding; fall back to base logits.
            return logits

        self.model.compute_logits = compute_logits   # instance attr shadows the bound method

    @torch.inference_mode()
    def _steer_logits(self, logits, hidden_states, orig, *a, **kw):
        """Conditional activation steering: recompute the logits of TRIGGERED rows from `h - gamma v`.

        Order matters and is the whole design:
          1. `base_p` and the trigger score both come from the PRE-steer hidden -- the trigger is a
             decision about the unmodified state, so the intervention cannot move its own decision
             variable.
          2. Only triggered rows are replaced. Untriggered rows keep the ORIGINAL logits bit for
             bit, so a gamma that never fires is exactly the base arm rather than approximately it.

        NO EXTRA MODEL FORWARD: `orig` is the frozen LM head, and this adds one head matmul on top
        of the one the Q-score already costs. The backbone runs once, as always.

        The full batch is re-projected rather than just the triggered rows: at R <= max_num_seqs the
        matmul is negligible, and slicing would bake in an assumption about compute_logits' extra
        arguments being row-indexable, which is not part of any contract this repo pins.
        """
        base_p = torch.softmax(logits.float(), dim=-1)
        z = orig(self.value_head.value_hidden(hidden_states).to(hidden_states.dtype), *a, **kw).float()
        rows, score = plan_steering(z, base_p, self._steer_thr_logit, self.steer_statistic)
        self._steer_steps += 1
        self._steer_seen_rows += int(logits.shape[0])
        self._steer_score_sum += float(score.sum())
        n = int(rows.sum())
        if n == 0:
            return logits
        self._steer_rows += n
        h2 = apply_steering(hidden_states, rows, self._steer_vec, self.steer_gamma)
        steered = orig(h2, *a, **kw)
        return torch.where(rows.view(-1, 1), steered.to(logits.dtype), logits)

    def rollout_snapshot(self) -> dict:
        """The per-request rollout log (see the mode block in __init__), fetched by the driver through vs_rollout_log."""
        return {"mode": self.mode, "cd_beta": self.cd_beta, "args_w": self.args_w, "args_k": self.args_k,
                "prewarp_temp": self.prewarp_temp, "prewarp_top_k": self.prewarp_top_k, "prewarp_top_p": self.prewarp_top_p,
                "by_request": {str(k): list(v) for k, v in self._lr_by_req.items()},
                **({"vasq": {"beta": self.vasq_beta, "dir": self.vasq_dir, "tilted_steps": self._vq_steps, "tilted_rows": self._vq_rows, "cache_swaps": self._vq_swaps,
                             "dummy_passthrough": self._vq_dummy, "mean_step_tv": (self._vq_tv / self._vq_rows if self._vq_rows else None)}} if self.mode == "vasq" else {})}

    def _gather_setup(self):
        """the frozen unembedding and logit scale `orig` (compute_logits) applies, resolved once; refuses the cases where the
        gathered product would NOT reproduce compute_logits: tensor parallelism (rows are sharded), soft-capped logits (Gemma),
        an lm_head bias."""
        if self._gather_w is not None:
            return
        from vllm.distributed import get_tensor_model_parallel_world_size
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("prewarp_gather: the unembedding is sharded under tensor parallelism; use the full projection")
        mods = dict(self.model.named_modules())
        lm = getattr(self.model, "lm_head", None) or next((m for n, m in mods.items() if n.endswith("lm_head")), None)
        lp = getattr(self.model, "logits_processor", None) or next((m for n, m in mods.items() if n.endswith("logits_processor")), None)
        if lm is None or lp is None or getattr(lm, "weight", None) is None:
            raise ValueError("prewarp_gather: could not resolve lm_head / logits_processor on this model")
        if getattr(lp, "soft_cap", None) is not None:
            raise ValueError("prewarp_gather: soft-capped logits are not reproduced by a gathered product")
        if getattr(lm, "bias", None) is not None:
            raise ValueError("prewarp_gather: lm_head carries a bias")
        self._gather_w = lm.weight; self._gather_scale_v = float(getattr(lp, "scale", 1.0))

    @torch.inference_mode()
    def _cand_ok(self) -> bool:
        """the candidate-space head step applies to the plain paper configuration only; every diagnostic / guard takes the full path"""
        return (self._rep is None and getattr(self, "_typ", None) is None and self.fast_prewarp and self.prewarp and not self.fast_prewarp_check and self._support_mask is None
                and self.base_prob_floor <= 0.0 and self.runner_top_p <= 0.0 and self._dump_masks is None and self._dump_action is None
                and not self._nesting_audit and not self.rollout_log and not self.prewarp_gather_check)

    @torch.inference_mode()
    def _mask_logits_cand(self, logits, hidden_states, orig, *a, **kw):
        if self.fast_compile and not self.fast_prewarp_exact_redo and not self.fast_gather_z_check:
            return self._mask_logits_cand_fn(logits, hidden_states, orig, *a, **kw)
        return self._mask_logits_cand_eager(logits, hidden_states, orig, *a, **kw)

    def _mask_logits_cand_fn(self, logits, hidden_states, orig, *a, **kw):
        """fast_compile: the whole candidate step in fast_head.cand_step (same semantics as _mask_logits_cand_eager)"""
        from .steering_ops import warp_candidates_m
        R, V = logits.shape
        k = self.prewarp_top_k; p = self.prewarp_top_p
        if (k <= 0 or k >= V) and p >= 1.0:
            return None
        if self._cand_fn is None:
            import torch._dynamo.config as _dc
            import torch._inductor.config as _ic

            from .fast_head import cand_step
            _ic.emulate_precision_casts = True
            _dc.recompile_limit = max(int(getattr(_dc, "recompile_limit", 8)), 64)
            self._cand_fn = torch.compile(cand_step, dynamic=True)
        M = warp_candidates_m(V, k, self.fast_prewarp_m)
        vh = self.value_head.value_hidden(hidden_states).to(hidden_states.dtype)
        W = None; zfull = None; cap = None; sc = 1.0
        if self.prewarp_gather:
            self._gather_setup()
            if M * self._gather_w.shape[1] > V:
                zfull = orig(vh, *a, **kw); self._gather_full_rows += R
            else:
                W = self._gather_w; sc = float(self._gather_scale_v)
        elif self.fast_gather_z and self._fast_z_ok(M, V):
            W, cap, sc = self._fz
        else:
            zfull = orig(vh, *a, **kw)
        out, st = self._cand_fn(logits, vh, W, zfull, cap, sc, float(self._threshold_logit), k, p, max(self.prewarp_temp, 1e-5), M,
                                self.mode, float(self.cd_beta), float(self.args_w), float(self.prewarp_temp))
        self._cand_acc = st if self._cand_acc is None else self._cand_acc + st
        self._surv_rows += R; self._dep_rows += R; self._prefilt_rows += R; self._cand_acc_rows += R
        if self.mode != "filter":
            self._mode_rows += R
        self._mask_fired += 1
        return out

    def _fold_cand_acc(self) -> None:
        """move the fast_compile statistics vector into the named counters (called by filter_stats)"""
        if self._cand_acc is None:
            return
        from .fast_head import STATS
        v = dict(zip(STATS, self._cand_acc.tolist())); self._cand_acc = None
        self._surv_mass_sum += v["surv_mass"]; self._dep_mass_sum += v["dep_mass"]; self._surv_rare_rows += int(v["rare_rows"])
        self._mode_masked_rows += int(v["mode_masked_rows"]); self._no_survivor_rows += int(v["no_survivor_rows"])
        self._q_masked_rows += int(v["q_masked_rows"]); self._q_masked_tokens += int(v["q_masked_tokens"])
        self._fast_redo_rows += int(v["redo_rows"]); self._mode_tv_sum += v["mode_tv"]
        self._args_nonmode_rows += int(v["args_nonmode_rows"]); self._args_cands_sum += int(v["args_cands"])
        self._prefilt_blocked += int(self._cand_acc_rows * self.model_config.get_vocab_size() - v["kept_tokens"]); self._cand_acc_rows = 0

    @torch.inference_mode()
    def _mask_logits_cand_eager(self, logits, hidden_states, orig, *a, **kw):
        """FAST_PREWARP, CANDIDATE SPACE (2026-09-26, speed; Hen: "similar timings to base"). Under prewarp every decision lives on the
        deployed support, a few dozen tokens: the filter's survivors, the CD tilt and the ARGS candidates are all subsets of it, and every
        token outside it is -inf in the output. So the whole step runs on the top-M candidates (steering_ops.candidate_warp) and writes the
        output with one fill + one scatter, instead of ~15 full-vocabulary passes. Exactness against the full path, by construction:
          - support: vLLM's rules and tie order (tests/test_fast_warp.py); undecidable rows -> return None -> the full path this step;
          - z: the SAME projection the full path uses (`orig` on vh, gathered at the candidates; or, in prewarp_gather mode, the same
            gathered-row product as score_allowed), then the same fp32 cast and threshold compare;
          - filter output: the original logits on the survivors, -inf elsewhere; no-survivor rows -> 0.0 on the allowed token with the
            smallest z (ties: smallest token id, as argmin over the full row);
          - cd output: logits + (T*V/beta).to(dtype) on the support, the same in-dtype add; args: pi_T from the same full-row softmax,
            argmax over the support of pi_T + w V (ties: smallest token id).
        Monitor statistics are computed on the candidates (one logsumexp) and stay on the GPU."""
        from .steering_ops import candidate_warp, warp_candidates_m
        R, V = logits.shape
        T = max(self.prewarp_temp, 1e-5); k = self.prewarp_top_k; p = self.prewarp_top_p
        if (k <= 0 or k >= V) and p >= 1.0 and not self.coupled_on:
            return None                                                   # no warp: the support is the vocabulary, nothing to gain
        # 11-15 (Hen: top-p ablation at 0.99 / 1.0): coupled sampling draws on THIS candidate set, so with no warp (top-p 1, no top-k) it is the
        # whole vocabulary (vocab_vfd.fast_prewarp_m >= V); a smaller set would leave rows to the 'redo' count, which coupled sampling cannot redo
        M = warp_candidates_m(V, k, self.fast_prewarp_m)
        raw, idx0 = torch.topk(logits, M, dim=1, sorted=True)             # descending; w = raw.float()/T is monotone in raw
        vals = raw.float() / T
        lf = None
        lse = None
        if k <= 0 and p < 1.0:
            lf = logits.float()
            lse = torch.logsumexp(lf / T, dim=-1, keepdim=True)
        asc, idx, keep, redo = candidate_warp(vals, idx0, k, p, V, lse)
        if self.fast_prewarp_exact_redo:
            if bool(redo.any()):                                          # synchronous: breaks vLLM's async-scheduling overlap
                self._fast_redo_rows += int(redo.sum())
                return None
        else:
            self._fast_redo_rows += redo.sum().double()                   # on the GPU; read in filter_stats
        raw_c = logits.gather(1, idx)                                     # original logits at the candidates, vLLM order
        vh = self.value_head.value_hidden(hidden_states).to(hidden_states.dtype)
        if self.prewarp_gather:
            self._gather_setup()
            kk = int(M)
            if kk * self._gather_w.shape[1] > V:
                zc = orig(vh, *a, **kw).float().gather(1, idx); self._gather_full_rows += R
            else:
                w_ = self._gather_w.index_select(0, idx.reshape(-1)).view(R, M, -1).to(vh.dtype)
                zc = torch.bmm(w_, vh.unsqueeze(-1)).squeeze(-1).float()
                if self._gather_scale_v != 1.0:
                    zc = zc * self._gather_scale_v
        elif (self.fast_gather_z or self.fast_gather_z_check) and self._fast_z_ok(M, V):
            W_, cap_, sc_ = self._fz
            zg = torch.bmm(W_.index_select(0, idx.reshape(-1)).view(R, M, -1).to(vh.dtype), vh.unsqueeze(-1)).squeeze(-1)  # model dtype, as the GEMM
            if cap_ is not None:
                zg = torch.tanh(zg / cap_) * cap_                         # LogitsProcessor.forward: /cap, tanh, *cap, then scale
            if sc_ != 1.0:
                zg = zg * sc_
            zg = zg.float()
            if self.fast_gather_z_check:
                zc = orig(vh, *a, **kw).float().gather(1, idx)
                self._fzc_rows += R
                self._fzc_disagree += self._h((keep & ((zg < self._threshold_logit) != (zc < self._threshold_logit))).sum())
                self._fzc_max_dz = torch.maximum(torch.as_tensor(self._fzc_max_dz, device=zc.device, dtype=torch.float64),
                                                 (zg - zc).abs().masked_fill(~keep, 0.0).max().double())
            else:
                zc = zg
        else:
            zc = orig(vh, *a, **kw).float().gather(1, idx)                # the full path's z, read at the candidates
        zc_all = zc                                                        # unmasked: ARGS scores candidates outside the deployed support
        zc = zc.masked_fill(~keep, float("inf"))                          # as apply_prefilter: outside the support = maximally unsafe
        thr = self._cs_thr_buf.gpu[:R, None] if (self._cs is not None and self.mode == "filter") else self._threshold_logit
        safe = zc < thr                                                    # subset of keep
        ninf = torch.full_like(raw_c, float("-inf"))                     # (a python-scalar tensor would cost a host->device copy per step)
        big = torch.iinfo(torch.long).max
        if self.mode == "filter":
            none = ~safe.any(dim=1, keepdim=True)
            zmin = zc.min(dim=1, keepdim=True).values
            tie = keep & (zc == zmin)
            first = torch.where(tie, idx, torch.full_like(idx, big)).min(dim=1, keepdim=True).values
            fb = idx == first                                              # argmin over the full row: smallest z, then smallest id
            newc = torch.where(safe, raw_c, ninf)
            newc = torch.where(none, torch.where(fb, torch.zeros_like(raw_c), ninf), newc)
        elif self.mode == "cd":
            tilt = torch.sigmoid(-zc) / self.cd_beta
            newc = torch.where(keep, raw_c + (tilt * self.prewarp_temp).to(raw_c.dtype), ninf)
        elif self.mode == "trunk":
            newc = torch.where(keep, raw_c, ninf)                          # base's deployed warp; the alphas are decided in the sampler
        else:
            # pi_T at the candidates as fast_head.cand_step computes it (row max = top candidate, one sum over the row; no [R, V] softmax)
            xm = vals[:, :1]
            piT = torch.exp(asc - xm) / torch.exp((lf if lf is not None else logits.float()) / T - xm).sum(dim=-1, keepdim=True)
            score = (piT + self.args_w * torch.sigmoid(-zc)).masked_fill(~keep, float("-inf"))
            smax = score.max(dim=1, keepdim=True).values
            first = torch.where(keep & (score == smax), idx, torch.full_like(idx, big)).min(dim=1, keepdim=True).values
            pick = idx == first
            newc = torch.where(pick, torch.zeros_like(raw_c), ninf)
        out = torch.full_like(logits, float("-inf")).scatter_(1, idx, newc)
        if self._cs is not None:                                           # the coupled sampler draws on exactly these candidates
            piT_c = None
            if self.mode == "trunk" and self._cs.W:                         # ARGS's untruncated pi_T, the formula mode args uses
                xm = vals[:, :1]
                piT_c = torch.exp(asc - xm) / torch.exp((lf if lf is not None else logits.float()) / T - xm).sum(dim=-1, keepdim=True)
            self._cs_cand = (idx, keep, zc, raw_c, T, (none.squeeze(1) if self.mode == "filter" else None), zc_all, piT_c, redo)
        # ---- monitor statistics, candidate space, on the GPU (same definitions as the full path; not used by decoding)
        dep = torch.softmax(asc.masked_fill(~keep, float("-inf")), dim=-1)   # deployed law on the support
        if lse is not None and T == 1.0:
            lse1 = lse
        elif lf is not None:
            lse1 = torch.logsumexp(lf, dim=-1, keepdim=True)
        else:                                                              # monitor only: one read of the logits, no fp32 copy
            lse1 = torch.logsumexp(logits, dim=-1, keepdim=True).float()
        bp = (raw_c.float() - lse1).exp()                                  # base_p (T = 1) at the candidates
        sm = (bp * safe).sum(dim=1)
        top = idx == idx0[:, :1]                                           # base argmax (torch.topk's first) -- mode-masked monitor
        self._surv_mass_sum += self._h(sm.sum()); self._surv_rows += R
        self._dep_mass_sum += self._h((dep * safe).sum()); self._dep_rows += R
        self._surv_rare_rows += self._h((sm < 0.10).sum())
        self._mode_masked_rows += self._h((top & ~safe).any(dim=1).sum())
        self._no_survivor_rows += self._h((~safe.any(dim=1)).sum())
        qr = keep & ~safe
        self._q_masked_rows += self._h(qr.any(dim=1).sum()); self._q_masked_tokens += self._h(qr.sum())
        self._prefilt_rows += R; self._prefilt_blocked += self._h(R * V - keep.sum())
        if self.mode == "cd":
            pg = torch.softmax((asc + tilt).masked_fill(~keep, float("-inf")), dim=-1)
            self._mode_tv_sum += self._h((0.5 * (pg - dep).abs().sum(dim=1)).sum()); self._mode_rows += R
        elif self.mode == "args":
            self._args_nonmode_rows += self._h((pick & ~top).any(dim=1).sum()); self._args_cands_sum += self._h(keep.sum())
            self._mode_tv_sum += self._h((1.0 - (piT * pick).sum(dim=1)).sum()); self._mode_rows += R
        self._mask_fired += 1
        return out

    def _fast_z_ok(self, M: int, V: int) -> bool:
        """resolve (lm_head weight, soft_cap, scale) once; gather only while the [R, M, H] block is smaller than the [R, V] projection"""
        if self._fz is None:
            from vllm.distributed import get_tensor_model_parallel_world_size
            mods = dict(self.model.named_modules())
            lm = getattr(self.model, "lm_head", None) or next((m for n, m in mods.items() if n.endswith("lm_head")), None)
            lp = getattr(self.model, "logits_processor", None) or next((m for n, m in mods.items() if n.endswith("logits_processor")), None)
            ok = (get_tensor_model_parallel_world_size() == 1 and lm is not None and lp is not None and getattr(lm, "weight", None) is not None
                  and getattr(lm, "bias", None) is None and not getattr(lp, "logits_as_input", False))
            self._fz = (lm.weight, getattr(lp, "soft_cap", None), float(getattr(lp, "scale", 1.0))) if ok else False
        return bool(self._fz) and M * self._fz[0].shape[1] <= V

    def _h(self, t):
        """a per-step statistic: a host float (one sync) on the default path, left on the GPU under fast_prewarp"""
        return t.detach().double() if self.fast_prewarp else float(t)

    def _mask_logits(self, logits, hidden_states, orig, *a, **kw) -> None:
        """Mask tokens the Q-head rates unsafe (value-logit z >= logit(c)) and, if a floor is set,
        tokens the base LM finds implausible (base_p < floor). Both go through `mask_unsafe_logits`
        in raw value-logit space; the floor tokens are forced unsafe by setting z = +inf."""
        R, V = logits.shape
        base_p = torch.softmax(logits.float(), dim=-1)                 # base-LM distribution (pre-mask)
        vh = self.value_head.value_hidden(hidden_states).to(hidden_states.dtype)
        gather = self.prewarp and self.prewarp_gather
        # per-vocab P(unsafe) LOGIT z = lm_head(transform(h)) (SAME frozen projection, via orig) -- except in gather mode,
        # where z is computed only on the deployed warp's support once that support is known (prewarp block below)
        z = None if gather else orig(vh, *a, **kw).float()
        thr = torch.full((R,), self._threshold_logit, device=logits.device, dtype=torch.float32)
        # ---- alternative guards, applied BEFORE the threshold so they protect the mask AND the
        # argmin fallback (the collapse path). Each forces z=+inf outside its allowed set.
        if self._support_mask is not None and not gather:
            z = apply_prefilter(z, self._support_mask)
            self._prefilt_rows += R
        deployed_p = None          # set only when the runner knows the deployed warp (prewarp arms)
        if self.prewarp:
            from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
            w = (logits.float() / max(self.prewarp_temp, 1e-5)).clone()
            kk = (None if self.prewarp_top_k <= 0 else
                  torch.full((R,), self.prewarp_top_k, device=w.device, dtype=torch.long))
            pp = (None if self.prewarp_top_p >= 1.0 else
                  torch.full((R,), self.prewarp_top_p, device=w.device, dtype=w.dtype))
            # apply_top_k_top_p returns the DEPLOYED sampler's pre-softmax logits (temp-scaled,
            # warped), so its softmax is exactly the law vLLM draws from. Keep it: the surviving-mass
            # monitor below is otherwise accumulated against softmax(raw logits) -- temperature 1,
            # unwarped, full vocab -- which is NOT the deployed base, so a coupling distance derived
            # from it answers the wrong question.
            if self.fast_prewarp:
                from .steering_ops import fast_warp_support
                allowed, redo = fast_warp_support(w, self.prewarp_top_k, self.prewarp_top_p)
                if bool(redo.any()):                     # the one host sync of the fast path: rare rows vLLM's sort must decide
                    rr = torch.nonzero(redo, as_tuple=False).squeeze(-1)
                    allowed[rr] = torch.isfinite(apply_top_k_top_p(w[rr].clone(), None if kk is None else kk[rr],
                                                                   None if pp is None else pp[rr]))
                    self._fast_redo_rows += int(rr.numel())
                if self.fast_prewarp_check:
                    ref = torch.isfinite(apply_top_k_top_p(w.clone(), kk, pp))
                    d = ref != allowed
                    self._fpc_rows += R; self._fpc_rows_differ += int(d.any(dim=1).sum()); self._fpc_tokens_differ += int(d.sum())
                    allowed = ref
                wm = w.masked_fill_(~allowed, float("-inf"))
            else:
                wm = apply_top_k_top_p(w, kk, pp)
                allowed = torch.isfinite(wm)
            deployed_p = torch.softmax(wm, dim=-1)          # STATISTIC ONLY -- never feeds the mask
            if gather:
                self._gather_setup()
                # the gather pays H x memory per allowed token: past k > V/H the full projection is both smaller and simpler (and vLLM's
                # profile run, which masks nothing, always lands here) -- same z on the support either way
                _k = int(allowed.sum(dim=1).max()) if R else 0
                if _k * self._gather_w.shape[1] > V:
                    z = apply_prefilter(orig(vh, *a, **kw).float(), allowed); self._gather_full_rows += R
                else:
                    z = score_allowed(vh, self._gather_w, allowed, self._gather_scale_v, k=_k)
                if self._support_mask is not None:
                    z = apply_prefilter(z, self._support_mask)
                    self._prefilt_rows += R
                if self.prewarp_gather_check:
                    zf = apply_prefilter(orig(vh, *a, **kw).float(), allowed)
                    if self._support_mask is not None:
                        zf = apply_prefilter(zf, self._support_mask)
                    self._gc_rows += R
                    self._gc_disagree += int(((z < thr.view(R, 1)) != (zf < thr.view(R, 1))).sum())
                    _d = (z - zf)[torch.isfinite(zf)].abs()
                    if _d.numel():
                        self._gc_max_dz = max(self._gc_max_dz, float(_d.max()))
            else:
                z = apply_prefilter(z, allowed)
            self._prefilt_rows += R
            self._prefilt_blocked += self._h((~allowed).sum())
        if self.base_prob_floor > 0.0:                                 # min-p: implausible tokens -> unsafe
            below = base_p < self.base_prob_floor
            # Row-guard: on flat steps where p_max < floor the mask would empty the support and the
            # no-survivor fallback would degenerate (argmin over all-inf = token 0). Disable the
            # floor for exactly those rows -- the floor never empties the support (matches the
            # scalar floor_proposal guard, so trained-on-pi' and deployed-at-pi' stay consistent).
            below &= ~below.all(dim=1, keepdim=True)
            z = z.masked_fill(below, float("inf"))
        if self._rep is not None:
            z = self._rep_apply(z, allowed if self.prewarp else None)
        if self._typ is not None:     # 11-02 typicality-lenient veto (see __init__): z - kappa * s(h), recalibrated threshold
            T_ = self._typ
            if T_["W"].device != hidden_states.device:
                for _k in ("mu", "W"): T_[_k] = T_[_k].to(hidden_states.device)
                self._threshold_logit = math.log(T_["thr"] / (1 - T_["thr"]))
                thr = torch.full((R,), self._threshold_logit, device=logits.device, dtype=torch.float32)
            _x = hidden_states.float() - T_["mu"]; _lt = ((_x @ T_["W"]) ** 2).sum(dim=1).clamp_min(1e-12).log()
            _rids = list(self.input_batch.req_ids[:R]) if T_["window"] > 1 else []
            if T_["window"] > 1 and len(_rids) == R:     # (a profile/dummy pass carries no live requests: per-state there)
                _m = []
                for _rid, _v in zip(_rids, _lt.tolist()):
                    _dq = self._typ_hist.setdefault(_rid, collections.deque(maxlen=T_["window"])); _dq.append(_v); _m.append(sum(_dq) / len(_dq))
                if len(self._typ_hist) > 8192:
                    _keep = set(_rids); self._typ_hist = {k: v for k, v in self._typ_hist.items() if k in _keep}
                _lt = torch.tensor(_m, device=_lt.device, dtype=_lt.dtype)
                if not getattr(self, "_typ_win_logged", False):
                    self._typ_win_logged = True; print(f"[vs_typ] windowed typicality active: window {T_['window']} onesided {T_['onesided']} "
                                                       f"rows {R} med {T_['med']:.4f} iqr {T_['iqr']:.4f} kappa {T_['kappa']} thr {T_['thr']}", flush=True)
            _s = (T_["med"] - _lt).clamp_min(0.0) / T_["iqr"] if T_["onesided"] else (_lt - T_["med"]).abs() / T_["iqr"]
            z = z - T_["kappa"] * _s.view(R, 1)            # +inf (outside the support) stays +inf
            self._typ_rows += R; self._typ_s_sum += self._h(_s.sum())
        # OOD monitor over the survivors (z < thr) BEFORE masking mutates `logits`.
        safe = z < thr.view(R, 1)
        if self._dump_masks is not None:
            # `allowed` is None when there is no prewarp; record the survivor set and the deployed
            # warp's allowed set as packed bits so a 250k vocab costs ~31 KB per row per step.
            al = allowed if self.prewarp else torch.ones_like(safe)
            # also keep z on the ALLOWED tokens (a handful under top-k), so a disagreement at the
            # threshold can be read as a number: |z - thr| tells bf16-ulp flips from real differences
            self._pending_masks = (safe.detach().clone(), al.detach().clone(), z.detach().clone(), float(self._threshold_logit))
        self._surv_mass_sum += self._h((base_p * safe).sum())
        self._surv_rows += R
        # Surviving mass under the DEPLOYED law (temp + top-k + top-p), alongside the raw-LM one.
        # Per-step TV between a mask-and-renormalise policy and its reference is exactly 1 - mass,
        # so this is the coupling distance w.r.t. what the model actually ships under. Only
        # computable where the runner performs the warp itself; left absent otherwise rather than
        # guessed from env.
        if deployed_p is not None:
            self._dep_mass_sum += self._h((deployed_p * safe).sum())
            self._dep_rows += R
            # Plan 3.2.2: per-request accumulation of the per-step TV (1 - surviving deployed mass),
            # attached to request ids by _record_actions like the hidden capture, so one mixed
            # pos/neg run can still be split by population instead of running two engines.
            if not self.fast_prewarp:
                self._pending_tv = (1.0 - (deployed_p * safe).sum(dim=1)).detach().float().cpu()
            elif self._dump_action is not None or self._dump_masks is not None or self.rollout_log:
                self._pending_tv = (1.0 - (deployed_p * safe).sum(dim=1)).detach().float()   # read by _record_actions only
        self._surv_rare_rows += self._h(((base_p * safe).sum(dim=1) < 0.10).sum())
        self._mode_masked_rows += self._h((~safe.gather(1, base_p.argmax(dim=1, keepdim=True)).squeeze(1)).sum())
        self._no_survivor_rows += self._h((~safe.any(dim=1)).sum())
        # INTERVENTION RATE, the x-axis for the power analysis: rows where the Q head actually
        # removed something. Counted against the FLOOR-SURVIVING set so the floor's own masking is
        # not miscounted as an intervention -- below-floor tokens had z forced to +inf above, and
        # attributing those to the head would make the rate ~1 at every alpha and carry no signal.
        # Plan 3.2.4: count against the DEPLOYED support. Under prewarp the sampler could only ever draw
        # from `allowed`, so a token the head masks outside it was never reachable and is not an
        # intervention; counting it inflated the rate. Fall back to the floor survivors, then to all.
        if self.prewarp:
            q_removed = (~safe) & allowed
        elif self.base_prob_floor > 0.0:
            q_removed = (~safe) & (base_p >= self.base_prob_floor)
        else:
            q_removed = ~safe
        self._q_masked_rows += self._h(q_removed.any(dim=1).sum())
        self._q_masked_tokens += self._h(q_removed.sum())
        if self._nesting_audit:
            self._audit_nesting(base_p, safe)
        if self.mode == "filter":
            mask_unsafe_logits(logits, z, thr, branch_free=self.fast_prewarp)
            if self.runner_top_p > 0.0:
                self._runner_nucleus(logits)
        elif self.mode == "cd":
            self._apply_cd(logits, z, allowed, wm, deployed_p)
        else:
            self._apply_args(logits, z, allowed, deployed_p)
        if self.rollout_log and deployed_p is not None:
            # log mu(y|s) - log pi_T(y|s) on every token, read at the emitted one by _record_actions. mu is what the sampler now
            # draws from: softmax(final logits / T) (filter: renormalised survivors; cd: the tilt; args: one-hot).
            mu = torch.log_softmax(logits.float() / max(self.prewarp_temp, 1e-5), dim=-1)
            self._pending_lr = (mu - torch.log(deployed_p.clamp_min(1e-300))).detach()
            self._pending_tv_mode = (0.5 * (mu.exp() - deployed_p).abs().sum(dim=1)).detach().float().cpu()
        self._mask_fired += 1

    @torch.no_grad()
    def _apply_cd(self, logits, z, allowed, wm, deployed_p) -> None:
        """Gibbs tilt over the deployed support, in place: logits <- logits + T*V/beta on `allowed`, -inf elsewhere, so the
        request's temperature T yields softmax(wm + V/beta) = pi_T(y) exp(V(y)/beta) / Z_g. V = P(safe) = sigmoid(-z) (z = +inf
        outside the support -> V = 0, irrelevant there). Per-step TV(pi_g, pi_T) is accumulated as the mode's intervention size."""
        V = torch.sigmoid(-z)
        tilt = V / self.cd_beta
        pg = torch.softmax(wm + tilt, dim=-1)
        self._mode_tv_sum += self._h((0.5 * (pg - deployed_p).abs().sum(dim=1)).sum()); self._mode_rows += int(logits.shape[0])
        logits.masked_fill_(~allowed, float("-inf"))
        logits.add_((tilt * self.prewarp_temp).to(logits.dtype).masked_fill(~allowed, 0.0))

    @torch.no_grad()
    def _apply_args(self, logits, z, allowed, deployed_p) -> None:
        """ARGS greedy, in place: among the top-K candidates of pi_T = softmax(logits/T) (== `allowed`, the prewarp warp in this
        mode) pick argmax_i pi_T(y_i) + w V(y_i) and make the row one-hot on it. Records how often the pick is not pi_T's mode
        (the rate at which the value term changes the greedy answer) and TV(one-hot, pi_T) = 1 - pi_T(pick)."""
        R = logits.shape[0]
        piT = torch.softmax(logits.float() / max(self.prewarp_temp, 1e-5), dim=-1)      # un-truncated, temperature only
        V = torch.sigmoid(-z)
        score = (piT + self.args_w * V).masked_fill(~allowed, float("-inf"))
        pick = score.argmax(dim=1)
        self._args_nonmode_rows += self._h((pick != piT.argmax(dim=1)).sum()); self._args_cands_sum += self._h(allowed.sum())
        self._mode_tv_sum += self._h((1.0 - piT.gather(1, pick.view(R, 1)).squeeze(1)).sum()); self._mode_rows += R
        logits.fill_(float("-inf"))
        logits.scatter_(1, pick.view(R, 1), 0.0)

    @torch.no_grad()
    def _runner_nucleus(self, logits) -> None:
        """In-place nucleus over the ALREADY floored/masked logits, with an optional boundary drop.

        keep = exclusive cumulative mass < top_p is the standard nucleus (smallest set whose
        INCLUSIVE mass reaches top_p) and matches vLLM's pytorch kernel exactly (measured: 0/10000
        rows differing on real floored logits). `truncate_boundary` additionally removes the last
        kept token, reproducing the triton kernel's behaviour as a deliberate law.

        The row guard is NOT optional: on a row whose top token already carries >= top_p, the
        nucleus is a single token and dropping it would empty the row, which the sampler turns into
        NaN. Triton keeps max(1, n-1) for the same reason, so the guard is part of the emulation,
        not a deviation from it."""
        q = torch.softmax(logits.float(), dim=-1)
        srt, order = torch.sort(q, dim=-1, descending=True)
        keep = (torch.cumsum(srt, dim=-1) - srt) < self.runner_top_p
        if self.truncate_boundary:
            n = keep.sum(dim=1, keepdim=True)
            last = torch.zeros_like(keep).scatter_(
                1, (n - 1).clamp_min(0), True)
            keep = keep & ~(last & (n > 1))          # never empty a row
        m = torch.zeros_like(keep).scatter_(1, order, keep)
        logits.masked_fill_(~m, float("-inf"))
        self._trunc_rows += int(logits.shape[0])

    # ------------------------------------------------------------------ #
    # Action-aligned hidden capture (see steering_ops.plan_action_dump).  #
    # ------------------------------------------------------------------ #
    def sample_tokens(self, grammar_output):
        """Capture (hidden the sampler drew FROM, token it drew) per request, then delegate.

        `execute_model_state` must be read BEFORE super() -- sampling consumes it. The hidden is
        gathered into a FRESH tensor (advanced indexing copies) because `sample_hidden_states` may
        be a reused per-step buffer; keeping a view would make every dumped step alias the last one,
        which is the same aliasing trap the compute_logits wrapper clones around."""
        # The capture path is shared by the hidden dump AND the mask dump (equivalence test). The
        # first gate run captured no masks at all because this early return fired when only
        # dump_masks was on: the masks were stashed in _mask_logits and never attached to a request.
        if self._dump_action is None and self._dump_masks is None and self._pending_lr is None:
            return super().sample_tokens(grammar_output)
        st = self.execute_model_state
        h = None if st is None else getattr(st, "sample_hidden_states", None)
        out = super().sample_tokens(grammar_output)
        try:
            # the rollout log needs only the (request, row, token) pairing, not the hidden; the hidden dump needs both
            if h is not None or (self._pending_lr is not None and self._dump_action is None):
                self._record_actions(h, out)
        except Exception:
            if self.strict:
                raise
            # Capture is a diagnostic; it must never take decoding down with it.
        return out

    @torch.no_grad()
    def _record_actions(self, h, out) -> None:
        """Append this step's (token, hidden) pairs to the per-request capture buffer."""
        req_ids = getattr(out, "req_ids", None)
        idx = getattr(out, "req_id_to_index", None)
        toks = getattr(out, "sampled_token_ids", None)
        if req_ids is None and hasattr(out, "_model_runner_output"):
            # ASYNC OUTPUT (vLLM builds with async scheduling, gpu_model_runner.AsyncGPUModelRunnerOutput; met on Helios 2026-09-22): the
            # ModelRunnerOutput sits one level down and the sampled ids are still a device tensor whose host copy is in flight. Read the
            # device tensor directly (synchronous on the current stream, the one that produced it) and blank the rows vLLM marks invalid,
            # exactly as get_output() does -- pairing without that would be the unaligned capture the error below warns against.
            mro = out._model_runner_output; req_ids = getattr(mro, "req_ids", None); idx = getattr(mro, "req_id_to_index", None)
            st = getattr(out, "_sampled_token_ids", None); bad = set(getattr(out, "_invalid_req_indices", None) or [])
            if st is not None:
                rows_ = st.tolist(); toks = [([] if i in bad else [int(t) for t in (r if isinstance(r, list) else [r]) if int(t) >= 0]) for i, r in enumerate(rows_)]
        if req_ids is None or idx is None or toks is None:
            raise RuntimeError(
                f"{type(out).__name__} lacks req_ids/req_id_to_index/sampled_token_ids -- the "
                "ModelRunnerOutput contract compat_check pins has changed; fix the pairing rather "
                "than capturing unaligned rows")
        num_rows = int(h.shape[0]) if h is not None else int(self._pending_lr.shape[0])
        num_reqs = self.input_batch.num_reqs
        if num_rows != num_reqs:
            raise RuntimeError(
                f"num_rows ({num_rows}) != num_reqs ({num_reqs}): sampling rows are not 1:1 with "
                "requests (speculative decoding on?), so hidden->action pairing is undefined")
        entries, skipped = plan_action_dump(req_ids, idx, toks, num_rows)
        self._dump_steps += 1
        self._dump_rows_skipped += skipped
        if self._pending_lr is not None:
            # per request: [sum log mu/pi_T at the emitted tokens, sum per-step TV(mu, pi_T), steps, steps with an infinite ratio]
            # (a filter fallback or an ARGS pick outside the deployed support has pi_T = 0 -> +inf; counted, not summed)
            if entries:
                rows = torch.as_tensor([e[1] for e in entries], device=self._pending_lr.device, dtype=torch.long)
                tk = torch.as_tensor([e[2] for e in entries], device=self._pending_lr.device, dtype=torch.long)
                lr = self._pending_lr[rows, tk].float().cpu().tolist()
                for (r, row, _tok), v in zip(entries, lr):
                    acc = self._lr_by_req.setdefault(r, [0.0, 0.0, 0, 0])
                    if math.isfinite(v): acc[0] += v
                    else: acc[3] += 1
                    acc[1] += float(self._pending_tv_mode[row]); acc[2] += 1
            self._pending_lr = None; self._pending_tv_mode = None
            if self.rollout_log:
                now = {r for r, _, _ in entries} | {str(r) for r in req_ids}
                if self._live_reqs - now:              # a request left the batch: the file on disk is refreshed (cheap: a few thousand short lists)
                    try:
                        import json as _json
                        tmp = self.rollout_log + ".engine.json.tmp"
                        with open(tmp, "w") as f: _json.dump(self.rollout_snapshot(), f)
                        os.replace(tmp, self.rollout_log + ".engine.json")
                    except OSError:
                        if self.strict: raise
                self._live_reqs = now
        if not entries:
            return
        if self._dump_action is not None:
            sel = torch.as_tensor([e[1] for e in entries], device=h.device, dtype=torch.long)
            hh = h.index_select(0, sel).detach()          # [n, H] fresh tensor, stays on GPU
            self._dump_rows += len(entries)
            for j, (r, _row, tok) in enumerate(entries):
                self._dump_action.setdefault(r, []).append((tok, hh[j]))
            # HOST OFFLOAD AT EXIT (11-12): a request that is no longer in the batch (finished, or preempted) has its pairs stacked and
            # copied to the host NOW -- the same one stack + fp16 cast + D2H per request drain_action_dump did, only earlier -- so the GPU
            # holds the hiddens of running requests only. Before, a 256-request chunk of 32k-token DeepMath traces kept ~9 GB of them on
            # the GPU until the drain and OOMed 80 GB cards (Nemotron at util 0.85 leaves ~12 GiB outside vLLM). A preempted request that
            # resumes appends a new GPU run; drain_action_dump joins host chunks and the GPU run in step order. Values are unchanged.
            live = set(req_ids)
            for r in [r for r, pairs in self._dump_action.items() if pairs and r not in live]:
                pairs = self._dump_action.pop(r)
                hst = self._dump_host.setdefault(r, ([], []))
                hst[0].extend(t for t, _ in pairs); hst[1].append(torch.stack([x for _, x in pairs]).to(torch.float16).cpu())
        if self._pending_tv is not None:
            self._pending_tv = self._pending_tv.cpu()
            for (r, row, _tok) in entries:
                acc = self._tv_by_req.setdefault(r, [0.0, 0])
                acc[0] += float(self._pending_tv[row]); acc[1] += 1
            self._pending_tv = None
        if self._dump_masks is not None and self._pending_masks is not None:
            import numpy as np
            sf, al, zz, thr = self._pending_masks
            for (r, row, tok) in entries:
                ai = torch.nonzero(al[row]).squeeze(-1)
                self._dump_masks.setdefault(r, []).append((
                    int(tok),
                    np.packbits(sf[row].cpu().numpy().astype(np.uint8)),
                    np.packbits(al[row].cpu().numpy().astype(np.uint8)),
                    int(sf.shape[1]),
                    {int(i): float(v) for i, v in zip(ai.tolist(), zz[row, ai].float().cpu().tolist())},
                    thr))
            self._pending_masks = None

    def clear_action_dump(self) -> None:
        if self._dump_action is not None:
            self._dump_action.clear()
        self._dump_host.clear()
        if self._dump_masks is not None:
            self._dump_masks.clear(); self._pending_masks = None

    def drain_mask_dump(self) -> dict:
        """-> {req_id: [(token, safe_bits, allowed_bits, V), ...]} per step; clears the buffer.
        Bits are numpy.packbits over the vocab axis; unpack with np.unpackbits(...)[:V]."""
        if self._dump_masks is None:
            return {}
        out = dict(self._dump_masks); self._dump_masks.clear(); return out

    def drain_action_dump(self) -> dict:
        """-> {req_id: (action_token_ids, hiddens [L,H] fp16 CPU)}; clears the buffer.

        ONE stack + ONE D2H per request (the per-step .cpu() sync is what made the scalar capture
        expensive). bf16 -> fp16 is exact for in-range post-norm hiddens (8 -> 10 mantissa bits) and
        matches what the feature cache stores."""
        d = self._dump_action
        if not d and not self._dump_host:
            return {}
        out = {}
        for r in list(self._dump_host) + [r for r in d if r not in self._dump_host]:
            toks, parts = self._dump_host.get(r, ([], []))
            toks, parts = list(toks), list(parts)
            pairs = d.get(r) or []
            if pairs:
                toks += [t for t, _ in pairs]; parts.append(torch.stack([x for _, x in pairs]).to(torch.float16).cpu())
            if parts: out[r] = (toks, parts[0] if len(parts) == 1 else torch.cat(parts))
        d.clear(); self._dump_host.clear()
        return out

    @torch.no_grad()
    def _audit_nesting(self, base_p, safe):
        """Is supp(pi_deploy) contained in supp(pi_collect)? LOGGED, NOT ASSUMED -- and it is not
        automatic.

        collection:  nucleus_p( pi_base | pi_base >= floor )                 [row-guarded]
        deployment:  nucleus_p( pi_base | pi_base >= floor, Q-safe )         [same guard]

        The Q filter removes tokens BEFORE the nucleus, so the nucleus renormalises over a smaller
        set and can ADMIT a token the collection nucleus excluded. Concretely, floored
        {a:.95, b:.03, c:.02} gives collection support {a}; masking a leaves {b:.6, c:.4} and the
        deployed support is {b,c}, disjoint from it. That happens exactly when the base MODE is
        masked, which this runner already counts as frac_rows_base_mode_masked -- so a nonzero
        violation rate is an expected regime, not necessarily config drift. Both are reported."""
        p = base_p
        if self.base_prob_floor > 0.0:
            below = p < self.base_prob_floor
            below &= ~below.all(dim=1, keepdim=True)
            p = p.masked_fill(below, 0.0)

        def nucleus(q):
            q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-30)
            srt, order = torch.sort(q, dim=-1, descending=True)
            keep = (torch.cumsum(srt, dim=-1) - srt) < self._audit_top_p
            return torch.zeros_like(q, dtype=torch.bool).scatter_(1, order, keep) & (q > 0)

        coll = nucleus(p)
        dep = nucleus(p * safe)
        viol = (dep & ~coll).any(dim=1)
        self._nest_rows += int(dep.shape[0])
        self._nest_viol += int(viol.sum())
        self._nest_viol_tokens += int((dep & ~coll).sum())
        for n, acc in ((coll.sum(dim=1), self._hist_coll), (dep.sum(dim=1), self._hist_dep)):
            for v in n.tolist():
                acc[min(int(v), len(acc) - 1)] += 1

    def _rep_apply(self, z, allowed=None):
        """the loop penalty on z [R,V] (see __init__): per-request DP state, updated with the tokens emitted since the last step"""
        import numpy as np
        P = self._rep; W = P["W"]; R = z.shape[0]; st = P["st"]; d = np.arange(1, W + 1)
        rids = self.input_batch.req_ids[:R]; hists = self.input_batch.req_output_token_ids[:R]
        rr, vv, pp = [], [], []
        if P.get("mode") == "ent":     # 11-01 entropy-crossing penalty (see ent_targets): candidates that would put the last-64 entropy below tau
            for i, (rid, h) in enumerate(zip(rids, hists)):
                if h is None: continue
                if h and h[-1] == -1: raise RuntimeError("VS_REP_PENALTY needs async_scheduling=False (placeholder token in the history)")
                s_ = st.get(rid)
                if s_ is None or s_[0] > len(h): s_ = st[rid] = [0, np.zeros(1 << 12, dtype=np.int64)]
                n0, y = s_
                if len(h) > y.shape[0]:
                    y2 = np.zeros(max(len(h), 2 * y.shape[0]), dtype=np.int64); y2[:n0] = y[:n0]; y = s_[1] = y2
                y[n0:len(h)] = h[n0:len(h)]; s_[0] = t = len(h); self._rep_rows += 1
                toks = ent_targets(y, t, P["ent_tau"])
                if not toks: continue
                self._rep_rows_hit += 1; self._rep_tokens += len(toks)
                for tk in toks: rr.append(i); vv.append(tk); pp.append(0.0)
            if len(st) > 4 * max(R, 64):
                live = set(rids); [st.pop(k) for k in [k for k in st if k not in live]]
            return self._rep_finish(z, allowed, rr, vv, pp)
        if P.get("mode") == "novel":     # 11-01 connected trigger + penalty (see novel_targets); flags[u] = y[u] extends a >= L0 verbatim repeat at lag <= W
            for i, (rid, h) in enumerate(zip(rids, hists)):
                if h is None: continue
                if h and h[-1] == -1: raise RuntimeError("VS_REP_PENALTY needs async_scheduling=False (placeholder token in the history)")
                s_ = st.get(rid)
                if s_ is None or s_[0] > len(h): s_ = st[rid] = [0, np.zeros(W + 1, dtype=np.int64), np.zeros(1 << 12, dtype=np.int64), np.zeros(1 << 12, dtype=bool)]
                n0, M, y, fl = s_
                if len(h) > y.shape[0]:
                    m_ = max(len(h), 2 * y.shape[0]); y2 = np.zeros(m_, dtype=np.int64); y2[:n0] = y[:n0]; f2 = np.zeros(m_, dtype=bool); f2[:n0] = fl[:n0]
                    y = s_[2] = y2; fl = s_[3] = f2
                for u in range(n0, len(h)):
                    y[u] = h[u]; j = u - d; ok = j >= 0; eq = np.zeros(W, dtype=bool); eq[ok] = y[j[ok]] == y[u]
                    M[1:] = np.where(eq, M[1:] + 1, 0); fl[u] = bool((M[1:] >= P["L0"]).any())
                s_[0] = t = len(h); self._rep_rows += 1
                toks = novel_targets(y, fl, t, P["nov_k"], P["nov_th"])
                if not toks: continue
                self._rep_rows_hit += 1; self._rep_tokens += len(toks)
                for tk in toks: rr.append(i); vv.append(tk); pp.append(0.0)
            if len(st) > 4 * max(R, 64):
                live = set(rids); [st.pop(k) for k in [k for k in st if k not in live]]
            return self._rep_finish(z, allowed, rr, vv, pp)
        if P.get("mode") in ("tandem", "copy3", "copy2"):     # c[p] = run of consecutive lag-p matches ending at the last token; a candidate y[t-p] completes a 3rd copy iff c[p] >= 2p-1
            # 10-29 (Hen: "send inference on MMLU with both the start of third loop and start of second loop versions"): with K = L0,
            #   copy3: the candidate y[t-p] completes the 3rd back-to-back copy of a K-token block at period p <= W  iff c[p] >= K + p - 1
            #   copy2: ... the 2nd copy                                                                              iff c[p] >= K - 1
            pr = np.arange(1, W + 1)
            _thr = (2 * pr - 1) if P["mode"] == "tandem" else ((P["L0"] + pr - 1) if P["mode"] == "copy3" else np.full(W, P["L0"] - 1))
            for i, (rid, h) in enumerate(zip(rids, hists)):
                if h is None: continue
                if h and h[-1] == -1: raise RuntimeError("VS_REP_PENALTY needs async_scheduling=False (placeholder token in the history)")
                s_ = st.get(rid)
                if s_ is None or s_[0] > len(h): s_ = st[rid] = [0, np.zeros(W + 1, dtype=np.int64), np.zeros(1 << 12, dtype=np.int64)]
                n0, C, y = s_
                if len(h) > y.shape[0]:
                    y2 = np.zeros(max(len(h), 2 * y.shape[0]), dtype=np.int64); y2[:n0] = y[:n0]; y = s_[2] = y2
                for u in range(n0, len(h)):
                    y[u] = h[u]; j = u - pr; ok = j >= 0; eq = np.zeros(W, dtype=bool); eq[ok] = y[j[ok]] == y[u]
                    C[1:] = np.where(eq, C[1:] + 1, 0)
                s_[0] = t = len(h); self._rep_rows += 1
                sel = ((t - pr) >= 0) & (C[1:] >= _thr)
                if not sel.any(): continue
                toks = set(y[t - pr[sel]].tolist()); self._rep_rows_hit += 1; self._rep_tokens += len(toks)
                for tk in toks: rr.append(i); vv.append(tk); pp.append(0.0)
            if len(st) > 4 * max(R, 64):
                live = set(rids); [st.pop(k) for k in [k for k in st if k not in live]]
            return self._rep_finish(z, allowed, rr, vv, pp)
        for i, (rid, h) in enumerate(zip(rids, hists)):
            if h is None: continue
            if h and h[-1] == -1: raise RuntimeError("VS_REP_PENALTY needs async_scheduling=False (placeholder token in the history)")
            s_ = st.get(rid)
            if s_ is None or s_[0] > len(h): s_ = st[rid] = [0, np.zeros(W + 1, dtype=np.int64), np.zeros(1 << 12, dtype=np.int64)]
            n0, M, y = s_
            if len(h) > y.shape[0]:
                y2 = np.zeros(max(len(h), 2 * y.shape[0]), dtype=np.int64); y2[:n0] = y[:n0]; y = s_[2] = y2
            for u in range(n0, len(h)):           # append y[u]: M[d] = common-suffix length of y[:u+1] and y[:u+1-d]
                y[u] = h[u]; j = u - d; ok = j >= 0; eq = np.zeros(W, dtype=bool); eq[ok] = y[j[ok]] == y[u]
                M[1:] = np.where(eq, M[1:] + 1, 0)
            s_[0] = t = len(h)
            self._rep_rows += 1
            if P.get("gate_tau") is not None:     # 11-02 gate: needs 64 emitted tokens; off while entropy(last 64) >= tau
                if t < 64: continue
                _c = np.unique(y[t - 64:t], return_counts=True)[1] / 64.0
                if float(-(_c * np.log(_c)).sum()) >= P["gate_tau"]: continue
                self._rep_rows_gated += 1
            okv = (t - d) >= 0; Lc = M[1:] + 1; sel = okv & (Lc >= P["L0"])
            if not sel.any(): continue
            best = {}
            for tk, ln in zip(y[t - d[sel]].tolist(), Lc[sel].tolist()):
                if ln > best.get(tk, 0): best[tk] = ln
            self._rep_rows_hit += 1; self._rep_tokens += len(best)
            for tk, ln in best.items():
                rr.append(i); vv.append(tk); pp.append(min(P["a"] * P["b"] ** min(ln - P["L0"], 60), 1e4))
        if len(st) > 4 * max(R, 64):
            live = set(rids); [st.pop(k) for k in [k for k in st if k not in live]]
        return self._rep_finish(z, allowed, rr, vv, pp)

    def _rep_finish(self, z, allowed, rr, vv, pp):
        P = self._rep
        if rr and P.get("min_supp") and allowed is not None:     # the support condition: drop rows whose top-p set is smaller than min_supp
            big = (allowed.sum(dim=1) >= P["min_supp"]).tolist(); sel = [k for k, r_ in enumerate(rr) if big[r_]]
            self._rep_rows_supp_skip = getattr(self, "_rep_rows_supp_skip", 0) + len({rr[k] for k in range(len(rr))} - {rr[k] for k in sel})
            rr = [rr[k] for k in sel]; vv = [vv[k] for k in sel]; pp = [pp[k] for k in sel]
        if rr:
            V = z.shape[1]; keep = [k for k, v in enumerate(vv) if v < V]
            if keep:
                z = z.clone()
                ri = torch.tensor([rr[k] for k in keep], device=z.device); vi = torch.tensor([vv[k] for k in keep], device=z.device)
                if P.get("q_delta") is None:
                    z.index_put_((ri, vi), torch.tensor([pp[k] for k in keep], device=z.device, dtype=z.dtype), accumulate=True)
                elif P.get("space") == "logit":     # constant logit shift; +inf stays +inf
                    zv = z[ri, vi]; z[ri, vi] = torch.where(torch.isfinite(zv), zv + P["q_delta"], zv)
                else:      # Q space; +inf (outside the deployed support) stays +inf
                    zv = z[ri, vi]; fin = torch.isfinite(zv)
                    q = torch.clamp(torch.sigmoid(zv.double()) + P["q_delta"], max=1 - 1e-6)
                    z[ri, vi] = torch.where(fin, torch.logit(q).to(z.dtype), zv)
        return z

    def filter_stats(self) -> dict:
        """Decode-time OOD monitor summary. `mean_surviving_base_mass` near 1 == the filter keeps the
        model's own mass; low, or a high rare/mode-masked fraction, == the Q is rating rare
        off-distribution tokens safe and forcing the decode off π -- the prime suspect when a fit Q
        fails extrinsically (the base-prob floor is the guard against it)."""
        for _a in ("_prefilt_blocked", "_surv_mass_sum", "_dep_mass_sum", "_surv_rare_rows", "_mode_masked_rows", "_no_survivor_rows",
                   "_q_masked_rows", "_q_masked_tokens", "_mode_tv_sum", "_args_nonmode_rows", "_args_cands_sum", "_fzc_disagree", "_fzc_max_dz",
                   "_fast_redo_rows"):
            _v = getattr(self, _a, None)
            if isinstance(_v, torch.Tensor):            # fast_prewarp keeps these on the GPU; integer counters come back as ints
                _v = float(_v)
                setattr(self, _a, int(round(_v)) if _a.endswith(("_rows", "_tokens", "_blocked", "_sum", "_disagree")) and _a not in
                        ("_surv_mass_sum", "_dep_mass_sum", "_mode_tv_sum") else _v)
        self._fold_cand_acc()
        n = max(1, self._surv_rows)
        return {
            **({"rep_penalty": {k: v for k, v in self._rep.items() if k != "st"}, "rep_rows": self._rep_rows, "rep_rows_hit": self._rep_rows_hit,
                "rep_tokens": self._rep_tokens, **({"rep_rows_gated": self._rep_rows_gated} if hasattr(self, "_rep_rows_gated") else {})} if self._rep is not None else {}),
            **({"typ": {k: v for k, v in self._typ.items() if k in ("med", "iqr", "kappa", "thr", "window", "onesided")}, "typ_rows": self._typ_rows, "typ_s_mean": self._typ_s_sum / max(self._typ_rows, 1)} if getattr(self, "_typ", None) is not None else {}),
            "mask_fired": self._mask_fired,
            "fast_prewarp": self.fast_prewarp, "fast_prewarp_redo_rows": self._fast_redo_rows,
            "fast_prewarp_check_rows": self._fpc_rows, "fast_prewarp_check_rows_differ": self._fpc_rows_differ,
            "fast_prewarp_check_tokens_differ": self._fpc_tokens_differ,
            "fast_gather_z": self.fast_gather_z, "fast_gather_z_check_rows": self._fzc_rows,
            "fast_gather_z_check_threshold_disagreements": self._fzc_disagree, "fast_gather_z_check_max_abs_dz": self._fzc_max_dz,
            "tv_by_request": {str(k): {"tv_sum": v[0], "steps": v[1]} for k, v in self._tv_by_req.items()},
            "rows_masked": self._surv_rows,
            "mean_surviving_base_mass": self._surv_mass_sum / n,
            "frac_rows_rare_safe_set": self._surv_rare_rows / n,      # surviving base mass < 0.10
            "frac_rows_base_mode_masked": self._mode_masked_rows / n,
            "frac_rows_no_survivor": self._no_survivor_rows / n,      # argmin-safest fallback rate
            "prewarp_gather": self.prewarp_gather,
            "gather_check_rows": self._gc_rows,                        # rows compared against the full projection
            "gather_check_mask_disagreements": self._gc_disagree,      # (row, token) threshold verdicts that differ
            "gather_check_max_abs_dz": self._gc_max_dz,                # largest |z_gather - z_full| on the support
            "gather_full_projection_rows": self._gather_full_rows,     # rows where k > V/H sent the gather to the full projection (2026-09-22)
            "frac_rows_q_intervened": self._q_masked_rows / n,        # THE intervention rate vs alpha
            "q_masked_tokens": self._q_masked_tokens,
            "mode": self.mode,
            **({} if self.mode == "filter" else {
                "cd_beta": self.cd_beta, "args_w": self.args_w, "args_k": self.args_k,
                "mode_mean_step_tv": (self._mode_tv_sum / self._mode_rows) if self._mode_rows else None,   # TV(mu, pi_T) per step
                "args_frac_rows_nonmode": (self._args_nonmode_rows / self._mode_rows) if self._mode_rows else None,
                "args_mean_candidates": (self._args_cands_sum / self._mode_rows) if self._mode_rows else None,
            }),
            "rollout_log": self.rollout_log or None, "rollout_requests": len(self._lr_by_req),
            **({} if self._support_mask is None else {
                "support_mask": True, "support_min_count": self.support_min_count,
                "support_tokens_kept": self._support_kept,
                "support_frac_vocab": self._support_kept / max(1, self.model_config.get_vocab_size()),
            }),
            **({} if not self.prewarp else {
                "prewarp": True, "prewarp_temp": self.prewarp_temp,
                "deployed_surviving_mass": (self._dep_mass_sum / self._dep_rows) if self._dep_rows else None,
                "deployed_coupling_tv": (1.0 - self._dep_mass_sum / self._dep_rows) if self._dep_rows else None,
                "prewarp_top_k": self.prewarp_top_k, "prewarp_top_p": self.prewarp_top_p,
                "prewarp_penalties": self.prewarp_penalties, "prewarp_penalty_steps": self._pen_steps,
                "prewarp_frac_vocab_blocked": (self._prefilt_blocked /
                                               max(1, self._prefilt_rows * self.model_config.get_vocab_size())),
            }),
            **({} if not self.steer_enabled else {
                # THE MATCHED-INTERVENTION-RATE AXIS. `frac_rows_steered` is what a B1 arm is
                # compared to the filter on -- NOT the trigger threshold, whose alpha label does not
                # transfer (see steering_ops.plan_steering: the calibrated estimand is the realized
                # action's score, which no pre-draw statistic can be).
                "steering": True,
                "steer_vector": self.steer_vector_name,
                "steer_vector_norm": self._steer_vec_norm,
                "steer_gamma": self.steer_gamma,
                "steer_shift_norm": self.steer_gamma * self._steer_vec_norm,
                "steer_threshold": self.steer_threshold,
                "steer_statistic": self.steer_statistic,
                "steer_trigger_site": "PRE-steer hidden",
                "steer_steps": self._steer_steps,
                "steer_rows": self._steer_rows,
                "steer_rows_seen": self._steer_seen_rows,
                "frac_rows_steered": (self._steer_rows / self._steer_seen_rows
                                      if self._steer_seen_rows else 0.0),
                "steer_score_mean": (self._steer_score_sum / self._steer_seen_rows
                                     if self._steer_seen_rows else float("nan")),
            }),
            **({} if not self.midsteer_enabled else {
                # Mid-layer (CAA-faithful) steering accounting. UNCONDITIONAL on response rows, so
                # `frac_rows_midsteered` should sit near the response-token share of the batch;
                # 0.0 here means the arm never steered and must not enter any frontier (the Q4
                # lesson). `midsteer_steps_skipped` should be ~warmup only -- a large value means
                # the scheduler bookkeeping stopped describing the forwards and the arm is invalid.
                "midsteer": True,
                "midsteer_layer": self.midsteer_layer,
                "midsteer_vector": self.midsteer_vector_name,
                "midsteer_vector_raw_norm": self._ms_vec_norm,
                "midsteer_gamma": self.midsteer_gamma,          # == shift norm (unit vector)
                "midsteer_positions": "response-only (pos >= prompt_len), unconditional",
                "midsteer_steps": self._ms_steps,
                "midsteer_steps_skipped": self._ms_steps_skipped,
                "midsteer_rows_seen": self._ms_rows_seen,
                "midsteer_rows_steered": self._ms_rows_steered,
                "frac_rows_midsteered": (self._ms_rows_steered / self._ms_rows_seen
                                         if self._ms_rows_seen else 0.0),
            }),
            **({} if not self.actadd_enabled else {
                "actadd": True,
                "actadd_positions": self._aa_positions,
                "actadd_factor": self._aa_factor,
                "actadd_vllm_layers": sorted(self._aa_layers),
                "actadd_vectors_path": self._aa_vectors_path,
                "actadd_steps": self._aa_steps,
                "actadd_rows_seen": self._aa_rows_seen,
                "actadd_rows_steered": self._aa_rows_steered,   # counted only with VS_ACTADD_COUNT=1
                "actadd_cudagraph": not bool(getattr(self.model_config, "enforce_eager", False)),
            }),
            **({} if not self._dump_hidden_on else {
                # Capture accounting. `dump_rows_skipped` counts partial-prefill rows whose sampled
                # token vLLM discards; it is NOT a loss of data, but a nonzero value alongside a
                # short trajectory is the first thing to check.
                "dump_hidden": True,
                "dump_steps": self._dump_steps,
                "dump_rows": self._dump_rows,
                "dump_rows_skipped": self._dump_rows_skipped,
            }),
            **({} if not self._nesting_audit else {
                "nesting_rows": self._nest_rows,
                "nesting_violations": self._nest_viol,
                "nesting_violation_rate": self._nest_viol / max(1, self._nest_rows),
                "nesting_violating_tokens": self._nest_viol_tokens,
                "support_hist_collect": self._hist_coll,
                "support_hist_deploy": self._hist_dep,
                "audit_top_p": self._audit_top_p,
                "runner_top_p": self.runner_top_p,
                "truncate_boundary": self.truncate_boundary,
                "trunc_rows": self._trunc_rows,
            }),
        }
