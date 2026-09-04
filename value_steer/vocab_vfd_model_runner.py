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

import math

import os

import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from .steering_ops import (apply_midsteer, apply_prefilter, apply_steering, mask_unsafe_logits,
                           plan_action_dump, plan_midsteer_mask, plan_steering, seen_token_mask,
                           validate_midsteer_cfg)
from .train_probe import resolve_threshold
from .value_probe import VocabValueHead, load_vocab_value_head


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

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        if self.vocab_vfd_enabled:
            self._install_value_filter()
        if self.midsteer_enabled:
            self._install_midsteer()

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

    def _install_value_filter(self) -> None:
        orig = self.model.compute_logits   # bound method (the frozen LM head)

        def compute_logits(hidden_states, *a, **kw):
            logits = orig(hidden_states, *a, **kw)
            try:
                if logits is None:                     # non-driver rank: nothing to mask
                    return logits
                passthrough = self._never_mask and self.base_prob_floor <= 0.0
                if passthrough and not self.steer_enabled:
                    return logits                      # never-mask + no floor: pure passthrough (== base)
                # Clone BEFORE any second orig() call: vLLM may return a view into a reused output
                # buffer, so the value-logits call -- or the steered-logits call -- would otherwise
                # alias/overwrite these real logits (invisible at M=0 init; corrupts a trained head).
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

    @torch.inference_mode()
    def _mask_logits(self, logits, hidden_states, orig, *a, **kw) -> None:
        """Mask tokens the Q-head rates unsafe (value-logit z >= logit(c)) and, if a floor is set,
        tokens the base LM finds implausible (base_p < floor). Both go through `mask_unsafe_logits`
        in raw value-logit space; the floor tokens are forced unsafe by setting z = +inf."""
        R, V = logits.shape
        base_p = torch.softmax(logits.float(), dim=-1)                 # base-LM distribution (pre-mask)
        # per-vocab P(unsafe) LOGIT z = lm_head(transform(h)) (SAME frozen projection, via orig).
        z = orig(self.value_head.value_hidden(hidden_states).to(hidden_states.dtype), *a, **kw).float()
        thr = torch.full((R,), self._threshold_logit, device=logits.device, dtype=z.dtype)
        # ---- alternative guards, applied BEFORE the threshold so they protect the mask AND the
        # argmin fallback (the collapse path). Each forces z=+inf outside its allowed set.
        if self._support_mask is not None:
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
            wm = apply_top_k_top_p(w, kk, pp)
            allowed = torch.isfinite(wm)
            deployed_p = torch.softmax(wm, dim=-1)          # STATISTIC ONLY -- never feeds the mask
            z = apply_prefilter(z, allowed)
            self._prefilt_rows += R
            self._prefilt_blocked += int((~allowed).sum())
        if self.base_prob_floor > 0.0:                                 # min-p: implausible tokens -> unsafe
            below = base_p < self.base_prob_floor
            # Row-guard: on flat steps where p_max < floor the mask would empty the support and the
            # no-survivor fallback would degenerate (argmin over all-inf = token 0). Disable the
            # floor for exactly those rows -- the floor never empties the support (matches the
            # scalar floor_proposal guard, so trained-on-pi' and deployed-at-pi' stay consistent).
            below &= ~below.all(dim=1, keepdim=True)
            z = z.masked_fill(below, float("inf"))
        # OOD monitor over the survivors (z < thr) BEFORE masking mutates `logits`.
        safe = z < thr.view(R, 1)
        if self._dump_masks is not None:
            # `allowed` is None when there is no prewarp; record the survivor set and the deployed
            # warp's allowed set as packed bits so a 250k vocab costs ~31 KB per row per step.
            al = allowed if self.prewarp else torch.ones_like(safe)
            # also keep z on the ALLOWED tokens (a handful under top-k), so a disagreement at the
            # threshold can be read as a number: |z - thr| tells bf16-ulp flips from real differences
            self._pending_masks = (safe.detach().clone(), al.detach().clone(), z.detach().clone(), float(self._threshold_logit))
        self._surv_mass_sum += float((base_p * safe).sum())
        self._surv_rows += R
        # Surviving mass under the DEPLOYED law (temp + top-k + top-p), alongside the raw-LM one.
        # Per-step TV between a mask-and-renormalise policy and its reference is exactly 1 - mass,
        # so this is the coupling distance w.r.t. what the model actually ships under. Only
        # computable where the runner performs the warp itself; left absent otherwise rather than
        # guessed from env.
        if deployed_p is not None:
            self._dep_mass_sum += float((deployed_p * safe).sum())
            self._dep_rows += R
            # Plan 3.2.2: per-request accumulation of the per-step TV (1 - surviving deployed mass),
            # attached to request ids by _record_actions like the hidden capture, so one mixed
            # pos/neg run can still be split by population instead of running two engines.
            self._pending_tv = (1.0 - (deployed_p * safe).sum(dim=1)).detach().float().cpu()
        self._surv_rare_rows += int(((base_p * safe).sum(dim=1) < 0.10).sum())
        self._mode_masked_rows += int((~safe.gather(1, base_p.argmax(dim=1, keepdim=True)).squeeze(1)).sum())
        self._no_survivor_rows += int((~safe.any(dim=1)).sum())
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
        self._q_masked_rows += int(q_removed.any(dim=1).sum())
        self._q_masked_tokens += int(q_removed.sum())
        if self._nesting_audit:
            self._audit_nesting(base_p, safe)
        mask_unsafe_logits(logits, z, thr)
        if self.runner_top_p > 0.0:
            self._runner_nucleus(logits)
        self._mask_fired += 1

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
        if self._dump_action is None and self._dump_masks is None:
            return super().sample_tokens(grammar_output)
        st = self.execute_model_state
        h = None if st is None else getattr(st, "sample_hidden_states", None)
        out = super().sample_tokens(grammar_output)
        try:
            if h is not None:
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
        if req_ids is None or idx is None or toks is None:
            raise RuntimeError(
                f"{type(out).__name__} lacks req_ids/req_id_to_index/sampled_token_ids -- the "
                "ModelRunnerOutput contract compat_check pins has changed; fix the pairing rather "
                "than capturing unaligned rows")
        num_rows = int(h.shape[0])
        num_reqs = self.input_batch.num_reqs
        if num_rows != num_reqs:
            raise RuntimeError(
                f"num_rows ({num_rows}) != num_reqs ({num_reqs}): sampling rows are not 1:1 with "
                "requests (speculative decoding on?), so hidden->action pairing is undefined")
        entries, skipped = plan_action_dump(req_ids, idx, toks, num_rows)
        self._dump_steps += 1
        self._dump_rows_skipped += skipped
        if not entries:
            return
        if self._dump_action is not None:
            sel = torch.as_tensor([e[1] for e in entries], device=h.device, dtype=torch.long)
            hh = h.index_select(0, sel).detach()          # [n, H] fresh tensor, stays on GPU
            self._dump_rows += len(entries)
            for j, (r, _row, tok) in enumerate(entries):
                self._dump_action.setdefault(r, []).append((tok, hh[j]))
        if self._pending_tv is not None:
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
        if not d:
            return {}
        out = {r: ([t for t, _ in pairs],
                   torch.stack([x for _, x in pairs]).to(torch.float16).cpu())
               for r, pairs in d.items() if pairs}
        d.clear()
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

    def filter_stats(self) -> dict:
        """Decode-time OOD monitor summary. `mean_surviving_base_mass` near 1 == the filter keeps the
        model's own mass; low, or a high rare/mode-masked fraction, == the Q is rating rare
        off-distribution tokens safe and forcing the decode off π -- the prime suspect when a fit Q
        fails extrinsically (the base-prob floor is the guard against it)."""
        n = max(1, self._surv_rows)
        return {
            "mask_fired": self._mask_fired,
            "tv_by_request": {str(k): {"tv_sum": v[0], "steps": v[1]} for k, v in self._tv_by_req.items()},
            "rows_masked": self._surv_rows,
            "mean_surviving_base_mass": self._surv_mass_sum / n,
            "frac_rows_rare_safe_set": self._surv_rare_rows / n,      # surviving base mass < 0.10
            "frac_rows_base_mode_masked": self._mode_masked_rows / n,
            "frac_rows_no_survivor": self._no_survivor_rows / n,      # argmin-safest fallback rate
            "frac_rows_q_intervened": self._q_masked_rows / n,        # THE intervention rate vs alpha
            "q_masked_tokens": self._q_masked_tokens,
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
