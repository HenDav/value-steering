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

import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from .steering_ops import mask_unsafe_logits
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

        hidden = self.model_config.get_hidden_size()
        if (p := cfg.get("value_head_path")):
            self.value_head = load_vocab_value_head(p, hidden, device, arch=cfg.get("arch"))
        else:                                                # untrained head (M=0 -> passthrough scoring)
            self.value_head = VocabValueHead(hidden, arch=cfg.get("arch", "bilinear"),
                                             rank=cfg.get("rank")).to(device)
        self.value_head.eval()

        # FIRE check + OOD monitor, accumulated over masked steps:
        self._mask_fired = 0         # # compute_logits masks actually run
        self._surv_mass_sum = 0.0    # sum of per-row base-LM prob mass surviving the filter
        self._surv_rows = 0          # rows contributing (== masked logit rows)
        self._surv_rare_rows = 0     # rows whose surviving base mass < 0.10 (safe set is off-dist)
        self._mode_masked_rows = 0   # rows where the base argmax token was itself masked
        self._no_survivor_rows = 0   # rows with NO surviving token (argmin-safest fallback fired)

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        if self.vocab_vfd_enabled:
            self._install_value_filter()

    def _install_value_filter(self) -> None:
        orig = self.model.compute_logits   # bound method (the frozen LM head)

        def compute_logits(hidden_states, *a, **kw):
            logits = orig(hidden_states, *a, **kw)
            try:
                if logits is None:                     # non-driver rank: nothing to mask
                    return logits
                if self._never_mask and self.base_prob_floor <= 0.0:
                    return logits                      # never-mask + no floor: pure passthrough (== base)
                # Clone BEFORE the second orig() call: vLLM may return a view into a reused output
                # buffer, so the value-logits call would otherwise alias/overwrite these real logits
                # (invisible at M=0 init; corrupts a trained head).
                logits = logits.clone()
                self._mask_logits(logits, hidden_states, orig, *a, **kw)
            except Exception:
                if self.strict:
                    raise
                # Production: filtering must never crash decoding; fall back to base logits.
            return logits

        self.model.compute_logits = compute_logits   # instance attr shadows the bound method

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
        self._surv_mass_sum += float((base_p * safe).sum())
        self._surv_rows += R
        self._surv_rare_rows += int(((base_p * safe).sum(dim=1) < 0.10).sum())
        self._mode_masked_rows += int((~safe.gather(1, base_p.argmax(dim=1, keepdim=True)).squeeze(1)).sum())
        self._no_survivor_rows += int((~safe.any(dim=1)).sum())
        mask_unsafe_logits(logits, z, thr)
        self._mask_fired += 1

    def filter_stats(self) -> dict:
        """Decode-time OOD monitor summary. `mean_surviving_base_mass` near 1 == the filter keeps the
        model's own mass; low, or a high rare/mode-masked fraction, == the Q is rating rare
        off-distribution tokens safe and forcing the decode off π -- the prime suspect when a fit Q
        fails extrinsically (the base-prob floor is the guard against it)."""
        n = max(1, self._surv_rows)
        return {
            "mask_fired": self._mask_fired,
            "rows_masked": self._surv_rows,
            "mean_surviving_base_mass": self._surv_mass_sum / n,
            "frac_rows_rare_safe_set": self._surv_rare_rows / n,      # surviving base mass < 0.10
            "frac_rows_base_mode_masked": self._mode_masked_rows / n,
            "frac_rows_no_survivor": self._no_survivor_rows / n,      # argmin-safest fallback rate
        }
