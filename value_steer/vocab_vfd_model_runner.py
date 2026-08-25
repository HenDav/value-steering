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

from .steering_ops import mask_unsafe_logits, plan_action_dump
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
        self._dump_steps = 0
        self._dump_rows = 0
        self._dump_rows_skipped = 0     # partial-prefill rows whose sampled token vLLM discards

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
        # INTERVENTION RATE, the x-axis for the power analysis: rows where the Q head actually
        # removed something. Counted against the FLOOR-SURVIVING set so the floor's own masking is
        # not miscounted as an intervention -- below-floor tokens had z forced to +inf above, and
        # attributing those to the head would make the rate ~1 at every alpha and carry no signal.
        if self.base_prob_floor > 0.0:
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
        if self._dump_action is None:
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
        sel = torch.as_tensor([e[1] for e in entries], device=h.device, dtype=torch.long)
        hh = h.index_select(0, sel).detach()          # [n, H] fresh tensor, stays on GPU
        self._dump_rows += len(entries)
        for j, (r, _row, tok) in enumerate(entries):
            self._dump_action.setdefault(r, []).append((tok, hh[j]))

    def clear_action_dump(self) -> None:
        if self._dump_action is not None:
            self._dump_action.clear()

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
            "rows_masked": self._surv_rows,
            "mean_surviving_base_mass": self._surv_mass_sum / n,
            "frac_rows_rare_safe_set": self._surv_rare_rows / n,      # surviving base mass < 0.10
            "frac_rows_base_mode_masked": self._mode_masked_rows / n,
            "frac_rows_no_survivor": self._no_survivor_rows / n,      # argmin-safest fallback rate
            "frac_rows_q_intervened": self._q_masked_rows / n,        # THE intervention rate vs alpha
            "q_masked_tokens": self._q_masked_tokens,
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
