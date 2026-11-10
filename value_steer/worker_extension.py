# SPDX-License-Identifier: Apache-2.0
"""
Worker extension: a clean RPC surface onto the value-steering model runners.

vLLM's `worker_extension_cls` (v0.19.1 config/parallel.py:232) dynamically appends this class to
the resolved worker's `__bases__` (v1/worker/worker_base.py) -- it COMPOSES with `worker_cls`
(ValueSteerWorker), it does not replace it. Every public method here becomes callable from the
driver via `llm.collective_rpc("<name>")`, which returns a one-element-per-worker list. That
replaces the fragile `llm_engine -> engine_core -> model_executor -> driver_worker -> worker ->
model_runner` attribute walk scripts used to reach the runner (a chain that shifts across vLLM
builds). Pattern borrowed from IBM vLLM-Hook, WITHOUT its global monkey-patching.

The injection asserts no attribute collisions with the worker class, so everything here is
`vs_`-prefixed and the class carries no state of its own -- it only reads the runner the worker
already owns. This module imports no vLLM (methods run inside the worker, where `self` IS the
worker), keeping it importable from the pure side.

Usage:  LLM(..., worker_cls="value_steer.worker.ValueSteerWorker",
             worker_extension_cls="value_steer.worker_extension.ValueSteerWorkerExtension")
"""
from __future__ import annotations

import torch


class ValueSteerWorkerExtension:
    def vs_clear_dump(self) -> None:
        """Reset the VFD_DUMP_HIDDEN capture buffer (call before a fresh gen chunk)."""
        d = getattr(self.model_runner, "_dump_hidden", None)
        if d is not None:
            d.clear()

    def vs_drain_dump(self) -> dict:
        """Return {req_id: (committed_token_ids, feats)} for every completed capture and clear the
        buffer. Features accumulate ON GPU during decode (the runner defers the D2H copy -- one
        per-step `.cpu()` sync per request was the capture's main overhead); this drain does ONE
        stack + ONE fp16 CPU transfer per request. bf16 -> fp16 is exact for in-range post-norm
        hiddens (8 -> 10 mantissa bits), matching what the feature cache stores anyway."""
        d = getattr(self.model_runner, "_dump_hidden", None)
        if not d:
            return {}
        out = {r: ([t for t, _ in pairs],
                   torch.stack([h for _, h in pairs]).to(torch.float16).cpu())
               for r, pairs in d.items() if pairs}
        d.clear()
        return out

    def vs_clear_action_dump(self) -> None:
        """Reset the VOCAB runner's action-aligned capture buffer (call before a fresh gen chunk)."""
        r = getattr(self.model_runner, "clear_action_dump", None)
        if r is not None:
            r()

    def vs_drain_action_dump(self) -> dict:
        """Drain the VOCAB runner's capture: {req_id: (action_token_ids, hiddens [L,H] fp16 CPU)}.

        DISTINCT FROM vs_drain_dump, and the difference is a one-step shift, not a formatting
        detail. vs_drain_dump (scalar VFD) pairs a token with the hidden that follows it, so the
        action at feats[t] is tokens[t+1]. This one pairs the hidden the sampler drew FROM with what
        it drew, so the action at hiddens[k] is tokens[k]. Scoring the vocab head as
        sigmoid(<transform(hiddens[k]), e_{tokens[k]}>) therefore needs NO shift and reproduces the
        per-step P(unsafe) that calibration was run on. Feeding one into the other's convention
        silently shifts every trajectory by one step.

        Separate RPC name on purpose: the two conventions must not be reachable through one call."""
        r = getattr(self.model_runner, "drain_action_dump", None)
        return {} if r is None else r()

    def vs_drain_mask_dump(self) -> dict:
        """Drain the VOCAB runner's per-step mask capture (equivalence test only; empty unless the
        config set dump_masks): {req_id: [(token, safe_bits, allowed_bits, V), ...]}."""
        r = getattr(self.model_runner, "drain_mask_dump", None)
        return {} if r is None else r()

    def vs_drain_rollouts(self) -> dict:
        """Return {req_id: {"K": K, "n_safe": [per committed step: candidates that passed the deployed filter]}} for every
        request the VFD runner selected for since the last drain, and clear it (2026-09-09, rollout estimator)."""
        r = self.model_runner
        d = getattr(r, "_rollout", None)
        if not d:
            return {}
        K = int(getattr(r, "K", 0) or 0)
        out = {k: {"K": K, "n_safe": list(v)} for k, v in d.items() if v}
        d.clear()
        return out

    def vs_rollout_log(self) -> dict:
        """The vocab runner's per-request rollout log {mode, cd_beta, args_w, args_k, prewarp_*, by_request: {req_id: [sum log mu/pi_T,
        sum step TV, steps, inf steps]}} (2026-09-22). The runner also dumps it at exit when configured with rollout_log, but an
        engine torn down without atexit (seen on Helios, both canaries) loses it; the driver writes it through this RPC instead."""
        r = self.model_runner
        snap = getattr(r, "rollout_snapshot", None)
        return {} if snap is None else snap()

    def vs_coupled_dump(self) -> dict:
        """The coupled sampler's per-request state since the last call (value_steer/coupled.py CoupledState.dump), then cleared:
        {req_id: {lpi, own_lmu, n_fallback, steps, alpha: [{forked, fork_gen, fork_tok, lmu, lpi_at_fork, fork_lmu_tok, fork_lpi_tok}]}}"""
        r = getattr(self.model_runner, "coupled_dump", None)
        return {} if r is None else r()

    def vs_coupled_set(self, mode: str, threshold=None) -> dict:
        """switch the coupled runner between waves: mode trunk, or filter at `threshold` (value_steer/coupled.py)"""
        return self.model_runner.coupled_set(mode, threshold)

    def vs_logits_law(self) -> dict:
        """What compute_logits does to lm_head(h) besides the matmul: the logits processor's scale and soft cap (Gemma), so an
        out-of-engine re-projection (ss_condtv_score) reproduces the runner's logits and value-logits (2026-09-22)."""
        m = self.model_runner.model; mods = dict(m.named_modules())
        lp = getattr(m, "logits_processor", None) or next((v for n, v in mods.items() if n.endswith("logits_processor")), None)
        return {"scale": float(getattr(lp, "scale", 1.0) or 1.0), "soft_cap": (None if lp is None or getattr(lp, "soft_cap", None) is None else float(lp.soft_cap))}

    def vs_unembed(self) -> torch.Tensor:
        """The model's frozen unembedding weight [V, H] (fp16 CPU) -- the projection the per-vocab
        Q-head trains against (decode_extract --dump-unembed persists it next to the cache)."""
        lh = getattr(self.model_runner.model, "lm_head", None)
        if lh is None:   # multimodal wrappers (Qwen3.5 / Gemma 4 *ForConditionalGeneration) keep it under language_model
            lh = next((m for n, m in self.model_runner.model.named_modules() if n.endswith("lm_head")), None)
        w = getattr(lh, "weight", None)
        if w is None:
            raise RuntimeError(
                f"no lm_head.weight on {type(self.model_runner.model).__name__} -- cannot dump unembed")
        return w.detach().to(torch.float16).cpu()

    def vs_take_prompt_hidden(self):
        """Drain the prompt-capture buffer: the [num_prompt_tokens, H] post-final-norm block of the
        last forward, fp16 on CPU. None when the capture runner is not installed or already drained
        (see prompt_capture_runner.PromptCaptureModelRunner)."""
        take = getattr(self.model_runner, "pc_take", None)
        return None if take is None else take()

    def vs_stats(self) -> dict:
        """Decode-time diagnostics from whichever value-steering runner is installed: the vocab
        runner's OOD `filter_stats`, and/or the scalar VFD runner's argmin/compile counters."""
        r = self.model_runner
        out = {}
        if hasattr(r, "advantage_stats"):                 # AdvantageModelRunner
            # Was missing, so mean_clipped_mass -- the ONLY evidence of whether the tilt
            # numerator was clamped, i.e. whether an arm ran above its lambda ceiling -- has
            # never been observable. Three AAC arms were later found to have been generated
            # above their true ceilings with no record either way.
            out.update(r.advantage_stats())
        if hasattr(r, "filter_stats"):                    # VocabVFDModelRunner
            out.update(r.filter_stats())
        if hasattr(r, "pc_stats"):                        # PromptCaptureModelRunner
            out.update(r.pc_stats())
        if hasattr(r, "_argmin_accum"):                   # VFDModelRunner
            out["argmin_fallback"] = int(r._argmin_accum)
            out["select_steps"] = int(r._select_accum)
            # plan 3.2.1: mean over rows of the fraction of K candidates rejected; descriptive only
            out["rejected_mass_est"] = (float(getattr(r, "_rejected_mass_accum", 0.0)) / max(1, int(r._select_accum)))
            out["replay_fired"] = int(getattr(r, "_vfd_replay_fired", 0))
            out["scratch_seqs"] = getattr(r, "_scratch_seqs", None)
            out["scratch_blocks"] = len(getattr(r, "_scratch_blocks", []) or [])
            n = getattr(r, "_nucleus_steps", 0)
            if n:                                   # mean proposal support -- where a K sweep saturates
                out["mean_nucleus_size"] = float(r._nucleus_accum) / n
                out["nucleus_steps"] = n
        return out
