# SPDX-License-Identifier: Apache-2.0
"""Capture post-final-norm hidden states for EVERY PROMPT position (prefill), for the
additive-advantage head's prompt region.

Additive-advantage conditioning accumulates the running value from the first prompt token onward
(spec 3): V(x_t0) = c + sum_{t < t0} A(x_t, a_t). The decode-matched cache holds generated-token
states only -- `compute_logits` is the wrong seam here because vLLM calls it just on the sampled
positions, whereas the prompt region needs every position. The model's own forward returns exactly
that: in vLLM 0.19.1 `*ForCausalLM.forward` returns `LlamaModel/MistralModel.forward`, which ends
in `hidden_states, _ = self.norm(hidden_states, residual)` -- the post-final-norm tensor lm_head
consumes, i.e. the repo's feature contract, unchanged.

Requests are issued ONE AT A TIME (max_num_seqs=1, max_tokens=1) so the captured [num_tokens, H]
block is unambiguously that prompt's positions in order; no query_start_loc bookkeeping, and the
per-call overhead is irrelevant for a few thousand prompts. Prompt states are shared by every
rollout from the same prompt (24 here), so this runs once per UNIQUE prompt.

Correctness is checkable against data already on disk: the hidden at the LAST prompt position is
the state that produced the first generated token, so it must equal the generation cache's row 0
for any rollout of that prompt. scripts/capture_prompt_states.py --check asserts exactly that.
"""
from __future__ import annotations

import os

import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu_model_runner import GPUModelRunner


class PromptCaptureModelRunner(GPUModelRunner):
    """GPUModelRunner that stashes the full post-final-norm hidden block of each forward.

    Enabled by additional_config["prompt_capture"]["enabled"] (or env VS_PROMPT_CAPTURE).
    The buffer holds ONE forward's worth; the driver drains it after each single-prompt request.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        cfg = {}
        try:
            cfg = dict((vllm_config.additional_config or {}).get("prompt_capture", {}) or {})
        except Exception:
            cfg = {}
        self._pc_enabled = bool(cfg.get("enabled", os.environ.get("VS_PROMPT_CAPTURE")))
        self._pc_last: torch.Tensor | None = None
        self._pc_forwards = 0
        self._pc_installed = False

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        if self._pc_enabled and not self._pc_installed:
            self._install_capture()

    def _install_capture(self) -> None:
        orig = self.model.forward

        def wrapped(*a, **kw):
            out = orig(*a, **kw)
            h = out[0] if isinstance(out, tuple) else out
            if isinstance(h, torch.Tensor) and h.dim() == 2:
                # keep on GPU; the driver drains once per request (one D2H per prompt)
                self._pc_last = h.detach()
                self._pc_forwards += 1
            return out

        self.model.forward = wrapped          # type: ignore[method-assign]
        self._pc_installed = True

    # ---- driver-facing, reached through the worker extension -------------
    def pc_take(self) -> torch.Tensor | None:
        h, self._pc_last = self._pc_last, None
        return None if h is None else h.to(torch.float16).cpu()

    def pc_stats(self) -> dict:
        return {"prompt_capture_installed": self._pc_installed,
                "prompt_capture_forwards": self._pc_forwards}
