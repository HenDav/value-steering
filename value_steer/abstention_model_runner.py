# SPDX-License-Identifier: Apache-2.0
"""
Dynamic-abstention for vLLM 0.19.1 (Paper 1), SAMPLING-SITE integration.

Supersedes abstention_proposer.py. The proposer route rode `extract_hidden_states`
and fed the head an aux (intermediate, pre-final-norm) hidden state, which does not
match the shared feature contract. This variant reads `sample_hidden_states` -- the
final-layer POST-norm hidden, the exact tensor lm_head consumes and the exact tensor
VFD scores -- so abstention and VFD share BOTH the head (heads.ValueHead)
AND the feature (heads.FEATURE).

Mechanism
---------
In V1, execute_model() stashes ExecuteModelState carrying `logits` and
`sample_hidden_states`; sample_tokens() then samples from `logits`
(gpu_model_runner.py:4101 / 4123-4167). Abstention is a logits rewrite applied in
place before delegating:

    p_fail = value_head.p(sample_hidden_states)   # [num_reqs], estimated failure probability
    abstain = p_fail >= c                         # stop when failure is likely
    logits[abstain] = -inf; logits[abstain, EOS] = 0   # sampler emits EOS -> stop

No candidate forward (abstention only needs h_t, not h_{t+1}), no aux-layer plumbing,
no KV surgery. One forward per token, unchanged from the base runner.

Direction: every value head estimates the probability that the generation fails (label 1 =
failure), and c = c(alpha) is calibrated so that a successful generation of the base model is stopped
with probability at most alpha.

Config: vllm_config.additional_config = {"method": "abstain", "head": <value head>, "level" or
"threshold", "strict"}; per request, SamplingParams.extra_args "level" or "threshold"
(value_steer.levels). `stopped()` returns, per request, the generated-token index at which abstention
forced EOS. Requires speculative decoding OFF
(under spec, logits rows are draft+bonus positions, not 1:1 with requests, so the
hook no-ops). Chunked prefill IS handled: non-spec logits rows are 1:1 with requests
(gpu_model_runner.py:2047), and partial-prefill rows -- whose sampled tokens vLLM
discards -- are skipped per-row.

Status: SAMPLING-SITE SCAFFOLD. Fully implemented against the pinned APIs; remaining
validation (EOS actually fires end-to-end) is the GPU behavioral check in compat_check.
"""

from __future__ import annotations

import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from .heads import ValueHead
from .levels import engine_threshold, request_threshold
from .steering_ops import force_eos_rows


class AbstentionModelRunner(GPUModelRunner):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        cfg = vllm_config.additional_config or {}
        self.abstain_enabled: bool = True
        self.strict: bool = bool(cfg.get("strict", False))   # CI: re-raise, don't swallow

        self.head = ValueHead.from_pretrained(cfg["head"])
        hidden = self.model_config.get_hidden_size()
        if self.head.hidden_size != hidden:
            raise ValueError(f"head hidden size {self.head.hidden_size} != model hidden size {hidden}")
        self.value_head = self.head.to(device)
        self.default_c = engine_threshold(cfg, self.head)
        self._thr: dict[str, float] = {}
        self._stopped: dict[str, int] = {}    # request id -> generated-token index of the forced EOS

        # EOS id(s): hf_config.eos_token_id may be int, list, or None.
        mc = self.model_config
        eos = getattr(mc.hf_config, "eos_token_id", None)
        if eos is None:
            eos = getattr(mc.hf_text_config, "eos_token_id", None)
        if eos is None:
            raise ValueError("Could not resolve eos_token_id for abstention.")
        self.eos_token_id: int = eos[0] if isinstance(eos, (list, tuple)) else int(eos)

    # ------------------------------------------------------------------ #
    # Hook: force EOS in logits where V̂ < c, then delegate.             #
    # ------------------------------------------------------------------ #
    def sample_tokens(self, grammar_output):
        st = self.execute_model_state
        if st is None or not self.abstain_enabled:
            return super().sample_tokens(grammar_output)
        try:
            self._apply_abstention(st)   # mutates st.logits in place
        except Exception:
            if self.strict:
                raise
            # Production: abstention must never crash decoding; use base logits.
        return super().sample_tokens(grammar_output)

    @torch.inference_mode()
    def _apply_abstention(self, st) -> None:
        logits = st.logits                    # [num_rows, vocab]
        h = st.sample_hidden_states           # [num_rows, H], post-norm == lm_head input

        num_reqs = self.input_batch.num_reqs
        num_rows = logits.shape[0]
        # Non-spec decode: logits_indices == query_start_loc[1:] - 1, i.e. exactly
        # one row per request in input_batch order (gpu_model_runner.py:2047). So
        # row i <-> request i, and num_rows == num_reqs even on MIXED prefill+decode
        # steps. The only case this breaks is speculative decoding (rows are draft+
        # bonus positions, not 1:1 with requests), which abstention does not support.
        if num_rows != num_reqs:
            if self.strict:
                raise AssertionError(
                    f"num_rows ({num_rows}) != num_reqs ({num_reqs}): abstention "
                    "requires speculative decoding OFF (its logits rows are not 1:1 "
                    "with requests)."
                )
            return

        vhat = self.value_head.p(h)           # [num_rows] in (0, 1)

        sched = st.scheduler_output.num_scheduled_tokens   # req_id -> count
        computed = self.input_batch.num_computed_tokens_cpu  # per req index
        prompt = self.input_batch.num_prompt_tokens          # per req index
        req_ids = self.input_batch.req_ids

        sps = [self.requests[req_ids[i]].sampling_params for i in range(num_reqs)]
        c = torch.tensor(
            [self._threshold(req_ids[i], sp) for i, sp in enumerate(sps)],
            device=logits.device,
            dtype=vhat.dtype,
        )
        abstain = vhat >= c                   # stop when failure is likely (see direction note)

        # Keep only rows that emit a KEPT token this step and won't have EOS
        # suppressed downstream:
        #   * partial-prefill rows -- vLLM computes their logits "for simplicity"
        #     then DISCARDS the sampled token (gpu_model_runner.py:2041-2044). A row
        #     is generating iff its prompt is fully consumed by end of this step.
        #   * ignore_eos rows -- forcing -inf except EOS becomes an all -inf row once
        #     the EOS mask is applied (NaN). min_tokens has the same hazard until the
        #     minimum is met; left to the operator (abstention + min_tokens conflict).
        for i, sp in enumerate(sps):
            if not bool(abstain[i]):
                continue
            generating = computed[i] + sched.get(req_ids[i], 0) >= prompt[i]
            if (not generating) or getattr(sp, "ignore_eos", False):
                abstain[i] = False

        if not bool(abstain.any()):
            return

        force_eos_rows(logits, abstain, self.eos_token_id)  # in-place; see steering_ops
        for i in abstain.nonzero().flatten().tolist():
            self._stopped.setdefault(req_ids[i], int(computed[i] + sched.get(req_ids[i], 0) - prompt[i]))

    def _threshold(self, req_id: str, sp) -> float:
        t = self._thr.get(req_id)
        if t is None:
            t = self._thr[req_id] = request_threshold(getattr(sp, "extra_args", None), self.head, self.default_c)
        return t

    def stopped(self) -> dict:
        """{request id: generated-token index of the EOS abstention forced} since the last call; clears it."""
        out, self._stopped, self._thr = self._stopped, {}, {}
        return out


# ---------------------------------------------------------------------------
# Wiring: value_steer.worker.ValueSteerWorker installs this runner for method "abstain"
# (value_steer.make_engine, or vllm serve --worker-cls value_steer.worker.ValueSteerWorker).
# Shares heads.ValueHead and the post-norm feature with vfd_model_runner.py.
