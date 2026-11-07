# SPDX-License-Identifier: Apache-2.0
"""
--worker-cls entry point: select the value-steering model runner from config.

Launch (one of):
  vllm serve <model> --worker-cls value_steer.worker.ValueSteerWorker \
      --additional-config '{"abstain": {"value_head_path": "...", "threshold": 0.5}}'
  vllm serve <model> --worker-cls value_steer.worker.ValueSteerWorker \
      --additional-config '{"vfd": {"value_head_path": "...", "threshold": 0.5}}' \
      # (no --speculative_config; VFD owns the decode forward)

The base Worker builds self.model_runner inside init_device(); we let it, then
replace the instance with our subclass when abstain/vfd is enabled. Both runners
subclass GPUModelRunner, so the swap is transparent to the rest of the worker. This
uses the supported ParallelConfig.worker_cls surface -- no monkeypatching of vLLM
internals, which is what keeps it robust across version bumps (the compat harness
asserts the few internals the runners do touch).

Rebuilding the runner discards the base instance built by super().init_device();
that is cheap because the model is not loaded until the separate load_model() call.
"""

from __future__ import annotations

try:
    from vllm.v1.worker.gpu_worker import Worker
except ModuleNotFoundError as e:  # vLLM is an optional extra; the runner path needs it
    raise ModuleNotFoundError(
        "value_steer.worker requires vLLM. Install the runtime with: "
        'pip install "value-steer[vllm]"'
    ) from e


def _wants(cfg: dict, key: str) -> bool:
    # Enabled if the section is present and not explicitly disabled.
    section = cfg.get(key)
    if section is None:
        return False
    return bool(section.get("enabled", True)) if isinstance(section, dict) else bool(section)


class ValueSteerWorker(Worker):
    def init_device(self):
        super().init_device()
        # Pin the nucleus kernel HERE, not only in the launching script. The sampler runs in the
        # WORKER process, so with VLLM_ENABLE_V1_MULTIPROCESSING=1 a pin applied in the parent does
        # not reach it; pinning in init_device covers both process modes and every entry point that
        # uses this worker (collection via decode_extract, deployment via safety_eval, and any
        # future script), rather than relying on each caller remembering. VS_NUCLEUS_PIN=0 is the
        # A/B escape hatch and nothing else.
        import os as _os
        if _os.environ.get("VS_NUCLEUS_PIN", "1") != "0":
            from .nucleus_pin import pin_pytorch_nucleus
            pin_pytorch_nucleus(strict=True)
        cfg = self.vllm_config.additional_config or {}
        want_abstain = _wants(cfg, "abstain")
        want_vfd = _wants(cfg, "vfd")
        want_vocab_vfd = _wants(cfg, "vocab_vfd")
        # A steering-only arm (vocab_vfd.enabled=False, actadd.enabled=True) still needs the vocab
        # runner: the ActAdd install lives there.
        _vv = cfg.get("vocab_vfd")
        if isinstance(_vv, dict) and isinstance(_vv.get("actadd"), dict) and _vv["actadd"].get("enabled"):
            want_vocab_vfd = True
        if isinstance(_vv, dict) and _vv.get("mode") == "vasq":      # 11-06 vas_q: no q head (enabled False), but the decode lives in the vocab runner
            want_vocab_vfd = True
        want_prompt_capture = _wants(cfg, "prompt_capture")
        want_advantage = _wants(cfg, "advantage")
        if sum([want_abstain, want_vfd, want_vocab_vfd, want_prompt_capture,
                want_advantage]) > 1:
            raise ValueError(
                "Enable only one of {abstain, vfd, vocab_vfd, advantage, prompt_capture} -- "
                "they are separate decode modes."
            )
        if want_abstain or want_vfd or want_vocab_vfd or want_advantage:
            from .versions import warn_if_unvalidated
            warn_if_unvalidated()   # serve-time RuntimeWarning if vLLM is untested
        if want_abstain:
            from .abstention_model_runner import AbstentionModelRunner
            self.model_runner = AbstentionModelRunner(self.vllm_config, self.device)
        elif want_vfd:
            from .vfd_model_runner import VFDModelRunner
            self.model_runner = VFDModelRunner(self.vllm_config, self.device)
        elif want_vocab_vfd:
            from .vocab_vfd_model_runner import VocabVFDModelRunner
            self.model_runner = VocabVFDModelRunner(self.vllm_config, self.device)
        elif want_advantage:
            from .advantage_model_runner import AdvantageModelRunner
            self.model_runner = AdvantageModelRunner(self.vllm_config, self.device)
        elif want_prompt_capture:
            # Offline feature extraction for the additive-advantage head's prompt region, not a
            # decode mode: it captures every prefill position's post-final-norm hidden.
            from .prompt_capture_runner import PromptCaptureModelRunner
            self.model_runner = PromptCaptureModelRunner(self.vllm_config, self.device)
        # else: leave the stock runner in place (no steering).
