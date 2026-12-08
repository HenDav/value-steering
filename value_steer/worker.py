# SPDX-License-Identifier: Apache-2.0
"""The vLLM worker for every method: `--worker-cls value_steer.worker.ValueSteerWorker`.

The method is named in the engine's additional_config, never inferred from the head:

    vllm serve <model> --worker-cls value_steer.worker.ValueSteerWorker \\
        --additional-config '{"method": "qfd" | "vfd" | "abstain", "head": "<Hub id or directory>",
                              "level": 0.45, ...method options}'

  head       a head in the Hugging Face layout (value_steer.heads); QFD needs a "q" head, VFD and
             abstention a "value" head. A mismatch raises.
  level      the default level (one of the head's calibrated levels); or "threshold", a probability used
             as given. A request may set its own with SamplingParams.extra_args {"level": ...} or
             {"threshold": ...}.
  qfd        "sampling" overrides the head's sampling law ({"temperature", "top_k", "top_p",
             "presence_penalty"}); serve with --generation-config vllm and --no-enable-prefix-caching, and
             per request extra_args "seed" (value_steer.qfd.serve).
  vfd        "num_candidates" (8), "args_fallback", "prob_weight", "single_stream", "scratch_max_seqs";
             no speculative decoding, synchronous scheduling (--no-async-scheduling).
  abstain    no further options; no speculative decoding.
  strict     (vfd, abstain) re-raise errors in the runner's hooks instead of falling back to the base step.

The base Worker builds its model runner in init_device(); this worker replaces it with the method's runner
before the model is loaded (vLLM's supported ParallelConfig.worker_cls surface).
"""
from __future__ import annotations

try:
    from vllm.v1.worker.gpu_worker import Worker
except ModuleNotFoundError as e:  # vLLM is an optional extra; the runner path needs it
    raise ModuleNotFoundError(
        "value_steer.worker requires vLLM. Install the runtime with: "
        'pip install "value-steer[vllm]"'
    ) from e

def qfd_runner_config(cfg: dict, head) -> dict:
    """The QFD runner's configuration (value_steer.qfd.runner) for a server: the head's sampling law."""
    law = dict(cfg.get("sampling") or head.config.get("sampling") or {})
    missing = {"temperature", "top_k", "top_p"} - set(law)
    if missing:
        raise ValueError(f"the sampling law lacks {sorted(missing)} (set \"sampling\")")
    return {"head": cfg["head"], "law": {k: law[k] for k in ("temperature", "top_k", "top_p")},
            "penalties": bool(float(law.get("presence_penalty", 0.0) or 0.0)), "thresholds": []}


class ValueSteerWorker(Worker):
    def init_device(self):
        super().init_device()
        cfg = self.vllm_config.additional_config or {}
        method = cfg.get("method")
        if method is None:
            raise ValueError('additional_config must name the method: {"method": "qfd" | "vfd" | "abstain", '
                             '"head": ..., ...}')
        if not cfg.get("head"):
            raise ValueError("additional_config must name the head")
        from .heads import check_method, load_head
        head = load_head(cfg["head"])
        check_method(method, head)
        from .versions import warn_if_unvalidated
        warn_if_unvalidated()   # serve-time RuntimeWarning if vLLM is untested
        if method == "qfd":
            from .qfd import patches
            from .qfd.serve import QFDServeRunner
            patches.pin_pytorch_top_p()
            self.vllm_config.additional_config = {**cfg, "head": head.source,
                                                  "qfd": qfd_runner_config({**cfg, "head": head.source}, head)}
            self.model_runner = QFDServeRunner(self.vllm_config, self.device)
        elif method == "vfd":
            from .vfd_model_runner import VFDModelRunner
            self.vllm_config.additional_config = {**cfg, "head": head.source}
            self.model_runner = VFDModelRunner(self.vllm_config, self.device)
        else:
            from .abstention_model_runner import AbstentionModelRunner
            self.vllm_config.additional_config = {**cfg, "head": head.source}
            self.model_runner = AbstentionModelRunner(self.vllm_config, self.device)

    # --- calls for llm.collective_rpc
    def interventions(self) -> dict:
        """{request id: generated-token index of the method's first intervention} since the last call (VFD:
        the first step it committed another candidate; abstention: the forced EOS)."""
        r = self.model_runner
        return r.interventions() if hasattr(r, "interventions") else r.stopped()
