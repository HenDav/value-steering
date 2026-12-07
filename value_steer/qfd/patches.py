# SPDX-License-Identifier: Apache-2.0
"""Settings and small patches of vLLM 0.19.1 that QFD's runs depend on. All of them are applied in the
driver's process, which also hosts the engine (the in-process engine is required)."""
from __future__ import annotations

import json
import os


def set_engine_env() -> None:
    """Call before importing vllm. The engine runs in the driver's process (the driver reads the runner's
    state directly), and vLLM's compile cache is off (a cached graph compiled without the hooks a runner
    subclass installs on the model's layers would drop them)."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def pin_pytorch_top_p() -> None:
    """Route vLLM's top-k / top-p filter to its PyTorch implementation at every batch size.

    vLLM dispatches to a Triton kernel from batch size 8 on, and the two differ: the PyTorch one keeps the
    token whose inclusive cumulative mass first reaches top_p (the standard nucleus), the Triton one drops it.
    The head-data rollouts use vLLM's own sampler and must follow one law at every batch size."""
    from vllm.v1.sample.ops import topk_topp_sampler as M
    pytorch_impl = M.apply_top_k_top_p_pytorch

    def apply_top_k_top_p(logits, k, p):
        if p is None and k is None:
            return logits
        return pytorch_impl(logits, k, p)

    M.apply_top_k_top_p = apply_top_k_top_p


def is_mamba_hybrid(model: str) -> bool:
    try:
        return json.load(open(os.path.join(model, "config.json"))).get("model_type") == "nemotron_h"
    except Exception:
        return "nemotron" in str(model).lower()


def mamba_piecewise(kw: dict) -> dict:
    """Engine arguments for Mamba-hybrid checkpoints: piecewise CUDA graphs. vLLM's full decode graph corrupts
    the Mamba state of a request after a preemption (NaN logits, token 0 to the cap)."""
    if kw.get("enforce_eager") or not is_mamba_hybrid(kw.get("model", "")):
        return kw
    cc = dict(kw.get("compilation_config") or {})
    cc["cudagraph_mode"] = "PIECEWISE"
    kw["compilation_config"] = cc
    return kw
