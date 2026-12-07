# SPDX-License-Identifier: Apache-2.0
"""Settings and small patches of vLLM 0.19.1 that QFD's runs depend on. All of them are applied in the
driver's process, which also hosts the engine (the in-process engine is required)."""
from __future__ import annotations

import json
import os
import re


def set_engine_env() -> None:
    """Call before importing vllm. The engine runs in the driver's process (the driver reads the runner's
    state directly), and vLLM's compile cache is off (a cached graph compiled without the steering hooks would
    drop them)."""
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


def _gemma4_lora() -> None:
    """vLLM's Gemma 4 multimodal wrapper lacks the LoRA marker although its text model supports adapters; mark
    it LoRA-capable for the language model only (as vLLM's Gemma 3 wrapper is)."""
    try:
        from vllm.model_executor.models import gemma4_mm
        try:
            from vllm.model_executor.models.module_mapping import MultiModelKeys
        except ImportError:
            from vllm.model_executor.models.interfaces import MultiModelKeys
    except Exception:
        return
    cls = getattr(gemma4_mm, "Gemma4ForConditionalGeneration", None)
    if cls is None or getattr(cls, "supports_lora", False):
        return
    cls.supports_lora = True
    defaults = {"embedding_modules": {}, "embedding_padding_modules": [], "lora_skip_prefixes": [],
                "is_3d_moe_weight": False, "is_non_gated_moe": False}
    for name, value in defaults.items():
        if not hasattr(cls, name):
            setattr(cls, name, value)
    if not hasattr(cls, "get_mm_mapping"):
        def get_mm_mapping(self):
            return MultiModelKeys.from_string_field(language_model="language_model",
                                                    connector=["embed_vision", "embed_audio"],
                                                    tower_model=["vision_tower", "audio_tower"])
        cls.get_mm_mapping = get_mm_mapping


def lora_support() -> None:
    """Make vLLM's LoRA manager apply PEFT adapters fully on the three models. Call before constructing LLM.

    1. Gemma 4: mark the wrapper LoRA-capable (above).
    2. Nemotron: the shared-expert MLP is registered under two module names; the manager would set the adapter
       under the real name and then reset the same wrapper through the alias. The alias is not registered.
    3. Gemma 4: the decoder layers are reachable under a second name (self_decoder / cross_decoder), which a
       PEFT adapter does not carry; a name without weights resolves to its `layers.<j>` twin (the same base
       layer object first, else by layer index)."""
    _gemma4_lora()
    from vllm.lora import model_manager as mm
    manager = mm.LoRAModelManager
    if getattr(manager, "_qfd_patched", False):
        return
    register = manager.register_module
    get_weights = manager._get_lora_layer_weights

    def register_module(self, module_name, module):
        if "._shared_experts." in module_name:
            return
        return register(self, module_name, module)

    def alias_map(self):
        m = getattr(self, "_qfd_decoder_alias", None)
        if m is not None:
            return m
        m, canon = {}, {}
        for n, mod in self.modules.items():
            if ".layers." in n and "decoder_layers" not in n:
                canon[id(getattr(mod, "base_layer", mod))] = n
                canon[id(mod)] = n
        found = (re.search(r"self_decoder\.decoder_layers\.(\d+)\.", k) for k in self.modules)
        n_self = 1 + max([int(x.group(1)) for x in found if x] or [-1])
        for n, mod in self.modules.items():
            if "decoder_layers" not in n:
                continue
            c = canon.get(id(getattr(mod, "base_layer", mod))) or canon.get(id(mod))
            if not c:
                x = re.search(r"(self|cross)_decoder\.decoder_layers\.(\d+)\.(.*)$", n)
                if x:
                    j = int(x.group(2)) + (n_self if x.group(1) == "cross" else 0)
                    c = f"{n[:n.index(x.group(1) + '_decoder')]}layers.{j}.{x.group(3)}"
                    if c not in self.modules:
                        c = None
            if c:
                m[n] = c
        self._qfd_decoder_alias = m
        return m

    def _get_lora_layer_weights(self, lora_model, module_name):
        w = get_weights(self, lora_model, module_name)
        if w is None and "decoder_layers" in module_name:
            c = alias_map(self).get(module_name)
            if c:
                w = get_weights(self, lora_model, c)
        return w

    manager.register_module = register_module
    manager._get_lora_layer_weights = _get_lora_layer_weights
    manager._qfd_patched = True
