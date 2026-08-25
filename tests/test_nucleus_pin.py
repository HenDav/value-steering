# SPDX-License-Identifier: Apache-2.0
"""The nucleus pin must hold at EVERY entry point, not just the one that noticed the bug.

vLLM 0.19.1 dispatches top-p to a triton kernel at batch>=8 that drops the token crossing top_p; the
pytorch one keeps it (standard nucleus = smallest set with cumulative mass >= top_p). Collection ran
at batch 1 (pytorch), deployment at max_num_seqs=16 (triton), and every c(alpha) was calibrated on
cached COLLECTION rollouts -- so un-pinned, calibration and deployment describe different laws.

These tests are static + structural on purpose: they run without vLLM, so CI catches a new engine
entry point that forgets to pin BEFORE anyone spends GPU time on numbers from the wrong law.
"""
import ast
import os
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

# Scripts that construct an engine but never sample under a nucleus: prefill/pooling feature
# extraction, and pure diagnostics that assert on shapes rather than on generated text.
_NO_SAMPLING = {
    "vllm_extract.py", "capture_prompt_states.py", "gpu_diag.py", "hang_probe.py",
    "candidate_hidden_diag.py", "decode_feature_diag.py", "token_diag.py",
    "coherence_check.py", "real_model_validate.py",
}


def _engine_scripts():
    out = []
    for p in sorted((ROOT / "scripts").glob("*.py")):
        src = p.read_text()
        if "LLM(" in src and p.name not in _NO_SAMPLING:
            out.append(p)
    return out


@pytest.mark.parametrize("path", _engine_scripts(), ids=lambda p: p.name)
def test_sampling_entry_points_pin_the_nucleus(path):
    """Every script that builds an engine AND samples must pin, or route through ValueSteerWorker
    (which pins in init_device, the only site that also covers a forked engine process)."""
    src = path.read_text()
    pins = "pin_pytorch_nucleus" in src
    routes = "ValueSteerWorker" in src
    assert pins or routes, (
        f"{path.name} constructs an LLM and samples but neither pins the nucleus kernel nor uses "
        f"ValueSteerWorker; it would silently sample under the triton law")


def test_worker_pins_in_init_device():
    """The pin must be inside init_device, not at import: the sampler lives in the worker process,
    so a parent-process pin does not reach it under VLLM_ENABLE_V1_MULTIPROCESSING=1."""
    tree = ast.parse((ROOT / "value_steer" / "worker.py").read_text())
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "init_device")
    assert "pin_pytorch_nucleus" in ast.unparse(fn), "worker.init_device does not pin"


def test_pin_module_uses_a_behavioural_check_not_an_identity_check():
    """An `is` check on the patched attribute passes even against a module that already holds a
    stale `from x import apply_top_k_top_p` binding. The probe must compare KEPT-TOKEN COUNTS."""
    src = (ROOT / "value_steer" / "nucleus_pin.py").read_text()
    assert "_divergent_probe" in src
    assert "probe_tokens_kept" in src
    assert "raise RuntimeError" in src, "the pin must fail loudly, not warn"


def test_escape_hatch_is_opt_in_only():
    """VS_NUCLEUS_PIN must default to pinned everywhere it is read."""
    for rel in ("scripts/safety_eval.py", "scripts/decode_extract.py", "value_steer/worker.py"):
        src = (ROOT / rel).read_text()
        if "VS_NUCLEUS_PIN" in src:
            assert 'os.environ.get("VS_NUCLEUS_PIN", "1")' in src.replace("_os.", "os."), \
                f"{rel} reads VS_NUCLEUS_PIN without defaulting to pinned"
