# SPDX-License-Identifier: Apache-2.0
"""Files of a QFD head in the Hugging Face layout (a model repository, or a local directory with the same two
files; see docs/qfd_hub_format.md):

    model.safetensors   one tensor "weight": float32 [H, H], the matrix M
    config.json         {"qfd_head_version": 1, "base_model", "base_model_revision", "hidden_size",
                         "levels", "failure_thresholds", "sampling", "thinking", "task",
                         "success_criterion", "training"}

failure_thresholds[i] is the calibrated threshold c(levels[i]) on the estimated failure probability
sigmoid(z), z = the model's logits projection applied to M h: a candidate token survives iff
sigmoid(z) < c, i.e. iff Q-hat = 1 - sigmoid(z) > 1 - c.
"""
from __future__ import annotations

import json
import os

import torch

FORMAT_VERSION = 1
WEIGHTS_NAME = "model.safetensors"
CONFIG_NAME = "config.json"
TENSOR_NAME = "weight"
THINKING = ("on", "off", "none")
SAMPLING_KEYS = ("temperature", "top_k", "top_p", "presence_penalty")


# ---------------------------------------------------------------- validation
def validate(weight: torch.Tensor, config: dict) -> None:
    """Raise ValueError unless (weight, config) is a well-formed head."""
    if config.get("qfd_head_version") != FORMAT_VERSION:
        raise ValueError(f"qfd_head_version {config.get('qfd_head_version')!r}, expected {FORMAT_VERSION}")
    H = config.get("hidden_size")
    if weight.dtype != torch.float32 or weight.dim() != 2 or tuple(weight.shape) != (H, H):
        raise ValueError(f"weight must be float32 [{H}, {H}], got {weight.dtype} {list(weight.shape)}")
    levels, thresholds = config.get("levels", []), config.get("failure_thresholds", [])
    if len(levels) != len(thresholds):
        raise ValueError(f"{len(levels)} levels but {len(thresholds)} failure_thresholds")
    for a, c in zip(levels, thresholds):
        if not (0.0 < a < 1.0 and 0.0 < c < 1.0):
            raise ValueError(f"level {a} / threshold {c} outside (0, 1)")
    if config.get("thinking") not in THINKING + (None,):
        raise ValueError(f"thinking must be one of {THINKING}")
    sampling = config.get("sampling")
    if sampling is not None and set(sampling) - set(SAMPLING_KEYS):
        raise ValueError(f"unknown sampling keys {sorted(set(sampling) - set(SAMPLING_KEYS))}")


# ---------------------------------------------------------------- Hugging Face layout
def write_hub(directory: str, weight: torch.Tensor, config: dict, overwrite: bool = False) -> None:
    """Write model.safetensors and config.json into `directory`."""
    from safetensors.torch import save_file
    validate(weight, config)
    os.makedirs(directory, exist_ok=True)
    paths = [os.path.join(directory, n) for n in (WEIGHTS_NAME, CONFIG_NAME)]
    if not overwrite and any(os.path.exists(p) for p in paths):
        raise FileExistsError(f"{directory} already holds a head (pass overwrite=True)")
    save_file({TENSOR_NAME: weight.detach().to("cpu").contiguous()}, paths[0], metadata={"format": "pt"})
    with open(paths[1], "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")


def read_hub(directory: str) -> tuple[torch.Tensor, dict]:
    """(M, config) of a head directory in the Hugging Face layout."""
    from safetensors.torch import load_file
    tensors = load_file(os.path.join(directory, WEIGHTS_NAME))
    if set(tensors) != {TENSOR_NAME}:
        raise ValueError(f"{directory}/{WEIGHTS_NAME}: expected one tensor {TENSOR_NAME!r}, "
                         f"found {sorted(tensors)}")
    with open(os.path.join(directory, CONFIG_NAME), encoding="utf-8") as f:
        config = json.load(f)
    validate(tensors[TENSOR_NAME], config)
    return tensors[TENSOR_NAME], config


# ---------------------------------------------------------------- training summary
def training_info(meta: dict) -> dict:
    """config.json's "training" from the trainer's summary (val_loss, seed, calibration, discrimination)."""
    cal = meta.get("calibration", {})
    out = {"objective": "binary cross-entropy of every sampled token's logit against the generation's "
                        "failure label (mean over a generation's tokens, then over the batch)",
           "calibration": "conformal quantile of the per-generation maximum failure probability over "
                          "the base model's successful validation generations"}
    for key in ("val_loss", "seed"):
        if key in meta:
            out[key] = meta[key]
    if "n" in cal:
        out["validation_generations"] = cal["n"]
    if "n_safe" in cal:
        out["validation_successful_generations"] = cal["n_safe"]
    names = {"mean_p_safe": "mean_failure_probability_successful",
             "mean_p_unsafe": "mean_failure_probability_failed", "separation": "separation",
             "auc_traj_max": "auc_max_failure_probability", "auc_traj_mean": "auc_mean_failure_probability"}
    if "discrimination" in meta:
        # validation generations: mean per-token failure probability of the successful and of the failed
        # ones, and the AUC of the per-generation maximum and mean for telling them apart
        out["discrimination"] = {names[k]: v for k, v in meta["discrimination"].items() if k in names}
    return out


# ---------------------------------------------------------------- local or Hub
def load(path_or_repo: str, revision: str | None = None, **download_kwargs) -> tuple[torch.Tensor, dict]:
    """(M, config) from a local directory in the Hugging Face layout (or its model.safetensors) or a
    Hugging Face model repository id (downloaded with huggingface_hub)."""
    path = os.fspath(path_or_repo)
    if os.path.isdir(path):
        return read_hub(path)
    if os.path.isfile(path):
        if path.endswith(".safetensors"):
            return read_hub(os.path.dirname(os.path.abspath(path)))
        raise ValueError(f"{path}: a head is a directory with {WEIGHTS_NAME} and {CONFIG_NAME}")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:   # pragma: no cover
        raise ModuleNotFoundError(f"{path} is not a local file or directory; loading a head from the "
                                  "Hugging Face Hub needs `pip install huggingface_hub`") from e
    local = snapshot_download(path, revision=revision, allow_patterns=[WEIGHTS_NAME, CONFIG_NAME],
                              **download_kwargs)
    return read_hub(local)
