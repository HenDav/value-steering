# SPDX-License-Identifier: Apache-2.0
"""Value heads, and their files.

Every head estimates, per token, the probability that the generation fails (does not meet the success
criterion it was trained on), and carries its own calibration: `levels` (alpha) and `failure_thresholds`
(c(alpha)). A method intervenes where the estimated failure probability reaches c(alpha); alpha is the
fraction of the base model's successful validation generations it may intervene on.

Two kinds, each for its own methods:

  "q"      QHead (value_steer.qfd.head): a matrix M [H, H] read through the model's own output
           embedding, one estimate per candidate token. Q-filtered decoding (method="qfd").
  "value"  ValueHead: a scalar MLP on the post-final-norm hidden state, one estimate per state.
           Value-filtered decoding (method="vfd") and dynamic abstention (method="abstain").

Both are stored in the Hugging Face layout, a model repository or a local directory with
`model.safetensors` and `config.json` (docs/head_format.md). `load_head` reads either kind;
`convert_legacy` converts a value head saved as `<name>.bin` + `<name>.bin.meta.json`.
"""
from __future__ import annotations

import copy
import json
import math
import os

import torch
from torch import nn

WEIGHTS_NAME = "model.safetensors"
CONFIG_NAME = "config.json"
VALUE_FORMAT_VERSION = 1
SAMPLING_KEYS = ("temperature", "top_k", "top_p", "presence_penalty")
# the hidden state a value head scores (the tensor the model's output embedding consumes)
FEATURE = {"layer": "final", "norm": "post", "pooling": "none", "dtype": "float32"}


# ---------------------------------------------------------------- calibration shared by both kinds
class Calibrated:
    """Levels and thresholds read from `self.config`."""

    config: dict

    @property
    def levels(self) -> list[float]:
        return list(self.config.get("levels") or [])

    @property
    def failure_thresholds(self) -> list[float]:
        return list(self.config.get("failure_thresholds") or [])

    def failure_threshold(self, level: float) -> float:
        """c(level), for a level the head was calibrated at."""
        for a, c in zip(self.levels, self.failure_thresholds):
            if math.isclose(a, level, rel_tol=0.0, abs_tol=1e-9):
                return float(c)
        raise KeyError(f"level {level} is not calibrated; calibrated levels: {self.levels}")

    def set_calibration(self, levels, thresholds) -> None:
        levels, thresholds = [float(a) for a in levels], [float(c) for c in thresholds]
        if len(levels) != len(thresholds):
            raise ValueError("one threshold per level")
        self.config["levels"], self.config["failure_thresholds"] = levels, thresholds


# ---------------------------------------------------------------- the scalar value head
class ValueHead(nn.Module, Calibrated):
    """Linear(H, H) -> Tanh -> Linear(H, H) -> ReLU -> Linear(H, 1) on the post-final-norm hidden state,
    in float32. `logit(h)` is the logit of the estimated failure probability, `p(h)` the probability."""

    kind = "value"

    def __init__(self, hidden_size: int, config: dict | None = None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, 1),
        ).to(torch.float32)
        self.config = {"value_head_version": VALUE_FORMAT_VERSION, "kind": self.kind, "levels": [],
                       "failure_thresholds": [], "feature": dict(FEATURE), **copy.deepcopy(config or {}),
                       "hidden_size": int(hidden_size)}
        # where the head was read from (an engine's workers load it from there)
        self.source: str | None = None

    def logit(self, h: torch.Tensor) -> torch.Tensor:
        """[..., H] -> [...]."""
        return self.net(h.to(torch.float32)).squeeze(-1)

    def p(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logit(h))

    @property
    def hidden_size(self) -> int:
        return int(self.config["hidden_size"])

    # ------------------------------------------------------------ files
    @classmethod
    def from_pretrained(cls, path_or_repo: str, revision: str | None = None, device=None,
                        **download_kwargs) -> ValueHead:
        """Load a value head from a Hugging Face model repository id or a local directory in that layout.
        The head is frozen and in eval mode."""
        directory = _local_dir(path_or_repo, revision, **download_kwargs)
        config = _read_config(directory)
        if head_kind(config) != cls.kind:
            raise ValueError(f"{path_or_repo} holds a {head_kind(config)!r} head, not a value head")
        from safetensors.torch import load_file
        tensors = load_file(os.path.join(directory, WEIGHTS_NAME))
        head = cls(int(config["hidden_size"]), config)
        head.net.load_state_dict(tensors)
        _validate_value(head)
        head.source = str(path_or_repo)
        head.eval()
        head.requires_grad_(False)
        return head.to(device) if device is not None else head

    def save_pretrained(self, directory: str, overwrite: bool = False) -> None:
        """Write the head in the Hugging Face layout (model.safetensors + config.json)."""
        from safetensors.torch import save_file
        _validate_value(self)
        os.makedirs(directory, exist_ok=True)
        paths = [os.path.join(directory, n) for n in (WEIGHTS_NAME, CONFIG_NAME)]
        if not overwrite and any(os.path.exists(p) for p in paths):
            raise FileExistsError(f"{directory} already holds a head (pass overwrite=True)")
        state = {k: v.detach().to("cpu", torch.float32).contiguous() for k, v in self.net.state_dict().items()}
        save_file(state, paths[0], metadata={"format": "pt"})
        with open(paths[1], "w", encoding="utf-8") as f:
            json.dump(self.config, f, indent=2)
            f.write("\n")


def _validate_value(head: ValueHead) -> None:
    c = head.config
    if c.get("value_head_version") != VALUE_FORMAT_VERSION or c.get("kind") != "value":
        raise ValueError(f"not a value head config (value_head_version {c.get('value_head_version')!r}, "
                         f"kind {c.get('kind')!r})")
    levels, thresholds = c.get("levels") or [], c.get("failure_thresholds") or []
    if len(levels) != len(thresholds):
        raise ValueError(f"{len(levels)} levels but {len(thresholds)} failure_thresholds")
    for a, t in zip(levels, thresholds):
        if not (0.0 < a < 1.0 and 0.0 < t < 1.0):
            raise ValueError(f"level {a} / threshold {t} outside (0, 1)")
    sampling = c.get("sampling")
    if sampling is not None and set(sampling) - set(SAMPLING_KEYS):
        raise ValueError(f"unknown sampling keys {sorted(set(sampling) - set(SAMPLING_KEYS))}")


# ---------------------------------------------------------------- either kind
METHODS = ("qfd", "vfd", "abstain")
HEAD_KIND = {"qfd": "q", "vfd": "value", "abstain": "value"}


def check_method(method: str, head) -> None:
    """Raise unless `method` is known and `head` (a head or its config dict) is of the kind it needs."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    kind = head_kind(head if isinstance(head, dict) else head.config)
    if kind != HEAD_KIND[method]:
        raise ValueError(f"method {method!r} needs a {HEAD_KIND[method]!r} head; this is a {kind!r} head "
                         f"(for {'QFD' if kind == 'q' else 'VFD or abstention'})")


def head_kind(config: dict) -> str:
    """"q" or "value" from a head's config.json (heads written before "kind" existed are QFD heads with
    qfd_head_version)."""
    kind = config.get("kind")
    if kind is None and "qfd_head_version" in config:
        kind = "q"
    if kind not in ("q", "value"):
        raise ValueError(f"unknown head kind {kind!r}")
    return kind


def load_head(path_or_repo: str, revision: str | None = None, device=None, **download_kwargs):
    """A QHead or a ValueHead, whichever the files hold, from a Hugging Face model repository id or a local
    directory in that layout."""
    directory = _local_dir(path_or_repo, revision, **download_kwargs)
    kind = head_kind(_read_config(directory))
    if kind == "q":
        from .qfd.head import QHead
        head = QHead.from_pretrained(directory, device=device)
    else:
        head = ValueHead.from_pretrained(directory, device=device)
    head.source = str(path_or_repo) if os.path.isdir(os.fspath(path_or_repo)) else directory
    return head


def _read_config(directory: str) -> dict:
    with open(os.path.join(directory, CONFIG_NAME), encoding="utf-8") as f:
        return json.load(f)


def _local_dir(path_or_repo: str, revision: str | None = None, **download_kwargs) -> str:
    path = os.fspath(path_or_repo)
    if os.path.isdir(path):
        return path
    if os.path.isfile(path):
        if path.endswith(".safetensors") or path.endswith(CONFIG_NAME):
            return os.path.dirname(os.path.abspath(path))
        raise ValueError(f"{path}: a head is a directory with {WEIGHTS_NAME} and {CONFIG_NAME} "
                         "(convert a .bin head with value_steer.convert_legacy)")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:   # pragma: no cover
        raise ModuleNotFoundError(f"{path} is not a local file or directory; loading a head from the "
                                  "Hugging Face Hub needs `pip install huggingface_hub`") from e
    return snapshot_download(path, revision=revision, allow_patterns=[WEIGHTS_NAME, CONFIG_NAME],
                             **download_kwargs)


# ---------------------------------------------------------------- legacy value heads
def convert_legacy(bin_path: str, out_dir: str | None = None, overwrite: bool = False, **config) -> ValueHead:
    """A value head saved as `<name>.bin` (the state dict of the MLP) with an optional `<name>.bin.meta.json`
    sidecar ({"feature_spec", "threshold", "meta": {"base_model", "hidden_size", "calibration": {"alphas",
    "thresholds", ...}, ...}}), as a ValueHead; written to `out_dir` in the Hugging Face layout when given.
    `config` adds or overrides keys of the new config.json (for example base_model_revision, sampling)."""
    state = torch.load(bin_path, map_location="cpu")
    if not isinstance(state, dict) or "0.weight" not in state:
        raise ValueError(f"{bin_path} is not a value-head state dict (keys 0.weight, 0.bias, 2.weight, ...)")
    side = bin_path + ".meta.json"
    sidecar = json.load(open(side, encoding="utf-8")) if os.path.exists(side) else {}
    meta = dict(sidecar.get("meta") or {})
    cal = meta.pop("calibration", None) or {}
    hidden = int(state["0.weight"].shape[1])
    if meta.get("hidden_size", hidden) != hidden:
        raise ValueError(f"sidecar hidden_size {meta['hidden_size']} != weights {hidden}")
    new = {"base_model": meta.pop("base_model", None), "task": meta.pop("dataset", None)}
    if cal.get("alphas"):
        new["levels"], new["failure_thresholds"] = list(cal["alphas"]), list(cal["thresholds"])
    elif sidecar.get("threshold") is not None and meta.get("cal_tau") is not None:
        new["levels"], new["failure_thresholds"] = [float(meta["cal_tau"])], [float(sidecar["threshold"])]
    training = {k: v for k, v in meta.items() if k not in ("hidden_size", "polarity")}
    if cal:
        training["calibration"] = {k: v for k, v in cal.items() if k not in ("alphas", "thresholds")}
    if training:
        new["training"] = training
    if sidecar.get("feature_spec"):
        new["feature"] = {**FEATURE, **{k: v for k, v in sidecar["feature_spec"].items() if k != "dtype"}}
    new.update(config)
    head = ValueHead(hidden, {k: v for k, v in new.items() if v is not None})
    head.net.load_state_dict({k: v.to(torch.float32) for k, v in state.items()})
    _validate_value(head)
    if out_dir is not None:
        head.save_pretrained(out_dir, overwrite=overwrite)
        head.source = out_dir
    head.eval()
    head.requires_grad_(False)
    return head
