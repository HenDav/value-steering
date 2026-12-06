# SPDX-License-Identifier: Apache-2.0
"""The QFD head: a hidden-to-hidden linear map M scored through the model's frozen output embedding.

For a post-final-norm hidden state h, the head's logit for next token a is z(a) = lm_head(M h)[a],
the logit of the estimated probability that the generation fails if a is emitted;
Q-hat(a) = 1 - sigmoid(z(a)) is the estimated probability of success. One extra output-embedding
product scores every candidate token; the model's own forward is untouched.

A head carries its calibration: `levels` (alpha, the fraction of the base model's successful
validation generations QFD may fail to retain) and `failure_thresholds` (c(alpha), a candidate
survives iff sigmoid(z) < c). File formats: `value_steer.qfd.hub`.
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn

from . import hub


class QHead(nn.Module):
    """M [H, H] (float32, no bias), stored as `net[0].weight` (state-dict key "0.weight" of `net`)."""

    def __init__(self, hidden_size: int, config: dict | None = None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden_size, hidden_size, bias=False)).to(torch.float32)
        nn.init.zeros_(self.net[0].weight)
        self.config = {"qfd_head_version": hub.FORMAT_VERSION, "levels": [], "failure_thresholds": [],
                       **copy.deepcopy(config or {}), "hidden_size": int(hidden_size)}
        # where the head was read from (an engine's workers load it from there)
        self.source: str | None = None

    # ------------------------------------------------------------ the computation
    def value_hidden(self, h: torch.Tensor) -> torch.Tensor:
        """[..., H] -> [..., H]: M h in float32; the caller projects it through the output embedding."""
        return self.net(h.to(torch.float32))

    @property
    def weight(self) -> torch.Tensor:
        return self.net[0].weight

    @property
    def hidden_size(self) -> int:
        return int(self.config["hidden_size"])

    # ------------------------------------------------------------ calibration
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

    # ------------------------------------------------------------ files
    @classmethod
    def from_pretrained(cls, path_or_repo: str, revision: str | None = None, device=None,
                        **download_kwargs) -> QHead:
        """Load a head from a Hugging Face model repository id, a local directory in that layout, or
        an original `.bin` file (with its `.bin.meta.json`). The head is frozen and in eval mode."""
        weight, config = hub.load(path_or_repo, revision=revision, **download_kwargs)
        head = cls(int(weight.shape[0]), config)
        with torch.no_grad():
            head.net[0].weight.copy_(weight)
        head.source = str(path_or_repo)
        head.eval()
        head.requires_grad_(False)
        return head.to(device) if device is not None else head

    def save_pretrained(self, directory: str, overwrite: bool = False) -> None:
        """Write the head in the Hugging Face layout (model.safetensors + config.json)."""
        weight = self.net[0].weight.detach().to("cpu", torch.float32)
        hub.write_hub(directory, weight, dict(self.config), overwrite=overwrite)

    def save_legacy(self, bin_path: str, threshold: float | None = None, meta: dict | None = None) -> None:
        """Write the head in the original layout (`bin_path` + `bin_path`.meta.json)."""
        hub.write_legacy(bin_path, self.net.state_dict(), threshold, meta or {})
