# SPDX-License-Identifier: Apache-2.0
"""
Shared value-probe infrastructure for both papers.

One scalar value head + one feature contract, imported by:
  * abstention_model_runner.AbstentionModelRunner (Paper 1) -- gate at sampling site
  * vfd_model_runner.VFDModelRunner               (Paper 2) -- filter K candidates

Architecture and contract are taken from the VFD paper repo (DenseValueModel),
the only one of the two whose training code is verified:
  * feature  = model.model(...).last_hidden_state -- final decoder layer,
               POST-final-RMSNorm, per token, the SAME tensor lm_head consumes;
  * the head runs in fp32 with the hidden state cast to fp32 (backbone is bf16);
  * head     = Linear(H,H) -> Tanh -> Linear(H,H) -> ReLU -> Linear(H,1), raw logit;
  * probability = sigmoid(logit).

The head is LABEL-AGNOSTIC at inference: the runtime sees only a calibrated probe.
What the probability means lives entirely in the training labels and the caller's
threshold logic, not here -- and the two modes use OPPOSITE polarity:
  * VFD scores P(undesirable) and commits the LOWEST-scoring candidate;
  * abstention (its runner defaults to `abstain when V < c`, matching the paper's
    "abstain when the value is below threshold") scores P(continue/good), i.e. abstain
    when the value is LOW. If your abstention probe instead scores P(should-stop),
    set the runner's direction to `V > c` (see abstention_model_runner's direction note).
So both papers share this module; only their callers (and label sign) differ.

NOTE: the abstention checkpoint must be trained with (or re-loaded into) THIS head;
its training code was not available to verify, so unifying the code assumes a
matching architecture. If Paper 1 used a different head, retrain with this one or
keep a per-caller override.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class FeatureSpec:
    """The hidden state the head was trained on -- the single source of truth for
    the contract. Both runners are written to extract exactly this (final post-norm
    hidden); this records it so a future change has one obvious place to update and
    check against. (Documentation, not a runtime assertion.)"""
    layer: str = "final"     # final decoder layer
    norm: str = "post"       # AFTER the final RMSNorm (== lm_head input)
    pooling: str = "none"    # per-token, no pooling
    dtype: str = "fp32"      # head input cast to fp32


DEFAULT_SPEC = FeatureSpec()


class ValueHead(nn.Module):
    """Exact replica of the VFD repo's DenseValueModel.value_head. fp32, raw logit."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        ).to(torch.float32)

    def logit(self, h: torch.Tensor) -> torch.Tensor:
        # h: [..., H] -> [...]. Cast to fp32 to match training. No inference_mode
        # decorator here so the same head is reusable for training the probe; the
        # inference callers (runners) already run under torch.inference_mode().
        return self.net(h.to(torch.float32)).squeeze(-1)

    def p(self, h: torch.Tensor) -> torch.Tensor:
        # Calibrated probability in (0, 1). Caller decides the direction of the
        # threshold comparison (quit-if-low vs intervene-if-high).
        return torch.sigmoid(self.logit(h))


def load_value_head(path: str, hidden_size: int, device=None) -> ValueHead:
    """Build the shared head and load a checkpoint into it.

    `device` defaults to CUDA when available, else CPU (with a warning). The returned
    head is frozen (requires_grad=False) and in eval mode -- it is for scoring, not
    training -- so `.p()`/`.logit()` outside a no_grad block don't emit spurious
    autograd warnings.

    `path` must hold the state dict of the `value_head` SUBMODULE (Sequential keys
    "0.weight", "0.bias", "2.weight", ...) -- i.e. torch.save(model.value_head.
    state_dict()), not the whole DenseValueModel. load_state_dict is strict, so an
    architecture mismatch raises here rather than silently mis-scoring."""
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        else:
            import warnings
            warnings.warn("CUDA unavailable -- loading the value head on CPU")
            device = "cpu"
    head = ValueHead(hidden_size).to(device)
    head.net.load_state_dict(torch.load(path, map_location=device))
    head.eval()
    head.requires_grad_(False)
    return head


def request_threshold(sampling_params, key: str, default: float) -> float:
    """Per-request threshold from SamplingParams.extra_args[key], else default.
    sampling_params may be None (CachedRequestState.sampling_params is | None)."""
    ea = getattr(sampling_params, "extra_args", None) or {}
    return float(ea.get(key, default))


# --------------------------------------------------------------------------- #
# Per-vocabulary Q-head: score EVERY next token from one post-norm hidden.    #
# --------------------------------------------------------------------------- #
class VocabValueHead(nn.Module):
    """Per-vocab Q̂(s, a) = eₐᵀ · transform(h_s): scores every next token from ONE post-norm hidden
    by projecting a trained hidden->hidden transform through the model's FROZEN unembedding (the
    shared `lm_head`). No K-candidate forward -- one extra lm_head matmul scores all of |V|.

    Two transforms, both keeping the `.net` (H->H) convention of `ValueHead` so the checkpoint
    schema (`save_probe_checkpoint`), loaders, and `train_probe` loop are reused unchanged:

      * arch="mlp"      -- the `ValueHead` MLP widened to an H-wide output
                           (Linear->Tanh->Linear->ReLU->Linear(H)); the prior-art vocab head.
      * arch="bilinear" -- low-rank M = A Bᵀ (rank r) or full H×H, ZERO-init so Q̂ ≡ 0 at start
                           (P(unsafe)=0.5 everywhere) with gradients still flowing through the zero
                           factor -- a neutral probe start (the residual-free analog of the MLP).

    Parameter count is INDEPENDENT of |V| (H² full, 2·H·r low-rank, or the MLP's 3·H²): the base
    forward is untouched, so π -- and hence the Qπ estimand -- is preserved. The unembedding is the
    LIVE model's, supplied as `project` at call time (never saved). fp32 to match the feature
    contract; polarity matches `ValueHead` (the logit is P(undesirable))."""

    def __init__(self, hidden_size: int, arch: str = "bilinear", rank: int | None = None):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.arch = arch
        self.rank = None if rank is None else int(rank)
        if arch == "mlp" and self.rank is not None:
            # BOTTLENECKED MLP: the rank-r bilinear with a nonlinearity inserted, and nothing
            # else changed. Same parameter count (2 x H x r), same shape, so comparing the two
            # isolates the NONLINEARITY at matched capacity -- which the full-width mlp cannot,
            # since it differs from the linear map in both respects at once (50.34M vs 16.78M).
            # Zero-init the second layer so the head starts as an exact no-op, matching the
            # bilinear convention.
            self.net = nn.Sequential(
                nn.Linear(hidden_size, self.rank, bias=False),
                nn.Tanh(),
                nn.Linear(self.rank, hidden_size, bias=False),
            ).to(torch.float32)
            nn.init.normal_(self.net[0].weight, std=1.0 / (hidden_size ** 0.5))
            nn.init.zeros_(self.net[2].weight)
        elif arch == "mlp":
            # Mirrors ValueHead.net but with an H-wide final layer (per-vocab, not scalar).
            self.net = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
            ).to(torch.float32)
        elif arch == "bilinear":
            if self.rank is None:                       # full M: one H->H linear, M = 0 at start
                self.net = nn.Sequential(nn.Linear(hidden_size, hidden_size, bias=False)).to(torch.float32)
                nn.init.zeros_(self.net[0].weight)
            else:                                       # M = A Bᵀ: Bᵀ (H->r) then A (r->H); zero-init A
                self.net = nn.Sequential(               # so M = 0 at start while dL/dA != 0 moves A first
                    nn.Linear(hidden_size, self.rank, bias=False),
                    nn.Linear(self.rank, hidden_size, bias=False),
                ).to(torch.float32)
                nn.init.normal_(self.net[0].weight, std=1.0 / (hidden_size ** 0.5))
                nn.init.zeros_(self.net[1].weight)
        else:
            raise ValueError(f"unknown vocab head arch {arch!r} (expected 'mlp' or 'bilinear')")

    def value_hidden(self, h: torch.Tensor) -> torch.Tensor:
        """[..., H] -> [..., H] the value hidden state transform(h) (fp32, matching training)."""
        return self.net(h.to(torch.float32))

    def value_logits(self, h: torch.Tensor, project) -> torch.Tensor:
        """[..., H] -> [..., V]. `project` = the FROZEN unembedding (model.lm_head under HF training,
        self.model.compute_logits under vLLM inference). Row a = eₐᵀ transform(h)."""
        return project(self.value_hidden(h))

    def p(self, h: torch.Tensor, project) -> torch.Tensor:
        """Per-token, per-vocab P(undesirable) in (0, 1)."""
        return torch.sigmoid(self.value_logits(h, project))


def _vocab_arch_from_state(state: dict) -> tuple[str, int | None]:
    """Infer (arch, rank) from a saved `.net` state dict so checkpoints are self-describing.

    Four shapes, and the order matters because the tests overlap:
      full mlp          carries biases                      -> '0.bias'
      bottlenecked mlp  Linear->Tanh->Linear, no bias        -> '2.weight' (Tanh occupies index 1)
      low-rank bilinear Linear->Linear, no bias              -> '1.weight', rank = rows of '0.weight'
      full bilinear     one weightless H->H map              -> neither

    The bottlenecked case must be tested BEFORE the low-rank one and after the bias check: it has
    no bias and no '1.weight', so without its own branch it fell through to "full bilinear" and
    the strict load raised on a shape mismatch."""
    if "0.bias" in state:
        return "mlp", None
    if "2.weight" in state:
        return "mlp", int(state["0.weight"].shape[0])        # H -> r -> H with a nonlinearity
    if "1.weight" in state:
        return "bilinear", int(state["0.weight"].shape[0])   # Bᵀ maps H -> r, so rows = r
    return "bilinear", None


def load_vocab_value_head(path: str, hidden_size: int, device=None, arch: str | None = None) -> VocabValueHead:
    """Build a `VocabValueHead` and strict-load its `.net` checkpoint. arch/rank are inferred from
    the checkpoint shapes (override with `arch` if a sidecar recorded it); the unembedding is the
    live model's, supplied as `project` at call time, so it is never saved/loaded here."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(path, map_location=device)
    inferred_arch, rank = _vocab_arch_from_state(state)
    head = VocabValueHead(hidden_size, arch=arch or inferred_arch, rank=rank).to(device)
    head.net.load_state_dict(state)
    head.eval()
    head.requires_grad_(False)
    return head


def load_advantage_head(path: str, device=None):
    """Load the additive-advantage head written by scripts/train_advantage.py -> (head, c).

    Deliberately NOT `load_vocab_value_head`, which takes `hidden_size` as an argument and expects
    the file to BE a bare `.net` state_dict. The advantage checkpoint is a WRAPPER dict that carries
    its own `hidden_size`/`arch`/`rank` plus the learned scalar intercept `c` (the prompt-value
    origin, spec section 3), so it is self-describing and the two formats must not be confused --
    passing one to the other's loader fails at load time, which is how this was caught.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ck, dict) or "state_dict" not in ck or "hidden_size" not in ck:
        raise ValueError(
            f"{path} is not an advantage checkpoint (expected keys 'state_dict' and 'hidden_size'; "
            f"got {sorted(ck)[:8] if isinstance(ck, dict) else type(ck).__name__}). A bare "
            f"VocabValueHead state_dict belongs to load_vocab_value_head instead.")
    head = VocabValueHead(int(ck["hidden_size"]), arch=ck.get("arch") or "mlp",
                          rank=ck.get("rank")).to(device)
    head.net.load_state_dict(ck["state_dict"])
    head.eval()
    head.requires_grad_(False)
    return head, float(ck.get("c", 0.0))
