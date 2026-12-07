# SPDX-License-Identifier: Apache-2.0
"""The value head's training objective (value-filtered decoding): per-token focal (or binary cross-entropy)
loss of every state's logit against the generation's failure label, plus a temporal-difference coherence term
that penalises large jumps of the logit between adjacent states. Pure torch, CPU-testable."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha_pos: float = 0.7,
    gamma: float = 1.0,
    reduction: str = "none",
) -> torch.Tensor:
    """Binary focal loss (Lin et al.) for soft targets in [0, 1]. Same shape in/out
    (reduction='none'). Matches training.py:focal_loss_with_logits."""
    targets = targets.to(dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha_pos * targets + (1 - alpha_pos) * (1 - targets)
    loss = alpha_t * (1 - pt).pow(gamma) * bce
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


def td_coherence_loss(token_logits: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean squared difference of the value logit between adjacent valid tokens:
    mean over transitions of (z_{t+1} - z_t)^2. Encourages a smooth value trajectory."""
    z_prev = token_logits[:, :-1]
    z_next = token_logits[:, 1:]
    trans_mask = attention_mask[:, :-1].float() * attention_mask[:, 1:].float()
    return ((z_next - z_prev) ** 2 * trans_mask).sum() / trans_mask.sum().clamp_min(1.0)


def probe_loss(
    token_logits: torch.Tensor,      # [B, L]
    attention_mask: torch.Tensor,    # [B, L]
    labels: torch.Tensor,            # [B] in [0, 1]
    *,
    loss_name: str = "focal",
    use_td: bool = True,
    coh_weight: float = 0.1,
    alpha_pos: float = 0.7,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Per-token loss against the sequence label (broadcast to every token),
    masked-mean over real tokens then mean over the batch, plus coh_weight * TD term.
    Matches the scalar-head loss in training.py's loop."""
    B, L = token_logits.shape
    targets = labels.view(B, 1).expand(B, L).to(token_logits.dtype)
    mask = attention_mask.float()
    if loss_name == "focal":
        per_token = focal_loss_with_logits(token_logits, targets, alpha_pos, gamma)
    elif loss_name == "bce":
        per_token = F.binary_cross_entropy_with_logits(token_logits, targets, reduction="none")
    else:
        raise ValueError(f"unknown loss_name: {loss_name}")
    per_token = per_token * mask
    token_loss = (per_token.sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)).mean()
    if use_td:
        return token_loss + coh_weight * td_coherence_loss(token_logits, attention_mask)
    return token_loss
