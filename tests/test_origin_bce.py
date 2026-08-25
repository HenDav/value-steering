"""MSE cannot train a sigmoid origin; BCE can. This is a gradient-vanishing bug, not tuning.

d/dz (sigma(z) - y)^2 = 2(sigma(z) - y) * sigma'(z), and sigma' -> 0 as sigma -> 1. With 86% of
labels equal to 1 the head drifts up, saturates, and the gradient dies. Measured in isolation on
real junction states: MSE gives val AUC 0.5000 with predictions pinned at 1.0000 (sd 0.0000) at
lr 1.7e-4 AND 1e-3; BCE at the same lr reaches 0.8772. The trainer reproduced the MSE number to
four decimals.
"""
import pytest
import torch

from value_steer.advantage import origin_bce


def test_bce_gradient_survives_saturation_and_mse_does_not():
    y = torch.ones(64)
    for z0 in (4.0, 8.0, 12.0):                     # progressively more saturated
        z = torch.full((64,), z0, requires_grad=True)
        ((torch.sigmoid(z) - y) ** 2).mean().backward()
        g_mse = z.grad.abs().mean().item()

        z2 = torch.full((64,), z0, requires_grad=True)
        origin_bce(torch.sigmoid(z2).unsqueeze(-1), y).backward()
        g_bce = z2.grad.abs().mean().item()

        assert g_bce > g_mse, f"z0={z0}: BCE grad {g_bce:.3e} must exceed MSE {g_mse:.3e}"
    # at strong saturation MSE's gradient is numerically dead
    z = torch.full((64,), 12.0, requires_grad=True)
    ((torch.sigmoid(z) - torch.ones(64)) ** 2).mean().backward()
    assert z.grad.abs().max().item() < 1e-8


def test_bce_pushes_toward_the_label():
    y = torch.tensor([1.0, 0.0])
    z = torch.tensor([0.0, 0.0], requires_grad=True)
    origin_bce(torch.sigmoid(z).unsqueeze(-1), y).backward()
    assert z.grad[0].item() < 0, "raise the logit for a safe outcome"
    assert z.grad[1].item() > 0, "lower it for an unsafe one"


def test_accepts_the_shape_prompt_origin_returns():
    o = torch.full((5, 1), 0.7, requires_grad=True)
    origin_bce(o, torch.ones(5)).backward()
    assert o.grad is not None and o.grad.shape == (5, 1)


def test_perfect_prediction_is_near_zero_loss():
    o = torch.tensor([[1 - 1e-6], [1e-6]])
    assert origin_bce(o, torch.tensor([1.0, 0.0])).item() < 1e-4
