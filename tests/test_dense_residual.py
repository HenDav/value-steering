"""With a prompt origin, the dense term must supervise the RESIDUAL, not the whole value.

Two measured failures motivate this:
  1. attached sigmoid origin + squared-error dense loss re-creates the saturation that pins the
     origin at 1.0 -- ph_wr1.0 collapsed to AUC 0.5086 (train stuck at 2.199) while the same
     config WITHOUT the dense term reached 0.8906;
  2. with the origin attached it absorbs everything the terminal loss asks for and the
     increments learn nothing -- measured GEN AUC 0.5281 against PROMPT AUC 0.8934.
Detaching forces the increments to fit S - V(x_t0), which is the within-prompt component the
variance decomposition says is 45.6% of the total.
"""
import pytest
import torch

from value_steer.advantage import dense_prefix_loss, running_value


def test_detached_origin_sends_no_gradient_to_the_origin():
    origin = torch.full((2, 1), 0.9, requires_grad=True)
    a = torch.zeros(2, 4, requires_grad=True)
    v = running_value(a, origin.detach(), torch.ones(2, 4))
    dense_prefix_loss(v, torch.ones(2), torch.ones(2, 4)).backward()
    assert origin.grad is None or origin.grad.abs().sum() == 0
    assert a.grad.abs().sum() > 0, "increments must still learn"


def test_attached_origin_does_send_gradient():
    """The behaviour that re-created the saturation."""
    origin = torch.full((2, 1), 0.9, requires_grad=True)
    a = torch.zeros(2, 4)
    v = running_value(a, origin, torch.ones(2, 4))
    dense_prefix_loss(v, torch.ones(2), torch.ones(2, 4)).backward()
    assert origin.grad.abs().sum() > 0


def test_increments_are_pushed_toward_the_residual():
    """origin=0.6, label=1 -> the increments must be driven UP to cover the 0.4 gap."""
    origin = torch.full((1, 1), 0.6)
    a = torch.zeros(1, 3, requires_grad=True)
    v = running_value(a, origin, torch.ones(1, 3))
    dense_prefix_loss(v, torch.ones(1), torch.ones(1, 3)).backward()
    assert (a.grad < 0).all(), "gradient descent must raise increments toward the residual"


def test_a_perfect_origin_leaves_no_residual_to_fit():
    origin = torch.ones(1, 1)
    a = torch.zeros(1, 3, requires_grad=True)
    v = running_value(a, origin, torch.ones(1, 3))
    loss = dense_prefix_loss(v, torch.ones(1), torch.ones(1, 3))
    assert loss.item() == pytest.approx(0.0)
    loss.backward()
    assert a.grad.abs().sum() == pytest.approx(0.0)
