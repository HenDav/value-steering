"""At lambda=1 the bootstrap has coefficient zero, so it must not be computed.

G_t = gamma[(1-lam)*boot_t + lam*G_{t+1}] -- at lam=1 the boot term vanishes identically. It was
being computed and discarded anyway, and it is the expensive half of a Q step: the per-vocab
expectation is 48.3 of 82.4 ms (59%). These tests pin that the loss genuinely ignores boot at
lam=1, so skipping it cannot change any result.
"""
import pytest
import torch

from value_steer.train_probe import td_lambda_loss


def _fix(T=5, B=2):
    torch.manual_seed(0)
    pred = torch.randn(B, T, requires_grad=True)
    trans = torch.ones(B, T)
    labels = torch.tensor([1.0, 0.0])[:B]
    return pred, trans, labels


@pytest.mark.parametrize("loss_name", ["bce", "focal"])
def test_lambda_one_loss_is_independent_of_the_bootstrap(loss_name):
    pred, trans, labels = _fix()
    a = td_lambda_loss(pred, torch.zeros(2, 5), labels, trans, lam=1.0,
                          gamma=1.0, loss_name=loss_name, coh_weight=0.0)
    b = td_lambda_loss(pred, torch.rand(2, 5), labels, trans, lam=1.0,
                          gamma=1.0, loss_name=loss_name, coh_weight=0.0)
    c = td_lambda_loss(pred, torch.full((2, 5), 999.0), labels, trans, lam=1.0,
                          gamma=1.0, loss_name=loss_name, coh_weight=0.0)
    assert a.item() == pytest.approx(b.item()), "lam=1 must ignore boot"
    assert a.item() == pytest.approx(c.item()), "even an absurd boot must not matter"


def test_lambda_below_one_does_depend_on_it():
    """The guard is specific to lam=1; anything less must still use the bootstrap."""
    pred, trans, labels = _fix()
    a = td_lambda_loss(pred, torch.zeros(2, 5), labels, trans, lam=0.5,
                          gamma=1.0, loss_name="bce", coh_weight=0.0)
    b = td_lambda_loss(pred, torch.full((2, 5), 0.9), labels, trans, lam=0.5,
                          gamma=1.0, loss_name="bce", coh_weight=0.0)
    assert a.item() != pytest.approx(b.item())


def test_gradient_is_unaffected_at_lambda_one():
    pred, trans, labels = _fix()
    td_lambda_loss(pred, torch.zeros(2, 5), labels, trans, lam=1.0, gamma=1.0,
                   loss_name="bce", coh_weight=0.0).backward()
    g0 = pred.grad.clone(); pred.grad = None
    td_lambda_loss(pred, torch.rand(2, 5), labels, trans, lam=1.0, gamma=1.0,
                   loss_name="bce", coh_weight=0.0).backward()
    assert torch.allclose(g0, pred.grad)
