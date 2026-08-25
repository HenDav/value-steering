"""stop-grad on the prompt sum is a DIFFERENT intervention from excluding prompt prefixes.

Dense prefix supervision alone does not force the generation increments to carry signal, because
V(x_t) = c + sum_prompt A + sum_{gen,s<=t} A -- the prompt sum is an additive constant inside
every generation-position target. Measured on the retrained heads: positionwise AUC rose
0.739 -> 0.848 while GENERATION-region AUC fell 0.631 -> 0.588 and prompt/gen dominance rose
16.2x -> 20.2x. These tests pin that detaching severs the path and that the two flags differ.
"""
import pytest
import torch

from value_steer.advantage import detach_prompt_sum, dense_prefix_loss, running_value


def _setup():
    a = torch.tensor([[0.1, 0.2, 0.3, 0.4]], requires_grad=True)
    is_p = torch.tensor([[1, 1, 0, 0]])
    return a, is_p


def test_values_are_unchanged_only_gradients_are():
    a, is_p = _setup()
    assert torch.equal(detach_prompt_sum(a, is_p), a.detach())


def test_gradient_reaches_generation_but_not_prompt():
    a, is_p = _setup()
    d = detach_prompt_sum(a, is_p)
    v = running_value(d, torch.tensor(0.5), torch.ones(1, 4))
    v.sum().backward()
    g = a.grad[0]
    assert g[0].item() == 0.0 and g[1].item() == 0.0, "prompt increments must receive no gradient"
    assert g[2].item() != 0.0 and g[3].item() != 0.0, "generation increments must still learn"


def test_without_stopgrad_the_prompt_absorbs_gradient():
    """The behaviour that let the prompt soak up the residual."""
    a, is_p = _setup()
    v = running_value(a, torch.tensor(0.5), torch.ones(1, 4))
    v.sum().backward()
    assert a.grad[0][0].item() != 0.0, "without stop-grad the prompt DOES receive gradient"


def test_it_differs_from_excluding_prompt_prefixes_from_the_loss():
    """--no-dense-prompt removes loss TERMS; stop-grad removes a gradient PATH. The first leaves
    the prompt sum differentiable inside every generation target, which is why it failed too."""
    a, is_p = _setup()
    labels = torch.tensor([1.0])
    valid = torch.ones(1, 4)

    v1 = running_value(a, torch.tensor(0.5), valid)
    dense_prefix_loss(v1, labels, valid, is_p, include_prompt=False).backward()
    excluded = a.grad[0][:2].abs().sum().item()

    a2 = a.detach().clone().requires_grad_(True)
    v2 = running_value(detach_prompt_sum(a2, is_p), torch.tensor(0.5), valid)
    dense_prefix_loss(v2, labels, valid, is_p, include_prompt=False).backward()
    stopgrad = a2.grad[0][:2].abs().sum().item()

    assert excluded > 0.0, "excluding prompt PREFIXES still lets gradient reach prompt increments"
    assert stopgrad == 0.0, "stop-grad must zero it"


def test_no_prompt_region_is_a_no_op():
    a = torch.tensor([[0.1, 0.2]], requires_grad=True)
    is_p = torch.zeros(1, 2, dtype=torch.long)
    assert torch.equal(detach_prompt_sum(a, is_p), a)
