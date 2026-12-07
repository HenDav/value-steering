"""A warm-started head must be trainable.

load_value_head / load_vocab_value_head return a FROZEN, eval-mode module by contract -- they
are scoring loaders. --init-from feeds one straight into the training loop, so it must undo
that. This is a regression test for a real failure: job 117507's warm_s1 cell died on its
first optimizer step with "element 0 of tensors does not require grad and does not have a
grad_fn", losing the one diagnostic arm that had not already been answered.
"""
import os
import tempfile

import torch

from value_steer.train_probe import save_probe_checkpoint
from value_steer.value_probe import DEFAULT_SPEC, ValueHead, load_value_head


def test_loader_returns_a_frozen_head_by_contract():
    """Pin the behaviour --init-from has to compensate for."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "h.bin")
        save_probe_checkpoint(p, ValueHead(16), feature_spec=DEFAULT_SPEC)
        h = load_value_head(p, 16, "cpu")
        assert not any(q.requires_grad for q in h.parameters())
        assert not h.training


def test_unfreezing_makes_backward_work():
    """The exact fix applied in train_td_lambda's --init-from branch."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "h.bin")
        save_probe_checkpoint(p, ValueHead(16), feature_spec=DEFAULT_SPEC)
        h = load_value_head(p, 16, "cpu")
        h.requires_grad_(True).train()
        assert any(q.requires_grad for q in h.parameters())
        loss = torch.sigmoid(h.logit(torch.randn(2, 5, 16))).mean()
        loss.backward()          # raised RuntimeError before the fix
        assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in h.parameters())
