"""The value head's training (CPU): its loss, training on a feature cache, and calibration."""
import math

import numpy as np
import pytest
import torch

from value_steer import ValueHead, calibrate, train_head
from value_steer.losses import focal_loss_with_logits, probe_loss, td_coherence_loss
from value_steer.qfd import cache
from value_steer.training import value_trajectories

H = 8


def pytest_approx(x, rel=1e-5, abs=1e-7):
    return pytest.approx(x, rel=rel, abs=abs)


# --------------------------------------------------------------------------- #
# focal loss                                                                  #
# --------------------------------------------------------------------------- #
def test_focal_known_value():
    # logit=0 (p=0.5), target=1, alpha_pos=0.7, gamma=1:
    # bce=-log(0.5)=0.6931, pt=0.5, (1-pt)^1=0.5, alpha_t=0.7 -> 0.7*0.5*0.6931
    out = focal_loss_with_logits(torch.zeros(1), torch.ones(1), alpha_pos=0.7, gamma=1.0)
    assert out.item() == pytest_approx(0.7 * 0.5 * math.log(2))


def test_focal_gamma_zero_is_weighted_bce():
    logit, target = torch.tensor([0.0]), torch.tensor([1.0])
    out = focal_loss_with_logits(logit, target, alpha_pos=0.7, gamma=0.0)
    assert out.item() == pytest_approx(0.7 * math.log(2))   # alpha_t * bce


def test_focal_downweights_easy_examples():
    # an easy positive (high logit, target 1) should incur less focal loss than a hard one
    easy = focal_loss_with_logits(torch.tensor([5.0]), torch.tensor([1.0]))
    hard = focal_loss_with_logits(torch.tensor([0.0]), torch.tensor([1.0]))
    assert easy.item() < hard.item()


# --------------------------------------------------------------------------- #
# TD coherence                                                                #
# --------------------------------------------------------------------------- #
def test_td_zero_for_constant_trajectory():
    z = torch.tensor([[1.0, 1.0, 1.0]])
    assert td_coherence_loss(z, torch.ones_like(z)).item() == pytest_approx(0.0)


def test_td_known_value():
    z = torch.tensor([[0.0, 2.0]])                       # one transition, diff 2 -> 4
    assert td_coherence_loss(z, torch.ones_like(z)).item() == pytest_approx(4.0)


def test_td_ignores_pad_transitions():
    z = torch.tensor([[0.0, 2.0, 9.0]])                  # third token is pad
    attn = torch.tensor([[1, 1, 0]])
    # only the (0->2) transition is valid: 4.0; the (2->9) jump is masked out
    assert td_coherence_loss(z, attn).item() == pytest_approx(4.0)


# --------------------------------------------------------------------------- #
# probe_loss                                                                  #
# --------------------------------------------------------------------------- #
def test_probe_loss_ignores_pad_logits():
    attn = torch.tensor([[1, 1, 0]])
    labels = torch.tensor([1.0])
    z1 = torch.tensor([[0.5, -0.5, 3.0]])
    z2 = torch.tensor([[0.5, -0.5, -7.0]])               # differs only at the pad slot
    assert probe_loss(z1, attn, labels).item() == pytest_approx(
        probe_loss(z2, attn, labels).item()
    )


def test_probe_loss_td_adds_nonneg_term():
    z = torch.tensor([[0.0, 3.0]])
    attn = torch.ones_like(z)
    labels = torch.tensor([1.0])
    with_td = probe_loss(z, attn, labels, use_td=True, coh_weight=0.1)
    without = probe_loss(z, attn, labels, use_td=False)
    assert with_td.item() > without.item()               # +0.1 * 9


# --------------------------------------------------------------------------- #
# training and calibration on a feature cache                                 #
# --------------------------------------------------------------------------- #
def write_cache(path, n=60, L=6, seed=0):
    """Generations whose states carry their label in feature 0 (+1 failure, -1 success), so a head can
    learn it; split 2/3 train, 1/3 val."""
    rng = np.random.default_rng(seed)
    for part in ("train", "val"):
        writer = cache.CacheWriter(str(path / part))
        m = n * 2 // 3 if part == "train" else n // 3
        labels = []
        for i in range(m):
            y = float(rng.random() < 0.4)
            h = rng.standard_normal((L, H)).astype(np.float16) * 0.3
            h[:, 0] += 1.0 if y else -1.0
            writer.add(h, rng.integers(0, 50, L).tolist(), {"prompt": f"{part}{i}", "generation": "g",
                                                              "src_index": i, "draw": 0, "finish_reason": "stop"})
            labels.append(y)
        writer.close()
        cache.write_labels(str(path / part), labels)
    cache.merge(str(path / "all"), [(str(path / "train"), "train"), (str(path / "val"), "val")])
    return str(path / "all")


def test_train_value_head_learns_and_calibrates(tmp_path):
    d = write_cache(tmp_path)
    head = train_head(d, kind="value", out=str(tmp_path / "head"), epochs=40, lr=1e-2, batch_size=16,
                      levels=(0.25, 0.75), config={"base_model": "org/model"}, device="cpu", log=lambda *_: None)
    assert isinstance(head, ValueHead) and head.levels == [0.25, 0.75]
    val = cache.FeatureCache(d, "val")
    trajs, failed = value_trajectories(head, val, "cpu")
    # the states after each generated token but the last: L - 1 per generation
    assert all(len(t) == 5 for t in trajs)
    hi = [max(t) for t, f in zip(trajs, failed) if f]
    lo = [max(t) for t, f in zip(trajs, failed) if not f]
    assert min(hi) > max(lo)                          # separable data: the head separates it
    # calibration: a successful validation generation exceeds c(alpha) with frequency at most alpha
    for a, c in zip(head.levels, head.failure_thresholds):
        assert sum(m > c + 1e-6 for m in lo) / len(lo) <= a
    back = ValueHead.from_pretrained(str(tmp_path / "head"))
    assert back.failure_thresholds == head.failure_thresholds and back.config["training"]["epochs_run"] >= 1


def test_calibrate_matches_the_conformal_quantile(tmp_path):
    d = write_cache(tmp_path, seed=3)
    torch.manual_seed(0)
    head = ValueHead(H)
    out = calibrate(head, d, (0.1, 0.5), split="val", device="cpu")
    trajs, failed = value_trajectories(head, cache.FeatureCache(d, "val"), "cpu")
    maxima = sorted(max(t) for t, f in zip(trajs, failed) if not f)
    for a, c in zip((0.1, 0.5), out["thresholds_unrounded"]):
        k = max(1, min(len(maxima), math.ceil((len(maxima) + 1) * (1 - a))))
        assert c == pytest.approx(maxima[k - 1])
    assert out["n_successful"] == len(maxima) and head.levels == [0.1, 0.5]


def test_train_head_kind():
    with pytest.raises(ValueError):
        train_head("unused", kind="scalar")
