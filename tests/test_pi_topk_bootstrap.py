"""The precomputed-top-K bootstrap must compute the same quantity as the exact one.

E_{a~pi}[Q_bar(s,a)] = sum_a pi(a|s) sigmoid(w_a . h_q). The fast path caches pi's top-K instead
of recomputing softmax(unembed @ feats) on every batch. With K = V it is the SAME sum and must
agree to floating-point noise; with K < V the error is bounded by the dropped softmax mass,
because Q_bar is a sigmoid and therefore lies in [0,1].
"""
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from train_td_lambda import expected_state_value, expected_state_value_topk  # noqa: E402

from value_steer.train_probe import VocabFeatureCollator  # noqa: E402


def _fixture(B=3, L=7, H=8, V=32, seed=0):
    torch.manual_seed(seed)
    feats = torch.randn(B, L, H)
    vh = torch.randn(B, L, H)
    W = torch.randn(V, H)
    return feats, vh, W


def _topk_tables(feats, W, k):
    """What precompute_pi_topk.py stores: indices + probabilities renormalised over the kept set."""
    with torch.no_grad():
        full = torch.softmax(F.linear(feats, W), dim=-1)
        tv, ti = full.topk(k, dim=-1)
        kept = tv.sum(dim=-1, keepdim=True)
        return ti.long(), (tv / kept), full


def test_full_k_is_the_same_sum():
    """K = V keeps every column, so the fast path is the exact expectation rearranged."""
    feats, vh, W = _fixture()
    V = W.shape[0]
    ti, tp, _ = _topk_tables(feats, W, V)
    ref = expected_state_value(feats, vh, W, chunk=4)
    got = expected_state_value_topk(vh, W, ti, tp, chunk=4)
    assert torch.allclose(ref, got, atol=1e-5), (ref - got).abs().max()


@pytest.mark.parametrize("k", [1, 2, 4, 8, 16])
def test_truncation_error_respects_the_mass_bound(k):
    """|E_pi[Q] - E_topk[Q]| <= dropped mass, since Q_bar = sigmoid(.) is in [0,1]."""
    feats, vh, W = _fixture()
    ti, tp, full = _topk_tables(feats, W, k)
    dropped = 1.0 - full.topk(k, dim=-1).values.sum(dim=-1)          # [B, L]
    ref = expected_state_value(feats, vh, W, chunk=4)
    got = expected_state_value_topk(vh, W, ti, tp, chunk=4)
    err = (ref - got).abs()
    assert (err <= dropped + 1e-5).all(), f"k={k}: err {err.max()} vs bound {dropped.max()}"


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 64])
def test_chunking_does_not_change_the_result(chunk):
    """chunk only bounds the intermediate; like the exact path it must be a pure efficiency dial."""
    feats, vh, W = _fixture()
    ti, tp, _ = _topk_tables(feats, W, 8)
    ref = expected_state_value_topk(vh, W, ti, tp, chunk=4)
    got = expected_state_value_topk(vh, W, ti, tp, chunk=chunk)
    assert torch.equal(ref, got), f"chunk={chunk} changed the result"


def test_collator_returns_six_items_and_pads_pi():
    """One tuple shape for both paths; pi entries are None when the table is absent."""
    H, K = 4, 3
    batch = [{"features": torch.randn(2, H), "tokens": torch.zeros(2, dtype=torch.int32),
              "label": 0.0, "pi_idx": torch.zeros(2, K, dtype=torch.int32),
              "pi_p": torch.ones(2, K, dtype=torch.float16)},
             {"features": torch.randn(5, H), "tokens": torch.zeros(5, dtype=torch.int32),
              "label": 1.0, "pi_idx": torch.ones(5, K, dtype=torch.int32),
              "pi_p": torch.ones(5, K, dtype=torch.float16)}]
    feats, toks, pi_idx, pi_p, attn, labels = VocabFeatureCollator()(batch)
    assert feats.shape == (2, 5, H) and pi_idx.shape == (2, 5, K) and pi_p.shape == (2, 5, K)
    assert attn[0].tolist() == [1, 1, 0, 0, 0]
    assert pi_idx[0, 2:].abs().sum() == 0, "padded positions must be zeroed"

    plain = [{k: v for k, v in b.items() if not k.startswith("pi_")} for b in batch]
    out = VocabFeatureCollator()(plain)
    assert len(out) == 6 and out[2] is None and out[3] is None


def test_missing_table_is_an_error_not_a_fallback():
    """A requested table that is absent must fail loudly -- no silent recompute."""
    import json as _json
    import tempfile

    from value_steer.train_probe import FeatureCacheDataset
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "meta.json"), "w") as f:
            _json.dump({"H": 4, "total_rows": 2, "count": 1}, f)
        with open(os.path.join(d, "index.jsonl"), "w") as f:
            f.write(_json.dumps({"offset": 0, "length": 2, "prompt_len": 0, "label": 0.0}) + "\n")
        import numpy as np
        np.memmap(os.path.join(d, "feats.f16"), dtype=np.float16, mode="w+", shape=(2, 4)).flush()
        with pytest.raises(FileNotFoundError, match="pi_topk.json"):
            FeatureCacheDataset(d, pi_topk=True)
