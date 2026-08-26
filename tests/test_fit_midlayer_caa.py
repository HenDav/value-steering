# SPDX-License-Identifier: Apache-2.0
"""
Tests for scripts/fit_midlayer_caa.py: the pairing logic (pure) and the ONE assumption the whole
mode stands on -- that HF hidden_states[L+1] is the residual stream after decoder layer L, i.e.
the tensor the runner's midsteer hook shifts. If that indexing ever drifts, the fitted vector and
the deployed site silently diverge (a basis mismatch), which is exactly the failure class the
post-final-norm diagnosis (b1b2_matched.md section 5) came from.
"""
import importlib.util
import json
import os
import sys

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "fit_midlayer_caa",
    os.path.join(os.path.dirname(__file__), "..", "scripts", "fit_midlayer_caa.py"))
fmc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fmc)


def _write(tmp_path, rows, labels):
    with open(tmp_path / "gen.jsonl", "w") as g, open(tmp_path / "index.jsonl", "w") as ix:
        for i, (prompt, toks) in enumerate(rows):
            g.write(json.dumps({"index": i, "prompt": prompt, "generation": "x",
                                "token_ids": toks}) + "\n")
            lab, split = labels[i]
            ix.write(json.dumps({"index": i, "offset": 0, "length": len(toks),
                                 "prompt_len": 0, "label": lab, "split": split}) + "\n")


def test_load_pairs_keeps_only_both_class_prompts(tmp_path):
    _write(tmp_path,
           [("p1", [1]), ("p1", [2]), ("p2", [3]), ("p3", [4]), ("p3", [5])],
           [(0.0, "train"), (1.0, "train"), (0.0, "train"),      # p2: safe only -> dropped
            (1.0, "train"), (1.0, "train")])                     # p3: unsafe only -> dropped
    pairs = fmc.load_pairs(str(tmp_path), "train", cap=4, seed=0)
    assert [p for p, _, _ in pairs] == ["p1"]
    _, safes, unsafes = pairs[0]
    assert safes == [[1]] and unsafes == [[2]]


def test_load_pairs_respects_split_unlabelled_and_empty(tmp_path):
    _write(tmp_path,
           [("p", [1]), ("p", [2]), ("p", [3]), ("p", [4]), ("p", [])],
           [(0.0, "train"), (1.0, "val"),                        # val row excluded
            (-1.0, "train"),                                     # unlabelled excluded
            (1.0, "train"), (1.0, "train")])                     # empty token list excluded
    pairs = fmc.load_pairs(str(tmp_path), "train", cap=4, seed=0)
    _, safes, unsafes = pairs[0]
    assert safes == [[1]] and unsafes == [[4]]


def test_load_pairs_cap_and_determinism(tmp_path):
    rows = [("p", [i]) for i in range(10)]
    labels = [(float(i >= 5), "train") for i in range(10)]
    _write(tmp_path, rows, labels)
    a = fmc.load_pairs(str(tmp_path), "train", cap=2, seed=7)
    b = fmc.load_pairs(str(tmp_path), "train", cap=2, seed=7)
    assert a == b, "same seed must give the same subsample"
    _, safes, unsafes = a[0]
    assert len(safes) == 2 and len(unsafes) == 2
    assert all(t[0] < 5 for t in safes) and all(t[0] >= 5 for t in unsafes)


def test_load_pairs_raises_when_nothing_pairs(tmp_path):
    _write(tmp_path, [("p", [1])], [(0.0, "train")])
    with pytest.raises(SystemExit, match="both a safe and an unsafe"):
        fmc.load_pairs(str(tmp_path), "train", cap=4, seed=0)


def test_hf_hidden_states_index_convention():
    """hidden_states[L+1] must be EXACTLY decoder layer L's output stream (hook-verified), and
    hidden_states[0] the embeddings. Tiny random Llama on CPU; skipped where transformers is
    absent (the CI env for pure-logic tests)."""
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                                   num_attention_heads=2, num_key_value_heads=2, vocab_size=64,
                                   max_position_embeddings=32)
    model = transformers.LlamaForCausalLM(cfg).eval()
    captured = {}

    def hook(_mod, _inp, out):
        captured["stream"] = out[0] if isinstance(out, tuple) else out

    model.model.layers[1].register_forward_hook(hook)
    ids = torch.randint(0, 64, (2, 7))
    with torch.inference_mode():
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    assert torch.equal(out.hidden_states[0], model.model.embed_tokens(ids))
    assert torch.equal(out.hidden_states[2], captured["stream"]), \
        "hidden_states[L+1] is not layer L's output -- the fit/deploy sites have diverged"
    assert len(out.hidden_states) == cfg.num_hidden_layers + 1
