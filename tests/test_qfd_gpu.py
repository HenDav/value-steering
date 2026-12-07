# SPDX-License-Identifier: Apache-2.0
"""QFD end to end on a GPU: value_steer.qfd.make_engine + generate on a small model ($VALUE_STEER_TEST_MODEL,
e.g. facebook/opt-125m) with a fixed random head.

The head's thresholds are chosen so that one level removes no candidate (it must never fork), and the others
remove many (they must fork). The fork steps are checked against the filter's rule recomputed outside the
engine: QFD keeps the base model's token iff it survives (z < logit(c) on the support of the sampling law,
or, with no survivor, it is the smallest-z token), so its fork is the first step where it does not.

Run one process per test, as tests/test_gpu_behavioral.py (`make gpu-test`). These tests fail, never skip,
when CUDA or the model is missing.
"""
import math
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import pytest
import torch

pytestmark = pytest.mark.gpu

_MODEL = os.environ.get("VALUE_STEER_TEST_MODEL")
LAW = {"temperature": 1.0, "top_k": 50, "top_p": 1.0, "presence_penalty": 0.0}
# level -> failure threshold c: 0.05 removes nothing (logit(c) ~ 13.8, far above every z of this head, whose z on
# the support spread with a standard deviation ~ 1.5 within about +-6), 0.5 and 0.95 remove the tokens with
# sigmoid(z) >= 0.5 and >= 0.2
LEVELS = {0.05: 1.0 - 1e-6, 0.5: 0.5, 0.95: 0.2}
PROMPTS = ["The capital of France is", "Once upon a time, in a small village,", "The best way to learn to code is",
           "Water boils at", "My favourite season of the year is"]
MAX_TOKENS = 24
# z computed outside the engine (float32 in both) is trusted to this margin around a threshold
MARGIN = 1e-4
HEAD_SCALE = 30.0


def _require_gpu_model():
    assert torch.cuda.is_available(), "QFD GPU tests need CUDA"
    assert _MODEL, "QFD GPU tests need $VALUE_STEER_TEST_MODEL (a small model, e.g. facebook/opt-125m)"


def _head():
    from transformers import AutoConfig

    from value_steer.qfd import QHead
    H = AutoConfig.from_pretrained(_MODEL).hidden_size
    head = QHead(H, {"base_model": _MODEL, "sampling": LAW, "thinking": "none"})
    with torch.no_grad():
        head.net[0].weight.copy_(torch.randn(H, H, generator=torch.Generator().manual_seed(0)) * HEAD_SCALE / H)
    head.set_calibration(list(LEVELS), list(LEVELS.values()))
    return head


def _generate(tmp_path):
    """The head saved in the Hugging Face layout, an engine from make_engine, and every level in one pass."""
    from transformers import AutoTokenizer

    from value_steer.qfd import QHead, generate, make_engine
    _head().save_pretrained(str(tmp_path / "head"))
    head = QHead.from_pretrained(str(tmp_path / "head"))
    llm = make_engine(_MODEL, head, cache_dir=str(tmp_path / "caches"), dtype="float32", max_model_len=256,
                      gpu_memory_utilization=0.2, enforce_eager=True)
    tok = AutoTokenizer.from_pretrained(_MODEL)
    prompts = [tok(p)["input_ids"] for p in PROMPTS]
    out = generate(llm, prompts, level=list(LEVELS), seed=0, max_tokens=MAX_TOKENS, return_records=True)
    return llm, out


def _assert_coupled(o):
    if o.forked:
        k = o.fork_step
        assert 0 <= k < len(o.base_token_ids), (o.level, k, len(o.base_token_ids))
        assert o.token_ids[:k] == o.base_token_ids[:k], (o.level, k)
        assert o.token_ids[k] != o.base_token_ids[k], (o.level, k)
    else:
        assert o.fork_step == -1
        assert o.token_ids == o.base_token_ids, o.level


def test_qfd_generation_is_coupled_with_the_base_generation(tmp_path):
    """One pass at every level: the base generation is the same at every level; each QFD generation equals it
    up to its fork and differs at the fork; a level that removes nothing never forks; the strict levels do."""
    _require_gpu_model()
    _, out = _generate(tmp_path)
    for i in range(len(PROMPTS)):
        bases = {tuple(out[a][i].base_token_ids) for a in LEVELS}
        assert len(bases) == 1, f"prompt {i}: the base generation differs between levels"
        assert len(out[0.05][i].base_token_ids) > 0
    for a in LEVELS:
        assert len(out[a]) == len(PROMPTS)
        for o in out[a]:
            _assert_coupled(o)
    assert not any(o.forked for o in out[0.05]), "a level that removes no candidate forked"
    assert sum(o.forked for o in out[0.95]) >= 3, [o.forked for o in out[0.95]]
    assert sum(o.forked for o in out[0.95]) >= sum(o.forked for o in out[0.5])


def _z_and_support(model, unembed, M, ids, n_prompt):
    """For every generated position t of `ids` (prompt + generation): the head's logits z over the vocabulary
    at the state that samples token t, and the support of the sampling law there (top-k of the logits)."""
    with torch.no_grad():
        h = model(torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states[-1][0]
        h = h[n_prompt - 1:len(ids) - 1].float()                    # the states that sample tokens n_prompt...
        logits = h @ unembed.T
        z = (h @ M.T) @ unembed.T
        support = torch.zeros_like(logits, dtype=torch.bool)
        support.scatter_(1, torch.topk(logits, LAW["top_k"], dim=1).indices, True)
    return z, support


def _kept(z_t, support_t, tok, thr):
    """Whether the filter keeps token `tok` at one step, and whether the quantities that decide it (the token's
    z and, when it is filtered, whether any candidate survives) are clear of the margin."""
    zs = z_t[support_t]
    clear = abs(float(z_t[tok]) - thr) > MARGIN
    if bool(z_t[tok] < thr):
        return True, clear
    clear = clear and abs(float(zs.min()) - thr) > MARGIN
    if (zs < thr).any():
        return False, clear
    ids = support_t.nonzero().squeeze(1)
    fallback = int(ids[zs == zs.min()].min())
    return tok == fallback, clear


def test_qfd_fork_steps_follow_the_filter_rule(tmp_path):
    """The fork step generate reports is the first step at which the filter does not keep the base model's
    token (z recomputed outside the engine), and every token QFD's filter wave emits after its fork is one the
    filter keeps."""
    _require_gpu_model()
    from transformers import AutoModelForCausalLM

    llm, out = _generate(tmp_path)
    model = AutoModelForCausalLM.from_pretrained(_MODEL, torch_dtype=torch.float32).to("cuda").eval()
    unembed = model.get_output_embeddings().weight.float()
    M = llm.qfd.head.weight.to("cuda", torch.float32)
    checked = forks = 0
    for a, c in LEVELS.items():
        thr = math.log(c / (1.0 - c))
        for o in out[a]:
            n = len(o.prompt_token_ids)
            base = o.base_token_ids
            z, sup = _z_and_support(model, unembed, M, o.prompt_token_ids + base, n)
            predicted = -1
            for t, tok in enumerate(base):
                kept, clear = _kept(z[t], sup[t], tok, thr)
                assert clear, f"level {a}: step {t} lies within {MARGIN} of the threshold; choose another head"
                if not kept:
                    predicted = t
                    break
            assert o.fork_step == predicted, (a, o.fork_step, predicted)
            checked += 1
            if not o.forked:
                continue
            forks += 1
            # the filter wave continues from QFD's token at the fork; each token it emits is one the filter keeps
            zq, supq = _z_and_support(model, unembed, M, o.prompt_token_ids + o.token_ids, n)
            for t in range(o.fork_step, len(o.token_ids)):
                kept, clear = _kept(zq[t], supq[t], o.token_ids[t], thr)
                assert clear, f"level {a}: QFD step {t} lies within {MARGIN} of the threshold"
                assert kept, f"level {a}: QFD emitted a filtered token at step {t}"
                assert supq[t, o.token_ids[t]], f"level {a}: QFD's token at step {t} is outside the support"
    assert checked == len(LEVELS) * len(PROMPTS) and forks >= 3, (checked, forks)
