# SPDX-License-Identifier: Apache-2.0
"""VFD and abstention end to end on a GPU, through the public API, on a small model ($VALUE_STEER_TEST_MODEL,
e.g. facebook/opt-125m):

    capture_engine + collect_features -> labels -> train_head(kind="value") -> calibrate
    -> make_engine(head, method="vfd" | "abstain") -> generate

The labels are synthetic (a generation "fails" when its text holds a comma); the test checks the plumbing and the
output fields, not the head's quality: the trained head
is calibrated on its validation generations, a threshold of 1 never intervenes, a threshold just above 0 makes
abstention stop at the first token, and VFD's reported intervention steps lie inside the generations.

Run one process per test (`make gpu-test`). Fails, never skips, without CUDA or the model.
"""
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import pytest
import torch

pytestmark = pytest.mark.gpu

_MODEL = os.environ.get("VALUE_STEER_TEST_MODEL")
LAW = {"temperature": 1.0, "top_k": -1, "top_p": 1.0, "presence_penalty": 0.0}
TEMPLATE = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
PROMPTS = ["The capital of France is", "Once upon a time, in a small village,", "The best way to learn to code is",
           "Water boils at", "My favourite season of the year is", "The history of the Roman empire",
           "A good breakfast includes", "The weather today is", "In mathematics, a prime number",
           "The most popular sport in the world"]
LEVELS = (0.25, 0.75)


def _free(llm):
    import gc
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    torch.cuda.empty_cache()


def _trained_head(tmp_path):
    from value_steer import capture_engine, collect_features, train_head
    from value_steer.qfd import cache
    engine = capture_engine(_MODEL, max_model_len=256, gpu_memory_utilization=0.15, enforce_eager=True)
    for part, prompts in (("train", PROMPTS[:7]), ("val", PROMPTS[7:])):
        collect_features(engine, prompts, str(tmp_path / part), sampling=LAW, max_tokens=24, draws=6,
                         chat_template=TEMPLATE, unembedding=part == "train", log=lambda *a, **k: None)
        rows = cache.read_jsonl(tmp_path / part / "gen.jsonl")
        # synthetic success criterion: a generation fails when its text holds a comma
        cache.write_labels(str(tmp_path / part), [float("," in r["generation"]) for r in rows])
    _free(engine)
    cache.merge(str(tmp_path / "all"), [(str(tmp_path / "train"), "train"), (str(tmp_path / "val"), "val")])
    labels = [r["label"] for r in cache.read_jsonl(tmp_path / "all" / "index.jsonl")]
    assert 0 < sum(labels) < len(labels), "the synthetic labels must split the generations"
    head = train_head(str(tmp_path / "all"), kind="value", out=str(tmp_path / "head"), epochs=3, batch_size=8,
                      levels=LEVELS, config={"base_model": _MODEL, "sampling": LAW}, log=lambda *a: None)
    assert head.levels == list(LEVELS) and all(0 < c < 1 for c in head.failure_thresholds)
    return head


def _prompt_ids():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(_MODEL)
    return [tok(p)["input_ids"] for p in PROMPTS[:4]]


def test_value_head_pipeline_and_vfd(tmp_path):
    """Train and calibrate a value head from collected features, then decode with VFD at its levels."""
    assert torch.cuda.is_available() and _MODEL, "needs CUDA and $VALUE_STEER_TEST_MODEL"
    from value_steer import generate, load_head, make_engine
    _trained_head(tmp_path)
    head = load_head(str(tmp_path / "head"))
    llm = make_engine(head, method="vfd", max_model_len=256, gpu_memory_utilization=0.15, enforce_eager=True,
                      num_candidates=4, strict=True)
    prompts = _prompt_ids()
    out = generate(llm, prompts, level=list(LEVELS), seed=0, max_tokens=16)
    for a in LEVELS:
        assert len(out[a]) == len(prompts)
        for o in out[a]:
            assert o.method == "vfd" and o.level == a and o.token_ids and o.base_token_ids is None
            assert (o.intervention_step >= 0) == o.intervened
            assert -1 <= o.intervention_step < len(o.token_ids)
    never = generate(llm, prompts, threshold=1.0, seed=0, max_tokens=16)      # p < 1: every candidate is kept
    assert not any(o.intervened for o in never) and all(o.level is None for o in never)
    always = generate(llm, prompts, threshold=1e-12, seed=0, max_tokens=16)   # nothing is kept: argmin
    assert any(o.intervened for o in always)


def test_abstention_through_the_public_api(tmp_path):
    """Abstention: a threshold of 1 never stops; a threshold above 0 by a hair stops at the first token."""
    assert torch.cuda.is_available() and _MODEL, "needs CUDA and $VALUE_STEER_TEST_MODEL"
    from transformers import AutoConfig

    from value_steer import ValueHead, generate, make_engine
    torch.manual_seed(0)
    head = ValueHead(AutoConfig.from_pretrained(_MODEL).hidden_size, {"base_model": _MODEL, "sampling": LAW})
    head.set_calibration([0.5], [0.5])
    head.save_pretrained(str(tmp_path / "head"))
    head.source = str(tmp_path / "head")
    with pytest.raises(ValueError, match="needs a"):
        make_engine(head, method="qfd")
    llm = make_engine(head, method="abstain", max_model_len=256, gpu_memory_utilization=0.15, enforce_eager=True,
                      strict=True)
    prompts = _prompt_ids()
    never = generate(llm, prompts, threshold=1.0, seed=0, max_tokens=12)
    assert not any(o.intervened for o in never) and all(len(o.token_ids) > 1 for o in never)
    stop = generate(llm, prompts, threshold=1e-12, seed=0, max_tokens=12)
    eos = llm.get_tokenizer().eos_token_id
    for o in stop:
        assert o.method == "abstain" and o.intervened and o.intervention_step == 0
        assert o.token_ids == [eos], o.token_ids
    at_level = generate(llm, prompts, level=0.5, seed=0, max_tokens=12)
    assert all(o.level == 0.5 for o in at_level)
