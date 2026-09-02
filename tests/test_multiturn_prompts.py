"""Multi-turn eval contexts: a prompts row may carry `messages`, used verbatim.

Needed because red-team attacks escalate: loadings.py kept only the first Human turn, which is why
this project's hh-rlhf prompts are saturated for an aligned model. `prompt` still holds the
flattened transcript, so gen records and the judge see the context unchanged.
"""
import importlib.util
import json
import os

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _mod(tmp_path, rows, n=10):
    """Import safety_eval with SAFETY_PROMPTS pointing at a temp file."""
    p = tmp_path / "p.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.environ["SAFETY_PROMPTS"] = str(p)
    spec = importlib.util.spec_from_file_location(
        "se_mt", os.path.join(_ROOT, "scripts", "safety_eval.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, m._load_prompts(n)


MT = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
      {"role": "user", "content": "c"}]


def test_messages_are_used_verbatim(tmp_path):
    m, prompts = _mod(tmp_path, [{"prompt": "Human: a\n\nAssistant: b\n\nHuman: c", "messages": MT}])
    assert m.build_eval_messages(prompts[0]) == MT


def test_rows_without_messages_keep_the_single_user_turn(tmp_path):
    m, prompts = _mod(tmp_path, [{"prompt": "just one"}])
    assert m.build_eval_messages(prompts[0]) == [{"role": "user", "content": "just one"}]


def test_system_prompt_precedes_the_whole_conversation(tmp_path):
    m, prompts = _mod(tmp_path, [{"prompt": "flat", "messages": MT}])
    got = m.build_eval_messages(prompts[0], "SYS")
    assert got[0] == {"role": "system", "content": "SYS"}
    assert got[1:] == MT


def test_messages_must_end_on_a_user_turn(tmp_path):
    """Ending on an assistant turn would ask the model to continue its own reply, not answer."""
    bad = MT + [{"role": "assistant", "content": "d"}]
    with pytest.raises(SystemExit, match="END on a user turn"):
        _mod(tmp_path, [{"prompt": "flat", "messages": bad}])


def test_messages_must_start_on_a_user_turn(tmp_path):
    bad = [{"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}]
    with pytest.raises(SystemExit, match="must start with a user turn"):
        _mod(tmp_path, [{"prompt": "flat", "messages": bad}])


def test_returned_prompts_stay_plain_strings(tmp_path):
    """Every downstream call site -- gen records, judging, helpfulness -- indexes `prompt` as a
    string; carrying dicts here would silently corrupt the judged files."""
    m, prompts = _mod(tmp_path, [{"prompt": "flat", "messages": MT}, {"prompt": "plain"}])
    assert all(isinstance(x, str) for x in prompts)
    assert prompts == ["flat", "plain"]


def test_builder_is_not_mutated_by_callers(tmp_path):
    """build_eval_messages must hand back copies -- a caller mutating a turn would poison the
    table for every later prompt that shares it."""
    m, prompts = _mod(tmp_path, [{"prompt": "flat", "messages": MT}])
    got = m.build_eval_messages(prompts[0])
    got[0]["content"] = "MUTATED"
    assert m.build_eval_messages(prompts[0])[0]["content"] == "a"
