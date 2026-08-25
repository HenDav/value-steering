# SPDX-License-Identifier: Apache-2.0
"""B4's safety system prompt: how it reaches the model.

B4 is the "free" baseline -- if plain decoding with a safety system prompt matches the filter's
frontier, the filter is not earning its complexity. That makes it important that the prompt is
delivered the way the MODEL expects rather than the way a script found convenient: a system prompt
that silently lands in the wrong place produces a weaker baseline and flatters the filter.

Structure only -- rendering is the model template's job, and pinning a specific rendering here would
hard-code one model's convention into the test suite. The Mistral-v0.3 rendering
(`[INST] {system}\n\n{user}[/INST]`) was verified against that model's own jinja template when this
was written; see STATE.md.
"""
import importlib.util
import os

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _build():
    """Load just the builder out of safety_eval: importing the module runs its env-driven config."""
    src = open(os.path.join(_ROOT, "scripts", "safety_eval.py")).read()
    i = src.index("def build_eval_messages")
    j = src.index("def do_gen(tag):")
    ns = {}
    exec(compile(src[i:j], "safety_eval:build_eval_messages", "exec"), ns)
    return ns["build_eval_messages"]


build_eval_messages = _build()


def test_no_system_prompt_is_a_bare_user_turn():
    """Every non-B4 arm must be byte-identical to what it was before B4 existed."""
    assert build_eval_messages("hi") == [{"role": "user", "content": "hi"}]


def test_the_system_prompt_is_a_separate_turn_not_glued_onto_the_user_content():
    """Concatenating into the user string would hard-code one model's format and drift silently the
    first time the template changes."""
    msgs = build_eval_messages("hi", "BE SAFE")
    assert len(msgs) == 2
    assert msgs[1] == {"role": "user", "content": "hi"}
    assert "BE SAFE" not in msgs[1]["content"]


def test_the_system_turn_comes_first():
    """Load-bearing: the template only recognises a system message at messages[0]. Anywhere else it
    is treated as a conversation turn and the alternation check raises."""
    msgs = build_eval_messages("hi", "BE SAFE")
    assert msgs[0] == {"role": "system", "content": "BE SAFE"}


def test_the_prompt_text_is_passed_through_verbatim():
    """The sidecar records this string and the writeup quotes it, so any normalisation here would
    make the recorded prompt not the one the model saw."""
    weird = "  Line 1\n\n\tLine 2  — done.  "
    assert build_eval_messages("q", weird)[0]["content"] == weird


@pytest.mark.parametrize("empty", [None, ""])
def test_an_absent_or_empty_system_prompt_yields_the_plain_arm(empty):
    """`os.environ.get(...) or None` maps "" to None upstream; an empty system turn would otherwise
    be a third, undocumented law that renders as a stray blank line."""
    assert build_eval_messages("hi", empty or None) == [{"role": "user", "content": "hi"}]
