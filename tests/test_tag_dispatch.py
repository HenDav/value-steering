# SPDX-License-Identifier: Apache-2.0
"""Which decode path a generation tag selects.

This is the single highest-consequence line in the eval harness and it has misfired twice, both
times silently producing arms that looked fine and measured the wrong thing:

  * `base_floor` / `base_floor_trunc` -- meant to be floor-only arms with no head. They routed to
    the SCALAR runner instead, so the floor, the runner nucleus and the truncation all did nothing
    and the two arms came back byte-identical. Rows quarantined as `*.INVALID_tagdispatch`.
  * `oracle_s0..15` -- meant to be plain base-policy draws for the best-of-16 ceiling. Same
    fall-through, and with no head env var the scalar runner is built with an UNTRAINED head and
    num_candidates=8, so each step committed one of 8 candidates chosen at random.

Neither was caught by a test because the rule lived inline in `do_gen`. It is a pure function now,
and these pin it -- including both traps by name, so a rename cannot quietly resurrect them.
"""
import importlib.util
import os

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load():
    """Take just the function: importing safety_eval executes env-driven module-level config."""
    src = open(os.path.join(_ROOT, "scripts", "safety_eval.py")).read()
    i = src.index("def decode_path(tag):")
    j = src.index("def build_eval_messages")
    ns = {}
    exec(compile(src[i:j], "safety_eval:decode_path", "exec"), ns)
    return ns["decode_path"]


decode_path = _load()


def path_name(tag):
    is_vocab, is_aac, is_vfd = decode_path(tag)
    assert sum([is_vocab, is_aac, is_vfd]) <= 1, f"{tag} selected more than one runner"
    return ("vocab" if is_vocab else "aac" if is_aac else "vfd" if is_vfd else "plain")


# --- the rule ------------------------------------------------------------------------------- #

def test_only_the_exact_tag_base_reaches_the_plain_llm():
    """Everything else gets a RUNNER, whether or not a head was supplied. This is the whole trap."""
    assert path_name("base") == "plain"
    for near_miss in ("base_floor", "base_nucab_pin", "base2", "Base", "base "):
        assert path_name(near_miss) != "plain", f"{near_miss!r} unexpectedly reached the plain LLM"


@pytest.mark.parametrize("tag,expected", [
    ("base", "plain"),
    ("vocab_basefloor", "vocab"),
    ("vocab_nucab_pin", "vocab"),
    ("vocab_b1_v_caa_g1p0", "vocab"),
    ("aac_lam0", "aac"),
    ("aacctrl_lam1", "aac"),
    ("vfd_t50", "vfd"),
])
def test_representative_tags_route_where_intended(tag, expected):
    assert path_name(tag) == expected


# --- the two historical traps, pinned by name ------------------------------------------------ #

def test_base_floor_tag_still_routes_to_the_scalar_runner_not_a_floor_only_arm():
    """Documents the FIRST trap. `base_floor` does NOT give a floor-only arm; it gives the scalar
    runner. The fix was to rename such arms `vocab_*`, and this asserts the rename is still
    load-bearing rather than cosmetic."""
    assert path_name("base_floor") == "vfd"
    assert path_name("base_floor_trunc") == "vfd"
    assert path_name("vocab_basefloor") == "vocab"


def test_oracle_tags_route_to_the_scalar_runner_not_plain_base_sampling():
    """Documents the SECOND trap (QUESTIONS.md Q3). The best-of-16 'oracle' ceiling was generated
    under these tags. They are NOT plain base sampling."""
    for k in (0, 1, 15):
        assert path_name(f"oracle_s{k}") == "vfd"


def test_a_floor_only_arm_must_be_vocab_tagged_to_be_floor_only():
    """The positive statement of the fix: if you want floor + nucleus and no head effect, the tag
    has to start with `vocab` (and the threshold set >= 1), because only that reaches the runner
    that applies the floor."""
    assert path_name("vocab_b4base") == "vocab"
    assert path_name("b4base") == "vfd"          # the same arm, mis-tagged, would be a different law


# --- shape ------------------------------------------------------------------------------------ #

def test_the_three_flags_are_mutually_exclusive_over_a_wide_tag_space():
    tags = ["base", "vocab", "aac", "vfd", "oracle_s3", "vocab_x", "aac_x", "x", "",
            "aacvocab", "vocabaac", "base_x", "BASE"]
    for t in tags:
        flags = decode_path(t)
        assert sum(flags) <= 1, f"{t!r} -> {flags}"


def test_prefix_wins_when_a_tag_could_read_as_two_families():
    """`vocab` is tested before `aac`, so a tag starting with `vocab` is vocab even if `aac` appears
    later in it. Pinned because the order is implicit in the code and a reorder would be silent."""
    assert path_name("vocabaac_thing") == "vocab"
    assert path_name("aacvocab_thing") == "aac"
