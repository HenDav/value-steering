# SPDX-License-Identifier: Apache-2.0
"""Every model runner must be reachable from the worker's dispatch.

A runner class that nothing selects is dead code by the repo's rules, and it fails SILENTLY: the
engine happily builds with the stock GPUModelRunner and decoding looks fine, so only a behavioural
test that inspects the runner type catches it. That is exactly how AdvantageModelRunner shipped
unreachable -- written, imported nowhere, and `additional_config={"advantage": ...}` ignored.

Pure source inspection: no vLLM import, runs in the CPU suite.
"""
import pathlib
import re

import pytest

PKG = pathlib.Path(__file__).resolve().parent.parent / "value_steer"
WORKER = (PKG / "worker.py").read_text()


def _runner_modules():
    """Modules defining a class whose name ends in ModelRunner."""
    out = {}
    for p in PKG.glob("*.py"):
        for m in re.finditer(r"^class (\w*ModelRunner)\(", p.read_text(), re.M):
            out.setdefault(p.stem, []).append(m.group(1))
    return out


def test_every_runner_class_is_imported_by_the_worker():
    mods = _runner_modules()
    assert mods, "no runner classes found -- has the layout changed?"
    imported = set(re.findall(r"from \.(\w+) import (\w*ModelRunner)", WORKER))
    imported_mods = {m for m, _ in imported}
    missing = {m: c for m, c in mods.items() if m not in imported_mods}
    assert not missing, (
        f"runner module(s) never imported by worker.init_device: {missing}. "
        f"An undispatched runner silently falls back to the stock GPUModelRunner.")


def test_every_runner_class_is_assigned_to_model_runner():
    classes = {c for cs in _runner_modules().values() for c in cs}
    assigned = set(re.findall(r"self\.model_runner = (\w*ModelRunner)\(", WORKER))
    missing = classes - assigned
    assert not missing, f"runner class(es) imported but never assigned: {sorted(missing)}"


def test_each_runner_has_its_own_config_key_and_is_mutually_exclusive():
    keys = set(re.findall(r'_wants\(cfg, "(\w+)"\)', WORKER))
    n_runners = len({c for cs in _runner_modules().values() for c in cs})
    assert len(keys) >= n_runners, (
        f"{n_runners} runner classes but only {len(keys)} config keys {sorted(keys)} -- "
        f"one runner cannot be selected")
    # the exclusion check must cover every key, or two modes could install at once
    excl = re.search(r"if sum\(\[([^\]]*)\]\)\s*>\s*1", WORKER, re.S)
    assert excl, "no mutual-exclusion check found in worker.init_device"
    guarded = set(re.findall(r"want_(\w+)", excl.group(1)))
    unguarded = {k for k in keys if k not in guarded}
    assert not unguarded, f"config key(s) outside the mutual-exclusion check: {sorted(unguarded)}"
