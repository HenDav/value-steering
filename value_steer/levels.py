# SPDX-License-Identifier: Apache-2.0
"""Thresholds from levels, for an engine and for each request (vLLM-free, CPU-testable).

A method intervenes where a head's estimated failure probability reaches c(alpha), the head's calibrated
threshold at level alpha. An engine has a default (its configuration's "threshold", else c("level")); a
request may set its own with `SamplingParams.extra_args`: "threshold" (a probability, used as given) or
"level" (one of the head's calibrated levels).
"""
from __future__ import annotations


def engine_threshold(cfg: dict, head) -> float | None:
    """The engine's default threshold: cfg["threshold"], else head's c(cfg["level"]), else None (every
    request then names its own)."""
    if cfg.get("threshold") is not None:
        return float(cfg["threshold"])
    if cfg.get("level") is not None:
        return head.failure_threshold(float(cfg["level"]))
    return None


def request_threshold(extra_args: dict | None, head, default: float | None) -> float:
    """A request's threshold: extra_args["threshold"], else head's c(extra_args["level"]), else `default`."""
    ea = extra_args or {}
    if ea.get("threshold") is not None:
        return float(ea["threshold"])
    if ea.get("level") is not None:
        return head.failure_threshold(float(ea["level"]))
    if default is None:
        raise ValueError("the request names no level or threshold and the engine has no default "
                         "(set \"level\" in the engine's configuration or in extra_args)")
    return float(default)
