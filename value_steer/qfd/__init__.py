# SPDX-License-Identifier: Apache-2.0
"""Q-Filtered Decoding (QFD): tune an LLM toward a success criterion while retaining its successful
generations.

At each decoding step QFD removes the candidate tokens whose estimated probability of leading to a
successful generation, Q-hat = sigmoid(-z), z = lm_head(M h), falls below a calibrated threshold, and
samples from the base model's law renormalised over the survivors (if none survives, the candidate with
the highest estimate). One matrix M [H, H] on the final hidden state is the whole estimator; the base
model's weights are untouched. The threshold is set by a level alpha: the fraction of the base model's
successful validation generations QFD may fail to retain.

Use:
    QHead.from_pretrained(repo_or_path)          a trained head (value_steer.qfd.hub for the format)
    make_engine(model, head, levels=..., law=...) a vLLM engine with QFD's sampler
    generate(engine, prompts, level=alpha, seed=...)
Train a head:
    capture_engine + collect_features             rollouts with hidden states (a feature cache)
    cache.write_labels, cache.merge               your success labels; train / val split
    train_q_head(cache_dir, ...)                  training + calibration
    calibrate(head, validation_cache, levels)     recalibration

This package imports vLLM only inside the functions that build or drive an engine, so heads can be loaded,
trained and calibrated without it.
"""
from .calibration import calibrate
from .engine import QFDOutput, generate, make_engine
from .features import capture_engine, collect_features
from .head import QHead
from .hub import convert_legacy
from .train import train_q_head

__all__ = ["QHead", "make_engine", "generate", "QFDOutput", "capture_engine", "collect_features",
           "train_q_head", "calibrate", "convert_legacy"]
