# SPDX-License-Identifier: Apache-2.0
"""Q-Filtered Decoding (QFD): tune an LLM toward a success criterion while retaining its successful
generations.

At each decoding step QFD removes the candidate tokens whose estimated probability of leading to a
successful generation, Q-hat = sigmoid(-z), z = lm_head(M h), falls below a calibrated threshold, and
samples from the base model's law renormalised over the survivors (if none survives, the candidate with
the highest estimate). One matrix M [H, H] on the final hidden state is the whole estimator; the base
model's weights are untouched. The threshold is set by a level alpha: the fraction of the base model's
successful validation generations QFD may fail to retain.

The public interface is the package's: value_steer.load_head, make_engine(head, method="qfd"), generate,
train_head(cache, kind="q") and calibrate. This subpackage is QFD's implementation: the head and its files
(head, hub), the coupled sampler and runner (coupled, ops, runner, worker; serve for vllm serve), the engine
(engine.make_engine(model, head, ...), engine.generate), feature capture (features, cache), training (train)
and calibration (calibration). The runner and worker are open to subclassing (value_steer.qfd.runner).

This package imports vLLM only inside the functions that build or drive an engine, so heads can be loaded,
trained and calibrated without it.
"""
from .calibration import calibrate
from .engine import QFDOutput, generate, make_engine
from .features import capture_engine, collect_features
from .head import QHead
from .train import train_q_head

__all__ = ["QHead", "make_engine", "generate", "QFDOutput", "capture_engine", "collect_features",
           "train_q_head", "calibrate"]
