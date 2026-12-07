# SPDX-License-Identifier: Apache-2.0
"""value_steer: inference-time value steering for vLLM.

Three decode-time methods, each named explicitly by the caller and each using its own kind of head:

    "qfd"      Q-filtered decoding (a "q" head)
    "abstain"  dynamic abstention (a "value" head)
    "vfd"      value-filtered decoding (a "value" head)

    from value_steer import load_head, make_engine, generate
    head = load_head("<Hub id or directory>")
    llm = make_engine(head, method="qfd")
    outs = generate(llm, prompts, level=0.45, seed=0)

Training: capture_engine + collect_features (rollouts with hidden states) -> train_head(cache, kind=...) ->
calibrate(head, cache, levels). `import value_steer` does not import vLLM; make_engine, capture_engine and
the worker (value_steer.worker.ValueSteerWorker, for vllm serve) do.
"""

__version__ = "0.4.0"

from . import calibration, steering_ops, verifiers
from .engine import Generation, generate, make_engine
from .heads import ValueHead, convert_legacy, load_head
from .qfd.features import capture_engine, collect_features
from .qfd.head import QHead
from .training import calibrate, train_head

__all__ = [
    "load_head", "make_engine", "generate", "Generation", "QHead", "ValueHead", "convert_legacy",
    "capture_engine", "collect_features", "train_head", "calibrate",
    "calibration", "steering_ops", "verifiers", "__version__",
]
