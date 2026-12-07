# SPDX-License-Identifier: Apache-2.0
"""vLLM worker that installs QFD's model runner. Use as
LLM(worker_cls="value_steer.qfd.worker.QFDWorker", additional_config={"qfd": {...}}); the configuration keys
are documented in `value_steer.qfd.runner` (`value_steer.qfd.make_engine` builds the engine)."""
from __future__ import annotations

import torch
from vllm.v1.worker.gpu_worker import Worker as _Worker

from . import patches


class QFDWorker(_Worker):
    def init_device(self):
        super().init_device()
        patches.pin_pytorch_top_p()
        # the model is loaded later, by load_model()
        self.model_runner = self.make_runner()

    def make_runner(self):
        """The model runner (a subclass of QFDModelRunner in a worker subclass)."""
        from .runner import QFDModelRunner
        return QFDModelRunner(self.vllm_config, self.device)

    # --- calls for llm.collective_rpc (feature capture for the value head's training data)
    def clear_capture(self) -> None:
        self.model_runner.clear_capture()

    def drain_capture(self) -> dict:
        """{internal request id: (sampled token ids, hidden states [L, H] float16 on the host)}; hidden k is
        the post-final-norm state the sampler drew token k from. Clears the buffer."""
        return self.model_runner.drain_capture()

    def unembedding(self) -> torch.Tensor:
        """The model's output-embedding weight [V, H] (float16, host): the projection the value head trains
        against."""
        model = self.model_runner.model
        head = getattr(model, "lm_head", None)
        if head is None:   # multimodal wrappers keep it under language_model
            head = next((m for n, m in model.named_modules() if n.endswith("lm_head")), None)
        return head.weight.detach().to(torch.float16).cpu()
