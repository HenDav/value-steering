# SPDX-License-Identifier: Apache-2.0
"""QFD for a vLLM server: every request is decoded under the filter at its own level.

`make_engine` + `generate` decode the base model's pass and QFD's continuations in two waves, which gives QFD's
generation together with the base generation it is coupled with. A server has no second wave: each request is
decoded directly in the runner's "filter" mode, the same rule and the same counter noise as QFD's wave
(value_steer.qfd.runner), so a request reproduces the QFD generation of its seed up to the numerical effects
of batching.

Per request (`SamplingParams.extra_args`): "level" or "threshold" (value_steer.levels; default: the server's
configuration), "seed" (default: the request's `seed`, else a seed derived from the request id). Requests must
sample at the head's temperature with no top-k / top-p of their own (`vllm serve --generation-config vllm`);
the runner applies the head's sampling law.
"""
from __future__ import annotations

import hashlib

from ..levels import engine_threshold, request_threshold
from .runner import QFDModelRunner, _logit

DUMP_EVERY = 4096       # requests between two discards of the per-request statistics (unused when serving)


class QFDServeRunner(QFDModelRunner):
    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        self.set_mode("filter")
        self.default_c = engine_threshold(vllm_config.additional_config or {}, self.head)

    def _seed(self, rid) -> int:
        s = self._seed_cache.get(rid)
        if s is None:
            ea = self._extra_args(rid)
            sp = self.requests[rid].sampling_params
            if ea.get("seed") is not None:
                s = int(ea["seed"])
            elif getattr(sp, "seed", None) is not None:
                s = int(sp.seed)
            else:
                s = int.from_bytes(hashlib.sha256(str(rid).encode()).digest()[:8], "big")
            s = self._seed_cache[rid] = s & ((1 << 63) - 1)
        return s

    def _threshold(self, rid) -> float:
        t = self._thr_cache.get(rid)
        if t is None:
            c = request_threshold(self._extra_args(rid), self.head, self.default_c)
            if not 0.0 < c < 1.0:
                raise ValueError(f"request {rid}: threshold {c} outside (0, 1)")
            t = self._thr_cache[rid] = _logit(c)
        return t

    def _fill_rows(self, scheduler_output) -> None:
        n = int(self.input_batch.num_reqs)
        for rid in self.input_batch.req_ids[:n]:
            sp = self.requests[rid].sampling_params
            if abs(float(sp.temperature) - self.temperature) > 1e-6:
                raise ValueError(f"request {rid}: temperature {sp.temperature} != the head's sampling temperature "
                                 f"{self.temperature} (QFD applies the head's law; launch with "
                                 "--generation-config vllm and do not set temperature, top_k or top_p)")
        if len(self.cs.slot_of) >= DUMP_EVERY:
            # the statistics are not used when serving, and the filter's decisions do not read them
            self.dump()
            self._seed_cache = {}
        super()._fill_rows(scheduler_output)
