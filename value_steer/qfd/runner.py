# SPDX-License-Identifier: Apache-2.0
"""QFD's model runner for vLLM 0.19.1: the coupled sampler.

It wraps the model's `compute_logits` (the output embedding, which runs outside the CUDA graphs) and replaces
the last step of vLLM's sampler. The model's own forward is untouched.

Each decoding step:
1. `_preprocess` fills, per request, the seed, the absolute position of the token being sampled, whether vLLM
   will keep the sample, the generated-token index and the request's state slot (`_fill_rows`).
2. `compute_logits` -> `_candidate_step`: the sampling law (temperature, top-k, top-p) is decided
   on the top-M logits (`ops.candidate_warp`), the value head scores the candidates, z = lm_head(M h) read
   at the candidates, and the step's logits are written (`_step_logits`): -inf outside the support and, on it,
     trunk   the base logits (QFD at every threshold is decided in the sampler, on the same numbers);
     filter  the base logits where z < logit(c) (c per request); if none survives, 0 on the smallest-z token.
   Request penalties (for example a presence penalty) are applied before the warp, as vLLM's sampler orders
   them, and the sampler's own penalty step is skipped.
3. The replaced sampler step draws by Gumbel-max under counter noise on the candidates and updates the
   per-request statistics (`_coupled_step`: `coupled.trunk_step` / `own_step`).

Configuration, `additional_config["qfd"]`:
  head        the QFD head: a directory in the Hugging Face layout or a Hub repository id (value_steer.qfd.hub)
  law         {"temperature", "top_k", "top_p"}; requests must be issued with top_k=-1, top_p=1.0
  penalties   apply request penalties before the warp
  thresholds  the QFD thresholds c the base pass decides at every step; `set_mode("filter")` switches the
              engine to QFD's own wave
  capture     True: record (hidden state, sampled token) pairs (QFD head training data)
Without `law` the runner leaves vLLM's own sampler in place (requests then carry their own seed, top-k and
top-p): used with `capture`.
Per request, `SamplingParams.extra_args`: qfd_seed (required), qfd_threshold (filter mode), qfd_penalty_prefix
(number of trailing prompt tokens that count as output for the penalties: a QFD continuation's inherited
tokens).

Extension points for a subclass (each is a method below): `_load_head`, `_make_state` (a CoupledState with
extra per-request fields), `_base_hidden` (the rows of the hidden states the base model samples from),
`_step_logits` (further modes) and `_coupled_step` (further statistics in the sampler step). `_lm_head` is
the model's own `compute_logits`.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from . import coupled as C
from .head import QHead
from .ops import candidate_count, candidate_warp

NEG_INF = float("-inf")
BIG = torch.iinfo(torch.long).max


def _logit(c: float) -> float:
    return math.log(c / (1.0 - c))


class QFDModelRunner(GPUModelRunner):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        cfg = (vllm_config.additional_config or {})["qfd"]
        self.capture = bool(cfg.get("capture", False))
        self._captured: dict = {}       # running requests: [(token, hidden on the GPU)]
        self._captured_host: dict = {}  # requests that left the batch: (tokens, [float16 host tensors])
        self.cs = None
        self.coupled = "law" in cfg     # without a law: vLLM's stock sampler (capture)
        if self.coupled:
            self._init_sampler(cfg, vllm_config, device)

    def _init_sampler(self, cfg, vllm_config, device) -> None:
        law = cfg["law"]
        self.temperature = float(law["temperature"])
        self.top_k, self.top_p = int(law["top_k"]), float(law["top_p"])
        self.penalties = bool(cfg.get("penalties", False))
        self._pen_applied = False
        self._pen_prefix_cache: dict = {}
        self.mode = "trunk"
        self.thresholds = [float(c) for c in cfg.get("thresholds") or []]
        if vllm_config.cache_config.enable_prefix_caching:
            # with prefix caching the hybrid models keep recurrent state outside the layers' caches: two runs
            # of one pass differ
            raise ValueError("the coupled sampler needs enable_prefix_caching=False")
        head = self._load_head(cfg["head"])
        if head.hidden_size != self.model_config.get_hidden_size():
            raise ValueError(f"head hidden size {head.hidden_size} != model hidden size "
                             f"{self.model_config.get_hidden_size()}")
        self.head = head.to(device)
        # this step's candidate set, handed from compute_logits to the sampler
        self._candidates = None
        self._seed_cache: dict = {}
        self._thr_cache: dict = {}
        self._preempted: dict = {}
        self._last_computed: dict = {}
        self._peaks = {"tokens_in_flight": 0, "running": 0, "max_seq_tokens": 0}
        # per-step rows: seed | position | valid | generated index | slot (one host -> GPU copy per step)
        self._row_buf = self._make_buffer(5 * self.max_num_reqs, dtype=torch.int64)
        self._thr_buf = self._make_buffer(self.max_num_reqs, dtype=torch.float32)

    def _load_head(self, path: str) -> QHead:
        return QHead.from_pretrained(path)

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        if self.coupled:
            self._wrap_compute_logits()
            if self.penalties:
                self._wrap_sampler_penalties()
            self._install_sampler()

    def _extra_args(self, request_id) -> dict:
        sp = self.requests[request_id].sampling_params
        return (getattr(sp, "extra_args", None) or {}) if sp else {}

    # ---------------------------------------------------------------- the sampler step
    def _make_state(self) -> C.CoupledState:
        return C.CoupledState(self.device, [_logit(c) for c in self.thresholds])

    def _install_sampler(self) -> None:
        """Replace the last step of vLLM's sampler (TopKTopPSampler.forward, which receives the final logits
        after the runner's warp and the temperature) with Gumbel-max under counter noise on the candidates."""
        self.cs = self._make_state()
        sampler = self.sampler.topk_topp_sampler
        stock_forward = sampler.forward

        def forward(logits, generators, k, p):
            n = self.input_batch.num_reqs
            if n == 0:      # vLLM's dummy passes (memory profiling, warm-up): no request, nothing emitted
                self._candidates = None
                return stock_forward(logits, generators, k, p)
            cand, self._candidates = self._candidates, None
            if cand is None or k is not None or p is not None or logits.shape[0] != n:
                raise RuntimeError("coupled sampler: no candidate set this step, or a request carries its "
                                   "own top-k / top-p (issue requests with top_k=-1, top_p=1.0)")
            if not self.input_batch.sampling_metadata.no_penalties and not self.penalties:
                raise RuntimeError("request penalties need the `penalties` setting")
            seed, pos, valid, gen, slots = self._rows(n)
            keys = C.row_keys(seed, pos)
            s = logits.gather(1, cand.idx)
            g = C.gumbel(keys, cand.idx)
            col = self._coupled_step(cand, s, g, slots, valid, gen, keys, logits.shape[1])
            # rows the candidate set could not decide exactly (after the step's snapshot)
            self.cs.redo[slots] = self.cs.redo[slots] + (valid & cand.redo).double()
            return cand.idx.gather(1, col[:, None]).squeeze(1), None

        sampler.forward = forward

    def _coupled_step(self, c, s, g, slots, valid, gen, keys, V):
        """The sampler step on the candidates `c` (from `_candidate_step`): s [R, M] the final logits there, g
        the Gumbel noise, keys the rows' noise keys, V the vocabulary size. Returns the sampled columns."""
        if self.mode == "trunk":
            return C.trunk_step(self.cs, slots, valid, gen, c.idx, c.keep, c.z, c.raw, c.T, s, g)
        return C.own_step(self.cs, slots, valid, c.idx, c.keep, c.raw, c.T, s, g, fallback_rows=c.none)

    def _seed(self, rid) -> int:
        s = self._seed_cache.get(rid)
        if s is None:
            s = self._seed_cache[rid] = int(self._extra_args(rid)["qfd_seed"]) & ((1 << 63) - 1)
        return s

    def _threshold(self, rid) -> float:
        t = self._thr_cache.get(rid)
        if t is None:
            c = float(self._extra_args(rid)["qfd_threshold"])
            if not 0.0 < c < 1.0:
                raise ValueError(f"request {rid}: qfd_threshold {c} outside (0, 1)")
            t = self._thr_cache[rid] = _logit(c)
        return t

    def _fill_rows(self, scheduler_output) -> None:
        """The sampler's per-step rows from vLLM's own per-request arrays."""
        n = int(self.input_batch.num_reqs)
        N = self.max_num_reqs
        ids = self.input_batch.req_ids[:n]
        scheduled = scheduler_output.num_scheduled_tokens
        comp = self.input_batch.num_computed_tokens_cpu[:n] + np.fromiter(
            (scheduled.get(r, 0) for r in ids), dtype=np.int64, count=n)
        n_prompt = self.input_batch.num_prompt_tokens[:n]
        # a step counts only when vLLM keeps its sample: computed + scheduled >= the request's tokens (the
        # partial recompute chunks of a preempted request are discarded)
        n_tokens = np.fromiter((self.requests[r].num_tokens for r in ids), dtype=np.int64, count=n)
        a = self._row_buf.np
        a[0:n] = np.fromiter((self._seed(r) for r in ids), dtype=np.int64, count=n)
        a[N:N + n] = comp
        a[2 * N:2 * N + n] = comp >= n_tokens
        a[3 * N:3 * N + n] = comp - n_prompt
        a[4 * N:4 * N + n] = np.fromiter((self.cs.slot(r) for r in ids), dtype=np.int64, count=n)
        self._row_buf.copy_to_gpu(5 * N)
        if self.mode == "filter":
            self._thr_buf.np[:n] = np.fromiter((self._threshold(r) for r in ids), dtype=np.float32, count=n)
            self._thr_buf.copy_to_gpu(n)
        last = self._last_computed
        for r, c in zip(ids, comp.tolist()):
            if c < last.get(r, -1):       # a preempted request restarts its prefill
                self._preempted[r] = self._preempted.get(r, 0) + 1
            last[r] = c
        if n:
            pk = self._peaks
            pk["tokens_in_flight"] = max(pk["tokens_in_flight"], int(comp.sum()))
            pk["running"] = max(pk["running"], n)
            pk["max_seq_tokens"] = max(pk["max_seq_tokens"], int(comp.max()))

    def _rows(self, n):
        g, N = self._row_buf.gpu, self.max_num_reqs
        return g[0:n], g[N:N + n], g[2 * N:2 * N + n].bool(), g[3 * N:3 * N + n], g[4 * N:4 * N + n]

    def peaks(self) -> dict:
        """The most tokens / sequences this engine held at once, and the longest sequence."""
        return dict(self._peaks)

    def dump(self) -> dict:
        """Every request's coupled record since the last call (`coupled.CoupledState.dump`), plus how often
        the request was preempted."""
        out = self.cs.dump()
        self._thr_cache = {}
        for rid, r in out.items():
            r["preempted"] = self._preempted.pop(rid, 0)
        self._last_computed = {}
        return out

    def set_mode(self, mode: str) -> None:
        """Between two waves of one engine: "trunk" (the base pass) or "filter" (QFD continuing from its
        forks, each request with its own threshold)."""
        if mode not in ("trunk", "filter"):
            raise ValueError(mode)
        self.mode = mode

    # ---------------------------------------------------------------- logits
    def _wrap_compute_logits(self) -> None:
        orig = self.model.compute_logits
        self._lm_head = orig

        def compute_logits(hidden_states, *a, **kw):
            hidden_states = self._base_hidden(hidden_states)
            logits = orig(hidden_states, *a, **kw)
            self._pen_applied = False
            if logits is None:
                return logits
            if self.penalties:
                logits = self._apply_penalties(logits)
            return self._candidate_step(logits, hidden_states, orig, *a, **kw)

        self.model.compute_logits = compute_logits

    def _base_hidden(self, hidden_states):
        """The hidden states the base model samples from (a subclass may carry more rows in the forward's
        output)."""
        return hidden_states

    @torch.inference_mode()
    def _candidate_step(self, logits, hidden_states, orig, *a, **kw):
        """The step's logits on the top-M candidates (see the module docstring); hands the candidate set to
        the sampler step."""
        R, V = logits.shape
        T = max(self.temperature, 1e-5)
        k, p = self.top_k, self.top_p
        M = candidate_count(V, k)
        raw, idx0 = torch.topk(logits, M, dim=1, sorted=True)
        vals = raw.float() / T
        lf = lse = None
        if k <= 0 and p < 1.0:
            lf = logits.float()
            lse = torch.logsumexp(lf / T, dim=-1, keepdim=True)
        asc, idx, keep, redo = candidate_warp(vals, idx0, k, p, V, lse)
        raw_c = logits.gather(1, idx)                                    # the logits at the candidates
        vh = self.head.value_hidden(hidden_states).to(hidden_states.dtype)
        z_all = orig(vh, *a, **kw).float().gather(1, idx)                # the head's logits at the candidates
        # outside the support: never a survivor
        z = z_all.masked_fill(~keep, float("inf"))
        c = SimpleNamespace(idx=idx, keep=keep, z=z, z_all=z_all, raw=raw_c, T=T, none=None, redo=redo)
        new = self._step_logits(c, logits, asc, vals, lf)
        out = torch.full_like(logits, NEG_INF).scatter_(1, idx, new)
        if self.cs is not None:
            self._candidates = c
        return out

    def _step_logits(self, c, logits, asc, vals, lf):
        """The step's final logits on the candidates [R, M] for the current mode. c: the candidate set
        (idx, keep, z, z_all, raw, T; `none` is set here in filter mode: the rows with no survivor); logits,
        asc, vals, lf: the step's full logits, the candidates' scaled logits in the warp's order and in topk's,
        and the float32 full logits (None unless the law has top-p without top-k)."""
        ninf = torch.full_like(c.raw, NEG_INF)
        if self.mode == "trunk":
            return torch.where(c.keep, c.raw, ninf)
        if self.mode != "filter":
            raise RuntimeError(f"mode {self.mode!r}")
        safe = c.z < self._thr_buf.gpu[:c.raw.shape[0], None]
        none = ~safe.any(dim=1, keepdim=True)
        zmin = c.z.min(dim=1, keepdim=True).values
        first = torch.where(c.keep & (c.z == zmin), c.idx, torch.full_like(c.idx, BIG))
        first = first.min(dim=1, keepdim=True).values
        new = torch.where(safe, c.raw, ninf)
        new = torch.where(none, torch.where(c.idx == first, torch.zeros_like(c.raw), ninf), new)
        c.none = none.squeeze(1)
        return new

    # ---------------------------------------------------------------- request penalties
    def _wrap_sampler_penalties(self) -> None:
        """The sampler skips its penalty step on a step whose penalties the runner already applied."""
        stock = self.sampler.apply_penalties

        def apply_penalties(logits, sampling_metadata, output_token_ids):
            if self._pen_applied:
                self._pen_applied = False
                return logits
            return stock(logits, sampling_metadata, output_token_ids)

        self.sampler.apply_penalties = apply_penalties

    def _penalty_prefix(self, rid) -> int:
        k = self._pen_prefix_cache.get(rid)
        if k is None:
            k = self._pen_prefix_cache[rid] = int(self._extra_args(rid).get("qfd_penalty_prefix", 0))
        return k

    def _penalized(self, logits):
        """The requests' penalties on [R, V] logits exactly as vLLM's sampler applies them (a float32 copy;
        the input itself when no request has a penalty). A request with qfd_penalty_prefix = k counts its
        prompt's last k tokens as output, so a QFD continuation has the penalty history of the pass it
        continues."""
        md = self.input_batch.sampling_metadata
        if md.no_penalties:
            return logits
        self.input_batch.update_async_output_token_ids()
        out = md.output_token_ids
        ids = self.input_batch.req_ids[:len(out)]
        aug = None
        for i, r in enumerate(ids):
            k = self._penalty_prefix(r)
            if k:
                if aug is None:
                    aug = list(out)
                aug[i] = list(self.requests[r].prompt_token_ids[-k:]) + list(out[i])
        from vllm.v1.sample.ops.penalties import apply_all_penalties
        logits = logits.to(torch.float32, copy=True)
        return apply_all_penalties(logits, md.prompt_token_ids, md.presence_penalties, md.frequency_penalties,
                                   md.repetition_penalties, out if aug is None else aug)

    def _apply_penalties(self, logits):
        if self.input_batch.sampling_metadata.no_penalties:
            return logits
        logits = self._penalized(logits)
        self._pen_applied = True
        return logits

    def _preprocess(self, scheduler_output, num_input_tokens, intermediate_tensors=None):
        out = super()._preprocess(scheduler_output, num_input_tokens, intermediate_tensors)
        if self.cs is not None:
            self._fill_rows(scheduler_output)
        return out

    # ---------------------------------------------------------------- feature capture
    def sample_tokens(self, grammar_output):
        """Capture mode: pair the hidden state the sampler draws from with the token it draws, per request."""
        if not self.capture:
            return super().sample_tokens(grammar_output)
        state = self.execute_model_state            # read before sampling, which consumes it
        h = None if state is None else getattr(state, "sample_hidden_states", None)
        out = super().sample_tokens(grammar_output)
        if h is not None:
            self._record_capture(h, out)
        return out

    @torch.no_grad()
    def _record_capture(self, h, out) -> None:
        if int(h.shape[0]) != self.input_batch.num_reqs:
            raise RuntimeError("capture: sampling rows are not one per request")
        # the row of a request is its input-batch index; a request whose prefill is not complete has an empty
        # token list (vLLM discards its sample) and is skipped
        entries = []
        for r in out.req_ids:
            toks = out.sampled_token_ids[out.req_id_to_index[r]]
            if toks is None or len(toks) == 0:
                continue
            if len(toks) != 1:
                raise RuntimeError("capture: more than one token per request in a step")
            entries.append((r, out.req_id_to_index[r], int(toks[0])))
        if not entries:
            return
        rows = torch.as_tensor([e[1] for e in entries], device=h.device, dtype=torch.long)
        hh = h.index_select(0, rows).detach()        # a fresh tensor: the sampler's buffer is reused
        for j, (r, _, tok) in enumerate(entries):
            self._captured.setdefault(r, []).append((tok, hh[j]))
        # a request that left the batch moves to the host now, so the GPU only holds the running requests
        live = set(out.req_ids)
        for r in [r for r, pairs in self._captured.items() if pairs and r not in live]:
            pairs = self._captured.pop(r)
            toks, parts = self._captured_host.setdefault(r, ([], []))
            toks.extend(t for t, _ in pairs)
            parts.append(torch.stack([x for _, x in pairs]).to(torch.float16).cpu())

    def clear_capture(self) -> None:
        self._captured.clear()
        self._captured_host.clear()

    def drain_capture(self) -> dict:
        """{request id: (token ids, hidden states [L, H] float16 on the host)}; clears the buffer."""
        out = {}
        for r in list(self._captured_host) + [r for r in self._captured if r not in self._captured_host]:
            toks, parts = self._captured_host.get(r, ([], []))
            toks, parts = list(toks), list(parts)
            pairs = self._captured.get(r) or []
            if pairs:
                toks += [t for t, _ in pairs]
                parts.append(torch.stack([x for _, x in pairs]).to(torch.float16).cpu())
            if parts:
                out[r] = (toks, parts[0] if len(parts) == 1 else torch.cat(parts))
        self._captured.clear()
        self._captured_host.clear()
        return out
