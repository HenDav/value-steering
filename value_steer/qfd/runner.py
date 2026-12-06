# SPDX-License-Identifier: Apache-2.0
"""QFD's model runner for vLLM 0.19.1: the coupled sampler.

It wraps the model's `compute_logits` (the output embedding, which runs outside the CUDA graphs) and replaces
the last step of vLLM's sampler. The model's own forward is untouched.

Each decoding step:
1. `_preprocess` fills, per request, the seed, the absolute position of the token being sampled, whether vLLM
   will keep the sample, the generated-token index and the request's state slot (`_fill_rows`), and the
   activation-addition coefficients.
2. `compute_logits` -> `_candidate_step`: the sampling law (temperature, top-k, top-p) is decided
   on the top-M logits (`ops.candidate_warp`), the value head scores the candidates, z = lm_head(M h) read
   at the candidates, and the step's logits are written: -inf outside the support and, on it,
     trunk   the base logits (QFD at every threshold is decided in the sampler, on the same numbers);
     filter  the base logits where z < logit(c) (c per request); if none survives, 0 on the smallest-z token;
     vasq    logits + T * sigmoid(-z) / beta   (softmax of logits / T + V / beta at temperature T);
     args    0 on argmax of softmax(logits / T) + w * sigmoid(-z) over the top-K tokens (greedy).
   Request penalties (for example a presence penalty) are applied before the warp, as vLLM's sampler orders
   them, and the sampler's own penalty step is skipped.
3. The replaced sampler step draws by Gumbel-max under counter noise on the candidates and updates the
   per-request statistics (`coupled.trunk_step` / `own_step` / `replay_step`).

Replay: with `replay` settings, every step runs one extra forward per setting (a LoRA adapter, or activation
addition at a factor) on that setting's own copy of the KV / recurrent-state caches, so each method's law is
computed on the base prefix in the base model's own step.

Configuration, `additional_config["qfd"]`:
  head        the QFD head: a directory in the Hugging Face layout, a Hub repository id, or an original
              .bin file (value_steer.qfd.hub)
  law         {"temperature", "top_k", "top_p"}; requests must be issued with top_k=-1, top_p=1.0
  penalties   apply request penalties before the warp
  mode        "trunk" | "vasq" | "args"; `set_mode("filter")` switches a trunk engine to QFD's own wave
  vasq_beta, args_w, args_k           the method's own run
  thresholds, vasq_betas, args_ws     trunk: the QFD thresholds c, the grids accumulated along the base tokens
  replay      [{"lora": adapter dir} | {"factor": f, "vectors": file, "positions": ...}], positions as below
  steering    {"vectors": file, "positions": "post_instruction" | "all"}: hooks on the file's layers; the
              factor comes with each request
  capture     True: record (hidden state, sampled token) pairs (QFD head training data)
Without `law` the runner leaves vLLM's own sampler in place (requests then carry their own seed, top-k and
top-p): used with `capture`, and with `steering` alone for the generations that select the steering
directions.
Per request, `SamplingParams.extra_args`: qfd_seed (required), qfd_threshold (filter mode), qfd_steer_start
(first steered position; None = from the end of the prompt), qfd_steer_factor, qfd_penalty_prefix (number of
trailing prompt tokens that count as output for the penalties: a QFD continuation's inherited tokens).
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from . import coupled as C
from .head import QHead
from .ops import (
    add_steering,
    candidate_count,
    candidate_warp,
    fill_steering_coef,
    steering_layer_map,
)

NEG_INF = float("-inf")
BIG = torch.iinfo(torch.long).max


def _logit(c: float) -> float:
    return math.log(c / (1.0 - c))


def _load_vectors(path: str, n_layers: int) -> dict:
    blob = torch.load(path, map_location="cpu")
    vecs = blob["layers"] if isinstance(blob, dict) and "layers" in blob else blob
    return {li: torch.as_tensor(v).reshape(-1) for li, v in steering_layer_map(vecs, n_layers).items()}


class QFDModelRunner(GPUModelRunner):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        cfg = (vllm_config.additional_config or {})["qfd"]
        self.capture = bool(cfg.get("capture", False))
        self._captured: dict = {}       # running requests: [(token, hidden on the GPU)]
        self._captured_host: dict = {}  # requests that left the batch: (tokens, [float16 host tensors])
        self.cs = None
        self.replay = []
        self.steering = None
        self.coupled = "law" in cfg     # without a law: vLLM's stock sampler (capture, steering selection)
        self._base_pass = False
        self._rp_need_start = False
        if self.coupled:
            self._init_sampler(cfg, vllm_config, device)
        st = cfg.get("steering")
        if st:
            if st["positions"] not in ("post_instruction", "all"):
                raise ValueError("steering.positions must be post_instruction or all")
            if os.environ.get("VLLM_DISABLE_COMPILE_CACHE", "0") in ("0", "", "false"):
                raise ValueError("steering hooks need VLLM_DISABLE_COMPILE_CACHE=1")
            n_layers = int(self.model_config.hf_text_config.num_hidden_layers)
            self.steering = {"positions": st["positions"], "layers": _load_vectors(st["vectors"], n_layers)}
            self._steer_coef = torch.zeros(self.max_num_tokens, dtype=torch.float32, device=device)
            self._steer_start = self._make_buffer(self.max_num_reqs, dtype=torch.int64)
            self._steer_factor = self._make_buffer(self.max_num_reqs, dtype=torch.float32)
            self._steer_req_cache: dict = {}
            self._steer_n = 0

    def _init_sampler(self, cfg, vllm_config, device) -> None:
        law = cfg["law"]
        self.temperature = float(law["temperature"])
        self.top_k, self.top_p = int(law["top_k"]), float(law["top_p"])
        self.penalties = bool(cfg.get("penalties", False))
        self._pen_applied = False
        self._pen_prefix_cache: dict = {}
        self.mode = str(cfg.get("mode", "trunk"))
        if self.mode not in ("trunk", "vasq", "args"):
            raise ValueError(f"mode {self.mode!r}: one of trunk, vasq, args")
        self.vasq_beta = float(cfg.get("vasq_beta", 0.0))
        self.args_w = float(cfg.get("args_w", 0.0))
        self.args_k = int(cfg.get("args_k", 10))
        if self.mode == "args":
            self.top_k, self.top_p = self.args_k, 1.0     # ARGS's candidates are the top-K tokens, no nucleus
        self.thresholds = [float(c) for c in cfg.get("thresholds") or []]
        self.vasq_betas = [float(b) for b in cfg.get("vasq_betas") or []]
        self.args_ws = [float(w) for w in cfg.get("args_ws") or []]
        self.replay = [dict(x) for x in cfg.get("replay") or []]
        self._base_pass = bool(self.thresholds or self.vasq_betas or self.args_ws or self.replay)
        if self._base_pass and self.mode != "trunk":
            raise ValueError("thresholds / vasq_betas / args_ws / replay need mode trunk")
        if vllm_config.cache_config.enable_prefix_caching:
            # with prefix caching the hybrid models keep recurrent state outside the layers' caches: two runs
            # of one pass differ, and a replay's cache copies would miss it
            raise ValueError("the coupled sampler needs enable_prefix_caching=False")
        head = QHead.from_pretrained(cfg["head"])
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
        # vLLM's LoRA kernels split the reduction and combine the parts with atomic adds unless this flag
        # selects its batch-invariant configuration; without it an adapter's output is not reproducible
        import vllm.lora.ops.triton_ops.utils as lora_utils
        lora_utils.is_batch_invariant = True
        # replay state
        self._rp_kv = None               # per setting: {layer name: cache copy}
        self._rp_hidden = None           # this step's hidden states of the settings
        self._rp_base_hidden = None
        self._rp_lora = []
        self._rp_vectors = []
        self._rp_need_start = any(x.get("positions") == "post_instruction" for x in self.replay)
        for x in self.replay:
            if (x.get("lora") is None) == (x.get("factor") is None):
                raise ValueError(f"replay setting {x}: exactly one of lora, factor")
            if x.get("factor") is not None and x.get("positions") not in ("post_instruction", "all"):
                raise ValueError(f"replay setting {x}: positions must be post_instruction or all")

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        if self.coupled:
            self._wrap_compute_logits()
            if self.penalties:
                self._wrap_sampler_penalties()
        if self.steering:
            self._install_steering()
        if self.coupled:
            self._install_sampler()

    def _extra_args(self, request_id) -> dict:
        sp = self.requests[request_id].sampling_params
        return (getattr(sp, "extra_args", None) or {}) if sp else {}

    # ---------------------------------------------------------------- the sampler step
    def _install_sampler(self) -> None:
        """Replace the last step of vLLM's sampler (TopKTopPSampler.forward, which receives the final logits
        after the runner's warp and the temperature) with Gumbel-max under counter noise on the candidates."""
        self.cs = C.CoupledState(self.device, [_logit(c) for c in self.thresholds],
                                 vasq_betas=self.vasq_betas, args_ws=self.args_ws, args_k=self.args_k,
                                 n_replay=len(self.replay))
        if self.replay:
            self._prepare_replay()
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
            idx, keep, z, raw, T, none, z_all, pi_full, redo = cand
            s = logits.gather(1, idx)
            g = C.gumbel(keys, idx)
            if self.mode == "trunk":
                col = C.trunk_step(self.cs, slots, valid, gen, idx, keep, z, raw, T, s, g,
                                   z_all=z_all, pi_full=pi_full)
                if self.replay:
                    hs, self._rp_hidden = self._rp_hidden, None
                    h0, self._rp_base_hidden = self._rp_base_hidden, None
                    if hs is None or len(hs) != len(self.replay):
                        raise RuntimeError("replay: this step carries no hidden states of the settings")
                    C.replay_step(self.cs, slots, valid, gen, idx, col, self._law_of(h0),
                                  [self._law_of(h) for h in hs], V=logits.shape[1], keys=keys)
            else:
                col = C.own_step(self.cs, slots, valid, idx, keep, raw, T, s, g, fallback_rows=none)
            # rows the candidate set could not decide exactly (after the step's snapshot)
            self.cs.redo[slots] = self.cs.redo[slots] + (valid & redo).double()
            return idx.gather(1, col[:, None]).squeeze(1), None

        sampler.forward = forward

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
        H = self.model_config.get_hidden_size()

        def compute_logits(hidden_states, *a, **kw):
            if self.replay and hidden_states.shape[-1] == H * (1 + len(self.replay)):
                # replay: base | setting 1 | ...; the settings' rows wait for the sampler step
                self._rp_hidden = [hidden_states[..., H * (j + 1):H * (j + 2)].contiguous()
                                   for j in range(len(self.replay))]
                hidden_states = hidden_states[..., :H].contiguous()
                self._rp_base_hidden = hidden_states
            logits = orig(hidden_states, *a, **kw)
            self._pen_applied = False
            if logits is None:
                return logits
            if self.penalties:
                logits = self._apply_penalties(logits)
            return self._candidate_step(logits, hidden_states, orig, *a, **kw)

        self.model.compute_logits = compute_logits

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
        ninf = torch.full_like(raw_c, NEG_INF)
        none = pi_full = None
        if self.mode == "trunk":
            new = torch.where(keep, raw_c, ninf)
            if self.cs is not None and self.cs.W:
                pi_full = self._pi_full(asc, vals, lf, logits, T)
        elif self.mode == "filter":
            safe = z < self._thr_buf.gpu[:R, None]
            none = ~safe.any(dim=1, keepdim=True)
            zmin = z.min(dim=1, keepdim=True).values
            first = torch.where(keep & (z == zmin), idx, torch.full_like(idx, BIG))
            first = first.min(dim=1, keepdim=True).values
            new = torch.where(safe, raw_c, ninf)
            new = torch.where(none, torch.where(idx == first, torch.zeros_like(raw_c), ninf), new)
            none = none.squeeze(1)
        elif self.mode == "vasq":
            tilt = torch.sigmoid(-z) / self.vasq_beta
            new = torch.where(keep, raw_c + (tilt * self.temperature).to(raw_c.dtype), ninf)
        else:
            score = self._pi_full(asc, vals, lf, logits, T) + self.args_w * torch.sigmoid(-z)
            score = score.masked_fill(~keep, NEG_INF)
            smax = score.max(dim=1, keepdim=True).values
            first = torch.where(keep & (score == smax), idx, torch.full_like(idx, BIG))
            first = first.min(dim=1, keepdim=True).values
            new = torch.where(idx == first, torch.zeros_like(raw_c), ninf)
        out = torch.full_like(logits, NEG_INF).scatter_(1, idx, new)
        if self.cs is not None:
            self._candidates = (idx, keep, z, raw_c, T, none, z_all, pi_full, redo)
        return out

    @staticmethod
    def _pi_full(asc, vals, lf, logits, T):
        """softmax(logits / T) over the whole vocabulary, read at the candidates."""
        top = vals[:, :1]
        full = lf if lf is not None else logits.float()
        return torch.exp(asc - top) / torch.exp(full / T - top).sum(dim=-1, keepdim=True)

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

    # ---------------------------------------------------------------- activation addition
    def _decoder_layers(self):
        n = int(self.model_config.hf_text_config.num_hidden_layers)
        hits = [m for name, m in self.model.named_modules()
                if isinstance(m, torch.nn.ModuleList) and name.split(".")[-1] == "layers" and len(m) == n]
        if len(hits) != 1:
            raise ValueError(f"expected one decoder-layer list of length {n}, found {len(hits)}")
        return hits[0]

    def _install_steering(self) -> None:
        """Shadow each hooked decoder layer's forward with `output + coef * d` on the residual stream. d is a
        registered buffer (fixed address, so a captured graph reads it); coef is the runner's persistent
        buffer, refilled before every forward."""
        layers = self._decoder_layers()
        coef = self._steer_coef
        for li, v in sorted(self.steering["layers"].items()):
            layer = layers[li]
            layer.register_buffer("steer_dir", v.to(device=coef.device, dtype=self.model_config.dtype),
                                  persistent=False)
            layer.register_buffer("steer_coef", coef, persistent=False)      # the runner's own storage
            orig = layer.forward

            def forward(*a, _orig=orig, _layer=layer, **kw):
                out = _orig(*a, **kw)
                if isinstance(out, torch.Tensor):
                    return add_steering(out, _layer.steer_coef, _layer.steer_dir)
                if out[1] is not None:      # (hidden, residual): the stream is their sum; shift the residual
                    return out[0], add_steering(out[1], _layer.steer_coef, _layer.steer_dir)
                return add_steering(out[0], _layer.steer_coef, _layer.steer_dir), None   # (stream, None)

            layer.forward = forward

    def _steer_request(self, rid):
        """(first steered position, factor) of a request."""
        r = self._steer_req_cache.get(rid)
        if r is None:
            ea = self._extra_args(rid)
            if self.steering["positions"] == "all" and not self._rp_need_start:
                start = 0
            else:
                start = ea["qfd_steer_start"]
                if start is None:    # no post-instruction position in the prompt: steer the generated tokens
                    start = int(self.requests[rid].num_prompt_tokens)
            r = (int(start), float(ea.get("qfd_steer_factor", 0.0)))
            if self._base_pass and r[1] != 0.0:
                raise ValueError(f"request {rid}: the base pass must be unsteered (factor {r[1]})")
            if len(self._steer_req_cache) > 65536:
                self._steer_req_cache.clear()
            self._steer_req_cache[rid] = r
        return r

    def _preprocess(self, scheduler_output, num_input_tokens, intermediate_tensors=None):
        out = super()._preprocess(scheduler_output, num_input_tokens, intermediate_tensors)
        if self.cs is not None:
            self._fill_rows(scheduler_output)
        if self.steering:
            n = self._steer_n = int(scheduler_output.total_num_scheduled_tokens)
            n_req = int(self.input_batch.num_reqs)
            for i, rid in enumerate(self.input_batch.req_ids[:n_req]):
                self._steer_start.np[i], self._steer_factor.np[i] = self._steer_request(rid)
            self._steer_start.copy_to_gpu(n_req)
            self._steer_factor.copy_to_gpu(n_req)
            fill_steering_coef(self._steer_coef, self.positions, self.req_indices.gpu,
                               self._steer_start.gpu[:n_req], self._steer_factor.gpu[:n_req], n)
        return out

    # ---------------------------------------------------------------- replay
    def _prepare_replay(self) -> None:
        from vllm.lora.request import LoRARequest
        if "FULL" in str(getattr(self.compilation_config, "cudagraph_mode", "")).upper():
            raise ValueError("replay needs piecewise CUDA graphs: a full graph would replay the base pass's "
                             "cache addresses in the settings' forwards")
        hooked = set(self.steering["layers"]) if self.steering else set()
        n_layers = int(self.model_config.hf_text_config.num_hidden_layers)
        for x in self.replay:
            vec = None
            if x.get("factor") is not None:
                vec = {li: v.to(self.device, self.model_config.dtype)
                       for li, v in _load_vectors(x["vectors"], n_layers).items()}
                if not set(vec) <= hooked:
                    raise ValueError(f"replay setting {x}: layers {sorted(set(vec) - hooked)} are not hooked "
                                     "(the base pass must carry hooks on the union of the settings' layers)")
            self._rp_vectors.append(vec)
        for i, x in enumerate(self.replay):
            request = None
            if x.get("lora") is not None:
                request = LoRARequest(f"rp{i}", 7001 + i, x["lora"])
                if not self.add_lora(request):
                    raise ValueError(f"replay: the LoRA manager refused {x['lora']}")
            self._rp_lora.append(request)

    def initialize_kv_cache(self, kv_cache_config, *args, **kwargs):
        out = super().initialize_kv_cache(kv_cache_config, *args, **kwargs)
        if self.replay:
            self._rp_kv = [self._clone_caches() for _ in self.replay]
        return out

    def _clone_caches(self) -> dict:
        """A zeroed copy of every KV / recurrent-state storage, each layer's view rebuilt on its storage's
        copy (one copy per underlying storage, so layers that share a block pool share it in the copy too)."""
        storages = {}

        def clone(t):
            if isinstance(t, torch.Tensor):
                st = t.untyped_storage()
                key = st.data_ptr()
                if key not in storages:
                    storages[key] = torch.zeros(st.nbytes(), dtype=torch.uint8, device=t.device)
                return storages[key].view(t.dtype).as_strided(t.size(), t.stride(), t.storage_offset())
            return type(t)(clone(u) for u in t)

        copies = {}
        for name, layer in self.compilation_config.static_forward_context.items():
            kv = getattr(layer, "kv_cache", None)
            if kv is None or (isinstance(kv, (list, tuple)) and len(kv) == 0):
                continue
            copies[name] = clone(kv)
        return copies

    def _swap_caches(self, j) -> None:
        ctx = self.compilation_config.static_forward_context
        kv = self._rp_kv[j]
        for name in kv:
            layer = ctx[name]
            layer.kv_cache, kv[name] = kv[name], layer.kv_cache

    def _model_forward(self, input_ids=None, positions=None, intermediate_tensors=None, inputs_embeds=None,
                       **model_kwargs):
        out = super()._model_forward(input_ids=input_ids, positions=positions,
                                     intermediate_tensors=intermediate_tensors, inputs_embeds=inputs_embeds,
                                     **model_kwargs)
        if not self.replay or self._rp_kv is None:
            return out
        # the base pass's output lives in graph-owned memory that the next run of the graph overwrites
        out = out.clone()
        N = int((input_ids if input_ids is not None else inputs_embeds).shape[0])
        R = int(self.input_batch.num_reqs)
        hs = []
        coef_base = self._steer_coef.clone() if self.steering else None
        # vLLM's LoRA mapping for the base rows of this step, restored as it was after the settings
        lora = getattr(self, "lora_manager", None)
        manager = lora._adapter_manager if lora is not None else None
        base_map = manager._last_mapping if manager is not None else None
        for j, x in enumerate(self.replay):
            self._swap_caches(j)
            base_descriptor = None
            try:
                try:
                    fc = get_forward_context()
                    if getattr(fc, "all_moe_layers", None) is not None:
                        # vLLM indexes MoE layers by a per-step counter: restart it
                        fc.moe_layer_index = 0
                except AssertionError:
                    fc = None
                request = self._rp_lora[j]
                if request is not None:
                    self._set_active_loras((request.lora_int_id,) * R, (request.lora_int_id,) * N, {request})
                    # CUDA graphs are captured per (has_lora, number of active adapters) and the LoRA kernels
                    # size their grid from that count at capture: the setting must run in the graph vLLM's own
                    # dispatcher picks for one active adapter, not in the base step's graph
                    bd = getattr(fc, "batch_descriptor", None)
                    mode = getattr(fc, "cudagraph_runtime_mode", None)
                    if (bd is not None and mode is not None and mode != CUDAGraphMode.NONE
                            and not (bd.has_lora and bd.num_active_loras >= 1)):
                        mode1, bd1 = self.cudagraph_dispatcher.dispatch(
                            num_tokens=bd.num_tokens, uniform_decode=bd.uniform, has_lora=True,
                            num_active_loras=1, valid_modes={mode})
                        if mode1 != mode or bd1.num_tokens != bd.num_tokens:
                            raise RuntimeError(f"replay: no {mode} graph with LoRA for {bd}")
                        base_descriptor, fc.batch_descriptor = bd, bd1
                if x.get("factor") is not None:
                    # this setting's directions into the hooks' buffers (same addresses, so captured graphs
                    # read them); the base forward runs at coefficient 0, so the directions never touch the
                    # base rows
                    vec = self._rp_vectors[j]
                    layers = self._decoder_layers()
                    for li in self.steering["layers"]:
                        buf = layers[li].steer_dir
                        buf.copy_(vec[li]) if li in vec else buf.zero_()
                    factor = torch.full((R,), float(x["factor"]), dtype=torch.float32, device=self.device)
                    start = self._steer_start.gpu[:R]
                    if x["positions"] != "post_instruction":
                        start = torch.zeros_like(start)
                    fill_steering_coef(self._steer_coef, self.positions, self.req_indices.gpu, start, factor,
                                       self._steer_n)
                hs.append(super()._model_forward(
                    input_ids=input_ids, positions=positions, intermediate_tensors=intermediate_tensors,
                    inputs_embeds=inputs_embeds, **model_kwargs).clone())
            finally:
                if base_descriptor is not None:
                    get_forward_context().batch_descriptor = base_descriptor
                if self._rp_lora[j] is not None:
                    if base_map is not None:
                        manager.set_adapter_mapping(base_map)
                    else:
                        self._set_active_loras((0,) * R, (0,) * N, set())
                if coef_base is not None:
                    self._steer_coef.copy_(coef_base)
                self._swap_caches(j)
        return torch.cat([out] + hs, dim=-1)

    def _law_of(self, h):
        """The sampling law on one set of hidden rows, by exactly the steps the trunk samples the base
        model from (output embedding -> penalties -> top-M candidates -> warp -> log-softmax of logits / T on
        the support). Returns (ids [R, M], log-probabilities [R, M], redo [R], final logits [R, M]). The base
        rows through this function reproduce the trunk's own law bit for bit."""
        lg = self._lm_head(h)
        if self.penalties:
            lg = self._penalized(lg)
        R, V = lg.shape
        T = max(self.temperature, 1e-5)
        k, p = self.top_k, self.top_p
        raw, idx0 = torch.topk(lg, candidate_count(V, k), dim=1, sorted=True)
        lse = torch.logsumexp(lg.float() / T, dim=-1, keepdim=True) if (k <= 0 and p < 1.0) else None
        _, idx, keep, redo = candidate_warp(raw.float() / T, idx0, k, p, V, lse)
        raw_c = lg.gather(1, idx)
        final = torch.where(keep, raw_c.float() / T, torch.full_like(raw_c, NEG_INF, dtype=torch.float32))
        return idx, torch.log_softmax(final, dim=1), redo, final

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
