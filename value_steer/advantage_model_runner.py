# SPDX-License-Identifier: Apache-2.0
"""Additive-advantage conditioned decoding for vLLM 0.19.1 (spec section 6).

    h_lambda(x)   = 1 + (w-1) V(x),                w = e^lambda
    q_lambda(a|x) proportional to pi(a|x) [ h_lambda(x) + (w-1) A(x,a) ]

Two seams are needed, and they are different from every other runner here:

* `compute_logits` (as in VocabVFDModelRunner) is where the tilt is applied. Because
  q ~ pi * num, the tilt is `log pi + log num`, i.e. still a pure per-row logits transform, so
  spec decode and normal decode both stay correct.

* **The truncation must be OURS, not vLLM's.** pi is the DEPLOYED distribution, so the support
  must be pi's -- but vLLM's sampler warps whatever logits we return, which would re-truncate the
  already-tilted distribution and give q's nucleus instead of pi's, breaking centering (spec
  invariants 1-2). So this runner applies the deployed temperature/top-p ITSELF, using vLLM's own
  apply_top_k_top_p, and requests must be issued with temperature=1.0, top_p=1.0 so the sampler
  does not warp again. `strict` makes that a hard error rather than silent misbehaviour.

* The model forward is wrapped to reach PREFILL positions, because V(x_t0) accumulates across the
  prompt token by token (spec 3) -- compute_logits only ever sees the last prompt position.

Per-sequence state is one scalar V_run, plus the previous step's value-hidden and centering
constant so the realized increment can be applied exactly on the next step without re-running
anything: A(x, a_realized) = W[a] . vh_prev - b_prev.

Diagnostics (spec 7), all per step: clipped probability mass, running min h_lambda, deadlock rate.
"""
from __future__ import annotations

import math
import os

import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from .advantage import lambda_ceiling  # noqa: F401  (exported for callers/tests)
from .value_probe import load_advantage_head


class AdvantageModelRunner(GPUModelRunner):
    """Config: additional_config["advantage"] = {enabled, value_head_path, lam,
    deploy_temperature, deploy_top_p, deploy_top_k, c, clip_a, strict}."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        cfg = dict((vllm_config.additional_config or {}).get("advantage", {}) or {})
        self._cfg = cfg
        self._lam = float(cfg.get("lam", 0.0))
        self._w = math.exp(self._lam)
        self._temp = float(cfg.get("deploy_temperature", 1.0))
        self._top_p = float(cfg.get("deploy_top_p", 1.0))
        self._top_k = int(cfg.get("deploy_top_k", -1))
        self._clip_a = cfg.get("clip_a")
        self._strict = bool(cfg.get("strict", False))
        # serve-side prompt accumulation: on by default so a prompt-region head is served the way
        # it was trained. Off reproduces the old (mismatched) behaviour for an A/B.
        self._serve_prompt_region = bool(cfg.get("serve_prompt_region", True))
        self._head_path = cfg.get("value_head_path")
        self._head = None
        # AAC_NO_ACCUM=1 freezes V_hat at the origin instead of accumulating realized increments.
        self._no_accum = str(cfg.get("no_accum", os.environ.get("AAC_NO_ACCUM", "0"))) == "1"
        self._sigmoid_f = str(cfg.get("sigmoid_f", os.environ.get("AAC_SIGMOID_F", "0"))) == "1"
        self._project = None
        self._c = float(cfg.get("c", 0.0))
        self._installed = False
        self._trained_prompt_region = False
        self._clip_a_prompt = cfg.get("clip_a_prompt")
        self._last_hidden = None
        self._absent: dict[str, int] = {}
        self._prompt_inits = 0
        self._prompt_v_sum = 0.0
        # per-request decode state
        self._v_run: dict[str, float] = {}
        self._prev: dict[str, tuple[torch.Tensor, float]] = {}
        # diagnostics
        self._steps = 0
        self._clipped_sum = 0.0
        self._deadlocks = 0
        self._min_h = float("inf")
        self._commits = 0
        self._drift_sum = 0.0
        self._misaligned = 0

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        if self._head_path and not self._installed:
            # the checkpoint is self-describing (hidden_size/arch/rank) and carries c, the
            # prompt-value origin the running value starts from
            self._head, self._c = load_advantage_head(self._head_path, device=self.device)
            ck = torch.load(self._head_path, map_location="cpu", weights_only=False)
            self._trained_prompt_region = bool(ck.get("prompt_region", False))
            if self._clip_a_prompt is None:
                self._clip_a_prompt = ck.get("clip_a_prompt")
            if self._trained_prompt_region and not self._serve_prompt_region:
                # KNOWN GAP, stated rather than hidden: training accumulates the advantage across
                # the PROMPT (spec 3), so the head expects V(x_t0) = c + sum_{t<t0} A(x_t,a_t).
                # This runner starts every sequence at c, because compute_logits only ever sees the
                # last prompt position -- reproducing the prompt sum needs a model-forward hook over
                # prefill positions (as in PromptCaptureModelRunner). Until that lands, a
                # prompt-region head is served under a train/deploy MISMATCH on its starting value.
                # Heads trained with --no-prompt-region are exactly matched and unaffected.
                msg = ("advantage runner: head was trained WITH the prompt region but inference "
                       "starts V at c (prompt accumulation is not implemented at serve time). "
                       "Its starting value is mismatched; --no-prompt-region heads are exact.")
                if self._strict:
                    raise RuntimeError(msg + " Set strict=false to serve it anyway.")
                print(f"!! WARNING: {msg}", flush=True)
            self._install()

    # ---------------------------------------------------------------- seams
    def _install(self) -> None:
        orig_logits = self.model.compute_logits
        # The head projects through the FROZEN unembedding. `self.model.lm_head` is a
        # ParallelLMHead -- an embedding-like module, so CALLING it does a lookup, not a
        # projection (it raised "size of tensor a (50272) must match ... b (768)"). vLLM's own
        # hidden->vocab map is compute_logits, which is what VocabVFDModelRunner passes too.
        self._project = orig_logits

        # Signature-agnostic: vLLM 0.19.1's *ForCausalLM.compute_logits takes only
        # hidden_states, and injecting a second positional (sampling_metadata) raises
        # "takes 2 positional arguments but 3 were given". Forward exactly what we were handed,
        # matching VocabVFDModelRunner's wrapper.
        def tilted(hidden_states, *a, **kw):
            base = orig_logits(hidden_states, *a, **kw)
            if base is None:                          # non-driver rank: nothing to tilt
                return base
            try:
                # clone first: vLLM may hand back a view into a reused buffer
                return self._tilt(base.clone(), hidden_states)
            except Exception:
                if self._strict:
                    raise
                return base

        self.model.compute_logits = tilted   # type: ignore[method-assign]

        # The prompt region (spec 3) needs EVERY prefill position, but compute_logits only ever
        # sees the last one. Wrapping the model forward reuses the hidden states the prefill
        # already produced -- no second pass through the model.
        orig_fwd = self.model.forward

        def fwd(*a, **kw):
            out = orig_fwd(*a, **kw)
            h = out[0] if isinstance(out, tuple) else out
            self._last_hidden = h if isinstance(h, torch.Tensor) and h.dim() == 2 else None
            return out

        self.model.forward = fwd             # type: ignore[method-assign]
        self._installed = True

    def _warp(self, logits: torch.Tensor) -> torch.Tensor:
        """The DEPLOYED truncation, applied by us so the support is pi's, not q's."""
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
        out = logits / max(self._temp, 1e-5)
        # PER-ROW k/p: vLLM's triton path asserts p.shape[0] == batch_size, so a single-element
        # tensor silently works only for tiny batches (the non-triton fallback) and asserts on real
        # decode batches. Caught by the AAC smoke test, which uses a wide chunk.
        n = out.shape[0]
        k = None if self._top_k <= 0 else torch.full((n,), self._top_k, device=out.device,
                                                     dtype=torch.long)
        p = None if self._top_p >= 1.0 else torch.full((n,), self._top_p, device=out.device,
                                                       dtype=out.dtype)
        if k is None and p is None:
            return out
        return apply_top_k_top_p(out, k, p)

    def _tilt(self, base: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """base [B,V] raw LM logits -> log q_lambda, with pi's own truncation applied first."""
        if self._head is None or self._lam == 0.0:
            return base                                   # lambda = 0 is exactly pi (spec test 5)
        pi = torch.softmax(self._warp(base.float()), dim=-1)          # [B,V], zeros off-support
        # ONE head forward. It runs in fp32 (feature contract) but the frozen projection expects
        # the MODEL's dtype, so only the projection input is cast -- vh itself stays fp32 because
        # the realized increment is computed from it. Clone: compute_logits may return a view into
        # a reused output buffer.
        vh = self._head.value_hidden(hidden.float())                  # [B,H] fp32
        f = self._project(vh.to(hidden.dtype)).float().clone()        # [B,V]
        if self._sigmoid_f:
            # f = Q(s,a) in [0,1] rather than a raw score. Required when f comes from a trained
            # Q head: the tilt numerator is h_x + (w-1)a with h_x = 1 + (w-1)V_hat, so `a` must
            # be in the same PROBABILITY units as V_hat or the two terms are incommensurable.
            f = torch.sigmoid(f)
        b = (pi * f).sum(dim=-1, keepdim=True)                        # full-support centering
        a = f - b
        if self._clip_a is not None:
            a = a.clamp(-float(self._clip_a), float(self._clip_a))

        # Row i of `base` is hidden_states[logits_indices][i] -- ONE row per SAMPLING request
        # (grounded in GPUModelRunner.execute_model). With chunked prefill a request mid-prefill
        # contributes no row, so req_ids and rows can misalign. Getting that wrong is silent and
        # severe: every request would be tilted by another request's running value, and _prev would
        # pair the wrong hidden state with the wrong sequence. Refuse rather than guess -- AAC runs
        # disable chunked prefill so the mapping is 1:1 (see safety_eval's aac branch).
        req_ids = list(getattr(self.input_batch, "req_ids", []) or [])
        if not req_ids:
            # vLLM's startup profiling/warmup forward runs with DUMMY hidden states and no
            # requests. There is nothing to tilt and no running value to attach, so pass through --
            # treating it as a misalignment would abort every strict run at engine init.
            return base
        if self._serve_prompt_region and self._trained_prompt_region and not self._no_accum:
            # seeding writes an ACCUMULATED prompt sum into _v_run; under no_accum the origin is
            # meant to stay fixed, so seeding would quietly reintroduce the thing we removed
            self._seed_prompt_values(req_ids)
        if len(req_ids) != base.shape[0]:
            self._misaligned += 1
            if self._strict:
                raise RuntimeError(
                    f"advantage runner: {len(req_ids)} requests but {base.shape[0]} logits rows. "
                    f"Row->request mapping is ambiguous (chunked prefill?), so the tilt would use "
                    f"the wrong running value per sequence. Disable chunked prefill for AAC runs.")
            return base                      # untilted beats wrongly tilted
        v_x = torch.tensor([[self._v_run.get(r, self._c)] for r in req_ids],
                           device=base.device, dtype=torch.float32)
        h_x = 1.0 + (self._w - 1.0) * v_x
        num = h_x + (self._w - 1.0) * a
        weights = pi * num.clamp(min=0.0)

        self._steps += 1
        self._clipped_sum += float((pi * (-num).clamp(min=0.0)).sum(dim=-1).mean())
        self._min_h = min(self._min_h, float(h_x.min()))
        dead = weights.sum(dim=-1) <= 0
        if bool(dead.any()):
            self._deadlocks += int(dead.sum())
            # spec 6.4: a real state, not a numerical error. Fall back to pi for this step and
            # count it -- exactness is voided for those trajectories, which the rate reports.
            weights[dead] = pi[dead]

        for i, r in enumerate(req_ids):                  # 1:1, asserted above
            self._prev[r] = (vh[i].detach(), float(b[i]))
        # back to the model's dtype: vLLM's sampler consumes these downstream and the base logits
        # it handed us were fp16
        return torch.log(weights.clamp_min(1e-30)).to(base.dtype)

    @torch.no_grad()
    def _seed_prompt_values(self, req_ids) -> None:
        """V(x_t0) = c + sum_{t<t0} A(x_t, a_{t+1}) for any request seen for the first time.

        Uses the hidden states the PREFILL already computed (stashed by the forward wrapper) and
        the request's own prompt tokens, so it costs one extra projection over the prompt -- never
        another pass through the model. Row range per request is query_start_loc[i:i+2], the same
        mapping vLLM uses to build logits_indices.
        """
        # Take-and-clear: the block is valid only for the forward that produced it. Leaving it in
        # place means a step whose forward did not fire the wrapper would seed from a STALE prefill
        # block, indexed by THIS step's query_start_loc -- reading another request's rows with no
        # error anywhere.
        h_all, self._last_hidden = self._last_hidden, None
        if h_all is None:
            return
        qsl = getattr(self, "query_start_loc", None)
        starts = getattr(qsl, "np", None)
        if starts is None:
            return
        tok_cpu = getattr(self.input_batch, "token_ids_cpu", None)
        if tok_cpu is None:
            return
        # the block must cover every row this step's offsets refer to, or the mapping is not ours
        need = int(starts[len(req_ids)]) if len(starts) > len(req_ids) else 0
        if need > h_all.shape[0]:
            self._misaligned += 1
            if self._strict:
                raise RuntimeError(
                    f"advantage runner: prefill block has {h_all.shape[0]} rows but this step's "
                    f"offsets need {need} -- the captured hidden does not belong to this forward.")
            return
        for i, r in enumerate(req_ids):
            lo, hi = int(starts[i]), int(starts[i + 1])
            n = hi - lo
            # Seed on PREFILL only (n > 1 query tokens); a decode step has n == 1 and must keep
            # accumulating. Keying on "not yet seen" instead would be wrong under preemption:
            # vLLM v1 RECOMPUTES a preempted request from scratch, so its running value must be
            # rebuilt from the prompt rather than continued from a stale mid-sequence value.
            if n <= 1:
                self._v_run.setdefault(r, self._c)
                continue
            if hi > h_all.shape[0]:
                self._v_run.setdefault(r, self._c)
                continue
            h = h_all[lo:hi - 1]                                  # states x_0 .. x_{n-2}
            acts = torch.as_tensor(tok_cpu[i, 1:n], device=h.device, dtype=torch.long)
            pi = torch.softmax(self._warp(self._project(h).float()), dim=-1)
            f = self._project(self._head.value_hidden(h.float()).to(h.dtype)).float()
            b = (pi * f).sum(dim=-1)
            a_real = f.gather(1, acts.view(-1, 1)).squeeze(1) - b
            clip = self._clip_a_prompt if self._clip_a_prompt is not None else self._clip_a
            if clip is not None:                       # spec 3: the prompt clip is the TIGHTER one
                a_real = a_real.clamp(-float(clip), float(clip))
            self._v_run[r] = self._c + float(a_real.sum())
            self._prompt_inits += 1
            self._prompt_v_sum += abs(self._v_run[r] - self._c)

    def execute_model(self, *args, **kwargs):
        """Apply each request's REALIZED increment after sampling.

        V is accumulated, never re-predicted (spec invariant 3), so it only advances if the token
        actually sampled is fed back: V <- V + A(x, a). Without this hook the running value stays
        pinned at c for the whole trajectory and the method is inert -- the tilt still perturbs
        logits (h_lambda(x) is constant but A(x,a) varies), so it LOOKS like it works.
        vLLM 0.19.1's ModelRunnerOutput carries req_ids + sampled_token_ids, which is the seam.
        """
        out = super().execute_model(*args, **kwargs)
        if self._installed and self._lam != 0.0:
            try:
                self._commit_sampled(out)
            except Exception:
                if self._strict:
                    raise
        return out

    def _commit_sampled(self, out) -> None:
        reqs = getattr(out, "req_ids", None)
        ids = getattr(out, "sampled_token_ids", None)
        if not reqs or not ids:
            return
        for r, toks in zip(reqs, ids):
            if toks is None or len(toks) == 0:
                continue
            # len > 1 only under spec decode; _prev holds one step, so the first token is applied
            # and the rest are skipped rather than mis-attributed.
            self.commit_token(r, int(toks[0]))
        # Do NOT drop a request merely because it is absent from this step: it may be preempted or
        # simply unscheduled, and dropping it would silently reset its running value to c. Release
        # only after it has been gone for a while -- the state is two floats per sequence, so
        # holding it is cheap and losing it is not.
        live = set(reqs)
        for r in list(self._absent):
            if r in live:
                self._absent.pop(r, None)
        for r in [k for k in self._v_run if k not in live]:
            self._absent[r] = self._absent.get(r, 0) + 1
            if self._absent[r] > 200:
                self._v_run.pop(r, None); self._prev.pop(r, None); self._absent.pop(r, None)

    # ------------------------------------------------------------ bookkeeping
    def commit_token(self, req_id: str, token_id: int) -> None:
        """Apply the realized increment: V <- V + A(x, a). Exact and cheap -- one dot against the
        stored value-hidden, no re-forward."""
        prev = self._prev.pop(req_id, None)
        if prev is None:
            return
        vh, b = prev
        # a single row of the unembedding: a direct .weight read is correct here (no projection)
        raw = float(self.model.lm_head.weight[token_id].float() @ vh)
        a = (1.0 / (1.0 + math.exp(-raw)) if self._sigmoid_f else raw) - b
        if self._clip_a is not None:
            a = max(-float(self._clip_a), min(float(self._clip_a), a))
        if self._no_accum:
            # Do NOT accumulate. sum_gen A is a random walk whose noise swamps its drift:
            # measured on the advantage induced by a WORKING Q head (traj AUC 0.951), per-step
            # |A| is 0.0051 (p99 0.077) but the accumulated sum reaches AUC 0.4961 -- chance --
            # because 0.005*sqrt(200) ~ 0.07 of noise buries a 0.021 separation. VFD works
            # precisely because it compares candidates at ONE step and never sums. The tilt only
            # needs V_hat in C = 1 + (w-1)V_hat, so hold it at the origin and let the per-step
            # advantage do the steering.
            self._commits += 1
            return
        self._v_run[req_id] = self._v_run.get(req_id, self._c) + a
        self._commits += 1
        self._drift_sum += abs(self._v_run[req_id] - self._c)

    def advantage_stats(self) -> dict:
        return {"lam": self._lam, "steps": self._steps,
                "mean_clipped_mass": self._clipped_sum / max(self._steps, 1),
                "deadlock_rate": self._deadlocks / max(self._steps, 1),
                "min_h_lambda": self._min_h if self._steps else None,
                "installed": self._installed,
                "commits": self._commits,
                "misaligned_steps": self._misaligned,
                "trained_prompt_region": self._trained_prompt_region,
                "serve_prompt_region": self._serve_prompt_region,
                "prompt_seeded_requests": self._prompt_inits,
                # mean |V(x_t0) - c|: 0 means the prompt region contributed nothing, i.e. the
                # seeding never fired and V still starts at the constant
                "mean_abs_prompt_v": self._prompt_v_sum / max(self._prompt_inits, 1),
                # mean |V - c| over commits: 0 means the running value never moved, i.e. the
                # accumulation hook is not firing and the head is inert
                "mean_abs_v_drift": self._drift_sum / max(self._commits, 1),
                "tracked_requests": len(self._v_run)}
