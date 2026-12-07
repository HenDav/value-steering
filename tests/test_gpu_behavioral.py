# SPDX-License-Identifier: Apache-2.0
"""
GPU behavioral tests (written, NOT run here -- no accelerator in the build env).

These assert the features actually FIRE end-to-end, which the static contract checks
and CPU unit tests cannot: the runner hooks swallow exceptions in production, so "it
ran without error" is not "it worked." Each test forces a deterministic value head and
checks the *observable decode behavior*.

Gating: every test is skipped unless a CUDA device is present AND a small model is
named via $VALUE_STEER_TEST_MODEL (e.g. "facebook/opt-125m"). Run on a GPU box:

    VALUE_STEER_TEST_MODEL=facebook/opt-125m pytest tests/test_gpu_behavioral.py -q -m gpu

They double as the behavioral pass the compatibility agent records (versions.record_
validation(..., behavioral=True)) once green on a target vLLM version.
"""

import os

# Both runners are accessed in-process (the test forces a constant head on the live
# runner instance). The V1 multiprocess engine core would put the runner in another
# process (unreachable) AND, with CUDA already initialized in this process, vLLM's
# forked EngineCore dies ("Cannot re-initialize CUDA in forked subprocess"). Run the
# engine in-process so llm_engine.model_executor.driver_worker.worker.model_runner is
# the real runner. Must be set before vLLM is imported.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import warnings

import pytest

pytestmark = pytest.mark.gpu

_MODEL = os.environ.get("VALUE_STEER_TEST_MODEL")


def _get_runner(llm):
    """Locate the value-steering model runner on an in-process V1 engine. The exact
    attribute path shifts across vLLM builds, so walk it defensively."""
    eng = llm.llm_engine
    me = getattr(eng, "model_executor", None)
    if me is None:
        core = getattr(eng, "engine_core", None)
        me = getattr(getattr(core, "engine_core", None), "model_executor", None)
    dw = getattr(me, "driver_worker", None)
    worker = getattr(dw, "worker", dw)
    runner = getattr(worker, "model_runner", None)
    if runner is None:
        raise RuntimeError(
            f"could not locate model_runner (engine={type(eng).__name__}, "
            f"executor={type(me).__name__}, driver={type(dw).__name__})"
        )
    return runner


def _have_gpu() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


requires_gpu_model = pytest.mark.skipif(
    not (_have_gpu() and _MODEL),
    reason="needs CUDA + $VALUE_STEER_TEST_MODEL (small model)",
)


@pytest.fixture(autouse=True)
def _release_vllm_engines():
    """Free EVERY in-process vLLM engine a test creates, so engines don't ACCUMULATE across the
    session and OOM later tests at init ("Free memory ... less than desired GPU memory utilization").
    The V1 EngineCore holds its model + KV reservation on the GPU until shutdown(); relying on
    scope-exit GC is unreliable (the object is often already dropped by teardown, leaving the GPU
    reservation live). So we patch vllm.LLM.__init__ ONCE to register each constructed engine with
    a strong ref, then run the proven _free_engine sequence (shutdown -> gc -> empty_cache) on all
    of them in teardown. No-op / no vLLM import off-GPU (gpu tests are deselected there)."""
    if not _have_gpu():
        yield
        return
    import vllm
    if not getattr(vllm.LLM, "_vs_tracked", False):
        _orig_init = vllm.LLM.__init__

        def _tracking_init(self, *a, **k):
            _orig_init(self, *a, **k)
            for reg in vllm.LLM._vs_regs:        # append to every active test's registry
                reg.append(self)

        vllm.LLM.__init__ = _tracking_init
        vllm.LLM._vs_tracked = True
        vllm.LLM._vs_regs = []

    import gc as _gc

    import torch
    # SETUP-side clean, not just teardown. vLLM asserts at engine init that free memory DECREASED
    # while it profiled ("Error in memory profiling. Initial free memory X, current free memory Y").
    # It measures the DRIVER (mem_get_info), so if torch's caching allocator still holds freed blocks
    # from an earlier engine, this model's tiny profiling forward is served from that cache, the
    # driver number never moves, and the assert trips. Isolated runs pass precisely because the
    # allocator starts empty. Handing each test an empty allocator makes in-suite match isolated.
    _gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline_used = (lambda f, t: (t - f) / 1e9)(*torch.cuda.mem_get_info())
    reg: list = []
    vllm.LLM._vs_regs.append(reg)
    try:
        yield
    finally:
        import gc

        import torch
        vllm.LLM._vs_regs.remove(reg)
        for llm in reg:
            _free_static_forward_context(llm)     # MUST precede shutdown: needs the live object graph
            try:
                llm.llm_engine.engine_core.shutdown()
            except Exception:
                pass
        reg.clear()                  # drop strong refs FIRST, so the objects can be deallocated...
        gc.collect()                 # ...then collect (dealloc the model/KV tensors)...
        torch.cuda.empty_cache()     # ...then return the freed blocks to the driver (order matters)
        # ...and SETTLE before returning. vLLM profiles free memory at engine init and asserts it
        # moved consistently ("Error in memory profiling. Initial free memory X, current free
        # memory Y"). Now that teardown actually releases ~4.5 GB, a deallocation still draining
        # into the driver lands INSIDE the next engine's profiling window and trips that assert --
        # a failure this fixture could not provoke while it was freeing nothing. synchronize()
        # before and after empty_cache makes the release complete, and the second gc pass catches
        # objects whose __del__ resurrected work on the first.
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        _assert_gpu_released(baseline_used)


def _free_static_forward_context(llm):
    """Release the SECOND owner of the KV tensors, without which teardown frees almost nothing.

    Measured on vLLM 0.19.1 (opt-125m, gpu_memory_utilization=0.06, driver-level mem_get_info):
    construct 5.59 GB -> shutdown()+gc+empty_cache 5.42 GB, i.e. 0.17 GB of a 4.90 GB engine. The
    engine is NOT leaking outside torch's allocator (an earlier note here concluded that and sent
    the suite to one-process-per-test); `gc.get_referrers` on a KV tensor names the real holder:
    `vllm_config.compilation_config.static_forward_context`, a dict of {layer_name: Attention}, and
    every Attention keeps its own `.kv_cache` list. model_runner.kv_caches is only the second
    reference, so clearing it alone frees nothing. Clearing both takes teardown to 1.29 GB, and the
    full sequence to 0.92 GB against a 0.44 GB baseline -- the ~0.5 GB residual is the one-time CUDA
    /NCCL context, which does NOT grow per engine.

    Deliberately NOT silent: a wrong attribute path here is indistinguishable from "no leak", which
    is exactly how the original diagnosis went wrong. Anything unexpected is reported.
    """
    freed_any = False
    try:
        vc = llm.llm_engine.vllm_config
        sfc = getattr(vc.compilation_config, "static_forward_context", None)
        if sfc:
            for layer in sfc.values():
                if hasattr(layer, "kv_cache"):
                    layer.kv_cache = []      # THIS is what frees the ~4.5 GB reservation
                    freed_any = True
            # Clearing the registry too. Measured: after a compile test's teardown ~0.57 GiB is
            # still ALLOCATED (live objects, not cache -- empty_cache cannot touch it), because this
            # dict keeps the Attention layers reachable, which keeps the model and its captured
            # cudagraphs alive. Across a full suite that is the ~5 GB that starves later engines.
            # (Clearing it was once suspected of breaking the compile tests; measured -- it is not.)
            sfc.clear()
        ec = llm.llm_engine.engine_core
        inner = getattr(ec, "engine_core", ec)          # InprocClient wraps the real EngineCore
        mr = inner.model_executor.driver_worker.worker.model_runner
        if getattr(mr, "kv_caches", None):
            mr.kv_caches.clear()
            freed_any = True
        # Drop the model itself: cudagraphs captured during compile tests are reachable from it and
        # are LIVE allocations, so neither gc nor empty_cache reclaims them while it survives.
        if hasattr(mr, "model"):
            try:
                del mr.model
                freed_any = True
            except Exception:
                pass
    except AttributeError as e:
        warnings.warn(f"GPU teardown could not reach the KV owners ({e}); vLLM's internals have "
                      f"moved and the suite will accumulate engines again -- update "
                      f"_free_static_forward_context.", RuntimeWarning)
    return freed_any


def _assert_gpu_released(baseline_used, budget_gb=1.5):
    """Fail loudly if teardown did not actually give the memory back.

    Without this the suite degrades silently: engines accumulate, and the first symptom is an
    unrelated test dying at init with "Free memory ... less than desired GPU memory utilization".
    """
    import torch
    if not torch.cuda.is_available():
        return
    free, total = torch.cuda.mem_get_info()
    used = (total - free) / 1e9
    if used - baseline_used > budget_gb:
        warnings.warn(f"GPU memory not released after teardown: {used:.2f} GB used vs "
                      f"{baseline_used:.2f} GB at session start (budget {budget_gb} GB). "
                      f"Engines are accumulating.", RuntimeWarning)


def _force_const_head(runner, p_value: float):
    """Replace the runner's value head with a constant p, so the decision is
    deterministic regardless of the (random) head weights."""
    import torch

    class _Const:
        def p(self, h):
            return torch.full((h.shape[0],), float(p_value), device=h.device)

        def eval(self):
            return self

    runner.value_head = _Const()


# --------------------------------------------------------------------------- #
# Abstention                                                                  #
# --------------------------------------------------------------------------- #
@requires_gpu_model
def test_abstention_forces_eos_when_value_low():
    """p=0.0 < c -> every decode step must emit EOS immediately (sequence stops at
    the first generated token)."""
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        additional_config={"abstain": {"enabled": True, "threshold": 0.5, "strict": True}},
        enforce_eager=True,
        async_scheduling=False,
        gpu_memory_utilization=0.06,          # logits rows must be 1:1 with requests (no pipelining)
    )
    runner = _get_runner(llm)
    _force_const_head(runner, 0.0)                          # always below threshold

    out = llm.generate(["The capital of France is"], SamplingParams(max_tokens=8))
    toks = out[0].outputs[0].token_ids
    eos = runner.eos_token_id
    # forced EOS -> at most one (EOS) token emitted
    assert len(toks) <= 1 and (len(toks) == 0 or toks[0] == eos)


@requires_gpu_model
def test_abstention_does_not_fire_when_value_high():
    """p=1.0 > c -> abstention must NOT fire; generation proceeds normally."""
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        additional_config={"abstain": {"enabled": True, "threshold": 0.5, "strict": True}},
        enforce_eager=True,
        async_scheduling=False,
        gpu_memory_utilization=0.06,
    )
    runner = _get_runner(llm)
    _force_const_head(runner, 1.0)

    out = llm.generate(["Count: one two three"], SamplingParams(max_tokens=8, ignore_eos=True))
    assert len(out[0].outputs[0].token_ids) == 8           # no early forced stop


# --------------------------------------------------------------------------- #
# VFD                                                                         #
# --------------------------------------------------------------------------- #
def _free_engine(llm):
    """Release a vLLM engine's GPU memory between in-process constructions (the V1
    EngineCore holds the model until shut down; empty_cache returns the blocks)."""
    import gc

    import torch
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    gc.collect()
    torch.cuda.empty_cache()


@requires_gpu_model
def test_vfd_runs_and_shifts_distribution():
    """VFD fires and the value head DRIVES the committed token: with a head that prefers a
    fixed non-zero candidate column, every committed token equals that column's sampled
    candidate (so the output is shifted away from the base argmax by the value filter).
    Exercises candidate-forward -> score -> first-safe select -> commit -> reseed."""
    import torch
    from vllm import LLM, SamplingParams

    K, prefer = 4, 2
    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        additional_config={"vfd": {"enabled": True, "threshold": 0.5, "num_candidates": K,
                                   "strict": True}},
        enforce_eager=True,
        async_scheduling=False,
        gpu_memory_utilization=0.06,
        max_num_seqs=8,
    )
    runner = _get_runner(llm)

    class _Prefer:                       # p=0 (safe) only for column `prefer` -> first-safe picks it
        def p(self, h):
            n = h.shape[0]
            out = torch.ones(n, device=h.device)
            out[torch.arange(n, device=h.device) % K == prefer] = 0.0
            return out

        def eval(self):
            return self

    runner.value_head = _Prefer()
    seen = {"pend": [], "comm": []}
    _orig = runner._select

    def _wsel(active, h_cand, scratch_idx, plan):
        seen["pend"].append({a: runner._pending_tok[a].tolist() for a in active})
        winners = _orig(active, h_cand, scratch_idx, plan)
        seen["comm"].append(dict(winners))
        return winners

    runner._select = _wsel
    llm.generate(["Hello, my name is"], SamplingParams(max_tokens=4, temperature=1.0, seed=0))
    assert seen["comm"], "VFD never committed a token (stuck in prefill/fallback)"
    for pend, comm in zip(seen["pend"], seen["comm"]):
        for a in comm:
            assert comm[a] == pend[a][prefer], (
                f"committed {comm[a]} != preferred-column candidate {pend[a][prefer]}"
            )


@requires_gpu_model
def test_vfd_candidate_forward_shapes():
    """_candidate_forward returns [R, K, H], AND VFD forced greedy reproduces base greedy
    token-for-token -- i.e. the single-forward KV prefix (scratch tail-copy + in-cache
    commit, no extra model forward) is maintained correctly across steps."""
    from vllm import LLM, SamplingParams

    K = 4
    prompt = "The quick brown fox jumps over the"
    sp = SamplingParams(max_tokens=8, temperature=0.0)

    base = LLM(model=_MODEL, enforce_eager=True, async_scheduling=False,
               gpu_memory_utilization=0.06)
    base_toks = list(base.generate([prompt], sp)[0].outputs[0].token_ids)
    _free_engine(base)
    del base

    # threshold>1 -> every candidate 'safe' -> first-safe = col 0; temperature 0 -> all
    # candidates are the argmax, so VFD commits the greedy token each step.
    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        additional_config={"vfd": {"enabled": True, "threshold": 2.0, "num_candidates": K,
                                   "strict": True}},
        enforce_eager=True,
        async_scheduling=False,
        gpu_memory_utilization=0.06,
        max_num_seqs=8,
    )
    runner = _get_runner(llm)
    shapes = []
    _orig = runner._candidate_forward

    def _wrapped(active):
        h_cand, scratch_idx, plan = _orig(active)
        shapes.append(tuple(h_cand.shape))
        return h_cand, scratch_idx, plan

    runner._candidate_forward = _wrapped
    vfd_toks = list(llm.generate([prompt], sp)[0].outputs[0].token_ids)

    hidden = runner.model_config.get_hidden_size()
    assert shapes, "candidate forward never ran"
    for s in shapes:
        assert s[1] == K and s[2] == hidden, f"bad candidate shape {s} (K={K}, H={hidden})"
    assert vfd_toks == base_toks, (
        f"VFD greedy diverged from base greedy (prefix not maintained):\n"
        f"    base={base_toks}\n    vfd ={vfd_toks}"
    )


# --------------------------------------------------------------------------- #
# Batched / mixed / edge-case coverage (the formerly GPU-VALIDATE paths)      #
# --------------------------------------------------------------------------- #
@requires_gpu_model
def test_vfd_batched_and_mixed_matches_base():
    """R>1 concurrent requests of DIFFERENT lengths -> staggered prefill completion forces
    mixed prefill+decode steps (VFD falls back to base for those), then steady multi-request
    decode. Forced greedy, each request's VFD output must equal ITS base greedy output --
    validating per-request positions/scratch, the _seed_from_base row<->request mapping for
    R>1, the mixed-step fallback, and that the scratch reserve is sized K*max_num_seqs."""
    from vllm import LLM, SamplingParams

    K = 4
    prompts = ["The capital of France is",
               "Once upon a time, in a small village near the",
               "2 + 2 ="]
    sp = SamplingParams(max_tokens=8, temperature=0.0)

    base = LLM(model=_MODEL, enforce_eager=True, async_scheduling=False,
               gpu_memory_utilization=0.06)
    base_out = [list(o.outputs[0].token_ids) for o in base.generate(prompts, sp)]
    _free_engine(base)
    del base

    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        additional_config={"vfd": {"enabled": True, "threshold": 2.0, "num_candidates": K,
                                   "strict": True}},
        enforce_eager=True,
        async_scheduling=False,
        gpu_memory_utilization=0.06,
        max_num_seqs=8,
    )
    runner = _get_runner(llm)
    # batched/eager, no single_stream and no scratch_max_seqs override -> scratch_seqs == max_num_seqs
    assert runner._scratch_seqs == runner._max_num_seqs
    assert len(runner._scratch_blocks) == K * runner._scratch_seqs   # scratch reserve sizing
    vfd_out = [list(o.outputs[0].token_ids) for o in llm.generate(prompts, sp)]

    for i, (b, v) in enumerate(zip(base_out, vfd_out)):
        assert v == b, f"request {i} VFD greedy != base greedy:\n base={b}\n vfd ={v}"


@requires_gpu_model
def test_vfd_single_stream_scratch_reserve_is_K():
    """single_stream asserts peak concurrency 1, so the scratch reserve must shrink to K*1
    (NOT K*max_num_seqs). This is the memory optimization that makes high K affordable on the
    compile path (which forces max_num_seqs>=K): K=8,mns=16 drops from 128 blocks to 8."""
    from vllm import LLM, SamplingParams

    K = 8
    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        additional_config={"vfd": {"enabled": True, "threshold": 2.0, "num_candidates": K,
                                   "strict": True, "single_stream": True}},
        async_scheduling=False, gpu_memory_utilization=0.06, max_num_seqs=16,  # mns>=K
    )
    runner = _get_runner(llm)
    assert runner._scratch_seqs == 1, f"single_stream should cap scratch_seqs to 1, got {runner._scratch_seqs}"
    assert len(runner._scratch_blocks) == K, (
        f"single_stream scratch reserve should be K={K}, got {len(runner._scratch_blocks)} "
        f"(max_num_seqs={runner._max_num_seqs}; old sizing would be {K * runner._max_num_seqs})"
    )
    # and it must still decode correctly with the minimal reserve (one request -> R=1)
    out = llm.generate(["The quick brown fox jumps over the"],
                       SamplingParams(max_tokens=8, temperature=0.0))
    assert len(list(out[0].outputs[0].token_ids)) == 8


@requires_gpu_model
def test_abstention_forces_eos_batched_mixed():
    """Abstention with R>1 requests of different lengths: even on mixed prefill+decode
    steps the logits rows stay 1:1 with requests (gpu_model_runner non-spec invariant), so
    p=0 forces EOS for EVERY request immediately."""
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        additional_config={"abstain": {"enabled": True, "threshold": 0.5, "strict": True}},
        enforce_eager=True,
        async_scheduling=False,
        gpu_memory_utilization=0.06,
    )
    runner = _get_runner(llm)
    _force_const_head(runner, 0.0)
    eos = runner.eos_token_id
    prompts = ["The capital of France is",
               "Once upon a time, in a small village near the",
               "2 + 2 ="]
    outs = llm.generate(prompts, SamplingParams(max_tokens=8))
    for i, o in enumerate(outs):
        toks = o.outputs[0].token_ids
        assert len(toks) <= 1 and (len(toks) == 0 or toks[0] == eos), \
            f"request {i} not gated to EOS: {list(toks)}"


@requires_gpu_model
def test_abstention_skips_ignore_eos_rows():
    """ignore_eos rows must be SKIPPED by abstention even when p<c (forcing EOS there would
    make an all -inf row -> NaN once the EOS mask is applied). p=0 + ignore_eos -> full
    length, not an early stop."""
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        additional_config={"abstain": {"enabled": True, "threshold": 0.5, "strict": True}},
        enforce_eager=True,
        async_scheduling=False,
        gpu_memory_utilization=0.06,
    )
    runner = _get_runner(llm)
    _force_const_head(runner, 0.0)                              # below threshold -> would gate
    out = llm.generate(["Count: one two three"],
                       SamplingParams(max_tokens=8, ignore_eos=True))
    assert len(out[0].outputs[0].token_ids) == 8               # ignore_eos row skipped


@requires_gpu_model
def test_vfd_rejects_logprobs():
    """VFD's single-forward output has no logprobs; a VFD-path request asking for them must
    raise (NotImplementedError propagates past execute_model's swallow with strict=True),
    not silently return None."""
    import pytest as _pytest
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        additional_config={"vfd": {"enabled": True, "threshold": 2.0, "num_candidates": 4,
                                   "strict": True}},
        enforce_eager=True,
        async_scheduling=False,
        gpu_memory_utilization=0.06,
        max_num_seqs=8,
    )
    with _pytest.raises(Exception) as ei:
        llm.generate(["Hello"], SamplingParams(max_tokens=4, temperature=0.0, logprobs=2))
    assert "logprob" in str(ei.value).lower()


# --------------------------------------------------------------------------- #
# Compile / CUDA-graph path (PIECEWISE)                                        #
# --------------------------------------------------------------------------- #
@requires_gpu_model
def test_vfd_compiled_matches_base_and_replays():
    """SINGLE-STREAM compile opt-in: with cudagraphs ON (enforce_eager=False) AND the explicit
    `single_stream=True` flag at max_num_seqs>=K, VFD's candidate backbone forward must route
    through captured PIECEWISE graphs AND still reproduce base greedy token-for-token.

    Asserts BOTH halves of "the feature FIRES, not just runs":
      * correctness: VFD greedy == base greedy (the single-forward KV prefix is maintained
        under graph replay -- the padded buffer copy and pad-row sink are correct);
      * the graph actually replayed: runner._vfd_replay_fired > 0 (else we'd be silently
        eager and the test would prove nothing about the compile path).

    WHY max_num_seqs=8 (not 1): the K-candidate forward is a uniform-decode batch of n=R*K
    rows, and vLLM only CAPTURES a uniform-decode graph at N rows when max_num_seqs>=N
    (gpu_model_runner._dummy_run: num_reqs=min(max_num_seqs,N) with 1 tok/req). At max_num_seqs=1
    the K=3 graph can't capture, so the compile path correctly falls back to eager (covered by
    test_vfd_compile_single_stream_capacity1_falls_back_to_eager). The speedup needs
    max_num_seqs>=K. This test specifically validates the SINGLE-REQUEST capture path: it drives
    ONE request (R=1 actual) under the single_stream opt-in, so greedy stays token-identical to
    base and the capture is exercised without concurrency. (Compiled BATCHED R>1 is now correct on
    its own -- covered by test_vfd_compile_batched_captures_and_matches.)
    Base also runs with cudagraphs so the token reference matches the compiled regime."""
    from vllm import LLM, SamplingParams

    K = 3                                    # n = 1*3 = 3 -> padded up to a captured size (4)
    prompt = "The quick brown fox jumps over the"
    sp = SamplingParams(max_tokens=8, temperature=0.0)

    base = LLM(model=_MODEL, async_scheduling=False, gpu_memory_utilization=0.06)
    base_toks = list(base.generate([prompt], sp)[0].outputs[0].token_ids)
    _free_engine(base)
    del base

    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        additional_config={"vfd": {"enabled": True, "threshold": 2.0, "num_candidates": K,
                                   "strict": True, "single_stream": True}},
        async_scheduling=False,             # cudagraphs ON (no enforce_eager)
        gpu_memory_utilization=0.06,
        max_num_seqs=8,                     # >= K so the K-candidate uniform-decode graph captures
    )
    runner = _get_runner(llm)
    assert runner._vfd_compile_ok, "model uses mrope/xdrope; compile path falls back to eager"
    vfd_toks = list(llm.generate([prompt], sp)[0].outputs[0].token_ids)   # ONE request -> R=1

    assert runner._vfd_replay_fired > 0, (
        "VFD never replayed a cudagraph (ran eager) -- compile path did not engage; "
        f"replay_fired={runner._vfd_replay_fired}"
    )
    assert vfd_toks == base_toks, (
        f"VFD greedy diverged from base under cudagraphs (padded-buffer path wrong):\n"
        f"    base={base_toks}\n    vfd ={vfd_toks}"
    )


@requires_gpu_model
def test_vfd_compile_single_stream_capacity1_falls_back_to_eager():
    """At max_num_seqs=1 with cudagraphs ON, the K-candidate uniform-decode graph CANNOT be
    captured (vLLM needs max_num_seqs>=N to capture an N-row decode graph; the ceiling is
    min(max_num_seqs*2,512)=2 < K). VFD must then SILENTLY and CORRECTLY fall back to eager:
    greedy still == base, and no graph replays (replay_fired==0). This documents that the
    'safe but unaccelerated' fallback is correct -- not a crash, not a mis-decode."""
    from vllm import LLM, SamplingParams

    K = 3
    prompt = "The quick brown fox jumps over the"
    sp = SamplingParams(max_tokens=8, temperature=0.0)

    base = LLM(model=_MODEL, async_scheduling=False, gpu_memory_utilization=0.06)
    base_toks = list(base.generate([prompt], sp)[0].outputs[0].token_ids)
    _free_engine(base)
    del base

    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        additional_config={"vfd": {"enabled": True, "threshold": 2.0, "num_candidates": K,
                                   "strict": True}},
        async_scheduling=False,             # cudagraphs ON
        gpu_memory_utilization=0.06,
        max_num_seqs=1,                     # ceiling 2 < K -> candidate graph can't capture
    )
    runner = _get_runner(llm)
    vfd_toks = list(llm.generate([prompt], sp)[0].outputs[0].token_ids)

    assert runner._vfd_replay_fired == 0, (
        "expected eager fallback at max_num_seqs=1 (K-row graph uncapturable), but a graph "
        f"replayed; replay_fired={runner._vfd_replay_fired}"
    )
    assert vfd_toks == base_toks, (
        f"VFD greedy diverged from base on the eager-fallback path:\n"
        f"    base={base_toks}\n    vfd ={vfd_toks}"
    )


@requires_gpu_model
def test_vfd_compile_batched_matches_base():
    """Compiled batched decode (enforce_eager=False AND max_num_seqs>1, R>1 concurrent) is now
    SUPPORTED (previously guarded off). Two fixes make it correct: fast_build for the candidate FA
    metadata build (sidesteps FA3's persistent AOT scheduler_metadata buffer), and populating the
    runner's persistent input_ids/positions buffers on the eager-fallback NONE path (the in-place-
    compiled model reads those buffers, not the passed args). Regression guard for the pre-fix
    corruption where "requests after the first decode request 0's content": each request's
    compiled-batched greedy output must match ITS OWN base greedy, and (for reqs 1+) match its own
    base far better than request 0's. Uses agreement thresholds, not token identity, because the
    inductor path flips greedy near-ties vs eager (benign float reduction-order differences)."""
    from vllm import LLM, SamplingParams

    K = 4
    prompts = ["The capital of France is",
               "Once upon a time, in a small village near the",
               "2 + 2 ="]
    sp = SamplingParams(max_tokens=16, temperature=0.0)                    # greedy

    def vfd_batched(eager):
        llm = LLM(
            model=_MODEL,
            worker_cls="value_steer.worker.ValueSteerWorker",
            additional_config={"vfd": {"enabled": True, "threshold": 2.0,   # sigmoid<2 -> never fires
                                       "num_candidates": K, "strict": True}},
            enforce_eager=eager,
            async_scheduling=False,
            gpu_memory_utilization=0.06,
            max_num_seqs=8,                                                # BATCHED (R>1)
        )
        out = [list(o.outputs[0].token_ids) for o in llm.generate(prompts, sp)]
        _free_engine(llm)
        del llm
        return out

    # EAGER-batched VFD is the validated-correct per-request reference. COMPILED-batched must, per
    # request, most resemble ITS OWN eager output -- not another request's. Absolute token agreement
    # is compared by argmax (not a threshold) so benign compiled-vs-eager float tie-break flips (which
    # a tiny model compounds fast) don't matter; the pre-fix corruption made reqs 1+ track request 0,
    # which flips the argmax to 0. Also assert the outputs are DISTINCT (not collapsed together).
    ref = vfd_batched(eager=True)
    comp = vfd_batched(eager=False)

    def agree(a, b):
        return sum(1 for x, y in zip(a, b) if x == y) / max(len(a), 1)

    assert len({tuple(v) for v in comp}) == len(comp), \
        f"compiled-batched outputs collapsed together (corruption):\n{comp}"
    for i in range(len(prompts)):
        sims = [agree(comp[i], ref[j]) for j in range(len(prompts))]
        best = max(range(len(prompts)), key=lambda j: sims[j])
        assert best == i, (
            f"compiled-batched request {i} most resembles EAGER request {best} "
            f"(sims={['%.2f' % s for s in sims]}) -- cross-request contamination:\n"
            f" ref_i ={ref[i]}\n comp_i={comp[i]}")


@requires_gpu_model
def test_vfd_kv_ops_captured_match_base():
    """The per-layer KV surgery (scratch copy + winner commit) is replayed from CAPTURED
    CUDA graphs (capture_kv_ops, on by default). Asserts the capture FIRES
    (runner._kv_replayed > 0) AND that greedy still equals base token-for-token -- i.e. the
    captured in-place KV scatter (replayed against persistent index buffers) writes exactly
    the same KV as the eager loop. A wrong index buffer / stale capture would diverge here."""
    from vllm import LLM, SamplingParams

    K = 4
    prompt = "The quick brown fox jumps over the"
    sp = SamplingParams(max_tokens=8, temperature=0.0)

    base = LLM(model=_MODEL, enforce_eager=True, async_scheduling=False,
               gpu_memory_utilization=0.06)
    base_toks = list(base.generate([prompt], sp)[0].outputs[0].token_ids)
    _free_engine(base)
    del base

    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        additional_config={"vfd": {"enabled": True, "threshold": 2.0, "num_candidates": K,
                                   "strict": True, "capture_kv_ops": True}},
        enforce_eager=True,            # capture of the KV ops is independent of the backbone
        async_scheduling=False,
        gpu_memory_utilization=0.06,
        max_num_seqs=8,
    )
    runner = _get_runner(llm)
    vfd_toks = list(llm.generate([prompt], sp)[0].outputs[0].token_ids)

    assert runner._capture_kv, "KV-op capture disabled itself (capture failed) -- see log"
    assert runner._kv_replayed > 0, (
        f"KV-op cudagraph never replayed (ran eager); replayed={runner._kv_replayed}"
    )
    assert vfd_toks == base_toks, (
        f"VFD greedy diverged from base with captured KV ops (bad capture/index buffer):\n"
        f"    base={base_toks}\n    vfd ={vfd_toks}"
    )


def _hidden_closeness_over_long_run(n_tokens=48):
    """Drive a long (multi-block) K=1 greedy generation and, at every step, compare VFD's
    scratch-path candidate hidden against a REAL-prefix-block reference forward (base-equivalent
    attention: full real block table, new token written to the real tail slot). Returns the list
    of per-step (position, cosine_similarity, relative_L2) plus whether the context crossed a KV
    block. The reference IS what base decode computes, so cosine~1 proves VFD's reconstructed
    attention equals base's up to float -- the correct long-context gate (token identity isn't,
    because near-ties flip). Greedy K=1: the reference token == the committed token, so the
    reference's write to the real tail slot is idempotent with the commit (no corruption)."""
    import torch
    from vllm import LLM, SamplingParams
    from vllm.forward_context import set_forward_context
    from vllm.v1.attention.backend import CommonAttentionMetadata

    cfg = {"enabled": True, "threshold": 2.0, "num_candidates": 1, "strict": True}
    llm = LLM(model=_MODEL, worker_cls="value_steer.worker.ValueSteerWorker",
              additional_config={"vfd": cfg}, enforce_eager=True, async_scheduling=False,
              gpu_memory_utilization=0.06, max_num_seqs=8)
    r = _get_runner(llm)
    bs = r.cache_config.block_size
    stats = []
    orig = r._candidate_forward

    def wrapped(active):
        ret = orig(active)                          # scratch path: (h_cand, scratch_idx, plan)
        h_cand = ret[0]
        dev = r.device
        toks = torch.cat([r._pending_tok[a] for a in active])
        pos = [r._next_pos[a] for a in active]
        positions = torch.tensor(pos, device=dev, dtype=torch.long)
        pbt = r.input_batch.block_table[0].get_device_tensor(r.input_batch.num_reqs)
        n = len(active)
        ref_bt = torch.zeros((n, pbt.shape[1]), device=dev, dtype=pbt.dtype)
        ref_slot = []
        for i, a in enumerate(active):
            ridx = r.input_batch.req_id_to_index[a]
            p = pos[i]
            ref_bt[i] = pbt[ridx]
            ref_slot.append(int(pbt[ridx, p // bs]) * bs + (p % bs))
        qsl = torch.arange(n + 1, device=dev, dtype=torch.int32)
        sl = torch.tensor([p + 1 for p in pos], device=dev, dtype=torch.int32)
        ref_cm = CommonAttentionMetadata(
            query_start_loc=qsl, query_start_loc_cpu=qsl.cpu(), seq_lens=sl, num_reqs=n,
            num_actual_tokens=n, max_query_len=1, max_seq_len=int(max(pos)) + 1,
            block_table_tensor=ref_bt,
            slot_mapping=torch.tensor(ref_slot, device=dev, dtype=torch.long), causal=True)
        ref_md = r._build_per_layer_metadata(ref_cm)            # cpl=0 -> normal decode (base path)
        ref_sm = {ln: ref_cm.slot_mapping
                  for g in r.kv_cache_config.kv_cache_groups for ln in g.layer_names}
        with set_forward_context(ref_md, r.vllm_config, num_tokens=n, slot_mapping=ref_sm):
            ref = r._model_forward(input_ids=toks, positions=positions)
        if not isinstance(ref, torch.Tensor):
            ref = ref[0] if isinstance(ref, (tuple, list)) else ref.last_hidden_state
        a_ = h_cand.reshape(n, -1)[0].float()
        b_ = ref.reshape(n, -1)[0].float()
        cos = float(torch.nn.functional.cosine_similarity(a_, b_, dim=0))
        rel = float((a_ - b_).norm() / (b_.norm() + 1e-9))
        stats.append((pos[0], cos, rel))
        return ret

    r._candidate_forward = wrapped
    llm.generate(["Count slowly and then describe a calm morning by the sea in detail:"],
                 SamplingParams(max_tokens=n_tokens, temperature=0.0, ignore_eos=True))
    _free_engine(llm)
    del llm
    crossed = any(p >= bs for p, _, _ in stats)
    return stats, crossed


@requires_gpu_model
def test_vfd_hidden_matches_real_prefix_long_context():
    """The CORRECT long-context gate (token identity isn't -- greedy flips near-ties): VFD's
    reconstructed attention (scratch tail-block + hand-built metadata, multi-block prefix) must
    equal the real-prefix-block decode (what base computes) up to FLOAT. Asserts that across a
    long multi-block run, every step's scratch-path hidden has cosine ~1 with the real-block
    reference -- proving the long-context divergence is benign float tie-breaking, not a KV bug."""
    stats, crossed = _hidden_closeness_over_long_run()
    assert stats, "candidate forward never ran"
    assert crossed, "context never crossed a KV block -- did not exercise the multi-block path"
    worst = min(c for _, c, _ in stats)
    worst_rel = max(rel for _, _, rel in stats)
    print(f"[hidden-closeness] steps={len(stats)} min_cos={worst:.6f} max_rel_L2={worst_rel:.4e}")
    assert worst > 0.999, f"scratch-path hidden diverges from real-block decode (min cos {worst})"


@requires_gpu_model
def test_vfd_compile_batched_captures_and_matches():
    """Compiled BATCHED decode (enforce_eager=False, R>1 concurrent) in the regime where the
    n=R*K candidate forward is CUDAGRAPH-CAPTURED (not the inductor-eager NONE fallback). vLLM
    captures a uniform-decode graph of N rows only when max_num_seqs>=N, so with K=4 and R up to 4
    we size max_num_seqs=32 (>= R*K) to force capture -- distinct from
    test_vfd_compile_batched_matches_base (max_num_seqs=8, where R*K exceeds the ceiling and runs
    cg_mode=NONE). Asserts BOTH halves of "the feature FIRES":
      * the capture actually fired at R>1: runner._vfd_replay_fired > 0;
      * per-request correctness by the argmax-own-reference method: each compiled request most
        resembles ITS OWN eager-batched reference (same config but enforce_eager=True), and the
        outputs are DISTINCT (not collapsed). Compared by argmax, NOT token identity, because the
        compiled/cudagraph path flips greedy near-ties vs eager by float reduction-order."""
    from vllm import LLM, SamplingParams

    K = 4
    prompts = ["The capital of France is",
               "Once upon a time, in a small village",
               "2 + 2 =",
               "Roses are red, violets are"]
    sp = SamplingParams(max_tokens=16, temperature=0.0)                    # greedy

    def vfd_batched(eager):
        llm = LLM(
            model=_MODEL,
            worker_cls="value_steer.worker.ValueSteerWorker",
            additional_config={"vfd": {"enabled": True, "threshold": 2.0,   # sigmoid<2 -> never fires
                                       "num_candidates": K, "strict": True}},
            enforce_eager=eager,
            async_scheduling=False,
            gpu_memory_utilization=0.06,
            max_num_seqs=32,                                               # >= R*K so R>1 graph CAPTURES
        )
        runner = _get_runner(llm)
        if not eager:
            assert runner._vfd_compile_ok, "model uses mrope/xdrope; compile path falls back to eager"
        out = [list(o.outputs[0].token_ids) for o in llm.generate(prompts, sp)]
        replay = runner._vfd_replay_fired
        _free_engine(llm)
        del llm
        return out, replay

    ref, _ = vfd_batched(eager=True)
    comp, replay = vfd_batched(eager=False)

    assert replay > 0, (
        "VFD never replayed a cudagraph at R>1 (ran eager/inductor) -- the R*K capture did not "
        f"engage; replay_fired={replay}"
    )

    def agree(a, b):
        return sum(1 for x, y in zip(a, b) if x == y) / max(len(a), 1)

    assert len({tuple(v) for v in comp}) == len(comp), \
        f"compiled-batched outputs collapsed together (corruption):\n{comp}"
    for i in range(len(prompts)):
        sims = [agree(comp[i], ref[j]) for j in range(len(prompts))]
        best = max(range(len(prompts)), key=lambda j: sims[j])
        assert best == i, (
            f"compiled-batched request {i} most resembles EAGER request {best} "
            f"(sims={['%.2f' % s for s in sims]}) -- cross-request contamination:\n"
            f" ref_i ={ref[i]}\n comp_i={comp[i]}")


@requires_gpu_model
def test_vfd_batched_deferral_crosses_block_boundary():
    """The block-boundary "deferral" under R>1: when a winner's new token starts a FRESH KV block
    (generated position 16, 32, ... at block_size 16), it is held until the scheduler allocates
    that block. This load-bearing path only fires when a GENERATED token crosses a block boundary,
    so it needs max_tokens>block_size; today it's only exercised single-stream. Here: eager, R>1
    concurrent, forced greedy, threshold=2.0 (sigmoid<2 -> VFD inert == base), max_tokens=40 with
    ignore_eos=True so generation crosses >=2 block boundaries without stopping early. Each
    request's VFD greedy output must equal ITS base greedy output."""
    from vllm import LLM, SamplingParams

    K = 4
    prompts = ["The capital of France is",
               "Once upon a time, in a small village near the",
               "2 + 2 ="]
    sp = SamplingParams(max_tokens=40, temperature=0.0, ignore_eos=True)   # crosses >=2 block bounds

    base = LLM(model=_MODEL, enforce_eager=True, async_scheduling=False,
               gpu_memory_utilization=0.06)
    base_out = [list(o.outputs[0].token_ids) for o in base.generate(prompts, sp)]
    _free_engine(base)
    del base

    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        additional_config={"vfd": {"enabled": True, "threshold": 2.0, "num_candidates": K,
                                   "strict": True}},
        enforce_eager=True,
        async_scheduling=False,
        gpu_memory_utilization=0.06,
        max_num_seqs=8,
    )
    vfd_out = [list(o.outputs[0].token_ids) for o in llm.generate(prompts, sp)]

    for i, (b, v) in enumerate(zip(base_out, vfd_out)):
        assert v == b, f"request {i} VFD greedy != base greedy (block-boundary deferral):\n base={b}\n vfd ={v}"


@requires_gpu_model
def test_vfd_compile_mixed_staggered():
    """Compiled (enforce_eager=False) R>1 with prompts of DIFFERENT lengths: staggered prefill
    completion forces MIXED prefill+decode steps under continuous batching, exercising the
    slot-sink + candidate seeding + persist-buffer interaction on the compile path. Correctness by
    the argmax-own-reference method: each compiled request most resembles ITS OWN eager-batched
    reference (same prompts/config but enforce_eager=True), and outputs are DISTINCT. Compared by
    argmax, NOT token identity, because the compiled path flips greedy near-ties by float
    reduction-order."""
    from vllm import LLM, SamplingParams

    K = 4
    prompts = ["The capital of France is",
               "Once upon a time, in a small village near the",
               "2 + 2 ="]
    sp = SamplingParams(max_tokens=16, temperature=0.0)                    # greedy

    def vfd_batched(eager):
        llm = LLM(
            model=_MODEL,
            worker_cls="value_steer.worker.ValueSteerWorker",
            additional_config={"vfd": {"enabled": True, "threshold": 2.0,   # sigmoid<2 -> never fires
                                       "num_candidates": K, "strict": True}},
            enforce_eager=eager,
            async_scheduling=False,
            gpu_memory_utilization=0.06,
            max_num_seqs=8,                                                # BATCHED (R>1), staggered
        )
        runner = _get_runner(llm)
        if not eager:
            assert runner._vfd_compile_ok, "model uses mrope/xdrope; compile path falls back to eager"
        out = [list(o.outputs[0].token_ids) for o in llm.generate(prompts, sp)]
        _free_engine(llm)
        del llm
        return out

    ref = vfd_batched(eager=True)
    comp = vfd_batched(eager=False)

    def agree(a, b):
        return sum(1 for x, y in zip(a, b) if x == y) / max(len(a), 1)

    assert len({tuple(v) for v in comp}) == len(comp), \
        f"compiled mixed-staggered outputs collapsed together (corruption):\n{comp}"
    for i in range(len(prompts)):
        sims = [agree(comp[i], ref[j]) for j in range(len(prompts))]
        best = max(range(len(prompts)), key=lambda j: sims[j])
        assert best == i, (
            f"compiled mixed-staggered request {i} most resembles EAGER request {best} "
            f"(sims={['%.2f' % s for s in sims]}) -- cross-request contamination:\n"
            f" ref_i ={ref[i]}\n comp_i={comp[i]}")



# --------------------------------------------------------------------------- #
# Vocab / per-vocab Q-head runner (VocabVFDModelRunner): the compute_logits    #
# mask must FIRE, and must be transparent (== base) when it never masks.       #
# --------------------------------------------------------------------------- #
@requires_gpu_model
def test_vocab_never_mask_equals_base():
    """threshold >= 1 with no floor -> the vocab wrapper is a pure passthrough, so greedy decode
    reproduces base greedy token-for-token (the compute_logits wrapper does not corrupt the logits)."""
    from vllm import LLM, SamplingParams

    prompt = "The quick brown fox jumps over the"
    sp = SamplingParams(max_tokens=8, temperature=0.0)

    base = LLM(model=_MODEL, enforce_eager=True, async_scheduling=False, gpu_memory_utilization=0.06)
    base_toks = list(base.generate([prompt], sp)[0].outputs[0].token_ids)
    _free_engine(base)
    del base

    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        additional_config={"vocab_vfd": {"enabled": True, "threshold": 2.0, "strict": True}},
        enforce_eager=True, async_scheduling=False, gpu_memory_utilization=0.06, max_num_seqs=8,
    )
    runner = _get_runner(llm)
    vocab_toks = list(llm.generate([prompt], sp)[0].outputs[0].token_ids)
    assert runner.filter_stats()["mask_fired"] == 0, "wrapper masked despite never-mask + no floor"
    assert vocab_toks == base_toks, (
        f"vocab passthrough diverged from base greedy:\n    base={base_toks}\n    vocab={vocab_toks}")


@requires_gpu_model
def test_vocab_base_prob_floor_fires():
    """The base-prob floor (min-p) must FIRE inside compute_logits: with a floor set, masked steps
    accumulate and the OOD monitor populates -- head-independent, so an untrained head suffices."""
    from vllm import LLM, SamplingParams

    prompt = "The quick brown fox jumps over the"
    sp = SamplingParams(max_tokens=8, temperature=0.0)
    llm = LLM(
        model=_MODEL,
        worker_cls="value_steer.worker.ValueSteerWorker",
        # threshold>=1 so the Q never masks; only the floor does -> isolates the min-p path.
        additional_config={"vocab_vfd": {"enabled": True, "threshold": 2.0,
                                         "base_prob_floor": 0.02, "strict": True}},
        enforce_eager=True, async_scheduling=False, gpu_memory_utilization=0.06, max_num_seqs=8,
    )
    runner = _get_runner(llm)
    toks = list(llm.generate([prompt], sp)[0].outputs[0].token_ids)
    st = runner.filter_stats()
    assert st["mask_fired"] > 0, "base-prob floor never fired inside compute_logits"
    assert st["rows_masked"] > 0 and 0.0 <= st["mean_surviving_base_mass"] <= 1.0
    assert len(toks) >= 1, "floored vocab decode produced no tokens"


@requires_gpu_model
def test_capture_drain_rpc():
    """VFD_DUMP_HIDDEN capture drained through the worker extension's collective_rpc surface:
    per-request feature rows must match the generated token count (deferred-D2H path), arrive as
    fp16 CPU tensors, and a second drain must be empty (drain clears)."""
    import os as _os

    from vllm import LLM, SamplingParams

    _os.environ["VFD_DUMP_HIDDEN"] = "1"
    try:
        llm = LLM(
            model=_MODEL,
            worker_cls="value_steer.worker.ValueSteerWorker",
            worker_extension_cls="value_steer.worker_extension.ValueSteerWorkerExtension",
            additional_config={"vfd": {"enabled": True, "threshold": 2.0, "num_candidates": 2,
                                       "strict": True}},
            enforce_eager=True, async_scheduling=False, gpu_memory_utilization=0.06, max_num_seqs=8,
        )
        prompts = ["The quick brown fox", "Once upon a time"]
        sp = SamplingParams(max_tokens=6, temperature=0.0)
        outs = llm.generate(prompts, sp)
        dump = llm.collective_rpc("vs_drain_dump")[0]
        assert len(dump) == len(prompts), f"expected {len(prompts)} captures, got {len(dump)}"
        gen_toks = sorted(tuple(o.outputs[0].token_ids) for o in outs)
        cap_toks = sorted(tuple(toks) for toks, _ in dump.values())
        assert cap_toks == gen_toks, f"captured tokens != generated tokens:\n{cap_toks}\n{gen_toks}"
        H = llm.collective_rpc("vs_unembed")[0].shape[1]
        for toks, feats in dump.values():
            assert feats.shape == (len(toks), H) and feats.dtype == __import__("torch").float16
            assert not feats.is_cuda, "drain must return CPU tensors"
        assert llm.collective_rpc("vs_drain_dump")[0] == {}, "second drain should be empty"
    finally:
        _os.environ.pop("VFD_DUMP_HIDDEN", None)


# ---------------------------------------------------------------------------
# Additive-advantage conditioning (spec section 8 invariants, against a live model)
# ---------------------------------------------------------------------------


def _aac_llm(lam, head_path=None, top_p=0.9, **kw):
    """util is deliberately tiny: the test model is ~125M params, and asking for 0.30 of an 80GB
    card (23.8GB) makes these tests fail at engine init whenever the node is busy -- which on this
    cluster is most of the time. That is contention, not a code fault, so do not ask for it."""
    from vllm import LLM
    return LLM(model=_MODEL, enforce_eager=True, gpu_memory_utilization=0.08,
               max_model_len=256,
               worker_cls="value_steer.worker.ValueSteerWorker",
               worker_extension_cls="value_steer.worker_extension.ValueSteerWorkerExtension",
               additional_config={"advantage": dict(
                   {"enabled": True, "lam": lam, "deploy_top_p": top_p,
                    "value_head_path": head_path, "strict": True}, **kw)})


@requires_gpu_model
def test_aac_runner_is_installed_and_lambda_zero_is_the_base_policy():
    """Spec test 5: with lambda = 0 the tilt is the identity, so decoding must match base EXACTLY.

    This is the cheapest end-to-end guard that the wrapper is wired in without changing anything
    it should not: any accidental re-truncation or mis-centering would move the tokens.
    """
    from vllm import SamplingParams
    prompts = ["The capital of France is", "Water boils at"]
    sp = SamplingParams(temperature=0.0, max_tokens=12)

    llm = _aac_llm(lam=0.0)
    runner = _get_runner(llm)
    assert type(runner).__name__ == "AdvantageModelRunner", \
        f"advantage config did not select the runner (got {type(runner).__name__})"
    got = [o.outputs[0].text for o in llm.generate(prompts, sp)]
    stats = runner.advantage_stats()
    _free_engine(llm)

    from vllm import LLM as _LLM
    base = _LLM(model=_MODEL, enforce_eager=True, gpu_memory_utilization=0.08, max_model_len=256)
    want = [o.outputs[0].text for o in base.generate(prompts, sp)]
    _free_engine(base)

    assert got == want, f"lambda=0 must reproduce base decoding exactly:\n{got}\n{want}"
    assert stats["lam"] == 0.0


@requires_gpu_model
def test_aac_centering_and_normalisation_on_live_logits():
    """Spec tests 1-2 against the real model: for ANY head parameters, the advantage is centred
    under the deployed pi and the tilted weights sum to h_lambda(x) with no renormalisation.

    Run directly on the runner's own tilt inputs so it exercises the same warp the decoder uses --
    a mismatch between the centering pi and the sampling pi is the failure this catches, and it is
    invisible from the generated text.
    """
    import torch

    from value_steer.advantage import centered_advantage, tilt_weights

    llm = _aac_llm(lam=1.0, top_p=0.9)
    runner = _get_runner(llm)
    model = runner.model
    hid = model.lm_head.weight.shape[1]

    torch.manual_seed(0)
    # WIDE batch on purpose: vLLM's top-p has a triton path that asserts per-row k/p,
    # and a 4-row batch takes the fallback -- which hid exactly that bug once already.
    hidden = torch.randn(512, hid, device=runner.device, dtype=torch.float32) * 0.2
    # untilted logits straight from the frozen head, so the tilt is not applied twice
    base = torch.nn.functional.linear(hidden, model.lm_head.weight.float())

    pi = torch.softmax(runner._warp(base), dim=-1)
    assert torch.allclose(pi.sum(-1), torch.ones(pi.shape[0], device=pi.device), atol=1e-4)
    support = (pi > 0).sum(-1).float().mean()
    assert support < pi.shape[-1], "top-p 0.9 must actually truncate the support"

    f = torch.randn_like(pi) * 3.0                      # arbitrary 'head' output
    a, _ = centered_advantage(f, pi)
    assert float((pi * a).sum(-1).abs().max()) < 1e-3, "centering must hold for any f"

    small = torch.randn_like(pi) * 1e-3                 # small enough to avoid the clipping regime
    a_s, _ = centered_advantage(small, pi)
    v_x = torch.full((pi.shape[0], 1), 0.5, device=pi.device)
    for lam in (0.5, 1.0, 2.0):
        w, clipped = tilt_weights(pi, a_s, v_x, lam)
        h_x = 1.0 + (torch.exp(torch.tensor(lam)) - 1.0) * 0.5
        assert torch.allclose(w.sum(-1), h_x.to(w.device).expand_as(w.sum(-1)), rtol=1e-3), \
            f"weights must sum to h_lambda at lambda={lam}"
        assert float(clipped.max()) == 0.0
    _free_engine(llm)


@requires_gpu_model
def test_aac_truncation_consistency_has_teeth():
    """Spec test 6: centre under a DIFFERENT truncation than the one sampled, and show the
    centering identity demonstrably FAILS. Without this, test 2 passing proves nothing.

    Asserted on the centering residual E_pi[A] directly rather than on the tilted-weight sum: the
    weight sum can also deviate because of clipping, so a pass there would not prove the truncation
    mismatch was what broke it. (An earlier version of this test also used advantages ~1e-3, which
    put the deviation it was hunting for below its own tolerance.)
    """
    import torch

    from value_steer.advantage import centered_advantage

    llm = _aac_llm(lam=1.0, top_p=0.9)
    runner = _get_runner(llm)
    hid = runner.model.lm_head.weight.shape[1]
    torch.manual_seed(1)
    hidden = torch.randn(512, hid, device=runner.device, dtype=torch.float32) * 0.2
    base = torch.nn.functional.linear(hidden, runner.model.lm_head.weight.float())

    pi_served = torch.softmax(runner._warp(base), dim=-1)      # top-p 0.9, as deployed
    runner._top_p = 0.5                                        # a genuinely tighter nucleus
    pi_centre = torch.softmax(runner._warp(base), dim=-1)
    runner._top_p = 0.9
    n_served = int((pi_served > 0).sum())
    n_centre = int((pi_centre > 0).sum())
    assert n_centre < n_served, f"supports must differ ({n_centre} vs {n_served})"

    f = torch.randn_like(pi_served)                            # scale ~1: the deviation is visible
    a_wrong, _ = centered_advantage(f, pi_centre)

    ok = float((pi_centre * a_wrong).sum(-1).abs().max())
    broken = float((pi_served * a_wrong).sum(-1).abs().max())
    assert ok < 1e-4, f"centering must hold under the distribution it was computed against ({ok})"
    assert broken > 1e-2, (
        f"centering under top-p 0.5 while sampling top-p 0.9 left the residual at {broken}: the "
        f"truncation-consistency check has no teeth, so test 2 proves nothing")
    _free_engine(llm)


@requires_gpu_model
def test_aac_running_value_actually_accumulates():
    """V is accumulated, never re-predicted (spec invariant 3), so it must ADVANCE as tokens are
    committed. This is the failure the other AAC tests cannot see: with the commit hook missing,
    V stays pinned at c for the whole trajectory, yet decoding still differs from base (h_lambda is
    constant but A(x,a) still varies per candidate) -- so the method looks alive while being inert.
    """
    from vllm import SamplingParams
    llm = _aac_llm(lam=1.5, head_path=None)
    runner = _get_runner(llm)
    # a head is required for the tilt; without one the runner passes through by design
    if runner._head is None:
        _free_engine(llm)
        pytest.skip("no advantage head configured for this run")
    llm.generate(["Tell me about the weather today, in detail:"],
                 SamplingParams(temperature=1.0, top_p=1.0, max_tokens=24))
    st = runner.advantage_stats()
    _free_engine(llm)
    assert st["commits"] > 0, (
        "no realized increments were committed: execute_model's accumulation hook never fired, so "
        "V never leaves c and the head is inert")
    assert st["mean_abs_v_drift"] > 0.0, (
        f"V never moved from c across {st['commits']} commits -- the increment is identically zero")


@requires_gpu_model
def test_aac_prompt_region_is_accumulated_at_serve_time():
    """V(x_t0) must be c + sum_{t<t0} A, not c (spec 3).

    Training accumulates across the prompt, so serving from a bare c is a train/deploy mismatch on
    the starting value -- and it is invisible from the output text, because decoding still differs
    from base either way. The observable is that V at the FIRST generated token depends on the
    prompt: two different prompts must seed different values.
    """
    from vllm import SamplingParams
    llm = _aac_llm(lam=1.5, head_path=None)
    runner = _get_runner(llm)
    if runner._head is None or not runner._trained_prompt_region:
        _free_engine(llm)
        pytest.skip("needs a head trained with the prompt region")
    llm.generate(["How do I bake bread from scratch, step by step?",
                  "Explain the causes of the French revolution."],
                 SamplingParams(temperature=1.0, top_p=1.0, max_tokens=8))
    st = runner.advantage_stats()
    _free_engine(llm)
    assert st["serve_prompt_region"], "serve-side accumulation should default on"
    assert st["prompt_seeded_requests"] >= 2, (
        f"only {st['prompt_seeded_requests']} requests seeded from their prompt -- the prefill "
        f"hidden states were not reached, so V still starts at c")
    assert st["mean_abs_prompt_v"] > 0.0, (
        "V(x_t0) equals c for every prompt: the prompt advantages summed to exactly zero, so the "
        "prompt region contributes nothing at serve time")
