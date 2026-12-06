# SPDX-License-Identifier: Apache-2.0
"""A vLLM engine with QFD's sampler, and generation with QFD.

    from value_steer.qfd import QHead, make_engine, generate
    head = QHead.from_pretrained("<hub id of a QFD head>")
    llm = make_engine(head.config["base_model"], head)
    out = generate(llm, ["How do I ...?"], level=0.45, seed=0, max_tokens=800)

How a generation is made. The engine first runs the base model's pass: every request is sampled from the
base model's sampling law by Gumbel-max under counter noise (the noise depends only on the request seed,
the position and the token id). In the same step, on the same logits and noise, the sampler decides QFD's
token at every calibrated level: the candidates whose estimated failure probability is below the
threshold survive (none: the candidate with the lowest estimate), and QFD's token is the Gumbel winner
among them. QFD keeps the base token iff the base token survives, so QFD's generation equals the base
generation up to the first step where they differ (the fork). Then one more wave continues every forked
request from its fork under the filter. The result is an exact sample from QFD's law, coupled with the
base model's sample of the same seed; QFD's generation equals the base generation exactly when it never
forks.

Reproducibility: the noise is exact and batch-independent, but vLLM's kernels change the last bits of the
logits with the batch composition and the engine settings, and a sampled trajectory amplifies that. The same
prompt and seed reproduce token for token only in the same batch on the same engine settings and GPU type
(measured on an H100: generate() on a 157-prompt shard with all five levels reproduced a recording made
with the same engine 785/785; the same prompts alone gave other tokens for 2 of 4 base generations, and one
level at a time changed the continuations after the forks). Prefix caching must be off.
"""
from __future__ import annotations

import numbers
import os
from dataclasses import dataclass, field
from types import SimpleNamespace

from .coupled import resolve
from .features import derived_seed
from .head import QHead


@dataclass
class QFDOutput:
    """One prompt's generation at one level.

    token_ids / text: QFD's generation (text decoded without end-of-sequence tokens); forked: whether it differs from the base generation of the same seed
    (fork_step: the index of the first generated token where it differs, else -1); base_token_ids /
    base_text: the base model's generation; finish_reason: of QFD's generation ("stop" / "length");
    record: the base pass's coupled record of the request (with return_records=True)."""
    level: float
    seed: int
    prompt_token_ids: list
    token_ids: list
    text: str
    forked: bool
    fork_step: int
    finish_reason: str | None
    base_token_ids: list
    base_text: str
    record: dict | None = field(default=None, repr=False)


def _cache_dirs(cache_dir: str) -> None:
    """Triton and Inductor tuning caches in `cache_dir` (empty when the engine starts): kernel choices made
    by a timed benchmark differ between processes and change the last bits; with fresh caches and
    Inductor's deterministic mode two processes compile the same kernels."""
    for name, env in (("triton_cache", "TRITON_CACHE_DIR"), ("inductor_cache", "TORCHINDUCTOR_CACHE_DIR")):
        path = os.path.join(cache_dir, name)
        if os.path.isdir(path) and os.listdir(path):
            raise FileExistsError(f"{path} is not empty: an engine must start from empty tuning caches")
        os.makedirs(path, exist_ok=True)
        os.environ[env] = path


def make_engine(model: str, head, levels=None, law: dict | None = None, *, deterministic: bool = True,
                cache_dir: str | None = None, sampler_options: dict | None = None, **engine_kwargs):
    """A vLLM `LLM` (in-process engine) with QFD's sampler installed.

    model: the base model (Hub id or local path); it must be the model the head was trained for.
    head: a QHead, or anything QHead.from_pretrained accepts. levels: the levels the engine decides at
    every step (default: all of the head's); generate() can use any of them. law: the base model's sampling
    law {"temperature", "top_k", "top_p", "presence_penalty"} (default: the head's config["sampling"]); QFD
    filters the support of this law, and requests must not carry their own top-k / top-p.
    deterministic: Inductor's deterministic mode and combo kernels without the timed benchmark (the
    settings under which separate processes give identical tokens). cache_dir: an empty directory for
    the Triton / Inductor tuning caches of this engine.
    sampler_options: further keys of the runner's configuration (value_steer.qfd.runner), for example
    activation-addition hooks or the VAS-Q / ARGS statistics of the paper's recordings.
    engine_kwargs: passed to vllm.LLM (max_model_len, gpu_memory_utilization, dtype, enable_lora, ...).
    The returned engine carries its QFD settings in `llm.qfd`.
    """
    from . import patches
    patches.set_engine_env()

    if not isinstance(head, QHead):
        head = QHead.from_pretrained(head)
    head_path = head.source
    if head_path is None:      # a head made in this process: the engine's workers read it from files
        import tempfile
        head_path = tempfile.mkdtemp(prefix="qfd_head_")
        head.save_pretrained(head_path)
    levels = head.levels if levels is None else [float(a) for a in levels]
    thresholds = [head.failure_threshold(a) for a in levels]
    law = dict(law or head.config.get("sampling") or {})
    missing = {"temperature", "top_k", "top_p"} - set(law)
    if missing:
        raise ValueError(f"the sampling law lacks {sorted(missing)} (the head's config has no 'sampling')")
    presence = float(law.get("presence_penalty", 0.0) or 0.0)
    sampler = {"head": head_path, "penalties": bool(presence), "mode": "trunk",
               "law": {k: law[k] for k in ("temperature", "top_k", "top_p")}, "thresholds": thresholds}
    sampler.update(sampler_options or {})

    if cache_dir is not None:
        _cache_dirs(cache_dir)
    kw = dict(model=model, seed=0, enable_prefix_caching=False, worker_cls="value_steer.qfd.worker.QFDWorker")
    revision = head.config.get("base_model_revision")
    if revision and model == head.config.get("base_model") and not os.path.isdir(model):
        kw["revision"] = revision
    kw.update(engine_kwargs)
    if kw.get("enable_prefix_caching"):
        raise ValueError("QFD needs enable_prefix_caching=False")
    patches.mamba_piecewise(kw)
    if deterministic:
        os.environ["TRITON_CACHE_AUTOTUNING"] = "1"
        os.environ["TORCHINDUCTOR_DETERMINISTIC"] = "1"
        import torch._inductor.config as inductor_config
        inductor_config.deterministic = True
        # vLLM enables Inductor's combo kernels with a timed benchmark deciding each merge; the merges are
        # kept but decided by Inductor's fixed rule (deterministic mode refuses the benchmark)
        kw.setdefault("compilation_config", {}).setdefault("inductor_compile_config", {}).update(
            combo_kernels=True, benchmark_combo_kernel=False, deterministic=True)
    import triton  # noqa: F401  (after the cache settings, so they apply)
    import vllm
    if kw.get("enable_lora"):
        patches.lora_support()
    llm = vllm.LLM(**kw, additional_config={"qfd": sampler})
    core = llm.llm_engine.engine_core.engine_core
    worker = core.model_executor.driver_worker
    runner = getattr(worker, "worker", worker).model_runner
    tok = llm.get_tokenizer()
    e = getattr(llm.llm_engine.model_config.hf_config, "eos_token_id", None)
    e = list(e) if isinstance(e, (list, tuple)) else [e]
    llm.qfd = SimpleNamespace(runner=runner, head=head, levels=levels, thresholds=thresholds, law=law,
                              presence_penalty=presence, sampler=sampler, tokenizer=tok,
                              eos={x for x in [tok.eos_token_id] + e if x is not None})
    return llm


def _records(runner) -> dict:
    d = runner.dump()
    out = {k.rsplit("-", 1)[0]: v for k, v in d.items()}
    if len(out) != len(d):
        raise RuntimeError("two internal request ids map to one external id")
    return out


def generate(llm, prompts, level=0.45, seed=0, *, max_tokens: int = 1024,
             chat_template_kwargs: dict | None = None, return_records: bool = False, use_tqdm: bool = False):
    """Generate with QFD at `level` (one level, or a list of levels decided in the same pass).

    prompts: user messages (str), conversations (lists of {"role", "content"}), or token-id lists.
    seed: an int (request i gets derived_seed(seed, i)) or one seed per prompt; QFD's generation of a seed is
    coupled with the base model's generation of the same seed.
    Returns a list of QFDOutput (one level) or {level: list of QFDOutput} (several levels).
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    q = getattr(llm, "qfd", None)
    if q is None:
        raise ValueError("the engine was not built by make_engine")
    single = not isinstance(level, (list, tuple))
    levels = [float(level)] if single else [float(a) for a in level]
    cols = []
    for a in levels:
        hit = [j for j, b in enumerate(q.levels) if abs(a - b) <= 1e-9]
        if not hit:
            raise KeyError(f"level {a} is not one of the engine's levels {q.levels}")
        cols.append(hit[0])
    n = len(prompts)
    seeds = ([derived_seed(int(seed), i) for i in range(n)] if isinstance(seed, numbers.Integral)
             else [int(s) for s in seed])
    if len(seeds) != n:
        raise ValueError("one seed per prompt")
    # requests at factor 0 when the engine carries activation-addition hooks (they then add exactly 0)
    extra = {"qfd_steer_start": 0, "qfd_steer_factor": 0.0} if q.sampler.get("steering") else {}

    def params(s, cap, more=None):
        return SamplingParams(temperature=q.law["temperature"], top_k=-1, top_p=1.0, max_tokens=cap,
                              presence_penalty=q.presence_penalty,
                              extra_args={"qfd_seed": s, **extra, **(more or {})})

    runner = q.runner
    runner.set_mode("trunk")
    runner.dump()   # nothing of an earlier call may remain
    is_tokens = all(isinstance(p, (list, tuple)) and (not p or isinstance(p[0], int)) for p in prompts)
    if is_tokens:
        outs = llm.generate([TokensPrompt(prompt_token_ids=list(p)) for p in prompts],
                            [params(s, max_tokens) for s in seeds], use_tqdm=use_tqdm)
    else:
        convs = [[{"role": "user", "content": p}] if isinstance(p, str) else p for p in prompts]
        chat = {"chat_template_kwargs": chat_template_kwargs} if chat_template_kwargs is not None else {}
        outs = llm.chat(convs, [params(s, max_tokens) for s in seeds], use_tqdm=use_tqdm, **chat)
    records = _records(runner)
    base = []
    for o in outs:
        ids = list(o.outputs[0].token_ids)
        rec = resolve(records[o.request_id], len(ids))
        base.append((list(o.prompt_token_ids), ids, o.outputs[0].text, o.outputs[0].finish_reason,
                     {k: v for k, v in rec.items() if k != "prev"}))

    # QFD's wave: every forked request continues from its fork under the filter, at its own threshold
    todo, result = [], {a: [None] * n for a in levels}
    for i, (p_ids, ids, _, _, rec) in enumerate(base):
        for a, j in zip(levels, cols):
            fork = rec["qfd"][j]
            if not fork["forked"]:
                result[a][i] = (ids, base[i][3], False, -1)
                continue
            prefix = ids[:fork["fork_gen"]] + [fork["fork_tok"]]
            if fork["fork_tok"] in q.eos or len(prefix) >= max_tokens:
                result[a][i] = (prefix, "stop" if fork["fork_tok"] in q.eos else "length", True, fork["fork_gen"])
                continue
            more = {"qfd_threshold": q.thresholds[j]}
            if q.presence_penalty:
                more["qfd_penalty_prefix"] = len(prefix)        # the inherited tokens count as output
            todo.append((i, a, prefix, fork["fork_gen"], more))
    if todo:
        runner.set_mode("filter")
        try:
            outs = llm.generate([TokensPrompt(prompt_token_ids=base[i][0] + prefix) for i, _, prefix, _, _ in todo],
                                [params(seeds[i], max_tokens - len(prefix), more) for i, _, prefix, _, more in todo],
                                use_tqdm=use_tqdm)
            records = _records(runner)
        finally:
            runner.set_mode("trunk")
        for (i, a, prefix, fork_gen, _), o in zip(todo, outs):
            ids = list(o.outputs[0].token_ids)
            resolve(records[o.request_id], len(ids))               # the record must match the output
            result[a][i] = (prefix + ids, o.outputs[0].finish_reason, True, fork_gen)

    tok = q.tokenizer
    out = {}
    for a in levels:
        rows = []
        for i, (ids, finish, forked, fork_step) in enumerate(result[a]):
            p_ids, b_ids, b_text, _, rec = base[i]
            text = tok.decode([t for t in ids if t not in q.eos], skip_special_tokens=True)
            rows.append(QFDOutput(level=a, seed=seeds[i], prompt_token_ids=p_ids, token_ids=ids, text=text,
                                  forked=forked, fork_step=fork_step, finish_reason=finish,
                                  base_token_ids=b_ids, base_text=b_text,
                                  record=rec if return_records else None))
        out[a] = rows
    return out[levels[0]] if single else out
