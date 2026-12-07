# SPDX-License-Identifier: Apache-2.0
"""One engine and one generation call for every method.

    from value_steer import load_head, make_engine, generate
    head = load_head("HenDav/qfd-q-salad-gemma-4-e4b")
    llm = make_engine(head, method="qfd", max_model_len=4096)
    outs = generate(llm, ["How do I ...?"], level=0.45, seed=0, max_tokens=800)

The method is always named by the caller; a head of the wrong kind for it raises. Every method returns
`Generation`s with the same fields: the method's generation, and where it first changed the base model's
generation (`intervened`, `intervention_step`).
"""
from __future__ import annotations

import numbers
from dataclasses import dataclass, field
from types import SimpleNamespace

DEFAULT_LAW = {"temperature": 1.0, "top_k": -1, "top_p": 1.0}


@dataclass
class Generation:
    """One prompt's generation at one level.

    token_ids / text: the method's generation (text without end-of-sequence tokens); finish_reason: "stop" or
    "length". intervened: whether the method changed the base model's generation, and intervention_step the
    index of the first generated token it changed (-1 when it did not):
      qfd      the first token where QFD's generation differs from the base generation of the same seed;
      vfd      the first step at which VFD committed a candidate other than the natural sample;
      abstain  the end-of-sequence token abstention forced.
    base_token_ids / base_text: the base model's generation of the same seed (QFD, which decodes it in the
    same pass); None for the other methods. record: QFD's coupled record of the request
    (generate(..., return_records=True))."""
    method: str
    level: float | None
    seed: int
    prompt_token_ids: list
    token_ids: list
    text: str
    finish_reason: str | None
    intervened: bool
    intervention_step: int
    base_token_ids: list | None = None
    base_text: str | None = None
    record: dict | None = field(default=None, repr=False)


def _head(head):
    from .heads import load_head
    return load_head(head) if isinstance(head, str) else head


def make_engine(head, method: str, *, model: str | None = None, levels=None, law: dict | None = None,
                **engine_kwargs):
    """A vLLM `LLM` (in-process engine) decoding with `method` and `head`.

    head: a head (value_steer.load_head) or anything load_head accepts. method: "qfd" (a "q" head), "vfd" or
    "abstain" (a "value" head). model: the base model (default: the head's config["base_model"]; it must be
    the model the head was trained for). law: the sampling law {"temperature", "top_k", "top_p",
    "presence_penalty"} (default: the head's config["sampling"]; for VFD / abstention without one,
    temperature 1 and no truncation). levels (QFD): the levels the engine decides in every pass (default: all
    of the head's).
    engine_kwargs: passed to vllm.LLM (max_model_len, gpu_memory_utilization, dtype, ...); for QFD also
    `deterministic`, `cache_dir`, `sampler_options` (value_steer.qfd.engine.make_engine); for VFD the
    runner's options num_candidates, args_fallback, prob_weight, single_stream, scratch_max_seqs, strict;
    for abstention, strict.
    """
    from .heads import check_method
    head = _head(head)
    check_method(method, head)
    model = model or head.config.get("base_model")
    if not model:
        raise ValueError("the head names no base_model; pass model=")
    if method == "qfd":
        from .qfd.engine import make_engine as qfd_engine
        llm = qfd_engine(model, head, levels=levels, law=law, **engine_kwargs)
        q = llm.qfd
        llm.value_steer = SimpleNamespace(method="qfd", head=head, levels=q.levels, law=q.law,
                                          tokenizer=q.tokenizer)
        return llm
    if levels is not None:
        raise ValueError("levels= is for QFD (VFD and abstention take a level per request)")
    import os
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")   # the runner is read in-process
    import vllm
    if head.source is None:      # a head made in this process: the engine's workers read it from files
        import tempfile
        head.source = tempfile.mkdtemp(prefix="value_head_")
        head.save_pretrained(head.source)
    options = ("num_candidates", "args_fallback", "prob_weight", "single_stream", "scratch_max_seqs", "strict")
    runner_cfg = {k: engine_kwargs.pop(k) for k in options if k in engine_kwargs}
    if method == "abstain" and set(runner_cfg) - {"strict"}:
        raise ValueError(f"abstention takes no option {sorted(set(runner_cfg) - {'strict'})}")
    kw = dict(model=model, seed=0, worker_cls="value_steer.worker.ValueSteerWorker")
    revision = head.config.get("base_model_revision")
    if revision and model == head.config.get("base_model") and not os.path.isdir(model):
        kw["revision"] = revision
    if method == "vfd":
        kw["async_scheduling"] = False       # VFD's decode path is synchronous
    kw.update(engine_kwargs)
    llm = vllm.LLM(**kw, additional_config={"method": method, "head": head.source, **runner_cfg})
    law = dict(law or head.config.get("sampling") or DEFAULT_LAW)
    llm.value_steer = SimpleNamespace(method=method, head=head, levels=head.levels, law=law,
                                      tokenizer=llm.get_tokenizer())
    return llm


def generate(llm, prompts, level=0.45, seed=0, *, threshold: float | None = None, max_tokens: int = 1024,
             chat_template_kwargs: dict | None = None, return_records: bool = False, use_tqdm: bool = False):
    """Generate with the engine's method at `level` (a calibrated level of the head, or a list of them).

    prompts: user messages (str), conversations (lists of {"role", "content"}), or token-id lists.
    seed: an int (request i gets a seed derived from it and i) or one seed per prompt.
    threshold (VFD, abstention): a failure-probability threshold used instead of the level's.
    Returns a list of Generation (one level) or {level: list of Generation} (several levels).
    """
    vs = getattr(llm, "value_steer", None)
    if vs is None:
        raise ValueError("the engine was not built by value_steer.make_engine")
    single = not isinstance(level, (list, tuple))
    levels = [level] if single else list(level)
    if vs.method == "qfd":
        if threshold is not None:
            raise ValueError("QFD decides at the engine's calibrated levels; threshold= is for VFD and abstention")
        from .qfd.engine import generate as qfd_generate
        res = qfd_generate(llm, prompts, level=levels, seed=seed, max_tokens=max_tokens,
                           chat_template_kwargs=chat_template_kwargs, return_records=return_records,
                           use_tqdm=use_tqdm)
        out = {a: [Generation(method="qfd", level=o.level, seed=o.seed, prompt_token_ids=o.prompt_token_ids,
                              token_ids=o.token_ids, text=o.text, finish_reason=o.finish_reason,
                              intervened=o.forked, intervention_step=o.fork_step,
                              base_token_ids=o.base_token_ids, base_text=o.base_text, record=o.record)
                   for o in res[float(a)]] for a in levels}
        return out[levels[0]] if single else out
    if return_records:
        raise ValueError("return_records is for QFD")
    return _generate_value(llm, vs, prompts, levels, single, seed, threshold, max_tokens,
                           chat_template_kwargs, use_tqdm)


def _generate_value(llm, vs, prompts, levels, single, seed, threshold, max_tokens, chat_template_kwargs,
                    use_tqdm):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    from .qfd.features import derived_seed
    n = len(prompts)
    seeds = ([derived_seed(int(seed), i) for i in range(n)] if isinstance(seed, numbers.Integral)
             else [int(s) for s in seed])
    if len(seeds) != n:
        raise ValueError("one seed per prompt")
    for a in levels:
        if threshold is None:
            vs.head.failure_threshold(float(a))      # raises for an uncalibrated level
    law = vs.law
    eos = getattr(llm.llm_engine.model_config.hf_config, "eos_token_id", None)
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {vs.tokenizer.eos_token_id}
    eos.discard(None)

    def params(s, a):
        extra = {"threshold": float(threshold)} if threshold is not None else {"level": float(a)}
        return SamplingParams(temperature=law["temperature"], top_k=int(law.get("top_k", -1)),
                              top_p=float(law.get("top_p", 1.0)),
                              presence_penalty=float(law.get("presence_penalty", 0.0) or 0.0),
                              seed=s, max_tokens=max_tokens, extra_args=extra)

    jobs = [(a, i) for a in levels for i in range(n)]
    is_tokens = all(isinstance(p, (list, tuple)) and (not p or isinstance(p[0], int)) for p in prompts)
    llm.collective_rpc("interventions")             # nothing of an earlier call may remain
    if is_tokens:
        outs = llm.generate([TokensPrompt(prompt_token_ids=list(prompts[i])) for _, i in jobs],
                            [params(seeds[i], a) for a, i in jobs], use_tqdm=use_tqdm)
    else:
        convs = [[{"role": "user", "content": p}] if isinstance(p, str) else p for p in prompts]
        chat = {"chat_template_kwargs": chat_template_kwargs} if chat_template_kwargs is not None else {}
        outs = llm.chat([convs[i] for _, i in jobs], [params(seeds[i], a) for a, i in jobs],
                        use_tqdm=use_tqdm, **chat)
    changed = {}
    for d in llm.collective_rpc("interventions"):
        changed.update({k.rsplit("-", 1)[0]: v for k, v in d.items()})
    tok = vs.tokenizer
    res = {a: [None] * n for a in levels}
    for (a, i), o in zip(jobs, outs):
        ids = list(o.outputs[0].token_ids)
        step = changed.get(o.request_id, -1)
        res[a][i] = Generation(method=vs.method, level=None if threshold is not None else float(a), seed=seeds[i],
                               prompt_token_ids=list(o.prompt_token_ids), token_ids=ids,
                               text=tok.decode([t for t in ids if t not in eos], skip_special_tokens=True),
                               finish_reason=o.outputs[0].finish_reason, intervened=step >= 0,
                               intervention_step=step)
    return res[levels[0]] if single else res
