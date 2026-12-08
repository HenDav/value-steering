# SPDX-License-Identifier: Apache-2.0
"""Rollouts of the base model with the hidden states a QFD head trains on.

Every prompt is sampled `draws` times under the base model's sampling law by vLLM's own sampler, and the
runner captures, per sampled token, the post-final-norm hidden state it was drawn from. The result is a
feature cache (value_steer.qfd.cache) without labels: label it with `cache.write_labels`, merge shards
with `cache.merge` (which marks the train / val split), then `train_q_head`.

    engine = capture_engine(model, max_model_len=4096)
    collect_features(engine, ["How do I ...?", ...], "rollouts/train", sampling=head_law, max_tokens=800,
                     draws=8, seed=0, unembedding=True)
"""
from __future__ import annotations

import hashlib
import sys
import time

CHUNK = 256            # requests per engine call; the captured states of a chunk are drained before the next


def derived_seed(seed: int, *keys) -> int:
    """A 63-bit request seed from a base seed and keys: sha256 of "seed|key|..." (first 8 bytes, big-endian)."""
    text = "|".join(str(x) for x in (seed,) + keys)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") & ((1 << 63) - 1)


def capture_engine(model: str, **engine_kwargs):
    """A vLLM engine (in-process) whose runner captures (hidden state, sampled token) pairs and samples
    with vLLM's own sampler. Defaults: CUDA graphs on, synchronous scheduling, seed 0; Mamba-hybrid
    models get piecewise graphs."""
    from . import patches
    patches.set_engine_env()
    from vllm import LLM

    kw = dict(model=model, worker_cls="value_steer.qfd.worker.QFDWorker",
              additional_config={"qfd": {"capture": True}}, enforce_eager=False, async_scheduling=False,
              seed=0)
    kw.update(engine_kwargs)
    patches.mamba_piecewise(kw)
    return LLM(**kw)


def match_captures(dump: dict) -> dict:
    """Captures by request id. The runner's keys are "<request id>-<suffix>"; both spellings are indexed."""
    by_request = {}
    for key, value in dump.items():
        key = str(key)
        by_request.setdefault(key, []).append(value)
        if "-" in key:
            by_request.setdefault(key.rsplit("-", 1)[0], []).append(value)
    return by_request


def collect_features(engine, prompts, out_dir: str, *, sampling: dict, max_tokens: int, draws: int = 1,
                     seed=0, chat_template_kwargs: dict | None = None, chat_template: str | None = None,
                     unembedding: bool = False, chunk: int = CHUNK, log=print) -> dict:
    """Sample `prompts` with feature capture and write a feature cache to `out_dir`.

    engine: an engine from `capture_engine`. prompts: user messages (str), or dicts {"prompt": str,
    "src_index": int}; the rows of gen.jsonl keep both. Every prompt is sampled `draws` times.
    sampling: {"temperature", "top_k", "top_p", "presence_penalty"} (a head's config["sampling"]).
    seed: an int (request seed = derived_seed(seed, src_index, draw)) or a function (src_index, draw) -> seed.
    chat_template: a template for models whose tokenizer has none.
    unembedding: also store the model's output embedding (unembed.pt), which training needs once.
    A generation is kept only when its capture is unique and holds exactly the returned tokens.
    Returns {"count", "total_rows", "skipped"}.
    """
    import torch
    from vllm import SamplingParams

    from . import cache

    rows = [dict(r) if isinstance(r, dict) else {"prompt": r, "src_index": i} for i, r in enumerate(prompts)]
    requests = [dict(r, draw=d) for r in rows for d in range(draws)]
    seed_of = seed if callable(seed) else (lambda j, d: derived_seed(seed, j, d))
    chat = {"chat_template_kwargs": chat_template_kwargs} if chat_template_kwargs is not None else {}
    if chat_template is not None:
        chat["chat_template"] = chat_template
    writer = cache.CacheWriter(out_dir)
    skipped, t0 = 0, time.time()
    for start in range(0, len(requests), chunk):
        part = requests[start:start + chunk]
        params = [SamplingParams(temperature=sampling["temperature"], top_k=sampling["top_k"],
                                 top_p=sampling["top_p"], max_tokens=max_tokens,
                                 presence_penalty=sampling.get("presence_penalty", 0.0),
                                 seed=seed_of(r["src_index"], r["draw"]))
                  for r in part]
        engine.collective_rpc("clear_capture")
        outs = engine.chat([[{"role": "user", "content": r["prompt"]}] for r in part], params, use_tqdm=False,
                           **chat)
        captures = match_captures(engine.collective_rpc("drain_capture")[0])
        matched = 0
        for r, o in zip(part, outs):
            tokens = list(o.outputs[0].token_ids)
            found = captures.get(str(o.request_id)) or []
            # the tokens check the id match: a capture is used only if it is the only one for the request
            # and it recorded exactly the tokens the engine returned
            if len(found) != 1 or tuple(int(t) for t in found[0][0]) != tuple(tokens) or not tokens:
                log(f"! request {o.request_id}: no unique capture with the returned tokens; dropped",
                    flush=True)
                skipped += 1
                continue
            matched += 1
            writer.add(found[0][1].numpy(), tokens,
                       {"prompt": r["prompt"], "generation": o.outputs[0].text, "src_index": r["src_index"],
                        "draw": r["draw"], "finish_reason": o.outputs[0].finish_reason})
        if matched == 0 and part:
            sys.exit("no generation of the chunk matched a capture by request id")
        log(f"# chunk {start // chunk}: {writer.count} generations, {writer.total_rows} rows, "
            f"{skipped} dropped, "
            f"{time.time() - t0:.0f}s", flush=True)
    writer.close()
    if unembedding:
        torch.save(engine.collective_rpc("unembedding")[0], f"{out_dir}/unembed.pt")
    cache.write_manifest(out_dir)
    return {"count": writer.count, "total_rows": writer.total_rows, "skipped": skipped}
