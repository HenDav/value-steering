# SPDX-License-Identifier: Apache-2.0
"""value-steer-qfd: command line for QFD heads.

    value-steer-qfd generate  --head H --prompts prompts.jsonl --level 0.45 --out out.jsonl [--model M]
    value-steer-qfd train     --cache CACHE_DIR --out HEAD_DIR [--batch-size 64 --epochs 30 ...]
    value-steer-qfd calibrate --head H --cache VAL_CACHE_DIR --out HEAD_DIR [--levels 0.05,0.25,...]
    value-steer-qfd convert   --bin head.bin --out HEAD_DIR --base-model ID [--sampling JSON ...]

H is a Hugging Face repository id, a head directory, or an original .bin file. prompts.jsonl holds one JSON
object per line with "prompt" (a user message or a list of chat messages) and optionally "seed".
"""
from __future__ import annotations

import argparse
import json


def _levels(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x]


def _generate(a) -> None:
    from .engine import generate, make_engine
    from .head import QHead
    head = QHead.from_pretrained(a.head)
    model = a.model or head.config.get("base_model")
    if not model:
        raise SystemExit("--model is required: the head's config names no base_model")
    rows = [json.loads(line) for line in open(a.prompts, encoding="utf-8") if line.strip()]
    seeds = [int(r.get("seed", a.seed + i)) for i, r in enumerate(rows)]
    engine_kwargs = json.loads(a.engine_kwargs) if a.engine_kwargs else {}
    llm = make_engine(model, head, levels=[a.level], **engine_kwargs)
    thinking = head.config.get("thinking")
    chat = None if thinking in (None, "none") else {"enable_thinking": thinking == "on"}
    outs = generate(llm, [r["prompt"] for r in rows], level=a.level, seed=seeds, max_tokens=a.max_tokens,
                    chat_template_kwargs=chat)
    with open(a.out, "w", encoding="utf-8") as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps({"prompt": r["prompt"], "seed": o.seed, "level": o.level, "output": o.text,
                                "token_ids": o.token_ids, "forked": o.forked, "fork_step": o.fork_step,
                                "finish_reason": o.finish_reason, "base_output": o.base_text}) + "\n")
    print(f"{len(outs)} generations at level {a.level} -> {a.out} ({sum(o.forked for o in outs)} differ "
          "from the base model's)")


def _train(a) -> None:
    from .train import train_q_head
    config = json.loads(a.config) if a.config else None
    head = train_q_head(a.cache, a.out, batch_size=a.batch_size, epochs=a.epochs, lr=a.lr,
                        warmup_steps=a.warmup_steps, patience=a.patience, seed=a.seed,
                        levels=_levels(a.levels), config=config)
    print(f"head -> {a.out}: thresholds {head.failure_thresholds} at levels {head.levels}")


def _calibrate(a) -> None:
    from .calibration import calibrate
    from .head import QHead
    head = QHead.from_pretrained(a.head)
    cal = calibrate(head, a.cache, _levels(a.levels), split=a.split, unembedding=a.unembedding)
    head.save_pretrained(a.out, overwrite=a.overwrite)
    print(json.dumps({k: cal[k] for k in ("levels", "failure_thresholds", "n", "n_successful")}))


def _convert(a) -> None:
    from .hub import convert_legacy
    config = {"base_model": a.base_model, "base_model_revision": a.base_model_revision,
              "sampling": json.loads(a.sampling) if a.sampling else None, "thinking": a.thinking,
              "task": a.task, "success_criterion": a.success_criterion}
    out = convert_legacy(a.bin, a.out, overwrite=a.overwrite, **config)
    print(json.dumps(out, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="value-steer-qfd", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="generate with QFD")
    g.add_argument("--head", required=True)
    g.add_argument("--model", help="base model (default: the head's base_model)")
    g.add_argument("--prompts", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--level", type=float, default=0.45)
    g.add_argument("--seed", type=int, default=0, help="seed of the first prompt; prompt i gets seed + i")
    g.add_argument("--max-tokens", type=int, default=1024)
    g.add_argument("--engine-kwargs", help="JSON object passed to vllm.LLM (max_model_len, ...)")
    g.set_defaults(fn=_generate)

    t = sub.add_parser("train", help="train and calibrate a head on a merged, labelled feature cache")
    t.add_argument("--cache", required=True)
    t.add_argument("--out", required=True, help="head directory (or a path ending in .bin: original files)")
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--warmup-steps", type=int, default=1000)
    t.add_argument("--patience", type=int, default=3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--levels", default="0.05,0.25,0.45,0.65,0.85")
    t.add_argument("--config", help="JSON object of descriptive keys (base_model, sampling, task, ...)")
    t.set_defaults(fn=_train)

    c = sub.add_parser("calibrate", help="recalibrate a head on labelled validation generations")
    c.add_argument("--head", required=True)
    c.add_argument("--cache", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--levels", default="0.05,0.25,0.45,0.65,0.85")
    c.add_argument("--split", default=None, help="use only this split of the cache (e.g. val)")
    c.add_argument("--unembedding", default=None, help="unembed.pt (default: <cache>/unembed.pt)")
    c.add_argument("--overwrite", action="store_true")
    c.set_defaults(fn=_calibrate)

    v = sub.add_parser("convert", help="convert an original head (.bin + .bin.meta.json) to the hub layout")
    v.add_argument("--bin", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--base-model")
    v.add_argument("--base-model-revision")
    v.add_argument("--sampling", help='JSON: {"temperature", "top_k", "top_p", "presence_penalty"}')
    v.add_argument("--thinking", choices=["on", "off", "none"])
    v.add_argument("--task")
    v.add_argument("--success-criterion")
    v.add_argument("--overwrite", action="store_true")
    v.set_defaults(fn=_convert)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
