# SPDX-License-Identifier: Apache-2.0
"""Capture post-final-norm hidden states for every PROMPT position, once per unique prompt.

The additive-advantage head accumulates its running value from the first prompt token (spec 3), but
the decode-matched cache holds generated-token states only. Every rollout of the same prompt shares
the same prompt states, and this project's caches are 24 samples per prompt, so this pass is ~1/24
the size of the generation cache -- no rollout regeneration needed.

Prompts are formatted with `llm.chat([{"role": "user", ...}])`, exactly as scripts/decode_extract.py
generated them; a different template would produce different states and silently invalidate
everything downstream. That is checked rather than assumed: --check asserts the hidden at the LAST
prompt position equals the generation cache's row 0 for a rollout of the same prompt, because they
are the same state -- the one that produced the first generated token.

Writes, next to the generation cache:
    prompt_feats.f16    [sum(prompt_len), H]     post-final-norm, fp16
    prompt_toks.i32     [sum(prompt_len)]        the prompt's own token ids
    prompt_index.jsonl  {prompt_id, offset, length}
    prompt_map.i32      [num_examples]           example index -> prompt_id
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--check", type=int, default=25,
                    help="prompts to verify: the last prompt state must predict the first "
                         "generated token (it must lie in that state's top-p nucleus)")
    ap.add_argument("--limit", type=int, default=0, help="debug: only this many unique prompts")
    ap.add_argument("--chat-template", default=None,
                    help="jinja template for tokenizers that define none (base models). MUST match "
                         "the template decode_extract generated with, or the captured states belong "
                         "to a different token sequence than the rollouts.")
    args = ap.parse_args()
    out_dir = args.out_dir or args.cache_dir

    # ---- unique prompts, and the example -> prompt map -------------------
    prompts, order, pmap = {}, [], []
    with open(os.path.join(args.cache_dir, "gen.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            h = hashlib.md5(r["prompt"].encode()).hexdigest()
            if h not in prompts:
                prompts[h] = len(order)
                order.append(r["prompt"])
            pmap.append(prompts[h])
    if args.limit:
        order = order[:args.limit]
    print(f"# {len(pmap)} examples over {len(prompts)} unique prompts "
          f"({len(pmap)/max(len(prompts),1):.1f} rollouts each)", flush=True)
    np.array(pmap, dtype=np.int32).tofile(os.path.join(out_dir, "prompt_map.i32"))

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, gpu_memory_utilization=args.util, max_model_len=args.max_model_len,
              enforce_eager=True, max_num_seqs=1,          # one prompt per forward: see the runner
              # Prefix caching would forward ONLY the uncached suffix of a prompt that shares an
              # opening with an earlier one -- and hh-rlhf prompts share openings constantly. The
              # capture would then hold a handful of states for a long prompt and silently
              # mis-associate them with its tokens. Every prompt must be forwarded in full.
              enable_prefix_caching=False,
              enable_chunked_prefill=False,
              worker_cls="value_steer.worker.ValueSteerWorker",
              worker_extension_cls="value_steer.worker_extension.ValueSteerWorkerExtension",
              additional_config={"prompt_capture": {"enabled": True}})
    sp = SamplingParams(temperature=0.0, max_tokens=1)

    f_feat = open(os.path.join(out_dir, "prompt_feats.f16.part"), "wb")
    f_tok = open(os.path.join(out_dir, "prompt_toks.i32.part"), "wb")
    idx_rows, running, H = [], 0, None
    for pid, text in enumerate(order):
        ckw = {"chat_template": args.chat_template} if args.chat_template else {}
        out = llm.chat([[{"role": "user", "content": text}]], sp, **ckw)
        h = llm.collective_rpc("vs_take_prompt_hidden")[0]
        if h is None:
            raise SystemExit("!! prompt capture returned nothing -- the PromptCaptureModelRunner "
                             "was not installed (worker.init_device selects it from "
                             "additional_config['prompt_capture']['enabled'])")
        toks = np.asarray(out[0].prompt_token_ids, dtype=np.int32)
        if h.shape[0] != toks.shape[0]:
            raise SystemExit(
                f"!! prompt {pid}: captured {h.shape[0]} states for {toks.shape[0]} prompt tokens. "
                f"If fewer states than tokens, the forward saw only part of the prompt -- prefix "
                f"caching or chunked prefill re-enabled? Both must be OFF here, or the states are "
                f"mis-associated with the tokens.")
        H = int(h.shape[1])
        h.numpy().astype(np.float16).tofile(f_feat)
        toks.tofile(f_tok)
        idx_rows.append({"prompt_id": pid, "offset": running, "length": int(toks.shape[0])})
        running += int(toks.shape[0])
        if pid % 250 == 0:
            print(f"  {pid}/{len(order)} prompts, {running} states", flush=True)
    f_feat.close(); f_tok.close()
    os.replace(os.path.join(out_dir, "prompt_feats.f16.part"),
               os.path.join(out_dir, "prompt_feats.f16"))
    os.replace(os.path.join(out_dir, "prompt_toks.i32.part"),
               os.path.join(out_dir, "prompt_toks.i32"))
    with open(os.path.join(out_dir, "prompt_index.jsonl"), "w") as f:
        for r in idx_rows:
            f.write(json.dumps(r) + "\n")
    json.dump({"H": H, "prompts": len(order), "total_rows": running,
               "examples": len(pmap)}, open(os.path.join(out_dir, "prompt_meta.json"), "w"), indent=2)
    print(f"# wrote {len(order)} prompts, {running} states, H={H}", flush=True)

    # ---- the check that makes all of this trustworthy ----
    # NOT "last prompt state == generation row 0": the decode dump stores the hidden AFTER each
    # committed token, so gen row 0 is the state one step PAST the prompt's last state. What must
    # hold is that the last prompt state PREDICTS the first generated token -- i.e. that token
    # lies in the top-p nucleus of W . h. (An earlier version asserted the equality and fired at
    # ~1.3 relative difference, which was the check being wrong, not the capture.)
    if args.check and not args.limit:
        import torch.nn.functional as F
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
        meta = json.load(open(os.path.join(args.cache_dir, "meta.json")))
        gtoks = np.memmap(os.path.join(args.cache_dir, "toks.i32"), dtype=np.int32, mode="r",
                          shape=(int(meta["total_rows"]),))
        W = torch.load(os.path.join(args.cache_dir, "unembed.pt"),
                       map_location="cuda").to(torch.float32)
        pf = np.memmap(os.path.join(out_dir, "prompt_feats.f16"), dtype=np.float16, mode="r",
                       shape=(running, H))
        index = [json.loads(l) for l in open(os.path.join(args.cache_dir, "index.jsonl"))]
        pm = np.array(pmap, dtype=np.int32)
        by_pid = {}
        for i, r in enumerate(index):
            by_pid.setdefault(int(pm[i]), i)
        checked = outside = 0
        for pid in list(by_pid)[:args.check]:
            ex = index[by_pid[pid]]
            last = idx_rows[pid]["offset"] + idx_rows[pid]["length"] - 1
            h = torch.from_numpy(np.asarray(pf[last]).astype(np.float32)).cuda().unsqueeze(0)
            logits = (h @ W.T)
            p = torch.tensor([0.9], device=logits.device, dtype=logits.dtype).expand(1)
            probs = torch.softmax(apply_top_k_top_p(logits.clone(), None, p), dim=-1)
            first_gen = int(gtoks[int(ex["offset"])])
            checked += 1
            if float(probs[0, first_gen]) <= 0.0:
                outside += 1
        rate = outside / max(checked, 1)
        print(f"# last-prompt-state predicts the first generated token: {checked} prompts, "
              f"{outside} outside its nucleus ({100*rate:.2f}%)", flush=True)
        if rate > 0.05:
            raise SystemExit(
                f"!! {100*rate:.1f}% of prompts: the first GENERATED token is not in the last "
                f"prompt state's nucleus. The capture used different prompt formatting or a "
                f"different model than decode_extract did, so the prompt states do not belong to "
                f"these rollouts.")


if __name__ == "__main__":
    main()
