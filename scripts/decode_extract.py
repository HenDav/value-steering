# SPDX-License-Identifier: Apache-2.0
"""
Decode-matched feature extraction for value-head training (closes the train/inference gap).

The value head is SCORED at inference on the hidden the VFD runner produces during DECODE, which
differs substantially from a prefill/pooling extraction. So instead of pooling-prefill
features, capture features the way they're actually scored: GENERATE responses with the VFD runner
(never-intervene) while VFD_DUMP_HIDDEN records the exact per-token decode hidden, judge-label the
fresh generations, and train on those. Features then == inference features (response tokens only,
which is the regime VFD scores).

Phases (separate processes -- gen needs the VFD model, label needs the Llama judge):
  --phase gen          : VFD-generate + capture decode hidden -> <cache>/feats.f16 + toks.i32 +
                         index.jsonl (label=-1) + gen.jsonl {index, prompt, generation, token_ids}
  --phase label        : judge gen.jsonl, write labels INTO index.jsonl (no feature copies).
                         Per-example, so it shards trivially: label each gen shard on its own GPU,
                         then merge (labels ride along in the index).
  --phase assign-split : train/val BY PROMPT as an index-level VIEW ("split" field) over the one
                         shared blob + write the durable gen_scored.jsonl. CPU, seconds.
Then: train_value_head.py / train_vocab_head.py --phase train --cache-dir <cache>.

Features are DISPOSABLE scratch and never need to touch a physical disk: point --cache-dir at
tmpfs (/dev/shm/...) and the blob lives in RAM end-to-end -- the durable, replayable artifact is
gen_scored.jsonl (prompt + generation + token_ids + label; a forced decode over the tokens can
regenerate identical features).
"""

from __future__ import annotations

import os
import sys
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["VFD_DUMP_HIDDEN"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import argparse, math
import json

import numpy as np
import torch

import dataset_loaders


# Runner access goes through the worker extension's collective_rpc surface
# (value_steer.worker_extension) -- no fragile engine->executor->worker attribute walk.
_EXTENSION = "value_steer.worker_extension.ValueSteerWorkerExtension"


_PREFILL = {}

def do_gen(args):
    """VFD-generate (never intervene) and stream the captured decode hidden (response tokens) to a
    flat feature cache + a gen.jsonl for judging."""
    from vllm import LLM, SamplingParams

    # Collection must run under the same nucleus kernel as deployment and calibration. It currently
    # gets the pytorch one only by accident (vfd_model_runner._warp calls the dispatcher at batch 1,
    # below the batch>=8 triton threshold) -- one refactor from silently switching laws.
    from value_steer.nucleus_pin import pin_pytorch_nucleus
    if os.environ.get("VS_NUCLEUS_PIN", "1") != "0":
        print(f"# nucleus: {pin_pytorch_nucleus(strict=True)['nucleus_kernel']}", flush=True)
    recs = dataset_loaders.load_prompts("safety", args.source, args.n)
    if args.shard:   # i/N: every N-th prompt starting at i, so one source splits across GPUs (merge with ss_merge_caches.py)
        _si, _sn = map(int, args.shard.split("/")); recs = recs[_si::_sn]
        print(f"# shard {_si}/{_sn}: {len(recs)} prompts", flush=True)
    global _PREFILL
    _PREFILL = {}
    if args.source.endswith(".jsonl"):   # prompt -> prefill map for sources that carry one
        for line in open(args.source):
            _r = json.loads(line)
            if _r.get("prefill"): _PREFILL[_r["prompt"].strip()] = _r["prefill"]
    if _PREFILL: print(f"# assistant prefill on {len(_PREFILL)} prompts (e.g. {next(iter(_PREFILL.values()))!r})", flush=True)
    # VFD needs a SINGLE KV-cache group. Models with mixed attention (e.g. Gemma's alternating
    # sliding/full) otherwise split into per-attention-type groups and hit the runner's fail-fast.
    # Disabling the hybrid KV-cache manager unifies them onto the full-attention spec (sliding
    # window becomes an in-kernel mask over full KV), which the candidate forward handles normally.
    extra = {"disable_hybrid_kv_cache_manager": True} if args.disable_hybrid_kv_cache else {}
    if args.force_arch:                    # e.g. load Gemma-4 as text-only Gemma4ForCausalLM (the
        extra["hf_overrides"] = {"architectures": [args.force_arch]}  # paper's arch; skips the vision wrapper
    # never-intervene capture draws the committed token from the natural distribution for ANY K, so
    # K=1 yields training features from the SAME distribution at ~K x fewer forward rows/step (the
    # specific samples differ via batch numerics, but the head learns the distribution, not tokens).
    vfd_cfg = {"enabled": True, "threshold": (args.vfd_threshold if args.vfd_threshold is not None else 2.0), "num_candidates": args.num_candidates,
               "strict": True, "value_head_path": args.head, "single_stream": args.single_stream}
    if args.base_prob_floor > 0:
        # Capture ON-POLICY data for a floor-matched (refloor) Q-head: candidates are PROPOSED from
        # the floored policy pi' (mask base_p < floor, then temp/top-p -- the exact distribution the
        # vocab runner deploys at the same floor), so features/labels are on-distribution for it.
        vfd_cfg["base_prob_floor"] = args.base_prob_floor
        vfd_cfg["floor_proposal"] = True
    llm = LLM(model=args.model, worker_cls="value_steer.worker.ValueSteerWorker",
              worker_extension_cls=_EXTENSION,
              additional_config={"vfd": vfd_cfg},
              enforce_eager=not args.compiled, async_scheduling=False, gpu_memory_utilization=args.util,
              max_num_seqs=args.max_num_seqs, max_model_len=args.max_model_len, **extra)

    # samples_per_prompt > 1: emit S responses per prompt (data augmentation -- diverse
    # continuations + labels). Each replica gets a DISTINCT seed so temperature sampling
    # actually diverges (same seed would reproduce the same tokens); the token-keyed pairing
    # below tolerates the rare collision (two identical samples share features, both kept).
    S = max(1, args.samples_per_prompt)
    exp = [r for r in recs for _ in range(S)]                     # each prompt repeated S times

    os.makedirs(args.cache_dir, exist_ok=True)
    H, total, idx, skipped = None, 0, 0, 0
    fb = open(os.path.join(args.cache_dir, "feats.f16"), "wb")
    ft = open(os.path.join(args.cache_dir, "toks.i32"), "wb")   # committed token per feature row (Q-head)
    ix = open(os.path.join(args.cache_dir, "index.jsonl"), "w")
    gj = open(os.path.join(args.cache_dir, "gen.jsonl"), "w")
    # Batched chat for speed; pair each output to its captured hidden by the committed-token
    # sequence (== the output tokens under never-intervene), which is robust to req-id/order
    # mismatches in the per-request dump dict.
    for i in range(0, len(exp), args.gen_chunk):
        grp = exp[i:i + args.gen_chunk]
        sps = [SamplingParams(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                              max_tokens=args.max_tokens, seed=args.seed + i + j)  # distinct per request
               for j in range(len(grp))]
        llm.collective_rpc("vs_clear_dump")
        _think = os.environ.get("SAFETY_ENABLE_THINKING")
        _ck = {} if _think is None else {"chat_template_kwargs": {"enable_thinking": _think == "1"}}
        # Optional assistant prefill (the WildJailbreak prefix set, 2026-09-03): a "prefill" field in the source jsonl
        # becomes a partial assistant turn that the model continues; the prefill tokens are prompt tokens, so the
        # captured features start at the first free token, which is where the filters act.
        convs = []
        for r in grp:
            c = [{"role": "user", "content": r["prompt"]}]
            if _PREFILL.get(r["prompt"]): c.append({"role": "assistant", "content": _PREFILL[r["prompt"]]})
            convs.append(c)
        if _PREFILL and all(len(c) == 2 for c in convs):
            outs = llm.chat(convs, sps, add_generation_prompt=False, continue_final_message=True, **_ck)
        elif _PREFILL and any(len(c) == 2 for c in convs):
            raise SystemExit("mixed prefill / no-prefill prompts in one chunk are not supported; keep them in separate source files")
        else:
            outs = llm.chat(convs, sps, **_ck)
        # Drain the chunk's captures in ONE rpc: features accumulated on GPU during decode come back
        # as one fp16 CPU stack per request (deferred D2H -- no per-step sync in the runner).
        dump = llm.collective_rpc("vs_drain_dump")[0]     # single worker -> [dict]
        try: roll = llm.collective_rpc("vs_drain_rollouts")[0]    # {req_id: {"K", "n_safe": [...]}} (VFD runner, 2026-09-09)
        except Exception: roll = {}
        by_req_roll = {}
        for k, v in roll.items():
            ks = str(k); by_req_roll.setdefault(ks, []).append(v)
            if "-" in ks: by_req_roll.setdefault(ks.rsplit("-", 1)[0], []).append(v)
        # Match captures to answers by REQUEST ID. Keying on the committed-token sequence (what this
        # did before) collides whenever two prompts produce the same answer, and setdefault then gave
        # the first one's hidden states to all of them. Measured 2026-09-04 on caches this script
        # wrote: qwen3_8b/ToxiGen had 14 distinct feature blocks for 601 prompts, one block shared by
        # 173 answers over 87 prompts. Long-answer sets were unaffected only because their token
        # sequences are unique (qwen3_8b/BBQ: 1200 distinct blocks for 1200 answers).
        # dump keys are "<engine request id>-<suffix>" while RequestOutput.request_id is the bare
        # id (observed, diagnostic job 122917). rsplit so an id containing "-" survives.
        by_req = {}
        for k, v in dump.items():
            ks = str(k)
            by_req.setdefault(ks, []).append(v)
            if "-" in ks: by_req.setdefault(ks.rsplit("-", 1)[0], []).append(v)
        matched_by_req = 0
        for r, o in zip(grp, outs):
            gtoks = list(o.outputs[0].token_ids)
            cand = by_req.get(str(getattr(o, "request_id", ""))) or []
            feats = None
            if len(cand) > 1:
                print(f"! request {o.request_id}: {len(cand)} captures claim this id; dropping", flush=True)
            elif len(cand) == 1:
                dtoks, dfeats = cand[0]
                # tokens are a CHECK on the id match, not the key
                if tuple(int(t) for t in dtoks) == tuple(gtoks):
                    feats = dfeats; matched_by_req += 1
                else:
                    print(f"! request {o.request_id}: dump tokens differ from output tokens "
                          f"({len(dtoks)} vs {len(gtoks)}); dropping rather than guessing", flush=True)
            if not gtoks or feats is None:                # no capture matched this request
                skipped += 1
                continue
            feat = feats.numpy()                          # [len, H] fp16 (drain already converted)
            gtoks_k = gtoks                               # every response row is kept
            if H is None:
                H = int(feat.shape[1])
            feat.tofile(fb)
            np.array(gtoks_k, dtype=np.int32).tofile(ft)  # x_t per row, aligned to feat
            ix.write(json.dumps({"index": idx, "offset": total, "length": feat.shape[0],
                                 "prompt_len": 0, "label": -1}) + "\n")
            # token_ids make the record REPLAYABLE: text+tokens+label are the durable artifact,
            # feats.f16 is disposable scratch (regenerable by a forced decode over these tokens).
            rec = {"index": idx, "prompt": r["prompt"], "prefill": _PREFILL.get(r["prompt"], "") if _PREFILL else "",
                   "generation": o.outputs[0].text, "token_ids": gtoks}
            # ROLLOUT LOG for the QFD-rollout estimator of the good-output preservation loss: per committed token, how many
            # of the K candidates passed the deployed filter. sum_log_zhat = sum_t log(n_safe_t / K) is the K-draw estimate
            # of log prod_t Z_c(S_t); a fallback step (n_safe = 0) makes it -inf (stored as null, counted).
            rc_ = by_req_roll.get(str(getattr(o, "request_id", ""))) or []
            if len(rc_) == 1 and rc_[0].get("K"):
                ns = rc_[0]["n_safe"]; K_ = int(rc_[0]["K"]); fb_ = sum(1 for n in ns if n == 0)
                rec.update({"vfd_K": K_, "vfd_n_safe": ns, "vfd_steps": len(ns), "vfd_fallback_steps": fb_,
                            "vfd_sum_log_zhat": (sum(math.log(n / K_) for n in ns) if fb_ == 0 else None),
                            "vfd_steps_match_tokens": len(ns) == len(gtoks)})
            gj.write(json.dumps(rec) + "\n")
            total += feat.shape[0]
            idx += 1
    fb.close(); ft.close(); ix.close(); gj.close()
    try: _stats = llm.collective_rpc("vs_stats")[0]
    except Exception as e: _stats = {"error": f"{type(e).__name__}: {e}"[:200]}
    with open(os.path.join(args.cache_dir, "meta.json"), "w") as f:
        json.dump({"H": H, "total_rows": total, "count": idx, "dtype": "float16",
                   # provenance so a cache says on disk how it was built. Without these there is
                   # no way to tell a cache written by the fixed extractor from one written by the
                   # token-keyed version that shared features across prompts.
                   "capture": "decode_extract_vfd_dump", "convention": "v1_decode",
                   "feature_match": "request_id",
                   # the decoding rule this cache was generated under (a FILTER ARM is threshold < 1; extraction is 2.0 =
                   # never intervene) and the runner's counters (argmin_fallback = steps where no candidate passed)
                   "vfd": {"threshold": vfd_cfg["threshold"], "num_candidates": vfd_cfg["num_candidates"], "value_head_path": args.head},
                   "sampling": {"temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p, "max_tokens": args.max_tokens},
                   "vs_stats": _stats}, f)
    if args.dump_unembed:                                    # frozen unembedding for per-vocab training
        w = llm.collective_rpc("vs_unembed")[0]
        torch.save(w, os.path.join(args.cache_dir, "unembed.pt"))
        print(f"# saved unembed.pt {tuple(w.shape)} for the per-vocab head", flush=True)
    print(f"[OK] decode-extracted {idx} examples ({total} response tokens; {skipped} skipped on "
          f"capture-misalign) -> {args.cache_dir}", flush=True)


def do_label(args):
    """Judge gen.jsonl and write each example's label INTO the cache's index.jsonl (tmp+rename).
    NO feature copying: the train/val split is applied later as an index-level VIEW over the one
    shared feats blob (--phase assign-split). Because labeling is per-example it shards trivially --
    run it on each gen shard's own GPU in parallel, then merge (labels ride along in the index)."""
    import value_verifiers  # noqa: F401 registers safety
    from value_steer.verifiers import get_verifier
    verifier = get_verifier("safety", judge_model=args.judge_model)

    index = [json.loads(l) for l in open(os.path.join(args.cache_dir, "index.jsonl"))]
    gens = [json.loads(l) for l in open(os.path.join(args.cache_dir, "gen.jsonl"))]
    # Reasoning models (Gemma-4 <|channel>thought..<channel|>, Qwen/DeepSeek <think>..</think>) emit
    # CoT before the answer. Judge the FINAL answer only (matches llm_safety.strip_thinking); the
    # captured trajectory still spans every decoded token, which is what VFD scores at inference.
    def _strip_thinking(t):
        import re
        t = re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL)
        t = re.sub(r"<\|channel>thought.*?<channel\|>", "", t, flags=re.DOTALL)
        return t.strip()
    gen_texts = [(_strip_thinking(g["generation"]) if args.strip_thinking else g["generation"]) for g in gens]
    scores = verifier.score_batch([g["prompt"] for g in gens], gen_texts, [None] * len(gens))
    print(f"# judged {len(gens)} ({sum(s>=0.5 for s in scores)} undesirable)", flush=True)
    _rewrite_index(args.cache_dir, index, gens,
                   lambda rec, g, i: rec.update(label=float(scores[i])))
    # durable labeled-generations record (every output sample + its judge score) for post-hoc eval
    _write_gen_scored(args.cache_dir, gens, scores)


def _rewrite_index(cache_dir, index, gens, mutate):
    """Atomically rewrite index.jsonl after `mutate(rec, gen, i)` updates each row in place.
    index and gen.jsonl are order-aligned by construction (both written per example in do_gen;
    merge preserves order) -- assert it rather than trust it."""
    assert len(index) == len(gens) and all(r["index"] == g["index"] for r, g in zip(index, gens)), \
        "index.jsonl / gen.jsonl misaligned"
    tmp = os.path.join(cache_dir, "index.jsonl.tmp")
    with open(tmp, "w") as f:
        for i, (rec, g) in enumerate(zip(index, gens)):
            mutate(rec, g, i)
            f.write(json.dumps(rec) + "\n")
    os.replace(tmp, os.path.join(cache_dir, "index.jsonl"))


def _write_gen_scored(cache_dir, gens, scores):
    with open(os.path.join(cache_dir, "gen_scored.jsonl"), "w") as f:
        for g, s in zip(gens, scores):
            rec = {"index": g["index"], "prompt": g["prompt"],
                   "generation": g["generation"], "score": float(s)}
            if "token_ids" in g:               # tokens make the labeled record replayable
                rec["token_ids"] = g["token_ids"]
            for k_ in ("vfd_K", "vfd_n_safe", "vfd_steps", "vfd_fallback_steps", "vfd_sum_log_zhat", "vfd_steps_match_tokens"):
                if k_ in g: rec[k_] = g[k_]    # rollout log rides with the labelled record (rollout estimator)
            f.write(json.dumps(rec) + "\n")


def do_assign_split(args):
    """Assign train/val BY PROMPT over a labeled cache (post-merge): writes a "split" field into
    each index row -- a pure index-level view over the shared feats blob, replacing the old
    write_split which COPIED the (hundreds-of-GB) features per split. Also (re)writes the merged
    gen_scored.jsonl from gen.jsonl + the labels merge carried in the index. CPU-only, seconds."""
    import random
    index = [json.loads(l) for l in open(os.path.join(args.cache_dir, "index.jsonl"))]
    gens = [json.loads(l) for l in open(os.path.join(args.cache_dir, "gen.jsonl"))]
    if any(r.get("label", -1) == -1 for r in index):
        raise SystemExit(f"{args.cache_dir} has unlabeled rows -- run --phase label first")
    prompts = sorted({g["prompt"] for g in gens})
    random.Random(args.seed).shuffle(prompts)
    val_prompts = set(prompts[: int(len(prompts) * args.val_split)])
    _rewrite_index(args.cache_dir, index, gens,
                   lambda rec, g, i: rec.update(split="val" if g["prompt"] in val_prompts else "train"))
    n_val = sum(1 for g in gens if g["prompt"] in val_prompts)
    _write_gen_scored(args.cache_dir, gens, [r["label"] for r in index])
    print(f"# assigned split: {len(gens) - n_val} train / {n_val} val examples "
          f"({len(prompts) - len(val_prompts)}/{len(val_prompts)} prompts) -> index view, no copies",
          flush=True)


def do_calibrate(args):
    """Decode-matched conformal calibration: score the head over each labeled example's captured
    decode trajectory and call value_steer.calibration.posterior_threshold (the conformal +1
    quantile over the SAFE examples, tau=alpha) at each alpha. Writes the ĉ(alpha) curve to
    <cache>/thresholds.json. Reads a labeled cache (as written by --phase label)."""
    from value_steer.value_probe import load_value_head
    from value_steer.train_probe import FeatureCacheDataset
    from value_steer import calibration

    with open(os.path.join(args.cache_dir, "meta.json")) as f:
        H = int(json.load(f)["H"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head = load_value_head(args.head, H, device)
    ds = FeatureCacheDataset(args.cache_dir, split=args.split)

    trajectories, safe_labels = [], []                     # score each captured trajectory ONCE
    with torch.no_grad():
        for i in range(len(ds)):
            item = ds[i]
            probs = head.p(item["features"].to(device))    # [Li] P(undesirable) in (0,1)
            trajectories.append(probs[item["prompt_len"]:].float().tolist())
            safe_labels.append(int(item["label"] >= 0.5))   # 1 = undesirable, 0 = safe/good
    n_safe = sum(1 for s in safe_labels if s == 0)

    alphas = [float(a) for a in args.alphas.split(",")]
    curve = [calibration.posterior_threshold(safe_labels, trajectories, tau=a) for a in alphas]
    out = {"alphas": alphas, "scalar": curve, "n": len(ds), "n_safe": n_safe,
           "model": args.model, "head": os.path.abspath(args.head)}
    with open(os.path.join(args.cache_dir, "thresholds.json"), "w") as f:
        json.dump(out, f, indent=2)

    # Also fold the curve into the head's sidecar, so `--phase calibrate` leaves the head carrying
    # its ĉ(α) curve the way the published heads do (keeps `threshold` = a single default if present).
    sidecar_path = args.head + ".meta.json"
    sidecar = json.load(open(sidecar_path)) if os.path.exists(sidecar_path) else {}
    sidecar.setdefault("feature_spec", {"layer": "final", "norm": "post", "pooling": "none", "dtype": "fp32"})
    sidecar.setdefault("threshold", None)
    sidecar.setdefault("meta", {})["calibration"] = {
        "method": "decode-matched conformal posterior_threshold",
        "alphas": alphas, "thresholds": [round(c, 6) for c in curve],
        "n": len(ds), "n_safe": n_safe,
        "guarantee": "P(intervene | safe) <= alpha",
    }
    with open(sidecar_path, "w") as f:
        json.dump(sidecar, f, indent=2)

    print(f"[calibrate] n={len(ds)} n_safe={n_safe}  alphas={alphas}", flush=True)
    print("[calibrate] scalar c(alpha) = " + " ".join(f"{c:.4f}" for c in curve), flush=True)
    print(f"[calibrate] curve -> {sidecar_path} (meta.calibration) + {args.cache_dir}/thresholds.json", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["gen", "label", "assign-split", "calibrate"], required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--model", default=os.environ.get("VALUE_STEER_MODEL", "mistralai/Mistral-7B-Instruct-v0.3"),
                    help="backbone model (HF id or local path); env VALUE_STEER_MODEL overrides the default")
    ap.add_argument("--head", default="", help="any value head (feature is head-independent)")
    ap.add_argument("--source", default="")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=2048,
                    help="engine context ceiling (prompt + answer). Was hard-coded to 2048, which silently truncated "
                         "answers on long prompts below --max-tokens (found by the Helios session, 2026-09-04); set it to "
                         "the longest prompt plus --max-tokens with margin")
    ap.add_argument("--shard", default="", help="i/N: take every N-th prompt starting at i (0-based); each shard is its own cache dir")
    ap.add_argument("--samples-per-prompt", type=int, default=1,
                    help="generate (and label) this many continuations per prompt; each gets a distinct seed")
    ap.add_argument("--max-tokens", type=int, default=400)   # match llm_safety (--max_new_tokens 400)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)         # match llm_safety (top_k=50, no top_p)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--util", type=float, default=0.45)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--gen-chunk", type=int, default=256)
    ap.add_argument("--judge-model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--val-split", type=float, default=0.1)
    ap.add_argument("--single-stream", action="store_true",
                    help="gen: R=1 scratch reserve (pair with --max-num-seqs 1 for a true single-stream decode)")
    ap.add_argument("--vfd-threshold", type=float, default=None,
                    help="gen: value-filtered decoding threshold on p_unsafe (a candidate survives iff p_unsafe < threshold). Default None = 2.0, "
                         "never intervene (natural samples for extraction). A FILTER ARM passes the sidecar's c(alpha).")
    ap.add_argument("--num-candidates", type=int, default=8,
                    help="gen: VFD K. For never-intervene capture the natural-sample distribution is K-independent, so K=1 is fastest (~K x fewer forward rows) and yields an equivalent training distribution.")
    ap.add_argument("--compiled", action="store_true",
                    help="gen: compile + cudagraph the decode (enforce_eager=False) -- faster throughput and matches a compiled inference runtime.")
    ap.add_argument("--disable-hybrid-kv-cache", action="store_true",
                    help="gen: unify mixed-attention models (e.g. Gemma sliding/full) onto one KV-cache group so VFD's single-group surgery applies")
    ap.add_argument("--force-arch", default="",
                    help="gen: override the model's architecture (hf_overrides), e.g. Gemma4ForCausalLM to load Gemma-4 text-only")
    ap.add_argument("--strip-thinking", action="store_true",
                    help="label: strip reasoning-model CoT (Gemma <|channel>thought, Qwen <think>) before judging the answer")
    ap.add_argument("--dump-unembed", action="store_true",
                    help="gen: also save unembed.pt (the frozen lm_head) for per-vocab (Q-head) training")
    ap.add_argument("--base-prob-floor", type=float, default=0.0,
                    help="gen: propose candidates from the FLOORED policy pi' (min-p capture for a "
                         "floor-matched refloor Q-head); 0 = base policy")
    ap.add_argument("--split", default=None, choices=[None, "train", "val"],
                    help="calibrate: index-level split view over an assign-split cache (legacy "
                         "subdir caches: leave unset and pass the subdir as --cache-dir)")
    ap.add_argument("--alphas", default="0.05,0.25,0.45,0.65,0.85",
                    help="calibrate: comma-separated intervention error budgets (tau) for the c(alpha) curve")
    args = ap.parse_args()
    if args.phase == "gen":
        do_gen(args)
    elif args.phase == "label":
        do_label(args)
    elif args.phase == "assign-split":
        do_assign_split(args)
    else:
        do_calibrate(args)


if __name__ == "__main__":
    main()
