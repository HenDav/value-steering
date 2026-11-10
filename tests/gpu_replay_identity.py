"""GPU identity test for the exact replay (run on a GPU node, not in the CPU suite).

Base's rows carry the very method one replay setting applies -- a LoRA adapter, or ActAdd at a factor with its positions rule -- so the
setting's law at every step must equal base's own law bit for bit: Delta = 0, log Lambda = 0, no zeros, on every row. This checks that a
replay setting applies a method exactly as the method's own run does (same weights, same positions, same strength), which a comparison
against a separate plain run cannot resolve below the run-to-run noise.

  python tests/gpu_replay_identity.py --model DIR --head HEAD.bin --law T,K,P --prompts FILE.jsonl --n 48 --cap 256 \
      --method lora --lora ADAPTER_DIR            |  --method actadd --vectors V.pt --positions post_instruction|all --factor F
Exits 1 unless every row is exactly 0."""
import argparse, json, math, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--head", required=True); ap.add_argument("--law", required=True)
    ap.add_argument("--prompts", required=True); ap.add_argument("--n", type=int, default=48); ap.add_argument("--cap", type=int, default=256)
    ap.add_argument("--method", choices=["lora", "actadd"], required=True); ap.add_argument("--lora", default="")
    ap.add_argument("--vectors", default=""); ap.add_argument("--positions", default="post_instruction"); ap.add_argument("--factor", type=float, default=0.0)
    ap.add_argument("--thinking", choices=["on", "off", "none"], default="none"); ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--util", type=float, default=0.85); ap.add_argument("--kv-bytes", type=float, default=4e9)
    a = ap.parse_args()
    T, K, P = a.law.split(","); T, K, P = float(T), int(K), float(P)
    if a.method == "lora":
        setting = {"name": "same", "lora": a.lora}
    else:
        setting = {"name": "same", "factor": a.factor, "positions": a.positions, "vectors": a.vectors}
    vfd = {"enabled": True, "threshold": 0.5, "value_head_path": a.head, "strict": True, "mode": "trunk", "prewarp": True, "prewarp_temp": T,
           "prewarp_top_k": K, "prewarp_top_p": P, "fast_prewarp": True,
           "coupled": {"enabled": True, "replay": [setting], "replay_identity_test": True}}
    if a.method == "actadd":
        vfd["actadd"] = {"enabled": True, "vectors_path": a.vectors, "positions": a.positions, "factor": 0.0}
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from value_steer.coupled import resolve
    kw = dict(model=a.model, dtype="bfloat16", max_model_len=a.cap + 8192, gpu_memory_utilization=a.util, kv_cache_memory_bytes=int(a.kv_bytes), seed=0, max_num_seqs=a.max_num_seqs,
              enable_prefix_caching=False, enable_lora=True, max_loras=2, max_lora_rank=16, compilation_config={"cudagraph_mode": "PIECEWISE"},
              worker_cls="value_steer.worker.ValueSteerWorker", additional_config={"vocab_vfd": vfd}, limit_mm_per_prompt={"image": 0, "video": 0})
    if "gemma" in a.model.lower(): kw["limit_mm_per_prompt"]["audio"] = 0
    llm = LLM(**kw)
    eng = llm.llm_engine; me = getattr(eng, "model_executor", None) or eng.engine_core.engine_core.model_executor
    dw = getattr(me, "driver_worker", None); R = getattr(dw, "worker", dw).model_runner
    tok = llm.get_tokenizer(); ck = {} if a.thinking == "none" else {"enable_thinking": a.thinking == "on"}
    rows = [json.loads(l) for l, _ in zip(open(a.prompts), range(a.n))]
    msgs = [[{"role": "user", "content": r["prompt"]}] for r in rows]
    prompts, extra = [], []
    for m in msgs:
        full = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **ck)
        wo = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False, continue_final_message=True, **ck)
        ids = tok.encode(full, add_special_tokens=False); n_wo = len(tok.encode(wo, add_special_tokens=False))
        prompts.append({"prompt_token_ids": ids})
        e = {"vs_seed": 1000003 * (len(extra) + 1)}
        if a.method == "actadd": e.update(vs_actadd_factor=a.factor, vs_actadd_start=n_wo if len(ids) > n_wo else None)
        extra.append(e)
    sps = [SamplingParams(temperature=T, top_k=-1, top_p=1.0, max_tokens=a.cap, extra_args=e) for e in extra]
    lr = LoRARequest("base_method", 1, a.lora) if a.method == "lora" else None
    outs = llm.generate(prompts, sps, use_tqdm=False, **({"lora_request": lr} if lr else {}))
    D = {k.rsplit("-", 1)[0]: v for k, v in R.coupled_dump().items()}
    z = [resolve(D[o.request_id], len(o.outputs[0].token_ids))["replay"][0] for o in outs]
    bad = [x for x in z if x["d"] != 0.0 or x["L"] != 0.0 or x["zeros"] != 0]
    res = {"method": a.method, "factor": a.factor, "positions": a.positions if a.method == "actadd" else None, "rows": len(z),
           "rows_not_exactly_zero": len(bad), "max_abs_d": max((abs(x["d"]) if math.isfinite(x["d"]) else float("inf")) for x in z),
           "max_L": max(x["L"] for x in z), "mean_len": sum(len(o.outputs[0].token_ids) for o in outs) / len(outs)}
    print("RESULT", json.dumps(res), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
