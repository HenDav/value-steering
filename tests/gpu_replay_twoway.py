"""GPU two-way check of the replay's TR at a real strength (run on a GPU node, not in the CPU suite).

TR = E_pi[min(1, mu/pi)] = 1 - TV(pi, mu) over whole capped completions, and the same number is E_mu[min(1, pi/mu)]. Forward: base's rows,
the method as the replay setting. Reverse: the method's own rows (base's rows carry it), base as the setting (the null adapter, or ActAdd
factor 0). Each direction is one process; the two TR estimates come from independent samples and must agree within sampling error.

  python tests/gpu_replay_twoway.py --direction fwd|rev --model DIR --head HEAD.bin --law T,K,P --prompts FILE.jsonl --n 256 --draws 2 \
      --cap 256 --method lora --lora ADAPTER_DIR --null-lora NULL_DIR  |  --method actadd --vectors V.pt --positions P --factor F --out OUT.json"""
import argparse, json, math, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--head", required=True); ap.add_argument("--law", required=True)
    ap.add_argument("--prompts", required=True); ap.add_argument("--n", type=int, default=48); ap.add_argument("--cap", type=int, default=256)
    ap.add_argument("--method", choices=["lora", "actadd"], required=True); ap.add_argument("--lora", default="")
    ap.add_argument("--vectors", default=""); ap.add_argument("--positions", default="post_instruction"); ap.add_argument("--factor", type=float, default=0.0)
    ap.add_argument("--thinking", choices=["on", "off", "none"], default="none"); ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--direction", choices=["fwd", "rev"], required=True); ap.add_argument("--null-lora", default="")
    ap.add_argument("--draws", type=int, default=1); ap.add_argument("--out", required=True); ap.add_argument("--ds", default="", help="dataset name for ss_gate_gen.fmt")
    ap.add_argument("--eager", action="store_true", help="diagnostic: enforce_eager (no CUDA graphs, no compile)")
    ap.add_argument("--same-seeds", action="store_true", help="diagnostic: both directions use one seed list, so rows that agree token for token "
                    "can be compared quantity by quantity across the two runs")
    ap.add_argument("--util", type=float, default=0.85); ap.add_argument("--kv-bytes", type=float, default=4e9)
    a = ap.parse_args()
    T, K, P = a.law.split(","); T, K, P = float(T), int(K), float(P)
    fwd = a.direction == "fwd"
    if a.method == "lora":
        setting = {"name": "mu" if fwd else "pi", "lora": a.lora if fwd else a.null_lora}
    else:
        setting = {"name": "mu" if fwd else "pi", "factor": a.factor if fwd else 0.0, "positions": a.positions, "vectors": a.vectors}
    vfd = {"enabled": True, "threshold": 0.5, "value_head_path": a.head, "strict": True, "mode": "trunk", "prewarp": True, "prewarp_temp": T,
           "prewarp_top_k": K, "prewarp_top_p": P, "fast_prewarp": True,
           "coupled": {"enabled": True, "replay": [setting], "replay_identity_test": not fwd}}
    if a.method == "actadd":
        vfd["actadd"] = {"enabled": True, "vectors_path": a.vectors, "positions": a.positions, "factor": 0.0}
    try:
        import ss_vllm_lora_alias_patch as _ap      # the runner repo's LoRA aliases (Gemma 4, Nemotron shared experts), as in production
        _ap.apply()
    except ImportError:
        pass
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from value_steer.coupled import resolve
    kw = dict(model=a.model, dtype="bfloat16", max_model_len=a.cap + 8192, gpu_memory_utilization=a.util, kv_cache_memory_bytes=int(a.kv_bytes), seed=0, max_num_seqs=a.max_num_seqs,
              enable_prefix_caching=False, enable_lora=True, max_loras=2, max_lora_rank=16, **({"enforce_eager": True} if a.eager else {"compilation_config": {"cudagraph_mode": "PIECEWISE", "inductor_compile_config": {"combo_kernels": True, "benchmark_combo_kernel": False, "deterministic": True}}}),
              worker_cls="value_steer.worker.ValueSteerWorker", additional_config={"vocab_vfd": vfd}, limit_mm_per_prompt={"image": 0, "video": 0})
    if "gemma" in a.model.lower(): kw["limit_mm_per_prompt"]["audio"] = 0
    llm = LLM(**kw)
    eng = llm.llm_engine; me = getattr(eng, "model_executor", None) or eng.engine_core.engine_core.model_executor
    dw = getattr(me, "driver_worker", None); R = getattr(dw, "worker", dw).model_runner
    tok = llm.get_tokenizer(); ck = {} if a.thinking == "none" else {"enable_thinking": a.thinking == "on"}
    rows = [json.loads(l) for l, _ in zip(open(a.prompts), range(a.n))]
    if a.ds:
        from ss_gate_gen import fmt                                                  # the paper's own prompt rendering (FaithEval MC format etc.)
        msgs = [fmt(a.ds, r)["prompt"] for r in rows for _ in range(a.draws)]
    else:
        msgs = [[{"role": "user", "content": r["prompt"]}] for r in rows for _ in range(a.draws)]
    prompts, extra = [], []
    for m in msgs:
        full = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **ck)
        wo = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False, continue_final_message=True, **ck)
        ids = tok.encode(full, add_special_tokens=False); n_wo = len(tok.encode(wo, add_special_tokens=False))
        prompts.append({"prompt_token_ids": ids})
        e = {"vs_seed": (7919 if (fwd or a.same_seeds) else 104729) * (len(extra) + 1)}
        if a.method == "actadd":
            # base's own rows: factor 0 forward (the setting carries the factor), the method's rows in reverse; the start always rides along
            e.update(vs_actadd_factor=0.0 if fwd else a.factor, vs_actadd_start=n_wo if len(ids) > n_wo else None)
        extra.append(e)
    sps = [SamplingParams(temperature=T, top_k=-1, top_p=1.0, max_tokens=a.cap, extra_args=e) for e in extra]
    lr = LoRARequest("base_method", 1, a.lora) if (a.method == "lora" and not fwd) else None
    outs = llm.generate(prompts, sps, use_tqdm=False, **({"lora_request": lr} if lr else {}))
    D = {k.rsplit("-", 1)[0]: v for k, v in R.coupled_dump().items()}
    full = [resolve(D[o.request_id], len(o.outputs[0].token_ids)) for o in outs]
    z = [f_["replay"][0] for f_ in full]
    t = [min(1.0, math.exp(x["d"])) if math.isfinite(x["d"]) else 0.0 for x in z]
    n = len(t); m = sum(t) / n; se = (sum((x - m) ** 2 for x in t) / (n - 1) / n) ** 0.5
    res = {"direction": a.direction, "method": a.method, "factor": a.factor if a.method == "actadd" else None, "rows": n, "TR": m, "se": se,
           "zeros_rows": sum(x["zeros"] > 0 for x in z), "mean_exp_d": sum(math.exp(x["d"]) if math.isfinite(x["d"]) else 0.0 for x in z) / n,
           "mean_len": sum(len(o.outputs[0].token_ids) for o in outs) / n, "per_row": t,
           "rows_full": [{"prompt_token_ids": p_["prompt_token_ids"], "token_ids": list(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason,
                          "lpi": f_["lpi"], "d": x["d"], "L": x["L"], "zeros": x["zeros"]}
                         for p_, o, x, f_ in zip(prompts, outs, z, full)]}
    json.dump(res, open(a.out, "w"))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "per_row"}), flush=True)


if __name__ == "__main__":
    main()
