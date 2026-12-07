"""gpu_tf_rows.py ROWS.json MODEL LORA K P DIRECTION: teacher-forced rescoring of a two-way check's saved rows (diagnostic).

A plain vLLM engine prefills every row (prompt + its tokens) with and without the adapter; the deployed law is rebuilt from the top-K raw
logprobs (top-k K, then top-p P, renormalised; T = 1). d_tf = log setting(row) - log rows' own law, as the replay's d (fwd: setting = LoRA,
rows = base; rev: setting = base, rows = LoRA). Prefill and decode numerics differ (a per-row noise floor), but the noise has no direction:
a replay that computes the wrong law shows as a TR gap and a mean d gap well outside it. Rows ending in EOS are reported apart, and with the
EOS step left out, to test whether the replay drops the last step."""
import json
import math
import sys

ROWS, MODEL, LORA, K, P, DIR = sys.argv[1:7]
K, P = int(K), float(P)
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "paper"))
import ss_vllm_lora_alias_patch as _ap

_ap.apply()
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest

res = json.load(open(ROWS)); rows = res["rows_full"]
llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.80, enable_prefix_caching=False, enable_lora=True, max_loras=1,
          max_lora_rank=16, max_logprobs=K, seed=0, limit_mm_per_prompt={"image": 0, "video": 0, **({"audio": 0} if "gemma" in MODEL.lower() else {})})
def per_token(lora):
    sp = SamplingParams(max_tokens=1, temperature=1.0, prompt_logprobs=K)
    outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_token_ids"] + r["token_ids"]) for r in rows], sp, use_tqdm=False,
                        **({"lora_request": LoRARequest("m", 1, LORA)} if lora else {}))
    allr = []
    for r, o in zip(rows, outs):
        n0 = len(r["prompt_token_ids"]); lps = []
        for t, y in enumerate(r["token_ids"]):
            d = o.prompt_logprobs[n0 + t]
            top = sorted(((v.logprob, k) for k, v in d.items() if v.rank is not None and v.rank <= K), reverse=True)[:K]
            m = max(l for l, _ in top); z = [math.exp(l - m) for l, _ in top]; Z = sum(z); keep, c = set(), 0.0
            for (l, k), w in zip(top, z):
                keep.add(k); c += w / Z
                if c >= P: break
            lps.append(float("-inf") if y not in keep else d[y].logprob - (m + math.log(sum(w for (l, k), w in zip(top, z) if k in keep))))
        allr.append(lps)
    return allr
B, Lr = per_token(False), per_token(True)
own, sett = (B, Lr) if DIR == "fwd" else (Lr, B)
def tr(ds): return sum(min(1.0, math.exp(x)) if math.isfinite(x) else 0.0 for x in ds) / len(ds)
d_tf = [sum(s) - sum(o) for s, o in zip(sett, own)]
d_tf_noeos = [sum(s[:-1]) - sum(o[:-1]) if r["finish"] == "stop" else sum(s) - sum(o) for s, o, r in zip(sett, own, rows)]
d_rp = [r["d"] for r in rows]
for name, sel in (("all", lambda r: True), ("ended with EOS", lambda r: r["finish"] == "stop"), ("hit the cap", lambda r: r["finish"] != "stop")):
    ix = [i for i, r in enumerate(rows) if sel(r)]
    if not ix: continue
    fin = [i for i in ix if math.isfinite(d_rp[i]) and math.isfinite(d_tf[i])]
    md = sum(d_rp[i] - d_tf[i] for i in fin) / max(1, len(fin))
    print(f"{DIR} {name:15s} rows {len(ix):4d}: TR replay {tr([d_rp[i] for i in ix]):.4f}  TR teacher-forced {tr([d_tf[i] for i in ix]):.4f}  "
          f"TR teacher-forced without the EOS step {tr([d_tf_noeos[i] for i in ix]):.4f}  mean(d_replay - d_tf) {md:+.3f} over {len(fin)} finite", flush=True)
