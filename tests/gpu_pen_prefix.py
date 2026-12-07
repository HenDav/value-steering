"""Exact test of the runner's penalty history for coupled QFD branches (11-13, Hen: the Qwen card cell, presence 1.5); needs vLLM (GPU env).

VocabVFDModelRunner._penalized on a synthetic batch: rows with extra_args vs_pen_prefix = k must be penalised as if the prompt's last k tokens
were output (presence: logits - p on every token in prompt[-k:] + output; frequency: - f x count), rows without it exactly as vLLM's own
apply_all_penalties; repetition reads prompt and output as before. Reference = the penalty written out by hand, compared bit for bit.
  python tests/gpu_pen_prefix.py      (exit 1 on any difference)"""
import sys
import types

import torch


def main():
    from vllm.v1.sample.ops.penalties import apply_all_penalties

    from value_steer.vocab_vfd_model_runner import VocabVFDModelRunner as RunnerCls
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(0)
    V = 64
    prompts = [[3, 5, 7, 9, 11, 13], [2, 4, 6, 8], [1, 1, 2, 3, 5, 8, 13], [10, 20, 30]]
    outs = [[9, 40, 41], [8, 8, 50], [], [30, 31]]
    ks = [3, 0, 4, 1]                      # inherited output at the end of each prompt (0 = an ordinary request)
    pres = torch.tensor([1.5, 1.5, 0.7, 2.0], device=dev)
    freq = torch.tensor([0.0, 0.3, 0.0, 0.1], device=dev)
    rep = torch.tensor([1.0, 1.0, 1.2, 1.0], device=dev)
    ids = [f"r{i}" for i in range(4)]
    P = max(map(len, prompts))
    ptok = torch.tensor([p + [V] * (P - len(p)) for p in prompts], device=dev)      # vLLM pads prompt ids with vocab_size
    md = types.SimpleNamespace(no_penalties=False, output_token_ids=[list(o) for o in outs], prompt_token_ids=ptok,
                               presence_penalties=pres, frequency_penalties=freq, repetition_penalties=rep)
    ib = types.SimpleNamespace(sampling_metadata=md, req_ids=ids, update_async_output_token_ids=lambda: None)
    reqs = {r: types.SimpleNamespace(prompt_token_ids=p, sampling_params=types.SimpleNamespace(extra_args=({"vs_pen_prefix": k} if k else {})))
            for r, p, k in zip(ids, prompts, ks)}
    me = types.SimpleNamespace(input_batch=ib, requests=reqs, _pen_prefix_cache={})
    me._pen_prefix = types.MethodType(RunnerCls._pen_prefix, me)
    logits = torch.randn(4, V, generator=g).to(dev, torch.bfloat16)
    got = RunnerCls._penalized(me, logits)
    # reference 1: vLLM's own function with the augmented histories
    aug = [list(p[-k:]) + list(o) if k else list(o) for p, o, k in zip(prompts, outs, ks)]
    ref = apply_all_penalties(logits.to(torch.float32, copy=True), ptok, pres, freq, rep, aug)
    # reference 2: presence / frequency written out by hand (repetition from vLLM's on the same prompt+output set, applied first as vLLM does)
    hand = apply_all_penalties(logits.to(torch.float32, copy=True), ptok, torch.zeros_like(pres), torch.zeros_like(freq), rep, [list(o) for o in outs])
    for i, h in enumerate(aug):
        for t in set(h): hand[i, t] -= pres[i]
        for t in h: hand[i, t] -= freq[i]
    # control: without the marker the inherited tokens are NOT penalised (the bug this guards against)
    plain = apply_all_penalties(logits.to(torch.float32, copy=True), ptok, pres, freq, rep, [list(o) for o in outs])
    ok1 = torch.equal(got, ref); ok2 = torch.allclose(got, hand, atol=1e-6, rtol=0); ctl = not torch.equal(got, plain)
    row1 = torch.equal(got[1], plain[1])   # the unmarked row is exactly vLLM's own
    print(f"RESULT marker==vLLM(augmented): {ok1}  marker==hand: {ok2}  differs from unmarked (control): {ctl}  unmarked row unchanged: {row1}", flush=True)
    sys.exit(0 if (ok1 and ok2 and ctl and row1) else 1)


if __name__ == "__main__":
    main()
