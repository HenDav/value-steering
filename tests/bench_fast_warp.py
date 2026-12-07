import time

import torch
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch as ref

from value_steer.steering_ops import fast_warp_support


def t(fn, n=30):
    for _ in range(3): fn()
    torch.cuda.synchronize(); s = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - s) / n * 1e3
for name, V, k, p, R in [("gemma", 262144, 64, 0.95, 128), ("qwen35", 248320, 20, 0.95, 32), ("nemotron", 131072, -1, 0.95, 128), ("args-gemma", 262144, 10, 1.0, 128)]:
    w = (torch.randn(R, V, device="cuda") * 3).to(torch.bfloat16).float()
    kk = None if k <= 0 else torch.full((R,), k, device="cuda", dtype=torch.long); pp = None if p >= 1 else torch.full((R,), p, device="cuda")
    a = t(lambda: ref(w.clone(), kk, pp)); b = t(lambda: fast_warp_support(w, k, p)); c = t(lambda: w.clone())
    print(f"{name}: vLLM warp {a:.2f} ms, fast {b:.2f} ms (clone alone {c:.2f})", flush=True)
