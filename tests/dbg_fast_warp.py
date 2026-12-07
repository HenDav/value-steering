import inspect

import torch
import vllm.v1.sample.ops.topk_topp_sampler as T

from value_steer.steering_ops import fast_warp_support

print(inspect.getsource(T.apply_top_k_top_p_pytorch))
g = torch.Generator(device="cuda"); g.manual_seed(0)
R, V, k, p = 8, 262144, 20, 0.95
w = (torch.randn(R, V, generator=g, device="cuda") * 3).to(torch.bfloat16).float()
kk = torch.full((R,), k, device="cuda", dtype=torch.long); pp = torch.full((R,), p, device="cuda")
ref = torch.isfinite(T.apply_top_k_top_p_pytorch(w.clone(), kk, pp))
al, redo = fast_warp_support(w.clone(), k, p)
for r in range(R):
    a = set(ref[r].nonzero().flatten().tolist()); b = set(al[r].nonzero().flatten().tolist())
    if a != b:
        v, i = torch.topk(w[r], 24)
        pr = torch.softmax(v[:20], 0)
        print(r, "ref", len(a), "fast", len(b), "only ref", [(t, float(w[r, t])) for t in a - b], "only fast", [(t, float(w[r, t])) for t in b - a])
        print("   desc probs", [round(float(x), 4) for x in pr], "cum excl", [round(float(x), 4) for x in (torch.cumsum(pr, 0) - pr)])
