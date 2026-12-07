"""ARGS pick with the candidate pi_T vs the full-softmax pi_T (the runner's eager path): count differing picks on random + peaked rows"""
import torch

from value_steer.steering_ops import candidate_warp

g = torch.Generator(device="cuda"); g.manual_seed(3); bad = tot = 0
for V, k in ((262144, 10), (248320, 10)):
    for w in (0.001, 0.5, 1.0, 1.5, 2.0):
        for rep in range(20):
            x = (torch.randn(128, V, device="cuda", generator=g) * (2 + rep % 3)).to(torch.bfloat16)
            if rep % 2: x[:, :50] += 12
            vals, idx0 = torch.topk(x, k + 32, dim=1); vals = vals.float()
            asc, idx, keep, _ = candidate_warp(vals, idx0, k, 1.0, V)
            V_ = torch.sigmoid(torch.randn(128, k + 32, device="cuda", generator=g))
            full = torch.softmax(x.float(), dim=-1).gather(1, idx)
            xm = vals[:, :1]; cand = torch.exp(asc - xm) / torch.exp(x.float() - xm).sum(-1, keepdim=True)
            def pick(pi):
                sc = (pi + w * V_).masked_fill(~keep, float("-inf")); m = sc.max(1, keepdim=True).values
                return torch.where(keep & (sc == m), idx, torch.full_like(idx, 1 << 62)).min(1).values
            bad += int((pick(full) != pick(cand)).sum()); tot += 128
print(f"ARGS picks differing: {bad}/{tot}")
