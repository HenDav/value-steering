"""fast_warp_support vs vLLM's apply_top_k_top_p_pytorch (the runner's pinned warp): exact support equality on synthetic rows that
stress ties (bf16 logits), peaked and flat rows, both warp shapes the paper uses (top-k + top-p; top-p only) and ARGS (top-k only).
Run on a GPU: python tests/test_fast_warp.py"""
import pytest
import torch

from value_steer.steering_ops import fast_warp_support

ref_warp = pytest.importorskip("vllm.v1.sample.ops.topk_topp_sampler").apply_top_k_top_p_pytorch


def rows(R, V, kind, g):
    x = torch.randn(R, V, generator=g, device="cuda")
    if kind == "flat": x = x * 1.0
    elif kind == "normal": x = x * 3.0
    elif kind == "peaked":
        x = x * 2.0; top = torch.randint(0, V, (R, 8), generator=g, device="cuda")
        x.scatter_(1, top, 15.0 + 5 * torch.rand(R, 8, generator=g, device="cuda"))
    elif kind == "coarse":                                  # few distinct values: ties everywhere, including at the k-th value
        x = (x * 2).round()
    return x.to(torch.bfloat16)

def main():
    g = torch.Generator(device="cuda"); g.manual_seed(0)
    worst = 0
    for V in (131072, 248320, 262144):
        for k, p in ((64, 0.95), (20, 0.95), (-1, 0.95), (10, 1.0), (-1, 0.9), (40, 0.8)):
            for kind in ("flat", "normal", "peaked", "coarse"):
                for T in (1.0, 0.6):
                    R = 64
                    w = rows(R, V, kind, g).float() / T
                    kk = None if k <= 0 else torch.full((R,), k, device="cuda", dtype=torch.long)
                    pp = None if p >= 1.0 else torch.full((R,), p, device="cuda", dtype=torch.float32)
                    ref = torch.isfinite(ref_warp(w.clone(), kk, pp))
                    al, redo = fast_warp_support(w.clone(), k, p)
                    if redo.any():
                        rr = redo.nonzero().squeeze(-1)
                        al[rr] = torch.isfinite(ref_warp(w[rr].clone(), None if kk is None else kk[rr], None if pp is None else pp[rr]))
                    d = (al != ref).any(dim=1)
                    worst = max(worst, int(d.sum()))
                    print(f"V={V} k={k} p={p} {kind:6s} T={T}: rows differ {int(d.sum())}/{R}, redo {int(redo.sum())}, "
                          f"mean support {ref.sum(1).float().mean():.1f}", flush=True)
    print("MAX ROWS DIFFER", worst)
    assert worst == 0

if __name__ == "__main__":
    main()
