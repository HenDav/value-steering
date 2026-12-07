"""fast_head.cand_step eager vs torch.compile (dynamic batch, emulate_precision_casts): per-call GPU / CPU-launch time at the paper
shapes, and bitwise equality of the sampler logits over several batch sizes and seeds"""
import time

import torch
import torch._inductor.config as ic

ic.emulate_precision_casts = True
from value_steer.fast_head import cand_step

comp = torch.compile(cand_step, dynamic=True)
def make(R, V, H, g, peaked):
    x = torch.randn(R, V, device="cuda", generator=g) * (2 if peaked else 3)
    if peaked:
        top = torch.randint(0, V, (R, 8), device="cuda", generator=g); x.scatter_(1, top, 15 + 5 * torch.rand(R, 8, device="cuda", generator=g))
    return x.to(torch.bfloat16), torch.randn(R, H, device="cuda", dtype=torch.bfloat16, generator=g)
def timeit(fn, args):
    for _ in range(5): fn(*args)
    torch.cuda.synchronize(); s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record(); t0 = time.perf_counter()
    for _ in range(50): fn(*args)
    cpu = (time.perf_counter() - t0) / 50 * 1e3; e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / 50, cpu
bad = 0
for name, R0, V, H, k, cap in (("gemma", 128, 262144, 2560, 64, 30.0), ("qwen35", 32, 248320, 4096, 20, None)):
    g = torch.Generator(device="cuda"); g.manual_seed(1)
    W = (torch.randn(V, H, device="cuda", generator=g) * 0.02).to(torch.bfloat16); M = k + 32
    for mode in ("filter", "cd", "args"):
        for R in (R0, R0 - 3, 17, 1):
            for peaked in (False, True):
                lg, vh = make(R, V, H, g, peaked)
                for thr in (-0.5, 0.0, 0.5):
                    a = (lg, vh, W, None, cap, 1.0, thr, k, 0.95, 1.0, M, mode, 1.0, 1.0, 1.0)
                    o1, s1 = cand_step(*a); o2, s2 = comp(*a)
                    if not torch.equal(o1, o2):
                        bad += 1; print(f"  MISMATCH {name} {mode} R={R} peaked={peaked} thr={thr}: {int((o1 != o2).sum())} entries", flush=True)
        lg, vh = make(R0, V, H, g, True); a = (lg, vh, W, None, cap, 1.0, 0.0, k, 0.95, 1.0, M, mode, 1.0, 1.0, 1.0)
        ge, ce = timeit(cand_step, a); gc, cc = timeit(comp, a)
        print(f"{name} {mode} R={R0}: eager GPU {ge:.3f} / CPU {ce:.3f} ms; compiled GPU {gc:.3f} / CPU {cc:.3f} ms", flush=True)
print("TOTAL MISMATCHING CASES", bad)
