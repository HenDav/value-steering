# SPDX-License-Identifier: Apache-2.0
"""Pin vLLM's nucleus (top-p) filter to the PYTORCH kernel, everywhere, and prove it is pinned.

WHY. vLLM 0.19.1 has two top-p implementations and dispatches between them by batch size:

    apply_top_k_top_p(logits, k, p):
        if HAS_TRITON and logits.shape[0] >= 8: return apply_top_k_top_p_triton(...)
        return apply_top_k_top_p_pytorch(...)

They do not agree. On real floored decode logits they differ on 23.34% of rows, and the difference
is systematic, not numerical: pytorch keeps the token whose inclusive cumulative mass first reaches
top_p, triton drops it.

    p = [0.8815, 0.1185]                  -> pytorch keeps 2, triton keeps 1
    p = [0.3797, 0.3270, 0.1922, 0.1011]  -> pytorch keeps 4, triton keeps 3

Standard nucleus semantics is "the smallest set whose cumulative mass is >= top_p", which makes
PYTORCH the correct one. It reproduces at batch 1, so it is the kernels, not the dispatch.

WHAT IT BROKE. Collection ran through vfd_model_runner._warp, which calls the dispatcher with
out.unsqueeze(0) -- batch 1 -> pytorch. Deployment runs through vLLM's own
TopKTopPSampler.forward_native -> apply_top_k_top_p with the running batch (max_num_seqs=16 by
default) -> triton. Every c(alpha) was calibrated by scoring CACHED COLLECTION rollouts
(train_td_lambda._calibrate, decode_extract --phase calibrate, calibrate_threshold.py all read a
FeatureCacheDataset and invoke no sampler), so the conformal guarantee was calibrated under the
pytorch law and then deployed under the triton one.

WHAT THIS MODULE DOES. Replaces the dispatcher with the pytorch implementation and, in strict mode,
poisons the triton symbol so any path that still reaches it raises instead of silently disagreeing.
The check is BEHAVIOURAL, not an identity test on the patched attribute: it builds an input on which
the two kernels are known to differ and asserts the pinned dispatcher returns the pytorch answer.
An identity test would pass against a module that had already been re-imported elsewhere.
"""

from __future__ import annotations

import torch

_PROVENANCE: dict | None = None
_DISPATCH = {"triton": 0, "pytorch": 0, "rows_triton": 0, "rows_pytorch": 0}


def _divergent_probe(device, V=32768, B=16):
    """An input the two kernels disagree on: a few live tokens SCATTERED across a large vocabulary,
    everything else -inf. Scattering matters -- with the live tokens at indices 0,1 the kernels
    agree, which is why a first attempt at reproducing this missed it."""
    g = torch.Generator(device="cpu").manual_seed(0)
    lg = torch.full((B, V), float("-inf"), device=device)
    idx = torch.randperm(V, generator=g)[:2].tolist()
    lg[:, idx[0]] = 0.0
    lg[:, idx[1]] = float(torch.log(torch.tensor(0.1185 / 0.8815)))
    return lg


def pin_pytorch_nucleus(strict: bool = True) -> dict:
    """Force the pytorch nucleus kernel process-wide. Returns a provenance dict for sidecars.

    Idempotent. Raises RuntimeError if, after patching, the pinned dispatcher still reproduces the
    triton answer on the divergent probe."""
    global _PROVENANCE
    from vllm.v1.sample.ops import topk_topp_sampler as M

    if _PROVENANCE is not None:
        return dict(_PROVENANCE)

    pt = M.apply_top_k_top_p_pytorch
    try:
        from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton as tr
    except Exception:
        tr = None

    def _pinned(logits, k, p):
        if p is None and k is None:
            return logits
        return pt(logits, k, p)

    _pinned.__name__ = "apply_top_k_top_p_PINNED_pytorch"
    M.apply_top_k_top_p = _pinned

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lg = _divergent_probe(dev)
    pv = torch.full((lg.shape[0],), 0.9, device=dev, dtype=lg.dtype)
    n_pin = int(torch.isfinite(M.apply_top_k_top_p(lg.clone(), None, pv.clone())).sum(1)[0])
    n_pt = int(torch.isfinite(pt(lg.clone(), None, pv.clone())).sum(1)[0])
    n_tr = (int(torch.isfinite(tr(lg.clone(), None, pv.clone())).sum(1)[0]) if tr else None)

    if n_pin != n_pt:
        raise RuntimeError(f"nucleus pin failed: pinned kept {n_pin}, pytorch keeps {n_pt}")
    if n_tr is not None and n_tr == n_pt:
        # The probe no longer separates the kernels (a vLLM upgrade may have fixed triton). The pin
        # is then harmless but UNVERIFIED, and saying so is better than asserting a guarantee the
        # probe cannot support.
        verified = False
    else:
        verified = True

    if strict and tr is not None:
        def _poisoned(*a, **kw):
            raise RuntimeError(
                "apply_top_k_top_p_triton was reached despite the pytorch nucleus pin. The two "
                "kernels disagree on ~23% of floored decode rows, so this path would silently "
                "change the sampling law. Fix the caller; do not unpin.")
        M.apply_top_k_top_p_triton = _poisoned
        import vllm.v1.sample.ops.topk_topp_triton as T
        T.apply_top_k_top_p_triton = _poisoned

    _PROVENANCE = {
        "nucleus_kernel": "pytorch-pinned",
        "reason": "vllm 0.19.1 dispatches to a triton top-p kernel at batch>=8 that drops the "
                  "token crossing top_p; collection ran at batch 1 (pytorch) and deployment at "
                  "batch 16 (triton), so the two laws differed on 23.34% of rows",
        "probe_tokens_kept": {"pinned": n_pin, "pytorch": n_pt, "triton": n_tr},
        "probe_separates_kernels": verified,
        "triton_poisoned": bool(strict and tr is not None),
    }
    return dict(_PROVENANCE)


def provenance() -> dict:
    """-> the pin record for a sidecar, or an explicit unpinned marker."""
    return dict(_PROVENANCE) if _PROVENANCE else {"nucleus_kernel": "UNPINNED (vllm dispatch)"}


def instrument_dispatch() -> dict:
    """Count which kernel vLLM's dispatcher actually takes, WITHOUT changing behaviour.

    The unpinned law is not "triton": apply_top_k_top_p routes by logits.shape[0] >= 8, and that is
    the number of sequences the scheduler happens to be running, so ramp-up, the tail, and any step
    with fewer than 8 live requests fall back to pytorch. The unpinned law is therefore a MIXTURE
    whose weight is scheduler occupancy, and any severity number has to be stated against the
    measured mixture rather than an assumed pure-triton law.

    Mutually exclusive with pin_pytorch_nucleus: pinning makes the dispatch trivially 100% pytorch.
    Call this only in the unpinned arm."""
    from vllm.v1.sample.ops import topk_topp_sampler as M
    if _PROVENANCE is not None:
        raise RuntimeError("instrument_dispatch() after pin_pytorch_nucleus(): the dispatch is "
                           "pinned, so counting it measures the pin, not the scheduler")
    inner = M.apply_top_k_top_p

    def _counting(logits, k, p):
        if p is not None or k is not None:
            n = int(logits.shape[0])
            if M.HAS_TRITON and n >= 8:
                _DISPATCH["triton"] += 1
                _DISPATCH["rows_triton"] += n
            else:
                _DISPATCH["pytorch"] += 1
                _DISPATCH["rows_pytorch"] += n
        return inner(logits, k, p)

    _counting.__name__ = "apply_top_k_top_p_COUNTING"
    M.apply_top_k_top_p = _counting
    return dispatch_counts()


def dispatch_counts() -> dict:
    """-> call/row counts per kernel and the realized triton fraction (by ROWS, which is the fraction
    of decode steps actually filtered by the triton kernel)."""
    d = dict(_DISPATCH)
    calls = d["triton"] + d["pytorch"]
    rows = d["rows_triton"] + d["rows_pytorch"]
    d["calls"] = calls
    d["rows"] = rows
    d["triton_frac_calls"] = (d["triton"] / calls) if calls else None
    d["triton_frac_rows"] = (d["rows_triton"] / rows) if rows else None
    return d
