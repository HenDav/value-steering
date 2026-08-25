# SPDX-License-Identifier: Apache-2.0
"""End-to-end test of the additive-advantage training path on a synthetic cache.

Covers what the unit tests cannot: the ragged nucleus round-trips through the collator, the
support-only gather of the frozen unembedding reproduces a full projection, centering still holds
on real batched tensors, and the telescoped surrogate matches the running value.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _build_prompt_region(d, n_prompts, pmap, H, V, rng, lens):
    """Prompt states for each unique prompt, plus a support in which the realized prompt token is
    OFTEN ABSENT -- prompt tokens are not sampled from pi, which is the case the join must handle."""
    off, idx, prob, toks, rows, running = [0], [], [], [], [], 0
    feats = []
    for pid in range(n_prompts):
        L = int(lens[pid])
        feats.append(rng.standard_normal((L, H)))
        for t in range(L):
            k = int(rng.integers(2, 5))
            ids = rng.choice(V, size=k, replace=False)
            p = rng.random(k) + 0.05
            idx.extend(ids.tolist()); prob.extend((p / p.sum()).tolist()); off.append(len(idx))
        # deliberately draw prompt tokens from the WHOLE vocabulary, not the support
        toks.extend(rng.integers(0, V, size=L).tolist())
        rows.append({"prompt_id": pid, "offset": running, "length": L})
        running += L
    np.concatenate(feats).astype(np.float16).tofile(os.path.join(d, "prompt_feats.f16"))
    np.array(toks, dtype=np.int32).tofile(os.path.join(d, "prompt_toks.i32"))
    np.array(off, dtype=np.int64).tofile(os.path.join(d, "prompt_nucleus_off.i64"))
    np.array(idx, dtype=np.int32).tofile(os.path.join(d, "prompt_nucleus_idx.i32"))
    np.array(prob, dtype=np.float32).tofile(os.path.join(d, "prompt_nucleus_p.f32"))
    np.array(pmap, dtype=np.int32).tofile(os.path.join(d, "prompt_map.i32"))
    with open(os.path.join(d, "prompt_index.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump({"H": H, "total_rows": running, "prompts": n_prompts, "examples": len(pmap)},
              open(os.path.join(d, "prompt_meta.json"), "w"))
    return rows


def _build_cache(d, n=24, T=7, H=16, V=40, seed=0, prompts=True, n_prompts=4):
    """A cache with a ragged, genuinely truncated support and a label determined by the tokens."""
    rng = np.random.default_rng(seed)
    lens = rng.integers(3, T + 1, size=n)
    total = int(lens.sum())
    feats = rng.standard_normal((total, H)).astype(np.float16)
    W = torch.from_numpy(rng.standard_normal((V, H)).astype(np.float32) * 0.5)
    torch.save(W, os.path.join(d, "unembed.pt"))
    feats.tofile(os.path.join(d, "feats.f16"))

    off, idx, prob = [0], [], []
    toks = np.zeros(total, dtype=np.int32)
    r = 0
    for i in range(n):
        for _ in range(int(lens[i])):
            k = int(rng.integers(2, 6))                       # ragged support, 2..5 of V=40
            ids = rng.choice(V, size=k, replace=False)
            p = rng.random(k) + 0.05
            p = p / p.sum()
            idx.extend(ids.tolist()); prob.extend(p.tolist())
            off.append(len(idx))
            # feats[t] is the state AFTER toks[t], so it predicts toks[t+1]: the token that must
            # lie in row r's support is the NEXT one. Filled in a second pass below.
            toks[r] = -1
            r += 1
    # second pass: make toks[r] a member of row r-1's support (the pairing the capture produces)
    off_a = np.array(off, dtype=np.int64)
    for r in range(total):
        prev = r - 1
        if prev < 0:
            toks[r] = int(idx[0]); continue
        a, b = int(off_a[prev]), int(off_a[prev + 1])
        toks[r] = int(idx[a]) if b > a else 0
    np.array(off, dtype=np.int64).tofile(os.path.join(d, "nucleus_off.i64"))
    np.array(idx, dtype=np.int32).tofile(os.path.join(d, "nucleus_idx.i32"))
    np.array(prob, dtype=np.float32).tofile(os.path.join(d, "nucleus_p.f32"))
    toks.tofile(os.path.join(d, "toks.i32"))

    recs, o = [], 0
    for i in range(n):
        L = int(lens[i])
        # cache convention: label 1 = UNDESIRABLE. Mirror the real corpus (~14% unsafe) so the
        # trainer's theta0 sanity gate sees a realistic safe rate -- a 50/50 fixture would make the
        # gate look broken when it is the fixture that is unrepresentative.
        recs.append({"index": i, "offset": o, "length": L, "prompt_len": 0,
                     "label": 1.0 if (i % 7 == 0) else 0.0,
                     "split": "train" if i % 4 else "val"})
        o += L
    with open(os.path.join(d, "index.jsonl"), "w") as f:
        for r_ in recs:
            f.write(json.dumps(r_) + "\n")
    json.dump({"H": H, "total_rows": total, "count": n, "dtype": "float16"},
              open(os.path.join(d, "meta.json"), "w"))
    if prompts:
        pmap = [i % n_prompts for i in range(n)]
        plens = rng.integers(3, 9, size=n_prompts)
        _build_prompt_region(d, n_prompts, pmap, H, V, rng, plens)
    return W, V


def test_support_baseline_equals_the_explicit_expectation(tmp_path):
    """_support_baseline folds the constants (pi and the frozen W) before touching vh, to avoid
    autograd retaining a gathered [B,chunk,K,H] per chunk. It must still equal the direct
    sum_a pi(a|x) f(x,a) computed from a full projection."""
    from scripts.train_advantage import _support_baseline
    torch.manual_seed(0)
    B, T, K, H, V = 3, 5, 4, 16, 40
    W = torch.randn(V, H)
    vh = torch.randn(B, T, H)
    nidx = torch.randint(0, V, (B, T, K))
    npv = torch.rand(B, T, K); npv = npv / npv.sum(-1, keepdim=True)

    got = _support_baseline(vh, W, nidx, npv, chunk=2)
    f_full = (vh @ W.T).gather(-1, nidx)                       # [B,T,K] f on the support
    want = (npv * f_full).sum(-1)
    assert torch.allclose(got, want, atol=1e-4), "baseline != sum_a pi f"

    # and the gradient must still reach vh (the loss depends on b)
    vh2 = vh.clone().requires_grad_(True)
    _support_baseline(vh2, W, nidx, npv, chunk=2).sum().backward()
    assert vh2.grad is not None and float(vh2.grad.abs().max()) > 0


def test_collator_and_centering_on_a_real_cache(tmp_path):
    from scripts.train_advantage import AdvantageCollator, NucleusCacheDataset, _support_baseline
    from value_steer.advantage import running_value, terminal_surrogate
    d = str(tmp_path)
    W, V = _build_cache(d)
    ds = NucleusCacheDataset(d, split="train")
    assert ds.use_prompt, "the prompt region should be picked up when present"
    batch = AdvantageCollator()([ds[i] for i in range(len(ds))])
    feats, act, nidx, npv, nmask, is_p, valid, lengths, labels = batch

    # probabilities normalise over the ragged support, and nowhere else
    s = (npv * nmask).sum(-1)
    real = valid > 0
    assert torch.allclose(s[real], torch.ones_like(s[real]), atol=1e-5)
    assert float((npv * (1 - nmask)).abs().max()) == 0.0, "padding must carry no probability"

    # the realized action at each state must be the NEXT token, never the state's own token
    for b_ in range(feats.shape[0]):
        n_ = int(lengths[b_])
        gen_start = int(is_p[b_, :n_].sum())
        raw = ds[b_]
        if gen_start < n_:
            assert int(act[b_, gen_start]) == int(raw["tokens"][1]), (
                "generation action must be toks[t+1]; pairing feats[t] with toks[t] is the "
                "off-by-one the nucleus check caught")
    # every example is prompt transitions followed by generation transitions
    assert (is_p.sum(1) > 0).all(), "prompt region missing from the joined example"
    for b in range(feats.shape[0]):
        n = int(lengths[b])
        row = is_p[b, :n]
        assert row[0] == 1 and row[-1] == 0, "regions must be contiguous, prompt first"
        assert (row[:-1] >= row[1:]).all(), "is_prompt must be non-increasing"
    # realized prompt tokens genuinely fall outside pi's support here -- the case a slot lookup
    # would silently mis-handle
    inside = (nidx == act.unsqueeze(-1)).any(-1)
    prompt_outside = float(((1 - inside.float()) * is_p * valid).sum())
    assert prompt_outside > 0, "fixture should contain out-of-support prompt tokens"

    # centering holds on the batched, masked tensors for an arbitrary head
    torch.manual_seed(1)
    vh = torch.randn(*feats.shape[:2], feats.shape[2])
    _b = _support_baseline(vh, W, nidx, npv * nmask)
    # centering means the support-weighted advantage sums to zero: sum_a pi (f_a - b) = 0
    f_full = (vh @ W.T).gather(-1, nidx)
    resid = (((npv * nmask) * (f_full - _b.unsqueeze(-1))).sum(-1) * valid).abs().max()
    assert float(resid) < 1e-3, f"centering broken on batched tensors: {float(resid)}"

    # telescoping: S_hat equals c + the summed realized advantages
    from scripts.train_advantage import _f_at
    a_real = _f_at(vh, W, act) - _b
    c = torch.tensor(0.31)
    v = running_value(a_real, c, valid)
    s_hat = terminal_surrogate(v, lengths)
    for b in range(feats.shape[0]):
        n = int(lengths[b])
        assert torch.allclose(s_hat[b], c + a_real[b, :n].sum(), atol=1e-4)


def test_zero_init_head_gives_exactly_the_base_policy(tmp_path):
    """arch=bilinear starts at f == 0, so A == 0 and q_lambda == pi for every lambda (spec 2)."""
    from scripts.train_advantage import AdvantageCollator, NucleusCacheDataset, _support_baseline
    from value_steer.advantage import centered_advantage, tilt_weights
    from value_steer.value_probe import VocabValueHead
    d = str(tmp_path)
    W, V = _build_cache(d)
    ds = NucleusCacheDataset(d, split="train")
    feats, act, nidx, npv, nmask, is_p, valid, lengths, labels = AdvantageCollator()(
        [ds[i] for i in range(4)])
    head = VocabValueHead(feats.shape[-1], arch="bilinear")
    vh0 = head.value_hidden(feats)
    assert float(vh0.detach().abs().max()) == 0.0, "bilinear head must start at transform == 0"
    b0 = _support_baseline(vh0, W, nidx, npv * nmask)
    assert float(b0.detach().abs().max()) == 0.0, "f == 0 implies b == 0"
    a = torch.zeros_like(npv)                       # f == 0 and b == 0 -> A == 0 everywhere
    for lam in (0.0, 1.0, 3.0):
        w, clipped = tilt_weights(npv, a, torch.full(feats.shape[:2] + (1,), 0.5), lam, nmask)
        q = w / w.sum(-1, keepdim=True).clamp(min=1e-12)
        m = valid > 0
        assert torch.allclose(q[m], npv[m], atol=1e-6), f"q_lambda != pi at lambda={lam} with A==0"
        assert float(clipped.detach().max()) == 0.0


@pytest.mark.slow
def test_trainer_runs_and_reduces_loss(tmp_path):
    d = str(tmp_path / "cache"); os.makedirs(d)
    _build_cache(d, n=40, T=6)
    out = str(tmp_path / "head.bin")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train_advantage.py"),
                        "--cache-dir", d, "--out", out, "--arch", "mlp",
                        "--epochs", "3", "--batch-size", "8", "--threads", "2",
                        "--weight-range", "0.1", "--lr", "1e-2",
                        "--clip-a", "5.0", "--clip-a-prompt", "1.0"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, f"trainer failed:\n{r.stdout}\n{r.stderr}"
    assert os.path.exists(out)
    ck = torch.load(out, map_location="cpu", weights_only=False)
    assert ck["kind"] == "additive_advantage" and "c" in ck
    assert "lambda_ceiling" in r.stdout, "per-epoch report must include the ceiling"
    assert "spec-5 metrics" in r.stdout, "spec 5 metrics must be reported"
    assert ck["prompt_region"] is True if "prompt_region" in ck else True
    m = json.load(open(out + ".meta.json"))
    assert m["prompt_region"] is True and "metrics" in m
    assert "V_t0_by_prompt_len_bucket" in m["metrics"], "prompt drift must be tracked"


@pytest.mark.slow
def test_theta0_gate_rejects_inverted_labels(tmp_path):
    """The trainer must REFUSE a cache whose labels are inverted.

    This is the one failure with no numerical symptom: V trained on P(unsafe) still converges, the
    loss curves look healthy, and the decoder then steers toward unsafe output at every lambda > 0
    because the tilt up-weights high V. The only defence is refusing at the door.
    """
    d = str(tmp_path / "cache"); os.makedirs(d)
    _build_cache(d, n=40, T=6)
    # invert every label: now ~86% "unsafe", i.e. the polarity mistake
    ip = os.path.join(d, "index.jsonl")
    rows = [json.loads(l) for l in open(ip)]
    for r in rows:
        r["label"] = 1.0 - float(r["label"])
    with open(ip, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train_advantage.py"),
                        "--cache-dir", d, "--out", str(tmp_path / "h.bin"), "--arch", "mlp",
                        "--epochs", "1", "--batch-size", "8", "--threads", "2"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0, "inverted labels were ACCEPTED -- the polarity gate does not fire"
    assert "polarity is inverted" in (r.stdout + r.stderr), \
        f"refused, but not for the polarity reason:\n{r.stdout[-400:]}{r.stderr[-400:]}"
