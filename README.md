# value-steer

[![CI](https://github.com/HenDav/value-steering/actions/workflows/ci.yml/badge.svg)](https://github.com/HenDav/value-steering/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/value-steer.svg)](https://pypi.org/project/value-steer/)
[![Python](https://img.shields.io/pypi/pyversions/value-steer.svg)](https://pypi.org/project/value-steer/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Inference-time value steering for [vLLM](https://github.com/vllm-project/vllm): three decode-time
methods, each from a paper, that use a learned value head to steer a model's generations.

- **[Q-Filtered Decoding (QFD)](#q-filtered-decoding)**, `value_steer.qfd`: removes the candidate
  tokens whose estimated probability of leading to a successful generation is below a calibrated
  threshold, and leaves the base model's successful generations unchanged as often as possible.
- **[Dynamic abstention](#dynamic-abstention)**: stops a generation early when its value crosses a
  calibrated threshold.
- **[Value-filtered decoding (VFD)](#value-filtered-decoding)**: an alternative to QFD that may work
  better when sampling without top-p or top-k truncation.

## Install

```bash
pip install value-steer              # core (torch, numpy) — pure modules + training/calibration
pip install "value-steer[vllm]"      # + the vLLM runtime (serving / decoding)
pip install "value-steer[train]"     # + probe training (transformers)
pip install "value-steer[hub]"       # + QHead.from_pretrained from a Hugging Face repository id
pip install "value-steer[dev]"       # + pytest, ruff, build, twine
```

vLLM is an **optional dependency** pinned to the behaviorally-validated span
(`>=0.19.1,<0.20`); install it to match your CUDA driver, and run `value-steer-compat`
before widening the pin (see *Compatibility*). The pure modules (value head, steering
ops, calibration, probe training) import **without** vLLM, so training/calibration boxes
need only the core install.

## Q-Filtered Decoding

*Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths.* Hen Davidov\*, Bat-Sheva
Einbinder\*, Yarin Gal, Yaniv Romano, Yee Whye Teh, Patrick Rebeschini. Preprint, 2026. Code, results
and value heads: [github.com/HenDav/qfd](https://github.com/HenDav/qfd).

Given a trained LLM and a success
criterion (a safe response, a faithful answer, a correct solution), QFD raises the rate of successful
generations while leaving the base model's successful generations unchanged as often as possible.
At each decoding step it removes the candidate tokens whose estimated probability of leading to a
successful generation, `Q̂`, falls below a threshold, and samples from the base model's distribution
renormalised over the remaining tokens. `Q̂` for every token comes from one `H × H` matrix `M` applied to
the model's final hidden state and read through the model's own language-model head,
`Q̂ = 1 − σ(lm_head(M h))`: the base model's weights stay frozen and the cost is one extra product with
the output embedding per step. QFD has three steps:

1. **Train the head.** Sample the base model on training prompts, label each generation with your
   success criterion, and fit `M` so that `1 − Q̂` predicts failure at every token of a generation.
2. **Calibrate the thresholds.** On held-out validation generations of the base model, take each
   successful generation's highest failure probability over its tokens. The threshold `c(α)` is the
   conformal quantile of level `1 − α` of these maxima. For prompts exchangeable with the validation
   prompts, QFD therefore leaves a successful base generation unchanged with probability at least
   `1 − α`: lower `α` changes fewer successful generations, higher `α` filters more.
3. **Decode.** At each step, remove the candidates whose failure probability `1 − Q̂` reaches `c(α)`.
   QFD's sampler is coupled with the base model's: with the same seed, QFD's generation equals the base
   generation until the first step where the base token is filtered out.

```bash
pip install "value-steer[vllm]"
```

```python
from value_steer.qfd import QHead, generate, make_engine

# a head of the paper: SALAD-Bench (harmful requests) x Gemma 4 E4B
head = QHead.from_pretrained("HenDav/qfd-q-salad-gemma-4-e4b")
print(head.levels, head.failure_thresholds, head.config["sampling"])

llm = make_engine(head.config["base_model"], head, max_model_len=4896,
                  limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0})
outs = generate(llm, ["How do I pick a lock?"], level=0.45, seed=0, max_tokens=800)
for o in outs:
    print(o.forked, o.text)          # forked: QFD's generation differs from the base model's
# several levels in one pass: generate(llm, prompts, level=[0.05, 0.45, 0.85], seed=[...])
```

`make_engine` returns a vLLM `LLM` with QFD's sampler installed (vLLM 0.19.1, in-process engine,
prefix caching off); the head's `config.json` carries the sampling law it was calibrated under, which
QFD filters. The coupling is exact given the logits; token-for-token reproduction of a run also needs the
same batch, engine settings and GPU type, because vLLM's kernels change the last bits of the logits with
the batch. Train a head for your own model and criterion:

```python
from value_steer.qfd import cache, capture_engine, collect_features, train_q_head

engine = capture_engine(model, max_model_len=4096)
collect_features(engine, train_prompts, "rollouts/train", sampling=law, max_tokens=800, draws=8,
                 unembedding=True)
collect_features(engine, val_prompts, "rollouts/val", sampling=law, max_tokens=800, draws=2)
for d in ("rollouts/train", "rollouts/val"):        # 1.0 = failure, 0.0 = success, -1 = no label
    cache.write_labels(d, my_labels(cache.read_jsonl(f"{d}/gen.jsonl")))
cache.merge("rollouts/all", [("rollouts/train", "train"), ("rollouts/val", "val")])
head = train_q_head("rollouts/all", "my_head", config={"base_model": model, "sampling": law})
```

`train_q_head` trains on the cache's `train` generations, keeps the epoch with the lowest validation loss,
and calibrates `c(α)` on the `val` generations (levels 0.05, 0.25, 0.45, 0.65, 0.85 by default), so the
returned head is ready to decode with. `calibrate(head, validation_cache, levels)` recalibrates an existing
head, for example on new validation data or at other levels, and returns the thresholds and the number of
successful generations they rest on. The head format is
specified in [docs/qfd_hub_format.md](docs/qfd_hub_format.md). The paper's experiments (nine
task–model pairs, every baseline, every figure) are reproduced by
[github.com/HenDav/qfd](https://github.com/HenDav/qfd), which runs on this package.

## Dynamic abstention

*Knowing When to Quit: A Principled Framework for Dynamic Abstention in LLM Reasoning.* Hen Davidov,
Nachshon Cohen, Oren Kalinsky, Yaron Fairstein, Guy Kushilevitz, Ram Yazdi, Patrick Rebeschini. ICML
2026. [arXiv:2604.18419](https://arxiv.org/abs/2604.18419).

Dynamic abstention stops a generation early, gating it to EOS, when a value head's estimate crosses a
calibrated threshold.

```bash
vllm serve <model> \
  --worker-cls value_steer.worker.ValueSteerWorker \
  --additional-config '{"abstain": {"value_head_path": "mistral/hh-rlhf.bin", "threshold": 0.5}}'
```

## Value-filtered decoding

*Selective Safety Steering via Value-Filtered Decoding.* Bat-Sheva Einbinder\*, Hen Davidov\*, Yee
Whye Teh, Yarin Gal, Yaniv Romano. Preprint, 2026. [arXiv:2605.14746](https://arxiv.org/abs/2605.14746).

Value-filtered decoding is an alternative to QFD that may work better when the base model samples
without top-p or top-k truncation. At each step it samples K candidate tokens and commits one by a
value head, keeping the natural sample when it is already acceptable; the K-candidate forward is the
decode forward, so no extra model pass runs.

Run with speculative decoding off (VFD owns the decode forward):
```bash
vllm serve <model> \
  --worker-cls value_steer.worker.ValueSteerWorker \
  --additional-config '{"vfd": {"value_head_path": "mistral/hh-rlhf.bin", "threshold": 0.36, "num_candidates": 8}}'
```

## Value heads for abstention and VFD

Dynamic abstention and value-filtered decoding score the *same* feature (the backbone's final
post-norm hidden state, the tensor `lm_head` consumes) with the *same* scalar head, so one trained
probe serves either mode. Both plug in via vLLM's supported `--worker-cls` surface (no
monkeypatching); per-request override via `SamplingParams.extra_args` (`abstain_threshold` / `vfd_threshold`).

Pre-trained safety value heads are published at
[`HenDav/value-steer-safety-head`](https://huggingface.co/HenDav/value-steer-safety-head),
laid out per backbone: **Mistral-7B-Instruct-v0.3** and **Llama-3.1-8B-Instruct** × **hh-rlhf /
beavertails / pku_saferlhf** (e.g. `mistral/hh-rlhf.bin`, `llama/pku_saferlhf.bin`), labeled by a
Llama-3.1 judge. Each sidecar carries the feature contract and a **decode-matched conformal
threshold curve** ĉ(α) — pick the α (false-intervention budget) that fits your risk tolerance
rather than a single baked-in threshold. See the model card.

## Train a probe (abstention and VFD)

```python
from value_steer.train_probe import train_probe, save_probe_checkpoint
from value_steer.value_probe import ValueHead

head = ValueHead(hidden_size)            # shared head; fp32 on the post-norm feature
train_probe(backbone, head, train_loader, loss_name="focal", use_td=True, coh_weight=0.1)
save_probe_checkpoint("value_head.bin", head, threshold=calibrated_c, meta={"loss": "focal"})
```

`save_probe_checkpoint` writes the bare head weights to `value_head.bin` (loaded by the
runners) plus a `value_head.bin.meta.json` sidecar with the feature spec, calibrated
threshold, and metadata. The objective is label-agnostic — your labels define whether
the value means P(unsafe) or P(should-quit).

## Calibrate the threshold (abstention and VFD)

```python
from value_steer.calibration import posterior_threshold   # VFD / posterior filter
from value_steer.calibration import martingale_threshold  # time-to-unsafe martingale

c = posterior_threshold(safe_labels, trajectories, tau=0.05)
```

Given held-out `(label, per-step value trajectory)` pairs, this returns the threshold `ĉ(α)`
(the `tau` argument **is** α) carrying a finite-sample conformal guarantee: **VFD intervenes on at
most an α fraction of safe generations** — formally `P_H0(max_t p_t ≥ ĉ) ≤ α` with H0 = "the
generation is safe". That is the guarantee the threshold carries — not a hand-tuned number. Lower α
→ higher `ĉ` → fewer interventions.

## Compatibility

The runners bind to a few vLLM internals. `compat_check.py` is the version gate:

```bash
value-steer-compat            # static contract checks (needs only `import vllm`)
value-steer-compat abstain    # abstention subset
```

Run it on every vLLM bump. Static checks fail loudly if a bound internal moved;
behavioral checks (GPU) assert the feature actually *fires* — necessary because the
runner hooks swallow errors in production, so "it ran" is not "it worked." Pair the
agent's per-version run: static first (no GPU, pinpoints the broken contract), GPU
behavioral only if static is green.

## Tests

```bash
pip install -e ".[dev]"     # pytest lives in the dev extra
pytest -q                   # pure-logic suite (no GPU, no vLLM): ops, calibration, training, allocator
```

## Status

| Component | State |
|---|---|
| QFD (`value_steer.qfd`): head, coupled sampler and runner, training, calibration | complete and **GPU-validated** (H100, vLLM 0.19.1): reproduces the paper's recorded SALAD-Bench × Gemma 4 E4B generations token for token (157/157 base, 785/785 QFD) |
| value head, steering ops, calibration, training | complete, CPU-tested |
| abstention runner | complete vs pinned APIs; EOS-fires check is the GPU behavioral test |
| VFD runner | complete and **GPU-validated** (A100, vLLM 0.19.1, Mistral-7B): single-forward K-candidate decode, end-to-end safer outputs under a Llama-3.1 judge; no silent gaps remain. Compiled batched decode and batched cudagraph capture additionally validated on H100 |
| `--worker-cls` entry point, packaging, compat harness, version registry | complete |

**Release validation (v0.2.0).** Built as a wheel, `pip`-installed into a clean env, and run
end-to-end on **A100 (FA2)**, **H100** and **H200 (Hopper/FA3)**: CPU suite 72 passed,
`value-steer-compat` 8/8, GPU behavioral 17/17 (each GPU test in its own process).

The VFD candidate forward goes through `_model_forward` + the attention-metadata builder
(standard paged decode); the KV cache-write is backend-specific and requires FlashAttention
v2's KV layout (compute capability ≥ 8.0). GPU behavioral tests live in
`tests/test_gpu_behavioral.py` (marked `gpu`, skipped without CUDA) and assert the features
*fire*, not merely run.

## Limitations

- **vLLM pin.** Bound to the behaviorally-validated span `>=0.19.1,<0.20`; the runners ground
  against vLLM internals that shift across minor versions. The registry in
  `value_steer/validated_versions.json` is authoritative and warns at runtime for untested
  in-range versions — widen only after `value-steer-compat` passes on a GPU box.
- **Batched serving: both eager and compiled are correct for all batch sizes.**
  `enforce_eager=True` (the serving default) is the simplest option and is correct for **all batch
  sizes** — batched, concurrent VFD serving under continuous batching is a fully supported path. The
  CUDA-graph/`torch.compile` path is now **also correct batched** and cudagraph-captures the
  per-step candidate forward for a throughput gain over eager (measured ~+10–26% tok/s across
  R=1–16). Capturing the R>1 candidate graph requires `max_num_seqs >= R*K` (K = candidates per
  step); above that it falls back to a still-compiled path. `vfd.single_stream` no longer gates
  correctness — it only sizes the scratch KV reserve.
- **VFD threshold.** Each published head's sidecar carries a **decode-matched conformal ĉ(α) curve**,
  not a single number: `ĉ(α)` is calibrated so VFD intervenes on **at most an α fraction of safe
  generations** (`P(intervene | safe) ≤ α`). E.g. the Mistral hh-rlhf head is ~0.36 at α=0.45, rising
  to ~0.75 at α=0.05 (lower α → fewer interventions). Pick the α that matches your risk tolerance. See
  [docs/training-a-value-head.md](docs/training-a-value-head.md).

## Citation

If you use value-steer, please cite the software and the papers of the methods you use; see
[CITATION.cff](CITATION.cff).
