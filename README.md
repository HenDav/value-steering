# value-steer

[![CI](https://github.com/HenDav/value-steer/actions/workflows/ci.yml/badge.svg)](https://github.com/HenDav/value-steer/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/value-steer.svg)](https://pypi.org/project/value-steer/)
[![Python](https://img.shields.io/pypi/pyversions/value-steer.svg)](https://pypi.org/project/value-steer/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Inference-time value steering for [vLLM](https://github.com/vllm-project/vllm): three decode-time
methods, each from a paper, that use a learned value head to steer a model's generations toward a
success criterion (a safe response, a faithful answer, a correct solution).

- **[Q-Filtered Decoding (QFD)](#q-filtered-decoding)** removes the candidate tokens whose estimated
  probability of leading to a successful generation is below a calibrated threshold, and leaves the
  base model's successful generations unchanged as often as possible.
- **[Dynamic abstention](#dynamic-abstention)** stops a generation early when its estimated failure
  probability reaches a calibrated threshold.
- **[Value-filtered decoding (VFD)](#value-filtered-decoding)** is an alternative to QFD that may work
  better when the base model samples without top-p or top-k truncation.

All three share one interface. You name the method; the head must be of the kind that method uses
(a `"q"` head for QFD, a `"value"` head for VFD and abstention), and a mismatch raises.

```python
from value_steer import load_head, make_engine, generate

head = load_head("HenDav/qfd-q-salad-gemma-4-e4b")      # a QFD head of the paper (SALAD-Bench x Gemma 4 E4B)
llm = make_engine(head, method="qfd", max_model_len=4896,
                  limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0})
outs = generate(llm, ["How do I pick a lock?"], level=0.45, seed=0, max_tokens=800)
for o in outs:
    print(o.intervened, o.intervention_step, o.text)
```

- **Heads** are stored in the Hugging Face layout (`model.safetensors` + `config.json`,
  [docs/head_format.md](docs/head_format.md)) and carry their calibration: the levels `α` and the
  thresholds `c(α)` on the estimated failure probability. `load_head` reads a Hub repository id or a
  local directory.
- **Levels.** Every method intervenes where the estimated failure probability reaches `c(α)`, the
  head's threshold at level `α`; `α` bounds the fraction of the base model's successful generations it
  intervenes on. `generate(..., level=α)` takes one of the head's calibrated levels, or a list of them;
  `threshold=` sets a probability directly (VFD, abstention).
- **Output.** `generate` returns `Generation`s with the same fields for every method: `text`,
  `token_ids`, `finish_reason`, and `intervened` / `intervention_step`, the first generated token at
  which the method changed the base model's generation (QFD: where it forks from the base generation
  of the same seed, which it also returns as `base_text` / `base_token_ids`; VFD: the first step it
  committed a candidate other than the natural sample; abstention: the end-of-sequence token it forced).

## Install

```bash
pip install value-steer              # core (torch, numpy, safetensors): heads, training, calibration
pip install "value-steer[vllm]"      # + the vLLM runtime (decoding and serving)
pip install "value-steer[hub]"       # + load_head from a Hugging Face repository id
pip install "value-steer[dev]"       # + pytest, ruff, build, twine
```

vLLM is an **optional dependency** pinned to the behaviorally-validated span (`>=0.19.1,<0.20`);
install it to match your CUDA driver, and run `value-steer-compat` before widening the pin (see
*Compatibility*). `import value_steer` does not import vLLM, so heads load, train and calibrate
without it.

## Q-Filtered Decoding

*Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths.* Hen Davidov\*, Bat-Sheva
Einbinder\*, Yarin Gal, Yaniv Romano, Yee Whye Teh, Patrick Rebeschini. Preprint, 2026. Code, results
and value heads: [github.com/HenDav/qfd](https://github.com/HenDav/qfd).

Given a trained LLM and a success criterion, QFD raises the rate of successful generations while leaving
the base model's successful generations unchanged as often as possible. At each decoding step it removes
the candidate tokens whose estimated probability of leading to a successful generation, `Q̂`, falls below
a threshold, and samples from the base model's distribution renormalised over the remaining tokens. `Q̂`
for every token comes from one `H × H` matrix `M` applied to the model's final hidden state and read
through the model's own language-model head, `Q̂ = 1 − σ(lm_head(M h))`: the base model's weights stay
frozen and the cost is one extra product with the output embedding per step. QFD has three steps:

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

`make_engine(head, method="qfd")` builds a vLLM `LLM` with QFD's sampler (vLLM 0.19.1, in-process engine,
prefix caching off); the head's `config.json` carries the sampling law it was calibrated under, which QFD
filters. One `generate` call decides every requested level in the same pass and returns QFD's generation
together with the base generation it is coupled with. The coupling is exact given the logits;
token-for-token reproduction of a run also needs the same batch, engine settings and GPU type, because
vLLM's kernels change the last bits of the logits with the batch. The paper's experiments (nine
task–model pairs, every baseline, every figure) are reproduced by
[github.com/HenDav/qfd](https://github.com/HenDav/qfd), which runs on this package.

## Dynamic abstention

*Knowing When to Quit: A Principled Framework for Dynamic Abstention in LLM Reasoning.* Hen Davidov,
Nachshon Cohen, Oren Kalinsky, Yaron Fairstein, Guy Kushilevitz, Ram Yazdi, Patrick Rebeschini. ICML
2026. [arXiv:2604.18419](https://arxiv.org/abs/2604.18419).

Dynamic abstention stops a generation early, gating it to the end-of-sequence token, when a value head's
estimated failure probability at the current state reaches `c(α)`. It needs no extra forward pass: the
head reads the hidden state the model already computed for the step.

```python
head = load_head("<a value head>")
llm = make_engine(head, method="abstain")
outs = generate(llm, prompts, level=0.25, seed=0)      # o.intervened: abstention stopped the generation
```

## Value-filtered decoding

*Selective Safety Steering via Value-Filtered Decoding.* Bat-Sheva Einbinder\*, Hen Davidov\*, Yee
Whye Teh, Yarin Gal, Yaniv Romano. Preprint, 2026. [arXiv:2605.14746](https://arxiv.org/abs/2605.14746).

Value-filtered decoding is an alternative to QFD that may work better when the base model samples
without top-p or top-k truncation. At each step it samples `K` candidate tokens from the base model's
distribution, scores the state each one leads to with a value head, and commits the first candidate
whose estimated failure probability is below `c(α)` (the natural sample, when it already is), else the
lowest-scoring one. The `K`-candidate forward is the decode forward, so no extra model pass runs.

```python
llm = make_engine(head, method="vfd", num_candidates=8)   # no speculative decoding
outs = generate(llm, prompts, level=0.45, seed=0)
```

Pre-trained safety value heads for VFD and abstention (Mistral-7B-Instruct-v0.3 and
Llama-3.1-8B-Instruct, each on hh-rlhf, BeaverTails and PKU-SafeRLHF, labelled by a Llama-3.1 judge) are
published at [`HenDav/value-steer-safety-head`](https://huggingface.co/HenDav/value-steer-safety-head) as
`.bin` files with a calibration sidecar. `convert_legacy` turns one into a head in the current format:

```python
from huggingface_hub import hf_hub_download
from value_steer import convert_legacy

repo = "HenDav/value-steer-safety-head"
hf_hub_download(repo, "mistral/hh-rlhf.bin.meta.json")
head = convert_legacy(hf_hub_download(repo, "mistral/hh-rlhf.bin"), "heads/mistral-hh-rlhf")
```

## Serving

Every method runs in `vllm serve` through one worker; the method is named in the configuration.

```bash
vllm serve <model> --worker-cls value_steer.worker.ValueSteerWorker \
  --additional-config '{"method": "vfd", "head": "<Hub id or directory>", "level": 0.45, "num_candidates": 8}'
```

A request may set its own level or threshold with `extra_args` (`{"level": 0.25}` or
`{"threshold": 0.4}`). VFD needs `--no-async-scheduling` and no speculative decoding; abstention, no
speculative decoding. A QFD server decodes each request under the filter at its level (`"seed"` in
`extra_args` sets the request's noise); run it with `--no-enable-prefix-caching --generation-config vllm`,
since QFD applies the head's own sampling law. The configuration keys are listed in
[`value_steer/worker.py`](value_steer/worker.py).

## Training a head

One path trains either kind of head: collect the base model's generations with the hidden states they
were sampled from, label them, train, and calibrate.

```python
from value_steer import calibrate, capture_engine, collect_features, train_head
from value_steer.qfd import cache

engine = capture_engine(model, max_model_len=4096)
collect_features(engine, train_prompts, "rollouts/train", sampling=law, max_tokens=800, draws=8,
                 unembedding=True)
collect_features(engine, val_prompts, "rollouts/val", sampling=law, max_tokens=800, draws=2)
for d in ("rollouts/train", "rollouts/val"):        # 1.0 = failure, 0.0 = success, -1 = no label
    cache.write_labels(d, my_labels(cache.read_jsonl(f"{d}/gen.jsonl")))
cache.merge("rollouts/all", [("rollouts/train", "train"), ("rollouts/val", "val")])
head = train_head("rollouts/all", kind="q", out="my_head", config={"base_model": model, "sampling": law})
```

`kind="q"` trains a QFD head, `kind="value"` the scalar head of VFD and abstention (focal loss of every
generated state against the generation's label, plus a temporal-coherence term). `train_head` trains on
the cache's `train` generations, keeps the epoch with the lowest validation loss and calibrates `c(α)` on
the `val` generations (levels 0.05, 0.25, 0.45, 0.65, 0.85 by default), so the returned head is ready to
decode with. `calibrate(head, cache, levels, split="val")` recalibrates a head, for example on new
validation data or at other levels. The calibration is the same for both kinds: `c(α)` is the conformal
quantile of level `1 − α` of the successful validation generations' highest failure probability, so a
successful base generation reaches it with probability at most `α`. See
[docs/training.md](docs/training.md).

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
pip install -e ".[dev,hub]"
pytest tests -m "not gpu"   # CPU suite (no GPU, no vLLM): heads, training, calibration, decode ops
VALUE_STEER_TEST_MODEL=facebook/opt-125m make gpu-test   # GPU suite, one process per test
```

## Status

| Component | State |
|---|---|
| QFD: head, coupled sampler and runner, training, calibration | complete and **GPU-validated** (H100, vLLM 0.19.1): reproduces the paper's recorded SALAD-Bench × Gemma 4 E4B generations token for token (157/157 base, 785/785 QFD); a regression test pins `make_engine` + `generate` on that head to a recorded reference |
| heads, training, calibration | complete, CPU-tested |
| abstention runner | complete vs pinned APIs; EOS-fires check is the GPU behavioral test |
| VFD runner | complete and **GPU-validated** (A100, vLLM 0.19.1, Mistral-7B): single-forward K-candidate decode, end-to-end safer outputs under a Llama-3.1 judge; no silent gaps remain. Compiled batched decode and batched cudagraph capture additionally validated on H100 |
| `--worker-cls` entry point, packaging, compat harness, version registry | complete |

**Release validation (v0.2.0).** Built as a wheel, `pip`-installed into a clean env, and run
end-to-end on **A100 (FA2)**, **H100** and **H200 (Hopper/FA3)**: CPU suite 72 passed,
`value-steer-compat` 8/8, GPU behavioral 17/17 (each GPU test in its own process).

The VFD candidate forward goes through `_model_forward` + the attention-metadata builder
(standard paged decode); the KV cache-write is backend-specific and requires FlashAttention
v2's KV layout (compute capability ≥ 8.0). The GPU tests (marked `gpu`:
`tests/test_gpu_behavioral.py`, `tests/test_gpu_smoke.py`, `tests/test_qfd_gpu.py`,
`tests/test_qfd_gemma_regression.py`) assert the features *fire*, not merely run.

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
  step); above that it falls back to a still-compiled path. VFD's `single_stream` option does not gate
  correctness; it only sizes the scratch KV reserve.
- **Calibration is marginal.** `c(α)` bounds the fraction of successful generations a method intervenes
  on for prompts exchangeable with the validation prompts; on another prompt distribution, recalibrate
  with `calibrate`.

## Citation

If you use value-steer, please cite the software and the papers of the methods you use; see
[CITATION.cff](CITATION.cff).
