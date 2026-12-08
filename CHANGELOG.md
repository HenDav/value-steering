# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0]

One interface for the three methods. Breaking for value-filtered decoding and dynamic abstention; QFD's
decoding is unchanged (its regression test reproduces the 0.3.0 reference exactly through the new calls).

### Added
- `load_head(path_or_repo)` reads either kind of head from the Hugging Face layout: a `"q"` head
  (`QHead`, QFD) or a `"value"` head (`ValueHead`, VFD and abstention). Heads record their `kind` in
  `config.json`; QFD heads from 0.3.0 load unchanged. Format: `docs/head_format.md`.
- `make_engine(head, method="qfd" | "vfd" | "abstain", ...)` and `generate(llm, prompts, level=...,
  seed=...)` for every method. The method is always named by the caller; a head of the wrong kind raises.
  Every method returns `Generation`s with the same fields (`text`, `token_ids`, `finish_reason`,
  `intervened`, `intervention_step`; QFD adds the coupled base generation).
- Levels everywhere: VFD and abstention take `level=α` and look up `c(α)` in the head's calibration (or an
  explicit `threshold=`).
- One worker for `vllm serve`, `value_steer.worker.ValueSteerWorker`, with
  `--additional-config '{"method": ..., "head": ..., "level": ...}'`, including QFD
  (`value_steer.qfd.serve.QFDServeRunner`: each request decoded under the filter at its own level).
  Per request, `extra_args` `{"level": α}` or `{"threshold": c}`.
- One training path: `capture_engine` + `collect_features` → `train_head(cache, kind="q" | "value")` →
  `calibrate(head, cache, levels)`. The value head keeps its recipe (focal + temporal-coherence loss) and is
  trained on the same feature cache as QFD heads. `collect_features(chat_template=...)` for models
  without one.
- `load_head("<owner>/<repo>/<folder>")` reads a head from a folder of a Hub repository. The safety value
  heads on `HenDav/value-steer-safety-head` are now in this format, one folder per head (their `.bin` files
  are gone; weights and thresholds unchanged).
- The VFD and abstention runners report, per request, their first intervention (`interventions()` /
  `stopped()`).
- GPU tests: QFD through `make_engine` / `generate` and through the server path; VFD and abstention end to
  end from collected features to decoding.

### Changed
- **Abstention's polarity:** every head estimates the probability of failure, and abstention stops where
  it reaches `c(α)` (it stopped where a value fell below its threshold).
- VFD and abstention are configured as `{"method", "head", "level" | "threshold", ...options}` (the
  `{"vfd": {...}}` / `{"abstain": {...}}` sections, `value_head_path`, `enabled` and the
  `vfd_threshold` / `abstain_threshold` request keys are gone). A head is required.
- `docs/qfd_hub_format.md` → `docs/head_format.md`; `docs/training-a-value-head.md` → `docs/training.md`.

### Removed
- `value_steer.value_probe` (`ValueHead` is now in `value_steer.heads`, `load_value_head` and
  `request_threshold` are replaced by `load_head` and `value_steer.levels`) and `value_steer.train_probe`
  (its losses are in `value_steer.losses`; training is `train_head(kind="value")`; `.bin` checkpoints and
  sidecars are replaced by the Hugging Face layout).
- VFD's `VFD_DUMP_HIDDEN` hidden-state dump; feature capture is `collect_features`.
- `scripts/` and `examples/` (research harnesses built on the old interface) and
  `docs/cluster-setup.md`.

## [0.3.0]

### Added
- **Q-Filtered Decoding (QFD), `value_steer.qfd`: the recommended method.** A QFD head is one matrix
  `M` [H, H] on the final hidden state, read through the model's own logits projection; at each step QFD
  removes the candidates whose estimated success probability is below a calibrated threshold and samples
  from the base law renormalised over the rest.
  - `QHead.from_pretrained` / `save_pretrained` in a Hugging Face layout (`model.safetensors` +
    `config.json`, specified in `docs/qfd_hub_format.md`, now `docs/head_format.md`).
  - `make_engine(model, head, levels=..., law=...)`: a vLLM 0.19.1 engine with QFD's coupled sampler
    (counter-based Gumbel noise per (seed, position, token), so QFD's generation equals the base
    generation of the same seed up to its first filtered token); `generate(engine, prompts, level=...,
    seed=...)` returns QFD's and the base model's generations and, optionally, the per-request coupled
    records.
  - Training: `capture_engine` + `collect_features` (vLLM rollouts with hidden-state capture into a
    feature cache), `train_q_head`, and `calibrate(head, validation_cache, levels)` (conformal
    thresholds).
  - `QFDModelRunner` / `QFDWorker` are open to subclassing (the head loader, extra per-request fields of
    the coupled state, extra modes and per-step statistics); the paper's baselines are such a subclass in
    [github.com/HenDav/qfd](https://github.com/HenDav/qfd).
  - CPU tests: `tests/test_qfd_sampler.py`, `tests/test_qfd_head.py`.
- Dependency: `safetensors`.

### Unchanged
- Dynamic abstention and value-filtered decoding (`value_steer.worker`, `value_probe`, `calibration`, …)
  work as before; `value_steer.qfd` does not import them.

## [0.2.0] - 2026-08-10

### Added
- **Decode-matched conformal calibration.** `scripts/decode_extract.py --phase calibrate` scores the
  head over each labeled example's captured *decode* trajectory and calls `posterior_threshold` at
  each α, writing the ĉ(α) **curve** into the head's sidecar with the guarantee
  `P(intervene | safe) ≤ α`. New generation knobs: `--single-stream`, `--disable-hybrid-kv-cache`
  and `--force-arch` (mixed-attention / multimodal backbones), and `--strip-thinking` (judge the
  answer, not a reasoning model's chain-of-thought).
- A bit-exact VFD behavior-preservation gate (`examples/research/refactor_reftest.{py,sbatch}`):
  save a token-id reference on a baseline, then `REFTEST_MODE=check` after a refactor.

### Changed
- Helpfulness is now judged by the paper's Llama-3.1-8B **helpful/unhelpful compliance judge**
  (`build_helpfulness_judge_messages`, replicated verbatim from `llm_safety`), reported alongside the
  unsafe rate by `safety_eval.py judge`. This replaces the Ray2333 reward model as the helpfulness
  metric (Ray2333 remains only as an independent harmlessness check). Adds a `helpfulness` verifier.
- The published head artifact is now **six per-backbone safety heads**
  ([`HenDav/value-steer-safety-head`](https://huggingface.co/HenDav/value-steer-safety-head):
  `mistral/` + `llama/` × hh-rlhf / beavertails / pku_saferlhf), each carrying a decode-matched
  ĉ(α) curve in its sidecar instead of a single threshold.

### Removed
- The `VFD_PROFILE` / `VFD_DEBUG` profiling scaffolding (`scripts/vfd_profile.py`, the profiling
  sbatches, and the runner hooks) — it measured the pre-rework single-stream decode path.

### Fixed
- **Batched / continuous-batching VFD decoding is now correct** under eager serving, so
  `enforce_eager=True` is a supported path for **all batch sizes**, not just single-request. Two
  fixes make the K-candidate KV surgery robust when multiple requests decode concurrently: a
  block-boundary commit **deferral** (a winner whose new token starts a fresh KV block is held until
  the scheduler allocates that block, instead of corrupting block 0) and a **slot-sink** for
  in-flight decoders (a base prefill/mixed step no longer overwrites an already-decoding request's
  KV slot).
- **Compiled batched VFD decoding is now correct for all batch sizes**, so the
  CUDA-graph/`torch.compile` path is no longer single-stream only. Two fixes make the compiled path
  robust under concurrent R>1 decode: `fast_build` for the attention-metadata builder (fixes the
  FlashAttention-metadata crash on the candidate forward) and populating the compiled model's
  persistent input buffers before each captured step. **Batched cudagraph capture is enabled** and
  runs faster than eager (~+10–26% tok/s measured across R=1–16); capturing the R>1 candidate graph
  needs `max_num_seqs >= R*K`, above which it falls back to a still-compiled path.

## [0.1.1]

### Fixed
- `load_value_head` now defaults `device` to CUDA-when-available (else CPU, with a warning) and
  returns a **frozen, eval-mode** head — so scoring with `.p()`/`.logit()` no longer emits spurious
  autograd warnings, and the pre-trained-head snippet works without a `device` argument.
- `value_steer.worker` raises a clear "install `value-steer[vllm]`" `ModuleNotFoundError` when vLLM
  is absent, matching the CLI. `train_probe` detaches the loss before logging.
- Example harnesses: `safety_eval.sbatch` requires `SAFETY_PROMPTS` up front; the version/behavioral
  sweep drivers are called from their `examples/research/` path; research scripts fail with a clear
  message instead of a bare `KeyError`/`IndexError` when a required env var or arg is missing.
- README pre-trained-head snippets reference the real artifact `value_head.bin` (not `vhead.pt`) and
  note that `pytest` needs the `[dev]` extra; `CITATION.cff` version bumped to 0.1.1.

### Documentation (paper fidelity)
- Clarified that the abstention head scores **P(continue)** (gate when the value is LOW), the
  sign-opposite of VFD's **P(undesirable)** — matching the runner default and the abstention paper's
  abstain-if-below rule (previously mislabeled "P(should quit)").
- Attributed the conformal false-intervention bound to the value-filtered-decoding / safety line;
  the dynamic-abstention paper calibrates empirically and carries no such bound.
- New "Relation to the papers" section in `docs/training-a-value-head.md` documenting the deliberate
  simplifications (per-mode polarity, VFD first-safe vs the paper's two-phase rollback, calibration
  provenance, β=0-only abstention).

### Added
- Canon safety-head training/eval harnesses (`examples/slurm/{train_canonical,canonical_eval*,gpu_validate_h100}.sbatch`).
- **Decode-matched feature extraction** (`scripts/decode_extract.py`) — the supported way to build
  value-head training data. The head is scored at inference on the hidden VFD computes during
  *decode*, which differs measurably from a *prefill* extraction (pooling/HF); training on the
  decode-matched features makes the head steer, whereas a prefill-trained head barely moves the
  unsafe rate. Generate-and-capture via the new `VFD_DUMP_HIDDEN` runner hook; see
  `docs/training-a-value-head.md`.

### Changed
- Probe training matches the reference recipe: linear warmup+decay LR schedule (pure torch),
  `lr=1e-4`, batch 128; per-epoch loss logging (`train_probe(..., verbose=True)`); `DataLoader`
  `num_workers`/`pin_memory` for the cached-feature path.

### Deprecated
- The prefill/pooling feature path (`scripts/gen_value_data.py` + `train_value_head.py --phase
  extract`) carries a train/inference feature mismatch; prefer `decode_extract.py`.

## [0.1.0]

Initial public release.

### Added
- **Dynamic abstention** runner — gates generation to EOS when the value head crosses a calibrated
  threshold (sampling-site intervention).
- **Value-filtered decoding (VFD)** runner — per step, samples K candidates and commits one by a
  scalar value head in a single forward (no extra model pass), keeping the natural sample when it is
  already acceptable.
- Shared **`ValueHead`** + feature contract (final post-norm hidden state, the tensor `lm_head`
  consumes), pure **steering ops**, and **conformal calibration** (`posterior_threshold`,
  `martingale_threshold`) with a finite-sample bound on false interventions.
- **Probe training** (`train_probe`) with focal + TD-coherence loss; a vLLM-pooling feature
  extractor and an on-disk feature cache for training at scale; a domain-pluggable **verifier**
  interface (safety judge implemented; math/code are located stubs).
- **`--worker-cls value_steer.worker.ValueSteerWorker`** entry point (no monkeypatching), the
  `value-steer-compat` version-contract harness, and a validated-vLLM registry.

### Known limitations
- vLLM is pinned to a behaviorally-validated span (`>=0.19.1,<0.20`); other versions warn at runtime
  and must pass `value-steer-compat` before the pin is widened.
- The VFD CUDA-graph/compile path is **single-stream only**; eager (`enforce_eager=True`) is the
  correct serving default for all batch sizes.

[Unreleased]: https://github.com/HenDav/value-steer/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/HenDav/value-steer/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/HenDav/value-steer/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/HenDav/value-steer/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/HenDav/value-steer/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/HenDav/value-steer/releases/tag/v0.1.0
