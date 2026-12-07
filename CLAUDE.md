# CLAUDE.md — value-steer

Guidance for AI coding agents (and humans) working in this repo. The full contributor guide is
[CONTRIBUTING.md](CONTRIBUTING.md); this file is the short version of the invariants that keep the
code correct.

## What this is

A vLLM plugin with three decode-time methods behind one interface: `load_head`, `make_engine(head,
method=...)`, `generate` (`value_steer/engine.py`), and one serving worker (`value_steer/worker.py`). The
method is always named by the caller; the head's kind must match it (`heads.check_method`).

- **Q-filtered decoding (QFD)** (`value_steer/qfd/`): a `"q"` head, a matrix `M` [H, H] read through the
  model's own logits projection; a coupled sampler (counter noise; QFD's token decided in the base model's
  step). Changes to `qfd.runner` or `qfd.coupled` must keep the paper's recordings bit-identical (tokens,
  checksums and records) and `tests/test_qfd_gemma_regression.py` green; the runner raises instead of
  swallowing errors. `value_steer.qfd` is also the implementation the paper's reproduction
  (github.com/HenDav/qfd) subclasses: keep its extension points.
- **Dynamic abstention** and **value-filtered decoding (VFD)**: a `"value"` head, a scalar MLP on the
  post-norm hidden state; abstention gates to EOS where the failure probability reaches the threshold, VFD
  samples K candidates and commits one by the head in a *single* forward (the K-candidate forward *is* the
  decode forward).

Every head estimates the probability of failure and carries its calibration (levels α, thresholds c(α));
every method intervenes where the estimate reaches c(α). Training is one path for both kinds:
`collect_features` → `train_head(kind=...)` → `calibrate` (`value_steer/training.py`).

## Non-negotiable conventions

1. **Ground every vLLM API against the pinned source before writing.** vLLM internals shift across
   minor versions — that's why the compat harness exists. Clone the tag and read it:
   `git clone --branch v0.19.1 --depth 1 https://github.com/vllm-project/vllm`. Code comments cite
   0.19.1 line numbers as anchors; verify, don't trust.
2. **No orphan/dead code.** A gap is one explicit `raise NotImplementedError` at a located point,
   not a method that silently never runs.
3. **Features must FIRE, not just run.** The runner hooks swallow exceptions in production so
   decoding never crashes — therefore "it ran" ≠ "it worked". Assert observable behavior;
   `strict=True` in `additional_config` re-raises instead of swallowing (use it in tests).
4. **Pure logic stays vLLM-free.** `heads`, `levels`, `losses`, `training`, `steering_ops`,
   `calibration`, `scratch_alloc`, `versions`, `verifiers` and QFD's `coupled`, `ops`, `head`, `hub`,
   `cache`, `calibration`, `train` import no vLLM and are CPU-unit-tested. The runners and workers import
   vLLM; `engine` and `qfd.features` import it inside their functions. Never pull vLLM into the pure
   modules or into `__init__.py`.
5. **Validation leads, the pin trails.** Record a vLLM version as validated only after the checks
   pass (`value-steer-compat` static + GPU behavioral). Never widen `>=0.19.1,<0.20` on faith.

## Feature contract (don't drift)

Both kinds of head read the backbone's **final-layer, POST-final-norm** hidden state (the exact tensor
`lm_head` consumes), in **fp32**. The architectures are fixed (`heads.ValueHead`, `qfd.head.QHead`) and the
files must match them (strict load; format in `docs/head_format.md`). Abstention and VFD score the *same*
feature with the *same* head.

## Commands

```bash
make test          # CPU unit suite (no GPU, no vLLM needed) — must stay green
make compat        # static contract checks against the installed vLLM
make gpu-test      # behavioral tests (needs CUDA + $VALUE_STEER_TEST_MODEL)
make lint          # ruff
```

Training a head: [docs/training.md](docs/training.md).
