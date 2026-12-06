# QFD head format (Hugging Face Hub), version 1

A QFD head is the estimator of Q-Filtered Decoding: one matrix `M` (`H × H`, `H` = the base model's
hidden size) applied to the base model's final, post-norm hidden state `h_t` and read through the
model's own logits projection. `value_steer.qfd.QHead.from_pretrained` loads this format;
`QHead.save_pretrained` writes it; `value_steer.qfd.hub.convert_legacy` converts a head from the
original training files.

## Files

A model repository (or a local directory) holds exactly two files:

| file | content |
|---|---|
| `model.safetensors` | one tensor named `weight`: float32, shape `[H, H]`, the matrix `M` |
| `config.json` | the head's configuration (below) |

## `config.json`

```json
{
  "qfd_head_version": 1,
  "base_model": "<Hugging Face id of the base model>",
  "base_model_revision": "<commit sha of the base model>",
  "hidden_size": H,
  "levels": [0.05, 0.25, 0.45, 0.65, 0.85],
  "failure_thresholds": [c_1, c_2, c_3, c_4, c_5],
  "sampling": {"temperature": T, "top_k": k, "top_p": p, "presence_penalty": pp},
  "thinking": "on" | "off" | "none",
  "task": "<what the prompts are>",
  "success_criterion": "<when a generation counts as a success>",
  "training": {...}
}
```

| key | meaning |
|---|---|
| `qfd_head_version` | `1` |
| `base_model`, `base_model_revision` | the model whose hidden states and logits projection the head was trained on; QFD must run on exactly this model |
| `hidden_size` | `H`; equals the shape of `weight` |
| `levels[i]` | `α_i`: the fraction of the base model's successful validation generations QFD may fail to retain at this setting |
| `failure_thresholds[i]` | `c(α_i)`: the calibrated threshold on the estimated **failure** probability (see the rule below) |
| `sampling` | the base model's sampling law `π` that the head was trained and calibrated under, and that QFD filters: temperature, top-k (`-1` = off), top-p, presence penalty |
| `thinking` | the chat template's reasoning switch during training and evaluation: `"on"` / `"off"` (`enable_thinking`), or `"none"` (the template has no switch) |
| `task`, `success_criterion` | free text |
| `training` | free-form summary of how the head was trained and calibrated (objective, validation loss, validation counts, discrimination, hyperparameters) |

`levels` and `failure_thresholds` have the same length; every value lies in `(0, 1)`.

## The rule

For a candidate token `a` at step `t`,

    z(a) = compute_logits(M h_t)[a]

where `compute_logits` is the base model's own logits projection (its language-model head, including
any final logit soft-cap), applied to `M h_t` instead of `h_t`. `sigmoid(z(a))` is the estimated
probability that the generation fails if `a` is emitted, and `Q̂(a) = 1 − sigmoid(z(a))` the estimated
probability of success.

At level `α_i`, with `c = failure_thresholds[i]`, a candidate in the support of the sampling law survives
iff

    sigmoid(z(a)) < c        (equivalently Q̂(a) > 1 − c;  the implementation compares z(a) < log(c / (1 − c)))

QFD samples from the base law renormalised over the survivors; when no candidate survives it emits the
candidate with the smallest `z` (the highest `Q̂`).

## Calibration

`c(α)` is the conformal quantile of level `1 − α` (rank `⌈(n + 1)(1 − α)⌉` of `n`) of the
per-generation maximum of `sigmoid(z)` over the sampled tokens of the base model's `n` successful
validation generations: at most a fraction `α` of them reach it. The stored thresholds are rounded to
six decimals; QFD runs with the stored values.

## Original training files

`QHead.from_pretrained` also reads the files the heads were trained into: `<name>.bin`, a torch state
dict `{"0.weight": M}` (float32 `[H, H]`), next to `<name>.bin.meta.json`, whose
`meta.calibration.alphas` and `meta.calibration.thresholds` are the levels and thresholds above. To
convert:

```python
from value_steer.qfd.hub import convert_legacy

convert_legacy("head.bin", "out_dir", base_model="google/gemma-4-E4B-it", base_model_revision="<sha>",
               sampling={"temperature": 1.0, "top_k": 64, "top_p": 0.95, "presence_penalty": 0.0},
               thinking="none", task="...", success_criterion="...")
```

The matrix is copied bit for bit and the levels and thresholds unchanged. The same is available as
`value-steer-qfd convert --bin head.bin --out out_dir --base-model ... --sampling '{...}'`.
