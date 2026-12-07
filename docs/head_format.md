# Head format (Hugging Face layout)

A head is stored as a model repository on the Hugging Face Hub, or a local directory, holding exactly two
files: `model.safetensors` (the weights) and `config.json` (the configuration). `value_steer.load_head` reads
either kind; `QHead.save_pretrained` and `ValueHead.save_pretrained` write them.

Every head estimates, per token, the probability that the generation **fails** (does not meet the success
criterion the head was trained on), and carries its calibration: `levels` (`α`) and `failure_thresholds`
(`c(α)`). A method intervenes where the estimated failure probability reaches `c(α)`.

There are two kinds, each for its own methods:

| kind | head | methods |
|---|---|---|
| `"q"` | `QHead`: a matrix `M` read through the model's own logits projection, one estimate per candidate token | Q-filtered decoding (`method="qfd"`) |
| `"value"` | `ValueHead`: a scalar MLP on the post-norm hidden state, one estimate per state | value-filtered decoding (`"vfd"`), dynamic abstention (`"abstain"`) |

## Common `config.json` keys

| key | meaning |
|---|---|
| `kind` | `"q"` or `"value"` (QFD heads written before 0.4.0 have no `kind` and are recognised by `qfd_head_version`) |
| `base_model`, `base_model_revision` | the model whose hidden states the head was trained on; the head must run on exactly this model |
| `hidden_size` | `H`, the model's hidden size |
| `levels[i]` | `α_i`: the fraction of the base model's successful validation generations the method may intervene on at this setting |
| `failure_thresholds[i]` | `c(α_i)`: the calibrated threshold on the estimated failure probability |
| `sampling` | the base model's sampling law the head was trained and calibrated under: `temperature`, `top_k` (`-1` = off), `top_p`, `presence_penalty`. Required for QFD, which filters this law; optional for a value head (VFD and abstention then sample at temperature 1 without truncation unless `make_engine(law=...)` says otherwise) |
| `task`, `success_criterion` | free text |
| `training` | free-form summary of how the head was trained and calibrated |

`levels` and `failure_thresholds` have the same length; every value lies in `(0, 1)`.

### Calibration (both kinds)

`c(α)` is the conformal quantile of level `1 − α` (rank `⌈(n + 1)(1 − α)⌉` of `n`) of the per-generation
maximum failure probability over the base model's `n` successful validation generations: at most a
fraction `α` of them reach it. The stored thresholds are rounded to six decimals; the methods run with the
stored values.

## `"q"` heads (QFD)

| file / key | content |
|---|---|
| `model.safetensors` | one tensor named `weight`: float32, shape `[H, H]`, the matrix `M` |
| `qfd_head_version` | `1` |
| `thinking` | the chat template's reasoning switch during training and evaluation: `"on"` / `"off"` (`enable_thinking`), or `"none"` |

For a candidate token `a` at step `t`,

    z(a) = compute_logits(M h_t)[a]

where `compute_logits` is the base model's own logits projection (its language-model head, including any
final logit soft-cap), applied to `M h_t` instead of `h_t`. `sigmoid(z(a))` is the estimated probability that
the generation fails if `a` is emitted, and `Q̂(a) = 1 − sigmoid(z(a))` the estimated probability of success.
At level `α_i`, with `c = failure_thresholds[i]`, a candidate in the support of the sampling law survives iff

    sigmoid(z(a)) < c        (the implementation compares z(a) < log(c / (1 − c)))

QFD samples from the base law renormalised over the survivors; when no candidate survives it emits the
candidate with the smallest `z`. The failure probability calibrated on is `sigmoid(z)` of each sampled token.

## `"value"` heads (VFD, abstention)

| file / key | content |
|---|---|
| `model.safetensors` | the MLP `Linear(H, H) → Tanh → Linear(H, H) → ReLU → Linear(H, 1)`: tensors `0.weight`, `0.bias`, `2.weight`, `2.bias`, `4.weight`, `4.bias`, float32 |
| `value_head_version` | `1` |
| `feature` | the hidden state scored: `{"layer": "final", "norm": "post", "pooling": "none", "dtype": "float32"}`, the tensor the model's logits projection consumes |

The estimated failure probability of a state `h` is `sigmoid(head(h))`, computed in float32. VFD scores the
state each candidate token leads to and commits the first candidate below `c`; abstention scores the
current state and forces the end-of-sequence token when the probability reaches `c`. The failure probability
calibrated on is that of the state after each generated token.

## Converting older value heads

Value heads saved before 0.4.0 are a `<name>.bin` state dict with a `<name>.bin.meta.json` sidecar
(`{"feature_spec", "threshold", "meta": {"base_model", "hidden_size", "calibration": {"alphas",
"thresholds", ...}}}`). `value_steer.convert_legacy("<name>.bin", out_dir)` converts one, bit for bit,
taking the levels and thresholds from the sidecar's calibration.
