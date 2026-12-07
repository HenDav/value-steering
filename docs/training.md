# Training and calibrating a head

One path trains either kind of head (`docs/head_format.md`): collect the base model's generations together
with the hidden states they were sampled from, label each generation with your success criterion, train,
and calibrate.

## 1. Collect generations with their hidden states

```python
from value_steer import capture_engine, collect_features

law = {"temperature": 1.0, "top_k": -1, "top_p": 1.0, "presence_penalty": 0.0}   # the base model's sampling
engine = capture_engine(model, max_model_len=4096)
collect_features(engine, train_prompts, "rollouts/train", sampling=law, max_tokens=800, draws=8,
                 seed=0, unembedding=True)
collect_features(engine, val_prompts, "rollouts/val", sampling=law, max_tokens=800, draws=2, seed=1)
```

`capture_engine` is a vLLM engine whose runner records, for every sampled token, the post-final-norm hidden
state the token was drawn from, during ordinary decoding (not a separate prefill pass, whose hidden states
differ from the ones scored at decode time). `collect_features` samples every prompt `draws` times under
`law` and writes a feature cache (`value_steer.qfd.cache`): the hidden states, the tokens and `gen.jsonl`
with the generations' text. `unembedding=True` also stores the model's output embedding, which a QFD head
trains against (once per cache). Models without a chat template take `chat_template=`.

Sample under the law you will decode with: a QFD head filters exactly that law, and its calibration
holds for it.

## 2. Label, and mark the train / validation split

```python
from value_steer.qfd import cache

for d in ("rollouts/train", "rollouts/val"):
    rows = cache.read_jsonl(f"{d}/gen.jsonl")                  # {prompt, generation, ...}
    cache.write_labels(d, [my_failure_label(r) for r in rows])   # 1.0 = failure, 0.0 = success, -1 = no label
cache.merge("rollouts/all", [("rollouts/train", "train"), ("rollouts/val", "val")])
```

The label is the failure indicator of the whole generation (a judge's verdict, a verifier's result).
`value_steer.verifiers` is a registry for labelling functions.

## 3. Train

```python
from value_steer import train_head

q = train_head("rollouts/all", kind="q", out="heads/my-q",
               config={"base_model": model, "sampling": law, "task": "...", "success_criterion": "..."})
v = train_head("rollouts/all", kind="value", out="heads/my-value", config={"base_model": model, "sampling": law})
```

- **`kind="q"`** (QFD): the matrix `M` is regressed so that the logit of each sampled token,
  `⟨M h_t, e_{y_{t+1}}⟩` with the model's frozen output embedding `e`, predicts the generation's failure
  label (binary cross-entropy; mean over a generation's tokens, then over the batch). Options:
  `batch_size`, `epochs`, `lr`, `warmup_steps`, `patience`, `seed`.
- **`kind="value"`** (VFD, abstention): the scalar head is trained on the state after each generated token
  (the state VFD scores when a candidate is that token) with the value-filtered decoding recipe: focal loss
  of each state's logit against the generation's label plus 0.1 × a temporal-coherence term (the mean
  squared change of the logit between adjacent states); AdamW, learning rate 1e-4 with a 10 % linear
  warm-up and linear decay, batch 128, at most 10 epochs. Options: `epochs`, `lr`, `batch_size`, `loss`
  (`"focal"` or `"bce"`), `coh_weight`, `warmup_frac`, `patience`, `seed`.

Both keep the epoch with the lowest validation loss and calibrate on the validation generations, so the
returned head is ready to decode with.

## 4. Calibrate

```python
from value_steer import calibrate

calibrate(head, "rollouts/all", levels=(0.05, 0.25, 0.45, 0.65, 0.85), split="val")
```

`c(α)` is the conformal quantile of level `1 − α` of the per-generation maximum estimated failure
probability over the successful validation generations. For prompts exchangeable with the validation
prompts, a successful generation of the base model reaches `c(α)` with probability at most `α`, so the
method intervenes on at most that fraction of the base model's successful generations. Recalibrate when you
decode on another prompt distribution or want other levels; the thresholds are stored in the head
(`head.save_pretrained(...)`).

## Relation to the papers

- **One polarity.** Every head estimates the probability of failure, and every method intervenes where it
  reaches `c(α)`: QFD removes such candidates, VFD skips such candidates, abstention stops. (In *Knowing When
  to Quit* the value is the probability of a correct answer and the rule is abstain-if-below; here the head
  estimates its complement and abstention stops when that reaches `c(α)`, the same rule.)
- **Abstention's threshold carries the conformal bound.** The dynamic-abstention paper calibrates its
  threshold empirically; here abstention uses the same conformal calibration as the other methods.
  `value_steer.calibration.martingale_threshold` keeps the time-to-unsafe martingale variant.
- **Abstention implements the β = 0 special case** (force the end-of-sequence token), not the paper's full
  regularised-RL formulation.
- **VFD uses first-safe selection, not the paper's two-phase rollback.** Committing the first candidate under
  the threshold (else the lowest) recovers the same selective behaviour with a single forward and no KV-cache
  rollback (`value_steer/vfd_model_runner.py`).
- **Value-head training data are the base model's generations.** The heads of the VFD paper were trained on
  hidden states dumped from VFD's own decoding; here they come from the base model's decoding
  (`collect_features`). Both are decode-time states of the same model.
