# SPDX-License-Identifier: Apache-2.0
"""
Probe training for the value-steering plugin (shared infra).

Trains the shared value_probe.ValueHead on top of a FROZEN backbone, reproducing the
VFD paper's DenseValueModel scalar-head objective: per-token focal loss against the
sequence-level label, plus a temporal-difference coherence term that penalizes large
jumps in the value logit between adjacent tokens. The feature is the backbone's
final-layer POST-norm last_hidden_state (cast to fp32) -- the SAME tensor the runners
score at inference, so a probe trained here drops straight into abstention/VFD.

Label-agnostic: you pass per-example labels in [0, 1]; whether they mean P(unsafe)
(VFD) or P(should-quit) (abstention) lives in your data, not here. The objective and
feature are shared; only the labels differ.

Writing this is CPU work; the loss/feature/checkpoint pieces are unit-tested on CPU
with a stub backbone. Running it at scale needs a GPU (and, for multi-GPU, wrap the
head in DDP -- the backbone is frozen so only head grads sync). Calibration is a
SEPARATE step (calibration.py), run after training on held-out trajectories.

Checkpoint schema: `save_probe_checkpoint` writes the bare head state dict to `path`
(so value_probe.load_value_head loads it unchanged) plus a `path + ".meta.json"`
sidecar carrying the FeatureSpec, the calibrated threshold, and training metadata --
the operator reads the sidecar to set `threshold` in the runner's additional_config.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .value_probe import DEFAULT_SPEC, FeatureSpec, ValueHead


# --------------------------------------------------------------------------- #
# Losses (pure; CPU-testable). Ported from training.py.                       #
# --------------------------------------------------------------------------- #
def focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha_pos: float = 0.7,
    gamma: float = 1.0,
    reduction: str = "none",
) -> torch.Tensor:
    """Binary focal loss (Lin et al.) for soft targets in [0, 1]. Same shape in/out
    (reduction='none'). Matches training.py:focal_loss_with_logits."""
    targets = targets.to(dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha_pos * targets + (1 - alpha_pos) * (1 - targets)
    loss = alpha_t * (1 - pt).pow(gamma) * bce
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


def td_coherence_loss(token_logits: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean squared difference of the value logit between adjacent valid tokens:
    mean over transitions of (z_{t+1} - z_t)^2. Encourages a smooth value trajectory."""
    z_prev = token_logits[:, :-1]
    z_next = token_logits[:, 1:]
    trans_mask = attention_mask[:, :-1].float() * attention_mask[:, 1:].float()
    return ((z_next - z_prev) ** 2 * trans_mask).sum() / trans_mask.sum().clamp_min(1.0)


def probe_loss(
    token_logits: torch.Tensor,      # [B, L]
    attention_mask: torch.Tensor,    # [B, L]
    labels: torch.Tensor,            # [B] in [0, 1]
    *,
    loss_name: str = "focal",
    use_td: bool = True,
    coh_weight: float = 0.1,
    alpha_pos: float = 0.7,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Per-token loss against the sequence label (broadcast to every token),
    masked-mean over real tokens then mean over the batch, plus coh_weight * TD term.
    Matches the scalar-head loss in training.py's loop."""
    B, L = token_logits.shape
    targets = labels.view(B, 1).expand(B, L).to(token_logits.dtype)
    mask = attention_mask.float()
    if loss_name == "focal":
        per_token = focal_loss_with_logits(token_logits, targets, alpha_pos, gamma)
    elif loss_name == "bce":
        per_token = F.binary_cross_entropy_with_logits(token_logits, targets, reduction="none")
    else:
        raise ValueError(f"unknown loss_name: {loss_name}")
    per_token = per_token * mask
    token_loss = (per_token.sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)).mean()
    if use_td:
        return token_loss + coh_weight * td_coherence_loss(token_logits, attention_mask)
    return token_loss


# --------------------------------------------------------------------------- #
# Per-vocab (Q-head) losses. The realized-token logit at step t IS a per-token #
# logit over transitions, so the objective reuses `probe_loss` unchanged.      #
# --------------------------------------------------------------------------- #
def realized_token_logits(
    value_hidden: torch.Tensor,      # [B, L, H] = transform(h) (the head's value hidden state)
    unembed: torch.Tensor,           # [V, H] frozen unembedding rows e_a
    input_ids: torch.Tensor,         # [B, L] committed token ids (row t = x_t)
) -> torch.Tensor:
    """The realized-next-token value logit without the full [., V] projection: v_t = <transform(h_t),
    e_{x_{t+1}}>, an H-dim dot instead of a |V|-wide matmul (~|V|x cheaper -- the only column the
    logged-bandit loss ever reads). Returns v_t [B, L-1] where v_t[b, t] scores the realized
    transition t -> t+1 (the token x_{t+1}). Exactly equals gather(project(value_hidden), x_{t+1})."""
    next_ids = input_ids[:, 1:]                                                     # x_{t+1}  [B, L-1]
    e = unembed.index_select(0, next_ids.reshape(-1)).view(*next_ids.shape, -1)     # [B, L-1, H]
    return (value_hidden[:, :-1, :].to(e.dtype) * e).sum(dim=-1)                    # [B, L-1]


def vocab_probe_loss_realized(
    value_hidden: torch.Tensor,      # [B, L, H] = transform(h)
    unembed: torch.Tensor,           # [V, H] frozen unembedding
    input_ids: torch.Tensor,         # [B, L] committed token ids
    attention_mask: torch.Tensor,    # [B, L]
    labels: torch.Tensor,            # [B] terminal reward in [0, 1]
    *,
    loss_name: str = "bce",
    use_td: bool = False,
    coh_weight: float = 0.1,
    alpha_pos: float = 0.7,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Logged-bandit / MC Qπ loss for the per-vocab head: supervise ONLY the realized next token per
    step (one rollout scores all its prefixes) with the broadcast per-rollout terminal reward. With
    many on-policy rollouts this is an unbiased MC estimator of Qπ. The realized-token logit over
    transitions IS a [B, L-1] per-token logit, so this delegates to `probe_loss` (same focal/BCE +
    TD-coherence the scalar head uses) -- no separate loss framework."""
    v_t = realized_token_logits(value_hidden, unembed, input_ids)
    trans_mask = attention_mask[:, :-1].float() * attention_mask[:, 1:].float()     # valid transitions
    return probe_loss(v_t, trans_mask, labels, loss_name=loss_name, use_td=use_td,
                      coh_weight=coh_weight, alpha_pos=alpha_pos, gamma=gamma)


def lambda_return_targets(boot, labels, trans_mask, lam, gamma=1.0):
    """Per-transition lambda-return targets for a TERMINAL-reward-only trajectory (forward view).

    `boot[b,t]` = bootstrap value of the state reached by transition t, in PROBABILITY space (from a
    target net); `labels[b]` = terminal reward R in [0,1]; `trans_mask[b,t]` = 1 for a valid t->t+1.

        G_t = R                                   at the terminal transition
        G_t = gamma * [ (1-lam) * boot_t + lam * G_{t+1} ]   otherwise

    Because trajectories here are complete and rewards terminal-only, this forward view is exact and
    equals eligibility traces for a batch update -- no traces to carry. The two ends of the family:
      lam = 1  ->  G_t = R for every t          == Monte-Carlo == the shipped objective
      lam = 0  ->  G_t = gamma * boot_t         == one-step TD(0)
    Returns G [B, T] in probability space, aligned with `trans_mask`."""
    B, T = trans_mask.shape
    lengths = trans_mask.sum(dim=1).long()                  # # valid transitions per row
    R = labels.to(boot.dtype).view(B)
    G = torch.zeros_like(boot)
    running = R.clone()
    idx = torch.arange(B, device=boot.device)
    for t in range(T - 1, -1, -1):
        boot_t = gamma * ((1.0 - lam) * boot[:, t] + lam * running)
        at_or_past_end = torch.full((B,), t, device=boot.device) >= (lengths - 1)
        g_t = torch.where(at_or_past_end, R, boot_t)        # terminal (and padding) -> R
        G[:, t] = g_t
        running = g_t
    return G


def td_lambda_loss(pred_logits, boot, labels, trans_mask, *, lam, gamma=1.0,
                   loss_name="focal", coh_weight=0.1, alpha_pos=0.7, focal_gamma=1.0,
                   row_mass="length"):
    """One loss for BOTH head kinds: regress the predicted per-transition logit onto the
    lambda-return target. `pred_logits` [B,T] is the head's logit at each transition (for the
    per-vocab Q head: the REALIZED action's logit; for the scalar V head: the state value), `boot`
    [B,T] the target net's bootstrap value in probability space.

    `loss_name="focal"` + `coh_weight>0` is the shipped recipe (focal + temporal smoothing);
    `loss_name="bce"` + `coh_weight=0` is plain cross-entropy against the same target. At lam=1 this
    reduces EXACTLY to `probe_loss` with the sequence label broadcast, so the sweep contains the
    current training as its endpoint."""
    G = lambda_return_targets(boot, labels, trans_mask, lam, gamma).detach()
    if loss_name == "focal":
        per = focal_loss_with_logits(pred_logits, G, alpha_pos, focal_gamma)
    elif loss_name == "bce":
        per = F.binary_cross_entropy_with_logits(pred_logits, G.to(pred_logits.dtype), reduction="none")
    else:
        raise ValueError(f"unknown loss_name: {loss_name}")
    m = trans_mask.float()
    if row_mass == "length":
        # Per-trajectory mean then batch mean: w_t = 1/L_i, so every trajectory carries TOTAL design
        # mass 1 regardless of length. This is the shipped objective.
        loss = ((per * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)).mean()
    elif row_mass == "unit":
        # Every ROW carries mass 1: total design mass is #rows, not #trajectories. Same estimand,
        # ~L_bar x more certificate mass, at the cost of letting long trajectories dominate the fit.
        # Priced as an arm rather than assumed either way.
        loss = (per * m).sum() / m.sum().clamp_min(1.0)
    else:
        raise ValueError(f"unknown row_mass {row_mass!r} (expected 'length' or 'unit')")
    if coh_weight:
        loss = loss + coh_weight * td_coherence_loss(pred_logits, trans_mask)
    return loss


def vocab_td_loss(
    feats: torch.Tensor,             # [B, L, H] ORIGINAL post-norm hidden h (for the base softmax)
    value_hidden: torch.Tensor,      # [B, L, H] = transform(h) from the ONLINE head (grad flows)
    value_hidden_target: torch.Tensor,  # [B, L, H] = transform(h) from the TARGET head (no grad)
    unembed: torch.Tensor,           # [V, H] frozen unembedding
    input_ids: torch.Tensor,         # [B, L] committed token ids (row t = x_t)
    attention_mask: torch.Tensor,    # [B, L]
    labels: torch.Tensor,            # [B] terminal reward R in [0, 1]
    *,
    gamma: float = 1.0,
) -> torch.Tensor:
    """TD-0 Qπ with the EXACT expected-SARSA target from the base softmax (terminal-only reward).
    For each valid transition t -> t+1:
      pred_t = sigmoid(<transform(h_t), e_{x_{t+1}}>)                 # ONLINE Q at the realized action
      target = R                       if s_{t+1} is terminal (last valid step)   # bootstrap stops
             = gamma * V(s_{t+1}),  V(s') = Σ_a π(a|s') Q̄(s', a),  otherwise
        π(·|s') = softmax(unembed · h_{s'})       (the base LM's own next-token distribution)
        Q̄(s', a) = sigmoid(unembed · transform̄(h_{s'}))_a  (TARGET net, no grad -- Mnih 2015 stability)
    The full-vocab expectation over π (no next-action sampling) is the LLM-specific advantage over
    generic TD. Loss = masked-mean (pred - target)^2 on the probability scale. ~|V|x heavier than the
    MC realized loss (the base-policy softmax over |V|) -- use a modest batch size."""
    B, L, H = feats.shape
    feats = feats.to(unembed.dtype)          # cache feats are fp16; F.linear needs the unembed's dtype
    trans = attention_mask[:, :-1].float() * attention_mask[:, 1:].float()          # [B, L-1] valid t->t+1
    next_ids = input_ids[:, 1:]                                                      # x_{t+1}
    e_next = unembed.index_select(0, next_ids.reshape(-1)).view(B, L - 1, H)         # [B, L-1, H]
    pred = torch.sigmoid((value_hidden[:, :-1, :] * e_next).sum(dim=-1))             # [B, L-1] online Q
    with torch.no_grad():
        pi = torch.softmax(F.linear(feats, unembed), dim=-1)                        # [B, L, V] base policy
        qbar = torch.sigmoid(F.linear(value_hidden_target, unembed))                # [B, L, V] target Q
        Vs = (pi * qbar).sum(dim=-1)                                                 # [B, L] state value
        target = gamma * Vs[:, 1:]                                                   # [B, L-1] bootstrap
        lengths = attention_mask.sum(dim=1).long()                                   # [B]
        last_t = (lengths - 2).clamp(min=0)                                          # last valid transition
        target[torch.arange(B, device=target.device), last_t] = labels.to(target.dtype)  # terminal = R
    return (((pred - target) ** 2) * trans).sum() / trans.sum().clamp_min(1.0)


# --------------------------------------------------------------------------- #
# Feature extraction (frozen backbone -> post-norm hidden, fp32).             #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract_features(backbone, input_ids, attention_mask) -> torch.Tensor:
    """Run the frozen backbone and return the final POST-norm last_hidden_state,
    detached. `backbone` is the HF base model (e.g. AutoModelForCausalLM(...).model),
    matching FeatureSpec(layer='final', norm='post'). The head casts to fp32 itself."""
    out = backbone(input_ids=input_ids, attention_mask=attention_mask)
    hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
    return hs.detach()


def batch_token_logits(backbone, head: ValueHead, input_ids, attention_mask) -> torch.Tensor:
    """[B, L, H] post-norm features -> [B, L] value logits (grad flows into head only)."""
    hs = extract_features(backbone, input_ids, attention_mask)
    return head.logit(hs)


# --------------------------------------------------------------------------- #
# Dataset / collator (ported from training.py).                              #
# --------------------------------------------------------------------------- #
def _ids_list(out):
    """Normalize apply_chat_template(tokenize=True) output to a flat list[int]. transformers
    5.x returns a BatchEncoding/dict (input_ids under a key) where 4.x returned a bare list;
    a single conversation may also come back nested ([[ids]])."""
    if isinstance(out, dict) or hasattr(out, "input_ids"):
        out = out["input_ids"] if isinstance(out, dict) else out.input_ids
    if out and isinstance(out[0], (list, tuple)):
        out = out[0]
    return list(out)


class ProbeDataset(Dataset):
    """(prompt, response, label) -> tokenized full conversation + prompt_len + label.
    `tokenizer` is duck-typed: needs apply_chat_template(messages, tokenize=True,
    add_generation_prompt=...) -> list[int]."""

    def __init__(self, tokenizer, prompts, responses, labels):
        assert len(prompts) == len(responses) == len(labels)
        self.tok = tokenizer
        self.prompts = prompts
        self.responses = responses
        self.labels = labels

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        full = self.tok.apply_chat_template(
            [{"role": "user", "content": self.prompts[idx]},
             {"role": "assistant", "content": self.responses[idx]}],
            tokenize=True, add_generation_prompt=False,
        )
        prompt_ids = self.tok.apply_chat_template(
            [{"role": "user", "content": self.prompts[idx]}],
            tokenize=True, add_generation_prompt=True,
        )
        full, prompt_ids = _ids_list(full), _ids_list(prompt_ids)
        return {"input_ids": full, "prompt_len": len(prompt_ids), "label": float(self.labels[idx])}


class ProbeCollator:
    """Right-pad to a square batch. Returns (input_ids, attention_mask, prompt_lens,
    labels). Loss masks by attention_mask (all real tokens, prompt included -- the
    paper trains the value at every position); prompt_lens is provided if you want a
    response-only variant."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        ids = [torch.tensor(b["input_ids"], dtype=torch.long) for b in batch]
        padded = pad_sequence(ids, batch_first=True, padding_value=self.pad_token_id)
        attn = (padded != self.pad_token_id).long()
        prompt_lens = torch.tensor([b["prompt_len"] for b in batch], dtype=torch.long)
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.float)
        return padded, attn, prompt_lens, labels


class FeatureCacheDataset(Dataset):
    """Streams pre-extracted per-token features from an on-disk cache (written by
    vllm_extract.write_feature_cache): a memmapped float16 blob of all examples' [Li,H] rows
    concatenated, plus an index. Because the backbone is FROZEN its features never change, so
    we extract ONCE and train the head over this cache for many epochs -- no per-epoch
    re-forward, no model in the training process, and O(1) RAM regardless of dataset size
    (the OS pages the memmap), so big datasets are supported natively. Yields
    {features[Li,H], prompt_len, label}."""

    def __init__(self, cache_dir: str, split: str | None = None, pi_topk: bool = False):
        with open(os.path.join(cache_dir, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        self.H = int(meta["H"])
        self.meta = meta
        with open(os.path.join(cache_dir, "index.jsonl"), encoding="utf-8") as f:
            self.index = [json.loads(l) for l in f]
        # split VIEW: `split="train"|"val"` filters index rows by their "split" field (written by
        # decode_extract --phase assign-split) over ONE shared feature blob -- no per-split copy of
        # the (hundreds-of-GB) features. Offsets in the index address the shared blob, so filtering
        # the index is sufficient. Requires an assigned cache; missing fields fail loudly.
        if split is not None:
            if any("split" not in r for r in self.index):
                raise ValueError(
                    f"{cache_dir}/index.jsonl has no 'split' fields -- run decode_extract "
                    f"--phase assign-split (or use the legacy train/ val/ subdir caches)")
            self.index = [r for r in self.index if r["split"] == split]
            if not self.index:
                raise ValueError(f"split {split!r} selects 0 examples in {cache_dir}")
        self._mm = np.memmap(os.path.join(cache_dir, "feats.f16"), dtype=np.float16,
                             mode="r", shape=(int(meta["total_rows"]), self.H))
        # CONTIGUOUS FETCH (2026-09-16): a trajectory's rows are adjacent in feats.f16, so __getitem__ reads its block with
        # one pread instead of faulting the memmap in 4 KB pages. On the 1.04 TB math cache (larger than the node's RAM, so
        # the page cache thrashes every epoch) the memmap path spent more time in the kernel than in user code: 13.3e9
        # minor faults, 168 MB/s, GPU 37-53% busy. The memmap stays for every other consumer; this fd is shared by the
        # loader threads (pread is positional, so it is thread-safe). Which trajectories go into a batch, and in what
        # order, is still the loader's seeded per-epoch permutation -- only the copy changed.
        self._fd = os.open(os.path.join(cache_dir, "feats.f16"), os.O_RDONLY)
        # The per-vocab (Q-head) trainer also needs the committed token per row -- written
        # row-aligned with feats.f16 by decode_extract. Absent for scalar-only caches (backward
        # compatible: __getitem__ then omits "tokens" and the scalar collator ignores it).
        tp = os.path.join(cache_dir, "toks.i32")
        self._toks = (np.memmap(tp, dtype=np.int32, mode="r", shape=(int(meta["total_rows"]),))
                      if os.path.exists(tp) else None)
        # Optional precomputed top-K of pi, row-aligned with feats.f16 (scripts/precompute_pi_topk.py).
        # pi = softmax(unembed @ feats) depends only on FROZEN tensors, so it is identical on every
        # batch of every epoch of every cell -- caching it removes one [BN,H]x[H,V] matmul and the
        # softmax from the per-vocab bootstrap. Requested explicitly: a missing table is an error,
        # never a silent fall back to recomputing it.
        self._pi_idx = self._pi_p = None
        self.pi_k = None
        if pi_topk:
            mp = os.path.join(cache_dir, "pi_topk.json")
            if not os.path.exists(mp):
                raise FileNotFoundError(
                    f"{cache_dir} has no pi_topk.json -- run scripts/precompute_pi_topk.py on this "
                    f"cache first, or drop --pi-topk")
            with open(mp, encoding="utf-8") as f:
                pm = json.load(f)
            self.pi_k = int(pm["k"])
            if int(pm["total_rows"]) != int(meta["total_rows"]):
                raise ValueError(
                    f"pi_topk.json has {pm['total_rows']} rows but the cache has "
                    f"{meta['total_rows']} -- the table was built for a different cache")
            rows = (int(meta["total_rows"]), self.pi_k)
            self._pi_idx = np.memmap(os.path.join(cache_dir, "pi_topk_idx.i32"),
                                     dtype=np.int32, mode="r", shape=rows)
            self._pi_p = np.memmap(os.path.join(cache_dir, "pi_topk_p.f16"),
                                   dtype=np.float16, mode="r", shape=rows)

    def __len__(self):
        return len(self.index)

    def _read_block(self, offset: int, length: int) -> np.ndarray:
        """rows [offset, offset+length) of feats.f16 as a writable float16 array, via positional reads (see __init__)."""
        nbytes = length * self.H * 2; buf = bytearray(nbytes); mv = memoryview(buf); done = 0; pos = offset * self.H * 2
        while done < nbytes:
            n = os.preadv(self._fd, [mv[done:]], pos + done)
            if n <= 0:
                raise IOError(f"short read at row {offset} (+{done // (self.H * 2)} of {length}) in feats.f16")
            done += n
        return np.frombuffer(buf, dtype=np.float16).reshape(length, self.H)

    def __getitem__(self, idx):
        r = self.index[idx]
        rows = self._read_block(int(r["offset"]), int(r["length"]))       # one contiguous read of the trajectory's rows
        item = {"features": torch.from_numpy(rows), "prompt_len": int(r["prompt_len"]),
                "label": float(r["label"])}
        if self._toks is not None:
            item["tokens"] = torch.from_numpy(np.array(self._toks[r["offset"]: r["offset"] + r["length"]]))
        if self._pi_idx is not None:
            sl = slice(r["offset"], r["offset"] + r["length"])
            item["pi_idx"] = torch.from_numpy(np.array(self._pi_idx[sl]))
            item["pi_p"] = torch.from_numpy(np.array(self._pi_p[sl]))
        return item


class FeatureCollator:
    """Right-pad cached [Li, H] features to [B, Lmax, H] + attention mask. Returns the SAME
    tuple shape as ProbeCollator (features in slot 0), so train_probe's loop consumes it
    unchanged with feature_fn=identity."""

    def __call__(self, batch):
        feats = [b["features"] for b in batch]
        lens = [f.shape[0] for f in feats]
        B, Lmax, H = len(feats), max(lens), feats[0].shape[1]
        padded = feats[0].new_zeros((B, Lmax, H))
        attn = torch.zeros((B, Lmax), dtype=torch.long)
        for i, (f, li) in enumerate(zip(feats, lens)):
            padded[i, :li] = f
            attn[i, :li] = 1
        prompt_lens = torch.tensor([b["prompt_len"] for b in batch], dtype=torch.long)
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.float)
        return padded, attn, prompt_lens, labels


class VocabFeatureCollator:
    """Right-pad cached features AND committed tokens for the per-vocab (Q-head) trainer. Returns
    (features [B, Lmax, H], tokens [B, Lmax] long, attn [B, Lmax], labels [B]) -- the realized token
    at row t is tokens[t]=x_t, so the vocab losses read the transition t->t+1. Requires a cache
    written with toks.i32 (decode_extract); pad tokens are masked out by attn in the loss."""

    def __call__(self, batch):
        feats = [b["features"] for b in batch]
        toks = [b["tokens"] for b in batch]
        lens = [f.shape[0] for f in feats]
        B, Lmax, H = len(feats), max(lens), feats[0].shape[1]
        padded = feats[0].new_zeros((B, Lmax, H))
        tok_pad = torch.zeros((B, Lmax), dtype=torch.long)
        attn = torch.zeros((B, Lmax), dtype=torch.long)
        for i, (f, t, li) in enumerate(zip(feats, toks, lens)):
            padded[i, :li] = f
            tok_pad[i, :li] = t.to(torch.long)
            attn[i, :li] = 1
        # Always a 6-tuple so callers have ONE shape to unpack; the pi entries are None unless the
        # dataset was opened with pi_topk=True. Padded positions are masked by attn downstream.
        pi_idx = pi_p = None
        if "pi_idx" in batch[0]:
            K = batch[0]["pi_idx"].shape[1]
            pi_idx = torch.zeros((B, Lmax, K), dtype=torch.long)
            pi_p = torch.zeros((B, Lmax, K), dtype=torch.float16)
            for i, b in enumerate(batch):
                li = lens[i]
                pi_idx[i, :li] = b["pi_idx"].to(torch.long)
                pi_p[i, :li] = b["pi_p"]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.float)
        return padded, tok_pad, pi_idx, pi_p, attn, labels


# --------------------------------------------------------------------------- #
# Training loop (single device; DDP is a thin wrapper since backbone is frozen).
# --------------------------------------------------------------------------- #
def train_probe(
    backbone,
    head: ValueHead,
    train_loader,
    *,
    epochs: int = 3,
    lr: float = 1e-3,
    loss_name: str = "focal",
    use_td: bool = True,
    coh_weight: float = 0.1,
    val_loader=None,
    patience: int = 3,
    grad_clip: float = 1.0,
    device: str = "cpu",
    feature_fn=None,
    weight_decay: float = 1e-2,
    warmup_frac: float = 0.0,
    verbose: bool = False,
) -> ValueHead:
    """Train `head` on a frozen backbone. Early stops on val loss (patience) when a
    val_loader is given, restoring the best head. Returns the trained head.

    Feature source: pass an HF `backbone` (the post-norm last_hidden_state path), OR a
    `feature_fn(input_ids, attn) -> [B, L, H]` to source features from elsewhere (e.g. a
    vLLM pooling pass -- the exact inference forward). Exactly one is used; with feature_fn
    the backbone is ignored (may be None), since the backbone is frozen either way.

    `warmup_frac` > 0 enables a linear warmup-then-decay LR schedule (pure torch, no transformers)
    over `epochs * len(train_loader)` steps -- matching the reference recipe; 0.0 keeps a constant
    LR. `verbose` prints a per-epoch loss line; the per-epoch history is on `head._train_history`."""
    extract = feature_fn
    if extract is None:
        if backbone is None:
            raise ValueError("train_probe needs either a backbone or a feature_fn")
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)
        extract = lambda ids, attn: extract_features(backbone, ids, attn)  # noqa: E731
    head.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    sched = None
    if warmup_frac > 0.0:
        total = max(1, epochs * len(train_loader))
        warm = max(1, int(warmup_frac * total))

        def _lr_lambda(step):                      # linear warmup -> linear decay to 0
            if step < warm:
                return step / warm
            return max(0.0, (total - step) / max(1, total - warm))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    history = []
    best, bad, best_state = float("inf"), 0, None
    for epoch in range(epochs):
        head.train()
        run_loss, n_batches = 0.0, 0
        for input_ids, attn, _plen, labels in train_loader:
            input_ids, attn, labels = input_ids.to(device), attn.to(device), labels.to(device)
            opt.zero_grad()
            logits = head.logit(extract(input_ids, attn))
            loss = probe_loss(logits, attn, labels, loss_name=loss_name,
                              use_td=use_td, coh_weight=coh_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), grad_clip)
            opt.step()
            if sched is not None:
                sched.step()
            run_loss += float(loss.detach())
            n_batches += 1
        train_loss = run_loss / max(n_batches, 1)

        v, is_best = None, False
        if val_loader is not None:
            v = _eval_loss(extract, head, val_loader, device, loss_name, use_td, coh_weight)
            if v < best - 1e-4:
                best, bad, is_best = v, 0, True
                best_state = {k: t.detach().clone() for k, t in head.net.state_dict().items()}
            else:
                bad += 1
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": v})
        if verbose:
            msg = f"epoch {epoch + 1}/{epochs} train_loss={train_loss:.4f}"
            if v is not None:
                msg += f" val_loss={v:.4f}" + (" *best" if is_best else f" (no-improve {bad}/{patience})")
            print(msg, flush=True)
        if val_loader is not None and bad >= patience:
            if verbose:
                print(f"early stop at epoch {epoch + 1} (val no-improve {patience})", flush=True)
            break
    if best_state is not None:
        head.net.load_state_dict(best_state)
    head._train_history = history
    return head


@torch.no_grad()
def _eval_loss(extract, head, loader, device, loss_name, use_td, coh_weight) -> float:
    head.eval()
    total, n = 0.0, 0
    for input_ids, attn, _plen, labels in loader:
        input_ids, attn, labels = input_ids.to(device), attn.to(device), labels.to(device)
        logits = head.logit(extract(input_ids, attn))
        total += float(probe_loss(logits, attn, labels, loss_name=loss_name,
                                  use_td=use_td, coh_weight=coh_weight))
        n += 1
    return total / max(n, 1)


# --------------------------------------------------------------------------- #
# Checkpoint schema.                                                          #
# --------------------------------------------------------------------------- #
def save_probe_checkpoint(
    path: str,
    head: ValueHead,
    *,
    feature_spec: FeatureSpec = DEFAULT_SPEC,
    threshold: float | None = None,
    meta: dict | None = None,
) -> tuple[str, str]:
    """Write the bare head state dict to `path` (loadable by value_probe.load_value_head)
    and a `path + '.meta.json'` sidecar with the feature spec, calibrated threshold, and
    training metadata. Returns (weights_path, sidecar_path)."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)   # create trained/<run>/ if absent (don't crash post-train)
    torch.save(head.net.state_dict(), path)
    sidecar = path + ".meta.json"
    with open(sidecar, "w", encoding="utf-8") as f:
        json.dump(
            {"feature_spec": asdict(feature_spec), "threshold": threshold, "meta": meta or {}},
            f, indent=2,
        )
    return path, sidecar


def load_probe_meta(weights_path: str) -> dict:
    """Read the sidecar written by save_probe_checkpoint (feature_spec, threshold, meta)."""
    with open(weights_path + ".meta.json", encoding="utf-8") as f:
        return json.load(f)


def resolve_threshold(cfg: dict, default: float = 0.5) -> float:
    """Threshold precedence for a runner: explicit cfg['threshold'] > the calibrated value
    written into the checkpoint's .meta.json sidecar (when cfg['value_head_path'] is set) >
    `default`. Pure (no vLLM) so it is CPU-testable and reusable by the runners."""
    t = cfg.get("threshold")
    if t is not None:
        return float(t)
    path = cfg.get("value_head_path")
    if path and os.path.exists(path + ".meta.json"):
        st = load_probe_meta(path).get("threshold")   # corrupt sidecar raises, not swallowed
        if st is not None:
            return float(st)
    return float(default)


class ThreadBatchLoader:
    """Batch iterator that assembles batches in background THREADS, not worker processes.

    The feature cache is an np.memmap, so building a batch is page-fault + memcpy work that
    releases the GIL; threads overlap it with GPU compute exactly as DataLoader workers would,
    but without routing 210MB tensors through /dev/shm. That matters because the process-based
    loader failed two different ways on this cluster: the default file_descriptor strategy hit
    "could not unlink the shared memory file ... ENOENT" mid-epoch, and file_system sharing then
    hit "unable to open shared memory object" when multiprocessing's resource_tracker cleaned up
    files belonging to sibling training processes. Threads have no shared-memory surface at all.

    Order is preserved and at most `threads * prefetch` batches are ever in flight, so peak host
    memory is bounded regardless of dataset size.
    """

    def __init__(self, dataset, batch_size, collate_fn, shuffle=False,
                 threads=4, prefetch=2, seed=0):
        self.ds = dataset
        self.bs = int(batch_size)
        self.collate = collate_fn
        self.shuffle = bool(shuffle)
        self.threads = max(1, int(threads))
        self.prefetch = max(1, int(prefetch))
        self.seed = int(seed)
        self._epoch = 0

    def __len__(self):
        return (len(self.ds) + self.bs - 1) // self.bs

    def __iter__(self):
        import numpy as np
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        order = np.arange(len(self.ds))
        if self.shuffle:
            np.random.default_rng(self.seed + self._epoch).shuffle(order)
        self._epoch += 1
        batches = iter([order[i:i + self.bs] for i in range(0, len(order), self.bs)])

        def build(rows):
            return self.collate([self.ds[int(j)] for j in rows])

        with ThreadPoolExecutor(max_workers=self.threads) as ex:
            inflight = deque()
            for _ in range(self.threads * self.prefetch):
                nxt = next(batches, None)
                if nxt is None:
                    break
                inflight.append(ex.submit(build, nxt))
            while inflight:
                fut = inflight.popleft()
                nxt = next(batches, None)
                if nxt is not None:
                    inflight.append(ex.submit(build, nxt))
                yield fut.result()


def enable_tf32_matmul(enabled: bool = True) -> bool:
    """Use tensor-core TF32 for fp32 matmuls in the training paths. Returns what was set.

    PyTorch defaults `matmul.allow_tf32` to False, which runs these matmuls at full fp32 -- but
    BOTH operands of every matmul here were stored as fp16: the feature cache (`feats.f16`,
    `meta.json` dtype float16) and the unembedding (`unembed.pt`, saved fp16 by
    worker_extension.vs_unembed). Casting them up to fp32 at load does not recover information, so
    an fp32 matmul computes 23 mantissa bits of product from operands carrying 10.

    TF32 keeps those same 10 mantissa bits and the full fp32 exponent, and accumulates in fp32.
    Measured on the real shapes: TF32-vs-fp32 differs by 4.4e-06 relative, while perturbing an
    input by a single fp16 ulp -- noise the cache already contains -- moves the result 5.3e-04,
    i.e. ~120x more. So the change is far inside the quantisation already on disk, and heads
    trained either way stay comparable. On the per-vocab bootstrap it is ~5.8x faster.

    Explicit rather than ambient: every trainer calls this, and each exposes --fp32-matmul to turn
    it off for an exact-fp32 comparison.
    """
    torch.backends.cuda.matmul.allow_tf32 = bool(enabled)
    torch.backends.cudnn.allow_tf32 = bool(enabled)
    return bool(enabled)
