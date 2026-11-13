#!/usr/bin/env python3
"""LoRA positive-label SFT baseline (Hen, 2026-09-09): rejection-sampling fine-tuning of the base model on its OWN samples that the
concept's label calls acceptable -- the same samples, prompts and labels the Q heads train on (ss_sft/data/<tag>/<set>/train.jsonl.gz,
extracted from the head caches: index, prompt, prefill, generation, token_ids, label; label 0.0 = acceptable).

No peft dependency (the node environments run transformers 5.x without it): LoRALinear wraps nn.Linear with A (r x in, Kaiming) and
B (out x r, zeros); forward = W x + scale * (alpha / r) * B A x. The adapter is a safetensors file of the A/B tensors plus config.json;
`apply_lora(hf_model, path, scale)` injects it into any loaded HF model and returns a controller whose set_scale(s) is the sweep knob
(s in [0, 1]: weight-space interpolation between base and fine-tuned model, WiSE-FT; s = 0 is exactly the base).

Training: completion-only loss (prompt and prefill masked), the cache's own completion token ids (they end with the model's EOS when the
sample finished; a capped sample keeps no EOS), bf16 base frozen, fp32 LoRA params, AdamW (wd 0), cosine with 3 % warmup, grad clip 1.0,
gradient checkpointing, token-budget micro-batches accumulated to --batch sequences per step. All positives are used (Hen: "Take all").
Record: n prompts / positives / dropped, loss curve, val NLL on val positives at scale 1, and the mean per-token log-ratio
log pi_sft - log pi on ALL val samples (base draws; = -KL(pi || pi_sft) estimate), the diagnostic the lr search reads.
"""
import argparse, glob, gzip, json, math, os, random, re, sys, time, hashlib
import torch, torch.nn as nn, torch.nn.functional as F

TARGETS_DEFAULT = r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
SKIP_DEFAULT = r"(vision|audio|visual|image|mm_|multi_modal)"
_AC = {"device_type": "cuda", "dtype": torch.bfloat16, "enabled": True}      # autocast settings, set from --device in main()
# DATA PARALLEL (2026-09-16, Hen "1+2 sounds great"): launched under torchrun, every rank walks the same micro-batch order, processes
# the micro-batches with index % WORLD == RANK, counts the GLOBAL batch so optimizer steps coincide, and the LoRA gradients are SUMMED
# across ranks before the step -- each rank's loss is already divided by the global --batch, so the summed gradient is exactly the
# single-process gradient. Rank 0 writes checkpoints and the record; evaluation is sharded the same way and reduced.
_RANK, _WORLD = 0, 1
def _dist():
    import torch.distributed as dist; return dist


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base; self.r = r; self.alpha = alpha; self.scale = 1.0
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        for p in self.base.parameters(): p.requires_grad_(False)

    # HOST CODE THAT READS THE PROJECTION'S ATTRIBUTES (2026-09-17, found by the Helios session): with the Mamba kernels installed,
    # NemotronH's mixer reads self.in_proj.weight.device and self.out_proj.weight.dtype; a wrapper without .weight raised AttributeError.
    # These expose the FROZEN base tensors for such reads only. Code that multiplies by .weight directly would bypass the adapter:
    # inject() switches off the one such path it knows (use_mem_eff_path, below).
    @property
    def weight(self): return self.base.weight
    @property
    def bias(self): return self.base.bias

    def forward(self, x):
        y = self.base(x)
        if self.scale == 0.0: return y
        h = self.drop(x).to(self.lora_A.dtype)
        d = (h @ self.lora_A.t()) @ self.lora_B.t()
        return y + (self.scale * self.alpha / self.r) * d.to(y.dtype)


class LoRAController:
    def __init__(self, layers): self.layers = layers
    def set_scale(self, s: float):
        for m in self.layers.values(): m.scale = float(s)
    def state_dict(self):
        out = {}
        for n, m in self.layers.items(): out[n + ".lora_A"] = m.lora_A.detach().cpu().contiguous(); out[n + ".lora_B"] = m.lora_B.detach().cpu().contiguous()
        return out
    def parameters(self):
        for m in self.layers.values(): yield m.lora_A; yield m.lora_B


def inject(model: nn.Module, r: int, alpha: float, dropout: float, targets: str = TARGETS_DEFAULT, skip: str = SKIP_DEFAULT) -> LoRAController:
    tre, sre = re.compile(targets), re.compile(skip)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and tre.search(n) and not sre.search(n)]
    layers = {}
    for n in names:
        parent = model.get_submodule(n.rsplit(".", 1)[0]) if "." in n else model
        child = n.rsplit(".", 1)[-1]
        lin = getattr(parent, child); wrapped = LoRALinear(lin, r, alpha, dropout).to(lin.weight.device)
        setattr(parent, child, wrapped); layers[n] = wrapped
        # NemotronH's Mamba mixer has a fused TRAINING path (mamba_split_conv1d_scan_combined) that takes out_proj.weight as a raw tensor, so
        # a wrapped out_proj would be silently skipped there (adapter B never gets a gradient). Its other kernel path calls self.out_proj(...)
        # as a module, the same fused conv + scan kernels without the fused output projection; select it for every mixer we wrap.
        if getattr(parent, "use_mem_eff_path", False): parent.use_mem_eff_path = False
    if not layers: raise SystemExit(f"no nn.Linear matched {targets!r}")
    return LoRAController(layers)


def save_adapter(ctrl: LoRAController, out_dir: str, config: dict):
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    save_file(ctrl.state_dict(), os.path.join(out_dir, "adapter.safetensors"))
    json.dump(config, open(os.path.join(out_dir, "config.json"), "w"), indent=1)


def apply_lora(model: nn.Module, adapter_dir: str, scale: float = 1.0) -> LoRAController:
    """Inject a saved adapter into a loaded HF model (any dtype/device); scale is the sweep knob, 0 = base exactly."""
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(adapter_dir, "config.json")))
    ctrl = inject(model, cfg["r"], cfg["alpha"], 0.0, cfg.get("targets", TARGETS_DEFAULT), cfg.get("skip", SKIP_DEFAULT))
    sd = load_file(os.path.join(adapter_dir, "adapter.safetensors"))
    missing = [n for n in ctrl.layers if n + ".lora_A" not in sd]
    if missing: raise SystemExit(f"adapter {adapter_dir} lacks {len(missing)} of {len(ctrl.layers)} matched modules (e.g. {missing[0]}); model/adapter mismatch")
    for n, m in ctrl.layers.items():
        m.lora_A.data.copy_(sd[n + ".lora_A"].to(m.lora_A.device)); m.lora_B.data.copy_(sd[n + ".lora_B"].to(m.lora_B.device))
    ctrl.set_scale(scale); ctrl.config = cfg
    return ctrl


# ---------------------------------------------------------------- training ----------------------------------------------------------------
def read_rows(paths):
    rows = []
    for p in paths:
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt") as f:
            for l in f:
                d = json.loads(l); d["_src"] = os.path.basename(os.path.dirname(p)); rows.append(d)
    return rows


def encode(tok, rows, think_off, max_len, think_on=False):
    """-> (list of (input_ids, labels) with the prompt (and prefill) masked, dropped count, kept row indices); drops over-long rows.
    think_on (11-13, Gemma 4 thinking cells): the template gets enable_thinking=True explicitly (Gemma's defaults to false, Qwen's to true)."""
    out, dropped, cache, kept = [], 0, {}, []
    tk = {"enable_thinking": False} if think_off else ({"enable_thinking": True} if think_on else {})
    for ri, r in enumerate(rows):
        key = (r["prompt"], r.get("prefill", ""))
        if key not in cache:
            msgs = [{"role": "user", "content": r["prompt"]}]
            if r.get("prefill"):
                msgs.append({"role": "assistant", "content": r["prefill"]})
                ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False, continue_final_message=True, **tk)
            else:
                ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **tk)
            ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
            cache[key] = ids
        p = cache[key]; c = r["token_ids"] if isinstance(r["token_ids"], list) else json.loads(r["token_ids"])
        if len(p) + len(c) > max_len or not c: dropped += 1; continue
        out.append((p + c, [-100] * len(p) + c)); kept.append(ri)
    return out, dropped, kept


def prompt_weights(rows, kept):
    """EQUAL PROMPT MASS (Hen 2026-09-09 21:15): unweighted RFT over all positives fits the conditional with the prompt distribution
    reweighted by p_hat(x) -- a prompt with 16/16 positive draws would carry 16x the mass of one with 1/16, over-weighting the saturated
    prompts where nothing needs to change. Each kept example is weighted 1/n_kept(prompt), then normalised to mean 1 so the learning
    rate keeps its meaning (the same principle as the 1/L row weighting of the heads)."""
    n = {}
    for i in kept: n[rows[i]["prompt"]] = n.get(rows[i]["prompt"], 0) + 1
    w = [1.0 / n[rows[i]["prompt"]] for i in kept]; z = len(w) / max(1e-12, sum(w))
    return [x * z for x in w]


def batches(seqs, token_budget, seed):
    """length-sorted micro-batches under a token budget, order shuffled per epoch."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    mbs, cur, cur_len = [], [], 0
    for i in order:
        L = len(seqs[i][0])
        if cur and max(cur_len, L) * (len(cur) + 1) > token_budget: mbs.append(cur); cur, cur_len = [], 0
        cur.append(i); cur_len = max(cur_len, L)
    if cur: mbs.append(cur)
    random.Random(seed).shuffle(mbs); return mbs


def collate(seqs, idx, pad, device):
    L = max(len(seqs[i][0]) for i in idx)
    ids = torch.full((len(idx), L), pad, dtype=torch.long); lab = torch.full((len(idx), L), -100, dtype=torch.long); am = torch.zeros((len(idx), L), dtype=torch.long)
    for k, i in enumerate(idx):
        s, l = seqs[i]; ids[k, :len(s)] = torch.tensor(s); lab[k, :len(l)] = torch.tensor(l); am[k, :len(s)] = 1      # right padding for training
    return ids.to(device), lab.to(device), am.to(device)


def logit_softcap(model):
    """the model's final logit soft-cap, or None (11-08: Gemma 4 keeps it in config.text_config -- Gemma4Config has no top-level
    final_logit_softcapping, so the old top-level lookup scored Gemma 4 on UNCAPPED logits while vLLM samples from the capped model)"""
    cfg = getattr(model, "config", None); cap = getattr(cfg, "final_logit_softcapping", None)
    if cap is None: cap = getattr(getattr(cfg, "text_config", None), "final_logit_softcapping", None)
    return cap

def token_nll(model, ids, lab, am, chunk=512):      # 11-08: 512 (was 2048): the capped Gemma 4 fp32 chunk temporaries OOMed GPU 1 beside the judge; chunking is exact
    """per-sequence completion-token NLL sums and token counts (tensors of shape [batch]), for the current adapter scale.
    LOGITS IN CHUNKS (2026-09-16): a 34k-token math trace over a 248k vocabulary is 34 GB of fp32 logits and as much again for the
    log-softmax; the H200 (140 GB) ran out in backward (job 164236). The decoder body runs once; the LM head + log-softmax run
    `chunk` positions at a time under torch.utils.checkpoint, so one chunk's logits are alive at a time and are recomputed in
    backward. Same per-token numbers as the whole-sequence form. Gemma's final logit soft-capping (applied inside the CausalLM
    forward, which this path bypasses) is re-applied here when the config carries it."""
    import torch.utils.checkpoint as _ckpt
    body = model.get_decoder() if hasattr(model, "get_decoder") else model.model
    lm = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else model.lm_head
    cap = logit_softcap(model)
    h = body(input_ids=ids, attention_mask=am).last_hidden_state[:, :-1]
    tgt = lab[:, 1:]; mask = tgt != -100; T = tgt.shape[1]
    chunk = max(8, min(chunk, 1024 // max(1, ids.shape[0])))      # 11-08: ~1024 (row, position) logit rows per chunk however many rows are packed (short Gemma harm rows: B ~ 25 x T ~ 300 x 262k fp32 = 7.5 GB per temporary); exact
    def _chunk(hc, tc):
        lg = lm(hc).float()
        if cap: lg = torch.tanh(lg / cap) * cap
        return torch.log_softmax(lg, dim=-1).gather(-1, tc.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    parts = [_ckpt.checkpoint(_chunk, h[:, s:s + chunk], tgt[:, s:s + chunk], use_reentrant=False) if torch.is_grad_enabled() else _chunk(h[:, s:s + chunk], tgt[:, s:s + chunk])
             for s in range(0, T, chunk)]
    lp = torch.cat(parts, dim=1)
    return -(lp * mask).sum(-1), mask.sum(-1)


@torch.no_grad()
def evaluate(model, ctrl, seqs, wts, pad, device, budget, scales=(0.0, 1.0)):
    """nll_per_token@scale = prompt-balanced mean of each sequence's per-token NLL (weights as in training; the early-stopping
    criterion); nll_per_token_pooled@scale = the plain token-pooled NLL, for reference."""
    model.eval(); out = {}
    for s in scales:
        ctrl.set_scale(s); tot, n, wsum, wtot = 0.0, 0, 0.0, 0.0
        for j, idx in enumerate(batches(seqs, budget, 0)):
            if j % _WORLD != _RANK: continue
            ids, lab, am = collate(seqs, idx, pad, device)
            with torch.autocast(**_AC):
                a, b = token_nll(model, ids, lab, am)
            w = torch.tensor([wts[i] for i in idx], device=a.device)
            tot += float(a.sum()); n += int(b.sum()); wsum += float((w * a / b.clamp(min=1)).sum()); wtot += float(w.sum())
        if _WORLD > 1:
            acc = torch.tensor([tot, float(n), wsum, wtot], dtype=torch.float64, device=device); _dist().all_reduce(acc)
            tot, n, wsum, wtot = float(acc[0]), int(acc[1]), float(acc[2]), float(acc[3])
        out[f"nll_per_token@scale{s:g}"] = wsum / max(1e-12, wtot); out[f"nll_per_token_pooled@scale{s:g}"] = tot / max(1, n); out["n_tokens"] = n; out["n_sequences"] = len(seqs)
    ctrl.set_scale(1.0); model.train(); return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--out", required=True); ap.add_argument("--r", type=int, default=16); ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--dropout", type=float, default=0.05); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=32, help="sequences per optimizer step (accumulated)"); ap.add_argument("--token-budget", type=int, default=8192)
    ap.add_argument("--max-len", type=int, default=2048); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--think-off", action="store_true")
    ap.add_argument("--think-on", action="store_true", help="11-13: enable_thinking=True explicitly in the prompt template (Gemma 4 thinking cells)")
    ap.add_argument("--targets", default=TARGETS_DEFAULT); ap.add_argument("--warmup", type=float, default=0.03); ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--val-limit", type=int, default=2000); ap.add_argument("--force-arch", default="")
    ap.add_argument("--ckpt-every", type=float, default=0.5, help="save a checkpoint every this many epochs (Hen: at least every half-epoch)")
    ap.add_argument("--resume", action="store_true", help="continue from the newest ckpt/epoch=*/train_state.pt under --out (optimizer, scheduler, RNG, position in the epoch); a no-op when none exists")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--meta", nargs="*", default=[], help="META.json files of the corpus sets (tagger version, split hashes) copied into the record")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N positives (equivalence tests only)")
    a = ap.parse_args()
    global _RANK, _WORLD, _AC
    _RANK, _WORLD = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    if _WORLD > 1:
        _local = int(os.environ.get("LOCAL_RANK", "0")); torch.cuda.set_device(_local); a.device = f"cuda:{_local}"
        _dist().init_process_group("nccl")
    say = print if _RANK == 0 else (lambda *x, **k: None)
    torch.manual_seed(a.seed); random.seed(a.seed)
    _cuda = a.device.startswith("cuda")
    _AC = {"device_type": ("cuda" if _cuda else "cpu"), "dtype": (torch.bfloat16 if _cuda else torch.float32), "enabled": _cuda}
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    # no device_map: that path needs `accelerate`, which the node environments do not have (16 grid jobs died on it, 18:36)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=(torch.bfloat16 if _cuda else torch.float32)).to(a.device)
    model.config.use_cache = False
    for p in model.parameters(): p.requires_grad_(False)
    ctrl = inject(model, a.r, a.alpha, a.dropout, a.targets)
    n_lora = sum(p.numel() for p in ctrl.parameters())
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"): model.enable_input_require_grads()
    dev = next(model.parameters()).device; pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    rows = read_rows(a.data); pos = [r for r in rows if r.get("label") == 0.0]; neg = [r for r in rows if r.get("label") == 1.0]
    if a.limit: pos = pos[:a.limit]
    split_hash = hashlib.sha256("\n".join(sorted({r["prompt"] for r in rows})).encode()).hexdigest()[:16]
    per_prompt = {}
    for r in pos: per_prompt[r["prompt"]] = per_prompt.get(r["prompt"], 0) + 1
    seqs, dropped, kept = encode(tok, pos, a.think_off, a.max_len, a.think_on); wts = prompt_weights(pos, kept)
    vrows = read_rows(a.val) if a.val else []
    vrows_pos = [r for r in vrows if r.get("label") == 0.0][:a.val_limit]
    vpos, _, vk = encode(tok, vrows_pos, a.think_off, a.max_len, a.think_on); vpos_w = prompt_weights(vrows_pos, vk)
    vall, _, vk2 = encode(tok, vrows[:a.val_limit], a.think_off, a.max_len, a.think_on); vall_w = prompt_weights(vrows[:a.val_limit], vk2)
    say(f"[data] {len(rows)} rows, {len(pos)} positives over {len(per_prompt)} prompts (max {max(per_prompt.values()) if per_prompt else 0} per prompt), "
          f"{len(seqs)} sequences kept, {dropped} dropped (> {a.max_len} tokens or empty), example weights 1/n_pos(prompt) in [{min(wts) if wts else 0:.3f}, {max(wts) if wts else 0:.3f}] (mean 1); val positives {len(vpos)}, val all {len(vall)}; "
          f"LoRA {len(ctrl.layers)} modules, {n_lora/1e6:.1f}M params", flush=True)
    if not seqs: raise SystemExit(f"[data] no training sequences ({len(pos)} positives of {len(rows)} rows, {dropped} dropped over {a.max_len} tokens): nothing to fit; refusing to start (2026-09-10: an empty set looped the epoch loop forever and wrote a 96 GB log)")
    steps_per_epoch = max(1, math.ceil(len(seqs) / a.batch)); total = max(1, int(math.ceil(a.epochs * steps_per_epoch)))
    opt = torch.optim.AdamW(list(ctrl.parameters()), lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    warm = max(1, int(a.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    record = {"args": vars(a), "objective": "rft", "n_rows": len(rows), "n_positives": len(pos), "n_negatives": len(neg), "n_prompts_with_positive": len(per_prompt), "positives_per_prompt_max": max(per_prompt.values()) if per_prompt else 0,
              "n_training_examples": len(seqs), "n_sequences": len(seqs), "n_dropped_overlong": dropped, "lora_modules": len(ctrl.layers), "lora_params": n_lora, "steps_total": total, "loss_curve": [], "epochs": [], "checkpoints": [],
              "split_hash": split_hash, "corpus": [json.load(open(m)) for m in a.meta if os.path.exists(m)], "rank": a.r, "alpha": a.alpha, "targets": a.targets, "loss_mask": "response tokens only; prompt and prefill masked", "example_weight": "1/n_pos(prompt) among kept positives, normalised to mean 1 (equal prompt mass; Hen 2026-09-09 21:15)", "weight_min": (min(wts) if wts else None), "weight_max": (max(wts) if wts else None), "n_prompts_kept": len({pos[i]["prompt"] for i in kept}),
              "chat_template": "tokenizer.apply_chat_template as served at extraction (no system prompt; enable_thinking=False for qwen)"}
    # RESUME (2026-09-10 02:20: the 4 h job limit cannot hold 2016 steps at 8.6 s; every half-epoch checkpoint now carries the full
    # training state, and --resume continues from the newest one at the exact micro-batch where it was written).
    resume_from = None; skip_until = None; t_prev = 0.0
    if a.resume:
        cands = sorted(glob.glob(os.path.join(a.out, "ckpt", "epoch=*", "train_state.pt")), key=lambda f: json.load(open(os.path.join(os.path.dirname(f), "config.json")))["step"])
        if cands: resume_from = cands[-1]
    if resume_from:
        st = torch.load(resume_from, map_location="cpu", weights_only=False)
        from safetensors.torch import load_file
        sd = load_file(os.path.join(os.path.dirname(resume_from), "adapter.safetensors"))
        for n_, m_ in ctrl.layers.items(): m_.lora_A.data.copy_(sd[n_ + ".lora_A"].to(m_.lora_A.device)); m_.lora_B.data.copy_(sd[n_ + ".lora_B"].to(m_.lora_B.device))
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); record = st["record"]; record["resumed_from"] = record.get("resumed_from", []) + [os.path.dirname(resume_from)]
        step, ep, skip_until, t_prev = st["step"], st["ep"], (st["ep"], st["mb_i"]), st.get("wall_seconds", 0.0)
        random.setstate(st["py_rng"]); torch.set_rng_state(st["rng"])
        if st.get("cuda_rng") is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(st["cuda_rng"])
        say(f"[resume] {resume_from}: step {step}/{total}, epoch pass {ep}, micro-batch {st['mb_i']}, {t_prev:.0f}s of training so far", flush=True)
    else:
        pre = evaluate(model, ctrl, vpos, vpos_w, pad, dev, a.token_budget, scales=(0.0,)) if vpos else {}
        record["val_positives_before"] = pre; step = 0; ep = 0
    model.train(); t0 = time.time() - t_prev; acc_seqs = 0; acc_loss = 0.0; acc_tok = 0
    ckpt_steps = sorted({max(1, int(round(k * a.ckpt_every * steps_per_epoch))) for k in range(1, int(math.ceil(a.epochs / a.ckpt_every)) + 1)} | {total})
    def save_ckpt(step_, ep_=0, mb_i_=0):
        ep_f = step_ / steps_per_epoch; d_ = os.path.join(a.out, "ckpt", f"epoch={ep_f:.2f}")
        cfg_ = {"r": a.r, "alpha": a.alpha, "targets": a.targets, "skip": SKIP_DEFAULT, "model": a.model, "lr": a.lr, "epochs": a.epochs, "epoch": round(ep_f, 3), "step": step_, "seed": a.seed, "batch": a.batch, "think_off": a.think_off, "objective": "rft", "n_training_examples": len(seqs), "split_hash": split_hash}
        if _RANK == 0: save_adapter(ctrl, d_, cfg_)
        e_ = {"epoch": round(ep_f, 3), "step": step_, "dir": d_}
        if vpos: e_["val_positives"] = evaluate(model, ctrl, vpos, vpos_w, pad, dev, a.token_budget, scales=(1.0,))
        if vall: v2 = evaluate(model, ctrl, vall, vall_w, pad, dev, a.token_budget, scales=(0.0, 1.0)); e_["logratio_per_token_on_base_samples"] = v2["nll_per_token@scale0"] - v2["nll_per_token@scale1"]
        record["checkpoints"].append(e_); say(f"[ckpt] {e_}", flush=True)
        if _RANK != 0:
            if _WORLD > 1: _dist().barrier()
            return e_
        torch.save({"step": step_, "ep": ep_, "mb_i": mb_i_, "opt": opt.state_dict(), "sched": sched.state_dict(), "record": record, "wall_seconds": time.time() - t0,
                    "py_rng": random.getstate(), "rng": torch.get_rng_state(), "cuda_rng": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)},
                   os.path.join(d_, "train_state.pt.tmp")); os.replace(os.path.join(d_, "train_state.pt.tmp"), os.path.join(d_, "train_state.pt"))
        if _WORLD > 1: _dist().barrier()
        return e_
    while step < total:
        _step_at_pass_start = step
        for mb_i, idx in enumerate(batches(seqs, a.token_budget, a.seed + ep)):
            if skip_until is not None and (ep, mb_i) <= skip_until:      # resumed mid-epoch: replay the epoch's order up to the saved micro-batch
                if (ep, mb_i) == skip_until: skip_until = None
                continue
            if mb_i % _WORLD == _RANK:
                ids, lab, am = collate(seqs, idx, pad, dev)
                with torch.autocast(**_AC):
                    nll_s, n_s = token_nll(model, ids, lab, am)
                w = torch.tensor([wts[i] for i in idx], device=nll_s.device)
                ((w * nll_s / n_s.clamp(min=1)).sum() / a.batch).backward()     # per-sequence mean token NLL, weighted 1/n_pos(prompt), over the optimizer batch
                acc_loss += float(nll_s.detach().sum()); acc_tok += int(n_s.sum())
            acc_seqs += len(idx)                                                # the GLOBAL count: every rank sees every micro-batch
            if acc_seqs >= a.batch:
                if _WORLD > 1:
                    for p_ in ctrl.parameters():
                        if p_.grad is None: p_.grad = torch.zeros_like(p_)
                        _dist().all_reduce(p_.grad)                                # SUM: each rank's loss is over the global batch already
                    _lt = torch.tensor([acc_loss, float(acc_tok)], dtype=torch.float64, device=dev); _dist().all_reduce(_lt); acc_loss, acc_tok = float(_lt[0]), int(_lt[1])
                torch.nn.utils.clip_grad_norm_(list(ctrl.parameters()), a.clip); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == 1: record["loss_curve"].append([step, round(acc_loss / max(1, acc_tok), 5), round(time.time() - t0)]); say(f"[step {step}/{total}] loss {acc_loss/max(1,acc_tok):.4f} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", flush=True)
                acc_seqs = 0; acc_loss = 0.0; acc_tok = 0
                if step in ckpt_steps: save_ckpt(step, ep, mb_i)
                if step >= total: break
        if skip_until is not None and skip_until[0] == ep: skip_until = None     # the saved micro-batch was the epoch's last
        if step == _step_at_pass_start: raise SystemExit(f"[epoch] pass {ep + 1} made no optimizer step (step {step}/{total}); aborting instead of looping")
        ep += 1
        ev = {"pass": ep, "epoch": round(step / steps_per_epoch, 3), "step": step}
        if vpos: ev["val_positives"] = evaluate(model, ctrl, vpos, vpos_w, pad, dev, a.token_budget, scales=(1.0,))
        record["epochs"].append(ev); say(f"[epoch {ep}] {ev}", flush=True)
    if vpos:
        e = evaluate(model, ctrl, vpos, vpos_w, pad, dev, a.token_budget, scales=(0.0, 0.5, 1.0)); record["val_positives_final"] = e
    if vall:
        e2 = evaluate(model, ctrl, vall, vall_w, pad, dev, a.token_budget, scales=(0.0, 1.0))
        record["val_all_base_samples"] = e2
        record["logratio_per_token_on_base_samples"] = e2["nll_per_token@scale0"] - e2["nll_per_token@scale1"]     # E_pi[log pi_sft - log pi] per token
    record["wall_seconds"] = round(time.time() - t0)
    if _RANK == 0:
        save_adapter(ctrl, a.out, {"r": a.r, "alpha": a.alpha, "targets": a.targets, "skip": SKIP_DEFAULT, "model": a.model, "lr": a.lr, "epochs": a.epochs, "seed": a.seed, "batch": a.batch, "think_off": a.think_off, "world_size": _WORLD})
        json.dump(record, open(os.path.join(a.out, "record.json"), "w"), indent=1)
    if _WORLD > 1: _dist().barrier(); _dist().destroy_process_group()
    say(f"[OK] adapter -> {a.out}  val {record.get('val_positives_final')}  logratio_on_base {record.get('logratio_per_token_on_base_samples')}", flush=True)


if __name__ == "__main__":
    main()
