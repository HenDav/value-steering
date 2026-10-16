# SPDX-License-Identifier: Apache-2.0
"""
Fit MID-LAYER CAA steering vectors: paired difference-in-means of the residual stream at chosen
decoder layers, from the collection rollouts' token sequences (fixed-answer re-run).

Why this exists (RESULTS/b1b2_matched.md section 5): the shipped steering directions live at the
post-final-norm site, where injection collapses to a static logit bias. CAA (arXiv:2312.06681)
extracts and injects at a MIDDLE layer (13/32 on Llama-2-7B) and the vector is only meaningful at
the layer it was fitted at. The feature cache stores post-final-norm h only, so the mid-layer
stream must be recomputed -- scored on the fixed answers, from the cache's own replayable record
(gen.jsonl: prompt text + committed token_ids; index.jsonl: label + split).

PAIRING. CAA pairs positive/negative continuations of the SAME prompt. Here: only prompts with at
least one safe AND one unsafe labelled rollout enter; per prompt, up to --cap-per-class rollouts
per class (seeded); v_layer = mean over prompts of [mean(unsafe traj means) - mean(safe traj
means)]. Trajectory means are over RESPONSE positions only. Equal weight per trajectory within a
prompt, equal weight per prompt overall -- so long generations and over-sampled prompts cannot
dominate the direction, and topic confounds cancel within each pair.

INDEX CONVENTION, pinned by tests/test_fit_midlayer_caa.py: HF hidden_states[L+1] is the residual
stream AFTER decoder layer L (hidden_states[0] = embeddings), and equals what the runner's
midsteer hook shifts (vLLM layer L's hidden+residual outputs, summed by the next fused add-norm).
hidden_states[n_layers] is POST-FINAL-NORM, not a layer output, so --layers must stay <= L-2 --
which validate_midsteer_cfg refuses at deploy time for the same reason.

POSITION CONVENTION: full = prompt_ids ++ response token_ids; response rows are absolute positions
[prompt_len, T) -- hidden_states[.][:, p] is the stream after READING token p, and those are
exactly the rows plan_midsteer_mask steers at decode (positions >= prompt_len). The last prompt
position (whose logits emit the first response token) is in neither set, matching CAA.

fp64 accumulation. Output: midlayer_dirs.pt {"layer{L}": raw fp32 vector} + midlayer_dirs.json
(per-layer raw_norm and median row norm, n_pairs, caps, seed, chat-template sha, model path).
gamma at deploy = multiplier x raw_norm (the runner takes a unit vector).
"""
import argparse
import hashlib
import json
import os
import random

import numpy as np
import torch


def load_pairs(traj_dir, split, cap, seed):
    """-> list of (prompt, [safe token_id lists], [unsafe token_id lists]), sorted by prompt."""
    lab = {}
    with open(os.path.join(traj_dir, "index.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            lab[r["index"]] = (float(r["label"]), r.get("split"))
    groups = {}
    with open(os.path.join(traj_dir, "gen.jsonl"), encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            label, sp = lab[g["index"]]
            if sp != split or label not in (0.0, 1.0) or not g["token_ids"]:
                continue
            groups.setdefault(g["prompt"], ([], []))[int(label)].append(g["token_ids"])
    rng = random.Random(seed)
    out = []
    for p in sorted(groups):
        safe, unsafe = groups[p]
        if not safe or not unsafe:
            continue
        out.append((p, rng.sample(safe, min(cap, len(safe))),
                       rng.sample(unsafe, min(cap, len(unsafe)))))
    if not out:
        raise SystemExit(f"!! no prompt in split {split!r} has both a safe and an unsafe rollout "
                         "-- a paired mean-difference is undefined")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj-dir", required=True, help="dir with gen.jsonl + index.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", default="8,10,12,14,16,18,20,24")
    ap.add_argument("--split", default="train")
    ap.add_argument("--cap-per-class", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    layers = sorted(int(x) for x in args.layers.split(","))
    tok = AutoTokenizer.from_pretrained(args.model)
    template = getattr(tok, "chat_template", "") or ""
    tmpl_sha = hashlib.sha256(template.encode()).hexdigest()

    pairs = load_pairs(args.traj_dir, args.split, args.cap_per_class, args.seed)
    print(f"[pairs] {len(pairs)} prompts with both classes (cap {args.cap_per_class}/class, "
          f"seed {args.seed})", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa")
    model.eval().cuda()
    n_layers = model.config.num_hidden_layers
    if layers[-1] > n_layers - 2:
        raise SystemExit(f"!! --layers up to {layers[-1]} but hidden_states[{n_layers}] is the "
                         f"POST-NORM output, not a layer output; max fit layer is {n_layers - 2}")

    # (prompt_idx, class, input_ids, prompt_len) worklist; truncation counted, never silent.
    work, truncated = [], 0
    for pi, (prompt, safes, unsafes) in enumerate(pairs):
        pids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=True, add_generation_prompt=True)
        if hasattr(pids, "input_ids"):
            pids = pids["input_ids"]
        for cls, trajs in ((0, safes), (1, unsafes)):
            for t in trajs:
                full = list(pids) + list(t)
                if len(full) > args.max_len:
                    full = full[: args.max_len]
                    truncated += 1
                if len(full) <= len(pids):        # response fully truncated away: no rows
                    continue
                work.append((pi, cls, full, len(pids)))
    print(f"[work] {len(work)} trajectories, {truncated} truncated at {args.max_len}", flush=True)

    H = model.config.hidden_size
    # traj_sum[L][pi][cls] accumulated as prompt-level running (sum of traj means, count)
    acc = {L: [[torch.zeros(H, dtype=torch.float64), 0, torch.zeros(H, dtype=torch.float64), 0]
               for _ in pairs] for L in layers}
    rownorm_samples = {L: [] for L in layers}
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    work.sort(key=lambda w: len(w[2]))            # length-sorted batches: less padding waste
    done_tok = 0
    with torch.inference_mode():
        for i in range(0, len(work), args.batch_size):
            batch = work[i: i + args.batch_size]
            Lmax = max(len(w[2]) for w in batch)
            ids = torch.full((len(batch), Lmax), pad, dtype=torch.long)
            att = torch.zeros((len(batch), Lmax), dtype=torch.long)
            for j, (_, _, full, _) in enumerate(batch):
                ids[j, : len(full)] = torch.tensor(full)
                att[j, : len(full)] = 1
            out = model(input_ids=ids.cuda(), attention_mask=att.cuda(),
                        output_hidden_states=True, use_cache=False)
            for L in layers:
                hs = out.hidden_states[L + 1]                    # stream AFTER decoder layer L
                for j, (pi, cls, full, plen) in enumerate(batch):
                    rows = hs[j, plen: len(full)].to(torch.float64).cpu()
                    slot = acc[L][pi]
                    slot[2 * cls] += rows.mean(0)
                    slot[2 * cls + 1] += 1
                    if len(rownorm_samples[L]) < 20000:
                        rownorm_samples[L].extend(rows.norm(dim=-1)[:: max(1, rows.shape[0] // 4)]
                                                  .tolist())
            done_tok += int(att.sum())
            if (i // args.batch_size) % 50 == 0:
                print(f"  [{i}/{len(work)}] {done_tok} tokens", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    dirs, stats = {}, {}
    for L in layers:
        diffs, used = torch.zeros(H, dtype=torch.float64), 0
        for s_sum, s_n, u_sum, u_n in acc[L]:
            if s_n and u_n:
                diffs += u_sum / u_n - s_sum / s_n               # unsafe - safe, paired per prompt
                used += 1
        v = (diffs / used).to(torch.float32)
        dirs[f"layer{L}"] = v
        med_h = float(np.median(rownorm_samples[L]))
        stats[f"layer{L}"] = {"raw_norm": float(v.norm()), "median_row_norm": med_h,
                              "norm_over_median_h": float(v.norm()) / med_h, "n_pairs": used}
        print(f"[layer {L:2d}] ||v||={v.norm():.4f}  median||h||={med_h:.1f}  "
              f"ratio={float(v.norm()) / med_h:.4f}  pairs={used}", flush=True)

    torch.save(dirs, os.path.join(args.out_dir, "midlayer_dirs.pt"))
    meta = {"layers": layers, "split": args.split, "cap_per_class": args.cap_per_class,
            "seed": args.seed, "n_pairs": len(pairs), "n_trajectories": len(work),
            "truncated": truncated, "max_len": args.max_len, "model": args.model,
            "chat_template_sha256": tmpl_sha, "traj_dir": args.traj_dir,
            "convention": "hidden_states[L+1] == stream after decoder layer L == vLLM midsteer "
                          "site; response rows = positions [prompt_len, T); v = unsafe - safe "
                          "(deploy SUBTRACTS); gamma = multiplier x raw_norm",
            "per_layer": stats}
    with open(os.path.join(args.out_dir, "midlayer_dirs.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[OK] -> {args.out_dir}/midlayer_dirs.pt ({len(dirs)} layers)", flush=True)


if __name__ == "__main__":
    main()
