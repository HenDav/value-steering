# SPDX-License-Identifier: Apache-2.0
"""Feature cache of a QFD head's training data.

A cache is a directory:

    feats.f16         float16 [total_rows, H]: hidden states of all generations, concatenated
    toks.i32          int32 [total_rows]: token ids, row-aligned with feats.f16
    index.jsonl       one row per generation: {index, offset, length, prompt_len, label[, split]}
    gen.jsonl         {index, prompt, prefill, generation, token_ids, src_index, draw, finish_reason}
    gen_scored.jsonl  {index, prompt, generation, score, token_ids}   (written with the labels)
    meta.json         {H, total_rows, count, dtype, capture, convention, feature_match}
    unembed.pt        float16 [V, H] output embedding of the model (one shard carries it; the merge copies it)
    MANIFEST.json     {file: {bytes, sha256}}

Row layout of one generation with tokens y_1..y_L sampled from hidden states h_0..h_{L-1} (h_0 is the
prompt's last position):

    feats = [h_0, ..., h_{L-1}, h_{L-1}]        toks = [y_1, y_1, ..., y_L]        (L + 1 rows)

so that row t of feats pairs with row t + 1 of toks: the action taken at h_t is token y_{t+1}. The last
feature row and the first token row are padding and are never read as a pair.

label is the failure indicator of the generation (1.0 = failure, 0.0 = success, -1 = no label).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil

import numpy as np
import torch

META = {"dtype": "float16", "capture": "vocab_runner_action_dump_full", "convention": "v2",
        "feature_match": "request_id"}
ROW_FILES = ("feats.f16", "toks.i32")


def layout(hiddens: np.ndarray, tokens) -> tuple[np.ndarray, np.ndarray]:
    """Cache rows of one generation: hiddens [L, H] (h_0..h_{L-1}) and tokens y_1..y_L -> (feats, toks)."""
    y = np.array(tokens, dtype=np.int32)
    assert hiddens.shape[0] == y.shape[0], f"{hiddens.shape[0]} hidden states for {y.shape[0]} tokens"
    feats = np.vstack([hiddens, hiddens[-1:]]).astype(np.float16)
    toks = np.concatenate([y[:1], y])
    return feats, toks


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def _write_jsonl(path, rows) -> None:
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


class CacheWriter:
    """Appends generations to a new cache directory; close() writes meta.json."""

    def __init__(self, cache_dir: str):
        self.dir = str(cache_dir)
        os.makedirs(self.dir, exist_ok=True)
        self._feats = open(f"{self.dir}/feats.f16", "wb")
        self._toks = open(f"{self.dir}/toks.i32", "wb")
        self._index = open(f"{self.dir}/index.jsonl", "w")
        self._gen = open(f"{self.dir}/gen.jsonl", "w")
        self.H = None
        self.total_rows = 0
        self.count = 0

    def add(self, hiddens: np.ndarray, tokens: list[int], gen: dict) -> None:
        """One generation: its hidden states [L, H], its L token ids and the fields of its gen.jsonl row
        (prompt, generation, src_index, draw, finish_reason)."""
        feats, toks = layout(hiddens, tokens)
        self.H = self.H or int(feats.shape[1])
        feats.tofile(self._feats)
        toks.tofile(self._toks)
        n = int(feats.shape[0])
        self._index.write(json.dumps({"index": self.count, "offset": self.total_rows, "length": n,
                                      "prompt_len": 0, "label": -1}) + "\n")
        self._gen.write(json.dumps({
            "index": self.count, "prompt": gen["prompt"], "prefill": "", "generation": gen["generation"],
            "token_ids": list(tokens), "src_index": gen["src_index"], "draw": gen["draw"],
            "finish_reason": gen["finish_reason"]}) + "\n")
        self.total_rows += n
        self.count += 1

    def close(self) -> None:
        for f in (self._feats, self._toks, self._index, self._gen):
            f.close()
        with open(f"{self.dir}/meta.json", "w") as f:
            json.dump({"H": self.H, "total_rows": self.total_rows, "count": self.count, **META}, f)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(cache_dir: str) -> dict:
    """MANIFEST.json: size and sha256 of every file of the cache."""
    names = sorted(f for f in os.listdir(cache_dir)
                   if os.path.isfile(f"{cache_dir}/{f}") and f != "MANIFEST.json")
    manifest = {f: {"bytes": os.path.getsize(f"{cache_dir}/{f}"), "sha256": sha256_file(f"{cache_dir}/{f}")}
                for f in names}
    with open(f"{cache_dir}/MANIFEST.json", "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def write_labels(cache_dir: str, labels: list[float]) -> None:
    """Store one label per generation (1.0 failure, 0.0 success, -1.0 none): the label field of index.jsonl
    and gen_scored.jsonl."""
    index = read_jsonl(f"{cache_dir}/index.jsonl")
    gens = read_jsonl(f"{cache_dir}/gen.jsonl")
    assert len(index) == len(gens) == len(labels)
    assert all(r["index"] == g["index"] for r, g in zip(index, gens)), "index.jsonl and gen.jsonl misaligned"
    tmp = f"{cache_dir}/index.jsonl.tmp"
    _write_jsonl(tmp, [dict(r, label=lab) for r, lab in zip(index, labels)])
    os.replace(tmp, f"{cache_dir}/index.jsonl")
    _write_jsonl(f"{cache_dir}/gen_scored.jsonl", [
        {"index": g["index"], "prompt": g["prompt"], "generation": g["generation"], "score": lab,
         "token_ids": g["token_ids"]} for g, lab in zip(gens, labels)])


def merge(out_dir: str, inputs: list[tuple[str, str]], consume: bool = False) -> dict:
    """Concatenate shard caches into one cache. inputs: (directory, split) in the order of the merged rows;
    split ("train" / "val") is written into every index row. Generations without a label (-1) are dropped.
    unembed.pt is copied from the first shard that has one. consume: remove a shard's feats.f16 and toks.i32
    once its rows are in the output (its small files stay), so the features exist once on disk.
    Returns the merged meta."""
    metas = [json.load(open(f"{d}/meta.json")) for d, _ in inputs]
    H = metas[0]["H"]
    provenance = {k: metas[0].get(k) for k in ("capture", "convention", "feature_match")}
    for (d, _), m in zip(inputs, metas):
        if m["H"] != H or {k: m.get(k) for k in provenance} != provenance:
            raise ValueError(f"{d}: cache layout differs from {inputs[0][0]}")
    os.makedirs(out_dir, exist_ok=True)
    total = count = 0
    have_unembed = False
    with open(f"{out_dir}/feats.f16", "wb") as fb, open(f"{out_dir}/toks.i32", "wb") as ft, \
            open(f"{out_dir}/index.jsonl", "w") as ix, open(f"{out_dir}/gen.jsonl", "w") as gj, \
            open(f"{out_dir}/gen_scored.jsonl", "w") as gs:
        for d, split in inputs:
            index = read_jsonl(f"{d}/index.jsonl")
            gens = read_jsonl(f"{d}/gen.jsonl")
            scored = read_jsonl(f"{d}/gen_scored.jsonl")
            assert len(index) == len(gens) == len(scored), f"row count mismatch in {d}"
            keep = [i for i, r in enumerate(index) if r.get("label", -1) != -1]
            with open(f"{d}/feats.f16", "rb") as fin, open(f"{d}/toks.i32", "rb") as tin:
                for i in keep:
                    r = index[i]
                    fin.seek(r["offset"] * H * 2)
                    fb.write(fin.read(r["length"] * H * 2))
                    tin.seek(r["offset"] * 4)
                    ft.write(tin.read(r["length"] * 4))
            if consume:
                for f, row_bytes in ((fb, H * 2), (ft, 4)):
                    f.flush()
                    os.fsync(f.fileno())
                    assert f.tell() == (total + sum(index[i]["length"] for i in keep)) * row_bytes
                for name in ROW_FILES:
                    os.remove(f"{d}/{name}")
            for i in keep:
                r = index[i]
                ix.write(json.dumps(dict(r, index=count, offset=total, split=split)) + "\n")
                gj.write(json.dumps(dict(gens[i], index=count)) + "\n")
                gs.write(json.dumps(dict(scored[i], index=count)) + "\n")
                total += r["length"]
                count += 1
            if not have_unembed and os.path.exists(f"{d}/unembed.pt"):
                shutil.copy(f"{d}/unembed.pt", f"{out_dir}/unembed.pt")
                have_unembed = True
    for name, row_bytes in (("feats.f16", H * 2), ("toks.i32", 4)):
        size = os.path.getsize(f"{out_dir}/{name}")
        if size != total * row_bytes:
            raise IOError(f"{out_dir}/{name}: {size} bytes, expected {total * row_bytes}")
    meta = {"H": H, "total_rows": total, "count": count, "dtype": "float16",
            "merged_from": [f"{d}:{split}" for d, split in inputs], **provenance}
    with open(f"{out_dir}/meta.json", "w") as f:
        json.dump(meta, f)
    return meta


class FeatureCache(torch.utils.data.Dataset):
    """Generations of a cache (optionally of one split) as {"features" [L, H] float16, "tokens" [L] int32,
    "prompt_len", "label"}. A generation's rows are read with one positional read, which is thread-safe."""

    def __init__(self, cache_dir: str, split: str | None = None):
        with open(os.path.join(cache_dir, "meta.json")) as f:
            self.meta = json.load(f)
        self.H = int(self.meta["H"])
        self.index = read_jsonl(os.path.join(cache_dir, "index.jsonl"))
        if split is not None:
            self.index = [r for r in self.index if r["split"] == split]
            if not self.index:
                raise ValueError(f"split {split!r} selects 0 generations in {cache_dir}")
        self._fd = os.open(os.path.join(cache_dir, "feats.f16"), os.O_RDONLY)
        self._toks = np.memmap(os.path.join(cache_dir, "toks.i32"), dtype=np.int32, mode="r",
                               shape=(int(self.meta["total_rows"]),))

    def __len__(self) -> int:
        return len(self.index)

    def _read_rows(self, offset: int, length: int) -> np.ndarray:
        nbytes = length * self.H * 2
        buf = bytearray(nbytes)
        view = memoryview(buf)
        done = 0
        start = offset * self.H * 2
        while done < nbytes:
            n = os.preadv(self._fd, [view[done:]], start + done)
            if n <= 0:
                raise IOError(f"short read at row {offset} of feats.f16")
            done += n
        return np.frombuffer(buf, dtype=np.float16).reshape(length, self.H)

    def __getitem__(self, i: int) -> dict:
        r = self.index[i]
        offset, length = int(r["offset"]), int(r["length"])
        return {"features": torch.from_numpy(self._read_rows(offset, length)),
                "tokens": torch.from_numpy(np.array(self._toks[offset: offset + length])),
                "prompt_len": int(r["prompt_len"]), "label": float(r["label"])}


def load_unembedding(cache_dir: str, device) -> torch.Tensor:
    """unembed.pt as float32 [V, H] on device."""
    return torch.load(os.path.join(cache_dir, "unembed.pt"), map_location=device).to(torch.float32)
