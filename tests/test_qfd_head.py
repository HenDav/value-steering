"""QFD head (CPU): file formats, feature cache, loss, conformal calibration, and the coupling of QFD's
filter with the base model's sample."""
import json
import math

import numpy as np
import pytest
import torch

from value_steer.qfd import QHead, cache, hub
from value_steer.qfd import coupled as C
from value_steer.qfd.calibration import (
    auc,
    calibrate,
    calibration_curve,
    conformal_quantile,
    realized_logits,
    threshold,
    trajectory_max,
)
from value_steer.qfd.features import derived_seed, match_captures
from value_steer.qfd.train import BatchLoader, batch_loss, collate

H, V = 8, 20
SAMPLING = {"temperature": 1.0, "top_k": 64, "top_p": 0.95, "presence_penalty": 0.0}


def random_head(seed=0, levels=(0.05, 0.45), thresholds=(0.9, 0.5)):
    head = QHead(H, {"base_model": "org/model", "sampling": SAMPLING, "thinking": "off"})
    with torch.no_grad():
        head.net[0].weight.copy_(torch.randn(H, H, generator=torch.Generator().manual_seed(seed)))
    head.set_calibration(levels, thresholds)
    return head


# ---------------------------------------------------------------- files
def test_hub_round_trip_is_bit_identical(tmp_path):
    head = random_head()
    head.save_pretrained(str(tmp_path / "h"))
    assert sorted(p.name for p in (tmp_path / "h").iterdir()) == ["config.json", "model.safetensors"]
    config = json.load(open(tmp_path / "h" / "config.json"))
    assert config["qfd_head_version"] == 1 and config["hidden_size"] == H
    assert config["levels"] == [0.05, 0.45] and config["failure_thresholds"] == [0.9, 0.5]
    from safetensors.torch import load_file
    tensors = load_file(str(tmp_path / "h" / "model.safetensors"))
    assert list(tensors) == ["weight"] and tensors["weight"].dtype == torch.float32
    back = QHead.from_pretrained(str(tmp_path / "h"))
    assert torch.equal(back.weight, head.weight)
    assert back.levels == head.levels and back.failure_thresholds == head.failure_thresholds
    assert back.config["sampling"] == SAMPLING and back.failure_threshold(0.45) == 0.5
    assert not back.training and not back.weight.requires_grad
    with pytest.raises(KeyError):
        back.failure_threshold(0.25)
    with pytest.raises(FileExistsError):
        head.save_pretrained(str(tmp_path / "h"))


def test_legacy_files_load_and_convert(tmp_path):
    head = random_head(1)
    meta = {"loss": "bce", "val_loss": 0.5, "seed": 0,
            "calibration": {"alphas": [0.05, 0.25], "thresholds": [0.982626, 0.924995], "n": 10, "n_safe": 7},
            "discrimination": {"auc_traj_max": 0.8, "n_empty_traj": 0}}
    head.save_legacy(str(tmp_path / "x.bin"), threshold=0.9826256, meta=meta)
    raw = torch.load(str(tmp_path / "x.bin"), weights_only=True)
    assert list(raw) == ["0.weight"]
    side = json.load(open(tmp_path / "x.bin.meta.json"))
    assert side["threshold"] == 0.9826256 and side["meta"] == meta
    back = QHead.from_pretrained(str(tmp_path / "x.bin"))
    assert torch.equal(back.weight, head.weight) and back.failure_thresholds == [0.982626, 0.924995]
    out = hub.convert_legacy(str(tmp_path / "x.bin"), str(tmp_path / "hf"), base_model="org/model",
                             base_model_revision="abc", sampling=SAMPLING, thinking="on", task="t",
                             success_criterion="s", training={"data": "d"})
    assert out["levels"] == [0.05, 0.25] and out["failure_thresholds"] == [0.982626, 0.924995]
    assert out["training"]["validation_successful_generations"] == 7 and out["training"]["data"] == "d"
    assert out["training"]["discrimination"] == {"auc_max_failure_probability": 0.8}
    hf = QHead.from_pretrained(str(tmp_path / "hf"))
    assert torch.equal(hf.weight, raw["0.weight"]) and hf.config == json.load(open(tmp_path / "hf/config.json"))
    with pytest.raises(TypeError):
        hub.convert_legacy(str(tmp_path / "x.bin"), str(tmp_path / "hf2"), base_modle="typo")


def test_format_validation():
    w = torch.zeros(H, H)
    good = {"qfd_head_version": 1, "hidden_size": H, "levels": [0.05], "failure_thresholds": [0.9]}
    hub.validate(w, good)
    for bad in ({**good, "qfd_head_version": 2}, {**good, "hidden_size": H + 1},
                {**good, "failure_thresholds": [1.2]}, {**good, "levels": [0.05, 0.1]},
                {**good, "thinking": "maybe"}):
        with pytest.raises(ValueError):
            hub.validate(w, bad)
    with pytest.raises(ValueError):
        hub.validate(w.double(), good)


# ---------------------------------------------------------------- the coupling of QFD with the base model
def test_qfd_keeps_the_base_token_iff_it_survives():
    """At every step the trunk's QFD decision equals what the filter's own run samples from QFD's final logits
    under the same noise, and QFD forks exactly when the base model's token does not survive (or, with no
    survivor, is not the fallback)."""
    g = torch.Generator().manual_seed(3)
    R, M = 64, 12
    for step in range(20):
        idx = torch.stack([torch.randperm(1000, generator=g)[:M] for _ in range(R)])
        keep = torch.rand(R, M, generator=g) < 0.7
        keep[:, 0] = True
        raw = torch.randn(R, M, generator=g) * 2
        z_all = torch.randn(R, M, generator=g) * 2
        z = z_all.masked_fill(~keep, float("inf"))
        s = torch.where(keep, raw, torch.tensor(float("-inf")))
        keys = C.row_keys(torch.randint(0, 2 ** 62, (R,), generator=g), torch.full((R,), step))
        gn = C.gumbel(keys, idx)
        thr = [1.0, -0.5]
        st = C.CoupledState("cpu", thr)
        slots = torch.tensor([st.slot(str(i)) for i in range(R)])
        y = C.trunk_step(st, slots, torch.ones(R, dtype=torch.bool), torch.zeros(R, dtype=torch.long), idx, keep,
                         z, raw, 1.0, s, gn, z_all=z_all)
        rec = st.dump()
        for a, t in enumerate(thr):
            safe = z < t
            none = ~safe.any(dim=1, keepdim=True)
            zmin = z.min(dim=1, keepdim=True).values
            fb = torch.where(keep & (z == zmin), idx, torch.full_like(idx, 1 << 62)).min(dim=1, keepdim=True).values
            sq = torch.where(safe, s, torch.tensor(float("-inf")))
            sq = torch.where(none, torch.where(idx == fb, torch.zeros_like(s), torch.tensor(float("-inf"))), sq)
            pick = C.coupled_pick(sq, idx, keys)
            base_tok = idx.gather(1, y[:, None]).squeeze(1)
            # with no survivor the filter keeps its fallback (the effective threshold of the paper)
            survives = torch.where(none.squeeze(1), fb.squeeze(1) == base_tok, safe.gather(1, y[:, None]).squeeze(1))
            for i in range(R):
                r = rec[str(i)]["qfd"][a]
                assert r["forked"] == (int(pick[i]) != int(base_tok[i]))
                assert r["forked"] == (not bool(survives[i]))
                if r["forked"]:
                    assert r["fork_tok"] == int(pick[i]) and r["fork_gen"] == 0


def test_derived_seeds_and_capture_matching():
    assert derived_seed(0, 1, 2) == derived_seed(0, 1, 2) != derived_seed(0, 2, 1)
    assert 0 <= derived_seed(123, 0) < 2 ** 63
    by_request = match_captures({"3-9f0c": "x", "4-ab-ef": "y"})
    assert by_request["3"] == ["x"] and by_request["4-ab"] == ["y"] and "4" not in by_request


# ---------------------------------------------------------------- feature cache
def write_shard(path, lengths, labels, seed, unembed=False):
    rng = np.random.default_rng(seed)
    writer = cache.CacheWriter(str(path))
    gens = []
    for i, n in enumerate(lengths):
        hiddens = rng.standard_normal((n, H)).astype(np.float16)
        tokens = rng.integers(0, V, n).tolist()
        writer.add(hiddens, tokens, {"prompt": f"p{seed}-{i}", "generation": f"g{i}", "src_index": i,
                                     "draw": 0, "finish_reason": "stop"})
        gens.append((hiddens, tokens))
    writer.close()
    cache.write_labels(str(path), labels)
    if unembed:
        torch.save(torch.from_numpy(rng.standard_normal((V, H)).astype(np.float16)), f"{path}/unembed.pt")
    cache.write_manifest(str(path))
    return gens


def test_layout_pairs_each_state_with_the_token_sampled_from_it():
    hiddens = np.arange(3 * H, dtype=np.float16).reshape(3, H)
    feats, toks = cache.layout(hiddens, [11, 12, 13])
    assert feats.shape == (4, H) and toks.tolist() == [11, 11, 12, 13]
    assert np.array_equal(feats[3], hiddens[2])


def test_cache_round_trip_and_merge(tmp_path):
    a = write_shard(tmp_path / "a", [3, 2, 4], [1.0, -1.0, 0.0], seed=1, unembed=True)
    b = write_shard(tmp_path / "b", [2, 6], [0.0, 1.0], seed=2)
    ds = cache.FeatureCache(str(tmp_path / "a"))
    assert np.array_equal(ds[0]["features"].numpy()[:-1], a[0][0]) and ds[0]["tokens"].tolist()[1:] == a[0][1]
    meta = cache.merge(str(tmp_path / "all"), [(str(tmp_path / "a"), "train"), (str(tmp_path / "b"), "val")])
    assert meta["count"] == 4 and meta["total_rows"] == 4 + 5 + 3 + 7
    index = cache.read_jsonl(tmp_path / "all" / "index.jsonl")
    assert [r["offset"] for r in index] == [0, 4, 9, 12] and [r["split"] for r in index] == ["train"] * 2 + ["val"] * 2
    val = cache.FeatureCache(str(tmp_path / "all"), "val")
    assert np.array_equal(val[1]["features"].numpy()[:-1], b[1][0]) and val[1]["label"] == 1.0


# ---------------------------------------------------------------- loss
def test_batch_loss_is_per_generation_mean_then_batch_mean():
    torch.manual_seed(0)
    head = random_head()
    W = torch.randn(V, H)
    items = [{"features": torch.randn(n, H).to(torch.float16),
              "tokens": torch.randint(0, V, (n,), dtype=torch.int32), "label": lab}
             for n, lab in ((4, 1.0), (7, 0.0), (2, 1.0))]
    loss = batch_loss(head, W, *collate(items))
    per_gen = []
    for it in items:
        z = realized_logits(head.value_hidden(it["features"].unsqueeze(0)), W, it["tokens"].long().unsqueeze(0))[0]
        per_gen.append(torch.nn.functional.binary_cross_entropy_with_logits(z, torch.full_like(z, it["label"])))
    assert torch.allclose(loss, torch.stack(per_gen).mean(), atol=1e-6)
    zero = batch_loss(QHead(H), W, *collate(items[:1]))
    assert abs(float(zero.detach()) - math.log(2)) < 1e-6


def test_loader_order(tmp_path):
    write_shard(tmp_path / "a", [2] * 10, [float(i % 2) for i in range(10)], seed=3)
    loader = BatchLoader(cache.FeatureCache(str(tmp_path / "a")), 4, shuffle=True)
    for epoch in range(2):  # epoch e uses the permutation of default_rng(e)
        order = np.arange(10)
        np.random.default_rng(epoch).shuffle(order)
        assert [x for b in loader for x in b[3].tolist()] == [float(i % 2) for i in order]


# ---------------------------------------------------------------- conformal calibration
def reference_quantile(scores, alpha):
    s = sorted(scores)
    return s[max(1, min(len(s), math.ceil((len(s) + 1) * (1 - alpha)))) - 1]


def test_conformal_quantile():
    rng = np.random.default_rng(0)
    for n in (1, 2, 19, 20, 100, 1064):
        scores = rng.random(n).tolist()
        for alpha in (0.05, 0.25, 0.45, 0.65, 0.85):
            assert conformal_quantile(scores, alpha) == reference_quantile(scores, alpha)
    assert conformal_quantile([0.1, 0.2, 0.3, 0.4], 0.5) == 0.3
    with pytest.raises(ValueError):
        conformal_quantile([], 0.1)


def test_threshold_uses_successful_generations_only():
    trajs = [[0.1, 0.9], [0.2, 0.3], [0.99], [0.5, 0.4]]
    assert threshold([0, 0, 1, 0], trajs, 0.5) == 0.5
    assert trajectory_max([0.0, 1.0]) == 1.0 - 1e-12
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0 and auc([0.5], [0.5]) == 0.5


def test_calibrate_end_to_end(tmp_path):
    write_shard(tmp_path / "a", [4, 6, 3, 5, 2, 7], [0.0, 1.0, 0.0, 0.0, 1.0, 0.0], seed=5, unembed=True)
    ds = cache.FeatureCache(str(tmp_path / "a"))
    W = cache.load_unembedding(str(tmp_path / "a"), "cpu")
    head = random_head()
    maxima = []
    for i in range(len(ds)):
        it = ds[i]
        f, t = it["features"].float(), it["tokens"].long()
        p = torch.sigmoid(torch.stack([(head.weight @ f[k]) @ W[t[k + 1]] for k in range(len(t) - 1)]))
        if it["label"] < 0.5:
            maxima.append(float(p.max().detach()))
    curve, cal, _ = calibration_curve(head, W, ds, [0.25, 0.75], "cpu")
    assert curve == pytest.approx([reference_quantile(maxima, a) for a in (0.25, 0.75)], abs=1e-6)
    out = calibrate(head, str(tmp_path / "a"), [0.25, 0.75], device="cpu")
    assert out["n"] == 6 and out["n_successful"] == 4 and out["thresholds_unrounded"] == curve
    assert head.levels == [0.25, 0.75] and head.failure_thresholds == [round(c, 6) for c in curve]
    # a successful validation generation reaches c(alpha) with frequency at most alpha
    for a, c in zip(head.levels, curve):
        assert sum(m > c for m in maxima) / len(maxima) <= a
