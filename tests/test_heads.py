"""Heads (CPU): the value head's files, loading either kind, the legacy converter, the method / head check,
and thresholds from levels."""
import json

import pytest
import torch

from value_steer import QHead, ValueHead, convert_legacy, load_head
from value_steer.heads import check_method, head_kind
from value_steer.levels import engine_threshold, request_threshold

H = 16


def value_head(seed=0, levels=(0.05, 0.45), thresholds=(0.8, 0.4)):
    torch.manual_seed(seed)
    head = ValueHead(H, {"base_model": "org/model"})
    for p in head.parameters():           # random, so defaults don't hide bugs
        torch.nn.init.normal_(p)
    head.set_calibration(levels, thresholds)
    return head


def q_head():
    head = QHead(H, {"base_model": "org/model", "sampling": {"temperature": 1.0, "top_k": -1, "top_p": 1.0}})
    head.set_calibration([0.45], [0.5])
    return head


def test_value_head_round_trip_is_bit_identical(tmp_path):
    head = value_head()
    head.save_pretrained(str(tmp_path / "v"))
    config = json.load(open(tmp_path / "v" / "config.json"))
    assert config["kind"] == "value" and config["hidden_size"] == H and config["levels"] == [0.05, 0.45]
    back = load_head(str(tmp_path / "v"))
    assert isinstance(back, ValueHead) and back.failure_threshold(0.45) == 0.4
    for a, b in zip(head.net.state_dict().values(), back.net.state_dict().values()):
        assert torch.equal(a, b)
    x = torch.randn(5, H, dtype=torch.bfloat16)          # any input dtype; scored in float32
    assert torch.equal(head.p(x), back.p(x)) and head.p(x).dtype == torch.float32
    with pytest.raises(FileExistsError):
        head.save_pretrained(str(tmp_path / "v"))


def test_load_head_reads_either_kind(tmp_path):
    q_head().save_pretrained(str(tmp_path / "q"))
    value_head().save_pretrained(str(tmp_path / "v"))
    assert isinstance(load_head(str(tmp_path / "q")), QHead) and isinstance(load_head(str(tmp_path / "v")), ValueHead)
    # QFD heads written before "kind" existed
    assert head_kind({"qfd_head_version": 1}) == "q"
    with pytest.raises(ValueError):
        ValueHead.from_pretrained(str(tmp_path / "q"))
    with pytest.raises(ValueError):
        head_kind({"kind": "other"})


def test_method_must_match_the_head():
    check_method("qfd", q_head())
    check_method("vfd", value_head())
    check_method("abstain", value_head())
    for method, head in (("vfd", q_head()), ("abstain", q_head()), ("qfd", value_head())):
        with pytest.raises(ValueError, match="needs a"):
            check_method(method, head)
    with pytest.raises(ValueError, match="method must be"):
        check_method("filter", q_head())


def test_value_head_validation(tmp_path):
    head = value_head()
    head.config["failure_thresholds"] = [1.2, 0.4]
    with pytest.raises(ValueError):
        head.save_pretrained(str(tmp_path / "bad"))
    head = value_head()
    head.config["sampling"] = {"temperature": 1.0, "min_p": 0.1}
    with pytest.raises(ValueError):
        head.save_pretrained(str(tmp_path / "bad2"))


def test_convert_legacy_sidecar(tmp_path):
    head = value_head()
    torch.save(head.net.state_dict(), tmp_path / "h.bin")
    json.dump({"feature_spec": {"layer": "final", "norm": "post", "pooling": "none", "dtype": "fp32"},
               "threshold": None,
               "meta": {"base_model": "org/model", "dataset": "beavertails", "hidden_size": H,
                        "polarity": "P(undesirable)",
                        "calibration": {"method": "conformal", "alphas": [0.05, 0.85],
                                        "thresholds": [0.58, 0.15], "n": 10, "n_safe": 8}}},
              open(tmp_path / "h.bin.meta.json", "w"))
    new = convert_legacy(str(tmp_path / "h.bin"), str(tmp_path / "out"), base_model_revision="abc")
    back = load_head(str(tmp_path / "out"))
    assert back.levels == [0.05, 0.85] and back.failure_thresholds == [0.58, 0.15]
    assert back.config["base_model"] == "org/model" and back.config["base_model_revision"] == "abc"
    assert back.config["task"] == "beavertails" and back.config["training"]["calibration"]["n_safe"] == 8
    x = torch.randn(3, H)
    assert torch.equal(new.p(x), head.p(x)) and torch.equal(back.p(x), head.p(x))
    torch.save({"x": torch.zeros(1)}, tmp_path / "bad.bin")
    with pytest.raises(ValueError):
        convert_legacy(str(tmp_path / "bad.bin"))


def test_thresholds_from_levels():
    head = value_head()
    assert engine_threshold({"level": 0.45}, head) == 0.4
    assert engine_threshold({"threshold": 0.3, "level": 0.45}, head) == 0.3
    assert engine_threshold({}, head) is None
    assert request_threshold({"level": 0.05}, head, 0.4) == 0.8
    assert request_threshold({"threshold": 0.7}, head, 0.4) == 0.7
    assert request_threshold(None, head, 0.4) == 0.4
    with pytest.raises(KeyError):
        request_threshold({"level": 0.25}, head, 0.4)        # not a calibrated level
    with pytest.raises(ValueError):
        request_threshold({}, head, None)
