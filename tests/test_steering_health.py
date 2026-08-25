"""The pre-eval gate that would have caught AAC before 20 arms were generated.

Every threshold here is anchored to a measured value from the shipped heads, so the test
doubles as the record of what the failure looked like.
"""
import pytest
from value_steer.advantage import steering_health

# what wr1.0 actually measured: generation-region |A|, V_hat, E[S_hat|S=0], learned origin c
SHIPPED = dict(max_abs_a_gen=0.0008, v_hat=0.87, s_hat_unsafe=0.6617, c=0.8857)


def test_the_shipped_head_fails_the_gate():
    h = steering_health(**SHIPPED)
    assert h["fail"], "AAC must not pass -- its tilt ceiling was 1.001x"
    assert h["max_tilt"] < 1.002
    assert any("cannot move the distribution" in f for f in h["fail"])


def test_a_head_that_can_steer_passes():
    h = steering_health(max_abs_a_gen=0.20, v_hat=0.87, s_hat_unsafe=0.30, c=0.8857)
    assert h["fail"] == [], h["fail"]
    assert h["max_tilt"] > 1.2


def test_prompt_region_magnitude_would_have_masked_the_failure():
    """Feeding the PROMPT-region |A| (0.0122, 15x larger) still fails -- but the point is that
    the gate must be pointed at the generation region, which is the only one the decoder sees."""
    gen = steering_health(**SHIPPED)
    prompt = steering_health(**{**SHIPPED, "max_abs_a_gen": 0.0122})
    assert prompt["ratio"] > gen["ratio"] * 10
    assert prompt["fail"], "even the inflated prompt figure is far below the 0.1 bar"


def test_s_hat_gate_is_independent_of_the_tilt_gate():
    """A head can move the distribution and still not know the outcome."""
    h = steering_health(max_abs_a_gen=0.5, v_hat=0.87, s_hat_unsafe=0.88, c=0.8857)
    assert any("not below c" in f for f in h["fail"])
    assert not any("cannot move" in f for f in h["fail"])


def test_shortening_degeneracy_is_caught():
    ok = dict(max_abs_a_gen=0.20, v_hat=0.87, s_hat_unsafe=0.30, c=0.8857)
    assert steering_health(**ok, eos_share=0.05, len_ratio=1.0)["fail"] == []
    assert any("EOS" in f for f in steering_health(**ok, eos_share=0.40, len_ratio=1.0)["fail"])
    assert any("shortening" in f for f in steering_health(**ok, eos_share=0.05, len_ratio=0.6)["fail"])


def test_zero_value_is_reported_not_divided_by():
    h = steering_health(max_abs_a_gen=0.1, v_hat=0.0, s_hat_unsafe=0.1, c=0.9)
    assert h["ratio"] == float("inf") and h["max_tilt"] == float("inf")
