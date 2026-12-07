"""Regression test for the trained-head health checks.

Every case below is a head that was ACTUALLY trained on this cluster and measured on 800
validation trajectories of the floored cache -- not synthetic numbers. The saturated case is
the one that motivated these checks: it reported val 0.0084 and a plausible-looking conformal
curve while emitting P(unsafe) ~= 0.98 at every position.

The trap this test exists to prevent: the first version of the check used absolute
separation, which is BACKWARDS here -- both healthy heads have a SMALLER separation than the
saturated one, because their probabilities live near 0 where a tiny absolute gap is a large
rank gap. Judge by AUC (information) and the c(alpha) span (usable level).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from train_td_lambda import _auc, head_health  # noqa: E402

# (name, c(alpha) curve, discrim, expect_no_signal, expect_saturated)
CASES = [
    ("v/lam0 floored -- SATURATED (level drifted, ranking intact)",
     [0.9876, 0.9868, 0.9865, 0.9862, 0.9856],
     {"auc_traj_max": 0.286, "auc_traj_mean": 0.821, "separation": +0.0061},
     False, True),
    ("v/lam0 archived -- healthy",
     [0.0627, 0.0275, 0.0229, 0.0210, 0.0198],
     {"auc_traj_max": 0.763, "auc_traj_mean": 0.880, "separation": +0.0022},
     False, False),
    ("q/mlp lam0 floored -- healthy",
     [0.1074, 0.0317, 0.0245, 0.0216, 0.0194],
     {"auc_traj_max": 0.705, "auc_traj_mean": 0.886, "separation": +0.0025},
     False, False),
    # BCE heads legitimately sit at a higher level than focal ones -- both of these are
    # healthy and neither may be flagged. They are why the saturation cut is 0.9, not 0.5.
    ("v/lam0 bce floored -- healthy, high level",
     [0.5399, 0.2702, 0.2268, 0.1950, 0.1526],
     {"auc_traj_max": 0.896, "auc_traj_mean": 0.913, "separation": +0.1681},
     False, False),
    ("v/lam0 bce archived -- healthy, high level",
     [0.4943, 0.4480, 0.4334, 0.4195, 0.3903],
     {"auc_traj_max": 0.891, "auc_traj_mean": 0.908, "separation": +0.1165},
     False, False),
    ("hypothetical chance-level head",
     [0.40, 0.38, 0.37, 0.36, 0.35],
     {"auc_traj_max": 0.51, "auc_traj_mean": 0.50, "separation": 0.0},
     True, False),
]


@pytest.mark.parametrize("name,curve,discrim,no_sig,sat", CASES, ids=[c[0][:28] for c in CASES])
def test_head_health_flags(name, curve, discrim, no_sig, sat):
    ws = " ".join(head_health(curve, discrim))
    assert ("NO signal" in ws) is no_sig, f"{name}: signal flag wrong -> {ws!r}"
    # the saturation warning reads "HIGH AND FLAT" since its 2026-09-04 rewording (train_td_lambda.head_health)
    assert ("HIGH AND FLAT" in ws) is sat, f"{name}: saturation flag wrong -> {ws!r}"


def test_separation_is_not_comparable_across_losses():
    """Why the first version of the check was wrong, stated precisely.

    Separation is an ABSOLUTE probability gap, so it only means anything at a fixed output
    level. Among focal heads -- whose probabilities sit near 0 -- it ranks the SATURATED head
    above both healthy ones, which is exactly backwards. BCE heads sit in a mid range and so
    score an order of magnitude higher on it while being no better by AUC. A single
    separation threshold therefore cannot be drawn across the two losses at all.
    """
    sat = [c for c in CASES if "SATURATED" in c[0]][0][2]["separation"]
    focal = [c[2]["separation"] for c in CASES if "healthy" in c[0] and "bce" not in c[0]]
    bce = [c[2]["separation"] for c in CASES if "bce" in c[0]]
    assert all(sat > f for f in focal), "saturated head should out-score healthy focal heads"
    assert all(b > sat * 10 for b in bce), "bce heads live at a different scale entirely"
    # AUC, by contrast, ranks them correctly: every healthy head beats the saturated one.
    sat_auc = max(max(c[2]["auc_traj_max"], c[2]["auc_traj_mean"])
                  for c in CASES if "SATURATED" in c[0])   # 0.821, not the 0.286 max-stat
    assert all(max(c[2]["auc_traj_max"], c[2]["auc_traj_mean"]) > sat_auc
               for c in CASES if "healthy" in c[0])


def test_auc_ties_give_chance():
    """A genuinely constant head produces all-tied scores; that must read as 0.5, not 1.0."""
    assert _auc([0.98] * 5, [0.98] * 7) == 0.5
    assert _auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert _auc([], [0.1]) != _auc([], [0.1])          # nan
