"""Deployed-law coupling distance: statistic only, must not perturb the mask.

`mean_surviving_base_mass` is accumulated against softmax(RAW logits) -- temperature 1, unwarped,
full vocab -- which is not the law the model ships under. For a mask-and-renormalise policy the
per-step TV to a reference is exactly 1 - (surviving mass under that reference), so measuring
against the deployed warp is the coupling distance that actually characterises deployment.
"""
import os
import re

import torch

RUNNER = os.path.join(os.path.dirname(__file__), "..", "value_steer", "vocab_vfd_model_runner.py")
SRC = open(RUNNER).read()


def test_tv_identity_holds_numerically():
    """TV(pi', pi) == 1 - m for pi' = pi restricted to S and renormalised. This is the claim the
    whole coupling number rests on, so check it rather than assert it."""
    torch.manual_seed(0)
    for _ in range(200):
        V = 64
        p = torch.softmax(torch.randn(V) * 3, dim=-1)
        S = torch.rand(V) < 0.3
        if not S.any():
            continue
        m = float(p[S].sum())
        q = torch.zeros(V)
        q[S] = p[S] / m
        tv = 0.5 * float((q - p).abs().sum())
        assert abs(tv - (1.0 - m)) < 1e-5, (tv, 1 - m)


def test_deployed_p_is_never_fed_into_the_mask():
    """It may only be summed into the accumulator. If it ever reaches z or logits, the statistic
    has become an intervention and every prewarp result silently changes."""
    uses = [ln.strip() for ln in SRC.splitlines() if "deployed_p" in ln]
    assert uses, "accumulator missing"
    for ln in uses:
        if ln.startswith("#"):
            continue
        ok = (ln.startswith("deployed_p = None")
              or ln.startswith("deployed_p = torch.softmax")
              or ln.startswith("if deployed_p is not None")
              or "self._dep_mass_sum +=" in ln
              # the per-row TV and likelihood-ratio statistics recorded for the rollout log
              or ln.startswith(("self._pending_tv = ", "self._pending_tv_mode = ", "self._pending_lr = "))
              # CD / ARGS receive it for their TV statistic (self._mode_tv_sum) only
              or ln.startswith(("self._apply_cd(", "self._apply_args(", "def _apply_cd(", "def _apply_args(",
                                "if self.rollout_log and deployed_p is not None"))
              or "self._mode_tv_sum +=" in ln)
        assert ok, f"deployed_p used outside the statistic path: {ln}"
    # and it must not appear in any assignment to z or to logits
    for ln in SRC.splitlines():
        if re.match(r"\s*(z|logits)\s*=", ln):
            assert "deployed_p" not in ln, f"deployed_p leaked into the mask: {ln}"


def test_allowed_set_still_comes_from_apply_top_k_top_p():
    """The warp itself must be unchanged -- `allowed` is isfinite() of vLLM's own warped logits."""
    assert "wm = apply_top_k_top_p(w, kk, pp)" in SRC
    assert "allowed = torch.isfinite(wm)" in SRC
    assert "deployed_p = torch.softmax(wm, dim=-1)" in SRC


def test_accumulator_is_absent_not_guessed_when_the_warp_is_unknown():
    """Non-prewarp arms do not tell the runner the sampler's temp/k/p, so the field must be None
    rather than computed against a guessed law."""
    assert "deployed_p = None" in SRC
    assert "if self._dep_rows else None" in SRC


def test_sidecar_reports_mass_and_tv_consistently():
    assert '"deployed_surviving_mass"' in SRC
    assert '"deployed_coupling_tv"' in SRC
    tv = re.search(r'"deployed_coupling_tv": \(1\.0 - self\._dep_mass_sum / self\._dep_rows\)', SRC)
    assert tv, "TV must be reported as 1 - mass, not recomputed independently"
