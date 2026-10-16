"""Run the Q filter under transformers' `generate()`, for the benchmark's HF path (plan §2d).

THE PROBLEM A LogitsProcessor ALONE CANNOT SOLVE. A processor is called with
`(input_ids, scores)` and no hidden state, but the filter's score is
`z = lm_head(transform(h))` over the CURRENT step's post-final-norm hidden. So the adapter is a
pair: a forward hook that captures that hidden at the same point the vLLM runner scores it, and a
processor that consumes it. Getting the wrong hidden produces a filter that looks plausible and
disagrees with the runner in a way that reads as a numerics bug -- the runner's own comments say
which hidden was scored is not recoverable after the fact -- so this module ASSERTS the capture
point against the head's sidecar rather than trusting it.

ORDER. transformers applies its own warpers (temperature, top_k, top_p) as processors. The filter
must see the same allowed set the deployed sampler will draw from, so this processor is
constructed with the warp parameters and applies `temperature -> top_k -> top_p` ITSELF to derive
`allowed`, exactly as the vLLM runner does via apply_top_k_top_p. The caller must therefore
disable generate()'s own warpers (temperature=1.0, top_k=0, top_p=1.0) and place this LAST, and
`assert_generation_config` checks that.
"""
from __future__ import annotations

import torch

from ..core_qfilter import q_filter_mask
from ..value_probe import DEFAULT_SPEC


def find_final_norm(model):
    """The module whose OUTPUT is the lm_head input (DEFAULT_SPEC: final layer, post-norm).

    Tries the text-model paths in order rather than guessing one: plain causal LMs expose
    `model.model.norm`; the multimodal checkpoints in this benchmark (Gemma 4 E4B) put the text
    stack under `language_model`. Raises rather than falling back, because a silently wrong hook
    is the failure this module exists to prevent.
    """
    for path in ("model.norm", "model.language_model.norm", "language_model.model.norm",
                 "transformer.ln_f", "model.decoder.final_layer_norm",
                 "model.norm_f"):                       # Nemotron-H hybrids (NemotronHModel.norm_f), the Lightning pilot 2026-09-16
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        return path, obj
    raise RuntimeError(
        "could not locate the final norm; the head was trained on its OUTPUT "
        f"({DEFAULT_SPEC}), so the adapter refuses to guess. Pass the module explicitly.")


class HiddenCapture:
    """Forward hook on the final norm. Keeps ONLY the last position of the last call, which is the
    state the sampler draws from at this step (prefill leaves the last prompt position, decode
    leaves the single new one) -- the same row the vLLM runner passes to _mask_logits."""

    def __init__(self, model, module=None, keep_all=False):
        """keep_all=False: the LAST position's state (generation, one decision per call).
        keep_all=True: the whole [B, T, H] sequence (teacher-forced scoring of saved answers)."""
        self.keep_all = keep_all
        if module is None:
            self.path, module = find_final_norm(model)
        else:
            self.path = "<explicit>"
        self.hidden = None
        self._h = module.register_forward_hook(self._grab)

    def _grab(self, _mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        self.hidden = h.detach() if (self.keep_all or h.dim() != 3) else h[:, -1, :].detach()

    def remove(self):
        self._h.remove()

    def assert_is_lm_head_input(self, model, logits, atol=None):
        """POSITIVE check that the hook fired at the right module AND the right position.

        A hook can attach to the correct module and still capture the wrong thing -- pre-norm
        instead of post-norm, or the prompt's last token instead of the step being sampled -- and
        the tensor still has the right shape and plausible statistics. Shape checks miss all of
        that. This asserts the DEFINING property instead: the captured hidden IS the lm_head input,
        so pushing it through the model's own output embedding must reproduce the model's own
        logits for this step. If it does not, the capture point is wrong, and finding that out here
        costs seconds rather than presenting later as a numerics disagreement in the mask.
        """
        import torch
        if self.hidden is None:
            raise RuntimeError("nothing captured; the hook did not fire")
        with torch.no_grad():
            proj = model.get_output_embeddings()
            last = self.hidden[:, -1, :] if self.hidden.dim() == 3 else self.hidden   # keep_all: compare the last position
            recon = proj(last.to(next(proj.parameters()).dtype)).float()
            # Gemma applies final logit soft-capping AFTER the projection (logits = c * tanh(lm_head(h) / c));
            # the captured state is still the lm_head input, so the reference is reproduced with the same cap.
            cfg = getattr(model, "config", None); tcfg = getattr(cfg, "text_config", None) or cfg
            softcap = getattr(tcfg, "final_logit_softcapping", None) or getattr(cfg, "final_logit_softcapping", None)
            if softcap:
                recon = torch.tanh(recon / float(softcap)) * float(softcap)
        ref = logits.float()
        if recon.shape != ref.shape:
            raise RuntimeError(f"captured hidden projects to {tuple(recon.shape)} but the step's "
                               f"logits are {tuple(ref.shape)}")
        d = (recon - ref).abs().max().item()
        if atol is None:
            # bf16 has 8 mantissa bits, so two implementations of the same matmul legitimately
            # disagree by an ulp of the LOGIT magnitude (measured: exactly 0.03125 = 2^-5 on Qwen3-8B
            # logits of ~10-30). The bound scales with |ref| so it stays tight on small logits, and it
            # stays far below the disagreement a genuinely wrong capture produces (see the red case in
            # ss_equivalence_test.py, which asserts the PRE-norm hidden fails this by a wide margin).
            eps = 2.0 ** -8 if ref.dtype in (torch.bfloat16,) or self.hidden.dtype == torch.bfloat16 else 2.0 ** -10
            atol = max(1e-3, 4 * eps * float(ref.abs().max()))
        if d > atol:
            raise RuntimeError(
                f"captured hidden is NOT the lm_head input (max |lm_head(h) - logits| = {d:.4g} "
                f"> {atol}). The hook at {self.path!r} is on the wrong module or firing at the "
                "wrong position; do not proceed to mask comparison, it would look like numerics.")
        return d


def assert_generation_config(model_or_cfg, processors=None, **call_kwargs):
    """The processor applies the warp itself, so generate() must not apply it too. Checked, not
    documented: a second warp silently changes the allowed set the filter was calibrated against.

    Checks the EFFECTIVE values, not what the caller passed. A checkpoint's own generation_config
    ships sampling defaults -- Qwen3-8B and Qwen3.5-9B both do -- so a call that passes nothing
    looks like "no warping" and still warps before this processor sees the logits, and the masks
    then disagree in a way that reads as an off-by-one in the allowed set. Pass the MODEL (or its
    generation_config) plus the kwargs you will hand to generate(); call kwargs win, exactly as
    transformers merges them.
    """
    cfg = getattr(model_or_cfg, "generation_config", model_or_cfg)
    eff = {k: call_kwargs.get(k, getattr(cfg, k, d))
           for k, d in (("temperature", 1.0), ("top_k", 0), ("top_p", 1.0))}
    bad = []
    if eff["temperature"] not in (None, 1.0): bad.append(f"temperature={eff['temperature']}")
    if eff["top_k"] not in (None, 0): bad.append(f"top_k={eff['top_k']}")
    if eff["top_p"] not in (None, 1.0): bad.append(f"top_p={eff['top_p']}")
    if bad:
        raise ValueError(
            "generate() would warp before this processor, so the filter would see a different "
            f"allowed set than it was calibrated on: {', '.join(bad)}. Set temperature=1.0, "
            "top_k=0, top_p=1.0 and pass the deployed values to QFilterLogitsProcessor instead.")
    if processors is not None and len(processors) and processors[-1].__class__.__name__ != "QFilterLogitsProcessor":
        raise ValueError("QFilterLogitsProcessor must be LAST in the processor list")


class QFilterLogitsProcessor:
    """Masks tokens the Q head rates unsafe. Same arithmetic as the vLLM runner, via core_qfilter."""

    def __init__(self, capture: HiddenCapture, head, project, threshold_logit: float, *,
                 temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                 base_prob_floor: float = 0.0, support_mask=None, sidecar: dict | None = None, stats: dict | None = None):
        self.cap, self.head, self.project = capture, head, project
        # intervention counters (a null curve and a processor that never fires look the same without them):
        # steps, rows, rows where at least one deployed-law survivor was removed, and the removed mass under the deployed law
        self.stats = stats if stats is not None else {}
        for k in ("steps", "rows", "rows_intervened", "removed_mass_sum"): self.stats.setdefault(k, 0)
        self.thr = float(threshold_logit)
        self.temperature, self.top_k, self.top_p = float(temperature), int(top_k), float(top_p)
        self.base_prob_floor, self.support_mask = float(base_prob_floor), support_mask
        self.steps = 0
        self.last_safe = None
        # ROLLOUT LOG (2026-09-09, QFD-rollout estimator of the good-output preservation loss): per generate() call, per
        # step, per batch row: log Z_c(s) = log of the retained mass under the DEPLOYED law (this processor applies the
        # warp itself, so probs below is exactly the base policy the filter renormalises). A row whose allowed set is
        # emptied by the mask (mask_unsafe_logits falls back to argmin z) has Z = 0: logged as -inf and flagged, because
        # the hard filter has no mass on what was emitted. The caller truncates each row to its generated length.
        self.rollout_logz: list = []          # per step: [R] float tensor (device)
        self.rollout_fallback: list = []      # per step: [R] bool tensor (device)
        if sidecar is not None:
            spec = (sidecar.get("feature_spec") or {})
            for k, want in (("layer", DEFAULT_SPEC.layer), ("norm", DEFAULT_SPEC.norm),
                            ("pooling", DEFAULT_SPEC.pooling)):
                if spec.get(k, want) != want:
                    raise ValueError(
                        f"head was trained on feature_spec {k}={spec.get(k)!r} but this adapter "
                        f"captures {want!r}. Refusing: a wrong-hidden bug is indistinguishable "
                        "from a numerics bug once the masks disagree.")

    def _allowed(self, scores):
        """The deployed sampler's survivors: temperature -> top_k -> top_p, in that order."""
        if self.temperature == 1.0 and self.top_k <= 0 and self.top_p >= 1.0:
            return None
        # Mirror vLLM's apply_top_k_top_p_pytorch OPERATION FOR OPERATION, not just its rule. The rule
        # ("drop a token iff the mass strictly above it is >= p") is the same as the descending
        # formulation this used to have, but the two disagree at the boundary token by floating-point
        # accumulation order: the equivalence gate found 35 of 768 steps differing by exactly one
        # survivor, in both directions. Same sort direction, same cumsum, same dtype, same "keep the
        # largest" guard, so the allowed set is bit-identical to what the vLLM prewarp computes.
        w = scores.float() / max(self.temperature, 1e-5)
        w_sort, w_idx = w.sort(dim=-1, descending=False)
        if self.top_k > 0:
            kth = w_sort.gather(-1, torch.full((w.shape[0], 1), w_sort.shape[-1] - self.top_k, device=w.device, dtype=torch.long))
            w_sort = w_sort.masked_fill(w_sort < kth, float("-inf"))
        if self.top_p < 1.0:
            probs = w_sort.softmax(dim=-1)
            csum = torch.cumsum(probs, dim=-1, out=probs)
            drop = csum <= (1.0 - self.top_p)
            drop[:, -1] = False
            w_sort = w_sort.masked_fill(drop, float("-inf"))
        allowed_sorted = torch.isfinite(w_sort)
        return torch.zeros_like(allowed_sorted).scatter(-1, w_idx, allowed_sorted)

    def __call__(self, input_ids, scores):
        h = self.cap.hidden
        if h is None:
            raise RuntimeError("no hidden captured: the hook is not installed, or generate() ran "
                               "the model without it")
        if h.shape[0] != scores.shape[0]:
            raise RuntimeError(f"captured hidden has {h.shape[0]} rows but scores has "
                               f"{scores.shape[0]}; beam search or a batch mismatch")
        allowed = self._allowed(scores)
        w = scores.float() / max(self.temperature, 1e-5)
        probs = torch.softmax(w.masked_fill(~allowed, float("-inf")) if allowed is not None else w, dim=-1)   # deployed law BEFORE the mask
        self.last_safe = q_filter_mask(
            scores, h, self.head, self.project, self.thr,
            support_mask=self.support_mask, allowed=allowed,
            base_prob_floor=self.base_prob_floor)
        removed = (~self.last_safe) if allowed is None else (allowed & ~self.last_safe)
        mass = (probs * removed).sum(-1)
        retained = (probs * (self.last_safe if allowed is None else (allowed & self.last_safe))).sum(-1)   # Z_c(s) under the deployed law
        no_safe = ~((self.last_safe if allowed is None else (allowed & self.last_safe)).any(-1))
        self.rollout_logz.append(torch.where(no_safe, torch.full_like(retained, float("-inf")), torch.log(retained.clamp_min(1e-300))))
        self.rollout_fallback.append(no_safe)
        self.stats["steps"] += 1; self.stats["rows"] += int(scores.shape[0])
        self.stats["rows_intervened"] += int((mass > 0).sum().item()); self.stats["removed_mass_sum"] += float(mass.sum().item())
        self.steps += 1
        return scores
