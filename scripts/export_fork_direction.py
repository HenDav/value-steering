#!/usr/bin/env python3
"""Fork direction.pt (+ metadata.json) -> {"layers": {fork_layer: fp32 tensor}, "meta": {...}} for vocab_vfd.actadd.

Run where the steeringsafety-fork is importable (the pickle holds a utils.steering_utils.CandidateDirection).
A single-layer direction maps to {loc.layer: v}; the cumulative LAT composite (padded list) maps every
non-None entry. The vectors are RAW (the fork's ActAdd does not normalise)."""
import argparse, hashlib, json, os, sys
import torch

ap = argparse.ArgumentParser()
ap.add_argument("exp_dir"); ap.add_argument("out")
a = ap.parse_args()
cd = torch.load(os.path.join(a.exp_dir, "direction.pt"), weights_only=False)
meta = json.load(open(os.path.join(a.exp_dir, "metadata.json")))
app = meta["application_location"]
d = cd.direction
if isinstance(d, (list, tuple)):
    layers = {i: torch.as_tensor(v).float().reshape(-1) for i, v in enumerate(d) if v is not None}
else:
    layers = {int(cd.loc.layer): torch.as_tensor(d).float().reshape(-1)}
if sorted(layers) != sorted(int(x) for x in app["layer"]):
    sys.exit(f"!! direction layers {sorted(layers)} != metadata application layers {app['layer']}")
pos = str(app["pos"]).split(".")[-1].lower()
src = hashlib.sha256(open(os.path.join(a.exp_dir, "direction.pt"), "rb").read()).hexdigest()
torch.save({"layers": layers, "meta": {"positions": pos, "selected_factor": meta.get("factor"),
            "attr": app.get("attr"), "model_name": meta.get("model_name"), "source": os.path.abspath(a.exp_dir),
            "source_direction_sha256": src}}, a.out)
print(json.dumps({"out": a.out, "layers": sorted(layers), "positions": pos, "factor": meta.get("factor"),
                  "norms": {k: round(float(v.norm()), 3) for k, v in layers.items()}}))
