#!/usr/bin/env python3
"""recal_head.py -- RECALIBRATE A TRAINED Q HEAD UNDER ANOTHER SAMPLING LAW (Hen 11-15, the top-p ablation: SALAD x Nemotron at top-p 0.99 / 1.0,
"QFD 0.65, recalibrated per law"). The head's weights stay exactly as trained; only c(alpha) is recomputed, by the trainer's own
_calibrate (train_td_lambda.py: the same validation loader, unembedding, token shift and calibration.posterior_threshold), on a feature
cache of VALIDATION rollouts sampled under the new law. Writes OUT (+ .meta.json): the same weights, the stored meta with "calibration"
and "discrimination" replaced and "recalibrated" recording the law and the source head.

  recal_head.py --head HEAD.bin --cache-dir MERGED_CACHE --out NEW.bin --law 1.0,-1,0.99 [--alphas .05,.25,.45,.65,.85]"""
import argparse, json, os, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import train_td_lambda as T
from value_steer.value_probe import load_vocab_value_head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True); ap.add_argument("--cache-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--law", required=True, help="the law the validation rollouts were sampled under (recorded in the meta)")
    ap.add_argument("--alphas", default="0.05,0.25,0.45,0.65,0.85"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    meta = json.load(open(a.head + ".meta.json")); m = meta.get("meta", meta)
    if m.get("kind") != "q": raise SystemExit("!! recal_head: q heads only")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    W = T._unembed(a.cache_dir, dev)
    va_ds, _ = T._loader(a.cache_dir, "val", 8, False, True, a.workers)
    head = load_vocab_value_head(a.head, va_ds.H, dev, arch=m.get("arch", "bilinear"))
    args = argparse.Namespace(kind="q")                       # _calibrate reads args.kind only
    alphas = [float(x) for x in a.alphas.split(",")]
    with torch.no_grad():
        curve, n, nsafe, discrim = T._calibrate(args, va_ds, head, W, alphas, dev)
    old = (m.get("calibration") or {}).get("thresholds")
    cal = {"method": "decode-matched conformal posterior_threshold", "alphas": alphas, "thresholds": [round(c, 6) for c in curve], "n": n,
           "n_safe": nsafe, "n_empty_traj": discrim.get("n_empty_traj"), "n_empty_traj_safe": discrim.get("n_empty_traj_safe")}
    shutil.copyfile(a.head, a.out)
    m2 = dict(m, calibration=cal, discrimination=discrim,
              recalibrated={"law": a.law, "from_head": os.path.basename(a.head), "previous_thresholds": old, "cache": os.path.abspath(a.cache_dir)})
    out_meta = dict(meta, meta=m2) if "meta" in meta else m2
    json.dump(out_meta, open(a.out + ".meta.json", "w"), indent=1)
    print(f"[recal] law {a.law}: n {n} (safe {nsafe}); c(alpha) {' '.join(f'{c:.4f}' for c in curve)} (was {old})", flush=True)
    print(f"[discrim] AUC(mean)={discrim['auc_traj_mean']:.3f} AUC(max)={discrim['auc_traj_max']:.3f}", flush=True)


if __name__ == "__main__":
    main()
