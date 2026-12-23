#!/usr/bin/env python3
"""[s475a] one-line-per-run summary of main.json, bytes.json, paths.json, target.json and direct_r2.json.
Usage: python summarize_r2.py <measurement dir> > measurement_summary.log"""
import json, sys
from pathlib import Path
D = Path(sys.argv[1])
def r2s(x):
    try: return f"{float(x):.3f}"
    except Exception: return str(x)
print("== CLI, NEW tree (main.json): case, mode, --nn-nan-fill, --trials: rc, published family, r2, NN checkpoint nan_fill, scaler finite, filled cells by column (final fit), CV folds with fills, step5_nonfinite_features.cells, non-finite tokens in the sidecar")
for tag, r in json.loads((D / "main.json").read_text()).items():
    _, case, mode, s, ij, t = tag.split("__")
    ck = r.get("ckpt") if isinstance(r.get("ckpt"), dict) else {}
    nf = r.get("nn_nan_fill") or {}
    cols = ((nf.get("final_fit") or {}).get("columns") or {})
    fill = {k: v["train_nan"] + v["train_inf"] + v["val_nan"] + v["val_inf"] for k, v in cols.items()} if nf else None
    cv = {k: sorted(v["columns"]) for k, v in (nf.get("cv_folds") or {}).items()} if nf else None
    print(f"{case:34s} {mode:10s} {s:3s} {t} rc={r['rc']} family={r.get('meta_model_type')} r2={r2s(r.get('r2'))} "
          f"ckpt_nan_fill={ck.get('nan_fill')} scaler_finite={ck.get('scaler_finite')} final_fill={fill} cv={cv} "
          f"located={(r.get('step5_nonfinite_features') or {}).get('cells')} tokens={r.get('meta_nonfinite_tokens')}")
print("\n== direct fits (direct_r2.json): family: finished, loss finite, predictions finite, r2, distinct validation predictions (of 40), validation prediction std")
for case, row in json.loads((D / "direct" / "direct_r2.json").read_text()).items():
    print(case)
    for f in ("xgboost", "lightgbm", "catboost", "neural_net_off", "neural_net_on"):
        x = row[f]
        sd = x.get("pred_std_val")
        print(f"   {f:15s} finished={x.get('finished')} loss_finite={x.get('loss_finite')} preds_finite={x.get('preds_finite')} "
              f"r2={r2s(x.get('r2'))} distinct={x.get('pred_unique_val')} std={None if sd is None else round(sd, 3)}")
for name in ("paths", "target"):
    print(f"\n== {name}.json: rc, family, state_dict sha256 (first 12), final-fit fill record, located cells by column, B136/B150 lines")
    for tag, r in sorted(json.loads((D / f"{name}.json").read_text()).items()):
        ck = r.get("ckpt") if isinstance(r.get("ckpt"), dict) else {}
        print(tag.replace("20261220-120410-s475a", "NEW"), "rc", r["rc"], r.get("meta_model_type"),
              ck.get("state_dict_sha256", "")[:12], json.dumps((r.get("nn_nan_fill") or {}).get("final_fit")),
              json.dumps((r.get("step5_nonfinite_features") or {}).get("by_column")))
        for l in r["notable"]:
            if any(t in l for t in ("ERROR: [B150]", "ERROR: [B136]", "Traceback", "IncompleteJSONError")):
                print("     ", l[:300])
