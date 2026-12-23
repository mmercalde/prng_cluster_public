#!/usr/bin/env python3
"""[s475a round 2; s470a's measure_direct.py with the NN run twice: nan_fill None (= --nn-nan-fill off, the legacy
scaler) and nan_fill='train_mean' (= on). torch seeded per fit; catboost_info written to the scratch folder, not the repo.]
[s470a Step 1] What each Step 5 family does with NaN in the five Step 3 columns.
Calls Step 5's own training functions (MultiModelTrainer._train_xgboost/_lightgbm/_catboost: the inline tree path
that _run_single_model and the Optuna trials use; train_single_trial.train_neural_net with normalize_features=True,
use_leaky_relu=True as Step 5's NN subprocess does) on CPU, synthetic arrays only.
Usage: CUDA_VISIBLE_DEVICES='' python measure_direct.py <repo> <out.json>"""
import json
import logging
import math
import os
import sys

import numpy as np

REPO = sys.argv[1]
sys.path.insert(0, REPO)
os.chdir(os.path.dirname(os.path.abspath(sys.argv[2])))   # [s475a] CatBoost writes catboost_info here
import meta_prediction_optimizer_anti_overfit as mpo   # noqa: E402
import train_single_trial as tst   # noqa: E402

FIVE = ["temporal_stability_std", "temporal_stability_trend", "pred_std", "residual_std", "actual_std"]
OTHER = [f"f{i}" for i in range(7)]
NAMES = sorted(FIVE + OTHER)          # Step 5 orders features lexicographically
N = 200                               # rows: small enough for a CPU fit in seconds; 160/40 train/val as Step 5 splits


def data():
    r = np.random.RandomState(11)
    X = r.rand(N, len(NAMES)).astype(np.float32)
    y = (0.6 * X[:, NAMES.index("f0")] + 0.3 * X[:, NAMES.index("pred_std")] + 0.1 * r.rand(N)).astype(np.float32)
    return X, y


NAN_ROWS = np.arange(0, N, 10)        # 10% of the rows


def cases():
    yield "finite", []
    for c in FIVE:
        yield f"{c}:some_rows", [(c, NAN_ROWS)]
    yield "all_five:same_rows", [(c, NAN_ROWS) for c in FIVE]
    for c in FIVE:      # by construction (one window / one-draw history) the condition is per run: every row
        yield f"{c}:every_row", [(c, np.arange(N))]
    yield "all_five:every_row", [(c, np.arange(N)) for c in FIVE]


def fin(a):
    a = np.asarray(a, dtype=np.float64)
    return bool(np.isfinite(a).all())


def main():
    logging.basicConfig(level=logging.WARNING)
    trainer = mpo.MultiModelTrainer(device="cpu", logger=logging.getLogger("m"))
    out = {}
    base_preds = {}
    for name, nans in cases():
        X, y = data()
        for c, rows in nans:
            X[rows, NAMES.index(c)] = np.nan
        Xtr, ytr, Xvl, yvl = X[:160], y[:160], X[160:], y[160:]
        row = {}
        for fam in ("xgboost", "lightgbm", "catboost"):
            rec = {}
            try:
                res = getattr(trainer, f"_train_{fam}")(Xtr, ytr, Xvl, yvl, {})
                m = res["model"]
                pv = m.predict(Xvl)
                pt = m.predict(Xtr)
                rec.update(finished=True, exception=None, r2=res["metrics"]["r2"],
                           train_mse=res["metrics"]["train_mse"], val_mse=res["metrics"]["val_mse"],
                           loss_finite=fin([res["metrics"]["train_mse"], res["metrics"]["val_mse"]]),
                           preds_finite=fin(pv) and fin(pt), r2_finite=fin([res["metrics"]["r2"]]),
                           pred_unique_val=int(len(np.unique(np.round(pv, 7)))),
                           pred_std_val=float(np.std(pv)))
            except Exception as e:   # recorded, not swallowed
                rec.update(finished=False, exception=f"{type(e).__name__}: {e}"[:300])
            row[fam] = rec
        for nf_key, nf_val in (("neural_net_off", None), ("neural_net_on", "train_mean")):
            rec = {}
            try:
                import torch
                torch.manual_seed(0)
                res = tst.train_neural_net(Xtr, ytr, Xvl, yvl, {"epochs": 60}, save_path=None,
                                           normalize_features=True, use_leaky_relu=True, batch_mode="auto",
                                           scale_guard="legacy_zero_std", nan_fill=nf_val)   # Step 5's arithmetic
                pv = np.asarray(res["val_preds_original_scale"])
                pt = np.asarray(res["train_preds_original_scale"])
                rec.update(finished=True, exception=None, r2=res["r2"], train_mse=res["train_mse"],
                           val_mse=res["val_mse"], best_iteration=res["best_iteration"],
                           loss_finite=fin([res["train_mse"], res["val_mse"]]), preds_finite=fin(pv) and fin(pt),
                           r2_finite=fin([res["r2"]]), n_nan_val_preds=int(np.isnan(pv).sum()),
                           pred_unique_val=int(len(np.unique(np.round(pv[np.isfinite(pv)], 7)))),
                           pred_std_val=float(np.nanstd(pv)) if np.isfinite(pv).any() else None,
                           nan_fill_record=res.get("nan_fill_record"))
            except Exception as e:
                rec.update(finished=False, exception=f"{type(e).__name__}: {e}"[:300])
            row[nf_key] = rec
        out[name] = row
        print(name, {f: (r.get("finished"), r.get("loss_finite"), r.get("preds_finite"),
                         None if r.get("r2") is None else round(float(r["r2"]), 4), r.get("pred_unique_val"))
                     for f, r in row.items()}, flush=True)
    with open(sys.argv[2], "w") as f:
        json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
