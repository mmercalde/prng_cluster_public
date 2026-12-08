#!/usr/bin/env python3
"""compare_step5.py - task s143a, 2026-12-08. Prints the four Step 5 families side by side:
pre-R-22 (run06r2c, archive S88_20261207_015929) vs the rerun on main 6b7f2c3.
Read-only. Prints values and numeric differences only; no verdicts.

usage: compare_step5.py --pre <compare_models/S88_... dir> --post <compare_models/S88_... dir>
                        [--pre-summary <compare_models_summary_*.json>] [--post-summary <...json>]
"""
import argparse
import hashlib
import json
import os
import sys

FAMILIES = ["neural_net", "lightgbm", "xgboost", "catboost"]

# (label, path into best_model.meta.json)
ROWS = [
    ("test r2 (training_metrics.r2)", ("training_metrics", "r2")),
    ("train_mae", ("training_metrics", "train_mae")),
    ("val_mae", ("training_metrics", "val_mae")),
    ("optuna best_value", ("optuna", "best_value")),
    ("optuna best_trial_number", ("optuna", "best_trial_number")),
    ("optuna study_name", ("optuna", "study_name")),
    ("duration_seconds", ("training_info", "duration_seconds")),
    ("hyperparameters", ("hyperparameters",)),
    ("final_fit_settings.match", ("final_fit_settings", "match")),
    ("final_fit_settings.mismatched_keys", ("final_fit_settings", "mismatched_keys")),
    ("final_fit_settings.chosen", ("final_fit_settings", "chosen")),
    ("final_fit_settings.built_with", ("final_fit_settings", "built_with")),
    ("step5_split.seed", ("step5_split", "seed")),
    ("step5_split.n_test", ("step5_split", "n_test")),
    ("step5_split.permutation_sha256", ("step5_split", "permutation_sha256")),
    ("optuna_study_reuse.reused", ("optuna_study_reuse", "reused")),
    ("step5_study_marker", ("step5_study_marker",)),
    ("input survivors sha256", ("data_context", "training_input", "file_sha256")),
    ("input train_history sha256", ("data_context", "lottery_data", "file_sha256")),
    ("input holdout sha256", ("data_context", "holdout_data", "file_sha256")),
    ("survivor_count", ("data_context", "survivor_source", "survivor_count")),
    ("feature_schema_hash", ("feature_schema", "feature_schema_hash")),
]
NUMERIC = {"test r2 (training_metrics.r2)", "train_mae", "val_mae", "optuna best_value", "duration_seconds"}
ABSENT = "(absent)"


def get(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return ABSENT
        d = d[k]
    return d


def fmt(v, width=44):
    s = v if isinstance(v, str) else json.dumps(v, sort_keys=True)
    return s if len(s) <= width else s[: width - 3] + "..."


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_meta(root, fam):
    p = os.path.join(root, fam, "best_model.meta.json")
    if not os.path.isfile(p):
        return None, p
    with open(p) as f:
        m = json.load(f)
    if m.get("model_type") != fam:
        print(f"NOTE {p}: model_type={m.get('model_type')!r}, expected {fam!r}")
    return m, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--pre-summary")
    ap.add_argument("--post-summary")
    a = ap.parse_args()

    print(f"PRE  = {a.pre}")
    print(f"POST = {a.post}")
    for fam in FAMILIES:
        pre, pp = load_meta(a.pre, fam)
        post, qp = load_meta(a.post, fam)
        print("\n" + "=" * 112)
        print(f"{fam}")
        print(f"  pre  sidecar {pp} sha256={sha(pp) if pre else ABSENT}")
        print(f"  post sidecar {qp} sha256={sha(qp) if post else ABSENT}")
        print(f"  {'field':<38} {'pre-R-22':<44} {'rerun':<44}")
        for label, path in ROWS:
            v0 = get(pre, path) if pre else ABSENT
            v1 = get(post, path) if post else ABSENT
            line = f"  {label:<38} {fmt(v0):<44} {fmt(v1):<44}"
            if label in NUMERIC and isinstance(v0, (int, float)) and isinstance(v1, (int, float)):
                line += f" diff(rerun-pre)={v1 - v0:+.6g}"
            print(line)

    for tag, p in (("pre", a.pre_summary), ("post", a.post_summary)):
        if not p:
            continue
        print("\n" + "-" * 112)
        if not os.path.isfile(p):
            print(f"{tag} summary {p}: {ABSENT}")
            continue
        with open(p) as f:
            s = json.load(f)
        print(f"{tag} summary {p} sha256={sha(p)}")
        print(f"  winner_best_effort: {json.dumps(s.get('winner_best_effort'))}")
        for fam in FAMILIES:
            m = (s.get("models") or {}).get(fam, {})
            print(f"  {fam:<12} score_best_effort={m.get('score_best_effort', ABSENT)} returncode={m.get('returncode', ABSENT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
