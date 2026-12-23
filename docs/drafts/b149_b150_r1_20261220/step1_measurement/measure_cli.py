#!/usr/bin/env python3
"""[s470a Step 1] Real Step 5 CLI (single-model per family, and --compare-models) on a synthetic scored file with
the five Step 3 columns finite or NaN; ijson hidden (the plain-json path; the ijson path dies on a NaN token, row
B150) and, for the record, ijson present. CPU only (CUDA_VISIBLE_DEVICES=''), --trials 1, scratch folders only.
Usage: python measure_cli.py <repo> <work dir>"""
import concurrent.futures as cf
import hashlib
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

REPO, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
FIVE = ["temporal_stability_std", "temporal_stability_trend", "pred_std", "residual_std", "actual_std"]
N = 200


def scored(case):
    r = random.Random(5)
    rows = []
    for i in range(N):
        f = {f"f{j}": r.random() for j in range(7)}
        f.update({c: r.random() for c in FIVE})
        f["holdout_quality"] = 0.6 * f["f0"] + 0.3 * f["pred_std"] + 0.1 * r.random()
        if case == "pred_std_some_rows" and i % 10 == 0:
            f["pred_std"] = float("nan")
        if case == "all_five_every_row":
            for c in FIVE:
                f[c] = float("nan")
        rows.append({"seed": i, "features": f, "score": r.random()})
    return json.dumps(rows)    # allow_nan default, as Step 3 writes (bare NaN token)


def env(no_ijson, d):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("S88_", "TFM_"))}
    path = [str(WORK.parent / "cpu_site"), str(REPO)]   # sitecustomize: CatBoost task_type CPU (no CUDA here)
    if no_ijson:
        stub = d / "_no_ijson"
        stub.mkdir(exist_ok=True)
        (stub / "ijson.py").write_text("raise ImportError('ijson hidden')\n")
        path.insert(0, str(stub))
    e.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(path), PYTHONDONTWRITEBYTECODE="1",
             OMP_NUM_THREADS="2")
    return e


def run(job):
    case, mode, no_ijson = job
    d = WORK / f"{case}__{mode}__{'noijson' if no_ijson else 'ijson'}"
    subprocess.run(["rm", "-rf", str(d)], check=True)
    d.mkdir(parents=True)
    (d / "survivors_with_scores.json").write_text(scored(case))
    (d / "train_history.json").write_text(json.dumps(list(range(30))))
    (d / "holdout_history.json").write_text("[0, 1, 2]")
    os.symlink(REPO / "train_single_trial.py", d / "train_single_trial.py")   # Step 5 calls it by cwd-relative path
    args = ["--compare-models"] if mode == "compare" else ["--model-type", mode, "--device", "cpu"]
    p = subprocess.run([sys.executable, "-B", str(REPO / "meta_prediction_optimizer_anti_overfit.py"),
                        "--survivors", "survivors_with_scores.json", "--lottery-data", "train_history.json",
                        "--trials", "1", "--output-dir", "models/reinforcement", *args],
                       cwd=str(d), env=env(no_ijson, d), capture_output=True, text=True, timeout=1500)
    (d / "stdout.log").write_text(p.stdout)
    (d / "stderr.log").write_text(p.stderr)
    rin = d / "models" / "reinforcement"
    meta = rin / "best_model.meta.json"
    rec = {"rc": p.returncode, "files": sorted(x.name for x in rin.iterdir()) if rin.exists() else []}
    if meta.exists():
        m = json.loads(meta.read_text(), parse_constant=lambda s: f"<{s}>")
        vm = m.get("validation_metrics") or m.get("metrics") or {}
        rec["meta_model_type"] = m.get("model_type")
        rec["meta_keys"] = sorted(m.keys())
        rec["meta_metrics"] = vm
        rec["meta_has_nan_token"] = "NaN" in meta.read_text()
    err = [l for l in (p.stdout + p.stderr).splitlines()
           if any(t in l for t in ("ERROR", "Traceback", "Error:", "[B136]", "[B94", "FAIL", "nan", "NaN"))]
    rec["notable"] = err[-12:]
    return job, rec


if __name__ == "__main__":
    jobs = [(c, m, True) for c in ("finite", "pred_std_some_rows", "all_five_every_row")
            for m in ("neural_net", "catboost", "xgboost", "lightgbm", "compare")]
    jobs += [(c, "catboost", False) for c in ("finite", "pred_std_some_rows")]
    out = {}
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for job, rec in ex.map(run, jobs):
            out["__".join(map(str, job))] = rec
            print(job, rec["rc"], rec.get("meta_model_type"), rec.get("meta_metrics"), flush=True)
    (WORK / "cli.json").write_text(json.dumps(out, indent=1, default=str))
