#!/usr/bin/env python3
"""[s475a round 2] Real Step 5 CLI on synthetic scored files (s470a's measure_cli.py, extended).
Changes against s470a: every case of the direct table (each of the five Step 3 columns NaN in 10% of rows, all five in
the same rows, all five in every row), --nn-nan-fill on/off, ijson present and hidden, --trials 1 and 2, a NaN effective
target, two repos side by side (BASE+round 1 and NEW) for the byte comparison, and a per-run summary of the sidecar's
nn_nan_fill and step5_nonfinite_features blocks, the NN checkpoint keys and its state_dict sha256.
CPU only (CUDA_VISIBLE_DEVICES=''), scratch folders only; the harness sitecustomize (cpu_site/) seeds torch in
train_single_trial.py processes and runs CatBoost on CPU.
Usage: python measure_r2.py <out.json> <work dir> <plan> <repo>[ <repo2>]   plan = main | bytes | paths | target"""
import concurrent.futures as cf
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

OUT, WORK, PLAN = Path(sys.argv[1]), Path(sys.argv[2]).resolve(), sys.argv[3]
REPOS = [Path(p).resolve() for p in sys.argv[4:]]
SITE = Path(os.environ.get("MEAS_SITE") or Path(__file__).resolve().parent.parent / "cpu_site")   # [s481a] MEAS_SITE: the folder holding cpu_site_sitecustomize.py as sitecustomize.py
FIVE = ["temporal_stability_std", "temporal_stability_trend", "pred_std", "residual_std", "actual_std"]
N = 200
PY = os.path.expanduser("~/venvs/torch/bin/python3")


def scored(case):
    r = random.Random(5)
    rows = []
    for i in range(N):
        f = {f"f{j}": r.random() for j in range(7)}
        f.update({c: r.random() for c in FIVE})
        f["holdout_quality"] = 0.6 * f["f0"] + 0.3 * f["pred_std"] + 0.1 * r.random()
        if case.endswith(":some_rows") and i % 10 == 0:
            cols = FIVE if case.startswith("all_five") else [case.split(":")[0]]
            for c in cols:
                f[c] = float("nan")
        if case.endswith(":every_row"):
            cols = FIVE if case.startswith("all_five") else [case.split(":")[0]]
            for c in cols:
                f[c] = float("nan")
        if case == "pred_std:inf_some_rows" and i % 10 == 0:
            f["pred_std"] = float("inf")
        if case == "target_nan" and i in (17, 123):
            f["holdout_quality"] = float("nan")
        rows.append({"seed": i, "features": f, "score": r.random()})
    return json.dumps(rows)    # allow_nan default, as Step 3 writes (bare NaN token)


def env(no_ijson, d):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("S88_", "TFM_"))}
    path = [str(SITE)]
    if no_ijson:
        stub = d / "_no_ijson"
        stub.mkdir(exist_ok=True)
        (stub / "ijson.py").write_text("raise ImportError('ijson hidden')\n")
        path.insert(0, str(stub))
    e.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(path), PYTHONDONTWRITEBYTECODE="1",
             OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return e


def sha(b):
    return hashlib.sha256(b).hexdigest()


def ckpt_summary(p):
    import torch
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", {})
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().numpy().tobytes())
    import numpy as np
    return {"keys": sorted(ck.keys()), "state_dict_sha256": h.hexdigest(),
            "scaler_sha256": sha(np.asarray(ck.get("scaler_mean")).tobytes() + np.asarray(ck.get("scaler_scale")).tobytes())
            if ck.get("scaler_mean") is not None else None,
            "scaler_finite": bool(np.isfinite(np.asarray(ck.get("scaler_mean"), dtype=np.float64)).all()
                                  and np.isfinite(np.asarray(ck.get("scaler_scale"), dtype=np.float64)).all())
            if ck.get("scaler_mean") is not None else None,
            "nan_fill": ck.get("nan_fill"), "nan_fill_zero_columns": ck.get("nan_fill_zero_columns"),
            "y_mean": ck.get("y_mean"), "y_std": ck.get("y_std")}


def run(job):
    repo, case, mode, setting, no_ijson, trials = job
    tag = f"{repo.name}__{case.replace(':', '-')}__{mode}__{setting}__{'noijson' if no_ijson else 'ijson'}__t{trials}"
    d = WORK / tag
    subprocess.run(["rm", "-rf", str(d)], check=True)
    d.mkdir(parents=True)
    (d / "survivors_with_scores.json").write_text(scored(case))
    (d / "train_history.json").write_text(json.dumps(list(range(30))))
    (d / "holdout_history.json").write_text("[0, 1, 2]")
    os.symlink(repo / "train_single_trial.py", d / "train_single_trial.py")   # Step 5 calls it cwd-relative
    os.symlink(repo / "utils", d / "utils")                                     # and train_single_trial imports utils
    args = ["--compare-models"] if mode == "compare" else ["--model-type", mode, "--device", "cpu"]
    if setting in ("on", "off"):
        args += ["--nn-nan-fill", setting]
    p = subprocess.run([PY, "-B", str(repo / "meta_prediction_optimizer_anti_overfit.py"),
                        "--survivors", "survivors_with_scores.json", "--lottery-data", "train_history.json",
                        "--trials", str(trials), "--k-folds", "3", "--output-dir", str(d / "models" / "reinforcement"), *args],   # absolute: Optuna folds run with cwd = repo
                       cwd=str(d), env=env(no_ijson, d), capture_output=True, text=True, timeout=2400)
    (d / "stdout.log").write_text(p.stdout)
    (d / "stderr.log").write_text(p.stderr)
    rin = d / "models" / "reinforcement"
    meta = rin / "best_model.meta.json"
    rec = {"rc": p.returncode, "files": sorted(x.name for x in rin.iterdir()) if rin.exists() else []}
    if meta.exists():
        txt = meta.read_text()
        toks = []
        m = json.loads(txt, parse_constant=lambda s: toks.append(s) or f"<{s}>")
        rec["meta_model_type"] = m.get("model_type")
        rec["meta_keys"] = sorted(m.keys())
        vm = m.get("training_metrics") or {}
        rec["r2"] = vm.get("r2_score", vm.get("r2")) if isinstance(vm, dict) else None
        rec["meta_nonfinite_tokens"] = len(toks)
        rec["nn_nan_fill"] = m.get("nn_nan_fill")
        rec["step5_nonfinite_features"] = m.get("step5_nonfinite_features")
        rec["meta_sha256"] = sha(meta.read_bytes())
    for ck in (rin / "best_model.pth", ):
        if ck.exists():
            try:
                rec["ckpt"] = ckpt_summary(ck)
            except Exception as e:
                rec["ckpt"] = f"{type(e).__name__}: {e}"
    for name in ("best_model.cbm", "best_model.json", "best_model.txt"):
        if (rin / name).exists():
            rec[f"sha_{name}"] = sha((rin / name).read_bytes())
    lines = (p.stdout + p.stderr).splitlines()
    rec["notable"] = [l for l in lines if any(t in l for t in ("ERROR", "Traceback", "Error:", "[B136]", "[B94",
                                                               "[B150]", "Trial failed", "winner"))][-14:]
    return job, tag, rec


def plan():
    R = REPOS
    cases = ["finite"] + [f"{c}:some_rows" for c in FIVE] + ["all_five:some_rows", "all_five:every_row"]
    if PLAN == "main":      # NEW only: every case, four families single, compare, on and off, ijson hidden
        for c in cases:
            for s in ("on", "off"):
                for m in ("neural_net", "catboost", "xgboost", "lightgbm", "compare"):
                    yield (R[0], c, m, s, True, 1)
                yield (R[0], c, "neural_net", s, True, 2)
        for c in ("pred_std:inf_some_rows", "pred_std:every_row"):
            for s in ("on", "off"):
                yield (R[0], c, "neural_net", s, True, 1)
                yield (R[0], c, "neural_net", s, True, 2)
    elif PLAN == "bytes":   # finite file: BASE+round 1 (no flag) against NEW on and off
        for m, t in (("neural_net", 1), ("neural_net", 2), ("catboost", 1), ("xgboost", 1), ("lightgbm", 1),
                     ("compare", 1)):
            yield (R[0], "finite", m, "none", True, t)
            for s in ("on", "off"):
                yield (R[1], "finite", m, s, True, t)
    elif PLAN == "paths":   # NEW: ijson present against hidden, same verdict and record
        for c in ("finite", "pred_std:some_rows", "all_five:every_row"):
            for m in ("neural_net", "catboost"):
                for ij in (False, True):
                    yield (R[0], c, m, "on", ij, 1)
        for ij in (False, True):   # round 1's base on the same file: the ijson traceback
            yield (R[1], "pred_std:some_rows", "catboost", "none", ij, 1)
    elif PLAN == "target":  # a NaN effective target: refused, exit 1, location named; both paths; BASE+r1 too
        for repo, s in ((R[0], "on"), (R[0], "off"), (R[1], "none")):
            for ij in (False, True):
                yield (repo, "target_nan", "neural_net", s, ij, 1)


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    jobs = list(plan())
    out = {}
    with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("LANES", "12"))) as ex:
        for job, tag, rec in ex.map(run, jobs):
            out[tag] = rec
            print(tag, rec["rc"], rec.get("meta_model_type"), rec.get("r2"),
                  (rec.get("ckpt") or {}).get("nan_fill") if isinstance(rec.get("ckpt"), dict) else rec.get("ckpt"),
                  flush=True)
    OUT.write_text(json.dumps(out, indent=1, default=str))
