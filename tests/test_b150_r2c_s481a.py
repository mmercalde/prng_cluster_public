"""[B149/B150 round 2 continued, s481a] gates for
- Beta's four conditions on the B150 NN NaN fill (2026-12-20 12:30 PM block, item 2), as built:
  b1 no leakage (holdout and validation values move neither the fill values nor the mean and std; a train row does),
  b2 the same at prediction (a saved model round-trips a row with NaN through Step 6's loader),
  b3 no hidden defect (the named warning B150_NN_FILL_ABOVE_FRACTION, the registered fraction),
  b4 missingness kept visible (the setting stays registered and switchable; no indicator columns, width unchanged);
- the owner's B149 ruling on s472a F3 (2026-12-20 1:05 PM block): a non-regular survivors file is refused before any
  read (F2 and the a1-a8 gates live in tests/test_b149_attack_s472a.py).
CPU only, synthetic files under pytest's tmp_path. Nothing here measures hit rate.
B150_ROOT=<dir> runs every gate against another tree (a mutant farm).
"""
import ast
import importlib.util
import json
import logging
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ["B150_ROOT"]).resolve() if os.environ.get("B150_ROOT") else REPO
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

FIVE = ["temporal_stability_std", "temporal_stability_trend", "pred_std", "residual_std", "actual_std"]
WARNING = "B150_NN_FILL_ABOVE_FRACTION"


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


NF = _load("utils/nn_nan_fill.py", "s481a_nf_under_test")
sys.modules["utils.nn_nan_fill"] = NF
MPO = _load("meta_prediction_optimizer_anti_overfit.py", "s481a_mpo_under_test")


def _rows(n=200, seed=5):
    r = random.Random(seed)
    out = []
    for i in range(n):
        f = {f"f{j}": r.random() for j in range(3)}
        f.update({c: r.random() for c in FIVE})
        f["holdout_quality"] = 0.6 * f["f0"] + 0.3 * f["pred_std"] + 0.1 * r.random()
        out.append({"seed": i, "features": f, "score": r.random()})
    return out


SITE = """import sys as _s
if _s.argv and _s.argv[0].endswith("train_single_trial.py"):
    import torch as _t
    _t.manual_seed(0)
    _t.set_num_threads(1)
"""


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("S88_", "TFM_"))}
    site = tmp_path / "_site"
    site.mkdir(exist_ok=True)
    (site / "sitecustomize.py").write_text(SITE)
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join([str(site), str(ROOT)]),
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def _step5(d, tmp_path, rows, *args, survivors=None):
    d.mkdir(parents=True, exist_ok=True)
    if rows is not None:
        (d / "survivors_with_scores.json").write_text(json.dumps(rows))
    (d / "train_history.json").write_text(json.dumps(list(range(30))))
    (d / "holdout_history.json").write_text("[0, 1, 2]")
    if not (d / "train_single_trial.py").exists():
        os.symlink(ROOT / "train_single_trial.py", d / "train_single_trial.py")
    return subprocess.run([sys.executable, "-B", str(ROOT / "meta_prediction_optimizer_anti_overfit.py"),
                           "--survivors", survivors or "survivors_with_scores.json", "--lottery-data",
                           "train_history.json", "--output-dir", str(d / "models" / "reinforcement"),
                           "--k-folds", "3", *args],
                          cwd=str(d), env=_env(tmp_path), capture_output=True, text=True, timeout=1200)


NN1 = ["--model-type", "neural_net", "--device", "cpu", "--trials", "1"]


def _out(d):
    import torch
    rin = d / "models" / "reinforcement"
    return (json.loads((rin / "best_model.meta.json").read_text()),
            torch.load(str(rin / "best_model.pth"), map_location="cpu", weights_only=False))


def _single_shot_split(meta, n):
    """the rows each split holds in a single-model run (_create_splits, then run()'s 80/20 tail split)"""
    sp = meta["step5_split"]
    idx = np.random.RandomState(sp["seed"]).permutation(n)
    test, tv = idx[:sp["n_test"]], idx[sp["n_test"]:]
    n_val = int(len(tv) * 0.2)
    return set(tv[:-n_val].tolist()), set(tv[-n_val:].tolist()), set(test.tolist())


# ------------------------------------------------------------------ b1: no leakage
def test_b1_holdout_and_validation_values_move_neither_statistics_nor_fill(tmp_path):
    rows = _rows()
    for i in range(0, 200, 7):
        rows[i]["features"]["pred_std"] = float("nan")
    p = _step5(tmp_path / "a", tmp_path, rows, *NN1)
    assert p.returncode == 0, p.stderr[-3000:]
    ma, ca = _out(tmp_path / "a")
    train, val, test = _single_shot_split(ma, len(rows))
    assert ma["nn_nan_fill"]["final_fit"]["rows_train"] == len(train)
    assert len(train) and len(val) and len(test) and not (train & val) and not (train & test)
    # change every validation and holdout row's features (NaN -> finite, finite -> NaN, far values); target unchanged
    rows_b = json.loads(json.dumps(rows))
    for i in sorted(val | test):
        f = rows_b[i]["features"]
        f["pred_std"] = 1e6 if math.isnan(rows[i]["features"]["pred_std"]) else float("nan")
        f["f0"] = -1e6
        f["actual_std"] = float("nan")
    p = _step5(tmp_path / "b", tmp_path, rows_b, *NN1)
    assert p.returncode == 0, p.stderr[-3000:]
    mb, cb = _out(tmp_path / "b")
    for k in ("scaler_mean", "scaler_scale"):
        assert ca[k].tobytes() == cb[k].tobytes(), k
    assert ca["nan_fill_zero_columns"] == cb["nan_fill_zero_columns"]
    ta = {c: (v["train_nan"], v["train_inf"]) for c, v in ma["nn_nan_fill"]["final_fit"]["columns"].items()}
    tb = {c: (v["train_nan"], v["train_inf"]) for c, v in mb["nn_nan_fill"]["final_fit"]["columns"].items()
          if v["train_nan"] or v["train_inf"]}
    assert ta == tb
    # the validation rows WERE changed and filled (so the gate is not vacuous)
    assert mb["nn_nan_fill"]["final_fit"]["columns"]["actual_std"]["val_nan"] == len(val)
    # positive control: one train row's value moves the statistics
    rows_c = json.loads(json.dumps(rows))
    t0 = min(i for i in train if not math.isnan(rows[i]["features"]["pred_std"]))
    rows_c[t0]["features"]["pred_std"] = 50.0
    p = _step5(tmp_path / "c", tmp_path, rows_c, *NN1)
    assert p.returncode == 0, p.stderr[-3000:]
    _, cc = _out(tmp_path / "c")
    j = ma["feature_schema"]["feature_names"].index("pred_std")
    assert cc["scaler_mean"][j] != ca["scaler_mean"][j]
    others = [k for k in range(len(ca["scaler_mean"])) if k != j]
    assert cc["scaler_mean"][others].tobytes() == ca["scaler_mean"][others].tobytes()


# ------------------------------------------------------------------ b2: same at prediction
def test_b2_saved_model_round_trips_a_nan_row_through_step6s_loader(tmp_path):
    rows = _rows()
    for i in range(0, 200, 9):
        rows[i]["features"]["residual_std"] = float("nan")
    d = tmp_path / "fit"
    p = _step5(d, tmp_path, rows, *NN1)
    assert p.returncode == 0, p.stderr[-3000:]
    meta, ck = _out(d)
    assert ck["nan_fill"] == "train_mean"
    IB = _load("models/inference_bundle.py", "s481a_ib_under_test")
    b = IB.load_inference_bundle(str(d / "models" / "reinforcement"), logger=logging.getLogger("s481a"))
    assert b.nan_fill == "train_mean" and b.nan_fill_zero_columns == list(ck["nan_fill_zero_columns"])
    names = b.feature_names
    j = names.index("residual_std")
    probe = _rows(n=6, seed=99)
    nan_rows = [dict(r["features"]) for r in probe]
    for r in nan_rows:
        r["residual_std"] = float("nan")
    mean_rows = [dict(r["features"]) for r in probe]
    for r in mean_rows:
        r["residual_std"] = float(ck["scaler_mean"][j])     # the raw train mean: 0 after scaling
    Xn, Xm = b.matrix(nan_rows), b.matrix(mean_rows)
    # Step 6's transform is the training transform with the saved statistics, cell for cell
    want, _ = NF.transform(Xn, ck["scaler_mean"], ck["scaler_scale"], ck["nan_fill_zero_columns"])
    assert np.array_equal(b.transform(Xn), want)
    sn, sm = b.predict(Xn), b.predict(Xm)
    assert np.isfinite(sn).all() and np.array_equal(sn, sm)
    # the input matrix is not written into
    assert np.isnan(Xn[:, j]).all()


# ------------------------------------------------------------------ b3: no hidden defect
def test_b3_warning_rule_unit():
    rec = {"rows_train": 10, "rows_val": 4, "columns": {
        "a": {"train_nan": 6, "train_inf": 0, "val_nan": 0, "val_inf": 0},          # 0.6 train > 0.5
        "b": {"train_nan": 5, "train_inf": 0, "val_nan": 2, "val_inf": 0},          # 0.5 / 0.5: not above
        "c": {"train_nan": 0, "train_inf": 0, "val_nan": 2, "val_inf": 1},          # 0.75 val > 0.5
        "d": {"train_nan": 10, "train_inf": 0, "val_nan": 0, "val_inf": 0, "train_all_nonfinite": True,
              "val_finite_zeroed": 4}}}
    w, n = MPO._b150_fill_warnings([("final_fit", rec)], 0.5)
    assert n == 3 and [e["column"] for e in w] == ["a", "c", "d"]
    assert all(e["warning"] == WARNING and e["fold"] == "final_fit" and e["threshold"] == 0.5 for e in w)
    assert w[0]["train_fraction"] == 0.6 and w[1]["val_fraction"] == 0.75 and w[2]["train_fraction"] == 1.0
    assert MPO._b150_fill_warnings([("final_fit", rec)], 1.0) == ([], 0)
    assert MPO._b150_fill_warnings([("final_fit", rec)], 0.0)[1] == 4
    many = {"rows_train": 1, "rows_val": 1,
            "columns": {f"x{k}": {"train_nan": 1, "train_inf": 0, "val_nan": 0, "val_inf": 0} for k in range(30)}}
    w, n = MPO._b150_fill_warnings([("f", many)], 0.5)
    assert n == 30 and len(w) == 30   # [B150 s512a, Beta R1 Q4] the record is complete (was cut at 20)


def test_b3_warning_named_in_the_sidecar_and_log_and_the_fraction_is_a_setting(tmp_path):
    rows = _rows()
    for i in range(200):
        if i % 5 != 0:                      # 80 % of the rows
            rows[i]["features"]["temporal_stability_std"] = float("nan")
        if i % 10 == 0:                     # 10 % of the rows
            rows[i]["features"]["pred_std"] = float("nan")
    d = tmp_path / "default"
    p = _step5(d, tmp_path, rows, *NN1)
    assert p.returncode == 0, p.stderr[-3000:]
    f = _out(d)[0]["nn_nan_fill"]
    assert f["warn_fraction"] == 0.5 and f["warnings_total"] == 1 == len(f["warnings"])
    w = f["warnings"][0]
    assert w["warning"] == WARNING and w["column"] == "temporal_stability_std" and w["fold"] == "final_fit"
    assert w["train_fraction"] > 0.5
    assert WARNING in p.stderr and "temporal_stability_std" in p.stderr
    d2 = tmp_path / "high"
    p = _step5(d2, tmp_path, rows, *NN1, "--nn-nan-fill-warn-fraction", "0.95")
    assert p.returncode == 0, p.stderr[-3000:]
    f2 = _out(d2)[0]["nn_nan_fill"]
    assert f2["warn_fraction"] == 0.95 and f2["warnings"] == [] and f2["warnings_total"] == 0
    assert WARNING not in p.stderr
    d3 = tmp_path / "low"
    p = _step5(d3, tmp_path, rows, *NN1, "--nn-nan-fill-warn-fraction", "0.05")
    assert p.returncode == 0, p.stderr[-3000:]
    assert {w["column"] for w in _out(d3)[0]["nn_nan_fill"]["warnings"]} == {"temporal_stability_std", "pred_std"}


@pytest.mark.parametrize("bad", ["1.5", "-0.1", "nan", "x"])
def test_b3_fraction_out_of_range_is_refused_by_argparse(tmp_path, bad):
    p = _step5(tmp_path / "r", tmp_path, _rows(n=20), *NN1, "--nn-nan-fill-warn-fraction", bad)
    assert p.returncode == 2 and "--nn-nan-fill-warn-fraction" in p.stderr, p.stderr[-2000:]


def _spec(src, name):
    reg = ast.parse(src)
    specs = [n for n in ast.walk(reg) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "ParameterSpec"
             and any(k.arg == "name" and ast.literal_eval(k.value) == name for k in n.keywords)]
    assert len(specs) == 1, name
    return {k.arg: (ast.literal_eval(k.value) if k.arg != "param_type" else ast.unparse(k.value))
            for k in specs[0].keywords if k.arg in ("cli_flag", "choices", "default", "param_type", "min_value",
                                                     "max_value")}


def test_b3_b4_registered_equal_to_argparse():
    src = (ROOT / "agents/registry/parameter_registry.py").read_text()
    assert _spec(src, "nn_nan_fill_warn_fraction") == {
        "cli_flag": "--nn-nan-fill-warn-fraction", "param_type": "ParamType.FLOAT", "min_value": 0.0,
        "max_value": 1.0, "default": MPO.B150_FILL_WARN_FRACTION_DEFAULT}
    assert MPO.B150_FILL_WARN_FRACTION_DEFAULT == 0.5
    # b4: the fill itself stays registered and switchable off
    assert _spec(src, "nn_nan_fill") == {"cli_flag": "--nn-nan-fill", "param_type": "ParamType.CHOICE",
                                         "choices": ["on", "off"], "default": "on"}
    i = src.index('"meta_prediction_optimizer_anti_overfit.py": ScriptParameterRegistry(')
    j = src.index('"prediction_generator.py": ScriptParameterRegistry(')
    assert i < src.index("name='nn_nan_fill_warn_fraction'") < j
    wat = (ROOT / "agents/watcher_applied_types.py").read_text()
    assert '"nn_nan_fill_warn_fraction": _f(0.0, 1.0)' in wat and '"nn_nan_fill": _e("on", "off")' in wat
    # the registry's own check accepts the default and refuses out of range
    sys.path.insert(0, str(ROOT))
    from agents.registry.parameter_registry import PARAMETER_REGISTRIES
    reg = PARAMETER_REGISTRIES["meta_prediction_optimizer_anti_overfit.py"]
    spec = next(p for p in reg.parameters if p.name == "nn_nan_fill_warn_fraction")
    assert spec.validate_value(0.5)[0] and not spec.validate_value(1.5)[0]


def test_b3_compare_child_gets_the_fraction_only_when_not_default(tmp_path, monkeypatch):
    seen = []

    class _Stop(Exception):
        pass

    def fake_run(cmd, *a, **k):
        seen.append(list(cmd))
        raise _Stop()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "run", fake_run)
    for wf in (MPO.B150_FILL_WARN_FRACTION_DEFAULT, 0.25):
        seen.clear()
        args = {"survivors": "s.json", "lottery_data": "l.json", "trials": 1, "k_folds": 3, "output_dir": "out",
                "nn_nan_fill": "on", "nn_nan_fill_warn_fraction": wf}
        with pytest.raises(_Stop):
            MPO._s88_run_compare_models(args)
        nn = [c for c in seen if "neural_net" in c]
        assert nn, seen
        if wf == MPO.B150_FILL_WARN_FRACTION_DEFAULT:
            assert "--nn-nan-fill-warn-fraction" not in nn[0]
        else:
            k = nn[0].index("--nn-nan-fill-warn-fraction")
            assert float(nn[0][k + 1]) == 0.25


# ------------------------------------------------------------------ b4: missingness kept visible, width unchanged
def test_b4_off_switches_the_fill_away_and_on_adds_no_input_column(tmp_path):
    rows = _rows()
    for i in range(0, 200, 10):
        rows[i]["features"]["pred_std"] = float("nan")
    d = tmp_path / "on"
    p = _step5(d, tmp_path, rows, *NN1)
    assert p.returncode == 0, p.stderr[-3000:]
    m, ck = _out(d)
    width = len(ck["scaler_mean"])
    assert width == m["feature_schema"]["feature_count"] == len(m["feature_schema"]["feature_names"])
    first = [v for k, v in ck["state_dict"].items() if k.endswith("weight")][0]
    assert first.shape[1] == width           # the NN input width is the feature count: no indicator column
    p = _step5(tmp_path / "off", tmp_path, rows, *NN1, "--nn-nan-fill", "off")
    assert p.returncode == 3 and "r2=nan" in p.stderr, p.stderr[-3000:]


# ------------------------------------------------------------------ B149 F3: non-regular files refused before a read
def _fault_in_child(path, timeout=30):
    code = ("import sys; sys.path.insert(0, sys.argv[2]); import importlib.util as u\n"
            "s = u.spec_from_file_location('m', sys.argv[1]); m = u.module_from_spec(s); s.loader.exec_module(m)\n"
            "print('RESULT', m._b149_long_int_fault(sys.argv[3]))\n")
    return subprocess.run([sys.executable, "-c", code, str(ROOT / "meta_prediction_optimizer_anti_overfit.py"),
                           str(ROOT), str(path)], capture_output=True, text=True, timeout=timeout,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))


def test_f3_fifo_and_directory_refused_without_opening(tmp_path):
    fifo = tmp_path / "survivors.fifo"
    os.mkfifo(fifo)                          # no writer: open() would block for ever
    p = _fault_in_child(fifo)
    assert "is not a regular file" in p.stdout, (p.stdout, p.stderr[-2000:])
    p = _fault_in_child(tmp_path)
    assert "is not a regular file" in p.stdout, (p.stdout, p.stderr[-2000:])
    # a regular file and a missing path are unchanged: None (left to the later checks)
    (tmp_path / "ok.json").write_text(json.dumps(_rows(n=3)))
    assert "RESULT None" in _fault_in_child(tmp_path / "ok.json").stdout
    assert "RESULT None" in _fault_in_child(tmp_path / "missing.json").stdout
    # a symlink to a regular file is a regular file
    os.symlink(tmp_path / "ok.json", tmp_path / "link.json")
    assert "RESULT None" in _fault_in_child(tmp_path / "link.json").stdout


def test_f3_step5_on_a_fifo_exits_1_before_any_read(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    os.mkfifo(d / "survivors.fifo")
    p = _step5(d, tmp_path, None, *NN1, survivors="survivors.fifo")
    assert p.returncode == 1 and "ERROR: [B149] Step 5 refused before any family ran" in p.stderr
    assert "is not a regular file" in p.stderr and "Traceback" not in p.stderr, p.stderr[-2000:]
