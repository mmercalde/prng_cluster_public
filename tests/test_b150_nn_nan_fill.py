"""[B150 round 2, s475a] gates for row B150 under the owner ruling of 2026-12-20 (12:00 PM block, approved 11:56 AM):
(b) the NN's input scaler takes a NaN-safe mean and std on the train fold only and fills each NaN cell with the train
mean (0 after scaling), behind the registered Step 5 setting --nn-nan-fill (default on; off = the legacy scaler, byte
for byte), with fill counts per column per fold in the sidecar; and (ii) as ruled at 10:34 AM: the location of every
non-finite trained feature cell is recorded (bounded), only a non-finite effective target refuses (B136, exit 1, now
with its rows named), and the ijson and plain-json read paths reach the same verdict.

B150_ROOT=<dir> runs every gate against another tree (a mutant farm; see docs/drafts/b149_b150_r2_20261220/
mutants_s475a.py). CPU only (CUDA_VISIBLE_DEVICES=''), synthetic files under pytest's tmp_path. Nothing here measures
hit rate.
"""
import ast
import hashlib
import importlib.util
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("B150_ROOT") or REPO).resolve() if os.environ.get("B150_ROOT") else REPO
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif sys.path[0] != str(ROOT):
    sys.path.remove(str(ROOT))
    sys.path.insert(0, str(ROOT))
BASE_SHA = "74878fb4235340a0dd4a128d34e4361fca8710ab"   # main before round 2 (s481a base; the round-2 files are unchanged since 0d55b28)
FIVE = ["temporal_stability_std", "temporal_stability_trend", "pred_std", "residual_std", "actual_std"]
CHANGED_R2 = ["meta_prediction_optimizer_anti_overfit.py", "train_single_trial.py", "utils/step2_config.py",
              "models/inference_bundle.py", "prediction_generator.py", "agents/registry/parameter_registry.py",
              "agents/watcher_applied_types.py"]


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod            # dataclasses look their module up by name
    spec.loader.exec_module(mod)
    return mod


NF = _load("utils/nn_nan_fill.py", "b150_nf_under_test")
sys.modules["utils.nn_nan_fill"] = NF          # train_single_trial / Step 6 / the bundle import it by this name
TST = _load("train_single_trial.py", "b150_tst_under_test")
MPO = _load("meta_prediction_optimizer_anti_overfit.py", "b150_mpo_under_test")


def _xy(n=120, p=6, seed=3):
    r = np.random.RandomState(seed)
    X = r.rand(n, p).astype(np.float32)
    y = (0.6 * X[:, 0] + 0.3 * X[:, 2] + 0.1 * r.rand(n)).astype(np.float32)
    return X, y


def _fit_nn(Xtr, ytr, Xvl, yvl, save=None, nan_fill="train_mean", epochs=3):
    import torch
    torch.manual_seed(0)
    return TST.train_neural_net(Xtr, ytr, Xvl, yvl, {"epochs": epochs}, save_path=save, normalize_features=True,
                                use_leaky_relu=True, nan_fill=nan_fill)


def _ck(path):
    import torch
    return torch.load(str(path), map_location="cpu", weights_only=False)


def _sd_bytes(ck):
    return b"".join(k.encode() + ck["state_dict"][k].numpy().tobytes() for k in sorted(ck["state_dict"]))


# ------------------------------------------------------------------ utils/nn_nan_fill (unit)
def test_u1_fit_legacy_on_finite_columns_finite_only_elsewhere():
    X, _ = _xy()
    X[::7, 2] = np.nan
    X[::11, 3] = np.inf
    X[:, 4] = np.nan
    mean, scale, zc = NF.fit(X)
    for j in (0, 1, 5):   # finite columns: the legacy lines' bytes
        assert mean[j].tobytes() == X.mean(axis=0).astype(np.float32)[j].tobytes()
        assert scale[j].tobytes() == X.std(axis=0).astype(np.float32)[j].tobytes()
    for j in (2, 3):
        f = X[np.isfinite(X[:, j]), j]
        assert mean[j] == f.mean() and scale[j] == f.std() and np.isfinite(mean[j]) and np.isfinite(scale[j])
    assert zc == [4] and mean[4] == 0.0 and scale[4] == 1.0
    assert np.isfinite(mean).all() and np.isfinite(scale).all()


def test_u3_fill_value_is_zero_after_scaling_and_finite_cells_unchanged():
    X, _ = _xy()
    X[::5, 1] = np.nan
    X[3, 2] = -np.inf
    mean, scale, zc = NF.fit(X[:90])
    Xs, c = NF.transform(X[90:], mean, scale, zc)
    bad = ~np.isfinite(X[90:])
    assert bad.any() and (Xs[bad] == 0.0).all()
    want = (X[90:] - mean) / scale
    assert np.array_equal(Xs[~bad], want[~bad])
    assert int(c["nan"].sum()) == int(np.isnan(X[90:]).sum())
    # a finite matrix: exactly the legacy expression
    Xf, _ = _xy()
    m2, s2, z2 = NF.fit(Xf)
    out, _ = NF.transform(Xf, m2, s2, z2)
    assert out.tobytes() == ((Xf - Xf.mean(axis=0).astype(np.float32)) / Xf.std(axis=0).astype(np.float32)).tobytes()


def test_u5_column_with_no_finite_train_cell_is_zero_everywhere():
    X, _ = _xy()
    X[:90, 4] = np.nan                 # train fold: every cell NaN; validation: finite
    mean, scale, zc = NF.fit(X[:90])
    assert zc == [4]
    Xs, c = NF.transform(X[90:], mean, scale, zc)
    assert (Xs[:, 4] == 0.0).all() and int(c["zeroed"][4]) == 30
    Xp, n = NF.apply_saved(X[90:], mean, scale, "train_mean", zc)
    assert (Xp[:, 4] == 0.0).all() and n == 30


# ------------------------------------------------------------------ train_single_trial.train_neural_net
def test_u2_train_fold_only_a_validation_row_does_not_move_the_statistics(tmp_path):
    X, y = _xy()
    X[::6, 2] = np.nan
    Xa = X[90:].copy()
    Xb = X[90:].copy()
    Xb[0, 2] = 1e6                     # a validation row far off: the train statistics must not see it
    Xb[1, 0] = -1e6
    _fit_nn(X[:90], y[:90], Xa, y[90:], save=str(tmp_path / "a.pth"))
    _fit_nn(X[:90], y[:90], Xb, y[90:], save=str(tmp_path / "b.pth"))
    ca, cb = _ck(tmp_path / "a.pth"), _ck(tmp_path / "b.pth")
    assert np.array_equal(ca["scaler_mean"], cb["scaler_mean"]) and np.array_equal(ca["scaler_scale"], cb["scaler_scale"])
    tr = X[:90, 2]
    assert ca["scaler_mean"][2] == tr[np.isfinite(tr)].mean()          # finite train cells only
    assert ca["scaler_mean"][0].tobytes() == X[:90].mean(axis=0).astype(np.float32)[0].tobytes()


def test_u4_fit_counts_per_column_train_and_validation():
    X, y = _xy()
    X[::6, 2] = np.nan
    X[1::9, 5] = np.inf
    res = _fit_nn(X[:90], y[:90], X[90:], y[90:])
    rec = res["nan_fill_record"]
    assert res["nan_fill"] == "train_mean" and rec["rows_train"] == 90 and rec["rows_val"] == 30
    assert rec["columns"]["2"] == {"train_nan": int(np.isnan(X[:90, 2]).sum()), "train_inf": 0,
                                   "val_nan": int(np.isnan(X[90:, 2]).sum()), "val_inf": 0}
    assert rec["columns"]["5"] == {"train_nan": 0, "train_inf": int(np.isinf(X[:90, 5]).sum()),
                                   "val_nan": 0, "val_inf": int(np.isinf(X[90:, 5]).sum())}
    assert set(rec["columns"]) == {"2", "5"}
    assert math.isfinite(res["r2"]) and math.isfinite(res["train_mse"]) and math.isfinite(res["val_mse"])


def test_u6_off_is_the_legacy_scaler(tmp_path):
    X, y = _xy()
    on = _fit_nn(X[:90], y[:90], X[90:], y[90:], save=str(tmp_path / "on.pth"))
    off = _fit_nn(X[:90], y[:90], X[90:], y[90:], save=str(tmp_path / "off.pth"), nan_fill=None)
    con, coff = _ck(tmp_path / "on.pth"), _ck(tmp_path / "off.pth")
    assert _sd_bytes(con) == _sd_bytes(coff) and on["r2"] == off["r2"]
    assert con["scaler_mean"].tobytes() == coff["scaler_mean"].tobytes()
    assert con["scaler_scale"].tobytes() == coff["scaler_scale"].tobytes()
    assert set(con) - set(coff) == {"nan_fill", "nan_fill_zero_columns"} and not set(coff) - set(con)
    assert "nan_fill" not in off and "nan_fill_record" not in off
    Xn = X.copy()
    Xn[::10, 2] = np.nan                # off on a NaN cell: round 1's result (NaN fit)
    bad = _fit_nn(Xn[:90], y[:90], Xn[90:], y[90:], nan_fill=None)
    assert math.isnan(bad["r2"]) and math.isnan(bad["train_mse"])
    good = _fit_nn(Xn[:90], y[:90], Xn[90:], y[90:])
    assert math.isfinite(good["r2"])


def test_u9_refusals():
    X, y = _xy()
    with pytest.raises(ValueError):
        TST.train_neural_net(X[:90], y[:90], X[90:], y[90:], {"epochs": 1}, normalize_features=True,
                             nan_fill="median")
    with pytest.raises(ValueError):
        TST.train_neural_net(X[:90], y[:90], X[90:], y[90:], {"epochs": 1}, normalize_features=True,
                             nan_fill="train_mean", scale_guard="value_constant")
    with pytest.raises(ValueError):
        NF.apply_saved(X, np.zeros(6, np.float32), np.ones(6, np.float32), "median", [])


# ------------------------------------------------------------------ predict: saved statistics (bundle, Step 6)
def _saved_on(tmp_path):
    X, y = _xy()
    X[:90, 4] = np.nan                  # a zero column
    X[::6, 2] = np.nan
    _fit_nn(X[:90], y[:90], X[90:], y[90:], save=str(tmp_path / "nn.pth"))
    return X, _ck(tmp_path / "nn.pth")


def test_u7_predict_reads_the_saved_statistics_and_fills_the_same_way(tmp_path):
    IB = _load("models/inference_bundle.py", "b150_ib_under_test")
    X, ck = _saved_on(tmp_path)
    sc = IB.load_nn_scaler(str(tmp_path / "nn.pth"), logging.getLogger("b150"))
    assert sc["nan_fill"] == "train_mean" and sc["nan_fill_zero_columns"] == [4]
    rows = X[90:].copy()
    rows[0, 1] = np.nan
    b = IB.InferenceBundle(model=None, model_type="neural_net", feature_names=[f"c{j}" for j in range(6)],
                           feature_schema_hash=None, feature_count=6, normalize_features=True,
                           scaler_mean=sc["scaler_mean"], scaler_scale=sc["scaler_scale"], checkpoint_path="",
                           checkpoint_hash="", checkpoint_version=None, models_dir="", scaler_source="resolved",
                           nan_fill=sc["nan_fill"], nan_fill_zero_columns=sc["nan_fill_zero_columns"])
    got = b.transform(rows)
    want = (rows - ck["scaler_mean"]) / ck["scaler_scale"]
    bad = ~np.isfinite(rows)
    want[bad] = 0.0
    want[:, 4] = 0.0
    assert np.isfinite(got).all() and np.array_equal(got, want)
    # an older checkpoint (no nan_fill key): no keys added, the legacy expression, NaN stays NaN
    old = dict(ck)
    old.pop("nan_fill")
    old.pop("nan_fill_zero_columns")
    import torch
    torch.save(old, str(tmp_path / "old.pth"))
    so = IB.load_nn_scaler(str(tmp_path / "old.pth"), logging.getLogger("b150"))
    assert "nan_fill" not in so and "nan_fill_zero_columns" not in so
    b.nan_fill, b.nan_fill_zero_columns = None, []
    assert np.isnan(b.transform(rows)[0, 1])
    # LL-6 rule "same log lines": the key adds no log line at load (s475a fix after the land proof's LL6 gate)
    import io
    logs = {}
    for name in ("nn.pth", "old.pth"):
        buf = io.StringIO()
        lg = logging.getLogger(f"b150_u7_{name}")
        lg.handlers, lg.propagate = [logging.StreamHandler(buf)], False
        lg.setLevel(logging.DEBUG)
        IB.load_nn_scaler(str(tmp_path / name), lg)
        logs[name] = buf.getvalue().splitlines()
    assert logs["nn.pth"] == logs["old.pth"] and logs["nn.pth"]


def test_u11_predict_fill_equals_the_training_transform():
    """fill_scaled after the caller's unchanged scaling line (Step 6, the bundle) = transform() = apply_saved(); it
    never writes into the caller's input, and refuses an unknown policy."""
    r = np.random.RandomState(5)
    X = r.rand(30, 6).astype(np.float32)
    X[::4, 1] = np.nan
    X[2, 3] = np.inf
    X[5, 0] = -np.inf
    mean, scale, zc = NF.fit(X[:20])
    want, c = NF.transform(X[20:], mean, scale, [4])
    raw = X[20:].copy()
    keep = raw.copy()
    got, n = NF.fill_scaled(raw, (raw - mean) / scale, "train_mean", [4])
    assert np.array_equal(got, want) and n == int(c["nan"].sum() + c["inf"].sum() + c["zeroed"].sum())
    assert np.array_equal(raw, keep, equal_nan=True)
    same, n2 = NF.fill_scaled(raw, raw, "train_mean", [4])          # scaling skipped: the input is still not written
    assert np.array_equal(raw, keep, equal_nan=True) and n2 == n
    a, na = NF.apply_saved(X[20:], mean, scale, "train_mean", [4])
    assert np.array_equal(a, want) and na == n
    with pytest.raises(ValueError):
        NF.fill_scaled(raw, raw, "median", [])


def test_u8_step6_scoring_fills_with_the_saved_statistics(tmp_path):
    PG = _load("prediction_generator.py", "b150_pg_under_test")
    X, ck = _saved_on(tmp_path)
    g = object.__new__(PG.PredictionGenerator)
    g.logger = logging.getLogger("b150-step6")
    g._load_nn_scaler(str(tmp_path / "nn.pth"))
    assert g._nan_fill == "train_mean" and g._nan_fill_zero_columns == [4]
    names = [f"c{j}" for j in range(6)]
    g.feature_names = names
    g.config = SimpleNamespace(require_feature_schema=True, schema_check="off", default_skip=0)
    g.model_meta = {"model_type": "neural_net"}
    seen = {}

    class _Stop(Exception):
        pass

    class _M:
        def predict(self, Xin):
            seen["X"] = np.array(Xin, copy=True)
            raise _Stop()
    g.model = _M()
    rows = X[90:].copy()
    rows[0, 1] = np.nan
    surv = [{"seed": i, "features": {n: float(rows[i, j]) for j, n in enumerate(names)}} for i in range(len(rows))]
    with pytest.raises(_Stop):
        g._build_prediction_pool(surv, [1, 2, 3], 5)
    want = (rows - ck["scaler_mean"]) / ck["scaler_scale"]
    want[~np.isfinite(rows)] = 0.0
    want[:, 4] = 0.0
    assert np.isfinite(seen["X"]).all() and np.array_equal(seen["X"], want)


# ------------------------------------------------------------------ the read paths (ii)
def _rows(n=60, nan_rows=(), col="pred_std", target_nan=(), seed=5):
    r = random.Random(seed)
    out = []
    for i in range(n):
        f = {f"f{j}": r.random() for j in range(3)}
        f.update({c: r.random() for c in FIVE})
        f["holdout_quality"] = 0.6 * f["f0"] + 0.3 * f["pred_std"] + 0.1 * r.random()
        if i in nan_rows:
            f[col] = float("nan")
        if i in target_nan:
            f["holdout_quality"] = float("nan")
        out.append({"seed": i, "features": f, "score": r.random()})
    return json.dumps(out)


class _NoIjson:
    def __enter__(self):
        self.saved = sys.modules.get("ijson", "<absent>")
        sys.modules["ijson"] = None      # import ijson -> ImportError
        return self

    def __exit__(self, *a):
        if self.saved == "<absent>":
            sys.modules.pop("ijson", None)
        else:
            sys.modules["ijson"] = self.saved


def test_r1_loader_reads_the_same_rows_on_both_paths(tmp_path):
    pytest.importorskip("ijson")
    p = tmp_path / "s.json"
    p.write_text(_rows(nan_rows=(0, 7, 33)))            # NaN in row 0: the schema read meets it first
    got = {}
    for path in ("ijson", "json"):
        if path == "json":
            with _NoIjson():
                got[path] = (MPO.get_feature_schema_from_data(str(p), ["score", "holdout_quality"]),
                             MPO.load_survivors_with_features(str(p)))
        else:
            got[path] = (MPO.get_feature_schema_from_data(str(p), ["score", "holdout_quality"]),
                         MPO.load_survivors_with_features(str(p)))
    (s1, (X1, y1, f1, m1)), (s2, (X2, y2, f2, m2)) = got["ijson"], got["json"]
    assert s1 == s2 and f1 == f2 and m1 == m2
    assert X1.tobytes() == X2.tobytes() and y1.tobytes() == y2.tobytes()
    assert int(np.isnan(X1).sum()) == 3


def test_r2_nonfinite_record_located_and_bounded():
    X, _ = _xy(n=50, p=3)
    assert MPO._b150_nonfinite_record(X, ["a", "b", "c"]) is None
    X[::2, 1] = np.nan
    X[5, 2] = np.inf
    X[7, 2] = np.float32(-np.inf)
    rec = MPO._b150_nonfinite_record(X, ["a", "b", "c"], bound=4)
    assert rec["cells"] == 27 and rec["rows"] == 27 and rec["rows_total"] == 50 and rec["bound"] == 4
    assert rec["by_column"] == {"b": {"nan": 25, "posinf": 0, "neginf": 0}, "c": {"nan": 0, "posinf": 1, "neginf": 1}}
    assert rec["first_cells"] == [{"row": 0, "feature": "b", "value": "NaN"}, {"row": 2, "feature": "b", "value": "NaN"},
                                  {"row": 4, "feature": "b", "value": "NaN"}, {"row": 5, "feature": "c", "value": "Infinity"}]


@pytest.mark.parametrize("hide", [False, True], ids=["ijson", "no_ijson"])
def test_r3_target_rows_named_on_both_paths_message_unchanged(tmp_path, hide):
    if not hide:
        pytest.importorskip("ijson")
    p = tmp_path / "s.json"
    p.write_text(_rows(nan_rows=(2,), target_nan=(17, 40)))
    where = []
    if hide:
        with _NoIjson():
            msg = MPO._b136_input_fault(str(p), 0.2, where=where)
            msg0 = MPO._b136_input_fault(str(p), 0.2)
    else:
        msg = MPO._b136_input_fault(str(p), 0.2, where=where)
        msg0 = MPO._b136_input_fault(str(p), 0.2)
    assert msg == msg0 and "2 NaN/Infinity" in msg
    # [B150 s512a, Beta R1 Q4] every row, with its kind
    assert where == [(17, "features.holdout_quality", "NaN"), (40, "features.holdout_quality", "NaN")]
    ok = tmp_path / "ok.json"
    ok.write_text(_rows(nan_rows=(2, 3)))       # a non-target NaN: no refusal
    w2 = []
    assert MPO._b136_input_fault(str(ok), 0.2, where=w2) is None and w2 == []


def test_u10_step2_rows_same_on_both_paths(tmp_path):
    pytest.importorskip("ijson")
    S2 = _load("utils/step2_config.py", "b150_s2_under_test")
    p = tmp_path / "s.json"
    p.write_text(_rows(nan_rows=(9, 30)))
    a = json.dumps(list(S2.iter_rows(str(p))))
    with _NoIjson():
        b = json.dumps(list(S2.iter_rows(str(p))))
    assert a == b and a.count("NaN") == 2 and len(json.loads(a)) == 60
    t = tmp_path / "t.json"
    t.write_text(_rows()[:-40])                        # damaged: refused on both paths, as a ValueError
    with pytest.raises(ValueError):
        list(S2.iter_rows(str(t)))


# ------------------------------------------------------------------ the registered setting
def test_g1_registered_default_on_equal_to_argparse():
    tree = ast.parse((ROOT / "meta_prediction_optimizer_anti_overfit.py").read_text())
    call = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"
            and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "--nn-nan-fill"]
    assert len(call) == 1
    kw = {k.arg: ast.literal_eval(k.value) for k in call[0].keywords if k.arg in ("choices", "default")}
    assert kw == {"choices": ["off", "on"], "default": "on"}
    src = (ROOT / "agents/registry/parameter_registry.py").read_text()
    reg = ast.parse(src)
    specs = [n for n in ast.walk(reg) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "ParameterSpec"
             and any(k.arg == "name" and ast.literal_eval(k.value) == "nn_nan_fill" for k in n.keywords)]
    assert len(specs) == 1
    sk = {k.arg: (ast.literal_eval(k.value) if k.arg != "param_type" else ast.unparse(k.value)) for k in specs[0].keywords
          if k.arg in ("cli_flag", "choices", "default", "param_type")}
    assert sk == {"cli_flag": "--nn-nan-fill", "choices": ["on", "off"], "default": "on", "param_type": "ParamType.CHOICE"}
    # the Step 5 registry block holds it
    i = src.index('"meta_prediction_optimizer_anti_overfit.py": ScriptParameterRegistry(')
    j = src.index('"prediction_generator.py": ScriptParameterRegistry(')
    assert i < src.index("name='nn_nan_fill'") < j
    wat = (ROOT / "agents/watcher_applied_types.py").read_text()
    assert '"nn_nan_fill": _e("on", "off")' in wat


# ------------------------------------------------------------------ real Step 5 (subprocess)
SITE = """import sys as _s
if _s.argv and _s.argv[0].endswith("train_single_trial.py"):
    import torch as _t
    _t.manual_seed(0)
    _t.set_num_threads(1)
"""


def _env(tmp_path, no_ijson, root=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("S88_", "TFM_"))}
    site = tmp_path / "_site"
    site.mkdir(exist_ok=True)
    (site / "sitecustomize.py").write_text(SITE)
    path = [str(site), str(root or ROOT)]
    if no_ijson:
        stub = tmp_path / "_no_ijson"
        stub.mkdir(exist_ok=True)
        (stub / "ijson.py").write_text("raise ImportError('ijson hidden for the B150 gates')\n")
        path.insert(0, str(stub))
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(path), PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def _step5(d, env, *args, root=None):
    root = root or ROOT
    for name in ("train_single_trial.py",):              # Step 5's final NN fit calls it by a cwd-relative path
        if not (d / name).exists():
            os.symlink(root / name, d / name)
    return subprocess.run([sys.executable, "-B", str(root / "meta_prediction_optimizer_anti_overfit.py"),
                           "--survivors", "survivors_with_scores.json", "--lottery-data", "train_history.json",
                           "--output-dir", str(d / "models" / "reinforcement"), "--k-folds", "3", *args],
                          cwd=str(d), env=env, capture_output=True, text=True, timeout=1200)


def _inputs(d, text):
    d.mkdir(parents=True, exist_ok=True)
    (d / "survivors_with_scores.json").write_text(text)
    (d / "train_history.json").write_text(json.dumps(list(range(30))))
    (d / "holdout_history.json").write_text("[0, 1, 2]")


def _meta(d):
    return json.loads((d / "models" / "reinforcement" / "best_model.meta.json").read_text())


NN1 = ["--model-type", "neural_net", "--device", "cpu", "--trials", "1"]


@pytest.mark.parametrize("hide", [False, True], ids=["ijson", "no_ijson"])
def test_c1_nan_feature_nn_on_trains_and_records_off_is_round1(tmp_path, hide):
    if not hide:
        pytest.importorskip("ijson")
    text = _rows(n=200, nan_rows=tuple(range(0, 200, 10)))
    d = tmp_path / "on"
    _inputs(d, text)
    p = _step5(d, _env(tmp_path, hide), *NN1)
    assert p.returncode == 0 and "Traceback" not in p.stderr, p.stderr[-3000:]
    m = _meta(d)
    ck = _ck(d / "models" / "reinforcement" / "best_model.pth")
    assert ck["nan_fill"] == "train_mean" and np.isfinite(ck["scaler_mean"]).all()
    assert m["training_metrics"]["r2"] is not None and math.isfinite(m["training_metrics"]["r2"])
    f = m["nn_nan_fill"]
    assert f["setting"] == "on" and f["cv_folds"] == {} and f["final_fit"]["rows_train"] == 128
    c = f["final_fit"]["columns"]
    assert set(c) == {"pred_std"} and c["pred_std"]["train_nan"] + c["pred_std"]["val_nan"] >= 1
    nf = m["step5_nonfinite_features"]
    assert nf["cells"] == 20 and nf["by_column"] == {"pred_std": {"nan": 20, "posinf": 0, "neginf": 0}}
    assert nf["first_cells"][0] == {"row": 0, "feature": "pred_std", "value": "NaN"} and len(nf["first_cells"]) == 20
    assert "[B150]" in p.stderr
    d2 = tmp_path / "off"
    _inputs(d2, text)
    p2 = _step5(d2, _env(tmp_path, hide), *NN1, "--nn-nan-fill", "off")
    assert p2.returncode == 3 and "r2=nan" in p2.stderr and "ERROR: [B136] neural_net" in p2.stderr, p2.stderr[-3000:]


def test_c2_cv_fold_counts_equal_the_folds(tmp_path):
    from sklearn.model_selection import KFold
    nan_rows = tuple(range(0, 200, 10)) + (3, 4)
    d = tmp_path / "cv"
    _inputs(d, _rows(n=200, nan_rows=nan_rows))
    p = _step5(d, _env(tmp_path, True), "--model-type", "neural_net", "--device", "cpu", "--trials", "2")
    assert p.returncode == 0, p.stderr[-3000:]
    m = _meta(d)
    sp = m["step5_split"]
    perm = np.random.RandomState(sp["seed"]).permutation(200)
    tv = perm[sp["n_test"]:]
    isnan = np.isin(tv, nan_rows)
    f = m["nn_nan_fill"]
    assert f["cv_fits_seen"] == 6 and not f["cv_counts_differ_across_trials"] and f["cv_folds_omitted"] == 0
    for k, (tr, vl) in enumerate(KFold(n_splits=3, shuffle=True, random_state=42).split(tv)):
        e = f["cv_folds"][str(k)]
        assert e["trials"] == 2 and e["rows_train"] == len(tr) and e["rows_val"] == len(vl)
        assert e["columns"] == {"pred_std": {"train_nan": int(isnan[tr].sum()), "train_inf": 0,
                                             "val_nan": int(isnan[vl].sum()), "val_inf": 0}}
    n_val = int(len(tv) * 0.2)
    assert f["final_fit"]["columns"]["pred_std"] == {"train_nan": int(isnan[:-n_val].sum()), "train_inf": 0,
                                                      "val_nan": int(isnan[-n_val:].sum()), "val_inf": 0}


@pytest.mark.parametrize("hide", [False, True], ids=["ijson", "no_ijson"])
def test_c3_nan_effective_target_refused_with_rows_named(tmp_path, hide):
    if not hide:
        pytest.importorskip("ijson")
    d = tmp_path / "t"
    _inputs(d, _rows(n=200, nan_rows=(5,), target_nan=(17, 123)))
    p = _step5(d, _env(tmp_path, hide), *NN1)
    assert p.returncode == 1 and "Traceback" not in p.stderr, p.stderr[-3000:]
    lines = p.stderr.splitlines()
    i = [k for k, l in enumerate(lines) if l.startswith("ERROR: [B150] the effective target is NaN/Infinity at ")]
    j = [k for k, l in enumerate(lines) if l.startswith("ERROR: [B136] Step 5 refused before any family ran: ")]
    assert len(i) == 1 and len(j) == 1 and i[0] < j[0]
    assert "row 17 (features.holdout_quality), row 123 (features.holdout_quality)" in lines[i[0]]
    assert "2 NaN/Infinity" in lines[j[0]] and not (d / "models").exists()


def test_c4_compare_off_reaches_the_nn_child(tmp_path):
    """the compare parent passes off to its NN child (on, the default, adds no flag): off -> the NN child's fit is NaN
    and it exits 3 (round 1); on -> the NN child is scored"""
    text = _rows(n=200, nan_rows=tuple(range(0, 200, 10)))
    out = {}
    for s in ("on", "off"):
        d = tmp_path / s
        _inputs(d, text)
        p = _step5(d, _env(tmp_path, True), "--compare-models", "--trials", "1", "--nn-nan-fill", s)
        assert p.returncode == 0, (s, p.stderr[-3000:])
        out[s] = p.stdout + p.stderr
    assert "[S88][COMPARE] neural_net: child exit 3: not scored, cannot win" in out["off"] and "r2=nan" in out["off"]
    assert "neural_net: child exit 3" not in out["on"] and "r2=nan" not in out["on"], out["on"][-3000:]


def _farm(dst: Path, overrides):
    """a tree like ROOT whose files in `overrides` (rel path -> bytes, or None = absent) differ; everything else is a
    symlink into ROOT. Every directory on an override's path is a real directory (never a symlink), so no write can
    reach ROOT; entry scripts are copies (their sys.path[0] must be the farm)."""
    real = {Path(*Path(r).parts[:k]) for r in overrides for k in range(1, len(Path(r).parts))}

    def fill(src: Path, out: Path, rel: Path):
        out.mkdir(parents=True, exist_ok=True)
        for e in src.iterdir():
            r = rel / e.name
            if e.name == ".git" or str(r) in overrides:
                continue
            if r in real:
                fill(e, out / e.name, r)
            elif str(r) in ("meta_prediction_optimizer_anti_overfit.py", "train_single_trial.py"):
                shutil.copy2(e, out / e.name)
            else:
                os.symlink(e.resolve(), out / e.name)
    fill(ROOT, dst, Path(""))
    for rel, data in overrides.items():
        target = dst / rel
        assert not any(p.is_symlink() for p in [target, *target.parents] if str(p).startswith(str(dst)))
        if data is not None:
            target.write_bytes(data)
    return dst


def _clean(x):
    drop = {"run_id", "timestamp", "started_at", "completed_at", "duration_seconds", "nn_nan_fill"}
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items() if k not in drop}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


@pytest.mark.parametrize("family", ["neural_net", "xgboost"])
def test_c5_finite_file_publishes_as_on_base_setting_on_and_off(tmp_path, family):
    """BASE_SHA's versions of every file round 2 changes (round 1 changed only the Step 5 file, with no output change
    on a valid file: round 0 gate r3). Same synthetic file, same run path, torch seeded in the NN worker."""
    over = {}
    for rel in CHANGED_R2:
        g = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_SHA}:{rel}"], capture_output=True)
        if g.returncode != 0:
            pytest.skip(f"BASE {BASE_SHA[:7]} not in this clone's history")
        over[rel] = g.stdout
    over["utils/nn_nan_fill.py"] = None
    base = _farm(tmp_path / "base_root", over)
    text = _rows(n=200)
    got = {}
    for name, root, extra in (("base", base, []), ("on", ROOT, ["--nn-nan-fill", "on"]),
                              ("off", ROOT, ["--nn-nan-fill", "off"])):
        d = tmp_path / "run"
        if d.exists():
            shutil.rmtree(d)
        _inputs(d, text)
        p = _step5(d, _env(tmp_path, True, root), "--model-type", family, "--device", "cpu", "--trials", "1",
                   *extra, root=root)
        assert p.returncode == 0, (name, p.stderr[-3000:])
        rin = d / "models" / "reinforcement"
        m = _meta(d)
        if family == "neural_net":
            ck = _ck(rin / "best_model.pth")
            got[name] = (_sd_bytes(ck), ck["scaler_mean"].tobytes(), ck["scaler_scale"].tobytes(), ck["y_mean"],
                         ck["y_std"], sorted(ck), _clean(m), sorted(m))
        else:
            got[name] = (hashlib.sha256((rin / "best_model.json").read_bytes()).hexdigest(), _clean(m), sorted(m))
    if family == "neural_net":
        assert got["off"] == got["base"]
        assert got["on"][:5] == got["base"][:5] and got["on"][6] == got["base"][6]
        assert set(got["on"][5]) - set(got["base"][5]) == {"nan_fill", "nan_fill_zero_columns"}
        assert set(got["on"][7]) - set(got["base"][7]) == {"nn_nan_fill"}
    else:
        assert got["on"] == got["base"] and got["off"] == got["base"]
