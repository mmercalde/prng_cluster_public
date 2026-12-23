"""[B150 fix round, s512a] gates for Team Beta's X-B150-NN-NAN-FILL R1 objections, as the owner ruled them
(2026-12-21 2:50 PM block, item 1: fix Q9, Q4, Q3 and Q7; Q2 its own row; Q5 deferred).

  Q9  study reuse: the NN fit identity carries the effective fill policy and its version (nn_nan_fill_policy);
      absent = legacy = no fill; a different policy goes to the existing warning and fresh-study path; the warn
      fraction is not part of it; tree identities are unchanged. Real opener (_s115_open_study) and objective
      (_optuna_objective) on an in-memory Optuna storage; only the per-fold dispatch is replaced, by the real CPU
      trainer (train_single_trial.train_neural_net), as Beta's probe did.
  Q4a locations: a complete per-column, per-kind row-range record of every non-finite cell (sidecar
      step5_nonfinite_features.locations), and every non-finite effective target row on B136's refusal.
  Q4b warnings: every offending column and fold, the final fit included, in the sidecar and the log; the counted
      total includes finite validation cells zeroed by an all-missing column; a missing worker record is recorded.
  Q3  a sidecar that declares fill on is refused when the scaler read lacks the policy or the zero-column list
      (the as_written read after a folder move), in the bundle loader and in Step 6, before any forward pass.
  Q7  land_defaults' full-mode non-vacuity gate needs equal call counts and the adjacent --diagnostics-level full
      on the final fit.

B150_ROOT=<dir> runs every gate against another tree (the mutant farm). CPU only, synthetic files under pytest's
tmp_path. Nothing here measures hit rate.
"""
import importlib.util
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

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
POLICY_ON = "train_mean@v1"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


NF = _load(ROOT / "utils/nn_nan_fill.py", "s512a_nf_under_test")
sys.modules["utils.nn_nan_fill"] = NF
TST = _load(ROOT / "train_single_trial.py", "s512a_tst_under_test")
MPO = _load(ROOT / "meta_prediction_optimizer_anti_overfit.py", "s512a_mpo_under_test")


# =============================================================================== Q9: study reuse and fill policy
def _xy(n=120, p=6, seed=3):
    r = np.random.RandomState(seed)
    X = r.rand(n, p).astype(np.float32)
    y = (0.6 * X[:, 0] + 0.3 * X[:, 2] + 0.1 * r.rand(n)).astype(np.float32)
    X[::5, 4] = np.nan                     # Beta's probe: every fifth row NaN in column 4
    return X, y


def _optimizer(fill, model_type="neural_net", warn=0.5):
    o = object.__new__(MPO.AntiOverfitMetaOptimizer)
    o.logger = logging.getLogger(f"s512a_q9_{fill}")
    o.model_type = model_type
    o.k_folds = 3
    o.X_train_val, o.y_train_val = _xy()
    o.split_record = {"seed": 42, "permutation_sha256": "p" * 64, "n_test": 30}
    o.data_context = {}
    o._cli_dropout = None
    o._cli_nn_nan_fill = fill
    o._cli_nn_nan_fill_warn_fraction = warn
    o._s95_gpu_queue = None
    o._s96b_workers = {}
    return o


def _dispatch(o):
    """the per-fold dispatch, replaced by the real CPU trainer under the flags this optimizer would pass"""
    def run(X_tr, y_tr, X_vl, y_vl, config, trial_number, fold_idx, gpu_id=None):
        import torch
        torch.manual_seed(0)
        argv = o._b150_nan_fill_argv()
        nan_fill = argv[1] if argv else None
        try:
            res = TST.train_neural_net(X_tr, y_tr, X_vl, y_vl,
                                       {"epochs": 3, "hidden_layers": [8], "batch_size": 256},
                                       normalize_features=True, use_leaky_relu=True, nan_fill=nan_fill)
            r2 = float(res.get("r2", float("nan")))
        except RuntimeError:
            raise
        except Exception as e:   # any trainer failure is a failed child
            raise RuntimeError(f"NN child failed: {type(e).__name__}: {e}")
        if not np.isfinite(r2):
            raise RuntimeError(f"NN child failed: r2 {r2}")   # the real child exits non-zero on a NaN fit
        return {"metrics": {"r2": r2}}
    return run


def _open_and_run(storage, fill, legacy=False, warn=0.5):
    import optuna
    from optuna.samplers import TPESampler
    o = _optimizer(fill, warn=warn)
    o._step5_study_storage = lambda name, n_jobs: (storage, "memory")
    o._run_nn_optuna_trial = _dispatch(o)
    study, name, _, _ = o._s115_open_study(optuna, TPESampler, "step5_neural_net_q9_catb22_r22", storage,
                                           "memory", 1)
    if legacy:   # a study made before B150: its stamped identity has no nn_nan_fill_policy key
        o._s115_identity.pop("nn_nan_fill_policy")
    study.optimize(o._optuna_objective, n_trials=1, catch=(RuntimeError,))
    return o, study


def _complete(study):
    import optuna
    return [t for t in study.get_trials(deepcopy=False) if t.state == optuna.trial.TrialState.COMPLETE]


def _best_policy(study):
    ident = study.best_trial.user_attrs[MPO.AntiOverfitMetaOptimizer.S115_FIT_IDENTITY_ATTR]
    return ident.get("nn_nan_fill_policy")


def _storage():
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.storages.InMemoryStorage()


def test_q9_identity_carries_the_policy_and_its_version_nn_only():
    assert _optimizer("on")._s115_fit_identity()["nn_nan_fill_policy"] == POLICY_ON
    assert _optimizer("off")._s115_fit_identity()["nn_nan_fill_policy"] is None
    tree = _optimizer("on", model_type="lightgbm")._s115_fit_identity()
    assert "nn_nan_fill_policy" not in tree      # trees untouched
    assert set(tree) == {"split_seed", "permutation_sha256", "n_test", "training_input_sha256", "train_val_sha256",
                         "cv_folds", "nn_dropout_override"}
    # the warn fraction changes the record, never the identity
    assert _optimizer("on", warn=0.5)._s115_fit_identity() == _optimizer("on", warn=0.9)._s115_fit_identity()


def test_q9_on_then_off_never_selects_the_on_trial():
    st = _storage()
    o1, s1 = _open_and_run(st, "on")
    assert len(_complete(s1)) == 1
    on_value = s1.best_trial.value
    o2, s2 = _open_and_run(st, "off")
    # Beta's probe: the off trial fails (NaN fit); best_trial must not come from the on study
    picked = [t.value for t in _complete(s2)]
    assert on_value not in picked, f"off run would select the on trial ({on_value})"
    assert _complete(s2) == []
    with pytest.raises(ValueError):
        s2.best_trial
    rec = o2.study_reuse_record
    assert rec["reused"] is False and "nn_nan_fill_policy" in rec["reason"], rec
    assert s2.study_name != s1.study_name and _best_policy(s1) == POLICY_ON


def test_q9_off_then_on_goes_to_a_fresh_study():
    st = _storage()
    _open_and_run(st, "off")
    o2, s2 = _open_and_run(st, "on")
    assert o2.study_reuse_record["reused"] is False and "nn_nan_fill_policy" in o2.study_reuse_record["reason"]
    assert _best_policy(s2) == POLICY_ON and len(s2.get_trials(deepcopy=False)) == 1


def test_q9_legacy_then_on_goes_to_a_fresh_study_and_legacy_then_off_is_reused():
    st = _storage()
    o1, s1 = _open_and_run(st, "on", legacy=True)   # a legacy study holding one completed trial
    assert len(_complete(s1)) == 1 and "nn_nan_fill_policy" not in \
        s1.best_trial.user_attrs[MPO.AntiOverfitMetaOptimizer.S115_FIT_IDENTITY_ATTR]
    o2, s2 = _open_and_run(st, "on")
    assert o2.study_reuse_record["reused"] is False, o2.study_reuse_record
    assert "nn_nan_fill_policy None -> 'train_mean@v1'" in o2.study_reuse_record["reason"]
    assert _best_policy(s2) == POLICY_ON and s2.study_name != s1.study_name
    # legacy = no fill: off reopens the legacy study (same policy)
    o3, s3 = _open_and_run(st, "off")
    assert o3.study_reuse_record["reused"] is True and s3.study_name == s1.study_name


def test_q9_same_policy_is_reused():
    st = _storage()
    _, s1 = _open_and_run(st, "on")
    o2, s2 = _open_and_run(st, "on")
    assert o2.study_reuse_record["reused"] is True and s2.study_name == s1.study_name
    assert len(_complete(s2)) == 2 and all(
        t.user_attrs[MPO.AntiOverfitMetaOptimizer.S115_FIT_IDENTITY_ATTR]["nn_nan_fill_policy"] == POLICY_ON
        for t in _complete(s2))


def test_q9_warn_fraction_changed_alone_is_reused():
    st = _storage()
    _, s1 = _open_and_run(st, "on", warn=0.5)
    o2, s2 = _open_and_run(st, "on", warn=0.9)
    assert o2.study_reuse_record["reused"] is True and s2.study_name == s1.study_name
    assert _best_policy(s2) == POLICY_ON


# =============================================================================== Q4a: every location
def test_q4_two_matrices_with_201_nans_give_different_records():
    """Beta: two 200x2 matrices, 201 NaNs, the last moved from row 100 to row 101 in the same column"""
    a = np.zeros((200, 2), dtype=np.float32)
    a[:, 0] = np.nan
    b = a.copy()
    a[100, 1] = np.nan
    b[101, 1] = np.nan
    ra, rb = MPO._b150_nonfinite_record(a, ["x", "y"]), MPO._b150_nonfinite_record(b, ["x", "y"])
    assert ra["cells"] == rb["cells"] == 201
    assert ra["first_cells"] == rb["first_cells"] and ra["by_column"] == rb["by_column"]   # the short display
    assert ra["locations"] == {"x": {"nan": [[0, 199]]}, "y": {"nan": [[100, 100]]}}
    assert rb["locations"] == {"x": {"nan": [[0, 199]]}, "y": {"nan": [[101, 101]]}}
    assert ra["locations_sha256"] != rb["locations_sha256"]


def _cells_from_locations(rec, names):
    got = set()
    for col, per in rec["locations"].items():
        for kind, ranges in per.items():
            for lo, hi in ranges:
                for i in range(lo, hi + 1):
                    got.add((i, names.index(col), kind))
    return got


def test_q4_locations_recover_every_cell_and_kind():
    r = np.random.RandomState(11)
    X = r.rand(300, 7).astype(np.float32)
    m = r.rand(300, 7)
    X[m < 0.05] = np.nan
    X[(m >= 0.05) & (m < 0.08)] = np.inf
    X[(m >= 0.08) & (m < 0.10)] = -np.inf
    X[40:90, 3] = np.nan
    names = [f"c{j}" for j in range(7)]
    rec = MPO._b150_nonfinite_record(X, names)
    want = set()
    for i, j in zip(*np.nonzero(~np.isfinite(X))):
        want.add((int(i), int(j), "nan" if np.isnan(X[i, j]) else ("posinf" if X[i, j] > 0 else "neginf")))
    assert _cells_from_locations(rec, names) == want and len(want) == rec["cells"]
    assert len(rec["first_cells"]) == 20
    blob = json.dumps(rec["locations"], sort_keys=True, separators=(",", ":")).encode()
    import hashlib
    assert rec["locations_sha256"] == hashlib.sha256(blob).hexdigest()


def test_q4_size_of_the_record_for_66577_rows_by_91_with_five_whole_nan_columns():
    X = np.zeros((66577, 91), dtype=np.float32)
    names = [f"f{j}" for j in range(86)] + FIVE
    X[:, 86:] = np.nan
    rec = MPO._b150_nonfinite_record(X, names)
    assert rec["cells"] == 5 * 66577
    assert rec["locations"] == {c: {"nan": [[0, 66576]]} for c in FIVE}
    loc_bytes = len(json.dumps(rec["locations"], separators=(",", ":")))
    rec_bytes = len(json.dumps(rec, separators=(",", ":")))
    print(f"S512A_SIZE locations {loc_bytes} bytes, whole record {rec_bytes} bytes")
    assert loc_bytes < 300 and rec_bytes < 3000


def _rows(n=200, seed=5, all_nan=(), nan_rows=(), target=None):
    r = random.Random(seed)
    out = []
    for i in range(n):
        f = {f"f{j}": r.random() for j in range(3)}
        f.update({c: r.random() for c in FIVE})
        f["holdout_quality"] = 0.6 * f["f0"] + 0.3 * f["pred_std"] + 0.1 * r.random()
        for c in all_nan:
            f[c] = float("nan")
        if i in nan_rows:
            f["pred_std"] = float("nan")
        row = {"seed": i, "features": f, "score": r.random()}
        if target and i in target:
            place, value = target[i]
            if place == "top":
                del f["holdout_quality"]
                row["holdout_quality"] = value
            else:
                f["holdout_quality"] = value
        out.append(row)
    return json.dumps(out)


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


def _step5(d, tmp_path, text, *args):
    d.mkdir(parents=True, exist_ok=True)
    (d / "survivors_with_scores.json").write_text(text)
    (d / "train_history.json").write_text(json.dumps(list(range(30))))
    (d / "holdout_history.json").write_text("[0, 1, 2]")
    if not (d / "train_single_trial.py").exists():
        os.symlink(ROOT / "train_single_trial.py", d / "train_single_trial.py")
    return subprocess.run([sys.executable, "-B", str(ROOT / "meta_prediction_optimizer_anti_overfit.py"),
                           "--survivors", "survivors_with_scores.json", "--lottery-data", "train_history.json",
                           "--output-dir", str(d / "models" / "reinforcement"), "--k-folds", "3", *args],
                          cwd=str(d), env=_env(tmp_path), capture_output=True, text=True, timeout=1800)


NN1 = ["--model-type", "neural_net", "--device", "cpu", "--trials", "1"]


def _parse_target_record(line):
    """'... by place and kind: features.holdout_quality NaN: rows 0-2, 5; holdout_quality Infinity: rows 7' ->
    {(row, place, kind)}"""
    body = line.split("by place and kind: ", 1)[1]
    got = set()
    for part in body.split("; "):
        head, rows = part.split(": rows ")
        place, kind = head.rsplit(" ", 1)
        for tok in rows.split(", "):
            lo, _, hi = tok.partition("-")
            for i in range(int(lo), int(hi or lo) + 1):
                got.add((i, place, kind))
    return got


def test_q4_b136_refusal_keeps_every_target_row_recoverable(tmp_path):
    """35 non-finite targets (Beta's count), three kinds, two places: all recoverable from the log; no sidecar"""
    target = {}
    for k, i in enumerate(range(3, 200, 5)):
        if len(target) == 35:
            break
        kind = ("NaN", "Infinity", "-Infinity")[k % 3]
        value = {"NaN": float("nan"), "Infinity": float("inf"), "-Infinity": float("-inf")}[kind]
        target[i] = ("top" if k % 4 == 0 else "features", value)
    d = tmp_path / "t"
    p = _step5(d, tmp_path, _rows(target=target), *NN1)
    assert p.returncode == 1 and "Traceback" not in p.stderr, p.stderr[-3000:]
    lines = p.stderr.splitlines()
    every = [l for l in lines if l.startswith("ERROR: [B150] every non-finite effective target row (35)")]
    assert len(every) == 1, p.stderr[-3000:]
    want = set()
    for i, (place, value) in target.items():
        kind = "NaN" if value != value else ("Infinity" if value > 0 else "-Infinity")
        want.add((i, ("features." if place == "features" else "") + "holdout_quality", kind))
    assert _parse_target_record(every[0]) == want
    first = [l for l in lines if l.startswith("ERROR: [B150] the effective target is NaN/Infinity at ")]
    assert len(first) == 1 and "(first 20 of 35 shown)" in first[0]
    assert not (d / "models" / "reinforcement" / "best_model.meta.json").exists()


# =============================================================================== Q4b: every warning
def _stub_with(records, warn=0.5, names=None):
    o = object.__new__(MPO.AntiOverfitMetaOptimizer)
    o.logger = logging.getLogger("s512a_q4b")
    o._cli_nn_nan_fill = "on"
    o._cli_nn_nan_fill_warn_fraction = warn
    o.feature_schema = {"feature_names": names or []}
    for fold, trial, rec in records:
        o._b150_note_fill({"r2": 0.5, "nan_fill_record": rec} if rec is not None else {"r2": 0.5}, trial, fold)
    return o


def _rec(nt, nv, cols):
    return {"policy": "train_mean", "rows_train": nt, "rows_val": nv, "columns": cols}


def _c(tn=0, vn=0, all_nf=False, zeroed=0):
    e = {"train_nan": tn, "train_inf": 0, "val_nan": vn, "val_inf": 0}
    if all_nf:
        e.update(train_all_nonfinite=True, val_finite_zeroed=zeroed)
    return e


def test_q4_equality_boundary_and_the_final_fit_after_many_warnings(caplog):
    # 30 CV warnings before the final fit (a 20-entry cut would drop the final fit's)
    recs = [(k, 0, _rec(10, 4, {"0": _c(tn=6)})) for k in range(30)]
    recs.append((None, None, _rec(10, 4, {"0": _c(tn=5, vn=2), "1": _c(tn=6)})))   # 0.5 = threshold: not named
    with caplog.at_level(logging.WARNING):
        f = _stub_with(recs, names=["a", "b"])._b150_fill_sidecar()
    folds = [(w["fold"], w["column"]) for w in f["warnings"]]
    assert f["warnings_total"] == 31 == len(f["warnings"]) and f["warnings_complete"] is True
    assert ("final_fit", "b") in folds and ("final_fit", "a") not in folds
    assert {(fd, c) for fd, c in folds if fd != "final_fit"} == {(f"cv_fold_{k}", "a") for k in range(30)}
    logged = set(re.findall(r"column (\S+) in (\S+): filled", caplog.text))
    assert logged == {(c, fd) for fd, c in folds}
    # just above the threshold is named
    g = _stub_with([(None, None, _rec(10, 4, {"0": _c(tn=6)}))], warn=0.55, names=["a"])._b150_fill_sidecar()
    h = _stub_with([(None, None, _rec(10, 4, {"0": _c(tn=6)}))], warn=0.6, names=["a"])._b150_fill_sidecar()
    assert g["warnings_total"] == 1 and h["warnings_total"] == 0


def test_q4_folds_past_the_sidecar_bound_are_still_named():
    n = MPO.B150_FILL_MAX_FOLDS + 3
    f = _stub_with([(k, 0, _rec(10, 4, {"0": _c(tn=6)})) for k in range(n)] +
                   [(None, None, _rec(10, 4, {"0": _c(tn=6)}))], names=["a"])._b150_fill_sidecar()
    assert len(f["cv_folds"]) == MPO.B150_FILL_MAX_FOLDS and f["cv_folds_omitted"] == 3
    assert f["warnings_total"] == n + 1 and ("final_fit", "a") in {(w["fold"], w["column"]) for w in f["warnings"]}


def test_q4_zeroed_finite_cells_are_counted_and_a_missing_record_is_recorded():
    f = _stub_with([(0, 0, _rec(8, 4, {"0": _c(tn=8, all_nf=True, zeroed=4), "1": _c(vn=1)})),
                    (1, 0, None), (None, None, None)], names=["a", "b"])._b150_fill_sidecar()
    assert f["cells_filled_nonfinite"] == 9 and f["cells_finite_zeroed"] == 4 and f["cells_filled_listed"] == 13
    assert f["fill_records_missing"] == [{"fit": "cv_fold_1", "trial": 0}, {"fit": "final_fit", "trial": None}]
    only_missing = _stub_with([(None, None, None)])._b150_fill_sidecar()
    assert only_missing is not None and only_missing["fill_records_missing"] == [{"fit": "final_fit", "trial": None}]


def test_q4_beta_case_200_rows_two_all_nan_columns_10_folds(tmp_path):
    """Beta's measurement: 200 rows, two all-NaN temporal columns, 10 folds and a final fit: 22 warnings, all 22
    named in the sidecar and the log, 2 for the final fit; and the location record of the run."""
    d = tmp_path / "beta"
    cols = ("temporal_stability_std", "temporal_stability_trend")
    p = _step5(d, tmp_path, _rows(all_nan=cols), "--model-type", "neural_net", "--device", "cpu", "--trials", "2",
               "--k-folds", "10")   # Optuna: 2 trials x 10 CV folds, then the final fit
    assert p.returncode == 0, p.stderr[-3000:]
    meta = json.loads((d / "models" / "reinforcement" / "best_model.meta.json").read_text())
    f = meta["nn_nan_fill"]
    named = {(w["fold"], w["column"]) for w in f["warnings"]}
    want = {(fd, c) for fd in [f"cv_fold_{k}" for k in range(10)] + ["final_fit"] for c in cols}
    assert f["warnings_total"] == 22 == len(f["warnings"]) and named == want
    assert sum(1 for w in f["warnings"] if w["fold"] == "final_fit") == 2
    logged = set(re.findall(r"B150_NN_FILL_ABOVE_FRACTION: column (\S+) in (\S+): filled", p.stderr))
    assert logged == {(c, fd) for fd, c in want}
    nf = meta["step5_nonfinite_features"]
    assert nf["locations"] == {c: {"nan": [[0, 199]]} for c in cols}
    assert f["fill_records_missing"] == []


# =============================================================================== Q3: refuse a lost fill policy
@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("q3")
    d = tmp / "fit"
    p = _step5(d, tmp, _rows(nan_rows=tuple(range(0, 200, 9))), *NN1)
    assert p.returncode == 0, p.stderr[-3000:]
    return d / "models" / "reinforcement"


def _nan_probe(b):
    rows = [dict(json.loads(_rows(n=4, seed=99))[i]["features"]) for i in range(4)]
    for r in rows:
        r["pred_std"] = float("nan")
    return b.matrix(rows)


def _ib():
    return _load(ROOT / "models/inference_bundle.py", "s512a_ib_under_test")


def _rewrite_checkpoint(models_dir, drop):
    import torch
    meta = json.loads((models_dir / "best_model.meta.json").read_text())
    cp = Path(meta["checkpoint_path"])
    cp = cp if cp.is_absolute() else models_dir / cp.name
    ck = torch.load(str(cp), map_location="cpu", weights_only=False)
    for k in drop:
        ck.pop(k, None)
    torch.save(ck, str(cp))


def test_q3_intact_model_scores_a_nan_row_both_sources(fitted, tmp_path):
    IB = _ib()
    for src in ("resolved", "as_written"):
        b = IB.load_inference_bundle(str(fitted), scaler_source=src, logger=logging.getLogger("s512a"))
        assert b.nan_fill == "train_mean"
        assert np.isfinite(b.predict(_nan_probe(b))).all()


def test_q3_moved_folder_as_written_is_refused_resolved_still_scores(fitted, tmp_path):
    IB = _ib()
    moved = tmp_path / "moved" / "reinforcement"
    shutil.copytree(fitted, moved)
    meta = json.loads((moved / "best_model.meta.json").read_text())
    old = Path(meta["checkpoint_path"])
    hidden = old.with_name(old.name + ".away")
    os.rename(old, hidden)          # the old path no longer exists: the folder was moved
    try:
        with pytest.raises(IB.BundleError, match="declares --nn-nan-fill on"):
            IB.load_inference_bundle(str(moved), scaler_source="as_written", logger=logging.getLogger("s512a"))
        b = IB.load_inference_bundle(str(moved), scaler_source="resolved", logger=logging.getLogger("s512a"))
        assert np.isfinite(b.predict(_nan_probe(b))).all()
    finally:
        os.rename(hidden, old)


@pytest.mark.parametrize("drop", [("nan_fill",), ("nan_fill_zero_columns",), ("nan_fill", "nan_fill_zero_columns")],
                         ids=["policy", "zero_columns", "both"])
def test_q3_checkpoint_without_policy_or_zero_list_is_refused_bundle_and_step6(fitted, tmp_path, drop):
    IB = _ib()
    md = tmp_path / "m" / "reinforcement"
    shutil.copytree(fitted, md)
    meta = json.loads((md / "best_model.meta.json").read_text())
    meta["checkpoint_path"] = str(md / Path(meta["checkpoint_path"]).name)
    (md / "best_model.meta.json").write_text(json.dumps(meta))
    _rewrite_checkpoint(md, drop)
    with pytest.raises(IB.BundleError, match="declares --nn-nan-fill on"):
        IB.load_inference_bundle(str(md), logger=logging.getLogger("s512a"))
    PG = _load(ROOT / "prediction_generator.py", "s512a_pg_under_test")
    g = object.__new__(PG.PredictionGenerator)
    g.logger = logging.getLogger("s512a-step6")
    g.config = SimpleNamespace(models_dir=str(md))
    g.model_meta = meta
    g.model_checkpoint_path = meta["checkpoint_path"]
    g.model_checkpoint_resolved = meta["checkpoint_path"]
    g._scaler_mean = g._scaler_scale = None
    g._normalize_features = False
    g._load_nn_scaler(meta["checkpoint_path"])
    with pytest.raises(PG.NNNormalisationError, match="declares --nn-nan-fill on"):
        g._require_nn_normalisation()


def test_q3_old_or_off_model_behaves_as_before(fitted, tmp_path):
    """no nn_nan_fill block in the sidecar and no fill keys in the checkpoint: loads, and a NaN row scores NaN"""
    IB = _ib()
    md = tmp_path / "old" / "reinforcement"
    shutil.copytree(fitted, md)
    meta = json.loads((md / "best_model.meta.json").read_text())
    meta.pop("nn_nan_fill")
    meta["checkpoint_path"] = str(md / Path(meta["checkpoint_path"]).name)
    (md / "best_model.meta.json").write_text(json.dumps(meta))
    _rewrite_checkpoint(md, ("nan_fill", "nan_fill_zero_columns"))
    for src in ("resolved", "as_written"):
        b = IB.load_inference_bundle(str(md), scaler_source=src, logger=logging.getLogger("s512a"))
        assert b.nan_fill is None and np.isnan(b.predict(_nan_probe(b))).all()


# =============================================================================== Q7: land_defaults full control
NN_CALL = ["python3", "train_single_trial.py", "--model-type", "neural_net", "--params", '{"epochs": 3}']
NN_FINAL = ["python3", "train_single_trial.py", "--model-type", "neural_net", "--params", '{"epochs": 7}']
NN_FINAL_CHANGED = ["python3", "train_single_trial.py", "--model-type", "neural_net", "--params", '{"epochs": 9}']
PAIR = ["--nan-fill", "train_mean"]
FULL = ["--diagnostics-level", "full"]


@pytest.fixture(scope="module")
def ld():
    return _load(ROOT / "tests" / "test_ch14_diag_land_defaults.py", "s512a_land_defaults")


def _gate_block():
    src = (ROOT / "tests" / "test_ch14_diag_land_defaults.py").read_text().splitlines(True)
    i = next(k for k, l in enumerate(src) if l.strip().startswith('cf, cf_ok, cf_det = b150_strip(fam, child_calls('))
    j = next(k for k in range(i, len(src)) if "(B150 pair removed first: {cf_det})" in src[k])
    return textwrap.dedent("".join(src[i:j + 1]))


def _run_gate(ld, cb, full):
    seen = []
    ns = dict(vars(ld), fam="neural_net", cb=cb, R={"new_full": "x"},
              child_calls=lambda run: [list(c) for c in full],
              gate=lambda name, ok_, detail="": seen.append((name, bool(ok_))))
    exec(compile(_gate_block(), "nonvacuity", "exec"), ns)
    assert len(seen) == 1 and seen[0][0] == "LAND.neural_net.nonvacuity_full_changes_child_argv", seen
    return seen[0][1]


def _old_form(cb, cf):
    """the gate expression before this round (s499a), for the record"""
    return cf != cb and all(set(x) <= set(y) for x, y in zip(cb[:-1], cf[:-1]))


CB = [NN_CALL, NN_CALL, NN_FINAL]


@pytest.mark.parametrize("full, ok, old_ok", [
    ([NN_CALL + PAIR + FULL, NN_CALL + PAIR + FULL, NN_FINAL + PAIR + FULL], True, True),    # control
    ([NN_CALL + PAIR, NN_CALL + PAIR, NN_FINAL_CHANGED + PAIR], False, True),                # Beta: final params only
    ([NN_CALL + PAIR + FULL, NN_CALL + PAIR + FULL], False, True),                           # Beta: final call removed
    ([NN_CALL + PAIR + FULL, NN_CALL + PAIR + FULL, NN_FINAL + PAIR], False, True),          # final lacks full
    ([NN_CALL + PAIR + FULL, NN_CALL + PAIR + FULL, NN_FINAL + PAIR + ["--diagnostics-level", "x", "full"]],
     False, True),                                                                            # not adjacent
    ([NN_CALL + PAIR + FULL] * 4, False, True),                                               # an extra call
], ids=["control", "final_params_changed", "final_call_removed", "final_lacks_full", "not_adjacent", "extra_call"])
def test_q7_full_mode_control_needs_equal_counts_and_full_on_the_final_fit(ld, full, ok, old_ok):
    assert _run_gate(ld, CB, full) is ok
    strip, strip_ok, _ = ld.b150_strip("neural_net", full)
    assert strip_ok and _old_form(CB, strip) is old_ok     # the old form passed every one of these
