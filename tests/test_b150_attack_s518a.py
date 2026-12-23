"""[B150 fix round attack, s518a] reproducers for ATTACK_s518a.md. Claude attack agent; did not write the code.

Every test passes on BASE_SHA 34caccf + package_s512a.diff as built. Findings labelled BREAK would be strict xfail;
this file has none (no BREAK was found). GAP and NIT tests pin the measured behaviour, so a later change to it is seen.

Inputs are synthetic, written under pytest's tmp_path. CPU only. Nothing here measures hit rate.
B150_ROOT=<dir> runs every test against another tree (the mutant farm), as tests/test_b150_fix_s512a.py does; the
s512a test module is imported from that tree for its helpers (real optimizer, real CPU trainer, real Step 5 CLI).

Run: OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
     PYTHONDONTWRITEBYTECODE=1 ~/venvs/torch/bin/python3 -m pytest -q -p no:cacheprovider <this file>
"""
import hashlib
import importlib.util
import json
import logging
import os
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _find_root():
    if os.environ.get("B150_ROOT"):
        return Path(os.environ["B150_ROOT"]).resolve()
    p = Path(__file__).resolve()
    for d in p.parents:
        if (d / "meta_prediction_optimizer_anti_overfit.py").exists():
            return d
    raise RuntimeError("tree not found")


ROOT = _find_root()
os.environ.setdefault("B150_ROOT", str(ROOT))   # the s512a module reads it at import


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S512 = _load(ROOT / "tests" / "test_b150_fix_s512a.py", "s518a_s512a_helpers")
MPO, NF = S512.MPO, S512.NF
fitted = S512.fitted      # the module-scoped real Step 5 NN fit (fill on), reused as a fixture
ld = S512.ld


def _torch_threads():
    import torch
    torch.set_num_threads(2)


# =============================================================================== Q9, with an input of my own
def _xy_own(n=96, p=5, seed=11):
    """own probe: +Infinity every 7th row of column 1, -Infinity in rows 10-12 of column 3 (Beta used NaN, col 4)"""
    r = np.random.RandomState(seed)
    X = r.rand(n, p).astype(np.float32)
    y = (0.5 * X[:, 0] + 0.4 * X[:, 2] + 0.1 * r.rand(n)).astype(np.float32)
    X[::7, 1] = np.inf
    X[10:13, 3] = -np.inf
    return X, y


def _run(storage, fill, k=4):
    import optuna
    from optuna.samplers import TPESampler
    _torch_threads()
    o = S512._optimizer(fill)
    o.k_folds = k
    o.X_train_val, o.y_train_val = _xy_own()
    o._step5_study_storage = lambda name, n_jobs: (storage, "memory")
    o._run_nn_optuna_trial = S512._dispatch(o)
    study, name, _, _ = o._s115_open_study(optuna, TPESampler, "step5_neural_net_s518a_catb22_r22", storage,
                                           "memory", 1)
    study.optimize(o._optuna_objective, n_trials=1, catch=(RuntimeError,))
    return o, study, name


def test_q9_own_input_on_off_on_off_never_mixes_policies():
    """on -> off -> on -> off on one storage, Infinity (not NaN) input, 4 folds. Each off opening goes fresh, its
    only trial fails (Infinity reaches the net), and best_trial never returns the on trial. The second on opening
    reuses the first on study (same name, same policy)."""
    import optuna
    st = S512._storage()
    o1, s1, n1 = _run(st, "on")
    assert o1.study_reuse_record["reused"] is None and len(S512._complete(s1)) == 1
    assert S512._best_policy(s1) == S512.POLICY_ON
    o2, s2, n2 = _run(st, "off")
    assert o2.study_reuse_record["reused"] is False and n2 != n1
    assert "nn_nan_fill_policy 'train_mean@v1' -> None" in json.dumps(o2.study_reuse_record)
    assert S512._complete(s2) == []
    with pytest.raises(ValueError):
        s2.best_trial
    o3, s3, n3 = _run(st, "on")
    assert o3.study_reuse_record["reused"] is True and n3 == n1
    assert {t.user_attrs[MPO.AntiOverfitMetaOptimizer.S115_FIT_IDENTITY_ATTR]["nn_nan_fill_policy"]
            for t in S512._complete(s3)} == {S512.POLICY_ON}
    o4, s4, n4 = _run(st, "off")
    assert o4.study_reuse_record["reused"] is False and n4 not in (n1, n2)
    assert S512._complete(s4) == []


def test_q9_gap_identity_does_not_follow_the_fill_module():
    """GAP (measured): the identity's policy text and version are constants of the optimizer
    (B150_NN_FILL_POLICY, B150_NN_FILL_POLICY_VERSION), and the worker flag is a third literal
    (_b150_nan_fill_argv). Nothing ties them to utils/nn_nan_fill.py: a change of what the fill does leaves the
    identity unchanged, so a study made under the old fill is reused. The version bump is a comment, not a check."""
    o = S512._optimizer("on")
    before = o._s115_fit_identity()["nn_nan_fill_policy"]
    old_policy, old_fit = NF.NAN_FILL_POLICY, NF.fit
    try:
        NF.NAN_FILL_POLICY = "train_median"                       # what a policy change in the module looks like
        NF.fit = lambda X: (np.nanmedian(X, axis=0), np.ones(X.shape[1]), [])
        after = o._s115_fit_identity()["nn_nan_fill_policy"]
        argv = o._b150_nan_fill_argv()
    finally:
        NF.NAN_FILL_POLICY, NF.fit = old_policy, old_fit
    assert before == after == "train_mean@v1"
    assert argv == ["--nan-fill", "train_mean"]
    src = (ROOT / "utils" / "nn_nan_fill.py").read_text()
    assert "VERSION" not in src                                   # the module carries no version of its own


# =============================================================================== Q4a, locations
def _cells(rec):
    out = set()
    for col, per in rec["locations"].items():
        for kind, ranges in per.items():
            for a, b in ranges:
                out |= {(r, col, kind) for r in range(a, b + 1)}
    return out


def test_q4_own_pair_moving_one_neginf_changes_only_the_complete_record():
    """own pair (Beta moved a NaN): 25 -Infinity cells in column c1, the last moved from row 30 to row 31. Display
    (first 20), counts and rows are equal; locations and locations_sha256 differ; the sha is the stated form."""
    names = ["c0", "c1", "c2"]
    X = np.zeros((40, 3), dtype=np.float32)
    X[:24, 1] = -np.inf
    A, B = X.copy(), X.copy()
    A[30, 1] = -np.inf
    B[31, 1] = -np.inf
    ra, rb = MPO._b150_nonfinite_record(A, names), MPO._b150_nonfinite_record(B, names)
    for k in ("cells", "rows", "by_column", "first_cells"):
        assert ra[k] == rb[k], k
    assert ra["locations"] == {"c1": {"neginf": [[0, 23], [30, 30]]}}
    assert rb["locations"] == {"c1": {"neginf": [[0, 23], [31, 31]]}}
    for r in (ra, rb):
        want = hashlib.sha256(json.dumps(r["locations"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        assert r["locations_sha256"] == want
    assert ra["locations_sha256"] != rb["locations_sha256"]


def test_q4_mixed_kinds_in_one_column_recover_exactly():
    """NaN, +Infinity and -Infinity interleaved in one column, plus a float64 value too large for float32 (it is
    +Infinity in the trained matrix, as the docstring states)"""
    names = ["a", "b"]
    X64 = np.zeros((12, 2))
    X64[[0, 1, 5], 0] = np.nan
    X64[[2, 3], 0] = np.inf
    X64[[4, 11], 0] = -np.inf
    X64[7, 1] = 1e39
    X = X64.astype(np.float32)
    rec = MPO._b150_nonfinite_record(X, names)
    want = {(r, "a", "nan") for r in (0, 1, 5)} | {(r, "a", "posinf") for r in (2, 3)} | \
           {(r, "a", "neginf") for r in (4, 11)} | {(7, "b", "posinf")}
    assert _cells(rec) == want
    # the stated form: sha256 of compact JSON with keys SORTED (here the kinds' insertion order nan, posinf, neginf
    # differs from sorted order nan, neginf, posinf, so an unsorted dump gives another hash)
    want_sha = hashlib.sha256(json.dumps(rec["locations"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert rec["locations_sha256"] == want_sha


@pytest.mark.parametrize("token, kind", [
    ("-1" + "0" * 400, "-Infinity"),      # an int beyond float range (OverflowError branch)
    ("1" + "0" * 400, "Infinity"),
    ("-1e999", "-Infinity"),
    ("1e999", "Infinity"),
    ("NaN", "NaN"),
    ("-Infinity", "-Infinity"),
], ids=["neg_big_int", "pos_big_int", "neg_1e999", "pos_1e999", "nan", "neg_inf"])
@pytest.mark.parametrize("place", ["nested", "top"])
def test_q4_b136_target_kind_on_both_read_paths(tmp_path, token, kind, place, monkeypatch):
    """the kind recorded for a non-finite effective target, for each token, nested and top-level, on the ijson
    path and on the no-ijson (json.load) path"""
    rows = []
    for i in range(6):
        if i == 4:
            body = '"holdout_quality": ' + token
            rows.append('{"seed": 4, "features": {"a": 1.0' + (", " + body if place == "nested" else "") + "}"
                        + (", " + body if place == "top" else "") + "}")
        else:
            rows.append('{"seed": %d, "features": {"a": 1.0, "holdout_quality": 0.5}}' % i)
    f = tmp_path / "s.json"
    f.write_text("[" + ", ".join(rows) + "]")
    want_place = ("features." if place == "nested" else "") + "holdout_quality"
    for no_ijson in (False, True):
        if no_ijson:
            monkeypatch.setitem(sys.modules, "ijson", None)     # import ijson -> ImportError
        where = []
        msg = MPO._b136_input_fault(str(f), 0.2, where=where)
        assert msg and "NaN/Infinity" in msg, msg
        assert where == [(4, want_place, kind)], (no_ijson, where)
        assert MPO._b150_target_record(where) == f"{want_place} {kind}: rows 4"


def test_q4_target_record_ranges_with_gaps_of_two():
    where = [(r, "holdout_quality", "NaN") for r in (1, 3, 4, 5, 9)]
    assert MPO._b150_target_record(where) == "holdout_quality NaN: rows 1, 3-5, 9"


# =============================================================================== Q4b, warnings and counts
def _bare(fill="on", n_names=4, warn=0.5):
    o = object.__new__(MPO.AntiOverfitMetaOptimizer)
    o.logger = logging.getLogger("s518a_q4b")
    o.model_type = "neural_net"
    o._cli_nn_nan_fill = fill
    o._cli_nn_nan_fill_warn_fraction = warn
    o.feature_schema = {"feature_names": [f"f{j}" for j in range(n_names)]}
    return o


def _rec(train_nan=0, val_nan=0, n_train=10, n_val=2, col="1"):
    return {"policy": "train_mean", "rows_train": n_train, "rows_val": n_val,
            "columns": {col: {"train_nan": train_nan, "train_inf": 0, "val_nan": val_nan, "val_inf": 0}}}


def test_q4_gap_cell_totals_leave_out_folds_past_the_bound():
    """GAP (measured): with more CV folds than B150_FILL_MAX_FOLDS (100; --k-folds is not bounded by Step 5's CLI),
    the folds past the bound are warned (s512a) but their cells are not in cells_filled_listed /
    cells_filled_nonfinite: the totals count 100 of 101 folds, with no field saying so except cv_folds_omitted."""
    o = _bare()
    nb = MPO.B150_FILL_MAX_FOLDS
    for k in range(nb + 1):
        o._b150_note_fill({"nan_fill_record": _rec(train_nan=9)}, 0, k)
    side = o._b150_fill_sidecar()
    assert side["cv_folds_omitted"] == 1 and len(side["cv_folds"]) == nb
    assert {w["fold"] for w in side["warnings"]} == {f"cv_fold_{k}" for k in range(nb + 1)}
    assert side["cells_filled_nonfinite"] == 9 * nb            # fold 100's 9 cells are not counted
    assert side["cells_filled_listed"] == 9 * nb


def test_q4_over_bound_fold_seen_by_two_trials_is_counted_once():
    """L7: cv_folds_omitted counts distinct fold indexes past the bound, not fits"""
    o = _bare()
    nb = MPO.B150_FILL_MAX_FOLDS
    for trial in (0, 1, 2):
        for k in range(nb + 2):
            o._b150_note_fill({"nan_fill_record": _rec(train_nan=1)}, trial, k)
    side = o._b150_fill_sidecar()
    assert side["cv_folds_omitted"] == 2 and side["cv_fits_seen"] == 3 * (nb + 2)


def test_q4_missing_records_are_logged_and_listed(caplog):
    o = _bare()
    o._b150_note_fill({"r2": 0.1}, 3, 0)
    o._b150_note_fill({"nan_fill_record": None}, None, None)
    with caplog.at_level(logging.WARNING, logger="s518a_q4b"):
        side = o._b150_fill_sidecar()
    assert side["fill_records_missing"] == [{"fit": "cv_fold_0", "trial": 3}, {"fit": "final_fit", "trial": None}]
    msgs = [r.getMessage() for r in caplog.records]
    assert any("cv_fold_0 (trial 3): the NN worker returned no fill record" in m for m in msgs)
    assert any("final_fit (trial None): the NN worker returned no fill record" in m for m in msgs)


def test_q4_off_setting_writes_no_block_even_with_missing_records():
    """under off every NN result has no record; s512a now keeps state for it. No sidecar block, no log line."""
    o = _bare(fill="off")
    o._b150_note_fill({"r2": 0.1}, 0, 0)
    assert o._b150_fill_sidecar() is None


def test_q4_own_cli_case_two_infinite_columns_7_folds(tmp_path):
    """own case through the real Step 5 CLI (Beta used two all-NaN columns and 10 folds): residual_std all +Infinity,
    actual_std all -Infinity, 7 folds, 2 trials, then the final fit: 7 x 2 + 2 = 16 warnings, each named in the
    sidecar and in the log; locations per kind; no missing record."""
    rows = json.loads(S512._rows(n=150, seed=17))
    for r in rows:
        r["features"]["residual_std"] = float("inf")
        r["features"]["actual_std"] = float("-inf")
    d = tmp_path / "own"
    p = S512._step5(d, tmp_path, json.dumps(rows), "--model-type", "neural_net", "--device", "cpu",
                    "--trials", "2", "--k-folds", "7")   # --trials 1 runs no CV (measured: cv_fits_seen 0)
    assert p.returncode == 0, p.stderr[-3000:]
    meta = json.loads((d / "models" / "reinforcement" / "best_model.meta.json").read_text())
    f = meta["nn_nan_fill"]
    cols = ("residual_std", "actual_std")
    want = {(fd, c) for fd in [f"cv_fold_{k}" for k in range(7)] + ["final_fit"] for c in cols}
    assert f["warnings_total"] == 16 == len(f["warnings"])
    assert {(w["fold"], w["column"]) for w in f["warnings"]} == want
    logged = set(re.findall(r"B150_NN_FILL_ABOVE_FRACTION: column (\S+) in (\S+): filled", p.stderr))
    assert logged == {(c, fd) for fd, c in want}
    assert f["fill_records_missing"] == [] and f["warnings_complete"] is True
    nf = meta["step5_nonfinite_features"]
    assert nf["locations"] == {"residual_std": {"posinf": [[0, 149]]}, "actual_std": {"neginf": [[0, 149]]}}
    # an all-non-finite train column zeroes nothing finite in validation (both columns are wholly non-finite)
    assert f["cells_finite_zeroed"] == 0


# =============================================================================== Q3, with inputs of my own
def _copy_model(fitted, dst):
    md = dst / "reinforcement"
    shutil.copytree(fitted, md)
    meta = json.loads((md / "best_model.meta.json").read_text())
    meta["checkpoint_path"] = str(md / Path(meta["checkpoint_path"]).name)
    (md / "best_model.meta.json").write_text(json.dumps(meta))
    return md, meta


def _edit_checkpoint(md, meta, **set_keys):
    import torch
    cp = Path(meta["checkpoint_path"])
    ck = torch.load(str(cp), map_location="cpu", weights_only=False)
    ck.update(set_keys)
    torch.save(ck, str(cp))


def _step6(md, meta):
    PG = _load(ROOT / "prediction_generator.py", "s518a_pg_under_test")
    g = object.__new__(PG.PredictionGenerator)
    g.logger = logging.getLogger("s518a-step6")
    g.config = SimpleNamespace(models_dir=str(md))
    g.model_meta = meta
    g.model_checkpoint_path = g.model_checkpoint_resolved = meta["checkpoint_path"]
    g._scaler_mean = g._scaler_scale = None
    g._normalize_features = False
    g._load_nn_scaler(meta["checkpoint_path"])
    return PG, g


def test_q3_another_policy_in_the_checkpoint_is_refused_bundle_and_step6(fitted, tmp_path):
    IB = S512._ib()
    md, meta = _copy_model(fitted, tmp_path / "pol")
    _edit_checkpoint(md, meta, nan_fill="train_median")
    with pytest.raises(IB.BundleError, match="fill policy is 'train_median'"):
        IB.load_inference_bundle(str(md), logger=logging.getLogger("s518a"))
    PG, g = _step6(md, meta)
    with pytest.raises(PG.NNNormalisationError, match="fill policy is 'train_median'"):
        g._require_nn_normalisation()


def test_q3_stale_off_checkpoint_left_at_the_written_path_is_refused_on_both_sources(fitted, tmp_path):
    """own case: the folder is copied elsewhere and the sidecar still names the ORIGINAL path, where an off
    checkpoint now sits (written path exists, so both sources read it). Both are refused; before s512a both
    scored a NaN row as NaN with no message."""
    import torch
    IB = S512._ib()
    md = tmp_path / "copy" / "reinforcement"
    shutil.copytree(fitted, md)
    meta = json.loads((md / "best_model.meta.json").read_text())
    orig = tmp_path / "orig" / Path(meta["checkpoint_path"]).name
    orig.parent.mkdir(parents=True)
    ck = torch.load(str(md / orig.name), map_location="cpu", weights_only=False)
    ck.pop("nan_fill"), ck.pop("nan_fill_zero_columns")
    torch.save(ck, str(orig))
    meta["checkpoint_path"] = str(orig)
    (md / "best_model.meta.json").write_text(json.dumps(meta))
    for src in ("resolved", "as_written"):
        with pytest.raises(IB.BundleError, match="no fill policy"):
            IB.load_inference_bundle(str(md), scaler_source=src, logger=logging.getLogger("s518a"))


def test_q3_nit_zero_column_list_contents_are_not_checked(fitted, tmp_path):
    """NIT (measured): nan_fill_problem checks that the zero-column list is present, not what it holds. A damaged
    checkpoint whose list is [-1] loads and scores finite, with the LAST feature column set to 0 on every row
    (numpy negative indexing). Step 5 never writes a negative index; damaged files only."""
    IB = S512._ib()
    intact = IB.load_inference_bundle(str(fitted), logger=logging.getLogger("s518a"))
    md, meta = _copy_model(fitted, tmp_path / "zc")
    _edit_checkpoint(md, meta, nan_fill_zero_columns=[-1])
    b = IB.load_inference_bundle(str(md), logger=logging.getLogger("s518a"))
    X = b.matrix([dict(r["features"]) for r in json.loads(S512._rows(n=4, seed=99))])   # every cell finite
    X2 = X.copy()
    X2[:, -1] = X2[:, -1] + 1000.0
    assert not np.allclose(intact.predict(X), intact.predict(X2))   # control: the intact model sees the column
    p1, p2 = b.predict(X), b.predict(X2)
    assert np.isfinite(p1).all() and np.allclose(p1, p2)             # the damaged one does not


# =============================================================================== Q7
def test_q7_gap_final_call_with_changed_args_and_full_still_passes(ld):
    """GAP (measured): the gate checks the final call for the adjacent full pair, not that it keeps BASE_REV's
    final-call arguments. A final call whose --params changed (or that lost --normalize-features), with the full
    pair added, passes. The non-final calls keep the subset rule."""
    PAIR, FULL = S512.PAIR, S512.FULL
    changed = [S512.NN_CALL + PAIR + FULL, S512.NN_CALL + PAIR + FULL, S512.NN_FINAL_CHANGED + PAIR + FULL]
    assert S512._run_gate(ld, S512.CB, changed) is True
    base = [S512.NN_CALL, S512.NN_CALL, S512.NN_FINAL + ["--normalize-features"]]
    dropped = [S512.NN_CALL + PAIR + FULL, S512.NN_CALL + PAIR + FULL, S512.NN_FINAL + PAIR + FULL]
    assert S512._run_gate(ld, base, dropped) is True
    # control: the same change on a non-final call fails
    bad_mid = [S512.NN_CALL + PAIR + FULL, S512.NN_FINAL_CHANGED + PAIR + FULL, S512.NN_FINAL + PAIR + FULL]
    assert S512._run_gate(ld, S512.CB, bad_mid) is False


# =============================================================================== Q4, prediction-time record
def test_q4_gap_bundle_prediction_fills_with_no_count_or_log(fitted, caplog):
    """GAP (measured; named in Beta R1 Q4, last paragraph, not answered in READY_s512a): the inference bundle
    (Chapter 13 canonical loader, attribution_cycle) fills NaN inputs and discards the count (inference_bundle.py
    transform: `X, _ = fill_scaled(...)`). No log line, no attribute, nothing in describe(). Step 6 logs its count."""
    IB = S512._ib()
    b = IB.load_inference_bundle(str(fitted), logger=logging.getLogger("s518a-bundle"))
    X = S512._nan_probe(b)
    assert np.isnan(X).sum() == 4
    with caplog.at_level(logging.DEBUG):
        p = b.predict(X)
    assert np.isfinite(p).all()
    assert not any("fill" in r.getMessage().lower() for r in caplog.records)
    assert not any("fill" in k for k in b.describe())


def test_q4_display_suffix_only_above_the_bound(tmp_path):
    """exactly 20 non-finite targets: the short display names all 20 with no "first 20 of N shown" suffix; 21: the
    suffix appears. The complete line names every row in both."""
    for n, suffix in ((20, False), (21, True)):
        rows = json.loads(S512._rows(n=40, seed=3))
        for i in range(n):
            rows[i]["features"]["holdout_quality"] = float("nan")
        d = tmp_path / f"t{n}"
        p = S512._step5(d, tmp_path, json.dumps(rows), *S512.NN1)
        assert p.returncode == 1, p.stderr[-2000:]
        short = [l for l in p.stderr.splitlines() if "the effective target is NaN/Infinity at" in l]
        assert len(short) == 1 and (f"(first 20 of {n} shown)" in short[0]) is suffix, short
        full = [l for l in p.stderr.splitlines() if "every non-finite effective target row" in l]
        assert full and S512._parse_target_record(full[0]) == {(i, "features.holdout_quality", "NaN")
                                                               for i in range(n)}


def test_q3_control_intact_fill_on_model_passes_step6_check(fitted, tmp_path):
    """control the package lacks (measured by mutant N11): an intact fill-on model passes Step 6's
    _require_nn_normalisation. Without it, a change that refuses every fill-on net in Step 6 (the default setting)
    passes tests/test_b150_fix_s512a.py and tests/test_b150_nn_nan_fill.py."""
    md, meta = _copy_model(fitted, tmp_path / "ok")
    assert meta["nn_nan_fill"]["setting"] == "on"
    PG, g = _step6(md, meta)
    fs = meta.get("feature_schema", {})
    g.feature_names = fs.get("per_seed_feature_names", fs.get("feature_names", []))   # Step 6's own rule
    g.model = S512._ib().load_inference_bundle(str(md), logger=logging.getLogger("s518a")).model   # y_mean/y_std
    g._require_nn_normalisation()          # no raise
    assert g._nan_fill == "train_mean" and g._nan_fill_zero_columns == []
