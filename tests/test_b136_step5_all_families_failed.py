"""B136: Step 5 exits 3 when every model family fails by a real fit failure (owner 2026-12-07 19:44, 2026-12-11 08:20,
2026-12-12 06:44).

Row B136 in docs/TODO_CONSOLIDATED.md; rulings logs/e2e_session/OWNER_RULING_owner_questions_batch2_20261207.txt:10 and
OWNER_RULING_four_track_lanes_20261209.txt:426-430; owner 2026-12-12 06:44 ("exit 3 only for real fit failures; a code
fault in every family exits 1 and stops. F3: every family stopped early because the target has no variance counts as
all-failed (3). F4: single-model mode follows the same rule"); Beta X-B109-LIMITS R1 Q7 (the all-fail regression uses
the real Step 5 exit) and Q8. Built s303a, attacked s305a, fix round s308a.

A family's kind of exit (meta_prediction_optimizer_anti_overfit.py, [B136] blocks):
  fit_failure        exit 3 and an outcome record saying so (Step5FitFailure: no rows to fit, or no finite score)
  degenerate_signal  exit 2 and an outcome record saying so (target with no variance; the compare child's exit 2)
  code_fault         anything else: no record, a damaged record, a record that does not match the exit
Every family that ran failed: 3 when each is fit_failure or degenerate_signal, else 1. A partial failure and a normal
pass are unchanged.

Groups:
  A  the compare runner with stub children (in process).
  K  the child side: where a fit failure is raised, and the record.
  B  the real Step 5 script, real parent and real CPU children.
  C  WATCHER's real run_pipeline with the B109 switch ON in this test only, its Step 5 the real script with WATCHER's
     own argv.
No GPU, no rig, no pipeline launch. Nothing here measures hit rate.
B136_MPO=<path> runs groups A, K and B against another copy (mutant checks).
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MPO_PATH = Path(os.environ.get("B136_MPO") or (REPO / "meta_prediction_optimizer_anti_overfit.py"))
BASE_REV = "c832b4f"          # main before B136 (B94 landed)
FAMILIES = ["neural_net", "lightgbm", "xgboost", "catboost"]
OWN_FILE = {"neural_net": "best_model.pth", "lightgbm": "best_model.txt", "xgboost": "best_model.json",
            "catboost": "best_model.cbm"}
RIN = Path("models") / "reinforcement"
CANON = RIN / "best_model.meta.json"
OLD = 1_700_000_000           # the previous pass's file time (2023), well before any run here
EXIT3 = 3
FIT, DEG, FAULT = "fit_failure", "degenerate_signal", "code_fault"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MPO = _load(MPO_PATH, "b136_mpo_under_test")


def _state():
    """{file: (sha256, mtime)} of every file directly in models/reinforcement."""
    if not RIN.is_dir():
        return {}
    return {p.name: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime)
            for p in sorted(RIN.iterdir()) if p.is_file()}


def _baseline():
    """A previous pass's pair, with an old file time."""
    RIN.mkdir(parents=True, exist_ok=True)
    (RIN / "best_model.cbm").write_bytes(b"previous pass catboost model")
    CANON.write_text(json.dumps({"model_type": "catboost", "training_metrics": {"r2": 0.05}, "feature_schema": {},
                                 "checkpoint_path": str(RIN / "best_model.cbm")}))
    for p in (RIN / "best_model.cbm", CANON):
        os.utime(p, (OLD, OLD))
    return _state()


def _record(family, kind, rc):
    return {"schema": "b136_child_outcome/1", "family": family, "kind": kind, "exit": rc, "reason": "stub"}


def _children(monkeypatch, plan, records=None):
    """plan[family] = returncode. Each child writes its sidecar where the parent says and its own model file into
    models/reinforcement (as the real families do), then exits with its code. records[family]: a kind (its record is
    written as a real child writes it), a dict or str (written as given), or absent (no record)."""
    def fake_run(cmd, env=None, stdout=None, stderr=None, **kw):
        m = cmd[cmd.index("--model-type") + 1]
        RIN.mkdir(parents=True, exist_ok=True)
        Path(env["S88_COMPARE_CHILD_SIDECAR"]).write_text(
            json.dumps({"model_type": m, "training_metrics": {"r2": 0.01 * (FAMILIES.index(m) + 1)}}))
        (RIN / OWN_FILE[m]).write_bytes(f"{m} fit".encode())
        rec = (records or {}).get(m)
        if rec is not None:
            out = Path(env["S88_COMPARE_CHILD_OUTCOME"])
            if rec == "__dir__":
                out.mkdir()
            elif isinstance(rec, str) and rec in (FIT, DEG):
                out.write_text(json.dumps(_record(m, rec, plan[m])))
            else:
                out.write_text(rec if isinstance(rec, str) else json.dumps(rec))
        return subprocess.CompletedProcess(cmd, plan[m])
    monkeypatch.setattr(subprocess, "run", fake_run)


def _compare(tmp_path, monkeypatch, plan, records=None, apply_on=False, baseline=True):
    monkeypatch.chdir(tmp_path)
    before = _baseline() if baseline else {}
    _children(monkeypatch, plan, records)
    extra = {"step2_apply": "on", "step2_config": "c.json"} if apply_on else {}
    rc = MPO._s88_run_compare_models(dict({"survivors": "s.json", "lottery_data": "l.json", "trials": 1}, **extra))
    out = sorted(Path("diagnostics_outputs").glob("compare_models_summary_S88_*.json"))
    assert len(out) == 1
    return rc, json.loads(out[0].read_text()), before


ALL_FIT = {m: 3 for m in FAMILIES}
FIT_RECS = {m: FIT for m in FAMILIES}
ALL_DEG = {m: 2 for m in FAMILIES}
DEG_RECS = {m: DEG for m in FAMILIES}
FIT_DEG = {"neural_net": 3, "lightgbm": 2, "xgboost": 3, "catboost": 2}
FIT_DEG_RECS = {"neural_net": FIT, "lightgbm": DEG, "xgboost": FIT, "catboost": DEG}
ALL_FAULT = {"neural_net": 1, "lightgbm": 2, "xgboost": -9, "catboost": 1}   # no records: code faults
ONE_FAILS = {"neural_net": 0, "lightgbm": 0, "xgboost": 3, "catboost": 0}
ONE_PASSES = {"neural_net": 3, "lightgbm": 3, "xgboost": 0, "catboost": 3}
ALL_PASS = {m: 0 for m in FAMILIES}
APPLY = pytest.mark.parametrize("apply_on", [False, True], ids=["apply_off", "apply_on"])


# --- A: the compare runner ---------------------------------------------------------------------------------------

@APPLY
@pytest.mark.parametrize("plan, recs, kind", [(ALL_FIT, FIT_RECS, None), (ALL_DEG, DEG_RECS, None),
                                              (FIT_DEG, FIT_DEG_RECS, None)], ids=["fit", "degenerate", "fit_and_deg"])
def test_a1_every_family_fit_failure_exits_3_and_leaves_the_previous_pass(tmp_path, monkeypatch, capsys, apply_on,
                                                                          plan, recs, kind):
    rc, s, before = _compare(tmp_path, monkeypatch, plan, recs, apply_on=apply_on)
    assert rc == EXIT3 == MPO.STEP5_ALL_FAMILIES_FAILED_EXIT
    assert s["all_families_failed"] == plan and s["all_families_failed_exit"] == EXIT3 and "incomplete" not in s
    assert {m: k["kind"] for m, k in s["all_families_failed_kinds"].items()} == recs
    assert s["winner_best_effort"] == {"model_type": None, "score": None}
    assert _state() == before        # the previous pass's bytes and file times
    err = capsys.readouterr().err
    assert "[B136] every model family failed" in err and "every one a fit failure" in err and "exit 3" in err
    if apply_on:
        assert s["step2_apply_failed_children"] == plan


@APPLY
def test_a2_every_family_fit_failure_without_a_previous_pass_leaves_nothing(tmp_path, monkeypatch, apply_on):
    rc, s, _ = _compare(tmp_path, monkeypatch, ALL_FIT, FIT_RECS, apply_on=apply_on, baseline=False)
    assert rc == EXIT3 and s["all_families_failed"] == ALL_FIT
    assert _state() == {}


@APPLY
def test_a3_every_family_code_fault_exits_1_and_leaves_the_previous_pass(tmp_path, monkeypatch, capsys, apply_on):
    """Owner 06:44: a code fault in every family exits 1 and stops (WATCHER escalates; no loop-back)."""
    rc, s, before = _compare(tmp_path, monkeypatch, ALL_FAULT, apply_on=apply_on)
    assert rc == 1
    assert s["all_families_failed"] == ALL_FAULT and s["all_families_failed_exit"] == 1
    assert {m: k["kind"] for m, k in s["all_families_failed_kinds"].items()} == {m: FAULT for m in FAMILIES}
    assert all("no outcome record" in k["reason"] for k in s["all_families_failed_kinds"].values())
    assert _state() == before
    err = capsys.readouterr().err
    assert "not every one a fit failure" in err and "exit 1" in err


@APPLY
@pytest.mark.parametrize("fault", ["neural_net", "catboost"])
def test_a4_fit_failures_with_one_code_fault_exit_1(tmp_path, monkeypatch, apply_on, fault):
    """A mix of fit failures and a code fault, no winner: 1."""
    plan = dict(ALL_FIT, **{fault: 1})
    recs = {m: FIT for m in FAMILIES if m != fault}
    rc, s, before = _compare(tmp_path, monkeypatch, plan, recs, apply_on=apply_on)
    assert rc == 1 and s["all_families_failed_exit"] == 1
    assert s["all_families_failed_kinds"][fault]["kind"] == FAULT
    assert _state() == before


BAD = {
    "other_family": lambda m: _record("lightgbm" if m != "lightgbm" else "xgboost", FIT, 3),
    "exit_mismatch": lambda m: _record(m, FIT, 1),        # child exited 3, record says 1
    "kind_vs_exit": lambda m: _record(m, DEG, 3),         # a degenerate record with exit 3
    "unknown_kind": lambda m: _record(m, "tired", 3),
    "old_schema": lambda m: dict(_record(m, FIT, 3), schema="b136_child_outcome/0"),
    "not_a_dict": lambda m: [1, 2],
    "bad_json": lambda m: "{not json",
    "unreadable": lambda m: "__dir__",
}


@pytest.mark.parametrize("bad", sorted(BAD))
def test_a5_a_record_that_does_not_match_is_a_code_fault(tmp_path, monkeypatch, bad):
    """Three families record a fit failure; the fourth exits 3 with a damaged or mismatched record: 1."""
    recs = dict(FIT_RECS, catboost=BAD[bad]("catboost"))
    rc, s, _ = _compare(tmp_path, monkeypatch, ALL_FIT, recs)
    assert rc == 1
    k = s["all_families_failed_kinds"]
    assert k["catboost"]["kind"] == FAULT and all(k[m]["kind"] == FIT for m in FAMILIES if m != "catboost")


def test_a5b_rc2_without_a_record_is_a_code_fault_not_degenerate(tmp_path, monkeypatch):
    """Exit 2 is also argparse refusing the command (attack s305a F1 break 3a): no record, no fit failure."""
    rc, s, _ = _compare(tmp_path, monkeypatch, ALL_DEG)
    assert rc == 1 and {k["kind"] for k in s["all_families_failed_kinds"].values()} == {FAULT}


def test_a6_a_record_there_before_the_child_runs_is_refused(tmp_path, monkeypatch):
    """A record the child did not write is never read: the run stops before that child runs (exit 1 in main)."""
    monkeypatch.chdir(tmp_path)
    _baseline()
    real_mkdir = MPO._s88_safe_mkdir

    def mkdir_and_plant(p):
        real_mkdir(p)
        if Path(p).name == "xgboost":
            (Path(p) / "b136_child_outcome.json").write_text(json.dumps(_record("xgboost", FIT, 3)))
    monkeypatch.setattr(MPO, "_s88_safe_mkdir", mkdir_and_plant)
    _children(monkeypatch, ALL_FIT, FIT_RECS)
    with pytest.raises(RuntimeError, match=r"\[B136\] .*b136_child_outcome.json is there before the xgboost child"):
        MPO._s88_run_compare_models({"survivors": "s.json", "lottery_data": "l.json", "trials": 1})


@pytest.mark.parametrize("plan", [ONE_FAILS, ONE_PASSES], ids=["one_fails", "one_passes"])
def test_a7_partial_failure_apply_off_unchanged(tmp_path, monkeypatch, plan):
    rc, s, _ = _compare(tmp_path, monkeypatch, plan, {m: FIT for m, c in plan.items() if c})
    assert rc == 0
    assert not {"all_families_failed", "all_families_failed_kinds", "all_families_failed_exit"} & set(s)
    win = s["winner_best_effort"]["model_type"]
    assert win is not None and plan[win] == 0
    assert json.loads(CANON.read_text())["model_type"] == win


@pytest.mark.parametrize("plan", [ONE_FAILS, ONE_PASSES], ids=["one_fails", "one_passes"])
def test_a8_partial_failure_apply_on_unchanged(tmp_path, monkeypatch, capsys, plan):
    rc, s, before = _compare(tmp_path, monkeypatch, plan, {m: FIT for m, c in plan.items() if c}, apply_on=True)
    assert rc == 1
    assert not {"all_families_failed", "all_families_failed_kinds", "all_families_failed_exit"} & set(s)
    assert s["step2_apply_failed_children"] == {m: c for m, c in plan.items() if c != 0}
    assert _state() == before
    err = capsys.readouterr().err
    assert "no winner restored" in err and "[B136]" not in err


@APPLY
def test_a9_normal_pass_unchanged(tmp_path, monkeypatch, capsys, apply_on):
    rc, s, _ = _compare(tmp_path, monkeypatch, ALL_PASS, apply_on=apply_on)
    assert rc == 0
    assert not {"all_families_failed", "all_families_failed_kinds", "all_families_failed_exit"} & set(s)
    assert s["winner_best_effort"]["model_type"] == "catboost"      # highest stub r2
    assert json.loads(CANON.read_text())["model_type"] == "catboost"
    assert "[B136]" not in capsys.readouterr().err
    root = Path("models/reinforcement/compare_models", s["run_id"])
    assert not list(root.glob("*/b136_child_outcome.json"))          # nothing new in the family folders


def _eio(monkeypatch, kind, path_end):
    """An EIO on stat or open of `path_end`, once, only in the runner's final stage (after the winner is chosen)."""
    import errno
    fired, real_stat, real_open = [], os.stat, open

    def in_final_stage():
        f = sys._getframe(2)
        while f:
            if f.f_code.co_name == "_s88_run_compare_models":
                return "winner" in f.f_locals
            f = f.f_back
        return False

    def hit(p):
        if not fired and isinstance(p, (str, Path)) and str(p).endswith(path_end) and in_final_stage():
            fired.append(str(p))
            raise OSError(errno.EIO, "Input/output error", str(p))

    def stat(p, *a, **k):
        if kind == "stat":
            hit(p)
        return real_stat(p, *a, **k)

    def opened(p, *a, **k):
        if kind == "open":
            hit(p)
        return real_open(p, *a, **k)
    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr("builtins.open", opened)
    return fired


@pytest.mark.parametrize("kind", ["stat", "open"])
def test_a12_read_error_at_final_baseline_publication_after_every_family_failed(tmp_path, monkeypatch, kind):
    """Beta X-B94-COMPARE R3 Q2 (':61'), owed on row B94 (docs/TODO_CONSOLIDATED.md:314) 'when the all-fail branch
    next changes'; written by attack s305a (F2), folded in by s308a. The error propagates (the real script exits 1,
    never 3), the four outcomes stay recorded, the archived baseline sidecar stays, no canonical sidecar."""
    monkeypatch.chdir(tmp_path)
    _baseline()
    _children(monkeypatch, ALL_FIT, FIT_RECS)
    with monkeypatch.context() as mp:
        fired = _eio(mp, kind, "baseline_backup/best_model.meta.json")
        with pytest.raises(OSError, match="Input/output error"):
            MPO._s88_run_compare_models({"survivors": "s.json", "lottery_data": "l.json", "trials": 1})
        assert fired
    assert not CANON.exists() and not list(RIN.glob("best_model.meta.json*"))
    s = json.loads(next(Path("diagnostics_outputs").glob("compare_models_summary_S88_*.json")).read_text())
    assert sorted(s["models"]) == sorted(FAMILIES) and all(s["models"][m]["returncode"] == 3 for m in FAMILIES)
    assert s["restore_error"]["stage"] == "putting the baseline sidecar back" and "incomplete" in s
    assert "all_families_failed" not in s
    assert next(Path("models/reinforcement/compare_models").glob("S88_*/baseline_backup/best_model.meta.json"))


def test_a10_helpers():
    assert MPO._b136_all_failed({"a": {"returncode": 1}, "b": {"returncode": 2}}) == {"a": 1, "b": 2}
    assert MPO._b136_all_failed({"a": {"returncode": 1}, "b": {"returncode": 0}}) is None
    assert MPO._b136_all_failed({"a": {"returncode": 0}}) is None
    assert MPO._b136_all_failed({}) is None
    ex = MPO._b136_exit_for
    assert ex({"a": {"kind": FIT}, "b": {"kind": DEG}}) == 3
    assert ex({"a": {"kind": FIT}, "b": {"kind": FAULT}}) == 1
    assert ex({"a": {}}) == 1 and ex({}) == 1
    s = {"models": {"a": {"returncode": 3}, "b": {"returncode": 1}}}
    assert MPO._b136_record(s, {"a": {"kind": FIT, "reason": ""}}) == ({"a": 3, "b": 1}, 1)   # b: no kind kept
    assert s["all_families_failed_kinds"]["b"]["kind"] == FAULT
    s = {"models": {"a": {"returncode": 0}}}
    assert MPO._b136_record(s, {}) is None and s == {"models": {"a": {"returncode": 0}}}


def test_a11_code_matches_the_shipped_watcher_policy():
    """Attack s305a F5: the code lives in Step 5 and in watcher_policies.json (owner-landed); they must agree, and the
    child's fit-failure exit is the same code (single-model mode exits it directly)."""
    section = json.loads((REPO / "watcher_policies.json").read_text())["step1_loopback"]
    assert section["step5_all_families_failed_exit_code"] == MPO.STEP5_ALL_FAMILIES_FAILED_EXIT == EXIT3
    assert MPO.B136_FIT_KINDS == {FIT: EXIT3, DEG: 2}
    # WATCHER refuses 1 and 2 for this code (they already mean a refusal): the kinds above cannot collide with it
    src = (REPO / "agents" / "watcher_agent.py").read_text()
    assert 'if out["step5_all_families_failed_exit_code"] in (1, 2):' in src


# --- K: the child side ---------------------------------------------------------------------------------------------

def test_k1_rows_check():
    MPO._b136_check_fit_rows("x", [1], [1])
    MPO._b136_check_fit_rows("x", None, None)
    for tr, vl in (([], [1]), ([1], []), ([], [])):
        with pytest.raises(MPO.Step5FitFailure, match="no rows to fit"):
            MPO._b136_check_fit_rows("x", tr, vl)
    assert issubclass(MPO.Step5FitFailure, RuntimeError)


@pytest.mark.parametrize("family", FAMILIES)
def test_k2_trainer_with_an_empty_split_is_a_fit_failure(family):
    import numpy as np
    t = MPO.MultiModelTrainer.__new__(MPO.MultiModelTrainer)
    e = np.zeros((0, 2), dtype=np.float32)
    with pytest.raises(MPO.Step5FitFailure, match=f"{family}: no rows to fit"):
        t.train_model(family, e, e[:, 0], np.zeros((2, 2)), np.zeros(2))
    with pytest.raises(ValueError, match="Unknown model type") as ei:   # a code fault stays a code fault
        t.train_model("nope", e, e[:, 0], e, e[:, 0])
    assert not isinstance(ei.value, MPO.Step5FitFailure)


@pytest.mark.parametrize("fn", ["_run_nn_via_subprocess", "_run_nn_optuna_trial"])
def test_k3_nn_paths_with_an_empty_split_are_fit_failures(fn):
    import numpy as np
    o = MPO.AntiOverfitMetaOptimizer.__new__(MPO.AntiOverfitMetaOptimizer)
    o._export_split_npz = lambda *a, **k: pytest.fail("exported before the rows were checked")
    e = np.zeros((0, 2))
    args = (e, e[:, 0], np.zeros((2, 2)), np.zeros(2)) + (() if fn == "_run_nn_via_subprocess" else ({}, 0, 0))
    with pytest.raises(MPO.Step5FitFailure, match="neural_net: no rows to fit"):
        getattr(o, fn)(*args)


def test_k3b_nn_score_not_finite_is_a_fit_failure(tmp_path, monkeypatch):
    """B94 Q3's refusal of a worker line without a finite r2 is a fit failure (still a RuntimeError)."""
    import logging
    import numpy as np

    def fake_run(cmd, **kw):
        Path(cmd[cmd.index("--model-output-dir") + 1], "neural_net_trial-1.pth").write_bytes(b"stub")
        line = json.dumps({"train_mse": 1.0, "val_mse": 1.0, "normalize_features": True, "use_leaky_relu": True,
                           "checkpoint_validated": True, "scaler_shape": [2], "r2": float("nan")})
        return subprocess.CompletedProcess(cmd, 0, stdout=line + "\n", stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    o = MPO.AntiOverfitMetaOptimizer.__new__(MPO.AntiOverfitMetaOptimizer)
    o.output_dir, o.logger = str(tmp_path), logging.getLogger("b136")
    (tmp_path / "split.npz").write_bytes(b"")
    o._export_split_npz = lambda *a, **k: str(tmp_path / "split.npz")
    x = np.zeros((4, 2))
    with pytest.raises(MPO.Step5FitFailure, match="no finite numeric r2"):
        o._run_nn_via_subprocess(x, x[:, 0], x, x[:, 0], hyperparameters={"n_layers": 3})


@pytest.mark.parametrize("err, fit", [("fit", True), ("fault", False)])
def test_k3c_nn_single_shot_wrapper_keeps_the_kind(err, fit):
    """_run_single_model re-raises an NN subprocess failure under its own text; a fit failure stays one."""
    import logging
    import numpy as np
    o = MPO.AntiOverfitMetaOptimizer.__new__(MPO.AntiOverfitMetaOptimizer)
    o.logger, o.model_type, o.n_trials_total = logging.getLogger("b136"), "neural_net", 1
    o.X_train_val, o.y_train_val = np.zeros((10, 2)), np.arange(10.0)

    def boom(*a, **k):
        raise (MPO.Step5FitFailure("nan fit") if err == "fit" else RuntimeError("import broke"))
    o._run_nn_via_subprocess = boom
    with pytest.raises(RuntimeError, match=r"\[CAT-B 2.1\] NN subprocess failed") as ei:
        o._run_single_model()
    assert isinstance(ei.value, MPO.Step5FitFailure) is fit


def test_k4_survivors_file_with_no_rows_is_a_fit_failure_other_damage_is_not(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("[]")
    with pytest.raises(MPO.Step5FitFailure, match="no rows; nothing to fit"):
        MPO.get_feature_schema_from_data(str(p))
    p.write_text('[{"seed": 1}]')                                       # rows, but no features: not a fit failure
    with pytest.raises(ValueError, match="No valid survivor with features found") as ei:
        MPO.get_feature_schema_from_data(str(p))
    assert not isinstance(ei.value, MPO.Step5FitFailure)


def test_k4b_no_ijson_fallback_same_rule(tmp_path, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_ijson(name, *a, **k):
        if name == "ijson":
            raise ImportError("no ijson")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_ijson)
    p = tmp_path / "s.json"
    p.write_text("[]")
    with pytest.raises(MPO.Step5FitFailure):
        MPO.get_feature_schema_from_data(str(p))


def test_k5_outcome_record(tmp_path, monkeypatch):
    out = tmp_path / "rec.json"
    monkeypatch.delenv("S88_COMPARE_MODELS_CHILD", raising=False)
    monkeypatch.setenv("S88_COMPARE_CHILD_OUTCOME", str(out))
    assert MPO._b136_write_child_outcome(FIT, "xgboost", "r", 3) and not out.exists()   # not a compare child
    monkeypatch.setenv("S88_COMPARE_MODELS_CHILD", "1")
    assert MPO._b136_write_child_outcome(FIT, "xgboost", "r" * 900, 3)
    rec = json.loads(out.read_text())
    assert rec == {"schema": "b136_child_outcome/1", "family": "xgboost", "kind": FIT, "exit": 3, "reason": "r" * 500}
    assert MPO._b136_read_child_outcome(str(out), "xgboost", 3) == (FIT, "r" * 500)
    assert not list(tmp_path.glob("rec.json.tmp.*"))
    monkeypatch.setenv("S88_COMPARE_CHILD_OUTCOME", str(tmp_path / "no_such_dir" / "rec.json"))
    assert MPO._b136_write_child_outcome(FIT, "xgboost", "r", 3) is False
    assert MPO._b136_read_child_outcome(str(tmp_path / "none.json"), "x", 1) == (FAULT, "rc 1, no outcome record")


# --- B: the real Step 5 script, real children ----------------------------------------------------------------------

def _rows(n, constant=False, target=True, every=None):
    """[s311a] target=False: no row carries holdout_quality; every=k: every k-th row lacks it (the others have it)."""
    import random
    r = random.Random(7)
    out = []
    for i in range(n):
        f = {"f1": r.random(), "f2": r.random()}
        if target and not (every and i % every == 0):
            f["holdout_quality"] = 0.0 if constant else r.random()
        out.append({"seed": i, "features": f})
    return json.dumps(out)


SURVIVORS = {
    "empty": "[]",                         # no rows: fit failure
    "tiny": _rows(3),                      # 3 rows: the train split is empty: fit failure
    "degenerate": _rows(40, constant=True),  # target with no variance: degenerate signal
    # rows the trainer cannot read: code fault. [s311a] each row carries the target at the top level, so the input
    # check before the families passes and every family meets the fault itself (rows with no target at all are I1)
    "no_features": '[{"seed": 1, "holdout_quality": 0.1}, {"seed": 2, "holdout_quality": 0.5}]',
    "no_target": _rows(60, target=False),   # [s311a] the target field missing on every row: input fault, exit 1
}


def _real_inputs(d: Path, survivors="[]"):
    (d / "survivors_with_scores.json").write_text(survivors)
    (d / "train_history.json").write_text("[1, 2, 3]")   # [R1-6] a positive draw count
    (d / "holdout_history.json").write_text("[0]")


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("S88_", "TFM_"))}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", **extra)
    return env


def _step5(d, *args, env=None):
    return subprocess.run([sys.executable, "-B", str(MPO_PATH), "--survivors", "survivors_with_scores.json",
                           "--lottery-data", "train_history.json", "--trials", "1",
                           "--output-dir", "models/reinforcement", *args],
                          cwd=str(d), env=env or _env(), capture_output=True, text=True, timeout=600)


@pytest.mark.parametrize("case, want, kind", [("empty", 3, FIT), ("degenerate", 3, DEG), ("no_features", 1, FAULT)])
def test_b1_real_compare(tmp_path, monkeypatch, case, want, kind):
    monkeypatch.chdir(tmp_path)
    _real_inputs(tmp_path, SURVIVORS[case])
    before = _baseline()
    p = _step5(tmp_path, "--compare-models")
    out = p.stdout + p.stderr
    assert p.returncode == want, out[-3000:]
    s = json.loads(next(Path("diagnostics_outputs").glob("compare_models_summary_S88_*.json")).read_text())
    assert {m: k["kind"] for m, k in s["all_families_failed_kinds"].items()} == {m: kind for m in FAMILIES}
    assert s["all_families_failed_exit"] == want
    if case == "empty":
        assert out.count("fit failure: [B136] No valid survivor with features found") == 4
    if case == "no_features":
        assert out.count("ValueError: No valid survivor with features found") == 4 and "fit failure:" not in out
    assert _state() == before


@pytest.mark.parametrize("case, want", [("empty", 3), ("tiny", 3), ("degenerate", 3), ("no_features", 1)])
def test_b2_real_single_model(tmp_path, case, want):
    """F4: single-model mode follows the same rule (WATCHER may run Step 5 without compare,
    agent_manifests/reinforcement.json:68-70)."""
    _real_inputs(tmp_path, SURVIVORS[case])
    p = _step5(tmp_path, "--model-type", "catboost")
    assert p.returncode == want, (p.stdout + p.stderr)[-3000:]
    assert not (tmp_path / "models/reinforcement/b136_child_outcome.json").exists()


def test_b3_real_single_model_command_refused_is_not_3(tmp_path):
    _real_inputs(tmp_path, SURVIVORS["tiny"])
    p = _step5(tmp_path, "--model-type", "catboost", "--no-such-flag")
    assert p.returncode == 2 and "unrecognized arguments" in p.stderr


@pytest.mark.parametrize("case, want", [("tiny", 3), ("degenerate", 2)])
def test_b4_real_compare_child_records_its_kind(tmp_path, case, want):
    _real_inputs(tmp_path, SURVIVORS[case])
    rec = tmp_path / "rec.json"
    p = _step5(tmp_path, "--model-type", "catboost",
               env=_env(S88_COMPARE_MODELS_CHILD="1", S88_COMPARE_CHILD_OUTCOME=str(rec),
                        S88_COMPARE_CHILD_SIDECAR=str(tmp_path / "side.json")))
    assert p.returncode == want, (p.stdout + p.stderr)[-3000:]
    assert MPO._b136_read_child_outcome(str(rec), "catboost", want)[0] == (FIT if want == 3 else DEG)


@pytest.mark.parametrize("case", ["tiny", "degenerate"])
def test_b5_real_compare_child_that_cannot_record_exits_1(tmp_path, case):
    _real_inputs(tmp_path, SURVIVORS[case])
    p = _step5(tmp_path, "--model-type", "catboost",
               env=_env(S88_COMPARE_MODELS_CHILD="1", S88_COMPARE_CHILD_OUTCOME=str(tmp_path / "gone" / "r.json"),
                        S88_COMPARE_CHILD_SIDECAR=str(tmp_path / "side.json")))
    assert p.returncode == 1 and "could not write the outcome record" in p.stderr


# --- I: input and command faults, refused before any family runs (s311a; owner 2026-12-12 08:00) ------------------
# "2. B136 A1: target field missing on every row -> exit 1, naming the field; no 0.0 fill. 3. B136: empty survivors
# list -> 3; a missing or unreadable survivors file -> 1." Attack s310a A1, A3 (06:44 rule: a code fault exits 1).

REFUSED = "ERROR: [B136] Step 5 refused before any family ran: "
BAD_FILES = {                              # name -> (file text or None for no file, words in the message)
    "missing": (None, "cannot be read as JSON: FileNotFoundError"),
    "not_json": ("this is not json", "cannot be read as JSON: IncompleteJSONError"),
    "zero_bytes": ("", "cannot be read as JSON"),
    "a_dict": ('{"seed": 1, "features": {"holdout_quality": 0.5}}', "is not a JSON list (starts with start_map)"),
    "a_string": ('"rows"', "is not a JSON list (starts with string)"),
    "no_target": (SURVIVORS["no_target"], "target field 'holdout_quality' is missing from every one of the 60"),
}


def _no_family_ran(d: Path, p):
    """nothing of a family: no compare summary, no family folder, no child record, nothing in models/"""
    out = p.stdout + p.stderr
    assert "Mode:" not in out and ": fit failure:" not in out, out[-2000:]   # no family's "<family>: fit failure:"
    assert not list(d.glob("diagnostics_outputs/compare_models_summary_S88_*.json"))
    assert not list(d.rglob("b136_child_outcome.json*")) and not (d / "models").exists()


@pytest.mark.parametrize("mode", [["--model-type", "xgboost"], ["--compare-models"]], ids=["single", "compare"])
@pytest.mark.parametrize("case", sorted(BAD_FILES))
def test_i1_missing_unreadable_wrong_type_or_no_target_exits_1_before_any_family(tmp_path, case, mode):
    text, words = BAD_FILES[case]
    _real_inputs(tmp_path)
    if text is None:
        (tmp_path / "survivors_with_scores.json").unlink()
    else:
        (tmp_path / "survivors_with_scores.json").write_text(text)
    p = _step5(tmp_path, *mode)
    assert p.returncode == 1, (p.stdout + p.stderr)[-2000:]
    line, = [l for l in p.stderr.splitlines() if l.startswith(REFUSED)]
    assert words in line, line
    _no_family_ran(tmp_path, p)


@pytest.mark.parametrize("value", ["1.0", "0", "-0.2", "1.5", "nan"])
@pytest.mark.parametrize("mode", [["--model-type", "xgboost"], ["--compare-models"]], ids=["single", "compare"])
def test_i3_bad_test_holdout_exits_1_before_any_family(tmp_path, value, mode):
    """Attack s310a A3: --test-holdout 1.0 gave 3 (an empty train split read as a fit failure). A value outside (0, 1)
    is a command fault: 1, before any family. On c832b4f, 1.0 and 0 gave exit 0 with a model published."""
    _real_inputs(tmp_path, _rows(60))
    p = _step5(tmp_path, *mode, "--test-holdout", value)
    assert p.returncode == 1, (p.stdout + p.stderr)[-2000:]
    line, = [l for l in p.stderr.splitlines() if l.startswith(REFUSED)]
    assert "--test-holdout" in line and "outside (0, 1)" in line
    _no_family_ran(tmp_path, p)


def test_i4_partial_missing_target_now_refused(tmp_path):
    """[s324a, owner 12-12 09:38] target missing on some rows only: was filled with 0.0 silently (s311a pinned exit 0);
    now exit 1 before any family, the field and the count named. Selfplay's zero-fill: test_j6."""
    _real_inputs(tmp_path, _rows(60, every=2))
    p = _step5(tmp_path, "--model-type", "xgboost")
    assert p.returncode == 1, (p.stdout + p.stderr)[-2000:]
    line, = [l for l in p.stderr.splitlines() if l.startswith(REFUSED)]
    assert "target field 'holdout_quality' is missing from 30 of the 60 survivor rows (30 absent)" in line, line
    _no_family_ran(tmp_path, p)


@pytest.mark.parametrize("no_ijson", [False, True], ids=["ijson", "no_ijson"])
def test_i5_input_fault_helper(tmp_path, monkeypatch, no_ijson):
    if no_ijson:
        import builtins
        real_import = builtins.__import__

        def blocked(name, *a, **k):
            if name == "ijson":
                raise ImportError("no ijson")
            return real_import(name, *a, **k)
        monkeypatch.setattr(builtins, "__import__", blocked)
    f = tmp_path / "s.json"
    chk = lambda text, th=0.2: (f.write_text(text) if text is not None else None, MPO._b136_input_fault(str(f), th))[1]
    assert MPO._b136_input_fault(str(tmp_path / "none.json"), 0.2).startswith("survivors file")
    assert chk("[]") is None                                                       # empty list: left to K-a (3)
    assert chk(SURVIVORS["tiny"]) is None                                         # 3 rows: left to the fit path
    assert "missing from 3 of the 6 survivor rows (3 absent)" in chk(_rows(6, every=2))   # [s324a] some rows: refused
    assert chk('[{"seed": 1, "holdout_quality": 0.3}]') is None                   # top-level target counts
    assert "row 0 has 'features' of type NoneType" in chk('[{"seed": 1, "features": null, "holdout_quality": 0.3}]')
    assert "missing from 2 of the 3 survivor rows (1 absent, 1 null)" in chk(        # [s324a] null counts as missing
        '[{"features": {"holdout_quality": 0.1}}, {"features": {}}, {"features": {"holdout_quality": null}}]')
    assert "missing from every one of the 2 survivor rows (0 absent, 2 null)" in chk(
        '[{"holdout_quality": null}, {"features": {"holdout_quality": null}, "holdout_quality": 0.5}]')
    assert "row 1 has 'features' of type list" in chk('[{"holdout_quality": 0.3}, {"features": [1, 2]}]')
    assert "missing from 1 of the 2 survivor rows (0 absent, 1 not a JSON object)" in chk('[{"holdout_quality": 1}, 7]')
    assert "not a JSON list" in chk('{"a": 1}') and "not a JSON list" in chk("3")
    assert "cannot be read as JSON" in chk("[1, 2")
    assert "missing from every one of the 2 survivor rows" in chk('[{"seed": 1, "features": {"f": 1}}, 7]')
    assert "missing from every one of the 1 survivor rows" in chk('[{"seed": 1, "features": {"hq": 1}}]')
    for th in (0.0, 1.0, -1, 2, float("nan"), "x", None):
        assert "outside (0, 1)" in chk("[]", th), th
    for th in (0.01, 0.2, 0.99):
        assert chk("[]", th) is None


def test_i6_degenerate_sidecar_records_the_exit_used(tmp_path):
    """Attack s310a A2: single-model degenerate exits 3 and its sidecar now says 3 (it said 2)."""
    _real_inputs(tmp_path, SURVIVORS["degenerate"])
    p = _step5(tmp_path, "--model-type", "xgboost")
    side = json.loads((tmp_path / CANON).read_text())
    assert p.returncode == 3 == side["agent_metadata"]["exit_code"], (side["agent_metadata"], p.returncode)
    assert side["agent_metadata"]["outcome"] == "DEGENERATE_SIGNAL"


def test_i6b_compare_child_degenerate_sidecar_still_2(tmp_path):
    _real_inputs(tmp_path, SURVIVORS["degenerate"])
    side = tmp_path / "side.json"
    p = _step5(tmp_path, "--model-type", "xgboost",
               env=_env(S88_COMPARE_MODELS_CHILD="1", S88_COMPARE_CHILD_OUTCOME=str(tmp_path / "rec.json"),
                        S88_COMPARE_CHILD_SIDECAR=str(side)))
    assert p.returncode == 2, (p.stdout + p.stderr)[-2000:]
    assert json.loads(side.read_text())["agent_metadata"]["exit_code"] == 2


def test_i7_degenerate_exit_helper(monkeypatch):
    monkeypatch.delenv("S88_COMPARE_MODELS_CHILD", raising=False)
    assert MPO._b136_degenerate_exit() == EXIT3
    monkeypatch.setenv("S88_COMPARE_MODELS_CHILD", "1")
    assert MPO._b136_degenerate_exit() == 2


@pytest.mark.parametrize("line, fit", [({"val_r2_renamed": 0.1}, False), ({"r2": None}, True), ({"r2": "0.1"}, True)],
                         ids=["no_r2_key", "r2_null", "r2_string"])
def test_i8_nn_metrics_line_without_r2_key_is_a_code_fault(tmp_path, monkeypatch, line, fit):
    """Attack s310a A4: no 'r2' key at all is a contract fault between train_single_trial.py and this parent (a plain
    RuntimeError, exit 1); an r2 that is there but not a finite number stays a fit failure (B94 Q3, K-d)."""
    import logging
    import numpy as np

    def fake_run(cmd, **kw):
        Path(cmd[cmd.index("--model-output-dir") + 1], "neural_net_trial-1.pth").write_bytes(b"stub")
        rec = {"train_mse": 1.0, "val_mse": 1.0, "normalize_features": True, "use_leaky_relu": True,
               "checkpoint_validated": True, "scaler_shape": [2], **line}
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(rec) + "\n", stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    o = MPO.AntiOverfitMetaOptimizer.__new__(MPO.AntiOverfitMetaOptimizer)
    o.output_dir, o.logger = str(tmp_path), logging.getLogger("b136")
    (tmp_path / "split.npz").write_bytes(b"")
    o._export_split_npz = lambda *a, **k: str(tmp_path / "split.npz")
    x = np.zeros((4, 2))
    with pytest.raises(RuntimeError, match="no finite numeric r2") as ei:
        o._run_nn_via_subprocess(x, x[:, 0], x, x[:, 0], hyperparameters={"n_layers": 3})
    assert isinstance(ei.value, MPO.Step5FitFailure) is fit


# --- J: s324a, owner 2026-12-12 09:38 ("B136 partly missing target: Step 5 refuses with exit 1 when any row lacks it,
# naming the field and the count. Selfplay keeps its zero-fill.") and attack s317a B1, B2, B3 -------------------------

_NO_FEAT = object()


def _rows_j(n, absent=(), nulls=(), feat=_NO_FEAT):
    import random
    r = random.Random(11)
    out = []
    for i in range(n):
        f = {"f1": r.random(), "f2": r.random()}
        if i in nulls:
            f["holdout_quality"] = None
        elif i not in absent:
            f["holdout_quality"] = r.random()
        row = {"seed": i, "features": f}
        if feat is not _NO_FEAT and i == n - 1:
            row = {"seed": i, "features": feat, "holdout_quality": 0.5}
        out.append(row)
    return json.dumps(out)


MODES = pytest.mark.parametrize("mode", [["--model-type", "xgboost"], ["--compare-models"]], ids=["single", "compare"])


@MODES
@pytest.mark.parametrize("absent, words", [({37}, "1 of the 100 survivor rows (1 absent)"),
                                           (set(range(0, 100, 10)), "10 of the 100 survivor rows (10 absent)"),
                                           (set(range(1, 100)), "99 of the 100 survivor rows (99 absent)")],
                         ids=["one_row", "every_10th", "all_but_row_0"])
def test_j1_any_row_without_the_target_exits_1_naming_field_and_count(tmp_path, mode, absent, words):
    _real_inputs(tmp_path, _rows_j(100, absent=absent))
    p = _step5(tmp_path, *mode)
    assert p.returncode == 1, (p.stdout + p.stderr)[-2000:]
    line, = [l for l in p.stderr.splitlines() if l.startswith(REFUSED)]
    assert f"target field 'holdout_quality' is missing from {words}" in line and "does not fill it with 0.0" in line
    _no_family_ran(tmp_path, p)


@MODES
@pytest.mark.parametrize("nulls, absent, words", [
    (set(range(100)), set(), "every one of the 100 survivor rows (0 absent, 100 null)"),       # s317a B1
    ({37}, set(), "1 of the 100 survivor rows (0 absent, 1 null)"),                           # s317a R2
    ({5, 6}, {7, 8, 9}, "5 of the 100 survivor rows (3 absent, 2 null)")],
    ids=["null_every_row", "one_null", "null_and_absent"])
def test_j2_null_target_counts_as_missing(tmp_path, mode, nulls, absent, words):
    """s317a B1 (owner 2026-12-12 10:27: "yes, a null target counts as missing (exit 1), as you built it"): null =
    missing, exit 1, not the no-variance exit 3 (a loop-back with B109 on). B136_NULL_TARGET_IS_MISSING flips it (test_j3)."""
    _real_inputs(tmp_path, _rows_j(100, absent=absent, nulls=nulls))
    p = _step5(tmp_path, *mode)
    assert p.returncode == 1, (p.stdout + p.stderr)[-2000:]
    line, = [l for l in p.stderr.splitlines() if l.startswith(REFUSED)]
    assert f"'holdout_quality' is missing from {words}" in line, line
    _no_family_ran(tmp_path, p)


def test_j3_null_switch_is_one_constant(tmp_path, monkeypatch):
    """B136_NULL_TARGET_IS_MISSING = False: a null target is the loader's business again (the s311a behaviour);
    an absent one is still refused."""
    f = tmp_path / "s.json"
    assert MPO.B136_NULL_TARGET_IS_MISSING is True
    f.write_text(_rows_j(20, nulls=set(range(20))))
    assert "(0 absent, 20 null)" in MPO._b136_input_fault(str(f), 0.2)
    monkeypatch.setattr(MPO, "B136_NULL_TARGET_IS_MISSING", False)
    assert MPO._b136_input_fault(str(f), 0.2) is None
    f.write_text(_rows_j(20, nulls={1}, absent={2}))
    assert "missing from 1 of the 20 survivor rows (1 absent)" in MPO._b136_input_fault(str(f), 0.2)


@MODES
@pytest.mark.parametrize("value", ["0.001", "0.0099"])
def test_j4_test_holdout_that_leaves_an_empty_test_split_exits_1(tmp_path, mode, value):
    """s317a B2: int(100 * value) = 0, so the test split is empty, like 0 (refused by s311a). Exit 1 before any family."""
    _real_inputs(tmp_path, _rows_j(100))
    p = _step5(tmp_path, *mode, "--test-holdout", value)
    assert p.returncode == 1, (p.stdout + p.stderr)[-2000:]
    line, = [l for l in p.stderr.splitlines() if l.startswith(REFUSED)]
    assert f"--test-holdout {float(value)!r} leaves an empty test split on 100 survivor rows" in line, line
    _no_family_ran(tmp_path, p)


def test_j4b_empty_split_rule_helper(tmp_path):
    """A window of 5 rows or fewer cannot be split by any value (A5: the fit path, exit 3), so an empty test split
    there is not the command's fault; from 6 rows a value giving >= 1 test row exists."""
    assert [MPO._b136_split_can_work(n) for n in range(0, 8)] == [False] * 6 + [True] * 2
    f = tmp_path / "s.json"
    for n, th, refused in [(100, 0.01, False), (100, 0.0099, True), (6, 0.16, True), (6, 0.17, False),
                           (5, 0.1, False), (3, 0.2, False), (4, 0.2, False), (60, 0.2, False)]:
        f.write_text(_rows_j(n))
        got = MPO._b136_input_fault(str(f), th)
        assert (got is not None and "empty test split" in got) is refused and (refused or got is None), (n, th, got)


@MODES
@pytest.mark.parametrize("feat, kind", [(5, "int"), ([0.1, 0.2], "list"), (None, "NoneType"), ("x", "str")],
                         ids=["int", "list", "null", "string"])
def test_j5_malformed_features_gets_the_b136_message_not_a_traceback(tmp_path, mode, feat, kind):
    """s317a B3: a row whose 'features' is not an object: exit 1 through the [B136] refusal, no traceback."""
    _real_inputs(tmp_path, _rows_j(20, feat=feat))
    p = _step5(tmp_path, *mode)
    assert p.returncode == 1 and "Traceback" not in p.stderr, (p.stdout + p.stderr)[-2000:]
    line, = [l for l in p.stderr.splitlines() if l.startswith(REFUSED)]
    assert f"survivor row 19 has 'features' of type {kind}, not an object" in line, line
    _no_family_ran(tmp_path, p)


def _func_src(text, name):
    import ast
    node = next(n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(text, node)


# [B150 amendment, owner 2026-12-20 3:48 PM item 2, j6 (a)] The only change allowed in the body of
# load_survivors_with_features since c832b4f: B150 (ii)'s fallback (ijson stops on a NaN/Infinity token, so the whole
# file is read again with json, as the no-ijson path reads it). Each entry is (lines at c832b4f, lines now). Each old
# block must occur exactly once in the c832b4f body; the c832b4f body with these edits applied must equal the current
# body byte for byte. Any other change to the body turns j6 red.
_J6_B150_READ_LOOP = [
    "        with open(survivors_file, 'rb') as f:\n",
    "            parser = ijson.items(f, 'item')\n",
    "            for item in parser:\n",
    "                if isinstance(item, dict):\n",
    "                    seeds.append(item.get('seed', 0))\n",
    "                    \n",
    "                    # Extract features in order\n",
    "                    features = item.get('features', {})\n",
    "                    feature_vector = [features.get(fn, 0.0) for fn in feature_names]\n",
    "                    X_list.append(feature_vector)\n",
    "                    \n",
    "                    # Extract target\n",
    "                    if target_field in features:\n",
    "                        y_list.append(features[target_field])\n",
    "                    elif target_field in item:\n",
    "                        y_list.append(item[target_field])\n",
    "                    else:\n",
    "                        y_list.append(0.0)\n",
]
J6_B150_FALLBACK_EDITS = [
    # ijson is imported first; a missing ijson goes to the json path as before
    (["    # Load data\n",
      "    try:\n",
      "        import ijson\n",
      "        \n"],
     ["    # Load data\n",
      "    data = None\n",
      "    try:\n",
      "        import ijson\n",
      "    except ImportError:\n",
      "        ijson = None\n",
      "    if ijson is not None:\n"]),
    # the ijson read loop, unchanged except one more indent level inside try, and its except clause
    (_J6_B150_READ_LOOP,
     ["        try:\n"] + ["    " + line for line in _J6_B150_READ_LOOP] +
     ["        except (ValueError, ijson.JSONError):\n",
      "            # [B150 r2 (ii)] ijson refuses NaN/Infinity tokens (every backend, ijson 3.4): the whole file is read\n",
      "            # again as the no-ijson path reads it, so both read paths give the same rows\n",
      "            X_list = y_list = seeds = None   # the partial ijson rows are freed before the second read\n",
      "            data = _b150_json_rows(survivors_file)\n"]),
    # the arrays are built from the ijson rows only when ijson read the whole file; json.load moves to _b150_json_rows
    (["        X = np.array(X_list, dtype=np.float32)\n",
      "        y = np.array(y_list, dtype=np.float32)\n",
      "        \n",
      "    except ImportError:\n",
      "        # Fallback to full load\n",
      "        with open(survivors_file) as f:\n",
      "            data = json.load(f)\n",
      "        \n"],
     ["        if data is None:\n",
      "            X = np.array(X_list, dtype=np.float32)\n",
      "            y = np.array(y_list, dtype=np.float32)\n",
      "    else:\n",
      "        # Fallback to full load\n",
      "        data = _b150_json_rows(survivors_file)   # the same json.load(f) as before\n",
      "    if data is not None:\n"]),
]


def _j6_apply_b150_edits(base_body):
    """The c832b4f body with exactly the B150 fallback edits applied (each old block found exactly once)."""
    lines = base_body.splitlines(True)
    for old, new in J6_B150_FALLBACK_EDITS:
        at = [i for i in range(len(lines) - len(old) + 1) if lines[i:i + len(old)] == old]
        assert len(at) == 1, f"B150 edit anchor found {len(at)} times in the {BASE_REV} body: {old[0]!r}"
        lines[at[0]:at[0] + len(old)] = new
    return "".join(lines)


# [B150 r3b, owner 2026-12-20 6:48 PM item 2, G1 (attack s496a)] B150 moved the loader's json read (c832b4f, inside
# the frozen body: "with open(survivors_file) as f: / data = json.load(f)") into the module function _b150_json_rows,
# outside the body. j6 freezes that function too, byte for byte, as it stands in B150: the same open and json.load as
# c832b4f's inline read, and nothing else.
J6_B150_JSON_ROWS_SRC = (
    "def _b150_json_rows(survivors_file):\n"
    '    """[B150 r2 (ii)] the plain-json read of the scored file (accepts NaN, Infinity, -Infinity), used when ijson is\n'
    "    missing and, since round 2, when ijson cannot parse the file (it refuses those tokens): both read paths then\n"
    '    give the same rows."""\n'
    "    with open(survivors_file) as f:\n"
    "        return json.load(f)"
)


def _j6_freeze_problems(selfplay_text, mpo_text):
    """j6's byte freeze on the given file texts; a list of messages, empty when it holds. survivors_to_xy_step5 equals
    c832b4f; load_survivors_with_features equals c832b4f plus exactly J6_B150_FALLBACK_EDITS; _b150_json_rows equals
    J6_B150_JSON_ROWS_SRC."""
    out = []
    for path, name, here in [("selfplay_orchestrator.py", "survivors_to_xy_step5", selfplay_text),
                             ("meta_prediction_optimizer_anti_overfit.py", "load_survivors_with_features", mpo_text)]:
        base = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_REV}:{path}"], capture_output=True,
                              check=True, text=True).stdout
        want = _func_src(base, name)
        if name == "load_survivors_with_features":
            want = _j6_apply_b150_edits(want)
        if _func_src(here, name) != want:
            out.append(f"{path}:{name} changed since {BASE_REV}"
                       + (" beyond the allowed B150 lines" if name == "load_survivors_with_features" else ""))
    try:
        got = _func_src(mpo_text, "_b150_json_rows")
    except StopIteration:
        got = None
    if got != J6_B150_JSON_ROWS_SRC:
        out.append("meta_prediction_optimizer_anti_overfit.py:_b150_json_rows (the json read B150 moved out of the "
                   "loader body) changed" + (" (missing)" if got is None else ""))
    return out


def test_j6_selfplay_and_the_loader_keep_their_zero_fill(tmp_path):
    """Owner 09:38 "Selfplay keeps its zero-fill." Selfplay's caller: SelfplayOrchestrator._survivors_to_xy
    (selfplay_orchestrator.py, input_profile 'step5') -> survivors_to_xy_step5 (fill: 'y_list.append(0.0)'); the
    Step 5 loader load_survivors_with_features (its two fills) is what selfplay mirrors (Beta X-SELFPLAY-NN R1 :62,
    tests/test_selfplay_nn.py gate_xy_step5). survivors_to_xy_step5 is byte-identical to c832b4f;
    load_survivors_with_features is byte-identical to c832b4f plus exactly J6_B150_FALLBACK_EDITS (owner 2026-12-20
    3:48 PM item 2: only the byte freeze is loosened, to allow exactly the B150 fallback lines). Both still fill an
    absent target with 0.0 and agree on X and y. _b150_json_rows, where B150 moved the json read, is frozen too
    (J6_B150_JSON_ROWS_SRC), and the json read paths (ijson blocked; ijson stopped by a NaN token, then the fallback)
    must give selfplay's X and y as well (G1, owner 2026-12-20 6:48 PM item 2)."""
    from unittest import mock
    import numpy as np
    import selfplay_orchestrator as so
    problems = _j6_freeze_problems((REPO / "selfplay_orchestrator.py").read_text(), MPO_PATH.read_text())
    assert not problems, "; ".join(problems)
    rows = json.loads(_rows_j(20, absent={3, 7}))
    f = tmp_path / "s.json"
    f.write_text(json.dumps(rows))
    X, y, _, _ = MPO.load_survivors_with_features(str(f))
    Xs, ys, _ = so.survivors_to_xy_step5(rows)
    assert y[3] == 0.0 and y[7] == 0.0 and np.count_nonzero(y) == 18
    assert np.array_equal(y, ys) and np.array_equal(X, Xs)
    assert "missing from 2 of the 20" in MPO._b136_input_fault(str(f), 0.2)   # Step 5's main() refuses the same file
    # [G1] the json read paths: the same rows with one NaN token (a feature, not the target), read with ijson (it
    # stops on the token; the B150 fallback reads the file again through _b150_json_rows) and with ijson blocked;
    # the file without the token, with ijson blocked. Each must equal selfplay's survivors_to_xy_step5 on the same
    # rows, NaN-equal.
    rows_nan = json.loads(json.dumps(rows))
    rows_nan[0]["features"]["f1"] = float("nan")
    fn = tmp_path / "s_nan.json"
    fn.write_text(json.dumps(rows_nan))
    assert fn.read_text().count("NaN") == 1
    Xn, yn, _ = so.survivors_to_xy_step5(json.loads(fn.read_text()))
    assert np.isnan(Xn).sum() == 1 and yn[3] == 0.0 and yn[7] == 0.0
    cases = [("ijson, one NaN token (fallback)", fn, Xn, yn, False),
             ("ijson blocked, one NaN token", fn, Xn, yn, True),
             ("ijson blocked, no token", f, Xs, ys, True)]
    for label, path, Xw, yw, block in cases:
        with mock.patch.dict(sys.modules, {"ijson": None} if block else {}):
            Xg, yg, _, _ = MPO.load_survivors_with_features(str(path))
        assert np.array_equal(yg, yw, equal_nan=True) and np.array_equal(Xg, Xw, equal_nan=True), (
            f"{label}: the loader's X/y differ from selfplay's survivors_to_xy_step5 (y[3]={yg[3]}, y[7]={yg[7]})")


# --- J (s337a): owner 2026-12-12 16:24 items 4, 5 ("a NaN or Infinity target counts as missing (exit 1); when a row
# also has bad features, the message names both problems"; "a target that is not a number (string, true/false, list)
# exits 1") and owner 2026-12-13 (question card): "Parse NaN-tolerant (Recommended)" and "A, own part, and
# NaN/Infinity gets its own part too, e.g. "missing from 14 of 4,000 rows (3 absent, 2 null, 2 NaN/Infinity, 7 not a
# number)"". Both read paths: ijson (VM101) and the json.load fallback (ijson blocked). ------------------------------

def _no_ijson(monkeypatch):
    monkeypatch.setitem(sys.modules, "ijson", None)   # import ijson -> ImportError: the check's json.load path


PATHS = pytest.mark.parametrize("no_ijson", [False, True], ids=["ijson", "no_ijson"])

# raw JSON text of a target value -> the part it is counted in
TARGET_TEXT = {
    "nan": ("NaN", "NaN/Infinity"), "inf": ("Infinity", "NaN/Infinity"), "neg_inf": ("-Infinity", "NaN/Infinity"),
    "huge_float": ("1e999", "NaN/Infinity"), "huge_int": ("1" + "0" * 400, "NaN/Infinity"),
    "string": ('"0.5"', "not a number"), "true": ("true", "not a number"), "false": ("false", "not a number"),
    "list": ("[0.5]", "not a number"), "object": ('{"v": 0.5}', "not a number"), "empty_object": ("{}", "not a number"),
}


def _rows_raw(n, bad_at, text, where="features"):
    """n rows with finite targets; row bad_at carries the raw JSON text as its target (in 'features' or top level)."""
    out = []
    for i in range(n):
        val = text if i == bad_at else repr(0.01 * (i % 50) + 0.001)
        if where == "features":
            out.append('{"seed": %d, "features": {"f1": %d, "f2": 1.5, "holdout_quality": %s}}' % (i, i, val))
        else:
            out.append('{"seed": %d, "features": {"f1": %d, "f2": 1.5}, "holdout_quality": %s}' % (i, i, val))
    return "[" + ", ".join(out) + "]"


@PATHS
@pytest.mark.parametrize("where", ["features", "top"])
@pytest.mark.parametrize("case", sorted(TARGET_TEXT))
def test_j7_nonfinite_and_non_number_targets_have_their_own_part(tmp_path, monkeypatch, no_ijson, where, case):
    """A NaN, Infinity or -Infinity target (also 1e999 and a 400-digit int, which a float cannot hold) is counted in
    'N NaN/Infinity'; a string, true, false, list or object target in 'N not a number'; each counted in the total,
    on both read paths, never "cannot be read as JSON"."""
    if no_ijson:
        _no_ijson(monkeypatch)
    text, part = TARGET_TEXT[case]
    f = tmp_path / "s.json"
    f.write_text(_rows_raw(60, 41, text, where))
    assert MPO._b136_input_fault(str(f), 0.2) == (
        f"target field 'holdout_quality' is missing from 1 of the 60 survivor rows (0 absent, 1 {part}): an input or "
        f"code fault; Step 5 does not fill it with 0.0")


@PATHS
@pytest.mark.parametrize("text", ["0", "1", "-2", "0.5", "1e-300", "-1.7976931348623157e308", "123456789012345678"])
def test_j7b_finite_numbers_pass(tmp_path, monkeypatch, no_ijson, text):
    """int, float and ijson's decimal.Decimal, when finite as a float, pass on both paths."""
    if no_ijson:
        _no_ijson(monkeypatch)
    f = tmp_path / "s.json"
    f.write_text(_rows_raw(60, 41, text))
    assert MPO._b136_input_fault(str(f), 0.2) is None


def test_j7c_row_target_kinds():
    import decimal
    k = MPO._b136_row_target
    for v in (0, 1, -3, 0.5, decimal.Decimal("0.25"), decimal.Decimal("-7")):
        assert k({"holdout_quality": v}) == "ok", v
    for v in (True, False):
        assert k({"holdout_quality": v}) == "not_number", v       # bool is an int subclass: excluded
    for v in ("0.5", "", [0.5], [], {"v": 1}, {}):
        assert k({"holdout_quality": v}) == "not_number", v
    for v in (float("nan"), float("inf"), float("-inf"), 10 ** 400, decimal.Decimal("1e999")):
        assert k({"holdout_quality": v}) == "nonfinite", v
    assert k({"features": {"holdout_quality": float("nan")}, "holdout_quality": 0.5}) == "nonfinite"   # features first
    assert k({"features": {"holdout_quality": 0.5}, "holdout_quality": "x"}) == "ok"


def _owner_example_rows():
    """The owner's example of 2026-12-13: 14 of 4,000 rows (3 absent, 2 null, 2 NaN/Infinity, 7 not a number). The
    NaN/Infinity rows come last, so the ijson path has counted every other row before ijson refuses the NaN token."""
    rows = ['{"seed": %d, "features": {"f1": %d, "holdout_quality": %r}}' % (i, i, 0.0001 * i) for i in range(3986)]
    rows += ['{"seed": 1, "features": {"f1": 1}}'] * 3
    rows += ['{"seed": 2, "features": {"f1": 1, "holdout_quality": null}}'] * 2
    rows += ['{"seed": 3, "holdout_quality": %s}' % t for t in ('"0.5"', "true", "false", "[1]", "{}", '"x"', '""')]
    rows += ['{"seed": 4, "features": {"holdout_quality": NaN}}', '{"seed": 5, "holdout_quality": -Infinity}']
    return "[" + ",\n".join(rows) + "]"


@PATHS
def test_j8_owner_example_message_exact(tmp_path, monkeypatch, no_ijson):
    if no_ijson:
        _no_ijson(monkeypatch)
    f = tmp_path / "s.json"
    f.write_text(_owner_example_rows())
    assert MPO._b136_input_fault(str(f), 0.2) == (
        "target field 'holdout_quality' is missing from 14 of the 4,000 survivor rows (3 absent, 2 null, "
        "2 NaN/Infinity, 7 not a number): an input or code fault; Step 5 does not fill it with 0.0")


@PATHS
def test_j9_bad_features_and_lacking_targets_one_message_names_both(tmp_path, monkeypatch, no_ijson):
    """Owner 16:24 item 4: when a row also has bad features, the message names both problems. The scan no longer
    stops at the first bad-'features' row (attack s331a A1)."""
    if no_ijson:
        _no_ijson(monkeypatch)
    rows = [_rows_raw(1, -1, "")[1:-1].replace('"seed": 0', '"seed": %d' % i) for i in range(50)]
    rows[3] = '{"seed": 3, "features": 5}'
    rows[9] = '{"seed": 9, "features": {"f1": 1}}'
    rows[20] = '{"seed": 20, "features": [1, 2], "holdout_quality": 0.5}'
    rows[30] = '{"seed": 30, "features": {"holdout_quality": NaN}}'
    rows[40] = '{"seed": 40, "holdout_quality": "0.5"}'
    rows[45] = '7'
    f = tmp_path / "s.json"
    f.write_text("[" + ", ".join(rows) + "]")
    assert MPO._b136_input_fault(str(f), 0.2) == (
        "survivor row 3 has 'features' of type int, not an object (2 rows in all); and target field 'holdout_quality' "
        "is missing from 4 of the 50 survivor rows (1 absent, 1 NaN/Infinity, 1 not a number, 1 not a JSON object): "
        "an input or code fault; Step 5 does not fill it with 0.0")
    rows[30] = rows[40] = rows[45] = rows[9] = rows[0]                       # only the bad 'features' rows left
    f.write_text("[" + ", ".join(rows) + "]")
    assert MPO._b136_input_fault(str(f), 0.2) == (
        "survivor row 3 has 'features' of type int, not an object (2 rows in all): an input or code fault, "
        "not a fit failure")


@PATHS
def test_j9b_ijson_refusal_then_json_reread_counts_each_row_once(tmp_path, monkeypatch, no_ijson):
    """The ijson path counts rows until ijson refuses the NaN token, then reads the file again with json.load: the
    counts start again from zero (no row counted twice)."""
    if no_ijson:
        _no_ijson(monkeypatch)
    f = tmp_path / "s.json"
    f.write_text(_rows_raw(60, 59, "NaN").replace('"holdout_quality": 0.001}', '"hq": 0}', 1))
    assert "missing from 2 of the 60 survivor rows (1 absent, 1 NaN/Infinity)" in MPO._b136_input_fault(str(f), 0.2)


def test_j10_ijson_refuses_nan_measured():
    """Why the check re-reads with json.load: ijson (VM101: 3.4.0.post0, yajl2_c) refuses NaN/Infinity in every
    backend and takes no option to accept them. If a later ijson accepts them, this test says so (the check still
    works: the value then arrives as a float or Decimal and is classed 'nonfinite')."""
    ijson = pytest.importorskip("ijson")
    import io
    with pytest.raises(ijson.JSONError):
        list(ijson.items(io.BytesIO(b'[{"holdout_quality": NaN}]'), "item"))
    with pytest.raises(TypeError):
        list(ijson.items(io.BytesIO(b'[{"holdout_quality": NaN}]'), "item", allow_nan=True))


def test_j11_shim_derived_target_file_passes(tmp_path):
    """scripts/diagnostics/e2e_step5_shim.py derive_target_file writes a finite numeric top-level holdout_quality on
    every row; the stricter check passes it on both read paths (ints and floats)."""
    shim = _load(REPO / "scripts" / "diagnostics" / "e2e_step5_shim.py", "b136_e2e_shim")
    src, dst = tmp_path / "src.json", tmp_path / "dst.json"
    src.write_text(json.dumps([{"seed": i, "features": {"f1": i * 0.5}, "holdout_hits": (i % 3) if i % 2 else i * 0.25}
                               for i in range(40)]))
    info = shim.derive_target_file(str(src), str(dst), "holdout_hits")
    assert info["rows"] == 40
    assert MPO._b136_input_fault(str(dst), 0.2) is None
    import builtins
    real = builtins.__import__

    def blocked(name, *a, **k):
        if name == "ijson":
            raise ImportError("no ijson")
        return real(name, *a, **k)
    builtins.__import__ = blocked
    try:
        assert MPO._b136_input_fault(str(dst), 0.2) is None
    finally:
        builtins.__import__ = real


def _block_ijson_env(tmp_path):
    """A PYTHONPATH entry whose ijson package raises ImportError: the real Step 5 then takes its json.load paths
    (the check's and the loader's)."""
    d = tmp_path / "_no_ijson" / "ijson"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("raise ImportError('ijson blocked for the B136 test')\n")
    env = _env()
    env["PYTHONPATH"] = f"{d.parent}{os.pathsep}{REPO}"
    return env


E2E_CASES = {"nan": "NaN", "inf": "Infinity", "neg_inf": "-Infinity", "string": '"0.5"', "true": "true",
             "false": "false", "list": "[0.5]", "object": '{"v": 0.5}'}


@pytest.mark.parametrize("no_ijson", [False, True], ids=["ijson", "no_ijson"])
@pytest.mark.parametrize("case", sorted(E2E_CASES))
def test_j12_real_step5_refuses_before_any_family(tmp_path, case, no_ijson):
    """The real Step 5 (single model): exit 1 before any family, the field and the count named, on both read paths.
    Before s337a a string/true/false/list/object target trained and published (exit 0, attack s331a A3) and a
    NaN/Infinity target trained on a NaN label on the json.load path (A2)."""
    _real_inputs(tmp_path, _rows_raw(100, 37, E2E_CASES[case]))
    part = "NaN/Infinity" if case in ("nan", "inf", "neg_inf") else "not a number"
    p = _step5(tmp_path, "--model-type", "xgboost", env=_block_ijson_env(tmp_path) if no_ijson else None)
    assert p.returncode == 1 and "Traceback" not in p.stderr, (p.stdout + p.stderr)[-2000:]
    line, = [l for l in p.stderr.splitlines() if l.startswith(REFUSED)]
    assert f"target field 'holdout_quality' is missing from 1 of the 100 survivor rows (0 absent, 1 {part})" in line, line
    _no_family_ran(tmp_path, p)


@MODES
@pytest.mark.parametrize("no_ijson", [False, True], ids=["ijson", "no_ijson"])
def test_j13_real_step5_mixed_file_names_both_problems(tmp_path, mode, no_ijson):
    rows = json.loads(_rows_j(60, absent={4, 5}, nulls={6}))
    text = [json.dumps(r) for r in rows]
    text[10] = '{"seed": 10, "features": "x"}'
    text[11] = '{"seed": 11, "features": {"holdout_quality": Infinity}}'
    text[12] = '{"seed": 12, "features": {"holdout_quality": true}}'
    _real_inputs(tmp_path, "[" + ", ".join(text) + "]")
    p = _step5(tmp_path, *mode, env=_block_ijson_env(tmp_path) if no_ijson else None)
    assert p.returncode == 1 and "Traceback" not in p.stderr, (p.stdout + p.stderr)[-2000:]
    line, = [l for l in p.stderr.splitlines() if l.startswith(REFUSED)]
    assert ("survivor row 10 has 'features' of type str, not an object; and target field 'holdout_quality' is "
            "missing from 5 of the 60 survivor rows (2 absent, 1 null, 1 NaN/Infinity, 1 not a number)") in line, line
    _no_family_ran(tmp_path, p)


# --- C: WATCHER loops back on the real exit -------------------------------------------------------------------------

import agents.watcher_agent as WA  # noqa: E402
from tests import test_watcher_b109_loopback as B109  # noqa: E402


class RealStep5Rig(B109.Rig):
    """B109's rig, except that its first Step 5 is the real Step 5 script run with WATCHER's own argv."""

    def __init__(self, *a, script=None, survivors="[]", **k):
        super().__init__(*a, **k)
        self.script, self.real, self.survivors = Path(script or MPO_PATH), [], survivors
        _real_inputs(self.tmp, survivors)
        Path(self.tmp / "data.json").write_text("[]")      # the rig's frozen dataset path
        _baseline()

    def child(self, cmd, step):
        if step != 5 or self.real:
            return super().child(cmd, step)
        self.argv.append((step, list(cmd)))
        # B109's Step 3 stub wrote rows without features (a code fault for Step 5): this test's rows instead
        (self.tmp / "survivors_with_scores.json").write_text(self.survivors)
        lot = self.tmp / cmd[cmd.index("--lottery-data") + 1]     # [R1-6] Step 5 refuses a history with no draws
        self.lottery_before = lot.read_bytes()
        lot.write_text("[1, 2, 3]")
        i = next(j for j, a in enumerate(cmd) if a.endswith("meta_prediction_optimizer_anti_overfit.py"))
        argv = [sys.executable, "-B", str(self.script)] + list(cmd[i + 1:])
        if self.script != MPO_PATH:
            # The pre-B136 script predates the shipped B119 switch.
            switch = "--apply-compare-k-folds"
            assert cmd.count(switch) == 1, cmd
            argv.remove(switch)
        p = subprocess.run(argv, cwd=str(self.tmp), env=_env(), capture_output=True, text=True, timeout=600)
        self.real.append((list(cmd), p))
        lot.write_bytes(self.lottery_before)                       # the rig's own dataset again
        self.step5.pop(0)
        return subprocess.CompletedProcess(cmd, p.returncode, stdout=p.stdout + p.stderr, stderr="")


def _rig(tmp_path, monkeypatch, policy, script=None, survivors="[]"):
    return RealStep5Rig(WA, tmp_path, monkeypatch, own=[60, 60], policy=policy, step5=[None, 0], script=script,
                        survivors=survivors)


def test_c1_watcher_loops_back_on_the_real_all_fail_exit(tmp_path, monkeypatch):
    r = _rig(tmp_path, monkeypatch, B109.on()).run(end=5)
    (cmd, p), = r.real
    assert "--compare-models" in cmd, cmd                                  # WATCHER's own Step 5 argv
    assert p.returncode == EXIT3, (p.stdout + p.stderr)[-3000:]
    assert r.steps == [1, 2, 3, 4, 5] * 2 and not r.halted
    lb, = r.loops()
    assert lb["trigger"] == "step5_all_families_failed" and lb["return_code"] == EXIT3
    assert lb["step"] == 5 and lb["failed_search_id"] == r.first.search_id


def test_c2_switch_off_real_all_fail_escalates(tmp_path, monkeypatch):
    r = _rig(tmp_path, monkeypatch, B109.on(mode="off")).run(end=5)
    (_, p), = r.real
    assert p.returncode == EXIT3
    assert r.steps == [1, 2, 3, 4, 5] and r.halted and not r.loops()
    assert any(x["action"] == "escalate" and "return_code=3" in x["reasoning"] for x in r.log)


def test_c3_pre_b136_script_exits_0_and_watcher_records_a_pass(tmp_path, monkeypatch):
    """Today's fault on c832b4f: every family fails, Step 5 exits 0, WATCHER goes on as after a pass."""
    base = tmp_path.parent / f"{tmp_path.name}_base" / "meta_prediction_optimizer_anti_overfit.py"
    base.parent.mkdir()
    got = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_REV}:meta_prediction_optimizer_anti_overfit.py"],
                         capture_output=True)
    if got.returncode != 0:   # attack s305a F5 note: a copy without git history cannot show the old script
        pytest.skip(f"{BASE_REV} not in this copy's git history")
    base.write_bytes(got.stdout)
    r = _rig(tmp_path, monkeypatch, B109.on(), script=base).run(end=5)
    (_, p), = r.real
    assert p.returncode == 0 and "No winner determined" in p.stdout
    assert r.steps == [1, 2, 3, 4, 5] and not r.halted and not r.loops()


def test_c4_switch_on_every_family_code_fault_escalates_no_loop_back(tmp_path, monkeypatch):
    """Owner 06:44: a code fault in every family exits 1 and stops. Real Step 5, real children, switch ON."""
    r = _rig(tmp_path, monkeypatch, B109.on(), survivors=SURVIVORS["no_features"]).run(end=5)
    (_, p), = r.real
    assert p.returncode == 1, (p.stdout + p.stderr)[-3000:]
    assert r.steps == [1, 2, 3, 4, 5] and r.halted and not r.loops()
    assert any(x["action"] == "escalate" and "return_code=1" in x["reasoning"] for x in r.log)


def test_c5_switch_on_every_family_degenerate_loops_back(tmp_path, monkeypatch):
    """F3: every family stopped early because the target has no variance: 3, a loop-back."""
    r = _rig(tmp_path, monkeypatch, B109.on(), survivors=SURVIVORS["degenerate"]).run(end=5)
    (_, p), = r.real
    assert p.returncode == EXIT3, (p.stdout + p.stderr)[-3000:]
    lb, = r.loops()
    assert lb["trigger"] == "step5_all_families_failed" and not r.halted


def test_c6_switch_on_target_missing_on_every_row_escalates_no_loop_back(tmp_path, monkeypatch):
    """Attack s310a A1, owner 12-12 08:00: no row carries the target: Step 5 exits 1 naming the field before any family
    runs, so WATCHER escalates and does not loop back to a new window search (which would write the same rows)."""
    r = _rig(tmp_path, monkeypatch, B109.on(), survivors=SURVIVORS["no_target"]).run(end=5)
    (_, p), = r.real
    assert p.returncode == 1 and "target field 'holdout_quality' is missing" in p.stderr, (p.stdout + p.stderr)[-3000:]
    assert r.steps == [1, 2, 3, 4, 5] and r.halted and not r.loops()
    assert any(x["action"] == "escalate" and "return_code=1" in x["reasoning"] for x in r.log)
