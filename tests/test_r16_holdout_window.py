"""[R1-6] Step 5 records the sidecar's training and holdout windows from the draws it was given.

Run 1 (run06r1b, 2026-12-05) Step 6 refused because Step 5 wrote data_context.holdout_window from
--holdout-draws (default 1000), not from the real holdout (723 draws): end_draw 3892 against a
history of 3615 draws before the target (prediction_generator.py _w2_input_identity).

These tests run the real Step 5 main() in-process (CPU, no fitting: AntiOverfitMetaOptimizer.run
is replaced by a stop that captures data_context after the real constructor, _load_data and
compute_data_context ran) and hand the resulting data_context to Step 6's real
_w2_input_identity. All draw values are synthetic (range()).

R16_MPO=<path> runs the tests against another copy of the Step 5 file (mutant checks).
"""
import importlib.util
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

N_TRAIN, N_HOLD = 2892, 723          # run06r1b's split (train_history.json / holdout_history.json)
N_ROWS = 40


def _load_mpo():
    path = Path(os.environ.get("R16_MPO") or (REPO / "meta_prediction_optimizer_anti_overfit.py"))
    spec = importlib.util.spec_from_file_location("r16_mpo_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MPO = _load_mpo()


class _Stop(Exception):
    """Raised in place of the optimizer's run(): fitting is not under test."""


def _write(p: Path, obj):
    p.write_text(json.dumps(obj))
    return p


def _fixture(d: Path, n_train=N_TRAIN, n_hold=N_HOLD):
    rnd = random.Random(16)
    rows = [{"seed": i,
             "features": {"f_a": rnd.random(), "f_b": rnd.random(), "f_c": float(i % 7)},
             "holdout_quality": rnd.random(), "score": rnd.random(),
             "metadata": {"prng_type": "java_lcg", "mod": 1000}} for i in range(N_ROWS)]
    s = _write(d / "survivors_with_scores.json", rows)
    t = _write(d / "train_history.json", list(range(n_train)))
    h = _write(d / "holdout_history.json", list(range(n_hold))) if n_hold is not None else None
    return {"rows": rows, "survivors": s, "train": t, "holdout": h}


def _run_main(monkeypatch, d: Path, fx, extra=(), use_flag=True):
    """Step 5 main() with cwd d; returns (exit code or None, captured data_context or None)."""
    monkeypatch.chdir(d)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("S88_COMPARE_MODELS_CHILD", raising=False)
    monkeypatch.setattr(MPO, "initialize_cuda_early", lambda *a, **k: False)
    seen = {}

    def _capture(self, *a, **k):
        seen["dc"] = json.loads(json.dumps(self.data_context))
        raise _Stop()

    monkeypatch.setattr(MPO.AntiOverfitMetaOptimizer, "run", _capture)
    argv = ["meta_prediction_optimizer_anti_overfit.py",
            "--survivors", str(fx["survivors"]), "--lottery-data", str(fx["train"]),
            "--model-type", "lightgbm", "--trials", "1", "--k-folds", "2", "--device", "cpu",
            "--output-dir", str(d / "models"), "--study-name", "r16",
            "--storage", f"sqlite:///{d / 'optuna.db'}"]
    if use_flag and fx["holdout"] is not None:
        argv += ["--holdout-history", str(fx["holdout"])]
    argv += list(extra)
    monkeypatch.setattr(sys, "argv", argv)
    try:
        MPO.main()
    except _Stop:
        return None, seen["dc"]
    except SystemExit as e:
        return e.code, seen.get("dc")
    return 0, seen.get("dc")


def _step6(fx, dc, d: Path, n_history):
    import prediction_generator as pg
    side = _write(d / "best_model.meta.json", {"data_context": dc})
    return pg._w2_input_identity(fx["rows"], side, n_history, scored_path=fx["survivors"])


# --- 1. run06r1b shape: holdout end = train + holdout = 3615, and Step 6 accepts it ----------

def test_run06r1b_shape_windows_and_step6_accepts(tmp_path, monkeypatch):
    fx = _fixture(tmp_path)
    rc, dc = _run_main(monkeypatch, tmp_path, fx)
    assert rc is None and dc is not None, f"Step 5 did not reach fitting (rc {rc})"
    assert dc["training_window"] == {"start_draw": 1, "end_draw": N_TRAIN, "draw_count": N_TRAIN}
    assert dc["holdout_window"] == {"start_draw": N_TRAIN + 1, "end_draw": N_TRAIN + N_HOLD,
                                    "draw_count": N_HOLD}
    assert dc["holdout_window"]["end_draw"] == 3615
    hd = dc["holdout_data"]
    assert hd["draw_count"] == N_HOLD and hd["file"] == "holdout_history.json"
    import hashlib
    assert hd["file_sha256"] == hashlib.sha256(fx["holdout"].read_bytes()).hexdigest()
    rec = _step6(fx, dc, tmp_path, N_TRAIN + N_HOLD)          # run06r1b: 3615 draws before target
    assert rec["model_label_end_draw"] == 3615 and rec["model_label_end_field"] == "holdout_window"


def test_default_holdout_file_in_working_dir(tmp_path, monkeypatch):
    """No --holdout-history flag (WATCHER today): the default holdout_history.json in the
    working directory, the file Step 3 reads, gives the window."""
    fx = _fixture(tmp_path)
    rc, dc = _run_main(monkeypatch, tmp_path, fx, use_flag=False)
    assert rc is None and dc["holdout_window"]["end_draw"] == 3615


# --- 2. a holdout that ends past the history is still refused by Step 6 ----------------------

def test_holdout_past_history_refused_by_step6(tmp_path, monkeypatch):
    fx = _fixture(tmp_path, n_hold=N_HOLD + 1)                # holdout would end at 3616
    rc, dc = _run_main(monkeypatch, tmp_path, fx)
    assert rc is None and dc["holdout_window"]["end_draw"] == 3616
    with pytest.raises(ValueError, match=r"ends at draw 3616 \(holdout_window\).*3615 draws"):
        _step6(fx, dc, tmp_path, N_TRAIN + N_HOLD)


def test_run06r1b_shape_refused_one_draw_short(tmp_path, monkeypatch):
    fx = _fixture(tmp_path)
    rc, dc = _run_main(monkeypatch, tmp_path, fx)
    with pytest.raises(ValueError, match=r"ends at draw 3615"):
        _step6(fx, dc, tmp_path, N_TRAIN + N_HOLD - 1)


# --- 3. the holdout cannot be determined: Step 5 refuses, before any fitting -----------------

@pytest.mark.parametrize("case", ["missing_flag_file", "missing_default", "empty", "not_list", "bad_json"])
def test_missing_holdout_refused_in_step5(tmp_path, monkeypatch, capsys, case):
    fx = _fixture(tmp_path, n_hold=None)
    extra, use_flag = [], True
    if case == "missing_flag_file":
        extra = ["--holdout-history", str(tmp_path / "nope_holdout.json")]
    elif case == "missing_default":
        use_flag = False                                      # no file in the working dir
    elif case == "empty":
        extra = ["--holdout-history", str(_write(tmp_path / "h.json", []))]
    elif case == "not_list":
        extra = ["--holdout-history", str(_write(tmp_path / "h.json", {"draws": [1, 2]}))]
    else:
        (tmp_path / "h.json").write_text("[1, 2,")
        extra = ["--holdout-history", str(tmp_path / "h.json")]
    rc, dc = _run_main(monkeypatch, tmp_path, fx, extra=extra, use_flag=use_flag)
    assert rc == 1, f"Step 5 did not refuse (rc {rc}, dc {dc and dc.get('holdout_window')})"
    assert dc is None, "the optimizer reached fitting"
    assert "[R1-6] Step 5 refused" in capsys.readouterr().err


def test_compute_data_context_refuses_unknown_holdout():
    for bad in (None, 0, -1, True, 723.0):
        with pytest.raises(ValueError, match=r"\[R1-6\]"):
            MPO.compute_data_context(train_draws=N_TRAIN, holdout_draws=bad, survivors_file="s.json",
                                     survivor_count=1, prng_type="java_lcg", mod=1000)
    import inspect
    assert inspect.signature(MPO.AntiOverfitMetaOptimizer.__init__).parameters["holdout_draws"].default is None


# --- --holdout-draws is a check only ------------------------------------------------------------

def test_holdout_draws_disagreeing_refused(tmp_path, monkeypatch, capsys):
    fx = _fixture(tmp_path)
    rc, dc = _run_main(monkeypatch, tmp_path, fx, extra=["--holdout-draws", "1000"])
    assert rc == 1 and dc is None
    assert "disagrees" in capsys.readouterr().err


def test_holdout_draws_agreeing_accepted(tmp_path, monkeypatch):
    fx = _fixture(tmp_path)
    rc, dc = _run_main(monkeypatch, tmp_path, fx, extra=["--holdout-draws", str(N_HOLD)])
    assert rc is None and dc["holdout_window"]["draw_count"] == N_HOLD


# --- compare-models children (they write the sidecars) get the same holdout -------------------

def test_compare_children_get_holdout_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cmds = []

    def _fake_run(cmd, *a, **k):
        cmds.append(list(cmd))
        raise _Stop()

    monkeypatch.setattr(subprocess, "run", _fake_run)
    hold = str(tmp_path / "holdout_history.json")
    with pytest.raises(_Stop):
        MPO._s88_run_compare_models({"survivors": "s.json", "lottery_data": "t.json", "trials": 1,
                                     "holdout_history": hold, "holdout_draws": N_HOLD})
    cmd = cmds[0]
    assert cmd[cmd.index("--holdout-history") + 1] == hold
    assert cmd[cmd.index("--holdout-draws") + 1] == str(N_HOLD)
