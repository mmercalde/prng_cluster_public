"""[R1-9 / L-16] Step 5 scores each model family only from that family's own run in this pass.

Defect 1 (L-16, s109i LEAD_IDENTICAL_WINNER_SCORE_20261205.md F3): the parent replaced the NN worker's own
R2 with training_metrics.r2 of best_model.meta.json in output_dir when that file existed. In compare mode that
file still held the previous pass's winner, so run 1 pass 3 declared neural_net winner on xgboost's pass-2
score. Defect 2 (s109i F4, S88_20260308_030811): a family whose child failed was scored from whatever sidecar
was already in models/reinforcement/. Owner ruling 2026-12-05 22:27 (logs/e2e_session/OWNER_RULING_L16_20261205.txt).

CPU only, nothing is trained: every child / worker is a stub standing in for subprocess.run. Scores are
synthetic, except the L-16 replay, which uses the two values from s109i's controlled reproduction.

R19_MPO=<path> runs the tests against another copy of the Step 5 file (mutant checks).
R19_BASE_REV (default 1637ebe) is the git revision the byte-for-byte tests compare against.
"""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

BASE_REV = os.environ.get("R19_BASE_REV", "1637ebe")
WORKER_R2 = -0.002283                 # NN worker's own R2, run 1 pass 3 (s109i F3 stub value)
STALE_R2 = 0.007290482521057129       # xgboost pass-2 winner, left in the canonical sidecar
FAMILIES = ["neural_net", "lightgbm", "xgboost", "catboost"]
CANON = Path("models") / "reinforcement" / "best_model.meta.json"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MPO = _load(os.environ.get("R19_MPO") or (REPO / "meta_prediction_optimizer_anti_overfit.py"), "r19_mpo_under_test")


@pytest.fixture(scope="session")
def base_mpo(tmp_path_factory):
    d = tmp_path_factory.mktemp("base")
    p = d / "mpo_base.py"
    p.write_bytes(subprocess.run(["git", "-C", str(REPO), "show",
                                  f"{BASE_REV}:meta_prediction_optimizer_anti_overfit.py"],
                                 check=True, capture_output=True).stdout)
    return _load(p, "r19_mpo_base")


def _stale_sidecar(r2=STALE_R2):
    return {"model_type": "xgboost", "training_metrics": {"r2": r2, "val_mae": 0.0026}}


# --- Defect 1: the NN final model reports its own worker's R2 -------------------------------------------

def _nn_worker(monkeypatch, r2=WORKER_R2):
    def fake_run(cmd, **kw):
        out_dir = cmd[cmd.index("--model-output-dir") + 1]
        Path(out_dir, "neural_net_trial-1.pth").write_bytes(b"stub")
        line = json.dumps({"r2": r2, "train_mse": 7.1e-6, "val_mse": 7.08e-6,
                           "normalize_features": True, "use_leaky_relu": True,
                           "checkpoint_validated": True, "scaler_shape": [89]})
        return subprocess.CompletedProcess(cmd, 0, stdout=line + "\n", stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)


def _nn_call(mod, d: Path):
    import logging
    o = mod.AntiOverfitMetaOptimizer.__new__(mod.AntiOverfitMetaOptimizer)
    o.output_dir = str(d)
    o.logger = logging.getLogger("r19")
    npz = d / "split.npz"
    npz.write_bytes(b"")
    o._export_split_npz = lambda *a, **k: str(npz)
    return o._run_nn_via_subprocess(None, None, None, None, hyperparameters={"n_layers": 3})


def test_nn_planted_sidecar_does_not_replace_own_score(tmp_path, monkeypatch):
    """s109i F3 arm A: an earlier model's sidecar in output_dir; the NN still reports its own R2."""
    side = tmp_path / "best_model.meta.json"
    side.write_text(json.dumps({"model_type": "xgboost",
                                "training_metrics": {"r2": STALE_R2, "val_mse": 9.9, "train_mse": 8.8}}))
    before = side.read_bytes()
    _nn_worker(monkeypatch)
    r = _nn_call(MPO, tmp_path)
    assert r["metrics"] == {"r2": WORKER_R2, "train_mse": 7.1e-6, "val_mse": 7.08e-6}
    assert side.read_bytes() == before        # the earlier file is left as it was


def test_nn_control_without_sidecar(tmp_path, monkeypatch):
    """s109i F3 arm B (control): no sidecar -> the worker's own R2, as before."""
    _nn_worker(monkeypatch)
    assert _nn_call(MPO, tmp_path)["metrics"]["r2"] == WORKER_R2


def test_nn_base_shows_the_defect(tmp_path, monkeypatch, base_mpo):
    """The base revision reproduces L-16 (planted sidecar wins) and agrees on the control arm."""
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    (tmp_path / "a" / "best_model.meta.json").write_text(json.dumps(_stale_sidecar()))
    _nn_worker(monkeypatch)
    assert _nn_call(base_mpo, tmp_path / "a")["metrics"]["r2"] == STALE_R2
    assert _nn_call(base_mpo, tmp_path / "b")["metrics"]["r2"] == WORKER_R2


def test_nn_unchanged_without_sidecar(tmp_path, monkeypatch, base_mpo):
    """No stale file: the whole result is the same as the base revision's."""
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    _nn_worker(monkeypatch)
    ra, rb = _nn_call(base_mpo, tmp_path / "a"), _nn_call(MPO, tmp_path / "b")
    ra["checkpoint_path"] = os.path.basename(ra["checkpoint_path"])
    rb["checkpoint_path"] = os.path.basename(rb["checkpoint_path"])
    assert repr(ra) == repr(rb)


# --- Defect 2: compare mode scores a family only from the sidecar its own child wrote ---------------------

def _children(monkeypatch, plan, log=None):
    """plan[family] = (returncode, r2 to write into the child's sidecar, or None = writes nothing)."""
    def fake_run(cmd, env=None, stdout=None, stderr=None, **kw):
        m = cmd[cmd.index("--model-type") + 1]
        rc, r2 = plan[m]
        if log is not None:
            log.append((m, CANON.exists() and json.loads(CANON.read_text())))
        if r2 is not None:
            CANON.parent.mkdir(parents=True, exist_ok=True)
            # [B94 R2 Q4] the child writes where the parent says (its family folder); BASE_REV names no file
            Path((env or {}).get("S88_COMPARE_CHILD_SIDECAR") or CANON).write_text(json.dumps({"model_type": m, "training_metrics": {"r2": r2}}, indent=2))
        return subprocess.CompletedProcess(cmd, rc)
    monkeypatch.setattr(subprocess, "run", fake_run)


def _compare(mod, d: Path, monkeypatch, plan, stale=None, log=None):
    d.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(d)
    if stale is not None:
        CANON.parent.mkdir(parents=True, exist_ok=True)
        CANON.write_text(json.dumps(stale, indent=2))
    _children(monkeypatch, plan, log)
    rc = mod._s88_run_compare_models({"survivors": "s.json", "lottery_data": "l.json", "trials": 1})
    out = sorted(Path("diagnostics_outputs").glob("compare_models_summary_S88_*.json"))
    assert len(out) == 1
    return rc, json.loads(out[0].read_text())


def test_l16_replay_compare_mode(tmp_path, monkeypatch):
    """Run 1 pass 3 shape: the previous winner's sidecar is canonical; the NN child writes nothing of its
    own that the parent may score. lightgbm 0.005781 must win (s109i F5), not neural_net at STALE_R2."""
    plan = {"neural_net": (0, None), "lightgbm": (0, 0.005781),
            "xgboost": (0, -0.003020), "catboost": (0, -0.01)}
    seen = []
    rc, s = _compare(MPO, tmp_path, monkeypatch, plan, stale=_stale_sidecar(), log=seen)
    assert rc == 0
    assert s["models"]["neural_net"]["score_best_effort"] is None
    assert s["winner_best_effort"] == {"model_type": "lightgbm", "score": 0.005781}
    assert seen[0] == ("neural_net", False)          # the stale sidecar was not there when the NN child ran
    assert all(prev is False for _, prev in seen)    # nor any family's when the next child ran
    kept = Path("models/reinforcement/compare_models", s["run_id"], "baseline_backup", "best_model.meta.json")
    assert json.loads(kept.read_text()) == _stale_sidecar()   # the earlier file is archived, not lost


def test_failed_child_cannot_win(tmp_path, monkeypatch):
    """A child exiting 1 gets no score even though a high-scoring stale sidecar is there; the reason is recorded."""
    plan = {"neural_net": (1, None), "lightgbm": (0, 0.002), "xgboost": (1, None), "catboost": (0, 0.001)}
    rc, s = _compare(MPO, tmp_path, monkeypatch, plan, stale=_stale_sidecar(0.9))
    assert rc == 0
    for m in ("neural_net", "xgboost"):
        assert s["models"][m]["score_best_effort"] is None
        assert s["models"][m]["score_excluded"] == "child exit 1: not scored, cannot win"
    assert "score_excluded" not in s["models"]["lightgbm"]
    assert s["winner_best_effort"] == {"model_type": "lightgbm", "score": 0.002}
    assert json.loads(CANON.read_text())["model_type"] == "lightgbm"


def test_failed_child_own_sidecar_not_scored(tmp_path, monkeypatch):
    """A child that wrote a sidecar and then exited non-zero (e.g. degenerate, exit 2) is not scored either."""
    plan = {"neural_net": (2, 0.5), "lightgbm": (0, 0.001), "xgboost": (0, 0.0), "catboost": (0, -0.1)}
    rc, s = _compare(MPO, tmp_path, monkeypatch, plan)
    assert s["models"]["neural_net"]["score_best_effort"] is None
    assert s["models"]["neural_net"]["score_excluded"] == "child exit 2: not scored, cannot win"
    assert s["winner_best_effort"]["model_type"] == "lightgbm"


def test_all_children_fail_no_winner(tmp_path, monkeypatch):
    """S88_20260308_030811 shape: every child exits 1. No family is scored, no winner, and the canonical
    sidecar is the one that was there before the run (byte for byte)."""
    plan = {m: (1, None) for m in FAMILIES}
    rc, s = _compare(MPO, tmp_path, monkeypatch, plan, stale=_stale_sidecar(0.020538270473480225))
    before = json.dumps(_stale_sidecar(0.020538270473480225), indent=2).encode()
    assert all(s["models"][m]["score_best_effort"] is None for m in FAMILIES)
    assert s["winner_best_effort"] == {"model_type": None, "score": None}
    assert CANON.read_bytes() == before


def test_all_fail_no_prior_sidecar_leaves_none(tmp_path, monkeypatch):
    """No sidecar before the run, every child fails (one after writing a sidecar): none is left canonical."""
    plan = {"neural_net": (1, None), "lightgbm": (1, None), "xgboost": (1, None), "catboost": (2, 0.3)}
    rc, s = _compare(MPO, tmp_path, monkeypatch, plan)
    assert s["winner_best_effort"]["model_type"] is None
    assert not CANON.exists()
    assert Path("models/reinforcement/compare_models", s["run_id"], "catboost", "best_model.meta.json").exists()


def test_base_shows_defect_2(tmp_path, monkeypatch, base_mpo):
    """The base revision scores failed children from the stale file (all four tie; neural_net wins by order)."""
    plan = {m: (1, None) for m in FAMILIES}
    rc, s = _compare(base_mpo, tmp_path, monkeypatch, plan, stale=_stale_sidecar(0.020538270473480225))
    assert all(s["models"][m]["score_best_effort"] == 0.020538270473480225 for m in FAMILIES)
    assert s["winner_best_effort"]["model_type"] == "neural_net"


def test_clear_refuses_unarchived(tmp_path):
    """The canonical sidecar is removed only when its exact bytes are archived; otherwise refuse, keep it."""
    canon, kept = tmp_path / "c.json", tmp_path / "k.json"
    canon.write_text("A")
    kept.write_text("B")
    with pytest.raises(RuntimeError, match="not archived"):
        MPO._r19_clear_canonical_sidecar(str(canon), str(kept))
    with pytest.raises(RuntimeError, match="not archived"):
        MPO._r19_clear_canonical_sidecar(str(canon), str(tmp_path / "missing.json"))
    assert canon.read_text() == "A"
    kept.write_text("A")
    MPO._r19_clear_canonical_sidecar(str(canon), str(kept))
    assert not canon.exists() and kept.read_text() == "A"


# --- Byte-for-byte unchanged where no stale file is scored ---------------------------------------------

def _tree_bytes(root: Path, run_id: str):
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root)).replace(run_id, "RUN")] = p.read_bytes()
    return out


def _strip(s):
    s = dict(s)
    rid = s.pop("run_id"); s.pop("timestamp_utc")
    s.pop("compare_k_folds", None)  # [B119] Fold provenance has its own compare tests.
    return json.dumps(s, indent=2, sort_keys=True).encode(), rid


PLANS = {
    "distinct": {"neural_net": (0, 0.1), "lightgbm": (0, 0.2), "xgboost": (0, 0.3), "catboost": (0, 0.05)},
    "identical_bytes": {m: (0, 0.1) for m in FAMILIES},     # every child writes the same sidecar bytes
    "nn_first_best": {"neural_net": (0, 0.4), "lightgbm": (0, -0.2), "xgboost": (0, 0.3), "catboost": (0, 0.0)},
}


@pytest.mark.parametrize("stale", [False, True], ids=["no_prior_sidecar", "prior_sidecar_rewritten"])
@pytest.mark.parametrize("plan", sorted(PLANS))
def test_compare_unchanged_when_each_child_writes_its_own(tmp_path, monkeypatch, base_mpo, plan, stale):
    """Every child exits 0 and writes its own sidecar: summary (less run id/time and fold provenance) and files under models/
    are byte-identical to the base revision's, with or without an earlier sidecar present at the start."""
    st = _stale_sidecar() if stale else None
    _, sa = _compare(base_mpo, tmp_path / "a", monkeypatch, PLANS[plan], stale=st)
    ta = _tree_bytes(tmp_path / "a" / "models", sa["run_id"])
    _, sb = _compare(MPO, tmp_path / "b", monkeypatch, PLANS[plan], stale=st)
    tb = _tree_bytes(tmp_path / "b" / "models", sb["run_id"])
    for m, rec in sb["models"].items():   # [B94 U1] the one field added since BASE_REV: checked, then removed
        arch = Path("models/reinforcement/compare_models", sb["run_id"], m, "best_model.meta.json")
        assert rec.pop("sidecar_sha256") == hashlib.sha256(arch.read_bytes()).hexdigest()
    (ba, _), (bb, _) = _strip(sa), _strip(sb)
    assert ba == bb
    assert ta == tb
