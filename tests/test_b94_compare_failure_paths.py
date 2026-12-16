"""B94 Q2, Q3, Q5 + U1 (owner yes 2026-12-07 20:34, logs/e2e_session/OWNER_RULING_lead_recommends_20261207.txt;
owner yes 2026-12-09 08:46 item 13, logs/e2e_session/OWNER_RULING_open_questions_20261209.txt).

Q2: a failed compare child (rc != 0) gets no model file archived in its family dir (the sidecar is kept, R1-9).
Q3: an NN worker metrics line without a numeric r2 is refused as a failed fit, not read as r2 = 0.0.
Q5: a failed family's summary record carries failure_cause; a successful one does not.
U1: each family's compare summary record carries sidecar_sha256 (rule 9) for the sidecar it wrote, or None with
sidecar_sha256_reason when no sidecar is present; successful (rc 0) records with a sidecar gain only sidecar_sha256.
s161b (attack s160b): F1/F2 a failed child's model files are cleared from models/reinforcement (put back to the
bytes found before it ran, or removed); F3 the step2_apply refusal path still writes the summary; F4/F8 a
non-finite or float-overflowing r2 is refused; F5 a NaN score cannot win; F6 a refused fit leaves no
best_model.pth; F7 the refusal text is capped.

CPU only, nothing is trained: every child / worker is a stub standing in for subprocess.run.
"""
import hashlib
import importlib.util
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FAMILIES = ["neural_net", "lightgbm", "xgboost", "catboost"]
RIN = Path("models") / "reinforcement"
MODEL_FILES = ["best_model.cbm", "best_model.pt", "best_model.pth", "best_model.txt", "best_model.json"]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MPO = _load(os.environ.get("B94_MPO") or (REPO / "meta_prediction_optimizer_anti_overfit.py"), "b94_mpo_under_test")


# --- Q2 / Q5: compare mode ------------------------------------------------------------------------------

OWN_FILE = {"neural_net": "best_model.pth", "lightgbm": "best_model.txt", "xgboost": "best_model.json",
            "catboost": "best_model.cbm"}


def _children(monkeypatch, plan, own_only=False, scores=None, sidecars=None):
    """plan[family] = returncode. Every child writes a sidecar (unless sidecars[family] is None; bytes/str writes
    those exact bytes) and every model file (own_only: only its own family's file, as the real families do), then
    exits rc. scores[family] = the sidecar r2 (default 0.001)."""
    def fake_run(cmd, env=None, stdout=None, stderr=None, **kw):
        m = cmd[cmd.index("--model-type") + 1]
        RIN.mkdir(parents=True, exist_ok=True)
        side = Path(env["S88_COMPARE_CHILD_SIDECAR"])  # [B94 R2 Q4] where the parent says: the family folder
        sc = (sidecars or {}).get(m, "__default__")
        if sc == "__default__":
            side.write_text(
                json.dumps({"model_type": m, "training_metrics": {"r2": (scores or {}).get(m, 0.001)}}))
        elif isinstance(sc, bytes):
            side.write_bytes(sc)
        elif isinstance(sc, str):
            side.write_text(sc)
        for fn in ([OWN_FILE[m]] if own_only else MODEL_FILES):
            (RIN / fn).write_bytes(f"{m}:{fn}".encode())
        return subprocess.CompletedProcess(cmd, plan[m])
    monkeypatch.setattr(subprocess, "run", fake_run)


def _compare(d: Path, monkeypatch, plan, own_only=False, scores=None, extra=None, want_rc=0, sidecars=None):
    monkeypatch.chdir(d)
    _children(monkeypatch, plan, own_only, scores, sidecars=sidecars)
    rc = MPO._s88_run_compare_models(dict({"survivors": "s.json", "lottery_data": "l.json", "trials": 1},
                                          **(extra or {})))
    assert rc == want_rc
    out = sorted(Path("diagnostics_outputs").glob("compare_models_summary_S88_*.json"))
    assert len(out) == 1
    s = json.loads(out[0].read_text())
    return s, Path("models/reinforcement/compare_models", s["run_id"])


PLAN = {"neural_net": 1, "lightgbm": 0, "xgboost": 2, "catboost": 0}


def test_q2_failed_family_gets_no_model_file(tmp_path, monkeypatch):
    s, root = _compare(tmp_path, monkeypatch, PLAN)
    for m in ("neural_net", "xgboost"):
        for fn in MODEL_FILES:
            assert not (root / m / fn).exists(), (m, fn)
            assert s["models"][m]["archived_artifacts"][fn] is False
        assert sorted(s["models"][m]["model_files_not_archived"]) == sorted(MODEL_FILES)
        assert sorted(s["models"][m]["model_files_cleared"]) == sorted(MODEL_FILES)  # F1/F2
        # R1-9 unchanged: the failed child's sidecar is still archived in its family dir
        assert json.loads((root / m / "best_model.meta.json").read_text())["model_type"] == m


def test_q2_success_family_unchanged(tmp_path, monkeypatch):
    s, root = _compare(tmp_path, monkeypatch, PLAN)
    for m in ("lightgbm", "catboost"):
        for fn in MODEL_FILES:
            assert (root / m / fn).read_bytes() == f"{m}:{fn}".encode()
            assert s["models"][m]["archived_artifacts"][fn] is True
        assert "model_files_not_archived" not in s["models"][m]


def test_q5_failure_cause_on_failure_only(tmp_path, monkeypatch):
    s, _ = _compare(tmp_path, monkeypatch, PLAN)
    assert s["models"]["neural_net"]["failure_cause"] == "rc 1, no output captured"
    assert s["models"]["xgboost"]["failure_cause"] == "rc 2, no output captured"
    for m in ("lightgbm", "catboost"):
        assert "failure_cause" not in s["models"][m]
        assert set(s["models"][m]) == {"returncode", "archived_artifacts", "score_best_effort", "sidecar_sha256"}


# --- Q3: NN worker metrics line --------------------------------------------------------------------------

def _nn_worker(monkeypatch, metrics, raw_r2=None):
    def fake_run(cmd, **kw):
        out_dir = cmd[cmd.index("--model-output-dir") + 1]
        Path(out_dir, "neural_net_trial-1.pth").write_bytes(b"stub")
        line = json.dumps(dict({"train_mse": 7.1e-6, "val_mse": 7.08e-6, "normalize_features": True,
                                "use_leaky_relu": True, "checkpoint_validated": True,
                                "scaler_shape": [89]}, **metrics))
        if raw_r2 is not None:  # the worker's json.dumps (allow_nan=True) can write NaN / Infinity bare
            line = line.replace('"@R2@"', raw_r2)
        return subprocess.CompletedProcess(cmd, 0, stdout=line + "\n", stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)


def _nn_call(d: Path):
    o = MPO.AntiOverfitMetaOptimizer.__new__(MPO.AntiOverfitMetaOptimizer)
    o.output_dir = str(d)
    o.logger = logging.getLogger("b94")
    npz = d / "split.npz"
    npz.write_bytes(b"")
    o._export_split_npz = lambda *a, **k: str(npz)
    return o._run_nn_via_subprocess(None, None, None, None, hyperparameters={"n_layers": 3})


@pytest.mark.parametrize("metrics", [{}, {"r2": None}, {"r2": "0.5"}, {"r2": True}],
                         ids=["missing", "null", "string", "bool"])
def test_q3_line_without_numeric_r2_refused(tmp_path, monkeypatch, caplog, metrics):
    _nn_worker(monkeypatch, metrics)
    with caplog.at_level(logging.ERROR, logger="b94"):
        with pytest.raises(RuntimeError, match="no finite numeric r2") as ei:
            _nn_call(tmp_path)
    # [B136 s308a/s311a] refused in every case; an r2 that is there but not a finite number is a fit failure, no r2
    # key at all is a contract fault (a plain RuntimeError, as on c832b4f; attack s310a A4)
    assert isinstance(ei.value, MPO.Step5FitFailure) is ("r2" in metrics)
    assert sum("[B94 Q3]" in r.getMessage() for r in caplog.records) == 1
    assert not (tmp_path / "best_model.pth").exists()  # F6: the refused fit's checkpoint is not left


@pytest.mark.parametrize("raw", ["NaN", "Infinity", "-Infinity", "1e999", "1" + "0" * 400],
                         ids=["nan", "inf", "-inf", "1e999", "huge_int"])
def test_f4_f8_nonfinite_or_overflowing_r2_refused(tmp_path, monkeypatch, caplog, raw):
    _nn_worker(monkeypatch, {"r2": "@R2@"}, raw_r2=raw)
    with caplog.at_level(logging.ERROR, logger="b94"):
        with pytest.raises(MPO.Step5FitFailure, match="no finite numeric r2"):  # [B136 s308a] a RuntimeError
            _nn_call(tmp_path)
    assert sum("[B94 Q3]" in r.getMessage() for r in caplog.records) == 1


def test_f7_refusal_text_capped(tmp_path, monkeypatch, caplog):
    _nn_worker(monkeypatch, {"r2": "x" * 2_000_000})
    with caplog.at_level(logging.ERROR, logger="b94"):
        with pytest.raises(RuntimeError) as ei:
            _nn_call(tmp_path)
    assert len(str(ei.value)) < 1000
    assert all(len(r.getMessage()) < 1000 for r in caplog.records if "[B94 Q3]" in r.getMessage())


def test_q3_line_with_r2_unchanged(tmp_path, monkeypatch):
    _nn_worker(monkeypatch, {"r2": -0.002283})
    r = _nn_call(tmp_path)
    assert r["metrics"] == {"r2": -0.002283, "train_mse": 7.1e-6, "val_mse": 7.08e-6}
    assert (tmp_path / "best_model.pth").read_bytes() == b"stub"  # accepted fit keeps its checkpoint


def test_q3_integer_r2_accepted(tmp_path, monkeypatch):
    _nn_worker(monkeypatch, {"r2": 0})
    assert _nn_call(tmp_path)["metrics"]["r2"] == 0.0


# --- s161b: attack s160b F1, F2, F3, F5 (compare parent) -------------------------------------------------

def test_f1_failed_file_does_not_reach_next_family_or_canonical(tmp_path, monkeypatch):
    plan = {"neural_net": 1, "lightgbm": 0, "xgboost": 1, "catboost": 1}
    s, root = _compare(tmp_path, monkeypatch, plan, own_only=True)
    assert not (root / "neural_net" / "best_model.pth").exists()
    assert not (root / "lightgbm" / "best_model.pth").exists()
    assert s["models"]["lightgbm"]["archived_artifacts"]["best_model.pth"] is False
    assert s["models"]["neural_net"]["model_files_cleared"] == {"best_model.pth": "removed (written by this failed child)"}
    assert s["winner_best_effort"]["model_type"] == "lightgbm"
    assert not (RIN / "best_model.pth").exists() and not (RIN / "best_model.json").exists()
    assert not (RIN / "best_model.cbm").exists()
    assert (RIN / "best_model.txt").read_bytes() == b"lightgbm:best_model.txt"


def test_f2_no_winner_canonical_model_files_back_to_baseline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    RIN.mkdir(parents=True)
    base_side = json.dumps({"model_type": "neural_net", "training_metrics": {"r2": 0.002}})
    (RIN / "best_model.meta.json").write_text(base_side)
    (RIN / "best_model.pth").write_bytes(b"baseline-good")
    (RIN / "best_model.txt").write_bytes(b"baseline-lgbm")
    s, root = _compare(tmp_path, monkeypatch, {m: 1 for m in FAMILIES}, own_only=True, want_rc=1)  # [B136 s308a] no outcome record: a code fault, exit 1
    assert s["winner_best_effort"]["model_type"] is None
    assert (RIN / "best_model.meta.json").read_text() == base_side
    assert (RIN / "best_model.pth").read_bytes() == b"baseline-good"
    assert (RIN / "best_model.txt").read_bytes() == b"baseline-lgbm"
    assert not (RIN / "best_model.json").exists() and not (RIN / "best_model.cbm").exists()
    assert (root / "baseline_backup" / "best_model.txt").read_bytes() == b"baseline-lgbm"
    assert s["models"]["neural_net"]["model_files_cleared"] == {
        "best_model.pth": "put back to the bytes found before this child ran"}
    assert not (root / "_b94_pre_child").exists()


def test_f3_step2_apply_failure_still_writes_summary(tmp_path, monkeypatch, capsys):
    plan = {"neural_net": 0, "lightgbm": 0, "xgboost": 0, "catboost": 3}
    s, root = _compare(tmp_path, monkeypatch, plan, own_only=True,
                       extra={"step2_apply": "on", "step2_config": "c.json"}, want_rc=1)
    assert "no winner restored" in capsys.readouterr().err
    assert s["models"]["catboost"]["failure_cause"] == "rc 3, no output captured"
    assert s["step2_apply_failed_children"] == {"catboost": 3}
    assert s["winner_best_effort"] == {"model_type": None, "score": None}
    assert not (RIN / "best_model.cbm").exists()
    assert not (RIN / "best_model.meta.json").exists()  # no baseline sidecar: none is left canonical


def test_f5_nan_score_cannot_win(tmp_path, monkeypatch):
    scores = {"neural_net": float("nan"), "lightgbm": 0.9, "xgboost": 0.8, "catboost": 0.7}
    s, _ = _compare(tmp_path, monkeypatch, {m: 0 for m in FAMILIES}, own_only=True, scores=scores)
    assert s["winner_best_effort"]["model_type"] == "lightgbm"
    assert s["models"]["neural_net"]["score_best_effort"] is None
    assert "not finite" in s["models"]["neural_net"]["score_excluded"]
    assert "score_excluded" not in s["models"]["lightgbm"]


# --- B94 U1: sidecar sha256 in compare summary (rule 9) ---------------------------------------------------

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_u1_success_family_records_own_sidecar_sha256_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    RIN.mkdir(parents=True)
    baseline = b'{"model_type": "baseline", "training_metrics": {"r2": 0.99}}'
    (RIN / "best_model.meta.json").write_bytes(baseline)
    sidecars = {
        m: json.dumps({"model_type": m, "training_metrics": {"r2": 0.1 * (i + 1)}}).encode()
        for i, m in enumerate(FAMILIES)
    }
    s, root = _compare(tmp_path, monkeypatch, {m: 0 for m in FAMILIES}, own_only=True, sidecars=sidecars)
    seen = set()
    for m in FAMILIES:
        rec = s["models"][m]
        assert rec["sidecar_sha256"] == _sha(sidecars[m])
        assert rec["sidecar_sha256"] == _sha((root / m / "best_model.meta.json").read_bytes())
        assert rec["sidecar_sha256"] != _sha(baseline)
        assert "sidecar_sha256_reason" not in rec
        assert set(rec) == {"returncode", "archived_artifacts", "score_best_effort", "sidecar_sha256"}
        seen.add(rec["sidecar_sha256"])
    assert len(seen) == len(FAMILIES)


def test_u1_failed_family_with_sidecar_records_sha256(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    RIN.mkdir(parents=True)
    baseline = b'{"model_type": "baseline", "training_metrics": {"r2": 0.5}}'
    (RIN / "best_model.meta.json").write_bytes(baseline)
    sidecars = {
        "neural_net": b'{"model_type": "neural_net", "training_metrics": {"r2": 0.01}}',
        "lightgbm": b"{truncated-degenerate-sidecar",
        "xgboost": b'{"model_type": "xgboost", "training_metrics": {"r2": 0.95}}',
        "catboost": b'{"model_type": "catboost", "training_metrics": {"r2": 0.2}}',
    }
    plan = {"neural_net": 0, "lightgbm": 2, "xgboost": 1, "catboost": 0}
    s, root = _compare(tmp_path, monkeypatch, plan, own_only=True, sidecars=sidecars)
    for m in ("lightgbm", "xgboost"):
        rec = s["models"][m]
        assert rec["sidecar_sha256"] == _sha(sidecars[m])
        assert rec["sidecar_sha256"] == _sha((root / m / "best_model.meta.json").read_bytes())
        assert rec["sidecar_sha256"] != _sha(baseline)
        assert "sidecar_sha256_reason" not in rec
        assert rec["failure_cause"] == f"rc {plan[m]}, no output captured"
        assert rec["score_best_effort"] is None
    assert s["winner_best_effort"]["model_type"] == "catboost"


def test_u1_failed_family_without_sidecar_records_null_and_reason(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    RIN.mkdir(parents=True)
    baseline = b'{"model_type": "baseline", "training_metrics": {"r2": 0.5}}'
    (RIN / "best_model.meta.json").write_bytes(baseline)
    sidecars = {
        "neural_net": b'{"model_type": "neural_net", "training_metrics": {"r2": 0.1}}',
        "lightgbm": None,
        "xgboost": None,
        "catboost": b'{"model_type": "catboost", "training_metrics": {"r2": 0.3}}',
    }
    plan = {"neural_net": 0, "lightgbm": 1, "xgboost": 3, "catboost": 0}
    s, root = _compare(tmp_path, monkeypatch, plan, own_only=True, sidecars=sidecars)
    for m in ("lightgbm", "xgboost"):
        rec = s["models"][m]
        assert rec["sidecar_sha256"] is None
        assert isinstance(rec.get("sidecar_sha256_reason"), str) and rec["sidecar_sha256_reason"]
        assert f"exit {plan[m]}" in rec["sidecar_sha256_reason"]
        assert rec["archived_artifacts"]["best_model.meta.json"] is False
        assert not (root / m / "best_model.meta.json").exists()
        assert rec["failure_cause"] == f"rc {plan[m]}, no output captured"
    for m in ("neural_net", "catboost"):
        assert s["models"][m]["sidecar_sha256"] == _sha(sidecars[m])
        assert "sidecar_sha256_reason" not in s["models"][m]


def test_u1_step2_apply_refusal_records_sidecar_sha256_and_restores_baseline(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    RIN.mkdir(parents=True)
    baseline = b'{"model_type": "baseline", "training_metrics": {"r2": 0.42}}'
    (RIN / "best_model.meta.json").write_bytes(baseline)
    sidecars = {
        "neural_net": b'{"model_type": "neural_net", "training_metrics": {"r2": 0.1}}',
        "lightgbm": b'{"model_type": "lightgbm", "training_metrics": {"r2": 0.2}}',
        "xgboost": None,
        "catboost": b'{"model_type": "catboost", "training_metrics": {"r2": 0.3}}',
    }
    plan = {"neural_net": 0, "lightgbm": 3, "xgboost": 1, "catboost": 2}
    s, _ = _compare(tmp_path, monkeypatch, plan, own_only=True, sidecars=sidecars,
                    extra={"step2_apply": "on", "step2_config": "c.json"}, want_rc=1)
    assert "no winner restored" in capsys.readouterr().err
    for m in ("neural_net", "lightgbm", "catboost"):
        assert s["models"][m]["sidecar_sha256"] == _sha(sidecars[m])
        assert "sidecar_sha256_reason" not in s["models"][m]
    assert s["models"]["xgboost"]["sidecar_sha256"] is None
    assert isinstance(s["models"]["xgboost"].get("sidecar_sha256_reason"), str)
    assert s["models"]["xgboost"]["sidecar_sha256_reason"]
    assert (RIN / "best_model.meta.json").read_bytes() == baseline


def test_u1_all_fail_mixed_sidecars_no_baseline(tmp_path, monkeypatch):
    sidecars = {
        "neural_net": b'{"model_type": "neural_net", "training_metrics": {"r2": 0.2}}',
        "lightgbm": None,
        "xgboost": b'{"model_type": "xgboost", "training_metrics": {"r2": 0.4}}',
        "catboost": None,
    }
    plan = {"neural_net": 1, "lightgbm": 1, "xgboost": 2, "catboost": 1}
    s, _ = _compare(tmp_path, monkeypatch, plan, own_only=True, sidecars=sidecars, want_rc=1)  # [B136 s308a] no outcome record: a code fault, exit 1
    assert s["winner_best_effort"] == {"model_type": None, "score": None}
    assert not (RIN / "best_model.meta.json").exists()
    assert s["models"]["neural_net"]["sidecar_sha256"] == _sha(sidecars["neural_net"])
    assert s["models"]["xgboost"]["sidecar_sha256"] == _sha(sidecars["xgboost"])
    for m in ("lightgbm", "catboost"):
        assert s["models"][m]["sidecar_sha256"] is None
        assert isinstance(s["models"][m].get("sidecar_sha256_reason"), str) and s["models"][m]["sidecar_sha256_reason"]


def test_u1_success_without_sidecar_records_null_and_reason(tmp_path, monkeypatch):
    sidecars = {"neural_net": None}
    s, _ = _compare(tmp_path, monkeypatch, {m: 0 for m in FAMILIES}, own_only=True, sidecars=sidecars)
    nn = s["models"]["neural_net"]
    assert nn["sidecar_sha256"] is None
    assert isinstance(nn.get("sidecar_sha256_reason"), str) and nn["sidecar_sha256_reason"]
    assert "exit 0" in nn["sidecar_sha256_reason"]


def test_u1_diagnostics_full_pointer_carries_sidecar_sha256(tmp_path, monkeypatch):
    sidecars = {
        "neural_net": b'{"model_type": "neural_net", "training_metrics": {"r2": 0.1}}',
        "lightgbm": None,
        "xgboost": b'{"model_type": "xgboost", "training_metrics": {"r2": 0.4}}',
        "catboost": b'{"model_type": "catboost", "training_metrics": {"r2": 0.2}}',
    }
    plan = {"neural_net": 0, "lightgbm": 1, "xgboost": 0, "catboost": 0}
    s, _ = _compare(tmp_path, monkeypatch, plan, own_only=True, sidecars=sidecars,
                    extra={"enable_diagnostics": True, "diagnostics_level": "full"})
    ptr = json.loads((Path("diagnostics_outputs") / "compare_models_summary_latest.json").read_text())
    assert ptr["models"] == s["models"]
    assert ptr["models"]["xgboost"]["sidecar_sha256"] == _sha(sidecars["xgboost"])
    assert ptr["models"]["lightgbm"]["sidecar_sha256"] is None
    assert ptr["models"]["lightgbm"]["sidecar_sha256_reason"]
