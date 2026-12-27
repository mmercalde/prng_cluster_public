"""[s463a] Claude attack on B119 fix round 1 (cx-b119f): compare mode passes --k-folds to its children behind
apply_compare_k_folds and records the fold counts.

Every fit is stubbed (the stubbing of tests/test_b119_compare_k_folds.py and tests/test_s453a_b119_attack.py);
no real data, no GPU. Tests named test_finding_* fail on BASE_SHA 53e19fc + package_cx_b119f and name the finding
they show (docs/drafts/b119_fix_r1_attack_20261220/ATTACK_s463a.md). The other tests pass and kill mutants the
shipped tests let through.
"""

import inspect
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

import pytest

import meta_prediction_optimizer_anti_overfit as optimizer
from tests.scored_rows_stub import write_scored_rows
from agents.registry.parameter_registry import get_registry

REPO = Path(__file__).resolve().parent.parent
ROWS = {"neural_net": 4, "lightgbm": 16, "xgboost": 14, "catboost": 30}
SCORES = {model: index / 10 for index, model in enumerate(ROWS)}
CHECKPOINTS = {"neural_net": "best_model.pth", "lightgbm": "best_model.txt",
               "xgboost": "best_model.json", "catboost": "best_model.cbm"}


class FitStubbed(Exception):
    pass


def _base(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for var in ("S88_COMPARE_MODELS_CHILD", "S88_COMPARE_FOLD_RECORD", "S88_COMPARE_CHILD_SIDECAR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(optimizer, "_item4_row_stamp_check", lambda *_: None)
    monkeypatch.setattr(optimizer, "_b136_input_fault", lambda *_, **__: None)
    monkeypatch.setattr(optimizer, "r16_holdout_record", lambda *_: {"draw_count": 1})
    monkeypatch.setattr(optimizer, "initialize_cuda_early", lambda: False)
    Path("history.json").write_text("[1]")
    write_scored_rows()     # Step 5 opens the scored file itself (tests/scored_rows_stub.py)
    return ["optimizer.py", "--survivors", "stub.json", "--lottery-data", "history.json",
            "--record-training-input", "off"]


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """Constructor stubbed, run() stubbed: each child writes its sidecar and a checkpoint, then stops."""
    argv = _base(tmp_path, monkeypatch) + ["--trials", "2"]
    cls = optimizer.AntiOverfitMetaOptimizer
    constructor = inspect.signature(cls.__init__)

    def init(self, **kwargs):
        bound = constructor.bind(self, **kwargs)
        self.model_type = bound.arguments["model_type"]
        self.k_folds = bound.arguments["k_folds"]
        self.X_train_val = [[0]] * ROWS[self.model_type]
        self.data_context = {"fingerprint_hash": "stub"}

    def run(self, *, n_trials):
        sidecar = os.environ.get("S88_COMPARE_CHILD_SIDECAR")
        if sidecar:
            Path(sidecar).write_text(json.dumps({"training_metrics": {"r2": SCORES[self.model_type]},
                                                 "data_context": self.data_context}))
            Path("models/reinforcement", CHECKPOINTS[self.model_type]).write_bytes(b"stub")
        raise FitStubbed

    monkeypatch.setattr(cls, "__init__", init)
    monkeypatch.setattr(cls, "run", run)
    return argv


def compare(argv, monkeypatch, extra, *, after=None):
    """Run the real compare parent; each child runs main() in-process. after(model, sidecar_path) may rewrite
    the child's sidecar and returns the exit code the parent sees (None = the child's own)."""
    def child(cmd, *, env, **_):
        model = cmd[cmd.index("--model-type") + 1]
        rc = 0
        with monkeypatch.context() as cp:
            cp.setattr(sys, "argv", cmd[1:])
            for key, value in env.items():
                cp.setenv(key, value)
            try:
                optimizer.main()
            except FitStubbed:
                rc = 0
            except SystemExit as exc:
                rc = exc.code if isinstance(exc.code, int) else 1
        if after is not None:
            forced = after(model, Path(env["S88_COMPARE_CHILD_SIDECAR"]))
            rc = rc if forced is None else forced
        return subprocess.CompletedProcess(cmd, rc)

    monkeypatch.setattr(subprocess, "run", child)
    monkeypatch.setattr(sys, "argv", [*argv, "--compare-models", "--enable-diagnostics",
                                      "--diagnostics-level", "full", *extra])
    rc = optimizer.main()
    path, = Path("diagnostics_outputs").glob("compare_models_summary_S88_*.json")
    return rc, json.loads(path.read_text())


# --- BREAK A: a --trials 1 child runs the single-shot fit (no KFold) but records an effective fold count ------------

def _child_real_run(tmp_path, monkeypatch, trials):
    """Constructor stubbed, the REAL run() and _run_single_model(): the branch on n_trials decides whether CV runs.
    The single-shot trainer and the Optuna (KFold) path are both stubbed to stop at their entry."""
    argv = _base(tmp_path, monkeypatch)
    cls = optimizer.AntiOverfitMetaOptimizer
    constructor = inspect.signature(cls.__init__)
    seen = {}

    class Trainer:
        def train_model(self_t, model_type, *a, **k):
            seen["path"] = "single-shot (simple 80/20 split, no KFold)"
            raise FitStubbed

    def init(self, **kwargs):
        bound = constructor.bind(self, **kwargs)
        self.model_type = bound.arguments["model_type"]
        self.k_folds = bound.arguments["k_folds"]
        self.compare_models = False
        self.X_train_val = [[0.0]] * 30
        self.y_train_val = [0.0] * 30
        self.data_context = {"fingerprint_hash": "stub"}
        self.signal_quality = {"prediction_allowed": True}
        self.logger = logging.getLogger("s463a")
        self.trainer = Trainer()

    def optuna_path(self, n_trials):
        seen["path"] = f"optuna, {n_trials} trials, KFold n_splits={self._s115_effective_folds()}"
        raise FitStubbed

    monkeypatch.setattr(cls, "__init__", init)
    monkeypatch.setattr(cls, "_run_optuna_optimization", optuna_path)

    real_run = cls.run

    def run(self, *, n_trials):
        seen["record"] = dict(self.data_context.get("compare_k_folds") or {})
        return real_run(self, n_trials=n_trials)

    monkeypatch.setattr(cls, "run", run)
    monkeypatch.setenv("S88_COMPARE_MODELS_CHILD", "1")
    monkeypatch.setenv("S88_COMPARE_FOLD_RECORD",
                       json.dumps({"forward_enabled": True, "requested": 9, "passed": 9}))
    monkeypatch.setattr(sys, "argv", [*argv, "--model-type", "catboost", "--trials", str(trials), "--k-folds", "9"])
    with pytest.raises(FitStubbed):
        optimizer.main()
    return seen


def test_optuna_child_records_the_folds_it_splits_into(tmp_path, monkeypatch):
    """Control: --trials 2 goes to the Optuna path, whose objective builds KFold(n_splits=9); effective 9 is true."""
    seen = _child_real_run(tmp_path, monkeypatch, 2)
    assert seen["path"].startswith("optuna, 2 trials, KFold n_splits=9")
    assert seen["record"]["effective"] == 9


def test_finding_single_shot_child_records_folds_it_never_ran(tmp_path, monkeypatch):
    """A single-shot child takes a plain 80/20 split. Its sidecar must say why effective folds are null."""
    seen = _child_real_run(tmp_path, monkeypatch, 1)
    assert seen["path"].startswith("single-shot")
    assert seen["record"]["effective"] is None
    assert seen["record"]["effective_reason"] == "no_cv_single_shot"


def test_compare_summary_distinguishes_single_shot_from_failure(cli, monkeypatch):
    rc, summary = compare(cli, monkeypatch, ["--trials", "1", "--k-folds", "9", "--apply-compare-k-folds"],
                          after=lambda model, _: 1 if model == "lightgbm" else None)
    assert rc == 0
    folds = summary["compare_k_folds"]
    assert folds["effective_by_model"] == dict.fromkeys(ROWS)
    assert folds["effective_reason_by_model"] == {
        **dict.fromkeys(ROWS, "no_cv_single_shot"), "lightgbm": "child_failed"}


# --- Kill S5 again: an exit-0 child whose sidecar is not JSON -------------------------------------------------------

@pytest.mark.parametrize("bad", [b"{not json", b"\xff\xfe\x00"], ids=["malformed", "not_utf8"])
def test_successful_child_with_unreadable_sidecar_gets_null_effective(cli, monkeypatch, bad):
    """Round 1's rc gate made the B94 S5 killer unreachable (its malformed child exits non-zero). An exit-0
    child can still leave bytes json.loads refuses (ValueError / UnicodeDecodeError): the compare must finish,
    the family is unscored and its effective folds null."""
    def after(model, sidecar):
        if model == "lightgbm":
            sidecar.write_bytes(bad)
        return None
    rc, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"], after=after)
    assert rc == 0
    assert summary["models"]["lightgbm"]["returncode"] == 0
    assert summary["models"]["lightgbm"]["score_best_effort"] is None
    assert summary["compare_k_folds"]["effective_by_model"] == {
        "neural_net": 4, "lightgbm": None, "xgboost": 9, "catboost": 9}


def test_successful_child_sidecar_without_fold_record_gets_null_effective(cli, monkeypatch):
    """An exit-0 child whose sidecar has data_context but no compare_k_folds (KeyError branch) -> null."""
    def after(model, sidecar):
        if model == "xgboost":
            doc = json.loads(sidecar.read_text())
            doc["data_context"].pop("compare_k_folds")
            sidecar.write_text(json.dumps(doc))
        return None
    rc, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"], after=after)
    assert rc == 0
    assert summary["compare_k_folds"]["effective_by_model"]["xgboost"] is None
    assert summary["models"]["xgboost"]["score_best_effort"] == SCORES["xgboost"]


def test_exit0_child_with_nonfinite_score_keeps_effective(cli, monkeypatch):
    """B1 nulls effective only for a non-zero exit. An exit-0 child whose r2 is NaN ran its CV: it is unscored
    (B94 F5) but its fold count stays. Kills a gate written `rc == 0 and _b94_nonfinite is None`, which every
    shipped test lets through."""
    def after(model, sidecar):
        if model == "xgboost":
            doc = json.loads(sidecar.read_text())
            doc["training_metrics"]["r2"] = float("nan")
            sidecar.write_text(json.dumps(doc))
        return None
    rc, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"], after=after)
    assert rc == 0
    assert summary["models"]["xgboost"]["score_best_effort"] is None
    assert "not finite" in summary["models"]["xgboost"]["score_excluded"]
    assert summary["compare_k_folds"]["effective_by_model"]["xgboost"] == 9


# --- Kill `rc <= 0`: a child killed by a signal after writing its sidecar -------------------------------------------

def test_signal_killed_child_with_sidecar_gets_null_effective(cli, monkeypatch):
    """subprocess.run reports a child killed by SIGKILL as returncode -9. B1: any non-zero exit -> null. The
    shipped tests use only exit 1 and 2, so a gate written `rc <= 0` passes them."""
    rc, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"],
                          after=lambda model, _: -9 if model == "catboost" else None)
    assert rc == 0
    assert summary["models"]["catboost"]["returncode"] == -9
    assert summary["compare_k_folds"]["effective_by_model"]["catboost"] is None
    assert summary["compare_k_folds"]["effective_by_model"]["xgboost"] == 9


# --- B3 / N1: the registry range is the manifest range ---------------------------------------------------------------

def test_registry_k_folds_bounds_equal_manifest_bounds():
    """B3: the registry k_folds range is [3, 20], the manifest's parameter_bounds. No shipped test pins it (READY's
    B3 check was scratch-only): max_value 10 or 21 passes every shipped suite."""
    spec = get_registry("meta_prediction_optimizer_anti_overfit.py").get_param("k_folds")
    bounds = json.loads((REPO / "agent_manifests" / "reinforcement.json").read_text())["parameter_bounds"]["k_folds"]
    assert (spec.min_value, spec.max_value) == (bounds["min"], bounds["max"]) == (3, 20)
    assert all(spec.validate_value(v)[0] for v in range(3, 21))
    assert not spec.validate_value(2)[0] and not spec.validate_value(21)[0]
