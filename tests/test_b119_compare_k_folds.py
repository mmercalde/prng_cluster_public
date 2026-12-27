"""Exercise the real compare and child CLI wiring with all fits stubbed."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import meta_prediction_optimizer_anti_overfit as optimizer
from tests.scored_rows_stub import write_scored_rows
from agents.registry.parameter_registry import ParamType, get_registry


ROWS = {"neural_net": 4, "lightgbm": 16, "xgboost": 14, "catboost": 30}
SCORES = {model: index / 10 for index, model in enumerate(ROWS)}
CHECKPOINTS = {
    "neural_net": "best_model.pth",
    "lightgbm": "best_model.txt",
    "xgboost": "best_model.json",
    "catboost": "best_model.cbm",
}


class FitStubbed(Exception):
    pass


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("S88_COMPARE_MODELS_CHILD", raising=False)
    monkeypatch.delenv("S88_COMPARE_FOLD_RECORD", raising=False)
    monkeypatch.setattr(optimizer, "_item4_row_stamp_check", lambda *_: None)
    monkeypatch.setattr(optimizer, "_b136_input_fault", lambda *_, **__: None)
    monkeypatch.setattr(optimizer, "r16_holdout_record", lambda *_: {"draw_count": 1})
    monkeypatch.setattr(optimizer, "initialize_cuda_early", lambda: False)
    Path("history.json").write_text("[1]")
    write_scored_rows()     # Step 5 opens the scored file itself (tests/scored_rows_stub.py)
    argv = ["optimizer.py", "--survivors", "stub.json", "--lottery-data", "history.json",
            "--trials", "2", "--record-training-input", "off"]

    cls = optimizer.AntiOverfitMetaOptimizer
    constructor = inspect.signature(cls.__init__)

    def init(self, **kwargs):
        bound = constructor.bind(self, **kwargs)
        self.model_type = bound.arguments["model_type"]
        self.k_folds = bound.arguments["k_folds"]
        self.X_train_val = [[0]] * ROWS[self.model_type]
        self.data_context = {"fingerprint_hash": "stub"}

    seen = {}

    def run(self, *, n_trials):
        assert n_trials == 2
        seen[self.model_type] = self.k_folds, self.data_context.copy()
        sidecar = os.environ.get("S88_COMPARE_CHILD_SIDECAR")
        if sidecar:
            model_path = Path("models/reinforcement", CHECKPOINTS[self.model_type])
            model_path.write_bytes(f"{self.model_type}:{self.k_folds}".encode())
            Path(sidecar).write_text(json.dumps({
                "training_metrics": {"r2": SCORES[self.model_type]},
                "data_context": self.data_context,
            }))
        raise FitStubbed

    monkeypatch.setattr(cls, "__init__", init)
    monkeypatch.setattr(cls, "run", run)
    return argv, seen


def compare(cli, monkeypatch, requested, enabled, missing=None):
    argv, seen = cli
    commands = {}

    def child(cmd, *, env, **_):
        model = cmd[cmd.index("--model-type") + 1]
        commands[model] = cmd[2:]
        if model == missing:
            return subprocess.CompletedProcess(cmd, 1)
        with monkeypatch.context() as child_patch:
            child_patch.setattr(sys, "argv", cmd[1:])
            for key, value in env.items():
                child_patch.setenv(key, value)
            with pytest.raises(FitStubbed):
                optimizer.main()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", child)
    compare_flag = "--compare-models" if enabled else "--compare"
    argv = [*argv, compare_flag, "--enable-diagnostics", "--diagnostics-level", "full",
            "--k-folds", str(requested)]
    if enabled:
        argv.append("--apply-compare-k-folds")
    monkeypatch.setattr(sys, "argv", argv)
    assert optimizer.main() == 0
    path, = Path("diagnostics_outputs").glob("compare_models_summary_S88_*.json")
    summary = json.loads(path.read_text())
    latest = json.loads(Path("diagnostics_outputs/compare_models_summary_latest.json").read_text())
    assert latest["compare_k_folds"] == summary["compare_k_folds"]
    return commands, seen, summary


@pytest.mark.parametrize(("requested", "enabled", "applied", "expected"), [
    (22, False, 5, [4, 5, 5, 5]),
    (22, True, 22, [4, 16, 14, 22]),
    (0, True, 0, [2, 2, 2, 2]),
])
def test_compare_cli(cli, monkeypatch, requested, enabled, applied, expected):
    commands, seen, summary = compare(cli, monkeypatch, requested, enabled)
    effective = dict(zip(ROWS, expected))
    fold_record = {"requested": requested, "passed": requested if enabled else None,
                   "forward_enabled": enabled}
    assert summary["compare_k_folds"] == {
        **fold_record, "effective_by_model": effective, "effective_reason_by_model": {}}
    assert commands.keys() == ROWS.keys() == seen.keys()
    root = Path("models/reinforcement/compare_models", summary["run_id"])
    for model, cmd in commands.items():
        if enabled:
            assert cmd[cmd.index("--k-folds") + 1] == str(requested)
        else:
            assert "--k-folds" not in cmd
        assert seen[model][0] == applied
        sidecar = (root / model / "best_model.meta.json").read_bytes()
        assert json.loads(sidecar)["data_context"]["compare_k_folds"] == {
            **fold_record, "effective": effective[model]}
        assert summary["models"][model]["sidecar_sha256"] == hashlib.sha256(sidecar).hexdigest()
        assert (root / model / CHECKPOINTS[model]).read_bytes() == f"{model}:{applied}".encode()
    assert summary["winner_best_effort"]["model_type"] == "catboost"
    assert Path("models/reinforcement/best_model.cbm").read_bytes() == f"catboost:{applied}".encode()


def test_failed_child_without_sidecar(cli, monkeypatch):
    _, _, summary = compare(cli, monkeypatch, 9, True, missing="lightgbm")
    assert summary["compare_k_folds"]["effective_by_model"] == {
        "neural_net": 4, "lightgbm": None, "xgboost": 9, "catboost": 9}
    assert summary["models"]["lightgbm"]["returncode"] == 1
    assert summary["compare_k_folds"]["effective_reason_by_model"] == {"lightgbm": "child_failed"}


@pytest.mark.parametrize("child_marker", [False, True])
def test_fold_record_requires_child_context(cli, monkeypatch, child_marker):
    argv, seen = cli
    if child_marker:
        monkeypatch.setenv("S88_COMPARE_MODELS_CHILD", "1")
    else:
        monkeypatch.setenv("S88_COMPARE_FOLD_RECORD", "{}")
    monkeypatch.setattr(sys, "argv", [*argv, "--k-folds", "7", "--apply-compare-k-folds"])
    with pytest.raises(FitStubbed):
        optimizer.main()
    assert seen["catboost"] == (7, {"fingerprint_hash": "stub",
                                    "lottery_data": {
                                        "file": "history.json",
                                        "file_sha256": hashlib.sha256(b"[1]").hexdigest(),
                                    },
                                    "holdout_data": {"draw_count": 1}})


def test_switch_registry():
    spec = get_registry("meta_prediction_optimizer_anti_overfit.py").get_param("apply_compare_k_folds")
    assert spec.cli_flag == "--apply-compare-k-folds"
    assert spec.param_type == ParamType.BOOL
    assert spec.default is False
