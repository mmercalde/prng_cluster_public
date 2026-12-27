"""[s453a] Claude attack on B119 (compare mode passes --k-folds to its children, behind a switch).

Every fit is stubbed (the same stubbing as tests/test_b119_compare_k_folds.py); no real data, no GPU.
Tests named test_finding_* fail on BASE_SHA 8c9d917 + package_cx_b119 and name the finding they show
(ATTACK_s453a.md). The other tests pass and pin cases the shipped suite does not reach.
"""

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

REPO = Path(__file__).resolve().parent.parent
ROWS = {"neural_net": 4, "lightgbm": 16, "xgboost": 14, "catboost": 30}
SCORES = {model: index / 10 for index, model in enumerate(ROWS)}
CHECKPOINTS = {"neural_net": "best_model.pth", "lightgbm": "best_model.txt",
               "xgboost": "best_model.json", "catboost": "best_model.cbm"}


class FitStubbed(Exception):
    pass


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for var in ("S88_COMPARE_MODELS_CHILD", "S88_COMPARE_FOLD_RECORD", "S88_COMPARE_CHILD_SIDECAR"):
        monkeypatch.delenv(var, raising=False)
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
    behaviour = {"degenerate": set()}

    def init(self, **kwargs):
        bound = constructor.bind(self, **kwargs)
        self.model_type = bound.arguments["model_type"]
        self.k_folds = bound.arguments["k_folds"]
        self.X_train_val = [[0]] * ROWS[self.model_type]
        self.data_context = {"fingerprint_hash": "stub"}
        self.signal_quality = {"signal_status": "degenerate"}

    seen = {}

    def run(self, *, n_trials):
        seen[self.model_type] = self.k_folds, self.data_context.copy()
        sidecar = os.environ.get("S88_COMPARE_CHILD_SIDECAR")
        if sidecar:
            Path(sidecar).write_text(json.dumps({"training_metrics": {"r2": SCORES[self.model_type]},
                                                 "data_context": self.data_context}))
            if self.model_type in behaviour["degenerate"]:
                # the degenerate early-out: sidecar written, no KFold built, no fold run (optimizer :2340-2365)
                self.degenerate_exit = True
                return {}, None
            Path("models/reinforcement", CHECKPOINTS[self.model_type]).write_bytes(
                f"{self.model_type}:{self.k_folds}".encode())
        raise FitStubbed

    monkeypatch.setattr(cls, "__init__", init)
    monkeypatch.setattr(cls, "run", run)
    return argv, seen, behaviour


def compare(cli, monkeypatch, extra, *, fail_after_sidecar=None):
    argv, seen, _ = cli
    commands, envs = {}, {}

    def child(cmd, *, env, **_):
        model = cmd[cmd.index("--model-type") + 1]
        commands[model] = cmd[2:]
        envs[model] = {k: v for k, v in env.items() if k.startswith(("S88_", "B136"))}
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
        if model == fail_after_sidecar:
            rc = 1  # the child wrote its sidecar, then died (killed, or a later error)
        return subprocess.CompletedProcess(cmd, rc)

    monkeypatch.setattr(subprocess, "run", child)
    monkeypatch.setattr(sys, "argv", [*argv, "--compare-models", "--enable-diagnostics",
                                      "--diagnostics-level", "full", *extra])
    rc = optimizer.main()
    path, = Path("diagnostics_outputs").glob("compare_models_summary_S88_*.json")
    summary = json.loads(path.read_text())
    return rc, commands, envs, seen, summary


def test_negative_request_forwarded_and_clamped(cli, monkeypatch):
    """--k-folds -3 with the switch on: every child gets -3, runs at the S124 floor 2, and records both."""
    rc, commands, _, seen, summary = compare(cli, monkeypatch, ["--k-folds", "-3", "--apply-compare-k-folds"])
    assert rc == 0
    for model, cmd in commands.items():
        assert cmd[cmd.index("--k-folds") + 1] == "-3"
        assert seen[model][0] == -3
    assert summary["compare_k_folds"] == {"forward_enabled": True, "requested": -3, "passed": -3,
                                          "effective_by_model": dict.fromkeys(ROWS, 2),
                                          "effective_reason_by_model": {}}


def test_switch_on_without_k_folds_passes_the_parser_default(cli, monkeypatch):
    """Switch on, no --k-folds: the parent's parser default (5) is requested, passed and forwarded."""
    rc, commands, _, seen, summary = compare(cli, monkeypatch, ["--apply-compare-k-folds"])
    assert rc == 0
    assert all(cmd[cmd.index("--k-folds") + 1] == "5" for cmd in commands.values())
    assert summary["compare_k_folds"]["requested"] == summary["compare_k_folds"]["passed"] == 5
    assert summary["compare_k_folds"]["effective_by_model"] == {"neural_net": 4, "lightgbm": 5,
                                                                 "xgboost": 5, "catboost": 5}


def test_switch_off_env_record_reaches_every_child(cli, monkeypatch):
    """Switch off (READY: recording is always on): each child still gets the fold record in its environment."""
    _, commands, envs, _, _ = compare(cli, monkeypatch, ["--k-folds", "9"])
    for model in ROWS:
        assert "--k-folds" not in commands[model]
        assert json.loads(envs[model]["S88_COMPARE_FOLD_RECORD"]) == {
            "forward_enabled": False, "requested": 9, "passed": None}


def test_degenerate_child_effective_recorded_without_cv(cli, monkeypatch):
    """F1: a degenerate child exits 2 after writing its sidecar, so the summary records null effective folds."""
    cli[2]["degenerate"].add("lightgbm")
    rc, _, _, _, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"])
    assert rc == 0
    assert summary["models"]["lightgbm"]["returncode"] == 2
    assert summary["compare_k_folds"]["effective_by_model"]["lightgbm"] is None


def test_finding_failed_child_with_sidecar_gets_null_effective(cli, monkeypatch):
    """F1 (fails on the package): a child that exited non-zero is not scored and cannot win
    (meta_prediction_optimizer_anti_overfit.py:797), but its fold count is still read from the same
    sidecar (:802-806) and recorded as effective. READY: 'A child without a readable fold record has null
    effective folds' - the score's rc gate is not applied to the fold record."""
    rc, _, _, _, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"],
                                   fail_after_sidecar="lightgbm")
    assert rc == 0
    assert summary["models"]["lightgbm"]["returncode"] == 1
    assert summary["models"]["lightgbm"]["score_best_effort"] is None
    assert summary["compare_k_folds"]["effective_by_model"]["lightgbm"] is None


def test_child_record_passed_is_the_parents_claim(cli, monkeypatch):
    """The child copies 'passed' from the parent's environment and never compares it with its own parsed
    --k-folds: a child given another value records the parent's. (Pins today's behaviour; F3.)"""
    argv, seen, _ = cli
    monkeypatch.setenv("S88_COMPARE_MODELS_CHILD", "1")
    monkeypatch.setenv("S88_COMPARE_FOLD_RECORD",
                       json.dumps({"forward_enabled": True, "requested": 22, "passed": 22}))
    monkeypatch.setattr(sys, "argv", [*argv, "--k-folds", "7"])
    with pytest.raises(FitStubbed):
        optimizer.main()
    k, ctx = seen["catboost"]
    assert k == 7
    assert ctx["compare_k_folds"] == {"forward_enabled": True, "requested": 22, "passed": 22, "effective": 7}


def _ready_manifest_insertion():
    """READY_cx_b119.md 'For the owner': default_params gains apply_compare_k_folds: false."""
    dp = json.loads((REPO / "agent_manifests" / "reinforcement.json").read_text())["default_params"]
    return {**dp, "apply_compare_k_folds": False}


def test_finding_applied_types_lacks_the_switch():
    """F2 (fails on the package): once the owner hand-lands READY's default_params insertion,
    tests/test_watcher_applied_record.py::test_registry_covers_manifest_defaults (:903-922) goes red,
    and every applied record writes the switch as '<unlisted>' (agents/watcher_applied_types.py:126-135)."""
    from agents import watcher_applied_types as types
    unlisted = [k for k in _ready_manifest_insertion() if types.spec_for(5, k) is None]
    assert unlisted == []


@pytest.mark.parametrize("value, emitted", [("absent", False), (False, False), (True, True)])
def test_watcher_named_argument_rule(value, emitted):
    """The named-argument bool rule in WatcherAgent.run_step: True emits the bare flag, False and
    absent emit nothing; --k-folds 20 is emitted in every case. Re-stated here, not imported (the builder is
    inline in run_step)."""
    src = (REPO / "agents" / "watcher_agent.py").read_text().splitlines()
    start = src.index("                # Boolean flag-only behavior")
    rule = "\n".join(src[start:start + 7])
    assert "isinstance(value, bool)" in rule and "continue" in rule
    params = {"k_folds": 20} if value == "absent" else {"k_folds": 20, "apply_compare_k_folds": value}
    cmd = []
    for key, val in params.items():
        cli_key = key.replace("_", "-")
        if isinstance(val, bool):
            if val:
                cmd.append(f"--{cli_key}")
            continue
        cmd.extend([f"--{cli_key}", str(val)])
    assert cmd[:2] == ["--k-folds", "20"]
    assert ("--apply-compare-k-folds" in cmd) is emitted
