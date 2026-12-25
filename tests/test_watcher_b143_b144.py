"""CPU fixture coverage for WATCHER outcomes and Step 3 history freshness."""

import fcntl
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from agents import watcher_agent as wa
from chapter_13_triggers import Chapter13TriggerManager
from utils import step2_config as s2


ROOT = Path(__file__).resolve().parents[1]
AGGREGATE = "survivors_with_scores.json"
RECORD = "survivors_with_scores.history_inputs.json"


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wa, "check_safety", lambda: True)
    monkeypatch.setattr(wa, "read_loopback_policy", lambda: None)
    monkeypatch.setattr(wa, "_why_run_start", lambda logger: None)
    monkeypatch.setattr(wa, "info_texts_enabled", lambda: False)
    monkeypatch.setattr(wa, "PROGRESS_DISPLAY_AVAILABLE", False)
    monkeypatch.setattr(wa, "TRAINING_HEALTH_CHECK_AVAILABLE", False)
    monkeypatch.setattr(wa.time, "sleep", lambda seconds: None)
    monkeypatch.setattr("why_report_auto.auto_run", lambda logger: None)
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.retry_counts = {}
    agent._notify_complete = lambda context: None
    agent.evaluate_results = lambda step, result, attempt: (
        SimpleNamespace(recommended_action="proceed" if result["success"] else "escalate"), None)
    agent.execute_decision = lambda decision, context: (
        decision.recommended_action == "proceed" and agent._handle_proceed(agent.current_step, context))
    return agent


@pytest.mark.parametrize("step,results,action,expected", [
    (3, [{"success": True}], None, {"success": True}),
    (6, [{"success": True}], None, {"success": True}),
    (0, [{"success": False, "return_code": 3}], None,
     {"success": False, "failed_step": 0, "return_code": 3}),
    (3, [None], None, {"success": False, "failed_step": 3, "return_code": None}),
    (3, [{"success": True, "return_code": 0}], "escalate",
     {"success": False, "failed_step": 3, "return_code": 0}),
    (1, [{wa.STEP1_SEARCH_RESULT_KEY: "no_open_search"}], None, {"success": False}),
])
def test_pipeline_outcome(pipeline, step, results, action, expected):
    remaining = iter(results)
    pipeline.run_step = lambda *args, **kwargs: next(remaining)
    if action:
        pipeline.evaluate_results = lambda *args: (SimpleNamespace(recommended_action=action), None)
    assert pipeline.run_pipeline(step, step) == expected
    assert list(remaining) == []
    assert pipeline._pipeline_running is False


def test_retry_that_recovers_is_a_success(pipeline):
    calls = iter([{"success": False, "return_code": 5}, {"success": True}])
    pipeline.run_step = lambda *args, **kwargs: next(calls)
    original = pipeline.execute_decision
    pipeline.evaluate_results = lambda step, result, attempt: (
        SimpleNamespace(recommended_action="proceed" if result["success"] else "retry"), None)
    pipeline.execute_decision = lambda decision, context: (
        decision.recommended_action == "retry" or original(decision, context))
    assert pipeline.run_pipeline(3, 3) == {"success": True}
    assert list(calls) == []


@pytest.mark.parametrize("case", ["safety_before", "safety_between", "empty", "passed_before_end"])
def test_pipeline_incomplete_without_step_failure(pipeline, monkeypatch, case):
    pipeline.run_step = lambda *args, **kwargs: pytest.fail("unexpected step dispatch")
    if case == "safety_before":
        monkeypatch.setattr(wa, "open", lambda path: io.StringIO("fixture halt"), raising=False)
        monkeypatch.setattr(wa, "check_safety", lambda: False)
        outcome = pipeline.run_pipeline(3, 3)
    elif case == "safety_between":
        safe = iter([True, False])
        monkeypatch.setattr(wa, "check_safety", lambda: next(safe))
        outcome = pipeline.run_pipeline(3, 3)
    elif case == "passed_before_end":
        pipeline.run_step = lambda *args, **kwargs: {"success": True}
        outcome = pipeline.run_pipeline(6, 7)
    else:
        outcome = pipeline.run_pipeline(4, 3)
    assert outcome["success"] is False
    assert "failed_step" not in outcome


def test_pipeline_preserves_the_loopback_refusal(pipeline, monkeypatch):
    refusal = {"success": False, "loopback_start_refused": True, "error": "fixture refusal"}
    monkeypatch.setattr(wa, "read_loopback_policy", lambda: {"mode": "on"})
    monkeypatch.setattr(wa, "_loopback_process", lambda pid: None)
    monkeypatch.setattr(wa, "read_current_generation", lambda: None)
    pipeline._loopback_resume = lambda state: refusal
    pipeline.run_step = lambda *args, **kwargs: pytest.fail("refused before dispatch")
    assert pipeline.run_pipeline(1, 1) is refusal


@pytest.mark.parametrize("outcome,code", [
    ({"success": True}, 0),
    (None, 0),
    ({"success": False}, 0),
    ({"success": False, "blocked_by": "step1_partial_warm_start_pin"}, 1),
    ({"success": False, "blocked_by": "safety_halt"}, 1),
    ({"success": False, "failed_step": 3, "return_code": 4}, 1),
    ({"success": False, "failed_step": 3, "return_code": 3}, 1),
    ({"success": False, "failed_step": 3, "return_code": 2}, 1),
    ({"success": False, "loopback_start_refused": True, "error": "fixture",
      "failed_step": 3, "return_code": 7}, 3),
    ({"success": False, "failed_step": 0, "return_code": 7}, 7),
    ({"success": False, "failed_step": 3, "return_code": 0}, 1),
    ({"success": False, "failed_step": 3, "return_code": None}, 1),
    ({"success": False, "failed_step": 3, "return_code": -15}, 1),
    ({"success": False, "failed_step": 3, "return_code": "7"}, 1),
    ({"success": False, "failed_step": 3, "return_code": 255}, 255),
    ({"success": False, "failed_step": 3, "return_code": 512}, 255),
])
def test_direct_cli_exit(monkeypatch, tmp_path, outcome, code):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: SimpleNamespace(
        run_pipeline=lambda *args, **kwargs: outcome))
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--run-pipeline", "--no-llm"])
    if code:
        with pytest.raises(SystemExit) as result:
            wa.main()
        assert result.value.code == code
    else:
        assert wa.main() is None


def test_direct_cli_passes_on_child_exit_5_to_254(monkeypatch, tmp_path):
    """s488a M-S (owner 2026-12-22 10:06 AM): a child exit from 5 to 254 reaches the shell unchanged."""
    monkeypatch.chdir(tmp_path)
    outcome = {"success": False, "failed_step": 3}
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: SimpleNamespace(
        run_pipeline=lambda *args, **kwargs: outcome))
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--run-pipeline", "--no-llm"])
    for code in range(5, 255):
        outcome["return_code"] = code
        with pytest.raises(SystemExit) as result:
            wa.main()
        assert result.value.code == code, code


def test_approve_child_exit_two_is_archived_and_exits_one(monkeypatch, tmp_path):
    """E2 (s488a suggestion applied in the landing staging, owner 2026-12-20 4:55 PM block): exit 2 on
    --approve means only "refused, nothing ran, request pending" (argparse, --dry-run). A step that ran
    and exited 2 is archived failed_by_cli and exits 1."""
    monkeypatch.chdir(tmp_path)
    request = {"request_id": "fixture-req", "status": "pending", "steps_to_run": [3, 5, 6],
               "action_required": "retrain"}
    (tmp_path / "pending_approval.json").write_text(json.dumps(request))
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.run_pipeline = lambda *args, **kwargs: {"success": False, "failed_step": 3, "return_code": 2}
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: agent)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--approve", "--no-llm"])
    with pytest.raises(SystemExit) as result:
        wa.main()
    assert result.value.code == 1
    assert not (tmp_path / "pending_approval.json").exists()
    archive = tmp_path / "watcher_requests" / "archive"
    assert [json.loads(p.read_text())["status"] for p in archive.glob("*.json")] == ["failed_by_cli"]


def test_direct_cli_safety_stop_after_first_step(pipeline, monkeypatch):
    safe = iter([True, True, False])
    monkeypatch.setattr(wa, "check_safety", lambda: next(safe))
    calls = []

    def step(step_number, *args, **kwargs):
        calls.append(step_number)
        return {"success": True}

    pipeline.run_step = step
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: pipeline)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--run-pipeline", "--no-llm",
                                    "--start-step", "3", "--end-step", "4"])
    with pytest.raises(SystemExit) as result:
        wa.main()
    assert result.value.code == 1
    assert calls == [3]


@pytest.mark.parametrize("outcome,counts", [
    ({"success": True}, True),
    ({"success": False, "loopback_start_refused": True}, False),
    ({"success": False}, False),
    ({"success": 1}, False),
    (None, False),
])
def test_chapter13_cooldown(outcome, counts):
    saved = []
    cooldown = SimpleNamespace(last_retrain_at="previous", runs_since_retrain=5,
                               save=lambda: saved.append(True))
    manager = SimpleNamespace(cooldown=cooldown, watcher_agent=SimpleNamespace(
        run_pipeline=lambda *args: outcome))
    assert Chapter13TriggerManager.execute_learning_loop(manager, [3, 5, 6], None) is counts
    if counts:
        assert saved == [True] and cooldown.runs_since_retrain == 0
        assert cooldown.last_retrain_at != "previous"
    else:
        assert not saved and cooldown.runs_since_retrain == 5
        assert cooldown.last_retrain_at == "previous"


def write_record(run):
    record = {"aggregate_sha256": s2.sha256_file(run / AGGREGATE)}
    for history, field, _ in s2.HIST_FIELDS:
        record[field] = s2.sha256_file(run / f"{history}_history.json")
    (run / RECORD).write_text(json.dumps(record))
    return record


@pytest.fixture
def watcher_step3(monkeypatch, tmp_path):
    manifest = ROOT / "agent_manifests/full_scoring.json"
    (tmp_path / "agent_manifests").mkdir()
    (tmp_path / "agent_manifests" / manifest.name).write_bytes(manifest.read_bytes())
    for path in json.loads(manifest.read_text())["required_inputs"]:
        file = tmp_path / path
        file.write_text("[1]")
        os.utime(file, (10, 10))
    (tmp_path / AGGREGATE).write_text("[]")
    (tmp_path / "other-train.json").write_text("[2]")
    (tmp_path / "other-holdout.json").write_text("[3]")
    (tmp_path / "same-bytes.json").write_text("[1]")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wa, "REPO_ROOT", str(tmp_path))
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.config = SimpleNamespace(force_steps=set(), manifests_dir=str(tmp_path / "agent_manifests"),
                                   get_step_timeout_minutes=lambda step: 1)
    agent._ensure_execution_set = lambda params: None
    agent._run_preflight_check = lambda step, params=None: (True, "fixture")
    dispatched = []

    def stop_at_dispatch(cmd, step, timeout):
        dispatched.append(cmd)
        return subprocess.CompletedProcess(cmd, 3, stdout="", stderr="")

    agent._run_step_streaming = stop_at_dispatch
    return agent, dispatched


@pytest.mark.parametrize("case,should_skip", [
    ("match", True), ("relative_alias", True), ("absolute_alias", True), ("other_pair", True),
    ("train", False), ("holdout", False), ("aggregate", False), ("missing_record", False),
    ("invalid_json", False), ("wrong_shape", False), ("missing_hash", False),
    ("unreadable_record", False), ("missing_history", False), ("empty_arg", False),
    ("bool_arg", False), ("different_cwd", False), ("force", False),
    ("newer_nonhistory_input", False),
])
def test_step3_skip_requires_verified_bytes(
        monkeypatch, tmp_path, watcher_step3, case, should_skip):
    agent, dispatched = watcher_step3
    record = write_record(tmp_path)
    params = {}
    if case in ("train", "holdout"):
        params[f"{case}_history"] = f"other-{case}.json"
    elif case in ("relative_alias", "absolute_alias"):
        params["train_history"] = ("same-bytes.json" if case == "relative_alias"
                                   else str(tmp_path / "same-bytes.json"))
    elif case == "other_pair":
        for history, field, _ in s2.HIST_FIELDS:
            params[f"{history}_history"] = f"other-{history}.json"
            record[field] = s2.sha256_file(params[f"{history}_history"])
        Path(RECORD).write_text(json.dumps(record))
    elif case == "aggregate":
        Path(AGGREGATE).write_text("[{}]")
    elif case == "missing_record":
        Path(RECORD).unlink()
    elif case == "invalid_json":
        Path(RECORD).write_text("{")
    elif case == "wrong_shape":
        Path(RECORD).write_text("[]")
    elif case == "missing_hash":
        record.pop("holdout_history_sha256")
        Path(RECORD).write_text(json.dumps(record))
    elif case == "unreadable_record":
        Path(RECORD).unlink()
        Path(RECORD).mkdir()
    elif case == "missing_history":
        params["train_history"] = "missing.json"
    elif case == "empty_arg":
        params["holdout_history"] = ""
    elif case == "bool_arg":
        params["holdout_history"] = True
        Path("True").write_bytes(Path("holdout_history.json").read_bytes())
    elif case == "different_cwd":
        child = tmp_path / "child"
        child.mkdir()
        for history, _, _ in s2.HIST_FIELDS:
            name = f"{history}_history.json"
            (child / name).write_bytes(Path(name).read_bytes())
        monkeypatch.chdir(child)
    elif case == "force":
        agent.config.force_steps = {3}
    elif case == "newer_nonhistory_input":
        new = Path(AGGREGATE).stat().st_mtime + 1
        os.utime("optimal_scorer_config.json", (new, new))

    result = agent.run_step(3, params)
    assert bool(result.get("skipped")) is should_skip
    assert len(dispatched) == (0 if should_skip else 1)
    for key, value in params.items():
        if dispatched and isinstance(value, str) and value:
            cmd, = dispatched
            assert cmd[cmd.index(f"--{key.replace('_', '-')}") + 1] == value


def shell_fixture(tmp_path, mode, case):
    """Run the real shell prologue and merge/validation/publish with a synthetic result."""
    script = (ROOT / "run_step3_full_scoring.sh").read_text()
    # Keep the lock, traps, early hash checks and arguments, then omit all fleet phases.
    prologue = script.split("# Ramdisk Preload (Step 3", 1)[0]
    merge_start = script.index('LATEST_RUN="$LATEST_RUN" TRAIN_HISTORY="$TRAIN_HISTORY"')
    merge = script[merge_start:]
    if case == "replacement":
        marker = "# [B144] Publish freshness"
        merge = merge.replace(marker, 'printf "[{}]" > survivors_with_scores.json\n' + marker, 1)
    if case == "signal":
        marker = 'echo "Phase 6: Validating output format..."'
        merge = merge.replace(marker, 'kill -TERM "$$"', 1)
    if case == "dry":
        merge = "exit 0\n" + merge
    else:
        merge = 'test ! -e "$_S3_HISTORY_RECORD"\n' + merge
    (tmp_path / "results").mkdir()
    manifest = {"history_inputs": {}}
    (tmp_path / "results/scripts_run_manifest.json").write_text(json.dumps(manifest))
    for history, value in (("train", "[1, 2]"), ("holdout", "[3, 4]")):
        (tmp_path / f"{history}_history.json").write_text(value)
    np.savez(tmp_path / "bidirectional_survivors_binary.npz", seeds=np.array([7], dtype=np.uint32))
    row = {"seed": 7, "score": 0.25}
    if case != "invalid":
        row["features"] = {str(i): i for i in range(46)}
    if mode == "on":
        chunk = tmp_path / "chunk.json"
        chunk.write_text("[7]")
        jobs = [{"job_id": "fixture", "chunk_file": str(chunk),
                 "args": ["--train-history", "/test/step3/train_history.json",
                          "--holdout-history", "/test/step3/holdout_history.json"],
                 "expected_output": "chunk_0000.json"}]
        pin = s2.sha256_bytes(b"fixture pin")
        s2.bind_jobs(jobs, pin)
        history = s2.bind_history(jobs, tmp_path / "train_history.json",
                                  tmp_path / "holdout_history.json")
        row["metadata"] = {s2.HISTORY_KEY: history,
                           s2.BINDING_KEY: {"chunk_sha256": s2.sha256_file(chunk), "pin_digest": pin}}
        (tmp_path / "scoring_jobs.json").write_text(json.dumps(jobs))
    (tmp_path / "results/chunk_0000.json").write_text(json.dumps([row]))
    (tmp_path / AGGREGATE).write_text("[]")
    old = write_record(tmp_path)
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHON_LOCAL=sys.executable,
               TFM_RIG_SET_ID="", TFM_RIG_PROFILE="config",
               CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    vars = f'STEP2_APPLY={mode}\nLATEST_RUN=results\nTRAIN_HISTORY=train_history.json\n'
    argv = ["bash", "-c", prologue + vars + merge, "step3-fixture", "--step2-apply", mode]
    if case == "dry":
        argv.append("--dry-run")
    with (tmp_path / ".step3_run.lock.json").open("a") as lock:
        if case == "lock":
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run(argv, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    return result, old


@pytest.mark.parametrize("mode,case", [
    ("off", "valid"), ("on", "valid"), ("off", "invalid"), ("off", "replacement"),
    ("off", "signal"), ("off", "dry"), ("off", "lock"),
])
def test_step3_record_publication(tmp_path, mode, case):
    result, old = shell_fixture(tmp_path, mode, case)
    record = tmp_path / RECORD
    assert not (tmp_path / (RECORD + ".pending")).exists()
    if case in {"dry", "lock"}:
        assert result.returncode == (1 if case == "lock" else 0), result.stdout + result.stderr
        if case == "lock":
            assert "another Step 3 is running" in result.stdout
        assert json.loads(record.read_text()) == old
        assert (tmp_path / AGGREGATE).read_text() == "[]"
    elif case == "valid":
        assert result.returncode == 0, result.stdout + result.stderr
        assert json.loads(record.read_text()) == {
            "aggregate_sha256": s2.sha256_file(tmp_path / AGGREGATE),
            "train_history_sha256": s2.sha256_file(tmp_path / "train_history.json"),
            "holdout_history_sha256": s2.sha256_file(tmp_path / "holdout_history.json"),
        }
    else:
        if case == "signal":
            assert result.returncode == -15, result.stdout + result.stderr
        else:
            assert result.returncode == 1, result.stdout + result.stderr
            marker = "VALIDATION FAILED" if case == "invalid" else "changed before its history record"
            assert marker in result.stdout + result.stderr
        assert not record.exists()
        assert not (tmp_path / AGGREGATE).exists()
