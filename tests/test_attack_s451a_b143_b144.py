"""Attack s451a on rows B143/B144 (package_cx_b143_b144). CPU only, synthetic fixtures, no step runs.

Each test is labelled with its finding in docs/drafts/b143_b144_attack_20261219/ATTACK_s451a.md.
F1 to F4 cover the findings against the round 0 package. The hold checks are original.
Nothing here measures hit rate.
"""

import builtins
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from agents import watcher_agent as wa
from utils import step2_config as s2

ROOT = Path(__file__).resolve().parents[1]
HALTED = {"success": False, "failed_step": 3, "return_code": 3}


def _pending(tmp_path, steps=(3, 5, 6)):
    req = {"request_id": "fixture-req", "status": "pending", "steps_to_run": list(steps),
           "action_required": "retrain"}
    (tmp_path / "pending_approval.json").write_text(json.dumps(req))
    return req


def _assert_archive(tmp_path, status, approver):
    assert not (tmp_path / "pending_approval.json").exists()
    archived, = (tmp_path / "watcher_requests" / "archive").glob("*.json")
    request = json.loads(archived.read_text())
    assert request["status"] == status
    assert request["approved_by"] == approver
    assert request["request_id"] == "fixture-req"


def _assert_exit(code, invoke):
    if code:
        with pytest.raises(SystemExit) as result:
            invoke()
        assert result.value.code == code
    else:
        return invoke()


@pytest.mark.parametrize("outcome,code,status", [
    pytest.param(HALTED, 1, "failed_by_cli", id="halted"),
    pytest.param({**HALTED, "return_code": 512}, 255, "failed_by_cli", id="clamped"),
    pytest.param({**HALTED, "return_code": 4}, 1, "failed_by_cli", id="reserved"),
    pytest.param({"success": True}, 0, "completed_by_cli", id="success"),
])
def test_f1_approve_cli_archives_pipeline_outcome(monkeypatch, tmp_path, capsys,
                                                 outcome, code, status):
    monkeypatch.chdir(tmp_path)
    _pending(tmp_path)
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.run_pipeline = lambda *a, **k: outcome
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: agent)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--approve", "--no-llm"])
    _assert_exit(code, wa.main)
    _assert_archive(tmp_path, status, "watcher_cli")
    assert ("Pipeline complete" in capsys.readouterr().out) == (code == 0)


@pytest.mark.parametrize("outcome,status", [
    pytest.param(HALTED, "failed_by_watcher", id="halted"),
    pytest.param({**HALTED, "return_code": 256}, "failed_by_watcher", id="large_child_status"),
    pytest.param({"success": True}, "completed_by_watcher", id="success"),
])
def test_f2_auto_approve_archives_pipeline_outcome(monkeypatch, tmp_path, outcome, status):
    monkeypatch.chdir(tmp_path)
    _pending(tmp_path)
    (tmp_path / "watcher_policies.json").write_text(
        json.dumps({"test_mode": True, "auto_approve_in_test_mode": True}))
    notices = []
    monkeypatch.setattr(wa, "notify_telegram", notices.append)
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.config = SimpleNamespace(pending_approval_file=str(tmp_path / "pending_approval.json"))
    agent.run_pipeline = lambda *a, **k: outcome
    assert agent._poll_pending_approval() is True
    _assert_archive(tmp_path, status, "watcher_daemon")
    assert sum("Pipeline failed" in notice for notice in notices) == (status == "failed_by_watcher")


@pytest.mark.parametrize("child_code", [256, 512])
def test_f3_cli_child_code_above_255_clamps(monkeypatch, tmp_path, child_code):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: SimpleNamespace(
        run_pipeline=lambda *a, **k: {"success": False, "failed_step": 3, "return_code": child_code}))
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--run-pipeline", "--no-llm"])
    with pytest.raises(SystemExit) as e:
        wa.main()
    status = subprocess.run([sys.executable, "-c", f"import sys; sys.exit({e.value.code!r})"]).returncode
    assert status == 255


def test_f4_cli_run_blocked_by_halt_file_exits_one(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wa, "check_safety", lambda: False)
    monkeypatch.setattr(wa, "_why_run_start", lambda logger: None)
    monkeypatch.setattr(wa, "open", lambda path, *a, **k: (
        io.StringIO("fixture halt") if path == "/tmp/agent_halt"
        else builtins.open(path, *a, **k)), raising=False)
    real = wa.WatcherAgent.__new__(wa.WatcherAgent)
    real.run_step = lambda *a, **k: pytest.fail("no step may run")
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: real)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--run-pipeline", "--no-llm",
                                    "--start-step", "3", "--end-step", "6"])
    _assert_exit(1, wa.main)


# ---------------------------------------------------------------- holds (kill own mutants)
def _shell_fixture(tmp_path, case):
    """The real shell prologue (lock, traps, start-of-run record removal) plus a synthetic tail."""
    script = (ROOT / "run_step3_full_scoring.sh").read_text()
    prologue = script.split("# Ramdisk Preload (Step 3", 1)[0]
    for h, v in (("train", "[1, 2]"), ("holdout", "[3, 4]")):
        (tmp_path / f"{h}_history.json").write_text(v)
    (tmp_path / "survivors_with_scores.json").write_text("[]")
    rec = tmp_path / "survivors_with_scores.history_inputs.json"
    if case == "published_then_fail":
        # a record published by THIS run, then a non-zero exit (e.g. a failing line after publication)
        tail = 'printf "{}" > "$_S3_HISTORY_RECORD"\nexit 4\n'
    elif case == "published_then_term":
        tail = 'printf "{}" > "$_S3_HISTORY_RECORD"\nkill -TERM "$$"\nsleep 5\n'
    elif case == "stale_pending":
        tail = 'test ! -e "$_S3_HISTORY_RECORD.pending" || exit 9\nexit 0\n'
    else:
        raise ValueError(case)
    if case == "stale_pending":
        (tmp_path / (rec.name + ".pending")).write_text("{}")
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHON_LOCAL=sys.executable,
               TFM_RIG_SET_ID="", TFM_RIG_PROFILE="config",
               CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    argv = ["bash", "-c", prologue + tail, "step3-fixture", "--step2-apply", "off"]
    p = subprocess.run(argv, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    return p, rec


@pytest.mark.parametrize("case", ["published_then_fail", "published_then_term"])
def test_hold_failed_run_leaves_no_record(tmp_path, case):
    """A non-zero end after the record was published must remove the record, not only the aggregate
    (kills own mutants M1/M2: the record dropped from either trap's rm list)."""
    p, rec = _shell_fixture(tmp_path, case)
    assert p.returncode != 0, p.stdout + p.stderr
    assert not rec.exists(), "a failed run left a published history record"
    assert not (tmp_path / "survivors_with_scores.json").exists()


def test_hold_real_run_removes_a_stale_pending_record(tmp_path):
    """A .pending left by a killed earlier run is removed at the start of a real run (kills own mutant M3)."""
    p, rec = _shell_fixture(tmp_path, "stale_pending")
    assert p.returncode == 0, p.stdout + p.stderr


def test_hold_skip_needs_both_histories_explicit(monkeypatch, tmp_path):
    """check_step3_history_freshness itself (not run_step): an explicit None history argument is never a
    skip, and a record that names the right digests next to a different aggregate is stale."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wa, "get_step_io_from_manifest",
                        lambda step: ([], str(tmp_path / "survivors_with_scores.json")))
    for h, v in (("train", "[1]"), ("holdout", "[2]")):
        (tmp_path / f"{h}_history.json").write_text(v)
    (tmp_path / "survivors_with_scores.json").write_text("[]")
    rec = {"aggregate_sha256": s2.sha256_file(tmp_path / "survivors_with_scores.json")}
    for h, field, _ in s2.HIST_FIELDS:
        rec[field] = s2.sha256_file(tmp_path / f"{h}_history.json")
    (tmp_path / "survivors_with_scores.history_inputs.json").write_text(json.dumps(rec))
    params = {"train_history": "train_history.json", "holdout_history": "holdout_history.json"}
    assert wa.check_step3_history_freshness(params)[0] is True
    assert wa.check_step3_history_freshness({**params, "holdout_history": None})[0] is False
    assert wa.check_step3_history_freshness({"train_history": "train_history.json"})[0] is False
    (tmp_path / "survivors_with_scores.json").write_text("[ ]")
    assert wa.check_step3_history_freshness(params)[0] is False


def test_hold_sigkill_before_phase6_publishes_nothing(tmp_path):
    """A run killed by SIGKILL (no trap runs) after the merge and before Phase 6 must leave no published
    record: only the .pending exists (kills own mutant M8, the merge writing the record as well)."""
    script = (ROOT / "run_step3_full_scoring.sh").read_text()
    prologue = script.split("# Ramdisk Preload (Step 3", 1)[0]
    merge = script[script.index('LATEST_RUN="$LATEST_RUN" TRAIN_HISTORY="$TRAIN_HISTORY"'):]
    marker = 'echo "Phase 6: Validating output format..."'
    assert merge.count(marker) == 1
    merge = merge.replace(marker, 'kill -KILL "$$"', 1)
    (tmp_path / "results").mkdir()
    (tmp_path / "results/scripts_run_manifest.json").write_text(json.dumps({"history_inputs": {}}))
    for h, v in (("train", "[1, 2]"), ("holdout", "[3, 4]")):
        (tmp_path / f"{h}_history.json").write_text(v)
    import numpy as np
    np.savez(tmp_path / "bidirectional_survivors_binary.npz", seeds=np.array([7], dtype=np.uint32))
    row = {"seed": 7, "score": 0.25, "features": {str(i): i for i in range(46)}}
    (tmp_path / "results/chunk_0000.json").write_text(json.dumps([row]))
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHON_LOCAL=sys.executable,
               TFM_RIG_SET_ID="", TFM_RIG_PROFILE="config",
               CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    vars_ = 'STEP2_APPLY=off\nLATEST_RUN=results\nTRAIN_HISTORY=train_history.json\n'
    argv = ["bash", "-c", prologue + vars_ + merge, "step3-fixture", "--step2-apply", "off"]
    p = subprocess.run(argv, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == -9, p.stdout[-2000:] + p.stderr[-2000:]
    assert (tmp_path / "survivors_with_scores.history_inputs.json.pending").exists(), "fixture did not reach the merge"
    assert not (tmp_path / "survivors_with_scores.history_inputs.json").exists()
