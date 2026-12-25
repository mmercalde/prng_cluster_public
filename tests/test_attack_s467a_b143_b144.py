"""CPU-only B143/B144 regression tests carried forward from attack s467a."""

import builtins
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from agents import watcher_agent as wa

ROOT = Path(__file__).resolve().parents[1]
HALTED = {"success": False, "failed_step": 3, "return_code": 3}


def _pending(tmp_path, steps=(3, 5, 6)):
    req = {"request_id": "fixture-req", "status": "pending", "steps_to_run": list(steps),
           "action_required": "retrain"}
    (tmp_path / "pending_approval.json").write_text(json.dumps(req))
    return req


def _archived(tmp_path):
    return [json.loads(p.read_text()) for p in (tmp_path / "watcher_requests" / "archive").glob("*.json")]


def _auto_approve_agent(monkeypatch, tmp_path, run_pipeline):
    monkeypatch.chdir(tmp_path)
    _pending(tmp_path)
    (tmp_path / "watcher_policies.json").write_text(
        json.dumps({"test_mode": True, "auto_approve_in_test_mode": True}))
    monkeypatch.setattr(wa, "notify_telegram", lambda *a, **k: None)
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.config = wa.WatcherConfig(pending_approval_file=str(tmp_path / "pending_approval.json"),
                                    pid_file=str(tmp_path / "watcher_daemon.pid"),
                                    daemon_state_file=str(tmp_path / "daemon_state.json"),
                                    results_dir=str(tmp_path / "results"),
                                    poll_interval_seconds=0)
    agent.run_pipeline = run_pipeline
    return agent


# ---------------------------------------------------------------- F1 (BREAK): existing suite red
def test_break_f1_b109_take_over_gate_runs_on_the_package(monkeypatch, tmp_path):
    """Exercise the revised B109 take-over gate through both CLI routes."""
    sys.path.insert(0, str(ROOT / "tests"))
    import test_watcher_b109_loopback as B
    B.g_take_over_comes_from_the_command_line(wa, tmp_path, monkeypatch)


@pytest.mark.parametrize("raises", [False, True], ids=["returned", "raised"])
def test_f2_f3_daemon_continues_after_failed_auto_approval(monkeypatch, tmp_path, raises):
    def run(*args, **kwargs):
        if raises:
            raise RuntimeError("fixture: pipeline raised")
        return dict(HALTED)

    agent = _auto_approve_agent(monkeypatch, tmp_path, run)
    notices = []
    monkeypatch.setattr(wa, "notify_telegram", notices.append)
    monkeypatch.setattr(wa, "check_safety", lambda: True)
    agent._setup_signal_handlers = lambda: None
    scans = []

    def scan():
        scans.append(1)
        if len(scans) == 2:
            agent.running = False
        return 0

    agent._scan_watcher_requests = scan
    agent.run_daemon(watch_dir=str(tmp_path / "results"))
    assert len(scans) == 2
    assert [r["status"] for r in _archived(tmp_path)] == ["failed_by_watcher"]
    assert not (tmp_path / "pending_approval.json").exists()
    assert [n for n in notices if "Pipeline failed" in n] == [
        "[WATCHER][APPROVAL] Pipeline failed for approved request fixture-req"
    ]
    state = json.loads((tmp_path / "daemon_state.json").read_text())
    assert not (tmp_path / "watcher_daemon.pid").exists()
    assert state["state"] == "STOPPED"


@pytest.mark.parametrize("raises", [False, True], ids=["returned", "raised"])
def test_f3_approve_cli_archives_failed_run(monkeypatch, tmp_path, capsys, raises):
    monkeypatch.chdir(tmp_path)
    _pending(tmp_path)
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.config = wa.WatcherConfig(pending_approval_file=str(tmp_path / "pending_approval.json"))

    def run(*args, **kwargs):
        if raises:
            raise RuntimeError("fixture: pipeline raised")
        return {"success": False}

    agent.run_pipeline = run
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: agent)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--approve", "--no-llm"])
    with pytest.raises(SystemExit) as e:
        wa.main()
    assert e.value.code == 1
    archive, = _archived(tmp_path)
    assert archive["status"] == "failed_by_cli"
    assert archive["approved_by"] == "watcher_cli"
    assert not (tmp_path / "pending_approval.json").exists()
    assert "Approval archived. Pipeline failed." in capsys.readouterr().out


@pytest.mark.parametrize("check_results", [[False], [True, False]], ids=["at_entry", "before_first_step"])
def test_f4_approve_blocked_by_halt_keeps_the_request(
    pipeline_agent, monkeypatch, tmp_path, capsys, check_results,
):
    monkeypatch.chdir(tmp_path)
    _pending(tmp_path)
    pending = tmp_path / "pending_approval.json"
    original = pending.read_bytes()
    safety = iter(check_results)
    monkeypatch.setattr(wa, "check_safety", lambda: next(safety))
    monkeypatch.setattr(wa, "open", lambda path, *a, **k: (
        io.StringIO("fixture halt") if path == "/tmp/agent_halt"
        else builtins.open(path, *a, **k)), raising=False)
    real = pipeline_agent
    real.config = wa.WatcherConfig(pending_approval_file=str(pending))
    real.run_step = lambda *a, **k: pytest.fail("no step may run")
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: real)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--approve", "--no-llm"])
    with pytest.raises(SystemExit) as e:
        wa.main()
    assert e.value.code == 4
    assert pending.read_bytes() == original
    assert not _archived(tmp_path)
    assert "The request stays pending." in capsys.readouterr().out
    real.run_pipeline = lambda *a, **k: {"success": True}
    wa.main()
    assert not pending.exists()
    assert [r["status"] for r in _archived(tmp_path)] == ["completed_by_cli"]


def test_f4_daemon_keeps_halt_blocked_request_pending(monkeypatch, tmp_path):
    outcome = {"success": False, "blocked_by": "safety_halt", "safety_start_blocked": True}
    agent = _auto_approve_agent(monkeypatch, tmp_path, lambda *a, **k: outcome)
    assert agent._poll_pending_approval() is True
    pending = tmp_path / "pending_approval.json"
    assert json.loads(pending.read_text())["status"] == "pending"
    assert not _archived(tmp_path)


def test_f4_approve_halt_between_steps_archives_failure(pipeline_agent, monkeypatch, tmp_path):
    _pending(tmp_path)
    safe = iter([True, True, False])
    monkeypatch.setattr(wa, "check_safety", lambda: next(safe))
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: pipeline_agent)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--approve", "--no-llm"])
    with pytest.raises(SystemExit) as e:
        wa.main()
    assert e.value.code == 1
    assert [r["status"] for r in _archived(tmp_path)] == ["failed_by_cli"]


# ---------------------------------------------------------------- F5 (GAP): direct CLI start refusals exit 0
@pytest.mark.parametrize("outcome", [
    pytest.param({"success": False, "error": "fixture", "blocked_by": "step1_partial_warm_start_pin"},
                 id="partial_pin"),
    pytest.param({"success": False, "error": "fixture", "blocked_by": "step1_unauthorized_warm_start_pin"},
                 id="unauthorized_pin"),
])
def test_gap_f5_direct_cli_refused_start_exits_nonzero(monkeypatch, tmp_path, outcome):
    """Both Step 1 pin refusals use the direct CLI failure status."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: SimpleNamespace(
        run_pipeline=lambda *a, **k: dict(outcome)))
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--run-pipeline", "--no-llm"])
    with pytest.raises(SystemExit) as e:
        wa.main()
    assert e.value.code == 1


@pytest.mark.parametrize("params", ["{bad", ""], ids=["malformed", "empty"])
def test_gap_f5_direct_cli_bad_params_json_exits_nonzero(monkeypatch, tmp_path, capsys, params):
    """The direct CLI rejects invalid JSON before dispatch."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: SimpleNamespace(
        run_pipeline=lambda *a, **k: pytest.fail("no run may start")))
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--run-pipeline", "--no-llm", "--params", params])
    with pytest.raises(SystemExit) as e:
        wa.main()
    assert e.value.code == 1
    assert "Invalid JSON" in capsys.readouterr().out


@pytest.mark.parametrize("start,end", [(4, 3), (6, 7)])
def test_f6_direct_cli_incomplete_range_exits_zero(pipeline_agent, monkeypatch, start, end):
    """Pin the owner-accepted direct CLI behavior for incomplete ranges."""
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: pipeline_agent)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--run-pipeline", "--no-llm",
                                      "--start-step", str(start), "--end-step", str(end)])
    assert wa.main() is None


@pytest.fixture
def pipeline_agent(monkeypatch, tmp_path):
    """The real run_pipeline with the step, evaluation and side effects stubbed (as tests/test_watcher_b143_b144.py)."""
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
    agent.run_step = lambda *a, **k: {"success": True}
    agent.evaluate_results = lambda step, result, attempt: (
        SimpleNamespace(recommended_action="proceed" if result["success"] else "escalate"), None)
    agent.execute_decision = lambda decision, context: (
        decision.recommended_action == "proceed" and agent._handle_proceed(agent.current_step, context))
    return agent


# ---------------------------------------------------------------- holds
def test_hold_c4_undo_gives_the_base_watcher_exactly(tmp_path):
    """C4: reversing B143_B144_HUNKS on the live WATCHER gives the BASE_SHA file byte for byte, so the restored
    comparison allows exactly the package's lines and nothing more."""
    import subprocess
    sys.path.insert(0, str(ROOT / "tests"))
    import test_why_report_flags as T
    live = (ROOT / "agents" / "watcher_agent.py").read_text()
    if "def check_step3_history_freshness(" not in live:
        pytest.skip("package not applied")
    base = subprocess.check_output(
        ["git", "-C", str(ROOT), "show", "53e19fc774968e7b22d2963c0729bf22d156ee5a:agents/watcher_agent.py"],
        text=True)
    live = T._lp54_undo(live)
    live = T._b109_round_a_undo(live)   # [B109 round A] its recorded hunks out first
    b119 = "".join(T.B119_RUN_STEP_LINES)   # [B119] its 30 registered lines, one block, out first
    assert live.count(b119) == 1
    assert T._b143_b144_undo(T._b35_undo(T._lg59_undo(live.replace(b119, "")))) == base


@pytest.mark.parametrize("code,status", [(True, 1), (False, 1), (4, 1), (10 ** 6, 255), (-(10 ** 6), 1), (3.0, 1),
                                         (None, 1), ("3", 1), (255, 255), (1, 1)])
def test_hold_c3_exit_code_always_in_1_255(code, status):
    """C3: every value of return_code maps into 1-255, including bool, huge, negative, float and str."""
    got = wa._pipeline_failure_exit_code({"success": False, "failed_step": 3, "return_code": code})
    assert int(got) == status and 1 <= int(got) <= 255
    assert wa._pipeline_failure_exit_code(None) == 1
