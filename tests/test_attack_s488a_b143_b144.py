"""Attack s488a on rows B143/B144 (package_cx_b143j, fix round 3, G1). CPU only, synthetic fixtures.

Each test is labelled with its finding in docs/drafts/b143j_attack_20261220/ATTACK_s488a.md.
Tests named test_gap_* / test_nit_* state the behaviour the finding asks about. The E2 tests pass with the
E2 fix (s488a suggestion applied in the landing staging, owner 2026-12-20 4:55 PM block): a child exit 2
maps to 1. A1 is an owner-accepted limit (with G2) and is a strict xfail. Tests named test_hold_* pin what
held under attack.
No step runs, no worker, no real data. Nothing here measures hit rate.
"""
import json
from pathlib import Path
import sys

import pytest

from agents import watcher_agent as wa

REAL_AGENT = wa.WatcherAgent  # tests below replace wa.WatcherAgent with a factory


def _pending(tmp_path, steps=(3, 5, 6)):
    req = {"request_id": "fixture-req", "status": "pending", "steps_to_run": list(steps),
           "action_required": "retrain"}
    p = tmp_path / "pending_approval.json"
    p.write_text(json.dumps(req))
    return p


def _archived(tmp_path):
    d = tmp_path / "watcher_requests" / "archive"
    return [json.loads(p.read_text()) for p in d.glob("*.json")] if d.is_dir() else []


def _approve(monkeypatch, tmp_path, outcome, extra=()):
    """Run `watcher_agent.py --approve` on a fixture request with a fixed run_pipeline outcome.
    Returns (exit code, request still pending with its original bytes, archive statuses)."""
    monkeypatch.chdir(tmp_path)
    pending = _pending(tmp_path)
    before = pending.read_bytes()
    agent = REAL_AGENT.__new__(REAL_AGENT)
    agent.run_pipeline = lambda *a, **k: (dict(outcome) if isinstance(outcome, dict) else outcome)
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: agent)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--approve", "--no-llm", *extra])
    code = 0
    try:
        wa.main()
    except SystemExit as e:
        code = e.code
    still_pending = pending.exists() and pending.read_bytes() == before
    return code, still_pending, [r["status"] for r in _archived(tmp_path)]


# Every kind of outcome run_pipeline can hand the --approve route (B143 outcome contract).
APPROVE_OUTCOMES = [
    pytest.param({"success": True}, id="success"),
    pytest.param({"success": False, "loopback_start_refused": True, "error": "fx"}, id="b109_refusal"),
    pytest.param({"success": False, "blocked_by": "safety_halt", "safety_start_blocked": True,
                  "error": "fx"}, id="halt_before_first_step"),
    pytest.param({"success": False, "blocked_by": "safety_halt"}, id="halt_after_a_step"),
    pytest.param({"success": False}, id="raised_or_clean_stop"),
    pytest.param(None, id="none"),
    *[pytest.param({"success": False, "failed_step": 3, "return_code": c}, id=f"child_{c}")
      for c in (-15, 0, 1, 2, 3, 4, 5, 7, 255, 256, 512, None, "3", 3.0, True)],
]


# ------------------------------------------------- G1 hold: one exit code, one request state (--approve)
def test_hold_g1_approve_every_exit_code_has_one_request_state(monkeypatch, tmp_path):
    """Owner 2:55 PM item 4: exit codes are how WATCHER and cron decide whether to retry. Over every
    outcome kind, each exit code of --approve must leave the request in one state only: pending
    (unchanged bytes, nothing archived) or archived once."""
    seen = {}
    for i, p in enumerate(APPROVE_OUTCOMES):
        d = tmp_path / f"o{i}"
        d.mkdir()
        code, still_pending, arch = _approve(monkeypatch, d, p.values[0])
        state = "pending" if still_pending and not arch else (
            "archived" if not still_pending and len(arch) == 1 else f"MIXED {still_pending} {arch}")
        assert not state.startswith("MIXED"), (p.id, state)
        seen.setdefault(code, set()).add(state)
    two = {c: s for c, s in seen.items() if len(s) > 1}
    assert not two, f"exit codes with two request states: {two}"
    assert seen[3] == {"pending"} and seen[4] == {"pending"}
    assert seen.get(0) == {"archived"} and seen[1] == {"archived"}


def test_hold_g1_approve_success_is_the_only_exit_zero(monkeypatch, tmp_path):
    """No failed, halted or refused outcome exits 0 or prints 'Pipeline complete' on --approve."""
    for i, p in enumerate(APPROVE_OUTCOMES):
        d = tmp_path / f"o{i}"
        d.mkdir()
        code, _, arch = _approve(monkeypatch, d, p.values[0])
        if p.id == "success":
            assert code in (0, None) and arch == ["completed_by_cli"]
        else:
            assert code not in (0, None), p.id
            assert "completed_by_cli" not in arch, p.id


# ------------------------------------------------- E2 (fixed in the landing staging): exit 2 has one meaning
def test_gap_e2_approve_child_exit_two_differs_from_usage_refusal(monkeypatch, tmp_path):
    """--approve --dry-run is refused with exit 2 before anything runs; the request stays pending
    (agents/watcher_agent.py:5296-5305). A step that ran and exited 2 (Step 3 refuses with 2 at
    run_step3_full_scoring.sh:144,250,331,402) is archived failed_by_cli. Before the E2 fix it also
    exited 2 (_pipeline_failure_exit_code passed 2 through): one exit code, two request states, the same
    structure as G1. With the fix, child 2 maps to 1."""
    a = tmp_path / "usage"
    a.mkdir()
    code_usage, pending_usage, arch_usage = _approve(monkeypatch, a, {"success": True}, ("--dry-run",))
    assert code_usage == 2 and pending_usage and not arch_usage  # precondition: nothing ran
    b = tmp_path / "child2"
    b.mkdir()
    code_child, pending_child, arch_child = _approve(
        monkeypatch, b, {"success": False, "failed_step": 3, "return_code": 2})
    assert not pending_child and arch_child == ["failed_by_cli"]  # precondition: archived
    assert code_child != code_usage, (
        "exit 2 means 'refused, request still pending' and also 'ran, failed, request archived'")


def test_gap_e2_direct_cli_child_exit_two_differs_from_usage_refusal(monkeypatch, tmp_path):
    """--run-pipeline: argparse and --dry-run refusals exit 2 with nothing run; a failed step whose
    child exited 2 exited 2 too before the E2 fix, and exits 1 with it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--run-pipeline", "--dry-run", "--no-llm"])
    with pytest.raises(SystemExit) as refused:
        wa.main()
    assert refused.value.code == 2  # precondition
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: type("A", (), {
        "run_pipeline": lambda self, *a, **k: {"success": False, "failed_step": 3, "return_code": 2}})())
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--run-pipeline", "--no-llm"])
    with pytest.raises(SystemExit) as failed:
        wa.main()
    assert failed.value.code != refused.value.code, "a step that ran and failed exits with the usage status"


# ------------------------------------------------- A1 (NIT, pre-existing): archive error after a run
@pytest.mark.xfail(strict=True, reason="limit, owner 2026-12-20 4:55 PM block")
def test_nit_a1_approve_archive_error_does_not_leave_a_finished_run_pending(monkeypatch, tmp_path):
    """--approve archives after the run. If the archive folder cannot be made, the error ends the CLI
    with a traceback (exit 1) and pending_approval.json is left 'pending', so the daemon or a second
    --approve runs the finished pipeline again. Pre-existing on BASE (same archive call after the run)."""
    (tmp_path / "watcher_requests").write_text("not a folder")  # archive mkdir fails
    monkeypatch.chdir(tmp_path)
    pending = _pending(tmp_path)
    agent = REAL_AGENT.__new__(REAL_AGENT)
    agent.run_pipeline = lambda *a, **k: {"success": True}
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: agent)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--approve", "--no-llm"])
    with pytest.raises(BaseException):
        wa.main()
    assert json.loads(pending.read_text()).get("status") != "pending", (
        "the pipeline ran to the end, but the request is still 'pending' and will be run again")
