"""Attack s478a on rows B143/B144 (package_cx_b143i, fix round 2 of 2). CPU only, synthetic fixtures.

Each test is labelled with its finding in docs/drafts/b143i_attack_20261220/ATTACK_s478a.md.
G1 tests pin the two CLI results. G2 records the owner-accepted archive-error limit.
Tests named test_hold_* pin what held under attack.
No step runs, no worker, no real data. Nothing here measures hit rate.
"""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from agents import watcher_agent as wa

ROOT = Path(__file__).resolve().parents[1]
# A Step 3 that refuses a changed history exits 3 (run_step3_full_scoring.sh:160,192,279,487,...).
STEP3_HISTORY_REFUSAL = {"success": False, "failed_step": 3, "return_code": 3}


def _pending(tmp_path, steps=(3, 5, 6)):
    req = {"request_id": "fixture-req", "status": "pending", "steps_to_run": list(steps),
           "action_required": "retrain"}
    (tmp_path / "pending_approval.json").write_text(json.dumps(req))
    return req


def _archived(tmp_path):
    d = tmp_path / "watcher_requests" / "archive"
    return [json.loads(p.read_text()) for p in d.glob("*.json")] if d.is_dir() else []


def _auto_agent(monkeypatch, tmp_path, outcome):
    monkeypatch.chdir(tmp_path)
    _pending(tmp_path)
    (tmp_path / "watcher_policies.json").write_text(
        json.dumps({"test_mode": True, "auto_approve_in_test_mode": True}))
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.config = SimpleNamespace(pending_approval_file=str(tmp_path / "pending_approval.json"))
    agent.run_pipeline = lambda *a, **k: dict(outcome)
    return agent


# ---------------------------------------------------------------- G1: distinguish failed steps from B109 refusals
def test_g1_approve_failed_step_exits_one_and_archives(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _pending(tmp_path)
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.run_pipeline = lambda *a, **k: dict(STEP3_HISTORY_REFUSAL)
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: agent)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--approve", "--no-llm"])
    with pytest.raises(SystemExit) as e:
        wa.main()
    assert [r["status"] for r in _archived(tmp_path)] == ["failed_by_cli"]
    assert not (tmp_path / "pending_approval.json").exists()
    assert e.value.code == 1


def test_g1_direct_cli_failed_step_exits_one_without_creating_a_request(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: SimpleNamespace(
        run_pipeline=lambda *a, **k: dict(STEP3_HISTORY_REFUSAL)))
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--run-pipeline", "--no-llm"])
    with pytest.raises(SystemExit) as e:
        wa.main()
    assert e.value.code == 1
    assert not (tmp_path / "pending_approval.json").exists()
    assert not _archived(tmp_path)


@pytest.mark.parametrize("route", ["--approve", "--run-pipeline"])
def test_g1_loopback_refusal_exits_three_and_preserves_pending(monkeypatch, tmp_path, route):
    monkeypatch.chdir(tmp_path)
    _pending(tmp_path)
    pending = tmp_path / "pending_approval.json"
    before = pending.read_bytes()
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.run_pipeline = lambda *a, **k: {
        "success": False, "loopback_start_refused": True, "error": "fixture refusal",
    }
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: agent)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", route, "--no-llm"])
    with pytest.raises(SystemExit) as e:
        wa.main()
    assert e.value.code == 3
    assert pending.read_bytes() == before
    assert not _archived(tmp_path)


# ---------------------------------------------------------------- G2 (NIT): failure notice after archive
@pytest.mark.xfail(strict=True, reason="limit, owner 2:55 PM block")
def test_nit_g2_daemon_failure_notice_survives_an_archive_error(monkeypatch, tmp_path):
    """The F2 failure notice is sent after _archive_pending_approval. Its mkdir is outside its own
    try (agents/watcher_agent.py, _archive_pending_approval), so an archive folder that cannot be
    made raises out of _poll_pending_approval and the failed run is never notified; the request is
    left as processing_by_watcher, which neither the daemon nor --approve will take again."""
    agent = _auto_agent(monkeypatch, tmp_path, STEP3_HISTORY_REFUSAL)
    (tmp_path / "watcher_requests").write_text("not a folder")   # mkdir(parents=True) raises
    notices = []
    monkeypatch.setattr(wa, "notify_telegram", notices.append)
    try:
        agent._poll_pending_approval()
    except OSError:
        pass   # the daemon loop catches this as "Approval poll error"
    left = json.loads((tmp_path / "pending_approval.json").read_text())["status"]
    assert any("Pipeline failed" in n for n in notices), (
        f"failed run, no failure notice; request left {left!r}")


# ---------------------------------------------------------------- holds
def test_hold_daemon_halt_blocked_request_is_retried_once_halt_is_cleared(monkeypatch, tmp_path):
    """F4 daemon route: blocked by the halt -> pending, no archive, no failure notice; the next poll
    (halt cleared) runs it and archives once."""
    outcomes = iter([{"success": False, "blocked_by": "safety_halt", "safety_start_blocked": True},
                     {"success": True}])
    agent = _auto_agent(monkeypatch, tmp_path, {})
    agent.run_pipeline = lambda *a, **k: next(outcomes)
    notices = []
    monkeypatch.setattr(wa, "notify_telegram", notices.append)
    assert agent._poll_pending_approval() is True
    assert json.loads((tmp_path / "pending_approval.json").read_text())["status"] == "pending"
    assert not _archived(tmp_path) and not any("Pipeline failed" in n for n in notices)
    assert agent._poll_pending_approval() is True
    assert [r["status"] for r in _archived(tmp_path)] == ["completed_by_watcher"]


@pytest.mark.parametrize("outcome", [
    {"success": False, "blocked_by": "safety_halt"},                          # halt after a step
    {"success": False},                                                       # range not completed
    {"success": False, "failed_step": 5, "return_code": 0},                   # child said 0
    {"success": "True"},                                                      # truthy, not True
    {"success": 1},
    None,
    ["success"],
])
def test_hold_approve_never_reports_a_failed_run_as_complete(monkeypatch, tmp_path, capsys, outcome):
    """--approve: every non-True outcome archives failed_by_cli, exits non-zero, never says complete."""
    monkeypatch.chdir(tmp_path)
    _pending(tmp_path)
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.run_pipeline = lambda *a, **k: outcome
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: agent)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--approve", "--no-llm"])
    with pytest.raises(SystemExit) as e:
        wa.main()
    assert e.value.code not in (0, None, False)
    assert [r["status"] for r in _archived(tmp_path)] == ["failed_by_cli"]
    assert "Pipeline complete" not in capsys.readouterr().out


@pytest.mark.parametrize("outcome", [
    {"success": False, "failed_step": 5, "return_code": 0},
    {"success": "True"},
    None,
])
def test_hold_daemon_never_archives_a_failed_run_as_completed(monkeypatch, tmp_path, outcome):
    agent = _auto_agent(monkeypatch, tmp_path, {})
    agent.run_pipeline = lambda *a, **k: outcome
    notices = []
    monkeypatch.setattr(wa, "notify_telegram", notices.append)
    assert agent._poll_pending_approval() is True
    assert [r["status"] for r in _archived(tmp_path)] == ["failed_by_watcher"]
    assert sum("Pipeline failed" in n for n in notices) == 1


def test_hold_approve_keyboard_interrupt_is_not_exit_zero(monkeypatch, tmp_path):
    """The new except clause catches Exception only; an interrupt still ends --approve non-zero and
    leaves the request pending (not archived as completed)."""
    monkeypatch.chdir(tmp_path)
    _pending(tmp_path)
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)

    def run(*a, **k):
        raise KeyboardInterrupt

    agent.run_pipeline = run
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: agent)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--approve", "--no-llm"])
    with pytest.raises(KeyboardInterrupt):
        wa.main()
    assert json.loads((tmp_path / "pending_approval.json").read_text())["status"] == "pending"
    assert not _archived(tmp_path)


def _history_fixture(tmp_path, monkeypatch, record=None):
    monkeypatch.chdir(tmp_path)
    from utils.step2_config import sha256_file
    (tmp_path / "survivors_with_scores.json").write_text("[1]")
    (tmp_path / "train.json").write_text("[1,2]")
    (tmp_path / "hold.json").write_text("[3]")
    good = {"aggregate_sha256": sha256_file(tmp_path / "survivors_with_scores.json"),
            "train_history_sha256": sha256_file(tmp_path / "train.json"),
            "holdout_history_sha256": sha256_file(tmp_path / "hold.json")}
    rec = good if record is None else record(good)
    (tmp_path / "survivors_with_scores.history_inputs.json").write_text(json.dumps(rec))
    return {"train_history": "train.json", "holdout_history": "hold.json"}


@pytest.mark.parametrize("name,record,params_edit", [
    ("swapped_fields", lambda g: {**g, "train_history_sha256": g["holdout_history_sha256"],
                                  "holdout_history_sha256": g["train_history_sha256"]}, None),
    ("upper_case_digest", lambda g: {**g, "train_history_sha256": g["train_history_sha256"].upper()}, None),
    ("null_digest", lambda g: {**g, "train_history_sha256": None}, None),
    ("record_is_string", lambda g: "x", None),
    ("record_is_number", lambda g: 5, None),
    ("swapped_params", None, lambda p: {"train_history": p["holdout_history"],
                                        "holdout_history": p["train_history"]}),
    ("same_file_twice", None, lambda p: {**p, "holdout_history": p["train_history"]}),
    ("history_is_folder", None, lambda p: {**p, "train_history": "."}),
    ("history_is_int", None, lambda p: {**p, "train_history": 7}),
    ("history_missing_key", None, lambda p: {"train_history": p["train_history"]}),
])
def test_hold_history_guard_refuses_non_matching_records(monkeypatch, tmp_path, name, record, params_edit):
    params = _history_fixture(tmp_path, monkeypatch, record)
    if params_edit:
        params = params_edit(params)
    monkeypatch.setattr(wa, "get_step_io_from_manifest", lambda step: ([], "survivors_with_scores.json"))
    ok, msg = wa.check_step3_history_freshness(params)
    assert ok is False and msg.startswith("STALE"), (name, msg)


def test_hold_history_guard_accepts_the_matching_record(monkeypatch, tmp_path):
    params = _history_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(wa, "get_step_io_from_manifest", lambda step: ([], "survivors_with_scores.json"))
    assert wa.check_step3_history_freshness(params)[0] is True
