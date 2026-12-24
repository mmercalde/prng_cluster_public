"""Item 25 through the Chapter 13 writer and dispatch entry points, with no real launches."""
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents import watcher_dispatch as dispatch
from chapter_13_triggers import Chapter13TriggerManager, TriggerAction, TriggerEvaluation, TriggerType

REAL_DISPATCH = dispatch.dispatch_learning_loop


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    try:
        from agents import watcher_trigger_approval as approval
    except ImportError:
        pass
    else:
        from agents import watcher_loop
        monkeypatch.setattr(approval, "boot_id", lambda: "fixture-boot")
        monkeypatch.setattr(watcher_loop, "proc_start_time", lambda pid: "fixture-start")
    monkeypatch.setattr(dispatch, "__file__", str(tmp_path / "agents/watcher_dispatch.py"))
    monkeypatch.setattr(dispatch, "_get_build_llm_context", lambda: lambda **kw: (None, None, None))
    config = SimpleNamespace(halt_file="custom.halt", use_llm=False)
    watcher = SimpleNamespace(config=config)
    calls = []

    def launch(agent, scope, **kw):
        calls.append(scope)
        return True

    monkeypatch.setattr(dispatch, "dispatch_learning_loop", launch)
    policy_path = Path("watcher_policies.json")

    def policy(value="watcher", **overrides):
        settings = {"trigger_approval_limits": {"max_streak": 3, "cooldown_graded_draws": 3}}
        if value is not None:
            settings["trigger_approver"] = {"retrain": value}
        policy_path.write_text(json.dumps(dict(settings, **overrides)))
        return Chapter13TriggerManager()

    def write(manager, action=TriggerAction.LEARNING_LOOP, **context):
        ev = TriggerEvaluation(True, TriggerType.HIT_RATE_COLLAPSE, action, 1.0, "fixture")
        if context:
            manager.trigger_approval_context = context
        return Path(manager.request_approval(ev))

    def queue(**fields):
        folder = Path("watcher_requests")
        folder.mkdir(exist_ok=True)
        path = folder / "fixture.json"
        path.write_text(json.dumps({"request_id": "fixture", "request_type": "learning_loop",
                                    **fields}))
        return path

    return SimpleNamespace(watcher=watcher, calls=calls, policy=policy, write=write, queue=queue,
                           scan=lambda **kw: dispatch._scan_watcher_requests(watcher, **kw),
                           process=lambda path, **kw: dispatch.process_chapter_13_request(
                               watcher, str(path), **kw))


def state():
    return json.loads(Path("watcher_trigger_approvals/state.json").read_text())


def records():
    return list(state()["decisions"].values())


def draw_id(index):
    return f"2030-01-{index:02d}:midday"


def evidence(index=1, *, hit=False):
    char = format(index, "x")
    return {"cycle_id": f"cycle-{index}", "stream_id": "primary", "dataset_version": "v1",
            "dataset_sha256": "f" * 64, "draw_id": draw_id(index),
            "grade_id": char * 64, "grade_state": "GRADED_HIT" if hit else "GRADED_MISS"}


def authority(monkeypatch, snapshot):
    # Base tests exercise the actual entry points even before this module exists.
    try:
        from agents import watcher_trigger_approval as approval
    except ImportError:
        return
    monkeypatch.setattr(approval, "read_authority", lambda root: snapshot)


def snapshot(*grades, charges=(), **overrides):
    return {"current": dict(grades[-1], grade_ref="grades:7", seal_ref="seals:9",
                            seal_sha256="c" * 64, receipt_ref="receipts:9",
                            receipt_sha256="d" * 64, **overrides),
            "grades": list(grades), "charges": list(charges)}


@pytest.mark.parametrize("setting", ["person", None, "invalid"])
@pytest.mark.parametrize("route", ["orchestrator", "watcher"])
def test_default_slot_and_queue_wait(rig, setting, route):
    mgr = rig.policy(setting, approval_route=route)
    assert rig.write(mgr) == Path("pending_approval.json")
    assert mgr.check_approval()["status"] == "pending"
    queued = rig.queue()
    assert rig.process(queued) == "WAITING_FOR_PERSON"
    assert queued.exists() and rig.calls == []


def test_bound_launch_and_duplicate(rig, monkeypatch):
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    path = rig.write(rig.policy(), evidence=grade, provenance="accepted")
    assert path != Path("pending_approval.json") and not Path("pending_approval.json").exists()
    calls = rig.calls

    def launch(agent, scope, **kw):
        assert records()[0]["outcome"] == "approved"
        assert records()[0]["approver"] == "watcher"
        calls.append(scope)
        return True

    monkeypatch.setattr(dispatch, "dispatch_learning_loop", launch)
    assert rig.scan(dry_run=True) == 0
    assert not Path("watcher_trigger_approvals/state.json").exists()
    rig.scan()
    rig.process(path)
    rig.scan()
    assert calls == ["steps_3_5_6"]
    assert records()[0]["launch"]["outcome"] == "completed"


@pytest.mark.parametrize("provenance", ["escalated", "rejected", "audit_only", "ineligible"])
def test_nonactionable_and_full_search(rig, provenance):
    mgr = rig.policy()
    request = rig.write(mgr, evidence=evidence(), provenance=provenance)
    rig.scan()
    assert records()[0]["reason"] == "PROPOSAL_" + provenance.upper()
    assert not Path("pending_approval.json").exists() and rig.calls == []
    assert rig.write(mgr, TriggerAction.FULL_PIPELINE) == Path("pending_approval.json")


@pytest.mark.parametrize("field,value", [
    ("cycle_id", "old"), ("stream_id", "other"), ("dataset_version", "old"),
    ("grade_id", "b" * 64), ("grade_state", "ABSTAINED"),
])
def test_current_final_grade_binding(rig, monkeypatch, field, value):
    grade = evidence()
    changed = dict(grade, **{field: value})
    current = dict(snapshot(grade)["current"], **changed)
    authority(monkeypatch, {"current": current, "grades": [changed], "charges": []})
    rig.write(rig.policy(), evidence=grade, provenance="accepted")
    rig.scan()
    assert records()[0]["outcome"] == ("pending" if value == "ABSTAINED" else "refused")
    assert rig.calls == []


@pytest.mark.parametrize("halt", ["custom.halt", "watcher_halt.flag"])
def test_stop(rig, monkeypatch, halt):
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    rig.write(rig.policy(), evidence=grade, provenance="accepted")
    Path(halt).touch()
    rig.scan()
    assert records()[0]["reason"] == "HALTED" and rig.calls == []


@pytest.mark.parametrize("kind,scope,reason", [
    ("pipeline_rerun", "full", "ACTION_NOT_ALLOWED"),
    ("learning_loop", "full", "ACTION_NOT_ALLOWED"),
    ("learning_loop", "steps_3_5_6", "MODE_NOT_ACTIONABLE"),
])
def test_direct_queue_refusals(rig, kind, scope, reason):
    rig.policy()
    assert rig.process(rig.queue(request_type=kind, scope=scope)) == "REFUSED"
    assert records()[0]["reason"] == reason and rig.calls == []


def test_restart_and_cooldown(rig, monkeypatch):
    from importlib import import_module
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    mgr = rig.policy()
    rig.write(mgr, evidence=grade, provenance="accepted")
    rig.scan()
    grade2 = evidence(2)
    authority(monkeypatch, snapshot(grade, grade2))
    rig.write(mgr, evidence=grade2, provenance="accepted")
    rig.scan()
    assert {row["reason"] for row in records()} == {"ELIGIBLE", "COOLDOWN"}
    approval = import_module("agents.watcher_trigger_approval")
    grade3 = evidence(3)
    authority(monkeypatch, snapshot(grade, grade2, grade3))
    rig.write(mgr, evidence=grade3, provenance="accepted")
    monkeypatch.setattr(approval, "boot_id", lambda: "new-boot")
    rig.scan()
    assert "STALE_BOOT" in {row["reason"] for row in records()}
    assert len(rig.calls) == 1


@pytest.mark.parametrize("flags", [(False, False), (False, True), (True, False), (True, True)])
def test_synthetic_flags_grant_no_watcher_authority(rig, flags):
    mgr = rig.policy(test_mode=flags[0], auto_approve_in_test_mode=flags[1])
    rig.write(mgr, evidence=evidence(), provenance="accepted")
    rig.scan()
    assert records()[0]["reason"] == ("SYNTHETIC_POLICY" if any(flags) else "AUTHORITY_UNAVAILABLE")
    assert rig.calls == []


def test_request_commitment_and_manual_commands(rig, monkeypatch, capsys):
    from chapter_13_triggers import main
    import sys

    mgr = rig.policy()
    path = rig.write(mgr, evidence=evidence(), provenance="accepted")
    assert path != Path("pending_approval.json")
    original = path.read_bytes()
    legacy = Path("pending_approval.json")
    legacy.write_bytes(original)
    monkeypatch.setattr(Chapter13TriggerManager, "execute_learning_loop",
                        lambda *_: pytest.fail("manual command launched"))
    for command in ("--approve", "--reject"):
        monkeypatch.setattr(sys, "argv", ["chapter_13_triggers.py", command])
        main()
        assert legacy.read_bytes() == original
        assert "require person mode" in capsys.readouterr().out
    legacy.unlink()

    from agents.watcher_trigger_approval import digest

    altered = json.loads(original)
    altered["created_at"] = "changed even with a recomputed self digest"
    altered.pop("payload_sha256")
    altered["payload_sha256"] = digest(altered)
    path.write_text(json.dumps(altered))
    rig.scan()
    assert records()[0]["reason"] == "REQUEST_CHANGED" and rig.calls == []


@pytest.mark.parametrize("halt", ["custom.halt", "watcher_halt.flag"])
def test_stop_after_approval(rig, monkeypatch, halt):
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    path = rig.write(rig.policy(), evidence=grade, provenance="accepted")
    assert path != Path("pending_approval.json")
    from agents import watcher_trigger_approval as approval

    save = approval.write_json_atomic

    def stop_after_write(path, data):
        result = save(path, data)
        if Path(path).name == "state.json" and any(
                row.get("approved_at") for row in data["decisions"].values()):
            Path(halt).touch()
        return result

    monkeypatch.setattr(approval, "write_json_atomic", stop_after_write)
    rig.scan()
    assert records()[0]["launch"]["reason"] == "HALTED_AT_HANDOFF"
    assert rig.calls == []
    state = json.loads(Path("watcher_trigger_approvals/state.json").read_text())
    assert state["limits"]["global"]["streak"] == 0
    assert state["limits"]["global"]["approved_at_draw"] == 1


def test_durable_write_failure_and_failed_launch(rig, monkeypatch, caplog):
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    path = rig.write(rig.policy(), evidence=grade, provenance="accepted")
    assert path != Path("pending_approval.json")
    from agents import watcher_trigger_approval as approval

    save = approval.write_json_atomic

    def storage_failure(path, data):
        if Path(path).name == "state.json" and data["decisions"]:
            raise OSError("fixture full disk")
        return save(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(approval, "write_json_atomic", storage_failure)
        rig.scan()
    assert not records() and rig.calls == []
    assert "fixture full disk" in caplog.text

    def fail(agent, scope, *, _approval_hook):
        assert records()[0]["launch"]["outcome"] == "intent"
        child = _approval_hook.intent(3, ["synthetic-only"])
        _approval_hook.launch_failed(child, "PopenFailed")
        return False

    monkeypatch.setattr(dispatch, "dispatch_learning_loop", fail)
    rig.scan()
    result = records()[0]
    journal = Path("watcher_trigger_approvals") / result["launch"]["journal"]
    assert [json.loads(line)["event"] for line in journal.read_text().splitlines()] == [
        "intent", "launch_failed"]
    assert result["launch"]["outcome"] == "failed"


@pytest.mark.parametrize("phase", ["approval", "intent", "live", "ended"])
def test_interrupted_launch_reconciliation(rig, monkeypatch, phase):
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    mgr = rig.policy()
    path = rig.write(mgr, evidence=grade, provenance="accepted")
    assert path != Path("pending_approval.json")
    from agents import watcher_trigger_approval as approval

    if phase == "approval":
        with monkeypatch.context() as patch:
            def crash(*args, **kwargs):
                raise SystemExit("before intent")
            patch.setattr(approval, "_launch", crash)
            with pytest.raises(SystemExit, match="before intent"):
                rig.scan()
    else:
        def crash(agent, scope, *, _approval_hook):
            if phase != "intent":
                key = _approval_hook.intent(5, ["synthetic-only"])
                _approval_hook.started(key, 123)
                if phase == "ended":
                    _approval_hook.ended(key, 0)
            raise SystemExit("during dispatch")
        with monkeypatch.context() as patch:
            patch.setattr(dispatch, "dispatch_learning_loop", crash)
            with pytest.raises(SystemExit, match="during dispatch"):
                rig.scan()

    if phase == "live":
        monkeypatch.setattr(approval, "child_states", lambda path: {
                                json.loads(path.read_text().splitlines()[0])["key"]: {"state": "alive"}
                            })
    assert rig.process(path) == "ALREADY_DECIDED"
    assert rig.calls == []
    launch = records()[0]["launch"]
    assert launch["outcome"] == {"approval": "prevented", "intent": "attention",
                                 "live": "intent", "ended": "interrupted"}[phase]
    if phase in ("intent", "live"):
        grade2 = evidence(2)
        authority(monkeypatch, snapshot(grade, grade2))
        rig.write(mgr, evidence=grade2, provenance="accepted")
        rig.scan()
        assert {"intent": "LAUNCH_UNRESOLVED", "live": "CHILD_RUNNING"}[phase] in {
            row["reason"] for row in records()}


def test_daemon_scan_cli_and_direct_call_share_claim(rig, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    import sys
    from agents import watcher_agent
    from chapter_13_triggers import main as chapter13_main

    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    path = rig.write(rig.policy(), evidence=grade, provenance="accepted")
    # The base CLI sees zero queue files unless a real request is staged.
    queued = rig.queue()
    queued.write_bytes(path.read_bytes())
    rig.watcher._scan_watcher_requests = rig.scan
    monkeypatch.setattr(watcher_agent, "WatcherAgent", lambda config: rig.watcher)
    started, finish = Event(), Event()

    def hold(agent, scope, **kwargs):
        rig.calls.append(scope)
        started.set()
        assert finish.wait(5)
        return True

    monkeypatch.setattr(dispatch, "dispatch_learning_loop", hold)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(rig.scan)
        try:
            assert path != Path("pending_approval.json")
            assert started.wait(5)
            assert rig.process(queued) == "CLAIM_BUSY"
            for command in ("--approve", "--reject"):
                monkeypatch.setattr(sys, "argv", ["chapter_13_triggers.py", command])
                assert chapter13_main() == 1
            monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--no-llm", "--process-requests"])
            with pytest.raises(SystemExit) as rc:
                watcher_agent.main()
            assert rc.value.code == 0
        finally:
            finish.set()
            future.result(5)
    assert rig.calls == ["steps_3_5_6"]
    assert len(records()) == 1


def test_cap_charges_duplicate_grades_and_counted_hit(rig, monkeypatch):
    grades = [evidence(i) for i in range(1, 6)]
    authority(monkeypatch, snapshot(grades[0]))
    mgr = rig.policy()
    assert rig.write(mgr, evidence=grades[0], provenance="accepted") != Path("pending_approval.json")
    rig.scan()
    refused = {"id": "refusal", "kind": "refused_retrain", "cycle_id": "swap-a", "draw_id": draw_id(3)}
    rollbacks = [{"id": f"rollback-{i}", "kind": "same_model_rollback", "model_id": "model-a",
                  "cycle_id": f"swap-{i}", "draw_id": draw_id(4)} for i in (1, 2)]
    authority(monkeypatch, snapshot(*grades, charges=[refused, *rollbacks]))
    rig.write(mgr, evidence=grades[-1], provenance="accepted")
    rig.scan()
    rig.scan()
    state = json.loads(Path("watcher_trigger_approvals/state.json").read_text())
    assert state["limits"]["global"]["streak"] == 3
    assert [n["code"] for n in state["notices"]].count("CAP_REACHED") == 1
    assert len(rig.calls) == 1
    hit = evidence(6, hit=True)
    miss = evidence(7)
    authority(monkeypatch, snapshot(*grades, grades[-1], hit, miss, charges=[refused, *rollbacks]))
    rig.write(mgr, evidence=miss, provenance="accepted")
    rig.scan()
    state = json.loads(Path("watcher_trigger_approvals/state.json").read_text())
    assert len(state["limits"]["global"]["draws"]) == 7
    assert state["limits"]["global"]["streak"] == 1 and len(rig.calls) == 2


@pytest.mark.parametrize("route", ["orchestrator", "watcher"])
@pytest.mark.parametrize("flags", [(False, False), (False, True), (True, False), (True, True)])
def test_orchestrator_counted_origin_and_legacy_synthetic_control(rig, monkeypatch, route, flags):
    import chapter_13_orchestrator as c13

    def cycle(setting):
        manager = rig.policy(setting, approval_route=route, test_mode=flags[0],
                             auto_approve_in_test_mode=flags[1])
        ev = TriggerEvaluation(True, TriggerType.HIT_RATE_COLLAPSE, TriggerAction.LEARNING_LOOP,
                               1.0, "fixture")
        monkeypatch.setattr(manager, "evaluate_triggers", lambda _: ev)
        monkeypatch.setattr(manager, "increment_run_counter", lambda: None)
        orchestrator = c13.Chapter13Orchestrator.__new__(c13.Chapter13Orchestrator)
        orchestrator.trigger_manager = manager
        orchestrator.policies_path = manager.policies_path
        orchestrator.policies = manager.policies
        orchestrator.loop_cycle_id = "counted-cycle"
        orchestrator._diag_kwargs = {"pool_source": "sealed"}
        orchestrator._detect_hit_regression = lambda _: False
        orchestrator._log_cycle = lambda _: None
        orchestrator.cycles_completed = 0
        orchestrator.use_llm = True
        orchestrator._check_llm_server = lambda: True
        orchestrator.llm_advisor = SimpleNamespace(analyze_diagnostics=lambda _: SimpleNamespace(
            to_dict=lambda: {}, recommended_action=SimpleNamespace(value="RETRAIN")))
        orchestrator.acceptance_engine = SimpleNamespace(validate_proposal=lambda *args:
            SimpleNamespace(to_dict=lambda: {}, result=c13.ValidationResult.ACCEPT))
        result = orchestrator.run_cycle()
        return result, manager.last_request

    sealed = {"counted_due_new": True, "primary_arm": "primary", "dataset_pointer": "pointer-ref",
              "sealed_ledger": "ledger-ref", "grading_version_id": "v1",
              "grading_dataset_sha256": "a" * 64, "due_target": {"date": "2026-01-01", "session": "am"},
              "due_grade": {"arm_id": "primary", "state": "GRADED_MISS", "ledger_line": 1,
                            "record_sha256": "b" * 64, "membership_hit": False}}
    monkeypatch.setattr(c13, "generate_diagnostics", lambda **kw: {"sealed_grading": sealed})
    monkeypatch.setattr(c13, "save_diagnostics", lambda _: None)

    result, _ = cycle("person")
    uses_bypass = all(flags) and route == "orchestrator"
    assert result["outcome"] == ("auto_executed_test_mode" if uses_bypass else "pending_approval")
    pending = Path("pending_approval.json")
    assert pending.exists() != uses_bypass
    pending.unlink(missing_ok=True)

    result, request = cycle("watcher")
    assert result["outcome"] == "pending_approval" and not pending.exists()
    stored = json.loads(Path(request["path"]).read_bytes())
    assert stored["evidence"]["cycle_id"] == "counted-cycle" and stored["provenance"] == "accepted"
    rig.scan()
    assert records()[0]["reason"] == ("SYNTHETIC_POLICY" if any(flags) else "AUTHORITY_UNAVAILABLE")


@pytest.mark.parametrize("damage", ["receipt_ref", "seal_sha256"])
def test_damaged_seal_or_receipt(rig, monkeypatch, damage):
    grade = evidence()
    damaged = snapshot(grade)
    damaged["current"][damage] = None
    authority(monkeypatch, damaged)
    rig.write(rig.policy(), evidence=grade, provenance="accepted")
    rig.scan()
    assert records()[0]["reason"] == "AUTHORITY_UNAVAILABLE" and rig.calls == []


def test_audit_artifact_and_selfplay_control(rig, monkeypatch):
    rig.policy()
    mgr = Chapter13TriggerManager(approval_requests="audit_only",
                                 audit_request_path=str(Path("audit.json").resolve()))
    artifact = rig.write(mgr)
    sealed_bytes = artifact.read_bytes()
    assert json.loads(sealed_bytes)["status"] == "audit_only"
    assert not Path("pending_approval.json").exists()
    queue = rig.queue()
    queue.write_bytes(sealed_bytes)
    assert rig.process(queue) == "REFUSED"
    assert records()[0]["reason"] == "MODE_NOT_ACTIONABLE"
    assert artifact.read_bytes() == sealed_bytes and queue.read_bytes() == sealed_bytes
    queue = rig.queue(request_type="selfplay_retrain")
    monkeypatch.setattr(dispatch, "_validate_selfplay_request", lambda *args: True)
    launches = []
    monkeypatch.setattr(dispatch, "dispatch_selfplay", lambda *args: launches.append("selfplay") or True)
    assert rig.process(queue) == "COMPLETED"
    assert launches == ["selfplay"] and rig.calls == []


def test_real_dispatch_step_order_and_child_journal(rig, monkeypatch):
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    assert rig.write(rig.policy(), evidence=grade, provenance="accepted") != Path("pending_approval.json")
    monkeypatch.setattr(dispatch, "dispatch_learning_loop", REAL_DISPATCH)
    steps = []

    def run_step(step, *, _loop):
        assert records()[0]["launch"]["outcome"] == "intent"
        key = _loop.intent(step, ["synthetic-step-command"])
        _loop.started(key, 123)
        _loop.ended(key, 0)
        steps.append(step)
        return {"success": True}

    rig.watcher.run_step = run_step
    rig.watcher.evaluate_results = lambda *a: (SimpleNamespace(recommended_action="proceed"), None)
    rig.scan()
    assert steps == [3, 5, 6]
    launch = records()[0]["launch"]
    journal = Path("watcher_trigger_approvals") / launch["journal"]
    assert [json.loads(line)["event"] for line in journal.read_text().splitlines()] == [
        "intent", "started", "ended"] * 3
    assert launch["outcome"] == "completed"


def test_legacy_pending_during_switch_and_busy_retry(rig, monkeypatch):
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    legacy = rig.write(rig.policy("person"))
    raw = legacy.read_bytes()
    mgr = rig.policy()
    path = rig.write(mgr, evidence=grade, provenance="accepted")
    assert path != legacy and legacy.read_bytes() == raw
    rig.scan()
    assert records()[0]["reason"] == "LEGACY_PENDING"
    monkeypatch.setattr(mgr, "execute_learning_loop", lambda steps: steps == [3, 5, 6])
    rig.policy("person")
    assert mgr.approve_request()
    rig.policy()
    rig.watcher._pipeline_running = True
    rig.write(mgr, evidence=grade, provenance="accepted")
    rig.scan()
    assert {row["reason"] for row in records()} == {"LEGACY_PENDING", "RUN_BUSY"}
    assert rig.calls == []
    rig.watcher._pipeline_running = False
    rig.scan()
    assert rig.calls == ["steps_3_5_6"]


def test_cooldown_counts_distinct_draws_and_releases_at_three(rig, monkeypatch):
    grades = [evidence(i) for i in range(1, 5)]
    authority(monkeypatch, snapshot(grades[0]))
    mgr = rig.policy()
    assert rig.write(mgr, evidence=grades[0], provenance="accepted") != Path("pending_approval.json")
    rig.scan()
    authority(monkeypatch, snapshot(*grades[:2], grades[1], grades[2]))
    rig.write(mgr, evidence=grades[2], provenance="accepted")
    rig.scan()
    assert "COOLDOWN" in {row["reason"] for row in records()}
    assert len(rig.calls) == 1
    authority(monkeypatch, snapshot(*grades))
    rig.write(mgr, evidence=grades[-1], provenance="accepted")
    rig.scan()
    assert len(rig.calls) == 2


# Fix-round regressions adapted from attack l005a.


def go(rig, monkeypatch, grades):
    authority(monkeypatch, snapshot(*grades))
    path = rig.write(rig.policy(), evidence=grades[-1], provenance="accepted")
    rig.scan()
    return path


def reasons():
    return [row["reason"] for row in records()]


def orch(rig, monkeypatch, result=None, action=None, llm_up=True, setting="watcher"):
    """Run the real cycle with synthetic diagnostics, a stub advisor and acceptance."""
    import chapter_13_orchestrator as orchestrator
    manager = rig.policy(setting, v1_approval_required={"retrain_execution": True})
    trigger = TriggerEvaluation(True, TriggerType.HIT_RATE_COLLAPSE,
                                TriggerAction.LEARNING_LOOP, 1.0, "fixture")
    manager.evaluate_triggers = lambda diagnostics: trigger
    manager.increment_run_counter = lambda: None
    cycle = orchestrator.Chapter13Orchestrator.__new__(orchestrator.Chapter13Orchestrator)
    cycle.trigger_manager = manager
    cycle.policies = manager.policies
    cycle.policies_path = manager.policies_path
    cycle._diag_kwargs = {"pool_source": "sealed"}
    cycle.use_llm = True
    cycle.auto_start_llm = False
    cycle.cycles_completed = 0
    cycle._check_llm_server = lambda: llm_up
    cycle._detect_hit_regression = lambda diagnostics: False
    proposal = SimpleNamespace(recommended_action=SimpleNamespace(value=action), to_dict=lambda: {})
    cycle.llm_advisor = SimpleNamespace(analyze_diagnostics=lambda diagnostics: proposal)
    cycle.acceptance_engine = SimpleNamespace(validate_proposal=lambda *args: SimpleNamespace(
        result=result, reason="fixture", violations=[], to_dict=lambda: {}))
    cycle.loop_cycle_id = "cycle-1"
    sealed = {"counted_due_new": True, "primary_arm": "a", "dataset_pointer": "p",
              "sealed_ledger": "l", "grading_version_id": "v", "grading_dataset_sha256": "f" * 64,
              "due_target": {"date": "2030-01-01", "session": "midday"},
              "due_grade": {"state": "GRADED_MISS", "arm_id": "a", "record_sha256": "e" * 64,
                            "ledger_line": 1, "membership_hit": False}}
    monkeypatch.setattr(orchestrator, "generate_diagnostics", lambda **kwargs: {
        "draw_id": "x", "sealed_grading": sealed, "summary_flags": ["REGIME_SHIFT_POSSIBLE"]})
    monkeypatch.setattr(orchestrator, "save_diagnostics", lambda diagnostics: None)
    if setting == "watcher":
        from agents.watcher_trigger_approval import grade_reference
        authority(monkeypatch, snapshot(grade_reference("cycle-1", sealed)))
    return cycle


def test_orch_accepted_WAIT_does_not_retrain(rig, monkeypatch):
    from chapter_13_acceptance import ValidationResult as V
    result = orch(rig, monkeypatch, V.ACCEPT, "WAIT").run_cycle()
    rig.scan()
    assert result["outcome"] == "no_action_needed"
    assert rig.calls == [] and not list(Path("watcher_trigger_approvals/requests").glob("*.json"))


def test_orch_llm_configured_but_down_skips_human_check(rig, monkeypatch):
    result = orch(rig, monkeypatch, llm_up=False).run_cycle()
    rig.scan()
    rig.scan()
    assert result["outcome"] == "pending_approval"
    assert rig.calls == [] and reasons() == ["HUMAN_CHECK_UNAVAILABLE"]
    assert records()[0]["outcome"] == "pending"
    assert [row["code"] for row in state()["notices"]] == ["HUMAN_CHECK_UNAVAILABLE"]


def test_orch_trigger_while_claim_is_held_is_not_lost(rig, monkeypatch):
    from chapter_13_acceptance import ValidationResult as V
    o = orch(rig, monkeypatch, V.ACCEPT, "RETRAIN")
    from agents.watcher_trigger_approval import claim

    with claim(Path.cwd()):          # a retrain, or just a poll, in the WATCHER process
        r = o.run_cycle()
    assert r["outcome"] != "error" and list(Path("watcher_trigger_approvals").glob("requests/*.json")), r


def test_cap_survives_stream_change(rig, monkeypatch):
    for n in (1, 4, 7):
        go(rig, monkeypatch, [evidence(i) for i in range(1, n+1)])
    assert len(rig.calls) == 3
    grade = dict(evidence(8), stream_id="other-arm")
    go(rig, monkeypatch, [evidence(i) for i in range(1, 8)] + [grade])
    assert len(rig.calls) == 3
    assert "CAP_REACHED" in reasons()


def test_regraded_draw_changes_streak(rig, monkeypatch):
    for n in (1, 4, 7):
        go(rig, monkeypatch, [evidence(i) for i in range(1, n+1)])
    # draw 7 is regraded (new governing publication): it was a hit
    gs = [evidence(i) for i in range(1, 7)] + [evidence(7, hit=True)] + [evidence(i) for i in (8, 9, 10)]
    go(rig, monkeypatch, gs)
    limits = next(iter(state()["limits"].values()))
    assert limits["last_hit_ordinal"] == 6 and len(rig.calls) == 4

    # A later correction to a miss restores the prior charges.
    go(rig, monkeypatch, [evidence(i) for i in range(1, 13)])
    assert next(iter(state()["limits"].values()))["last_hit_ordinal"] is None
    assert len(rig.calls) == 4


@pytest.mark.parametrize("command", ["approve_request", "reject_request"])
def test_legacy_manual_approve_refused_while_watcher(rig, monkeypatch, command):
    path = rig.write(rig.policy("person"))
    original = path.read_bytes()
    manager = rig.policy("watcher")
    monkeypatch.setattr(manager, "execute_learning_loop", lambda steps: pytest.fail("manual launch"))
    assert getattr(manager, command)() is False
    assert path.read_bytes() == original


def test_legacy_being_processed_by_poll_still_holds(rig, monkeypatch):
    path = rig.write(rig.policy("person"))
    request = json.loads(path.read_text())
    path.write_text(json.dumps(dict(request, status="processing_by_watcher")))
    go(rig, monkeypatch, [evidence(1)])
    assert rig.calls == [] and reasons() == ["LEGACY_PENDING"]


def test_damaged_request_file_does_not_block_later_requests(rig, monkeypatch):
    manager = rig.policy()
    damaged = rig.write(manager, evidence=evidence(1), provenance="accepted")
    damaged.write_bytes(damaged.read_bytes()[:40])
    os.utime(damaged, (1, 1))
    go(rig, monkeypatch, [evidence(1)])
    rig.scan()
    assert len(rig.calls) == 1
    assert sorted(reasons()) == ["ELIGIBLE", "REQUEST_INVALID"]


def test_provider_unexpected_error_is_contained(rig, monkeypatch):
    from agents import watcher_trigger_approval as approval

    def unavailable(root):
        raise RuntimeError("fixture provider failure")

    monkeypatch.setattr(approval, "read_authority", unavailable)
    monkeypatch.setattr(dispatch, "_validate_selfplay_request", lambda *args: True)
    monkeypatch.setattr(dispatch, "dispatch_selfplay", lambda *args: rig.calls.append("selfplay") or True)
    rig.write(rig.policy(), evidence=evidence(1), provenance="accepted")
    rig.queue(request_type="selfplay_retrain")
    Path("agents").mkdir()  # Match the scanner's module-relative workspace layout.
    rig.scan()
    assert rig.calls == ["selfplay"] and reasons() == ["AUTHORITY_UNAVAILABLE"]


def test_daemon_killed_mid_step_then_child_gone_recovers(rig, monkeypatch):
    from agents import watcher_loop

    def launch(agent, scope, *, _approval_hook):
        key = _approval_hook.intent(3, ["synthetic"])
        _approval_hook.started(key, 99999999)
        raise SystemExit

    with monkeypatch.context() as patch:
        patch.setattr(dispatch, "dispatch_learning_loop", launch)
        with pytest.raises(SystemExit):
            go(rig, patch, [evidence(1)])
    monkeypatch.setattr(watcher_loop, "proc_start_time", lambda pid: None)
    go(rig, monkeypatch, [evidence(i) for i in range(1, 5)])
    assert rig.calls == ["steps_3_5_6"]


@pytest.mark.parametrize("condition", ["authority", "busy", "halt"])
def test_transient_authority_gap_is_retried(rig, monkeypatch, condition):
    manager = rig.policy()
    grade = evidence(1)
    rig.write(manager, evidence=grade, provenance="accepted")
    authority(monkeypatch, None if condition == "authority" else snapshot(grade))
    if condition == "busy":
        rig.watcher._pipeline_running = True
    if condition == "halt":
        Path("custom.halt").touch()
    rig.scan()
    assert rig.calls == []
    authority(monkeypatch, snapshot(grade))
    rig.watcher._pipeline_running = False
    Path("custom.halt").unlink(missing_ok=True)
    rig.scan()
    assert rig.calls == ["steps_3_5_6"]


@pytest.mark.parametrize("dry", [False, True])
def test_person_audit_only_selfplay_file_as_head(rig, dry):
    rig.policy("person")
    request = rig.queue(request_type="selfplay_retrain", status="audit_only")
    assert rig.process(request, dry_run=dry) == "REJECTED"
    assert not request.exists()


def test_stream_id_same_file_other_spelling():
    from agents.watcher_trigger_approval import grade_reference

    sealed = {"counted_due_new": True, "primary_arm": "a", "dataset_pointer": "p.json",
              "sealed_ledger": "l", "grading_version_id": "v", "grading_dataset_sha256": "f" * 64,
              "due_target": {"date": "d", "session": "m"},
              "due_grade": {"state": "GRADED_MISS", "arm_id": "a",
                            "record_sha256": "e" * 64, "ledger_line": 1}}
    assert grade_reference("c", sealed) == grade_reference(
        "c", dict(sealed, dataset_pointer="./p.json"))


def test_cooldown_survives_stream_change(rig, monkeypatch):
    go(rig, monkeypatch, [evidence(1)])
    go(rig, monkeypatch, [evidence(1), dict(evidence(2), stream_id="other-arm")])
    assert rig.calls == ["steps_3_5_6"]
    assert "COOLDOWN" in reasons()


def test_person_commands_and_writer_use_plain_python(rig):
    rig.policy("person")
    repo = Path(__file__).resolve().parents[1]
    script = """
import sys
class Imports:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'agents', 'pydantic', 'torch'}:
            raise AssertionError('unexpected import: ' + fullname)
sys.meta_path.insert(0, Imports())
from chapter_13_triggers import Chapter13TriggerManager, TriggerAction, TriggerEvaluation, TriggerType
manager = Chapter13TriggerManager()
evaluation = TriggerEvaluation(True, TriggerType.HIT_RATE_COLLAPSE, TriggerAction.LEARNING_LOOP, 1.0, 'fixture')
manager.request_approval(evaluation)
manager.reject_request()
manager.request_approval(evaluation)
manager.execute_learning_loop = lambda steps: steps == [3, 5, 6]
assert manager.approve_request()
"""
    result = subprocess.run(["python3", "-S", "-c", script], env=dict(os.environ, PYTHONPATH=str(repo)),
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_prevented_approval_state_loss_fails_closed(rig, monkeypatch):
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    rig.write(rig.policy(), evidence=grade, provenance="accepted")
    from agents import watcher_trigger_approval as approval
    with monkeypatch.context() as patch:
        patch.setattr(approval, "_launch", lambda *a: "REFUSED")
        rig.scan()
    Path("watcher_trigger_approvals/state.json").unlink()
    rig.scan()
    assert not rig.calls


def test_finished_dispatch_with_timed_out_child_recovers(rig, monkeypatch):
    from agents import watcher_loop
    monkeypatch.setattr(watcher_loop, "proc_start_time", lambda pid: None)

    def timeout(agent, scope, *, _approval_hook):
        key = _approval_hook.intent(5, ["synthetic"])
        _approval_hook.started(key, 99999999)
        return False

    with monkeypatch.context() as patch:
        patch.setattr(dispatch, "dispatch_learning_loop", timeout)
        go(rig, patch, [evidence(1)])
    go(rig, monkeypatch, [evidence(i) for i in range(1, 5)])
    assert rig.calls == ["steps_3_5_6"]


@pytest.mark.parametrize("point", ["start", "between"])
def test_dispatch_stop_has_durable_reason(rig, monkeypatch, point):
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    rig.write(rig.policy(), evidence=grade, provenance="accepted")

    def run_step(step, *, _loop):
        key = _loop.intent(step, ["synthetic"])
        _loop.started(key, 123)
        _loop.ended(key, 0)
        Path("custom.halt").touch()
        return {"success": True}

    def launch(agent, scope, *, _approval_hook):
        if point == "start":
            Path("custom.halt").touch()
        return REAL_DISPATCH(agent, scope, _approval_hook=_approval_hook)

    rig.watcher.run_step = run_step
    rig.watcher.evaluate_results = lambda *a: (SimpleNamespace(recommended_action="proceed"), None)
    monkeypatch.setattr(dispatch, "dispatch_learning_loop", launch)
    rig.scan()
    assert records()[0]["launch"]["reason"] == (
        "HALTED_AT_DISPATCH" if point == "start" else "HALTED_BETWEEN_STEPS")


def test_cycle_binding_receipt_precedes_request_visibility(rig, monkeypatch):
    grade = evidence()
    replace = os.replace
    observed = []

    def observe(source, destination):
        path = Path(destination)
        if path.parent.name == "requests" and path.suffix == ".json":
            observed.append(path.with_suffix(".receipt").exists())
        return replace(source, destination)

    monkeypatch.setattr(os, "replace", observe)
    rig.write(rig.policy(), provenance="accepted", evidence=grade)
    assert observed == [True]



def test_person_cycle_does_not_import_approval_module(rig, monkeypatch):
    import builtins
    from chapter_13_acceptance import ValidationResult

    cycle = orch(rig, monkeypatch, ValidationResult.ACCEPT, "RETRAIN", setting="person")
    import_module = builtins.__import__

    def guard(name, globals=None, locals=None, fromlist=(), level=0):
        if name.startswith("agents") and (
                "watcher_trigger_approval" in name or "watcher_trigger_approval" in (fromlist or ())):
            raise AssertionError("person cycle loaded the WATCHER approver")
        return import_module(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guard)
    assert cycle.run_cycle()["outcome"] == "pending_approval"
    assert Path("pending_approval.json").exists()


def test_withdrawn_hit_holds_approval(rig, monkeypatch):
    grades = [evidence(i) for i in range(1, 8)]
    for end in (1, 4, 7):
        go(rig, monkeypatch, grades[:end])
    authority(monkeypatch, snapshot(*grades, evidence(8, hit=True)))
    rig.scan()
    assert state()["limits"]["global"]["streak"] == 0

    go(rig, monkeypatch, grades + [evidence(i) for i in (9, 10, 11)])
    assert len(rig.calls) == 3
    assert "AUTHORITY_UNAVAILABLE" in reasons()


def test_shortened_history_holds_approval(rig, monkeypatch):
    go(rig, monkeypatch, [evidence(i) for i in range(1, 6)])
    go(rig, monkeypatch, [evidence(i) for i in (9, 10, 11)])
    assert len(rig.calls) == 1
    assert "AUTHORITY_UNAVAILABLE" in reasons()


@pytest.mark.parametrize("at_cap", [False, True])
def test_stream_change_with_older_draws_cannot_advance_limits(rig, monkeypatch, at_cap):
    grades = [evidence(i) for i in range(1, 9)]
    for end in ((1, 4, 7) if at_cap else (1,)):
        go(rig, monkeypatch, grades[:end])
    expected = len(rig.calls)
    older = [dict(evidence(1, hit=i == 2), draw_id=f"2029-12-2{i}:midday")
             for i in (1, 2, 3)]
    end = 8 if at_cap else 2
    current = dict(grades[end - 1], stream_id="other-arm")
    go(rig, monkeypatch, older + grades[:end - 1] + [current])
    assert len(rig.calls) == expected
    assert ("CAP_REACHED" if at_cap else "COOLDOWN") in reasons()
    assert sum(n["code"] == "CAP_REACHED" for n in state()["notices"]) == int(at_cap)


def test_late_counted_draw_keeps_its_chronological_position(rig, monkeypatch):
    grades = [evidence(i) for i in range(1, 8)]
    go(rig, monkeypatch, [grades[0], grades[1], grades[3]])
    assert len(rig.calls) == 1
    go(rig, monkeypatch, grades[:6])
    assert len(rig.calls) == 1 and "COOLDOWN" in reasons()
    go(rig, monkeypatch, grades)
    assert len(rig.calls) == 2


@pytest.mark.parametrize("kind", ["unreadable", "directory", "dangling", "receipt"])
def test_unreadable_bound_file_does_not_block_later_request(rig, monkeypatch, kind):
    bad = rig.write(rig.policy(), evidence=evidence(), provenance="accepted")
    receipt = bad.with_suffix(".receipt")
    if kind in ("directory", "dangling"):
        bad.unlink()
        if kind == "directory":
            bad.mkdir()
        else:
            bad.symlink_to("missing")
    else:
        read_bytes = Path.read_bytes
        broken = (receipt if kind == "receipt" else bad).resolve()

        def read(path):
            if path.resolve() == broken:
                raise PermissionError("fixture unreadable")
            return read_bytes(path)

        monkeypatch.setattr(Path, "read_bytes", read)
    os.utime(bad, (1, 1), follow_symlinks=False)
    go(rig, monkeypatch, [evidence()])
    assert rig.calls == ["steps_3_5_6"]
    expected = "REQUEST_RECEIPT_INVALID" if kind == "receipt" else "REQUEST_INVALID"
    assert expected in reasons()


def test_failed_first_state_save_can_retry(rig, monkeypatch):
    from agents import watcher_trigger_approval as approval

    save = approval.write_json_atomic

    def fail_first(path, value):
        if path.name == "state.json":
            raise OSError("fixture full disk")
        return save(path, value)

    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    rig.write(rig.policy(), evidence=grade, provenance="accepted")
    with monkeypatch.context() as patch:
        patch.setattr(approval, "write_json_atomic", fail_first)
        rig.scan()
    assert rig.calls == []
    rig.scan()
    assert rig.calls == ["steps_3_5_6"]


@pytest.mark.parametrize("kind, expected", [("selfplay_retrain", "REJECTED"),
                                            ("fixture_unknown", "UNKNOWN_TYPE")])
def test_person_audit_queue_decision_uses_existing_log(rig, monkeypatch, kind, expected):
    logged = []
    monkeypatch.setattr(dispatch, "_log_dispatch_decision", lambda *args: logged.append(args[3]))
    rig.policy("person")
    assert rig.process(rig.queue(request_type=kind, status="audit_only")) == expected
    assert logged == [expected]


def test_retry_preserves_decision_named_in_original_notice(rig, monkeypatch):
    grade = evidence()
    rig.write(rig.policy(), evidence=grade, provenance="accepted")
    authority(monkeypatch, None)
    rig.scan()
    previous = records()[0]
    assert previous["approval_id"] == state()["notices"][0]["approval_id"]
    authority(monkeypatch, snapshot(grade))
    rig.scan()
    assert records()[0]["outcome"] == "approved"
    assert state().get("prior_decisions", {}).get(previous["approval_id"]) == previous
