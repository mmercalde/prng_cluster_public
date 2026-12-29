"""Item 25 through the Chapter 13 writer and dispatch entry points, with no real launches."""
import errno
import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents import watcher_dispatch as dispatch
from chapter_13_triggers import Chapter13TriggerManager, TriggerAction, TriggerEvaluation, TriggerType

REAL_DISPATCH = dispatch.dispatch_learning_loop


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "agents").mkdir()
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
    from agents import watcher_agent
    texts = []      # [s928a] the stand-in sender: no test reaches cluster_notify.sh
    monkeypatch.setattr(watcher_agent, "notify_telegram", texts.append)
    policy_path = Path("watcher_policies.json")

    def policy(value="watcher", **overrides):
        settings = {"trigger_approval_limits": {"max_streak": 3, "cooldown_graded_draws": 3}}
        if value is not None:
            settings["trigger_approver"] = {"retrain": value}
        policy_path.write_text(json.dumps(dict(settings, **overrides)))
        return Chapter13TriggerManager(policies_path=policy_path)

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

    return SimpleNamespace(watcher=watcher, calls=calls, policy=policy, write=write, queue=queue, texts=texts,
                           scan=lambda **kw: dispatch._scan_watcher_requests(watcher, **kw),
                           process=lambda path, **kw: dispatch.process_chapter_13_request(
                               watcher, str(path), **kw))


def state():
    return json.loads(Path("watcher_trigger_approvals/state.json").read_text())


def records():
    return list(state()["decisions"].values())


def draw_id(index):
    return f"1999-01-{index:02d}:midday"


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
    monkeypatch.setattr(approval, "read_authority", lambda root, request=None: snapshot)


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
        monkeypatch.setattr(sys, "argv", ["chapter_13_triggers.py", command, "--policies", "watcher_policies.json"])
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
    assert records()[0]["launch"]["outcome"] == "approved"
    assert rig.calls == []
    assert state()["limits"]["global"]["streak"] == 0
    assert state()["limits"]["global"]["approved_at_draw"] is None
    monkeypatch.setattr(approval, "write_json_atomic", save)
    Path(halt).unlink()
    assert rig.scan() == 1
    assert rig.calls == ["steps_3_5_6"]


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
    assert rig.process(path) == ("COMPLETED" if phase == "approval" else "ALREADY_DECIDED")
    assert rig.calls == (["steps_3_5_6"] if phase == "approval" else [])
    launch = records()[0]["launch"]
    assert launch["outcome"] == {"approval": "completed", "intent": "attention",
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
                monkeypatch.setattr(sys, "argv", ["chapter_13_triggers.py", command, "--policies", "watcher_policies.json"])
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
              "sealed_ledger": "ledger-ref", "pool_grades": "grades-ref", "grading_version_id": "v1",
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


@pytest.mark.parametrize("failure", [None, "popen", "first-policy", "later-policy"])
def test_real_dispatch_step_order_and_child_journal(rig, monkeypatch, failure):
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    assert rig.write(rig.policy(), evidence=grade, provenance="accepted") != Path("pending_approval.json")
    monkeypatch.setattr(dispatch, "dispatch_learning_loop", REAL_DISPATCH)
    from agents import watcher_agent

    # No agent initialization, manifests, fleet, preflight, output reads or pipeline children.
    agent = watcher_agent.WatcherAgent.__new__(watcher_agent.WatcherAgent)
    agent.config = rig.watcher.config
    agent.config.manifests_dir = "fixture_manifests"
    agent.config.force_steps = {3, 5, 6}
    agent.config.get_step_timeout_minutes = lambda step: 1
    agent._ensure_execution_set = lambda params: None
    agent._run_preflight_check = lambda step: (True, "fixture")
    agent._hand_down_rig_profile = lambda env, step: None
    agent._write_progress_atomic = lambda *a, **kw: None
    agent._run_post_step_cleanup = lambda step: None
    agent._find_results = lambda step: None
    agent.evaluate_results = lambda *a: (SimpleNamespace(recommended_action="proceed"), None)
    scripts = {step: f"fixture_step_{step}.py" for step in (3, 5, 6)}
    for script in scripts.values():
        Path(script).write_text("print('harmless fixture child')\n")
    monkeypatch.setattr(watcher_agent, "STEP_SCRIPTS", scripts)
    popen = subprocess.Popen
    attempted = []

    def child(argv, *args, **kwargs):
        attempted.append(argv)
        if failure == "popen":
            raise OSError("fixture Popen failed")
        if failure == "later-policy":
            Path("watcher_policies.json").unlink()
        return popen(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", child)
    if failure == "first-policy":
        agent._hand_down_rig_profile = lambda *args: Path("watcher_policies.json").unlink()
    scanned = dispatch._scan_watcher_requests(agent)

    launch = records()[0]["launch"]
    limits = state()["limits"]["global"]
    if failure == "first-policy":
        assert scanned == 0 and not attempted
        assert launch["outcome"] == "approved"
        assert limits["approved_at_draw"] is None and limits["streak"] == 0
        assert [row["code"] for row in state()["notices"]] == ["POLICY_UNAVAILABLE"]
        assert not list(Path("watcher_trigger_approvals").glob("children-*.jsonl"))
        rig.policy()
        agent._hand_down_rig_profile = lambda *args: None
        assert dispatch._scan_watcher_requests(agent) == 1
        assert attempted == [["python3", script] for script in scripts.values()]
        assert records()[0]["launch"]["outcome"] == "completed"
        return
    journal = Path("watcher_trigger_approvals") / launch["journal"]
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    if failure == "popen":
        assert [row["event"] for row in rows] == ["intent", "launch_failed"]
        assert rows[0]["key"] == rows[1]["key"]
        assert attempted == [["python3", scripts[3]]]
        assert launch["outcome"] == "failed"
        return
    if failure == "later-policy":
        assert [row["event"] for row in rows] == ["intent", "started", "ended"]
        assert all(row["key"] == rows[0]["key"] for row in rows)
        assert attempted == [["python3", scripts[3]]]
        assert launch["outcome"] == "failed" and launch["reason"] == "POLICY_UNAVAILABLE"
        assert limits["approved_at_draw"] == 1 and limits["streak"] == 0
        assert [row["code"] for row in state()["notices"]] == ["POLICY_UNAVAILABLE"]
        rig.policy()
        assert dispatch._scan_watcher_requests(agent) == 0
        assert attempted == [["python3", scripts[3]]]
        return
    assert [row["event"] for row in rows] == ["intent", "started", "ended"] * 3
    assert [row["step"] for row in rows[::3]] == [3, 5, 6]
    for step, (intent, started, ended) in zip(scripts, zip(rows[::3], rows[1::3], rows[2::3])):
        argv = ["python3", scripts[step]]
        command_digest = hashlib.sha256(json.dumps(argv, separators=(",", ":")).encode()).hexdigest()
        assert intent["argv"] == ["sha256:" + command_digest]
        assert intent["argv_sha256"] == hashlib.sha256(
            json.dumps(intent["argv"], separators=(",", ":")).encode()
        ).hexdigest()
        assert started["key"] == ended["key"] == intent["key"]
        assert ended["rc"] == 0
    assert launch["outcome"] == "completed"


def test_legacy_pending_during_switch_and_busy_retry(rig, monkeypatch):
    grade = dict(evidence(), graded_at_utc="2000-01-01T00:00:00Z")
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
    assert not rig.calls and "PERSON_RETRAIN_APPROVED" in reasons()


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
              "sealed_ledger": "l", "pool_grades": "g", "grading_version_id": "v", "grading_dataset_sha256": "f" * 64,
              "due_target": {"date": "1999-01-01", "session": "midday"},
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

    def unavailable(root, request=None):
        raise RuntimeError("fixture provider failure")

    monkeypatch.setattr(approval, "read_authority", unavailable)
    monkeypatch.setattr(dispatch, "_validate_selfplay_request", lambda *args: True)
    monkeypatch.setattr(dispatch, "dispatch_selfplay", lambda *args: rig.calls.append("selfplay") or True)
    rig.write(rig.policy(), evidence=evidence(1), provenance="accepted")
    rig.queue(request_type="selfplay_retrain")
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
@pytest.mark.parametrize("marker", [{"status": "audit_only"}, {"record_only": True}])
def test_person_audit_only_selfplay_file_as_head(rig, dry, marker):
    rig.policy("person")
    request = rig.queue(request_type="selfplay_retrain", **marker)
    original = request.read_bytes()
    status = rig.process(request, dry_run=dry)
    # A dry run validates the request without recording or moving a rejected request.
    if dry:
        assert request.read_bytes() == original
        assert not (request.parent / "archive").exists()
        assert not Path("watcher_decisions.jsonl").exists()
        assert status == "DRY_RUN_OK"
    else:
        assert status == "REJECTED"
        assert not request.exists()
        assert next((request.parent / "archive").glob("REJECTED_*")).read_bytes() == original
        assert json.loads(Path("watcher_decisions.jsonl").read_text())["status"] == "REJECTED"


def test_stream_id_same_file_other_spelling():
    from agents.watcher_trigger_approval import grade_reference

    sealed = {"counted_due_new": True, "primary_arm": "a", "dataset_pointer": "p.json",
              "sealed_ledger": "l", "pool_grades": "g", "grading_version_id": "v", "grading_dataset_sha256": "f" * 64,
              "due_target": {"date": "1999-01-01", "session": "midday"},
              "due_grade": {"state": "GRADED_MISS", "arm_id": "a",
                            "record_sha256": "e" * 64, "ledger_line": 1}}
    original = grade_reference("c", sealed)
    assert original is not None and original == grade_reference(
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
import json
import sys
from pathlib import Path
class Imports:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'agents', 'pydantic', 'torch'}:
            raise AssertionError('unexpected import: ' + fullname)
sys.meta_path.insert(0, Imports())
from chapter_13_triggers import Chapter13TriggerManager, TriggerAction, TriggerEvaluation, TriggerType
manager = Chapter13TriggerManager(policies_path="watcher_policies.json")
evaluation = TriggerEvaluation(True, TriggerType.HIT_RATE_COLLAPSE, TriggerAction.LEARNING_LOOP, 1.0, 'fixture')
manager.request_approval(evaluation)
assert manager.reject_request() is None and json.loads(Path("pending_approval.json").read_text())["status"] == "rejected"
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
    if point == "start":
        assert records()[0]["launch"]["outcome"] == "approved"
        assert state()["limits"]["global"]["approved_at_draw"] is None
    else:
        assert records()[0]["launch"]["reason"] == "HALTED_BETWEEN_STEPS"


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


def test_cap_sends_one_text(rig, monkeypatch):
    """[s928a] One text each time the limit is reached, after the saved state; none at the next look or a restart."""
    def grade(i, hit=False):     # evidence() names a grade by one hex digit, so up to 15 draws only
        return dict(evidence(i % 15 or 15, hit=hit), cycle_id=f"cycle-{i}", draw_id=draw_id(i),
                    grade_id=hashlib.sha256(str(i).encode()).hexdigest())

    grades = [grade(i) for i in range(1, 20)]
    for end in (1, 4):
        go(rig, monkeypatch, grades[:end])
    assert rig.texts == []
    go(rig, monkeypatch, grades[:7])                   # the third retrain without a hit
    assert [n["code"] for n in state()["notices"]].count("CAP_REACHED") == 1 and len(rig.texts) == 1
    text = rig.texts[0]
    for words in (f"run {Path.cwd().name}", "3 retrains in a row without a hit in the pool that counts",
                  "With the present settings WATCHER approves no more retrains until a counted hit",
                  "This limit stops neither predicting nor grading", "[ACTION REQUIRED]",
                  "watcher_agent.py --step1-search-open"):
        assert words in text, words
    assert "1999-" not in text and "practice" not in text and "primary" not in text
    rig.scan()
    go(rig, monkeypatch, grades[:8])
    assert "CAP_REACHED" in reasons()
    dispatch._trigger_approval(SimpleNamespace(config=rig.watcher.config))     # a restart: a new WATCHER
    assert len(rig.texts) == 1
    hit = grade(10, hit=True)
    for end in (11, 14, 17):
        go(rig, monkeypatch, grades[:9] + [hit] + grades[10:end])
    assert sum(n["code"] == "CAP_REACHED" for n in state()["notices"]) == 2 and len(rig.texts) == 2


def test_cap_text_that_raises_changes_nothing(rig, monkeypatch, caplog):
    from agents import watcher_agent
    grades = [evidence(i) for i in range(1, 9)]
    for end in (1, 4):
        go(rig, monkeypatch, grades[:end])
    saved = []

    def sender(text):
        saved.extend(n["code"] for n in state()["notices"] if n["code"] == "CAP_REACHED")   # saved before
        raise RuntimeError("fixture sender down")

    monkeypatch.setattr(watcher_agent, "notify_telegram", sender)
    authority(monkeypatch, snapshot(*grades[:7]))
    path = rig.write(rig.policy(), evidence=grades[6], provenance="accepted")
    queued = rig.queue()
    queued.write_bytes(path.read_bytes())
    assert rig.process(queued) == "COMPLETED" and saved == ["CAP_REACHED"]
    assert "CAP_REACHED text not sent" in caplog.text and len(rig.calls) == 3
    go(rig, monkeypatch, grades[:8])
    assert "CAP_REACHED" in reasons()
    rig.scan()
    assert saved == ["CAP_REACHED"]                     # no second try


def test_cap_that_a_hit_ends_in_the_same_look(rig, monkeypatch):
    """Beta R1 Q4: the limit is saved, then a newer grade in the same look is a hit: the text asks for nothing."""
    from agents import watcher_trigger_approval as approval
    charges = [dict(id=str(i), kind="refused_retrain", cycle_id=f"cycle-{i}", draw_id=draw_id(i)) for i in (1, 2, 3)]
    old = [evidence(i) for i in range(1, 5)]
    new = old + [evidence(5, hit=True), evidence(6)]
    mgr = rig.policy()
    rig.write(mgr, evidence=old[-1], provenance="accepted")
    rig.write(mgr, evidence=new[-1], provenance="accepted")
    monkeypatch.setattr(approval, "read_authority", lambda root, request=None: snapshot(
        *(old if request["evidence"]["draw_id"] == draw_id(4) else new), charges=charges))
    rig.scan()
    assert reasons().count("CAP_REACHED") == 1 and len(rig.calls) == 1 # the hold ended, the second one was approved
    assert not state()["limits"]["global"]["cap_notified"]
    text, = rig.texts
    assert "3 retrains in a row" in text and "a counted hit has ended this hold since" in text
    assert "ACTION" not in text and "approves no more" not in text and "--step1" not in text
    assert "newer hold" not in text


@pytest.mark.parametrize("sender", ["works", "fails once"])
def test_two_caps_in_one_look(rig, monkeypatch, caplog, sender):
    """Beta R2 Q2: a recovered retrain reaches the limit, a corrected grade ends that hold, the next retrain reaches it
    again, all in one look: one text asks, the earlier hold is told as ended; a text that fails keeps no other back."""
    from agents import watcher_agent
    for end in (1, 4):
        go(rig, monkeypatch, [evidence(i) for i in range(1, end + 1)])

    def killed(agent, scope, *, _approval_hook):
        key = _approval_hook.intent(5, ["synthetic-only"])
        _approval_hook.started(key, 123)
        _approval_hook.ended(key, 0)
        raise SystemExit("during dispatch")

    with monkeypatch.context() as patch:
        patch.setattr(dispatch, "dispatch_learning_loop", killed)
        with pytest.raises(SystemExit, match="during dispatch"):
            go(rig, patch, [evidence(i) for i in range(1, 8)])
    assert rig.texts == [] and "CAP_REACHED" not in [n["code"] for n in state()["notices"]]
    tried = []

    def send(text):
        tried.append(text)
        if sender == "fails once" and len(tried) == 1:
            raise RuntimeError("fixture sender down")
        return True

    monkeypatch.setattr(watcher_agent, "notify_telegram", send)
    go(rig, monkeypatch, [evidence(i, hit=i == 2) for i in range(1, 11)])   # draw 2 is corrected to a hit
    assert [n["streak"] for n in state()["notices"] if n["code"] == "CAP_REACHED"] == [3, 3]
    assert state()["limits"]["global"]["cap_notified"] and len(rig.calls) == 3
    ended, asks = tried
    assert "a counted hit has ended this hold since. Nothing to do for this hold." in ended
    assert "A newer hold of the same look has its own text" in ended   # they can arrive in either order
    assert "ACTION" not in ended and "--step1" not in ended and "approves no more" not in ended
    assert "[ACTION REQUIRED]" in asks and "--step1-search-open" in asks and "ended this hold" not in asks
    assert caplog.text.count("CAP_REACHED text not sent") == (sender == "fails once")
    rig.scan()
    assert len(tried) == 2


@pytest.mark.parametrize("case", ["not started", "first read"])
def test_cap_text_that_is_lost_is_logged_once(rig, monkeypatch, caplog, case):
    from agents import watcher_agent, watcher_trigger_approval as approval
    for end in (1, 4):
        go(rig, monkeypatch, [evidence(i) for i in range(1, end + 1)])
    if case == "not started":
        monkeypatch.setattr(watcher_agent, "notify_telegram", lambda text: False)
    else:
        read, seen = approval._state, []

        def failing(directory):
            seen.append(1)
            if len(seen) == 1:
                raise OSError(errno.EIO, "fixture read")
            return read(directory)
        monkeypatch.setattr(approval, "_state", failing)
    go(rig, monkeypatch, [evidence(i) for i in range(1, 8)])
    assert [n["code"] for n in state()["notices"]].count("CAP_REACHED") == 1 and len(rig.calls) == 3
    assert sum("CAP_REACHED text" in line for line in caplog.text.splitlines()) == 1 and rig.texts == []


def test_cap_text_never_at_person(rig, monkeypatch):
    from agents import watcher_trigger_approval as approval
    grades = [evidence(i) for i in range(1, 9)]
    for end in (1, 4):
        go(rig, monkeypatch, grades[:end])
    authority(monkeypatch, snapshot(*grades[:7]))
    rig.write(rig.policy("person"), evidence=grades[6], provenance="accepted")
    rig.scan()
    assert rig.texts == [] and "CAP_REACHED" not in [n["code"] for n in state()["notices"]]
    seen = {}
    monkeypatch.setattr(approval, "process", lambda *a, **kw: seen.update(kw) or 0)
    rig.policy("watcher")
    dispatch._trigger_approval(rig.watcher, practice=lambda: None)
    seen["notify"]({"streak": 3, "active": True})
    assert "(practice run, made-up draws)" in rig.texts[-1]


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
    older = [dict(evidence(1, hit=i == 2), draw_id=f"1998-12-2{i}:midday")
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
    read_hits = []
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
                read_hits.append(path.resolve())
                raise PermissionError("fixture unreadable")
            return read_bytes(path)

        monkeypatch.setattr(Path, "read_bytes", read)
    os.utime(bad, (1, 1), follow_symlinks=False)
    go(rig, monkeypatch, [evidence()])
    assert rig.calls == ["steps_3_5_6"]
    if kind == "unreadable":
        assert read_hits == [bad.resolve()]
        assert reasons() == ["ELIGIBLE"]
    else:
        expected = "REQUEST_RECEIPT_UNAVAILABLE" if kind == "receipt" else "REQUEST_INVALID"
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


@pytest.mark.parametrize("source", ["request", "receipt", "queue"])
def test_transient_file_read_recovers_without_refusal(rig, monkeypatch, source):
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    bound = rig.write(rig.policy(), evidence=grade, provenance="accepted")
    if source == "queue":
        target = rig.queue()
        target.write_bytes(bound.read_bytes())
        bound.unlink()
    else:
        target = bound.with_suffix(".receipt") if source == "receipt" else bound
    target = target.resolve()
    open_file, read_bytes = open, Path.read_bytes

    def fail_once(path):
        nonlocal failed
        if not failed and Path(path).resolve() == target:
            failed = True
            raise OSError(errno.EMFILE, "fixture read failed once")

    def read(path):
        fail_once(path)
        return read_bytes(path)

    def open_queue(path, *args, **kwargs):
        fail_once(path)
        return open_file(path, *args, **kwargs)

    failed = False
    monkeypatch.setattr(Path, "read_bytes", read)
    if source == "queue":
        monkeypatch.setattr(dispatch, "open", open_queue, raising=False)
    assert rig.scan() == (1 if source == "receipt" else 0)
    assert failed and target.exists() and rig.calls == []
    if source == "receipt":
        assert [(row["outcome"], row["reason"]) for row in records()] == [
            ("pending", "REQUEST_RECEIPT_UNAVAILABLE")
        ]
    else:
        assert not Path("watcher_trigger_approvals/state.json").exists() or records() == []
        assert not Path("watcher_requests/archive").exists()
    rig.scan()
    assert rig.calls == ["steps_3_5_6"]
    assert [(row["outcome"], row["reason"]) for row in records()] == [("approved", "ELIGIBLE")]
    assert all(not notice["code"].endswith("_INVALID") for notice in state()["notices"])


@pytest.mark.parametrize("source", ["queue", "request", "receipt"])
@pytest.mark.parametrize("payload", ["{", '{"nested":' * 10000 + "0" + "}" * 10000],
                         ids=["broken", "deep"])
def test_invalid_json_does_not_stop_later_requests(rig, monkeypatch, source, payload):
    manager = rig.policy()
    if source == "queue":
        bad = rig.queue().rename("watcher_requests/00_bad.json")
        good = rig.queue(request_type="selfplay_retrain", record_only=True)
    else:
        bad = rig.write(manager, evidence=evidence(), provenance="accepted")
        good = None
        os.utime(bad, (1, 1))
        if source == "receipt":
            bad = bad.with_suffix(".receipt")
    bad.write_text(payload)
    if source == "request":
        os.utime(bad, (1, 1))
    if source == "queue":
        assert rig.scan() == 2
        assert good is not None and not good.exists()
        assert list(bad.parent.glob("archive/INVALID_*_00_bad.json"))
    else:
        later = go(rig, monkeypatch, [evidence()])
        assert rig.calls == ["steps_3_5_6"]
        expected = "REQUEST_RECEIPT_INVALID" if source == "receipt" else "REQUEST_INVALID"
        rejected = next(row for row in records() if row["reason"] == expected)
        assert rejected["outcome"] == "refused"
        assert Path(rejected["request_path"]).stem == bad.stem
        assert Path(next(row for row in records() if row["reason"] == "ELIGIBLE")
                    ["request_path"]) == later.resolve()


@pytest.mark.parametrize("damage", ["missing", "broken", "deep"])
def test_dispatch_policy_is_relative_to_program(rig, tmp_path, monkeypatch, damage):
    rig.policy("person")
    program_policy = tmp_path / "watcher_policies.json"
    if damage == "missing":
        program_policy.unlink()
    else:
        program_policy.write_text("{" if damage == "broken" else "[" * 10000 + "]" * 10000)
    queued = rig.queue().resolve()
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    rig.policy()
    assert rig.process(queued) == "WAITING_FOR_PERSON"
    assert rig.scan() == 0
    assert queued.exists()


def test_manager_uses_configured_policy_after_chdir(rig, tmp_path, monkeypatch):
    manager = rig.policy("person")
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    rig.policy()
    assert rig.write(manager) == Path("pending_approval.json")


def test_orchestrator_uses_configured_policy_after_chdir(rig, tmp_path, monkeypatch):
    from chapter_13_acceptance import ValidationResult

    cycle = orch(rig, monkeypatch, result=ValidationResult.ACCEPT, action="retrain", setting="person")
    request = cycle.trigger_manager.request_approval

    def assert_person_at_write(*args, **kwargs):
        assert not hasattr(cycle.trigger_manager, "trigger_approval_context")
        return request(*args, **kwargs)

    monkeypatch.setattr(cycle.trigger_manager, "request_approval", assert_person_at_write)
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    rig.policy()
    assert cycle.run_cycle()["outcome"] == "pending_approval"
    assert Path("pending_approval.json").is_file()


@pytest.mark.parametrize("source", ["state", "journal", "policy"])
def test_deep_shared_json_does_not_stop_ordinary_queue(rig, monkeypatch, source, caplog):
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    rig.write(rig.policy(), evidence=grade, provenance="accepted")
    rig.scan()
    directory = Path("watcher_trigger_approvals")
    if source == "state":
        bad = directory / "state.json"
    elif source == "journal":
        from agents import watcher_trigger_approval as approval

        current = state()
        current.pop("payload_sha256")
        decision = next(iter(current["decisions"].values()))
        decision["launch"]["outcome"] = "intent"
        approval._save(directory, current)
        bad = approval._journal(directory, decision)
    else:
        bad = Path("watcher_policies.json")
    bad.write_text("[" * 10000 + "]" * 10000 + "\n")
    queued = rig.queue(request_type="selfplay_retrain", record_only=True)
    assert rig.scan() == 1
    assert not queued.exists()
    assert bad.name in caplog.text
    assert rig.calls == ["steps_3_5_6"]


@pytest.mark.parametrize("switch_after_intent", [False, True])
def test_dispatch_handoff_rereads_program_policy(rig, tmp_path, monkeypatch, switch_after_intent):
    from agents import watcher_trigger_approval as approval

    manager = rig.policy()
    program_policy = tmp_path / "watcher_policies.json"
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    rig.policy("person")
    path = rig.write(manager, evidence=grade, provenance="accepted")

    save = approval._save

    def change_policy_on_intent(directory, current):
        save(directory, current)
        if switch_after_intent and any(row.get("launch", {}).get("outcome") == "intent"
                                       for row in current["decisions"].values()):
            program_policy.write_text('{"trigger_approver":{"retrain":"person"}}')

    monkeypatch.setattr(approval, "_save", change_policy_on_intent)
    assert rig.process(path) == ("REFUSED" if switch_after_intent else "COMPLETED")
    assert rig.calls == ([] if switch_after_intent else ["steps_3_5_6"])
    if switch_after_intent:
        assert records()[0]["launch"]["reason"] == "POLICY_CHANGED"
        assert records()[0]["launch"]["outcome"] == "prevented"
        assert [row["code"] for row in state()["notices"]] == ["POLICY_CHANGED"]
        assert state()["limits"]["global"]["approved_at_draw"] is None
        assert state()["limits"]["global"]["streak"] == 0


@pytest.mark.parametrize("damage", [
    "missing", "permission", "directory", "truncated", "malformed", "non-object",
    "disk", "nested", "encoding", "non-finite",
])
def test_policy_unavailable_at_handoff_retries(rig, monkeypatch, caplog, damage):
    from agents import watcher_trigger_approval as approval

    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    request = rig.write(rig.policy(), evidence=grade, provenance="accepted")
    original = request.read_bytes()
    policy = Path("watcher_policies.json").resolve()
    good = policy.read_bytes()
    launch = approval._launch
    open_file = Path.open
    approved = []

    def open_policy(path, *args, **kwargs):
        if path == policy:
            if damage == "permission":
                raise PermissionError(errno.EACCES, "fixture policy")
            if damage == "disk":
                class FailingRead:
                    def __enter__(self):
                        return self

                    def __exit__(self, *exc):
                        pass

                    def read(self, *args):
                        raise OSError(errno.EIO, "fixture mid-read failure")

                return FailingRead()
        return open_file(path, *args, **kwargs)

    def fail_at_handoff(*args, **kwargs):
        approved.append(records()[0])
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", open_policy)
            if damage in ("missing", "directory"):
                policy.unlink()
                if damage == "directory":
                    policy.mkdir()
            elif damage not in ("permission", "disk"):
                policy.write_bytes({
                    "truncated": b'{"trigger_approver":',
                    "malformed": b'not JSON',
                    "non-object": b'[]',
                    "nested": b'{"x":' + b'[' * 10000 + b']' * 10000 + b'}',
                    "encoding": b'\xff',
                    "non-finite": b'{"x":NaN}',
                }[damage])
            try:
                return launch(*args, **kwargs)
            finally:
                if policy.is_dir():
                    policy.rmdir()
                with open_file(policy, "wb") as file:
                    file.write(good)

    with monkeypatch.context() as patch:
        patch.setattr(approval, "_launch", fail_at_handoff)
        for _ in range(2):
            assert rig.scan() == 0
            assert len(records()) == 1 and records()[0] == approved[0]
            assert request.read_bytes() == original
            limits = state()["limits"]["global"]
            assert (limits["approved_at_draw"], limits["streak"], limits["charged_cycles"]) == (None, 0, {})
            assert not rig.calls
            assert not list(request.parent.parent.glob("children-*.jsonl"))
    notices = state()["notices"]
    assert [(row["code"], row["approval_id"]) for row in notices] == [
        ("POLICY_UNAVAILABLE", approved[0]["approval_id"])]
    assert caplog.text.count('Trigger approval owner notice {"approval_id"') == 1
    assert rig.scan() == 1
    assert records()[0]["approval_id"] == approved[0]["approval_id"]
    assert records()[0]["launch"]["outcome"] == "completed"
    assert rig.calls == ["steps_3_5_6"]
    assert request.read_bytes() == original


def test_deep_policy_digest_unavailable_at_handoff(rig, monkeypatch):
    from agents import watcher_trigger_approval as approval

    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    request = rig.write(rig.policy(), evidence=grade, provenance="accepted")
    real_digest = approval.digest
    calls = []

    def digest(value):
        if isinstance(value, dict) and "unhashably_deep" in value:
            calls.append(value)
            raise RecursionError("fixture serialization stack")
        return real_digest(value)

    save = approval._save

    def change(directory, current):
        save(directory, current)
        if current["decisions"]:
            Path("watcher_policies.json").write_text('{"unhashably_deep":{}}')

    with monkeypatch.context() as patch:
        patch.setattr(approval, "digest", digest)
        patch.setattr(approval, "_save", change)
        assert rig.process(request) == "POLICY_UNAVAILABLE"
    assert calls and not rig.calls
    assert records()[0]["launch"]["outcome"] == "approved"
    assert state()["limits"]["global"]["approved_at_draw"] is None
    rig.policy()
    assert rig.process(request) == "COMPLETED"


@pytest.mark.parametrize("boundary", ["initial", "marker", "tracked", "approved", "notice"])
def test_policy_unavailable_restart_after_store_write(rig, monkeypatch, caplog, boundary):
    from agents import watcher_trigger_approval as approval

    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    request = rig.write(rig.policy(), evidence=grade, provenance="accepted")
    original = request.read_bytes()
    save = approval.write_json_atomic
    launch = approval._launch
    policy = Path("watcher_policies.json")
    good = policy.read_bytes()

    def unavailable(*args, **kwargs):
        policy.unlink()
        try:
            return launch(*args, **kwargs)
        finally:
            policy.write_bytes(good)

    def kill_after_write(path, data):
        save(path, data)
        phase = ("marker" if path.name == "state.initialized" else
                 "notice" if data["notices"] else "approved" if data["decisions"] else
                 "tracked" if data["limits"] else "initial")
        if phase == boundary:
            os.kill(os.getpid(), signal.SIGKILL)

    with monkeypatch.context() as patch:
        patch.setattr(approval, "write_json_atomic", kill_after_write)
        patch.setattr(approval, "_launch", unavailable)
        pid = os.fork()
        if pid == 0:
            try:
                rig.scan()
            finally:
                os._exit(2)
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == -signal.SIGKILL
    policy.write_bytes(good)
    assert not rig.calls
    assert request.read_bytes() == original
    with monkeypatch.context() as patch:
        patch.setattr(approval, "_launch", unavailable)
        assert rig.scan() == 0
    decision, = records()
    assert decision["launch"]["outcome"] == "approved"
    assert state()["limits"]["global"]["approved_at_draw"] is None
    assert [row["code"] for row in state()["notices"]] == ["POLICY_UNAVAILABLE"]
    assert caplog.text.count("Trigger approval owner notice") == (boundary != "notice")
    assert rig.scan() == 1
    assert records()[0]["approval_id"] == decision["approval_id"]
    assert records()[0]["launch"]["outcome"] == "completed"
    assert rig.calls == ["steps_3_5_6"] and request.read_bytes() == original


@pytest.fixture
def chapter_policy_paths(rig, tmp_path, monkeypatch):
    import chapter_13_orchestrator as orchestrator
    import chapter_13_triggers as triggers

    monkeypatch.setattr(orchestrator, "__file__", str(tmp_path / "chapter_13_orchestrator.py"))
    monkeypatch.setattr(triggers, "__file__", str(tmp_path / "chapter_13_triggers.py"))
    rig.policy("person", fixture_origin="program")
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    rig.policy("watcher", fixture_origin="caller")
    return tmp_path / "watcher_policies.json"


@pytest.mark.parametrize("consumer", ["orchestrator", "acceptance", "manager"])
def test_orchestrator_omitted_policy_wiring(chapter_policy_paths, consumer):
    from chapter_13_orchestrator import Chapter13Orchestrator

    cycle = Chapter13Orchestrator(use_llm=False)
    component = {"orchestrator": cycle, "acceptance": cycle.acceptance_engine,
                 "manager": cycle.trigger_manager}[consumer]
    assert Path(component.policies_path) == chapter_policy_paths
    assert component.policies["fixture_origin"] == "program"


def test_manager_omitted_policy_uses_program(chapter_policy_paths):
    manager = Chapter13TriggerManager()
    assert Path(manager.policies_path) == chapter_policy_paths
    assert manager.policies["fixture_origin"] == "program"


@pytest.mark.parametrize("program", ["chapter_13_triggers", "chapter_13_orchestrator"])
def test_chapter_cli_omitted_policy(chapter_policy_paths, monkeypatch, program):
    from importlib import import_module

    module = import_module(program)
    Path("pending_approval.json").write_text(
        '{"request_id":"fixture","status":"pending","action_required":"learning_loop"}')
    argv = [str(Path(module.__file__)), "--reject"]
    if program == "chapter_13_orchestrator":
        argv.append("--no-llm")
    monkeypatch.setattr(sys, "argv", argv)
    assert module.main() == 0
    assert json.loads(Path("pending_approval.json").read_text())["status"] == "rejected"


@pytest.mark.parametrize("command", ["approve", "reject"])
def test_manual_commands_reread_configured_policy(chapter_policy_paths, monkeypatch, command):
    manager = Chapter13TriggerManager(policies_path=chapter_policy_paths)
    Path("pending_approval.json").write_text(
        '{"request_id":"fixture","status":"pending","action_required":"learning_loop"}')
    steps = []
    monkeypatch.setattr(manager, "execute_learning_loop", lambda selected: steps.extend(selected) or True)
    result = getattr(manager, f"{command}_request")()
    expected = "completed" if command == "approve" else "rejected"
    assert result is (True if command == "approve" else None)
    assert json.loads(Path("pending_approval.json").read_text())["status"] == expected
    assert steps == ([3, 5, 6] if command == "approve" else [])


def test_outer_recursion_error_releases_claim(rig, monkeypatch, caplog):
    from agents import watcher_trigger_approval as approval

    request = rig.write(rig.policy(), evidence=evidence(), provenance="accepted")

    def too_deep(root, request):
        raise RecursionError("fixture traversal exhausted")

    with monkeypatch.context() as patch:
        patch.setattr(approval, "_verified_snapshot", too_deep)
        assert rig.process(request) == "APPROVAL_UNAVAILABLE"
    assert not rig.calls
    assert "fixture traversal exhausted" in caplog.text
    authority(monkeypatch, snapshot(evidence()))
    assert rig.process(request) == "COMPLETED"


def test_policy_unavailable_after_intent_restores_previous_cooldown(rig, monkeypatch):
    from agents import watcher_trigger_approval as approval

    first = evidence()
    go(rig, monkeypatch, [first])
    grades = [first, *(evidence(i) for i in range(2, 5))]
    authority(monkeypatch, snapshot(*grades))
    request = rig.write(rig.policy(), evidence=grades[-1], provenance="accepted")
    save = approval._save

    def remove_at_intent(directory, current):
        save(directory, current)
        if any(row["launch"]["outcome"] == "intent" for row in current["decisions"].values()):
            Path("watcher_policies.json").unlink()

    with monkeypatch.context() as patch:
        patch.setattr(approval, "_save", remove_at_intent)
        assert rig.process(request) == "POLICY_UNAVAILABLE"
    assert state()["limits"]["global"]["approved_at_draw"] == 1
    assert state()["limits"]["global"]["streak"] == 1
    assert len(rig.calls) == 1
    deferred, = [row for row in records() if Path(row["request_path"]).name == request.name]
    assert deferred["launch"]["outcome"] == "approved"
    rig.policy()
    assert rig.process(request) == "COMPLETED"
    assert state()["limits"]["global"]["approved_at_draw"] == 4


def test_policy_restored_on_very_next_scan(rig, monkeypatch):
    from agents import watcher_trigger_approval as approval

    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    request = rig.write(rig.policy(), evidence=grade, provenance="accepted")
    original = request.read_bytes()
    policy = Path("watcher_policies.json")
    good = policy.read_bytes()
    save = approval._save

    def truncate(directory, current):
        save(directory, current)
        if current["decisions"] and not current["notices"]:
            policy.write_text('{"trigger_approver":')

    with monkeypatch.context() as patch:
        patch.setattr(approval, "_save", truncate)
        assert rig.scan() == 0
    approved, = records()
    assert approved["launch"]["outcome"] == "approved"
    assert not rig.calls and request.read_bytes() == original
    policy.write_bytes(good)
    assert rig.scan() == 1
    completed, = records()
    assert completed["approval_id"] == approved["approval_id"]
    assert completed["launch"]["outcome"] == "completed"
    assert request.read_bytes() == original


@pytest.mark.parametrize("boundary", ["intent", "completed"])
def test_handoff_restart_after_launch_write(rig, monkeypatch, boundary):
    from agents import watcher_trigger_approval as approval

    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    request = rig.write(rig.policy(), evidence=grade, provenance="accepted")
    save = approval.write_json_atomic

    def kill_after_write(path, data):
        save(path, data)
        if any(row["launch"]["outcome"] == boundary for row in data.get("decisions", {}).values()):
            os.kill(os.getpid(), signal.SIGKILL)

    with monkeypatch.context() as patch:
        patch.setattr(approval, "write_json_atomic", kill_after_write)
        pid = os.fork()
        if pid == 0:
            try:
                rig.scan()
            finally:
                os._exit(2)
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == -signal.SIGKILL
    assert records()[0]["launch"]["outcome"] == boundary
    assert rig.process(request) == "ALREADY_DECIDED"
    assert records()[0]["launch"]["outcome"] == ("attention" if boundary == "intent" else "completed")
    assert state()["limits"]["global"]["approved_at_draw"] == 1
    assert not rig.calls


def _kept_approval(rig, monkeypatch):
    from agents import watcher_trigger_approval as approval

    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    request = rig.write(rig.policy(), evidence=grade, provenance="accepted")
    policy = Path("watcher_policies.json")
    original = policy.read_bytes()
    save = approval._save

    def truncate(directory, current):
        save(directory, current)
        if any(row.get("launch", {}).get("outcome") == "approved"
               for row in current["decisions"].values()):
            policy.write_text("{")

    with monkeypatch.context() as patch:
        patch.setattr(approval, "_save", truncate)
        assert rig.scan() == 0
    policy.write_bytes(original)
    assert records()[0]["launch"]["outcome"] == "approved"
    return request


@pytest.mark.parametrize("change", ["person", "unknown", "empty", "limits", "test", "watcher"])
def test_retry_readable_policy_change_closes_approval(rig, monkeypatch, caplog, change):
    _kept_approval(rig, monkeypatch)
    policy = Path("watcher_policies.json")
    original = policy.read_bytes()
    changed = json.loads(original)
    if change in ("person", "unknown"):
        changed["trigger_approver"]["retrain"] = change
    elif change == "empty":
        changed = {}
    elif change == "limits":
        changed["trigger_approval_limits"]["max_streak"] = 0
    elif change == "test":
        changed["test_mode"] = True
    else:
        changed["trigger_approval_limits"]["cooldown_graded_draws"] += 1
    policy.write_text(json.dumps(changed))
    approval_id = records()[0]["approval_id"]
    rig.scan()
    policy.write_bytes(original)
    for _ in range(40):
        assert rig.scan() == 0
    assert rig.calls == []
    assert records()[0]["launch"]["outcome"] == "prevented"
    assert records()[0]["launch"]["reason"] == "POLICY_CHANGED"
    assert state()["limits"]["global"]["approved_at_draw"] is None
    assert [n["code"] for n in state()["notices"] if n.get("approval_id") == approval_id] == [
        "POLICY_UNAVAILABLE", "POLICY_CHANGED"]
    assert sum("owner notice" in line and "POLICY_CHANGED" in line
               for line in caplog.text.splitlines()) == 1


@pytest.mark.parametrize(("change", "reason"), [
    ("newer", "MISMATCH_CYCLE_ID"),
    ("cap", "CAP_REACHED"),
    ("request-missing", "REQUEST_MISSING"),
    ("request-changed", "REQUEST_CHANGED"),
    ("receipt-missing", "UNBOUND_REQUEST"),
    ("receipt-changed", "REQUEST_CHANGED"),
    ("receipt-invalid", "REQUEST_RECEIPT_INVALID"),
    ("cooldown", "COOLDOWN"),
    ("duplicate", "CYCLE_ALREADY_APPROVED"),
])
def test_retry_terminal_revalidation_closes_approval(rig, monkeypatch, change, reason):
    from agents import watcher_trigger_approval as approval

    request = _kept_approval(rig, monkeypatch)
    directory = request.parent.parent
    current = approval._state(directory)
    row, = current["decisions"].values()
    approval_id = row["approval_id"]
    receipt = request.with_suffix(".receipt")
    if change == "newer":
        authority(monkeypatch, snapshot(evidence(), evidence(2)))
    elif change == "cap":
        charges = [dict(id=str(i), kind="refused_retrain", cycle_id=str(i), draw_id=draw_id(1))
                   for i in range(3)]
        authority(monkeypatch, snapshot(evidence(), charges=charges))
    elif change == "request-missing":
        request.unlink()
    elif change == "request-changed":
        request.write_text("{}")
    elif change == "receipt-missing":
        receipt.unlink()
    elif change == "receipt-changed":
        receipt.write_text("{}")
    elif change == "receipt-invalid":
        receipt.write_text("{")
    elif change == "cooldown":
        current["limits"]["global"]["approved_at_draw"] = 1
        approval._save(directory, current)
    else:
        current["decisions"]["another"] = dict(row, approval_id="another",
                                                launch={"outcome": "completed"})
        approval._save(directory, current)
    rig.scan()
    closed, = [r for r in records() if r["approval_id"] == approval_id]
    assert closed["launch"]["outcome"] == "prevented"
    assert closed["launch"]["reason"] == reason
    assert [n["code"] for n in state()["notices"] if n.get("approval_id") == approval_id] == [
        "POLICY_UNAVAILABLE", reason]
    # [Beta R1 Q1] the limit and the closed approval are two rows of one code: one text, the limit's
    assert ["3 retrains in a row" in text for text in rig.texts] == ([True] if change == "cap" else [])
    assert state()["limits"]["global"]["approved_at_draw"] == (1 if change == "cooldown" else None)
    assert rig.scan() == 0
    assert rig.calls == []


@pytest.mark.parametrize("wait", ["halt", "busy", "receipt-io", "policy-io"])
def test_retry_temporary_checks_wait_before_handoff(rig, monkeypatch, wait):
    from agents import watcher_trigger_approval as approval

    request = _kept_approval(rig, monkeypatch)
    halt = Path("custom.halt")
    policy = Path("watcher_policies.json")
    original = policy.read_bytes()
    read = approval.read_object

    def read_with_error(path):
        if Path(path).suffix == ".receipt":
            raise OSError(errno.EIO, "fixture read")
        return read(path)

    with monkeypatch.context() as patch:
        patch.setattr(approval, "_launch", lambda *a, **kw: pytest.fail("retry reached handoff"))
        if wait == "halt":
            halt.touch()
        elif wait == "busy":
            patch.setattr(rig.watcher, "_pipeline_running", True, raising=False)
        elif wait == "receipt-io":
            patch.setattr(approval, "read_object", read_with_error)
        else:
            policy.write_text("{")
        rig.scan()
    halt.unlink(missing_ok=True)
    policy.write_bytes(original)
    assert records()[0]["launch"]["outcome"] == "approved"
    assert rig.scan() == 1
    assert rig.calls == ["steps_3_5_6"]


@pytest.mark.parametrize("boundary", ["before", "after", "three-watchers"])
@pytest.mark.parametrize("kind", ["policy", "request"])
def test_retry_end_row_and_notice_survive_restart(rig, monkeypatch, boundary, kind):
    from agents import watcher_trigger_approval as approval

    request = _kept_approval(rig, monkeypatch)
    policy = Path("watcher_policies.json")
    original = policy.read_bytes()
    if kind == "policy":
        rig.policy("person")
        reason = "POLICY_CHANGED"
    else:
        request.unlink()
        reason = "REQUEST_MISSING"
    approval_id = records()[0]["approval_id"]
    starts = Path("fixture.starts")
    save = approval.write_json_atomic

    def launch(*args, **kwargs):
        with starts.open("a") as counts:
            counts.write("start\n")
        return True

    def kill_at_end(path, data):
        if not any(row.get("launch", {}).get("reason") == reason
                   for row in data.get("decisions", {}).values()):
            return save(path, data)
        if boundary == "after":
            save(path, data)
        os.kill(os.getpid(), signal.SIGKILL)

    monkeypatch.setattr(dispatch, "dispatch_learning_loop", launch)
    with monkeypatch.context() as patch:
        if boundary != "three-watchers":
            patch.setattr(approval, "write_json_atomic", kill_at_end)
        gate_read, gate_write = os.pipe()
        children = []
        for _ in range(3 if boundary == "three-watchers" else 1):
            pid = os.fork()
            if pid == 0:
                try:
                    os.close(gate_write)
                    os.read(gate_read, 1)
                    rig.scan()
                except BaseException:
                    os._exit(2)
                os._exit(0)
            children.append(pid)
        os.close(gate_read)
        os.close(gate_write)
        exits = [os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) for pid in children]
    assert exits == ([0, 0, 0] if boundary == "three-watchers" else [-signal.SIGKILL])
    notices = [n for n in state()["notices"] if n.get("approval_id") == approval_id
               and n["code"] == reason]
    if boundary == "before":
        assert records()[0]["launch"]["outcome"] == "approved"
        assert not notices
    else:
        assert records()[0]["launch"]["outcome"] == "prevented"
        assert len(notices) == 1
    rig.scan()
    policy.write_bytes(original)
    for _ in range(40):
        assert rig.scan() == 0
    assert not starts.exists()
    assert records()[0]["launch"]["reason"] == reason
    assert sum(n.get("approval_id") == approval_id and n["code"] == reason
               for n in state()["notices"]) == 1


def test_retry_policy_unavailable_notice_is_per_request(rig, monkeypatch):
    from agents import watcher_trigger_approval as approval

    first = _kept_approval(rig, monkeypatch)
    authority(monkeypatch, snapshot(evidence(), evidence(2)))
    rig.scan()
    second = rig.write(rig.policy(), evidence=evidence(2), provenance="accepted")
    save = approval._save

    def truncate(directory, current):
        save(directory, current)
        if any(row.get("launch", {}).get("outcome") == "approved"
               for row in current["decisions"].values()):
            Path("watcher_policies.json").write_text("{")

    with monkeypatch.context() as patch:
        patch.setattr(approval, "_save", truncate)
        assert rig.scan() == 0
    ids = {r["approval_id"] for r in records() if Path(r["request_path"]) in (first, second)}
    assert len(ids) == 2
    assert {n["approval_id"] for n in state()["notices"] if n["code"] == "POLICY_UNAVAILABLE"} == ids


def test_retry_deferral_stops_scan_before_second_request(rig, monkeypatch):
    from agents import watcher_trigger_approval as approval

    first = _kept_approval(rig, monkeypatch)
    second = rig.write(rig.policy(), evidence=evidence(), provenance="accepted")
    touch = first.stat().st_mtime_ns
    os.utime(second, ns=(touch + 1, touch + 1))
    original = approval.read_object
    reads = []

    def unreadable_at_handoff(path):
        if Path(path).name == "watcher_policies.json":
            reads.append(path)
            if len(reads) > 1:
                raise OSError(errno.EIO, "fixture handoff")
        return original(path)

    monkeypatch.setattr(approval, "read_object", unreadable_at_handoff)
    assert rig.scan() == 0
    assert len(records()) == 1
    assert records()[0]["launch"]["outcome"] == "approved"
    assert rig.calls == []


def test_retry_approved_row_from_earlier_boot_is_reconciled(rig, monkeypatch):
    from agents import watcher_trigger_approval as approval

    request = _kept_approval(rig, monkeypatch)
    monkeypatch.setattr(approval, "boot_id", lambda: "different-fixture-boot")
    assert rig.process(request) == "ALREADY_DECIDED"
    assert records()[0]["launch"]["reason"] == "INTERRUPTED_BEFORE_HANDOFF"
    assert rig.process(request) == "ALREADY_DECIDED"
    assert [row["code"] for row in state()["notices"]] == [
        "POLICY_UNAVAILABLE", "INTERRUPTED_BEFORE_HANDOFF"]
    assert state()["limits"]["global"]["approved_at_draw"] is None
    assert rig.calls == []


def test_retry_handoff_first_read_can_close_without_intent(rig, monkeypatch):
    from agents import watcher_trigger_approval as approval

    request = _kept_approval(rig, monkeypatch)
    read = approval.read_object
    save = approval._save
    writes = []

    def change_once_at_handoff(path):
        document = read(path)
        if Path(path).name == "watcher_policies.json" and "handoff" in writes:
            writes.remove("handoff")
            document["test_mode"] = True
        return document

    def save_phases(directory, current):
        writes.extend(row["launch"]["outcome"] for row in current["decisions"].values())
        save(directory, current)

    launch = approval._launch

    def enter_handoff(*args, **kwargs):
        writes.append("handoff")
        return launch(*args, **kwargs)

    monkeypatch.setattr(approval, "read_object", change_once_at_handoff)
    monkeypatch.setattr(approval, "_launch", enter_handoff)
    monkeypatch.setattr(approval, "_save", save_phases)
    assert rig.process(request) == "REFUSED"
    assert writes == ["prevented"]
    assert records()[0]["launch"]["reason"] == "POLICY_CHANGED"
    assert rig.calls == []


def _person_answer(rig, grade, choice):
    manager = rig.policy("person")
    path = rig.write(manager, evidence=grade, provenance="accepted")
    manager.execute_learning_loop = lambda steps: True
    getattr(manager, f"{choice}_request")()
    rig.policy()
    return path


@pytest.mark.parametrize("kept", [True, False], ids=["kept", "waiting"])
@pytest.mark.parametrize("choice,reason", [
    ("reject", "PERSON_REJECTED_DRAW"), ("approve", "PERSON_RETRAIN_APPROVED"),
])
def test_same_draw_person_answer(rig, monkeypatch, kept, choice, reason):
    grade = evidence()
    if kept:
        path = _kept_approval(rig, monkeypatch)
    else:
        authority(monkeypatch, snapshot(grade))
        path = rig.write(rig.policy(), evidence=grade, provenance="accepted")
    # The cycle and grade can change while the draw stays the same.
    direct = _person_answer(rig, dict(grade, cycle_id="other", grade_id="a" * 64), choice)
    for _ in range(40):
        rig.scan()
    assert rig.calls == []
    assert rig.process(path) == "ALREADY_DECIDED"
    row = records()[0]
    if kept:
        assert row["launch"]["outcome"] == "prevented" and row["launch"]["reason"] == reason
    else:
        assert row["outcome"] == "refused" and row["reason"] == reason
    assert sum(n["code"] == reason for n in state()["notices"]) == 1
    draw = {key: grade[key] for key in ("stream_id", "draw_id")}
    assert json.loads(direct.read_bytes())["draw"] == draw
    assert json.loads(Path("retrain_history.json").read_bytes())["triggers"][0]["draw"] == draw


@pytest.mark.parametrize("store", ["absent", "claim-only", "unreadable", "request"])
def test_person_draw_field_store_boundary(rig, store):
    manager = rig.policy("person")
    root = Path("watcher_trigger_approvals")
    if store == "claim-only":
        root.mkdir()
        (root / "claim.lock").touch()
    elif store == "unreadable":
        root.mkdir()
        (root / "state.json").mkdir()
    elif store == "request":
        (root / "requests").mkdir(parents=True)
        (root / "requests" / "fixture.json").write_text("{}")
    grade = evidence()
    path = rig.write(manager, evidence=grade)
    manager.reject_request()
    request = json.loads(path.read_bytes())
    row = json.loads(Path("retrain_history.json").read_bytes())["triggers"][0]
    if store in ("unreadable", "request"):
        assert request["draw"] == row["draw"] == {"stream_id": "primary", "draw_id": draw_id(1)}
    else:
        assert "draw" not in request and "draw" not in row
    assert root.exists() == (store != "absent")


@pytest.mark.parametrize("case", ["old", "other-stream", "other-session", "current", "other-action",
                                  "other-steps", "bad-json", "bad-shape", "rejected-after-approved"])
def test_person_draw_history_matching(rig, monkeypatch, case):
    path = _kept_approval(rig, monkeypatch)
    created = json.loads(path.read_bytes())["created_at"]
    row = {"request_id": "older-format", "status": "rejected", "action": "learning_loop",
           "steps": [3, 5, 6], "timestamp": created}
    history = Path("retrain_history.json")
    if case == "old":
        row["timestamp"] = "2000-01-01T00:00:00+00:00"
        authority(monkeypatch, snapshot(dict(evidence(), graded_at_utc="2010-01-01T00:00:00Z")))
    if case == "other-stream":
        row["draw"] = {"stream_id": "other", "draw_id": draw_id(1)}
    if case == "other-session":
        row["draw"] = {"stream_id": "primary", "draw_id": "1999-01-01:evening"}
    if case == "other-action":
        row["action"] = "full_pipeline"
    if case == "other-steps":
        row["steps"] = [3]
    rows = [row]
    if case == "rejected-after-approved":
        rows.insert(0, dict(row, status="completed"))
    history.write_text(json.dumps({"triggers": rows}))
    if case in ("bad-json", "bad-shape"):
        history.write_text("{" if case == "bad-json" else "{}")
        before = state()
        for _ in range(2):
            assert rig.scan() == 0
        after = state()
        assert rig.calls == [] and after["decisions"] == before["decisions"]
        assert len(after["notices"]) == len(before["notices"]) + 1
        assert after["notices"][-1]["code"] == "PERSON_ANSWER_UNAVAILABLE"
        history.unlink()
    rig.scan()
    if case in ("current", "rejected-after-approved", "old", "other-stream"):
        assert rig.calls == [] and records()[0]["launch"]["reason"] == "PERSON_REJECTED_DRAW"
    else:
        assert rig.calls == ["steps_3_5_6"]


@pytest.mark.parametrize("boundary", ["after-intent", "first-child", "after-first-look"])
def test_person_rejection_at_start_boundary(rig, monkeypatch, boundary):
    from agents import watcher_trigger_approval as approval

    grade = evidence()
    _kept_approval(rig, monkeypatch)
    save = approval._save
    launched = []
    dispatch_entered = []
    answered = False

    def answer():
        nonlocal answered
        if not answered:
            answered = True
            _person_answer(rig, grade, "reject")

    def save_with_answer(directory, data):
        save(directory, data)
        if boundary == "after-intent" and any(
                r.get("launch", {}).get("outcome") == "intent" for r in data["decisions"].values()):
            answer()

    def launch(agent, scope, *, _approval_hook):
        dispatch_entered.append(scope)
        if boundary == "first-child":
            answer()
        try:
            key = _approval_hook.intent(3, ["fixture"])
        except RuntimeError:
            return False
        if boundary == "after-first-look":
            answer()
        launched.append(scope)
        _approval_hook.launch_failed(key, "fixture stub")
        return False

    monkeypatch.setattr(approval, "_save", save_with_answer)
    monkeypatch.setattr(dispatch, "dispatch_learning_loop", launch)
    rig.scan()
    assert bool(dispatch_entered) == (boundary != "after-intent")
    if boundary == "after-first-look":
        assert launched == ["steps_3_5_6"]
    else:
        assert launched == []
        assert records()[0]["launch"]["reason"] == "PERSON_REJECTED_DRAW"
        assert state()["limits"]["global"]["approved_at_draw"] is None
    assert rig.scan() == 0


@pytest.mark.parametrize("first", ["person", "watcher"])
def test_person_rejection_two_process_orders(rig, monkeypatch, first):
    _kept_approval(rig, monkeypatch)
    ready_read, ready_write = os.pipe()
    answer_read, answer_write = os.pipe()
    starts = Path("fixture.starts")

    def dispatch_child(agent, scope, *, _approval_hook):
        key = None
        try:
            if first == "watcher":
                key = _approval_hook.intent(3, ["fixture"])
            os.write(ready_write, b"1")
            assert os.read(answer_read, 1) == b"1"
            if first == "person":
                key = _approval_hook.intent(3, ["fixture"])
        except RuntimeError:
            return False
        starts.write_text(scope)
        _approval_hook.launch_failed(key, "fixture stub")
        return False

    monkeypatch.setattr(dispatch, "dispatch_learning_loop", dispatch_child)
    watcher = os.fork()
    if watcher == 0:
        os.close(ready_read)
        os.close(answer_write)
        try:
            rig.scan()
        except BaseException:
            os._exit(2)
        os._exit(0)
    person = os.fork()
    if person == 0:
        os.close(ready_write)
        os.close(answer_read)
        try:
            assert os.read(ready_read, 1) == b"1"
            _person_answer(rig, evidence(), "reject")
            os.write(answer_write, b"1")
        except BaseException:
            os._exit(2)
        os._exit(0)
    for fd in (ready_read, ready_write, answer_read, answer_write):
        os.close(fd)
    assert [os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) for pid in (watcher, person)] == [0, 0]
    for _ in range(40):
        assert rig.scan() == 0
    assert starts.exists() == (first == "watcher")
    notices = [row for row in state()["notices"] if row["code"] == "PERSON_REJECTED_DRAW"]
    assert len(notices) == (first == "person")


@pytest.mark.parametrize("phase", ["request", "rejected", "approved", "completed", "history", "closed"])
@pytest.mark.parametrize("boundary", ["before", "after"])
def test_person_answer_survives_durable_cut(rig, monkeypatch, phase, boundary):
    from agents import watcher_loop, watcher_trigger_approval as approval

    _kept_approval(rig, monkeypatch)
    original_policy = Path("watcher_policies.json").read_bytes()
    manager = rig.policy("person")
    raw_write = watcher_loop.write_bytes_atomic
    save = approval._save

    def cut(write, *args):
        if boundary == "after":
            write(*args)
        os.kill(os.getpid(), signal.SIGKILL)

    def atomic(path, raw):
        status = json.loads(raw).get("status")
        target = ("history" if Path(path).name == "retrain_history.json"
                  else "request" if status == "pending" else status)
        if target == phase:
            cut(raw_write, path, raw)
        raw_write(path, raw)

    def close(directory, data):
        if phase == "closed" and any(row.get("launch", {}).get("reason") == "PERSON_REJECTED_DRAW"
                                     for row in data["decisions"].values()):
            cut(save, directory, data)
        save(directory, data)

    pid = os.fork()
    if pid == 0:
        try:
            monkeypatch.setattr(watcher_loop, "write_bytes_atomic", atomic)
            monkeypatch.setattr(approval, "_save", close)
            rig.write(manager, evidence=evidence())
            manager.execute_learning_loop = lambda steps: True
            if phase in ("approved", "completed"):
                manager.approve_request()
            else:
                manager.reject_request()
            Path("watcher_policies.json").write_bytes(original_policy)
            rig.scan()
        except BaseException:
            os._exit(2)
        os._exit(0)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == -signal.SIGKILL
    Path("watcher_policies.json").write_bytes(original_policy)
    slot = Path("pending_approval.json")
    status = json.loads(slot.read_bytes())["status"] if slot.exists() else None
    if status == "pending":
        # No answer was durable yet. Complete the same request before asking WATCHER again.
        rig.policy("person").reject_request()
        rig.policy()
    if status is None:
        _person_answer(rig, evidence(), "reject")
    rig.scan()
    for _ in range(40):
        assert rig.scan() == 0
    assert rig.calls == []
    assert records()[0]["launch"]["outcome"] == "prevented"
    assert sum(row["code"] in ("PERSON_REJECTED_DRAW", "PERSON_RETRAIN_APPROVED")
               for row in state()["notices"]) == 1


def test_person_rejection_three_watchers_restart(rig, monkeypatch):
    _kept_approval(rig, monkeypatch)
    _person_answer(rig, evidence(), "reject")
    starts = Path("fixture.starts")

    def launch(*args, **kwargs):
        starts.touch()
        return True

    monkeypatch.setattr(dispatch, "dispatch_learning_loop", launch)
    gate_read, gate_write = os.pipe()
    children = []
    for _ in range(3):
        pid = os.fork()
        if pid == 0:
            os.close(gate_write)
            try:
                os.read(gate_read, 1)
                rig.scan()
            except BaseException:
                os._exit(2)
            os._exit(0)
        children.append(pid)
    os.close(gate_read)
    os.close(gate_write)
    assert [os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) for pid in children] == [0, 0, 0]
    for _ in range(40):
        assert rig.scan() == 0
    assert not starts.exists()
    assert records()[0]["launch"]["reason"] == "PERSON_REJECTED_DRAW"
    assert sum(n["code"] == "PERSON_REJECTED_DRAW" for n in state()["notices"]) == 1


@pytest.mark.parametrize("choice,status", [("approve", "completed"), ("reject", "rejected")])
def test_never_watcher_person_files_match_item25(rig, monkeypatch, choice, status):
    from datetime import datetime
    import chapter_13_triggers as trigger

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2030, 1, 2, 3, 4, 5, tzinfo=tz)

    monkeypatch.setattr(trigger, "datetime", Clock)
    stamp = "2030-01-02T03:04:05+00:00"
    manager = rig.policy("person")
    path = rig.write(manager, evidence=evidence())
    # Item 25's field order and indent, including the absence of a final newline.
    pending = {
        "request_id": "ch13_20300102_030405", "created_at": stamp, "status": "pending",
        "evaluation": {
            "should_trigger": True, "trigger_type": "hit_rate_collapse", "action": "learning_loop",
            "confidence": 1.0, "reasoning": "fixture", "metrics": {},
            "requires_approval": True, "cooldown_remaining": 0,
        },
        "diagnostics_file": "post_draw_diagnostics.json", "action_required": "learning_loop",
        "steps_to_run": [3, 5, 6],
        "approval_instructions": (
            "\nCHAPTER 13 RETRAIN REQUEST\n==========================\n\n"
            "Trigger: hit_rate_collapse\nConfidence: 1.00\nReason: fixture\n\n"
            "Proposed Action: Run Step 3 (Full Scoring), Step 5 (Anti-Overfit Training), "
            "Step 6 (Prediction Generator)\n\nTo APPROVE and execute:\n"
            "    python3 chapter_13_triggers.py --approve\n\nTo REJECT:\n"
            "    python3 chapter_13_triggers.py --reject\n\nTo view full diagnostics:\n"
            "    cat post_draw_diagnostics.json\n"
        ),
    }

    def expected(record):
        return json.dumps(record, indent=2).encode("ascii")

    assert path.read_bytes() == expected(pending)
    assert manager.get_status()["pending_approval"] is True
    assert path.read_bytes() == expected(pending)
    manager.execute_learning_loop = lambda steps: steps == [3, 5, 6]
    getattr(manager, f"{choice}_request")()
    pending["status"] = status
    if choice == "approve":
        pending.update(approved_at=stamp, completed_at=stamp)
    else:
        pending.update(rejected_at=stamp, rejection_reason="Manually rejected")
    history = {"triggers": [{
        "request_id": pending["request_id"], "timestamp": stamp,
        "trigger_type": "hit_rate_collapse", "action": "learning_loop",
        "status": status, "steps": [3, 5, 6],
    }], "last_updated": stamp}
    assert manager.get_status()["last_trigger"] == history["triggers"][0]
    assert path.read_bytes() == expected(pending)
    assert Path("retrain_history.json").read_bytes() == expected(history)
    assert not Path("watcher_trigger_approvals").exists()


@pytest.mark.parametrize("row", ["pending", "approved"])
def test_person_draw_when_only_a_watcher_row_remains(rig, monkeypatch, row):
    from agents import watcher_trigger_approval as approval
    if row == "approved":
        request = _kept_approval(rig, monkeypatch)
    else:
        authority(monkeypatch, snapshot(evidence()))
        request = rig.write(rig.policy(), evidence=evidence(), provenance="accepted")
        rig.watcher._pipeline_running = True
        rig.scan()
        assert records()[0]["outcome"] == "pending"
    request.unlink()
    assert approval.holds_request_or_approval(Path.cwd())
    path = _person_answer(rig, evidence(), "reject")
    assert json.loads(path.read_bytes())["draw"] == {"stream_id": "primary", "draw_id": draw_id(1)}


def test_person_orchestrator_propagates_sealed_draw_existing_store(rig, monkeypatch):
    from chapter_13_acceptance import ValidationResult

    rig.write(rig.policy(), evidence=evidence(), provenance="accepted")
    cycle = orch(rig, monkeypatch, result=ValidationResult.ACCEPT, action="retrain", setting="person")
    assert cycle.run_cycle()["outcome"] == "pending_approval"
    slot = Path("pending_approval.json")
    assert json.loads(slot.read_bytes())["draw"] == {
        "stream_id": hashlib.sha256(json.dumps([str(Path(name).resolve()) for name in ("p", "l", "g")] + ["a"], separators=(",", ":")).encode()).hexdigest(),
        "draw_id": draw_id(1),
    }


def test_person_unreadable_at_child_retries(rig, monkeypatch):
    _kept_approval(rig, monkeypatch)
    history = Path("retrain_history.json")
    seen = []

    def unavailable(agent, scope, *, _approval_hook):
        history.write_text("{")
        try:
            _approval_hook.intent(3, ["fixture"])
        except RuntimeError:
            return False
        seen.append(scope)
        return True

    with monkeypatch.context() as patch:
        patch.setattr(dispatch, "dispatch_learning_loop", unavailable)
        assert rig.scan() == 0
    assert seen == []
    assert records()[0]["launch"]["outcome"] == "approved"
    assert state()["limits"]["global"]["approved_at_draw"] is None
    history.unlink()
    assert rig.scan() == 1 and rig.calls == ["steps_3_5_6"]


def test_person_rejection_durable_during_final_look(rig, monkeypatch):
    from agents import watcher_trigger_approval as approval

    _kept_approval(rig, monkeypatch)
    original = approval._person_record
    launches = []

    def reject_after_history_read(path):
        record = original(path)
        if path.name == "retrain_history.json":
            manager = rig.policy("person")
            rig.write(manager, evidence=evidence())
            # Pause Chapter 13 after the answer reaches the slot and before the archive.
            manager._record_trigger = lambda request: None
            manager.reject_request()
            rig.policy()
        return record

    def dispatch_child(agent, scope, *, _approval_hook):
        with monkeypatch.context() as patch:
            patch.setattr(approval, "_person_record", reject_after_history_read)
            try:
                key = _approval_hook.intent(3, ["fixture"])
            except RuntimeError:
                return False
        launches.append(scope)
        _approval_hook.launch_failed(key, "fixture stub")
        return False

    monkeypatch.setattr(dispatch, "dispatch_learning_loop", dispatch_child)
    rig.scan()
    assert launches == []
    assert records()[0]["launch"]["reason"] == "PERSON_REJECTED_DRAW"


@pytest.mark.parametrize("kept", [False, True], ids=["waiting", "kept"])
@pytest.mark.parametrize("switch_before,bound,success", [
    (False, True, True), (True, True, True), (True, True, False), (False, False, True),
])
def test_cli_archive_prevents_repeat(rig, monkeypatch, kept, switch_before, bound, success):
    from agents import watcher_agent

    grade = dict(evidence(), graded_at_utc="2000-01-01T00:00:00Z")
    if not bound:
        manager = rig.policy("person")
        slot = rig.write(manager)
    if kept:
        # Keep an approval first, then install the already-created legacy slot.
        if not bound:
            raw = slot.read_bytes()
            slot.unlink()
        _kept_approval(rig, monkeypatch)
        if not bound:
            slot.write_bytes(raw)
    else:
        rig.write(rig.policy(), evidence=grade, provenance="accepted")
    authority(monkeypatch, snapshot(grade))
    if bound:
        slot = rig.write(rig.policy("person"), evidence=grade)
    else:
        rig.policy("person")
        assert "draw" not in json.loads(slot.read_bytes())
    if switch_before:
        rig.policy()
        if kept:
            assert rig.scan() == 0 and not rig.calls

    agent = watcher_agent.WatcherAgent.__new__(watcher_agent.WatcherAgent)
    manual_runs = []

    def run(start, end):
        manual_runs.append((start, end))
        return {"success": success}

    agent.run_pipeline = run
    monkeypatch.setattr(watcher_agent, "WatcherAgent", lambda config: agent)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--no-llm", "--approve"])
    if success:
        watcher_agent.main()
    else:
        with pytest.raises(SystemExit) as exit_status:
            watcher_agent.main()
        assert exit_status.value.code != 0
    assert manual_runs == [(3, 6)] and not slot.exists()
    archived, = Path("watcher_requests/archive").glob("*.json")
    assert json.loads(archived.read_bytes())["status"] == (
        "completed_by_cli" if success else "failed_by_cli")
    assert not Path("retrain_history.json").exists()
    rig.policy()
    for _ in range(3):
        rig.scan()
    assert not rig.calls
    row, = records()
    assert (row.get("launch", {}).get("reason") or row["reason"]) == "PERSON_RETRAIN_APPROVED"


@pytest.mark.parametrize("case", [
    "first-switch", "real-cycle", "null-then-newer", "ingested", "next-draw", "hundred",
    "exact-older", "different-cycle", "cut", "naive", "other-draw", "other-action",
])
def test_person_answer_uses_grade_time_and_recovers(rig, monkeypatch, caplog, case):
    from chapter_13_acceptance import ValidationResult

    history = Path("retrain_history.json")
    grade = dict(evidence(), graded_at_utc="2000-01-01T00:00:00Z")
    if case == "real-cycle":
        cycle = orch(rig, monkeypatch, ValidationResult.ACCEPT, "RETRAIN", setting="person")
        assert cycle.run_cycle()["outcome"] == "pending_approval"
        cycle.trigger_manager.reject_request()
        assert "draw" not in json.loads(Path("pending_approval.json").read_bytes())
        cycle = orch(rig, monkeypatch, ValidationResult.ACCEPT, "RETRAIN")
        from agents import watcher_trigger_approval as approval
        bound = approval.read_authority(Path.cwd())["current"]
        authority(monkeypatch, snapshot(dict(bound, graded_at_utc=grade["graded_at_utc"])))
        assert cycle.run_cycle()["outcome"] == "pending_approval"
    elif case in ("first-switch", "null-then-newer", "ingested"):
        if case == "null-then-newer":
            rig.write(rig.policy(), evidence=grade, provenance="accepted")
        manager = rig.policy("person")
        slot = rig.write(manager)
        manager.reject_request()
        stored = json.loads(slot.read_bytes())
        if case == "null-then-newer":
            assert stored["draw"] is None
        else:
            assert "draw" not in stored
        if case == "ingested":
            grade["ingested_at"] = grade.pop("graded_at_utc")
        authority(monkeypatch, snapshot(grade))
        rig.write(rig.policy(), evidence=grade, provenance="accepted")
    elif case == "different-cycle":
        from agents import watcher_trigger_approval as approval

        # Isolate draw deduplication from cooldown.
        monkeypatch.setattr(approval, "_limits", lambda policies: (9, 0))
        authority(monkeypatch, snapshot(grade))
        manager = rig.policy()
        rig.write(manager, evidence=grade, provenance="accepted")
        assert rig.scan() == 1 and len(rig.calls) == 1
        again = dict(grade, cycle_id="another-cycle")
        authority(monkeypatch, snapshot(again))
        rig.write(manager, evidence=again, provenance="accepted")
        assert rig.scan() == 1 and len(rig.calls) == 1
        assert "CYCLE_ALREADY_APPROVED" in reasons()
        return
    else:
        stamp = "2010-01-01T00:00:00+00:00"
        answer = {"action": "learning_loop", "status": "rejected", "steps": [3, 5, 6],
                  "timestamp": stamp}
        if case in ("next-draw", "hundred"):
            grade.update(graded_at_utc="2020-01-01T00:00:00Z", ingested_at="2000-01-01T00:00:00Z")
        if case in ("exact-older", "other-draw"):
            answer["draw"] = {"stream_id": grade["stream_id"], "draw_id": grade["draw_id"]}
        if case in ("other-draw", "other-action", "naive"):
            answer["timestamp"] = "2010-01-01T00:00:00"
        if case == "other-draw":
            answer["draw"]["draw_id"] = draw_id(2)
        if case == "other-action":
            answer["action"] = "full_pipeline"
        authority(monkeypatch, snapshot(grade))
        rig.write(rig.policy(), evidence=grade, provenance="accepted")
        history.write_text("{" if case == "cut" else json.dumps(
            {"triggers": [answer] * (100 if case == "hundred" else 1)}))

    for _ in range(3):
        rig.scan()
    if case in ("cut", "naive"):
        assert not rig.calls
        notices = [n for n in state()["notices"] if n["code"] == "PERSON_ANSWER_UNAVAILABLE"]
        assert len(notices) == 1 and Path(notices[0]["path"]).name == history.name
        assert "repair" in notices[0]["action"].lower()
        assert sum("PERSON_ANSWER_UNAVAILABLE" in r.message for r in caplog.records) == 1
        history.write_text('{"triggers": []}')
        assert rig.scan() == 1 and len(rig.calls) == 1
    elif case in ("other-draw", "other-action"):
        assert len(rig.calls) == 1
    else:
        assert not rig.calls and "PERSON_REJECTED_DRAW" in reasons()


def test_rejection_without_a_draw_does_not_stop_a_later_draw(rig, monkeypatch):
    grade = dict(evidence(), graded_at_utc="2020-01-01T00:00:00Z")
    authority(monkeypatch, snapshot(grade))
    rig.write(rig.policy(), evidence=grade, provenance="accepted")
    Path("retrain_history.json").write_text(json.dumps({"triggers": [
        {"action": "learning_loop", "steps": [3, 5, 6], "status": "rejected",
         "timestamp": "1998-12-31T00:00:00Z"}]}))
    rig.scan()
    assert len(rig.calls) == 1


@pytest.mark.parametrize("prior_draw", ["unknown", "changed-stream", "same-stream"])
def test_rejection_survives_regraded_draw(rig, monkeypatch, prior_draw):
    grade = dict(evidence(), graded_at_utc="2020-01-01T00:00:00Z")
    authority(monkeypatch, snapshot(grade))
    rig.write(rig.policy(), evidence=grade, provenance="accepted")
    previous = {"action": "learning_loop", "steps": [3, 5, 6], "status": "rejected",
                "timestamp": "2010-01-01T00:00:00Z"}
    if prior_draw != "unknown":
        previous["draw"] = {"draw_id": grade["draw_id"],
                            "stream_id": "old-stream" if prior_draw == "changed-stream" else grade["stream_id"]}
    Path("retrain_history.json").write_text(json.dumps({"triggers": [previous]}))
    rig.scan()
    assert not rig.calls
    assert "PERSON_REJECTED_DRAW" in reasons()


def test_damaged_person_slot_noticed_once(rig, monkeypatch):
    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    rig.write(rig.policy(), evidence=grade, provenance="accepted")
    Path("pending_approval.json").write_text("{")
    rig.scan()
    rig.scan()
    assert not rig.calls
    notices = [n for n in state()["notices"] if n["code"] == "PERSON_ANSWER_UNAVAILABLE"]
    assert len(notices) == 1
    assert Path(notices[0]["path"]).name == "pending_approval.json"


@pytest.mark.parametrize("damage", [None, "after-request", "draw", "arm", "path"])
def test_grade_handover_reads_counted_grader_line(rig, monkeypatch, damage):
    from agents import watcher_trigger_approval as approval
    import pool_contract as pc

    root = Path.cwd()
    target = {"date": "1999-01-01", "session": "midday"}
    stamp = "2020-01-01T00:00:00Z"
    version = "synthetic-graded-version"
    dataset_sha = "f" * 64
    seal = {"record_sha256": "a" * 64, "target": target, "arm_id": "primary"}
    seal_bytes = json.dumps(seal).encode()
    seal_sha = hashlib.sha256(seal_bytes).hexdigest()
    Path("fixture-seals.jsonl").write_bytes(seal_bytes + b"\n")
    pc.receipts_path("fixture-seals.jsonl").write_text(json.dumps({
        "schema": pc.SCHEMA_SEAL_RECEIPT, "ledger_line": 1,
        "line_sha256": seal_sha, "durable_utc": "2019-01-01T00:00:00Z"}) + "\n")
    grade = dict(schema=pc.SCHEMA_GRADE, state="GRADED_MISS", arm_id="primary",
                 record_sha256=seal["record_sha256"], ledger_line=1, membership_hit=False,
                 line_sha256=seal_sha, grade_key=["line", 1, seal_sha, dataset_sha],
                 first_for_key=True, seal_durable_utc="2019-01-01T00:00:00Z",
                 target=target, grading_version_id=version, grading_dataset_sha256=dataset_sha,
                 graded_at_utc=stamp)
    source = dict(counted_due_new=True, due_grade=grade.copy(), due_target=target,
                  dataset_pointer="fixture-pointer.json", sealed_ledger="fixture-seals.jsonl",
                  pool_grades="fixture-grades.jsonl", primary_arm="primary",
                  grading_version_id=version, grading_dataset_sha256=dataset_sha)
    binding = approval.grade_reference("fixture-cycle", source)
    if damage == "after-request":
        grade["graded_at_utc"] = "2099-01-01T00:00:00Z"
    elif damage == "draw":
        grade["target"] = dict(target, session="evening")
    elif damage == "arm":
        grade["arm_id"] = "other"
    elif damage == "path":
        binding["pool_grades"] = "other-grades.jsonl"
    Path("fixture-grades.jsonl").write_text(json.dumps(grade) + "\n")
    (root / "fixture-pointer.json").touch()
    monkeypatch.setattr(approval, "_grading_dataset", lambda pointer: (version, dataset_sha, tuple(target.values())),
                        raising=False)
    path = rig.write(rig.policy(), evidence=binding, provenance="accepted")
    result = rig.process(path)
    if damage is None:
        assert result == "COMPLETED"
        assert records()[0]["authoritative_evidence"]["graded_at_utc"] == stamp
    else:
        assert result != "COMPLETED"
        assert not rig.calls


@pytest.mark.parametrize("case", ["archive-damaged", "slot-moved-to-archive"])
def test_person_archive_is_checked_after_slot(rig, monkeypatch, case):
    from agents import watcher_trigger_approval as approval

    grade = evidence()
    authority(monkeypatch, snapshot(grade))
    manager = rig.policy()
    rig.write(manager, evidence=grade, provenance="accepted")
    archive = Path("watcher_requests/archive")
    archive.mkdir(parents=True, exist_ok=True)
    archived = archive / "pending_approval_completed_fixture.json"
    if case == "archive-damaged":
        archived.write_text("{")
    else:
        read_record = approval._person_record
        written = False

        def move_during_slot_read(path):
            nonlocal written
            result = read_record(path)
            if Path(path).name == approval.APPROVAL_REQUEST_FILE and not written:
                # The live slot was absent when _reason read it. Move the answer
                # only when _person_prevention reads the slot after history.
                if Path("retrain_history.json").exists():
                    archived.write_text(json.dumps({
                        "action_required": "learning_loop", "steps_to_run": [3, 5, 6],
                        "status": "completed_by_cli", "approved_at": "2019-01-01T00:00:00Z",
                        "draw": approval.person_draw(grade),
                    }))
                    written = True
            if Path(path).name == "retrain_history.json":
                Path("retrain_history.json").write_text('{"triggers":[]}')
            return result

        monkeypatch.setattr(approval, "_person_record", move_during_slot_read)
    rig.scan()
    assert not rig.calls
    if case == "archive-damaged":
        assert any(n["code"] == "PERSON_ANSWER_UNAVAILABLE" for n in state()["notices"])
    else:
        assert "PERSON_RETRAIN_APPROVED" in reasons()


@pytest.mark.parametrize("snapshot_state", ["unavailable", "next-draw"])
def test_old_answer_is_not_read_before_the_grade_is_known(rig, monkeypatch, snapshot_state):
    path = _kept_approval(rig, monkeypatch)
    # An answer without a draw, older than the grade: with the grade's time it does not count.
    Path("retrain_history.json").write_text(json.dumps({"triggers": [
        {"action": "learning_loop", "steps": [3, 5, 6], "status": "completed",
         "timestamp": "1990-01-01T00:00:00Z"}]}))
    Path("pending_approval.json").write_text(json.dumps({"status": "pending"}))
    graded = dict(evidence(), graded_at_utc="2020-01-01T00:00:00Z")
    authority(monkeypatch, None if snapshot_state == "unavailable" else snapshot(evidence(), evidence(2)))
    for _ in range(2):
        rig.scan()
    assert records()[0]["launch"]["outcome"] == "approved" and not rig.calls
    Path("pending_approval.json").unlink()
    if snapshot_state == "next-draw":       # closed because the draw has passed, not for an answer of his
        rig.scan()
        assert not rig.calls and records()[0]["launch"]["reason"].startswith("MISMATCH_")
        return
    authority(monkeypatch, snapshot(graded))
    assert rig.process(path) == "COMPLETED" and len(rig.calls) == 1


def test_pending_slot_is_looked_at_again_at_the_hand_over(rig, monkeypatch):
    from agents import watcher_trigger_approval as approval

    path = _kept_approval(rig, monkeypatch)
    slot, reason = Path("pending_approval.json"), approval._reason

    def then_a_request_arrives(*args):
        found = reason(*args)
        slot.write_text(json.dumps({"status": "pending"}))
        return found

    with monkeypatch.context() as patch:
        patch.setattr(approval, "_reason", then_a_request_arrives)
        rig.scan()
    assert not rig.calls and records()[0]["launch"]["outcome"] == "approved"
    slot.unlink()
    assert rig.process(path) == "COMPLETED" and len(rig.calls) == 1


def test_his_answer_keeps_its_draw_when_the_store_has_emptied(rig):
    requests = Path("watcher_trigger_approvals/requests")
    requests.mkdir(parents=True)
    (requests / "fixture.json").write_text("{}")
    manager = rig.policy("person")
    rig.write(manager, evidence=evidence())
    (requests / "fixture.json").unlink()
    manager.reject_request()
    row, = json.loads(Path("retrain_history.json").read_bytes())["triggers"]
    assert row["draw"] == {"stream_id": "primary", "draw_id": draw_id(1)}
