"""Synthetic exact-list dispatch regressions. All child launches are test doubles."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents import watcher_dispatch as dispatch
from miner import dataset_authority as authority
from utils import gate_reservation


# Capture the rule before the legacy fixture substitutes it.
_real_check_range = gate_reservation.check_range


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj))


@pytest.fixture
def retrain(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dispatch, "_log_dispatch_decision", lambda *args: None)
    monkeypatch.setattr(dispatch, "_get_build_llm_context", lambda: lambda **kw: (None, None, None))
    from utils import step2_config
    params = {"residue_mod_1": 8, "residue_mod_2": 100, "residue_mod_3": 1000, "max_offset": 5,
              "temporal_window_size": 60, "temporal_num_windows": 4, "min_confidence_threshold": 0.1,
              "hidden_layers": "128_64", "dropout": 0.2, "learning_rate": 0.001, "batch_size": 64}
    space = {key: {"type": "categorical", "choices": [value]} for key, value in params.items()}
    monkeypatch.setattr(step2_config, "declared_search_space", lambda: space)
    survivors = tmp_path / "survivors.npz"
    survivors.write_bytes(b"synthetic survivor identity")
    step2_config.write_config_and_pin(
        params, tmp_path / "config.json", producer={"study_name": "fixture", "best_trial_number": 0},
        inputs={"survivors_npz": step2_config.file_identity(survivors)})
    authority.clear_frozen_dataset()
    rows = [{"date": f"2024-01-{i + 1:02d}", "session": "midday", "draw": i}
            for i in range(9)]
    rows.append({"date": "2024-01-10", "session": "midday", "draw": 999})
    raw = json.dumps(rows).encode()
    sha = hashlib.sha256(raw).hexdigest()
    vid = f"daily3-20240110T000000000000Z-{sha[:12]}"
    dataset = tmp_path / (vid + ".json")
    dataset.write_bytes(raw)
    snapshot = tmp_path / "snapshot.json"
    write(snapshot, dict(manifest_schema_version=1, version_id=vid, filename=dataset.name,
                         sha256=sha, size_bytes=len(raw), record_count=len(rows)))
    target = {key: rows[-1][key] for key in ("date", "session")}
    policy = {"mode": "on"}
    write("watcher_policies.json", {"retrain_histories": policy, "trigger_approver": {"retrain": "person"}})
    manifests = tmp_path / "agent_manifests"
    manifests.mkdir()
    manifest = manifests / "full_scoring.json"
    write(manifest, {"default_params": {"step2_apply": "on", "config": "config.json",
                                        "survivors": "survivors.npz",
                                        "train_history": "train_history.json",
                                        "holdout_history": "holdout_history.json"}})
    write(manifests / "prediction.json", {"default_params": {"lottery_history": "daily3.json"}})
    write(manifests / "reinforcement.json", {"default_params": {"holdout_history": None, "lottery_data": "train_history.json", "step2_apply": "on", "step2_config": "config.json"}})
    request = {"retrain_grade": {"snapshot_pointer": {"path": str(snapshot), "sha256": digest(snapshot)},
                                 "version_id": vid, "dataset_sha256": sha, "target": target}}
    from utils import gate_reservation
    monkeypatch.setattr(gate_reservation, "check_range", lambda *a, **k: {"config_sha256": None})
    from agents import safety, watcher_agent as wa
    monkeypatch.setattr(safety, "check_safety", lambda: True)
    monkeypatch.setattr(wa, "notify_telegram", lambda *args: None)
    watcher = object.__new__(wa.WatcherAgent)
    pending = tmp_path / "pending.json"
    watcher.config = SimpleNamespace(use_llm=False, halt_file=str(tmp_path / "halt"),
                                     manifests_dir=str(manifests), force_steps={4},
                                     pending_approval_file=str(pending))
    calls = []
    watcher.run_step = lambda *args: calls.append(args) or {"success": True}
    watcher.run_pipeline = lambda *args: calls.append(args) or {"success": True}
    watcher.evaluate_results = lambda *args: (SimpleNamespace(recommended_action="proceed"), None)
    request.update(status="pending", request_id="synthetic", steps_to_run=[3, 5, 6])
    settings = dict(retrain_histories=policy, trigger_approver={"retrain": "person"}, test_mode=True, auto_approve_in_test_mode=True)
    write("watcher_policies.json", settings)
    yield SimpleNamespace(watcher=watcher, workspace=tmp_path, calls=calls, request=request,
                          pending=pending, rows=rows, dataset=dataset, settings=settings,
                          manifest_dir=manifests)
    authority.clear_frozen_dataset()


def run(case):
    return dispatch.dispatch_learning_loop(case.watcher, request=case.request)


def cli(case, monkeypatch, *args):
    import sys
    from agents import watcher_agent as wa

    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--no-llm", *args])
    monkeypatch.setattr(wa, "WatcherAgent", lambda config: case.watcher)
    monkeypatch.setattr(wa, "WatcherConfig", lambda **kwargs: case.watcher.config)
    try:
        wa.main()
    except SystemExit as exc:
        return exc.code
    return 0


def test_dispatch_binds_both_histories_from_one_build(retrain, monkeypatch):
    from utils import dataset_histories as histories

    real_build = histories.build_from_frozen
    builds = []

    def build(frozen, folder):
        builds.append(frozen.path)
        return real_build(frozen, folder)

    monkeypatch.setattr(histories, "build_from_frozen", build)
    assert run(retrain)
    assert builds == [str(retrain.dataset)]
    assert [step for step, _ in retrain.calls] == [3, 5, 6]
    score, fit, predict = [params for _, params in retrain.calls]
    train, holdout = Path(score["train_history"]), Path(score["holdout_history"])
    assert train.parent == holdout.parent and train.parent.is_relative_to(retrain.workspace)
    assert fit["lottery_data"] == str(train)
    assert fit["holdout_history"] == str(holdout)
    assert predict["lottery_history"] == str(retrain.dataset)
    split, expected_train, expected_holdout = histories.split_history([row["draw"] for row in retrain.rows])
    assert json.loads(train.read_text()) == expected_train
    assert json.loads(holdout.read_text()) == expected_holdout
    assert retrain.watcher.config.force_steps == {4}
    assert authority.get_frozen_dataset() is None


@pytest.mark.parametrize("fault", ["missing", "version", "step5", "transport", "tamper"])
def test_refusal_before_any_child(retrain, monkeypatch, caplog, fault):
    from utils import dataset_histories as histories

    if fault == "missing":
        retrain.request.pop("retrain_grade")
        expected = "retrain_grade"
    elif fault == "version":
        retrain.request["retrain_grade"]["dataset_sha256"] = "f" * 64
        expected = "different frozen version"
    elif fault == "step5":
        write(retrain.manifest_dir / "reinforcement.json",
              {"default_params": {"lottery_data": "train_history.json"}})
        expected = "holdout_history"
    elif fault == "transport":
        path = retrain.manifest_dir / "full_scoring.json"
        manifest = json.loads(path.read_text())
        manifest["default_params"]["step2_apply"] = "off"
        write(path, manifest)
        expected = "step2_apply"
    else:
        real_build = histories.build_from_frozen

        def build(frozen, folder):
            record = real_build(frozen, folder)
            (Path(folder) / histories.TRAIN_NAME).unlink()
            return record

        monkeypatch.setattr(histories, "build_from_frozen", build)
        expected = histories.TRAIN_NAME
    assert not run(retrain)
    assert not retrain.calls
    assert expected in caplog.text


@pytest.mark.parametrize("entry", ["cli", "daemon", "dispatch"])
@pytest.mark.parametrize("mode", ["off", "on"])
def test_entry_output_and_archive(retrain, monkeypatch, capsys, entry, mode):
    retrain.settings["retrain_histories"]["mode"] = mode
    write("watcher_policies.json", retrain.settings)
    retrain.request.pop("retrain_grade")
    write(retrain.pending, retrain.request)
    if entry == "cli":
        assert cli(retrain, monkeypatch, "--approve") == (0 if mode == "off" else 1)
        assert f"Pipeline {'complete' if mode == 'off' else 'failed'}." in capsys.readouterr().out
    elif entry == "daemon":
        assert retrain.watcher._poll_pending_approval()
    else:
        assert cli(retrain, monkeypatch, "--dispatch-learning-loop",
                   "--retrain-request", str(retrain.pending)) == (2 if mode == "off" else 1)
    if mode == "on":
        assert not retrain.calls
        assert not retrain.pending.exists()
        archived = list(retrain.workspace.rglob("*failed*.json")) + list(retrain.workspace.rglob("FAILED*.json"))
        if entry != "dispatch":
            archived = list(retrain.workspace.rglob("pending_approval_*.json"))
            assert json.loads(archived[0].read_text())["status"] == f"failed_by_{entry if entry == 'cli' else 'watcher'}"
        assert len(archived) == 1
    elif entry == "dispatch":
        assert not retrain.calls
        assert "--retrain-request" in capsys.readouterr().out
        assert retrain.pending.exists()
    else:
        assert retrain.calls == [(3, 6)]


def test_chapter13_manager_carries_failed_binding(retrain, monkeypatch):
    import chapter_13_triggers as c13

    manager = object.__new__(c13.Chapter13TriggerManager)
    manager.watcher_agent = retrain.watcher
    monkeypatch.setattr(c13, "APPROVAL_REQUEST_FILE", str(retrain.pending))
    monkeypatch.setattr(manager, "check_approval", lambda: retrain.request)
    archived = []
    monkeypatch.setattr(manager, "_record_trigger", lambda record: archived.append(record.copy()))
    retrain.request.pop("retrain_grade")
    assert not manager.approve_request()
    assert archived[0]["status"] == "failed"
    assert not retrain.calls


@pytest.mark.parametrize("fault", [None, "uncounted", "other_grade_file", "damaged_grade", "off"])
def test_chapter13_publishes_request_for_the_graded_version(retrain, monkeypatch, fault):
    import chapter_13_triggers as c13
    from chapter_13_orchestrator import Chapter13Orchestrator

    manager = object.__new__(c13.Chapter13TriggerManager)
    manager.diagnostics_path = str(retrain.workspace / "diagnostics.json")
    manager._get_steps_for_action = lambda action: [3, 5, 6]
    manager._get_approval_instructions = lambda evaluation: "synthetic instructions"
    manager._display_approval_request = lambda request: None
    monkeypatch.setattr(c13, "APPROVAL_REQUEST_FILE", str(retrain.pending))

    orch = object.__new__(Chapter13Orchestrator)
    orch.trigger_manager = manager
    orch.policies = retrain.settings
    ref = retrain.request["retrain_grade"]
    live_pointer = Path(ref["snapshot_pointer"]["path"])
    orch._last_sealed_grading = {
        "counted_due": True,
        "dataset_pointer": str(live_pointer),
        "grading_version_id": ref["version_id"],
        "grading_dataset_sha256": ref["dataset_sha256"],
        "due_target": ref["target"],
    }
    if fault == "uncounted":
        orch._last_sealed_grading["counted_due"] = False
    elif fault in ("other_grade_file", "damaged_grade"):
        grades = retrain.workspace / "other.jsonl"
        grades.write_text("[]\n" if fault == "damaged_grade" else "")
        orch._last_sealed_grading["pool_grades"] = str(grades)
    elif fault == "off":
        orch.policies["retrain_histories"]["mode"] = "off"
    evaluation = SimpleNamespace(action=None, to_dict=lambda: {})
    orch._request_approval(evaluation)
    published = json.loads(retrain.pending.read_text())
    if fault == "off":
        assert "retrain_grade" not in published
        assert not list(retrain.workspace.glob("retrain_snapshot_*.json"))
        return
    binding = published["retrain_grade"]
    assert set(binding) == {"snapshot_pointer", "version_id", "dataset_sha256", "target"}
    assert binding["snapshot_pointer"]["path"] != str(live_pointer)
    assert binding["dataset_sha256"] == ref["dataset_sha256"]

    # The live alias no longer resolves to the requested version.
    write(live_pointer, {})
    retrain.request = published
    assert run(retrain)
    assert retrain.calls[-1][1]["lottery_history"] == str(retrain.dataset)


def approved_entry(case, monkeypatch, entry):
    write(case.pending, case.request)
    if entry == "dispatch":
        return (cli(case, monkeypatch, "--dispatch-learning-loop",
                    "--retrain-request", str(case.pending)) == 0,
                list(case.workspace.glob("archive/*.json")))
    if entry == "cli":
        ok = cli(case, monkeypatch, "--approve") == 0
    elif entry == "daemon":
        assert case.watcher._poll_pending_approval()
        ok = case.calls == [(3, 6)] or len(case.calls) == 3
    else:
        import chapter_13_triggers as c13

        manager = object.__new__(c13.Chapter13TriggerManager)
        manager.watcher_agent = case.watcher
        manager.cooldown = SimpleNamespace(save=lambda: None)
        monkeypatch.setattr(c13, "APPROVAL_REQUEST_FILE", str(case.pending))
        records = []
        manager._record_trigger = lambda request: records.append(request.copy())
        ok = manager.approve_request()
        assert [record["status"] for record in records] == ["completed" if ok else "failed"]
        return ok, records
    records = list(case.workspace.glob("watcher_requests/archive/pending_approval_*.json"))
    for path in records:
        assert json.loads(path.read_text())["status"] == (
            ("completed" if ok else "failed") + ("_by_cli" if entry == "cli" else "_by_watcher"))
    return ok, records


@pytest.mark.parametrize("entry", ["cli", "daemon", "manager", "dispatch"])
def test_success_at_entry(retrain, monkeypatch, entry):
    def step(number, params):
        assert retrain.watcher.config.force_steps == {3, 5, 6}
        frozen = authority.get_frozen_dataset()
        assert frozen.path == str(retrain.dataset)
        assert frozen.sha256 == digest(retrain.dataset)
        retrain.calls.append((number, params))
        return {"success": True}

    retrain.watcher.run_step = step
    ok, records = approved_entry(retrain, monkeypatch, entry)
    assert ok and len(records) == 1
    assert [number for number, _ in retrain.calls] == [3, 5, 6]


@pytest.mark.parametrize("entry", ["cli", "daemon", "manager", "dispatch"])
@pytest.mark.parametrize("field", ["snapshot_pointer", "target", "default_params",
                                  "step2_apply", "step2_config"])
def test_named_refusal_at_entry(retrain, monkeypatch, caplog, entry, field):
    if field in ("snapshot_pointer", "target"):
        retrain.request["retrain_grade"][field] = []
    else:
        path = retrain.manifest_dir / "reinforcement.json"
        manifest = json.loads(path.read_text())
        if field == "default_params":
            manifest[field] = []
        elif field == "step2_apply":
            manifest["default_params"][field] = "off"
        else:
            from utils import step2_config

            step2_config.write_config_and_pin(
                json.loads(Path("config.json").read_text()), "other.json",
                producer={"study_name": "different fixture", "best_trial_number": 0},
                inputs={"survivors_npz": step2_config.file_identity("survivors.npz")})
            manifest["default_params"][field] = "other.json"
        write(path, manifest)
    ok, records = approved_entry(retrain, monkeypatch, entry)
    assert not ok and len(records) == 1
    assert not retrain.calls
    assert field in caplog.text
    assert not list(retrain.workspace.glob("retrain_snapshot_*.json"))


@pytest.mark.parametrize("step", [3, 5])
@pytest.mark.parametrize("changed", ["train_history.json", "holdout_history.json",
                                    "history_build.json", "frozen"])
def test_between_steps(retrain, caplog, step, changed):
    def run_step(number, params):
        retrain.calls.append(number)
        if number == step:
            if changed == "frozen":
                path = retrain.dataset
            else:
                train = params["train_history" if number == 3 else "lottery_data"]
                path = Path(train).with_name(changed)
            path.write_text("[]")
        return {"success": True}
    retrain.watcher.run_step = run_step
    assert not run(retrain)
    assert retrain.calls == ([3] if step == 3 else [3, 5])
    assert (retrain.dataset.name if changed == "frozen" else changed) in caplog.text


@pytest.mark.parametrize("switch,scope,flags,reason", [
    ("off", "steps_3_5_6", [], "retrain_histories.mode"),
    ("on", "steps_3_5_6", ["--dry-run"], "--dry-run"),
    ("on", "full", [], "scope"),
])
def test_request_option_refused(retrain, monkeypatch, capsys, switch, scope, flags, reason):
    retrain.settings["retrain_histories"]["mode"] = switch
    write("watcher_policies.json", retrain.settings)
    write(retrain.pending, retrain.request)
    original = retrain.pending.read_bytes()
    assert cli(retrain, monkeypatch, "--dispatch-learning-loop", scope,
               "--retrain-request", str(retrain.pending), *flags) == 2
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and out[0].startswith("ERROR:")
    assert "--retrain-request" in out[0] and reason in out[0]
    assert retrain.pending.read_bytes() == original
    assert not retrain.calls


def test_bound_dispatch_leaves_loopback_to_pipeline(retrain, monkeypatch):
    from agents import watcher_agent as wa

    log = retrain.workspace / "loopback.jsonl"
    watcher = retrain.watcher
    watcher.config.log_file = str(log)
    search_id, old_owner = "s" * 64, "4194305:0"
    watcher._lb_writer, watcher._step1_search_id = old_owner, search_id
    watcher._log_window("window_started", 1, None,
                        {"why": "fixture", "watcher": old_owner, "end_step": 6,
                         "before_generation_id": "older"})
    retrain.settings["step1_loopback"] = {"mode": "on", "max_loopbacks": 3,
                                        "step5_all_families_failed_exit_code": 3}
    write("watcher_policies.json", retrain.settings)
    monkeypatch.setattr(watcher, "_loopback_selected", lambda params: SimpleNamespace(
        search=SimpleNamespace(search_id=search_id)))
    monkeypatch.setattr(watcher, "_loopback_other_running", lambda window: None)
    monkeypatch.setattr(watcher, "_loopback_why_short", lambda *args: None)
    before = log.read_bytes()
    assert wa.unfinished_loopback(str(log), search_id)["watcher"] == old_owner
    assert run(retrain)
    assert log.read_bytes() == before

    # Main's dispatch path with the histories switch off also leaves the window alone.
    retrain.settings["retrain_histories"]["mode"] = "off"
    write("watcher_policies.json", retrain.settings)
    assert watcher.dispatch_learning_loop()
    assert log.read_bytes() == before


@pytest.mark.parametrize("fault,reason", [
    ("snapshot", "snapshot hash"), ("outside", "inside"),
    ("survivors", "survivor NPZ"), ("policy", "cannot read retrain policy"),
    ("mode", "retrain_histories.mode must be"),
])
def test_invalid_binding_or_policy(retrain, caplog, fault, reason):
    ref = retrain.request["retrain_grade"]
    if fault == "snapshot":
        ref["snapshot_pointer"]["sha256"] = "0" * 64
    elif fault == "outside":
        # The same valid snapshot, expressed as a forbidden relative path.
        ref["snapshot_pointer"]["path"] = "snapshot.json"
    elif fault == "survivors":
        Path("survivors.npz").write_bytes(b"changed")
    elif fault == "policy":
        Path("watcher_policies.json").write_text("[")
    else:
        retrain.settings["retrain_histories"]["mode"] = "typo"
        write("watcher_policies.json", retrain.settings)
    assert not run(retrain)
    assert reason in caplog.text
    assert not retrain.calls


@pytest.mark.parametrize("entry", ["cli", "daemon"])
def test_halted_approval_stays_pending(retrain, monkeypatch, entry):
    from agents import safety, watcher_agent as wa

    monkeypatch.setattr(safety, "check_safety", lambda: False)
    write(retrain.pending, retrain.request)
    if entry == "cli":
        assert cli(retrain, monkeypatch, "--approve") == wa.APPROVAL_HALT_EXIT_CODE
    else:
        assert retrain.watcher._poll_pending_approval()
    assert json.loads(retrain.pending.read_text())["status"] == "pending"
    assert not retrain.calls


def test_halt_appears_during_verification(retrain, monkeypatch, caplog):
    verify = dispatch._verify_request_histories
    seen = []

    def verify_then_halt(*args):
        verify(*args)
        seen.append(None)
        if len(seen) == 3:
            Path(retrain.watcher.config.halt_file).touch()
    monkeypatch.setattr(dispatch, "_verify_request_histories", verify_then_halt)
    assert not run(retrain)
    assert [step for step, _ in retrain.calls] == [3]
    assert "before Step 5" in caplog.text


def test_unreadable_explicit_request_is_archived(retrain, monkeypatch):
    retrain.pending.write_text("[")
    assert cli(retrain, monkeypatch, "--dispatch-learning-loop",
               "--retrain-request", str(retrain.pending)) == 2
    assert list(retrain.workspace.glob("archive/FAILED*.json"))
    assert not retrain.pending.exists()
    assert not retrain.calls


def watcher_request(case, monkeypatch, *, evidence_ref=None):
    from agents import watcher_trigger_approval as approval

    monkeypatch.setattr(dispatch, "_project_root", lambda: case.workspace)
    monkeypatch.setattr(approval, "boot_id", lambda: "synthetic-boot")
    settings = case.settings
    settings.update(trigger_approver={"retrain": "watcher"}, test_mode=False,
                    auto_approve_in_test_mode=False,
                    trigger_approval_limits={"max_streak": 3, "cooldown_graded_draws": 3})
    write("watcher_policies.json", settings)
    ref = evidence_ref or case.request.get("retrain_grade")
    grade = dict(cycle_id="synthetic-cycle", stream_id="synthetic-stream",
                 dataset_version=ref["version_id"], dataset_sha256=ref["dataset_sha256"],
                 draw_id=f"{ref['target']['date']}:{ref['target']['session']}",
                 grade_id="a" * 64, grade_state="GRADED_MISS")
    current = dict(grade, grade_ref="synthetic-grade", seal_ref="synthetic-seal",
                   seal_sha256="b" * 64, receipt_ref="synthetic-receipt", receipt_sha256="c" * 64)
    monkeypatch.setattr(approval, "read_authority",
                        lambda root: {"grades": [grade], "current": current, "charges": []})
    request = dict(case.request, evaluation={"should_trigger": True, "action": "learning_loop"})
    path, _, sha = approval.write_bound(case.workspace, request,
                                        {"provenance": "accepted", "evidence": grade}, settings)
    return path, sha


def watcher_records():
    state = json.loads(Path("watcher_trigger_approvals/state.json").read_text())
    return list(state["decisions"].values())


@pytest.mark.parametrize("entry", ["cli", "daemon", "manager", "dispatch", "watcher"])
@pytest.mark.parametrize("condition", ["off", "good", "missing_draw", "history", "draw_file"])
def test_request_matrix(retrain, monkeypatch, caplog, entry, condition):
    ref = retrain.request["retrain_grade"]
    if condition == "missing_draw":
        ref["target"]["date"] = "2024-01-11"
    if condition == "off":
        retrain.settings["retrain_histories"]["mode"] = "off"
        write("watcher_policies.json", retrain.settings)
        retrain.request.pop("retrain_grade")

    def step(number, params=None, *, _loop=None):
        retrain.calls.append((number, params))
        if condition == "off":
            assert params is None
        else:
            assert authority.get_frozen_dataset().path == str(retrain.dataset)
            if number in (3, 5):
                train = Path(params["train_history" if number == 3 else "lottery_data"])
                holdout = Path(params["holdout_history"])
                actual = json.loads(train.read_text()) + json.loads(holdout.read_text())
                assert actual == [row["draw"] for row in retrain.rows]
            else:
                assert params["lottery_history"] == str(retrain.dataset)
            if number == 3 and condition in ("history", "draw_file"):
                (train if condition == "history" else retrain.dataset).write_text("[]")
        if _loop is not None:
            key = _loop.intent(number, ["synthetic", str(params)])
            _loop.started(key, 99999999)
            _loop.ended(key, 0)
        return {"success": True}

    retrain.watcher.run_step = step
    if entry == "watcher":
        watcher_request(retrain, monkeypatch, evidence_ref=ref)
        dispatch._scan_watcher_requests(retrain.watcher)
        outcome = watcher_records()[0]["launch"]["outcome"]
        expected_outcomes = {"off": "completed", "good": "completed", "missing_draw": "prevented",
                             "history": "failed", "draw_file": "failed"}
        assert outcome == expected_outcomes[condition]
    elif condition == "off" and entry == "dispatch":
        assert cli(retrain, monkeypatch, "--dispatch-learning-loop") == 0
    else:
        ok, archived = approved_entry(retrain, monkeypatch, entry)
        assert len(archived) == 1
        assert ok == (condition in ("off", "good"))

    if condition == "off" and entry in ("cli", "daemon", "manager"):
        assert len(retrain.calls) == 1 and retrain.calls[0][:2] == (3, 6)
    else:
        expected = {"off": [3, 5, 6], "good": [3, 5, 6], "missing_draw": [],
                    "history": [3], "draw_file": [3]}
        assert [number for number, _ in retrain.calls] == expected[condition]
    if condition == "missing_draw":
        assert "requested draw 2024-01-11:midday" in caplog.text
    if condition == "history":
        assert "train_history.json" in caplog.text
    if condition == "draw_file":
        assert retrain.dataset.name in caplog.text


@pytest.mark.parametrize("interrupt", ["replace", "kill", "kill_then_replace"])
def test_watcher_handoff_uses_approved_request(retrain, monkeypatch, interrupt):
    import os
    import signal

    from agents import watcher_trigger_approval as approval

    path, sha = watcher_request(retrain, monkeypatch)
    approved = path.read_bytes()
    publish = approval._publish

    def replace_request():
        replacement = json.loads(approved)
        ref = replacement["retrain_grade"]
        rows = json.loads(retrain.dataset.read_bytes())
        rows[0]["draw"] = 444
        raw = json.dumps(rows).encode()
        other_sha = hashlib.sha256(raw).hexdigest()
        version_id = f"daily3-20240110T000000000000Z-{other_sha[:12]}"
        dataset = retrain.workspace / f"{version_id}.json"
        dataset.write_bytes(raw)
        pointer = retrain.workspace / "replacement_snapshot.json"
        write(pointer, dict(manifest_schema_version=1, version_id=version_id,
                            filename=dataset.name, sha256=other_sha,
                            size_bytes=len(raw), record_count=len(rows)))
        ref.update(version_id=version_id, dataset_sha256=other_sha,
                   snapshot_pointer={"path": str(pointer), "sha256": digest(pointer)})
        write(path.with_suffix(".new"), replacement)
        path.with_suffix(".new").replace(path)

    def at_approval(directory, state, count):
        publish(directory, state, count)
        if not any(row["launch"]["outcome"] == "approved" for row in state["decisions"].values()):
            return
        if interrupt == "replace":
            replace_request()
        else:
            os.kill(os.getpid(), signal.SIGKILL)

    def step(number, params=None, *, _loop):
        assert authority.get_frozen_dataset().path == str(retrain.dataset)
        retrain.calls.append(number)
        key = _loop.intent(number, ["synthetic", str(params)])
        _loop.started(key, 99999999)
        _loop.ended(key, 0)
        return {"success": True}

    retrain.watcher.run_step = step
    with monkeypatch.context() as patch:
        patch.setattr(approval, "_publish", at_approval)
        if interrupt == "replace":
            dispatch._scan_watcher_requests(retrain.watcher)
        else:
            pid = os.fork()
            if pid == 0:
                try:
                    dispatch._scan_watcher_requests(retrain.watcher)
                finally:
                    os._exit(2)
            assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == -signal.SIGKILL
    if interrupt != "replace":
        assert not retrain.calls
        assert watcher_records()[0]["launch"]["outcome"] == "approved"
        if interrupt == "kill_then_replace":
            replace_request()
        dispatch._scan_watcher_requests(retrain.watcher)

    decision, = watcher_records()
    assert decision["request_sha256"] == sha
    if interrupt == "kill_then_replace":
        assert decision["launch"]["reason"] == "REQUEST_CHANGED"
        assert not retrain.calls
    else:
        assert decision["launch"]["outcome"] == "completed"
        assert retrain.calls == [3, 5, 6]


def test_history_route_does_not_depend_on_grade_file(retrain, monkeypatch):
    grades = retrain.workspace / "grades.jsonl"
    grades.write_text("[]\n")
    retrain.settings["retrain_histories"].update(pool_grades=str(grades), primary_arm="different")
    write("watcher_policies.json", retrain.settings)
    ok, archived = approved_entry(retrain, monkeypatch, "dispatch")
    assert ok and len(archived) == 1
    assert [number for number, _ in retrain.calls] == [3, 5, 6]


def approval_state():
    return json.loads(Path("watcher_trigger_approvals/state.json").read_text())


def journal_steps(case):
    def step(number, params=None, *, _loop=None):
        if _loop is not None:
            key = _loop.intent(number, ["synthetic"])
            _loop.started(key, 99999999)
        case.calls.append(number)
        if _loop is not None:
            _loop.ended(key, 0)
        return {"success": True}

    case.watcher.run_step = step


def next_watcher_request(case, monkeypatch, request):
    from agents import watcher_trigger_approval as approval

    old = approval.read_authority(case.workspace)
    grade = dict(old["grades"][-1], cycle_id="next-synthetic-cycle",
                 grade_id="d" * 64, draw_id="2024-01-10:midday")
    current = dict(old["current"], **{k: grade[k] for k in ("cycle_id", "grade_id", "draw_id")})
    monkeypatch.setattr(approval, "read_authority",
                        lambda root: dict(old, current=current, grades=[*old["grades"], grade]))
    request = dict(request, evaluation={"should_trigger": True, "action": "learning_loop"})
    approval.write_bound(case.workspace, request,
                         {"provenance": "accepted", "evidence": grade}, case.settings)


@pytest.mark.parametrize("entry", ["cli", "daemon", "manager", "dispatch", "watcher"])
def test_real_reservation_refusal(retrain, monkeypatch, caplog, entry):
    reservation = retrain.workspace / "reservation.json"
    config = {
        "slices": {"synthetic": {"range": [9, 10], "state": "sealed"}},
        "reservation": {
            "dataset_sha256": digest(retrain.dataset), "record_count": len(retrain.rows),
            "date_session_map_sha256": gate_reservation.date_session_map_sha256(retrain.rows),
        },
    }
    write(reservation, config)
    monkeypatch.setattr(gate_reservation, "default_config_path", lambda: reservation)
    monkeypatch.setattr(gate_reservation, "check_range", _real_check_range)
    if entry == "watcher":
        good = json.loads(json.dumps(retrain.request))
        retrain.request["retrain_grade"]["target"]["date"] = "2024-01-09"
        watcher_request(retrain, monkeypatch)
        journal_steps(retrain)
        dispatch._scan_watcher_requests(retrain.watcher)
        decision, = watcher_records()
        assert decision["launch"]["outcome"] == "approved"
        assert "RESERVATION_OVERLAP" in decision["launch"]["reason"]
        assert not retrain.calls
        assert approval_state()["limits"]["global"]["approved_at_draw"] is None
        config["slices"]["synthetic"]["state"] = "released"
        write(reservation, config)
        next_watcher_request(retrain, monkeypatch, good)
        dispatch._scan_watcher_requests(retrain.watcher)
        assert retrain.calls == [3, 5, 6]
    else:
        ok, archived = approved_entry(retrain, monkeypatch, entry)
        assert not ok and len(archived) == 1
        assert not retrain.calls
        assert "Retrain request" in caplog.text
    assert "RESERVATION_OVERLAP" in caplog.text
    assert "Traceback" not in caplog.text


@pytest.mark.parametrize("fault,phrase,phase", [
    ("draw", "does not contain requested draw", "prevented"),
    ("binding", "requires a version binding", "prevented"),
    ("settings", "step2_apply=on", "approved"),
])
def test_refusal_uses_no_cooldown(retrain, monkeypatch, caplog, fault, phrase, phase):
    good = json.loads(json.dumps(retrain.request))
    ref = retrain.request["retrain_grade"]
    ref["target"]["date"] = "2024-01-09"
    evidence = json.loads(json.dumps(ref))
    manifest = retrain.manifest_dir / "reinforcement.json"
    saved = manifest.read_bytes()
    if fault == "draw":
        ref["target"]["session"] = "evening"
    elif fault == "binding":
        retrain.request.pop("retrain_grade")
    else:
        write(manifest, {"default_params": dict(json.loads(saved)["default_params"], step2_apply="off")})

    watcher_request(retrain, monkeypatch, evidence_ref=evidence)
    journal_steps(retrain)
    for _ in range(2):
        dispatch._scan_watcher_requests(retrain.watcher)
    row, = watcher_records()
    assert row["launch"]["outcome"] == phase
    assert phrase in row["launch"]["reason"]
    state = approval_state()
    assert state["limits"]["global"]["approved_at_draw"] is None
    assert state["limits"]["global"]["charged_cycles"] == {}
    assert len([n for n in state["notices"] if n["approval_id"] == row["approval_id"]]) == 1
    assert sum("owner notice" in r.message and phrase in r.message for r in caplog.records) == 1
    assert sum(phrase in r.message for r in caplog.records) == 1
    assert not retrain.calls

    manifest.write_bytes(saved)
    next_watcher_request(retrain, monkeypatch, good)
    dispatch._scan_watcher_requests(retrain.watcher)
    assert retrain.calls == [3, 5, 6]


def test_new_binding_can_run_for_same_draw_after_permanent_refusal(retrain, monkeypatch):
    good = retrain.request.pop("retrain_grade")
    watcher_request(retrain, monkeypatch, evidence_ref=good)
    journal_steps(retrain)
    dispatch._scan_watcher_requests(retrain.watcher)
    assert not retrain.calls
    retrain.request["retrain_grade"] = good
    watcher_request(retrain, monkeypatch)
    dispatch._scan_watcher_requests(retrain.watcher)
    assert retrain.calls == [3, 5, 6]
    assert {r["launch"]["outcome"] for r in watcher_records()} == {"prevented", "completed"}


@pytest.mark.parametrize("rejected", [False, True])
def test_repair_retries_but_person_rejection_still_wins(retrain, monkeypatch, rejected):
    from agents import watcher_trigger_approval as approval

    path, _ = watcher_request(retrain, monkeypatch)
    manifest = retrain.manifest_dir / "reinforcement.json"
    saved = manifest.read_bytes()
    write(manifest, {"default_params": {}})
    journal_steps(retrain)
    dispatch._scan_watcher_requests(retrain.watcher)
    first, = watcher_records()
    assert first["launch"]["outcome"] == "approved"
    if rejected:
        write(approval.APPROVAL_REQUEST_FILE, {
            "status": "rejected", "action_required": "learning_loop", "steps_to_run": [3, 5, 6],
            "draw": approval.person_draw(json.loads(path.read_bytes())["evidence"]),
            "rejected_at": "2024-01-10T23:00:00+00:00",
        })
    manifest.write_bytes(saved)
    dispatch._scan_watcher_requests(retrain.watcher)
    dispatch._scan_watcher_requests(retrain.watcher)
    decision, = watcher_records()
    assert decision["approval_id"] == first["approval_id"]
    if rejected:
        assert not retrain.calls
        assert decision["launch"]["reason"] == "PERSON_REJECTED_DRAW"
        assert approval_state()["limits"]["global"]["approved_at_draw"] is None
    else:
        assert retrain.calls == [3, 5, 6]
        assert decision["launch"]["outcome"] == "completed"


@pytest.mark.parametrize("entry", ["cli", "daemon", "manager", "dispatch", "watcher"])
def test_halt_during_history_build(retrain, monkeypatch, capsys, caplog, entry):
    from chapter_13_triggers import Chapter13TriggerManager

    build = dispatch.histories.build_from_frozen
    halt = Path(retrain.watcher.config.halt_file)
    if entry == "watcher":
        watcher_request(retrain, monkeypatch)

    def build_and_halt(*args):
        result = build(*args)
        halt.touch()
        return result

    journal_steps(retrain)
    with monkeypatch.context() as patch:
        patch.setattr(dispatch.histories, "build_from_frozen", build_and_halt)
        if entry == "watcher":
            dispatch._scan_watcher_requests(retrain.watcher)
            first, = watcher_records()
            assert first["launch"]["outcome"] == "approved"
            assert approval_state()["limits"]["global"]["approved_at_draw"] is None
            assert approval_state()["notices"] == []
        else:
            write(retrain.pending, retrain.request)
            if entry == "manager":
                patch.setattr("chapter_13_triggers.APPROVAL_REQUEST_FILE", str(retrain.pending))
                manager = object.__new__(Chapter13TriggerManager)
                manager.watcher_agent = retrain.watcher
                manager._record_trigger = lambda request: None
                assert not manager.approve_request()
            elif entry == "daemon":
                assert retrain.watcher._poll_pending_approval()
            else:
                args = ("--approve",) if entry == "cli" else (
                    "--dispatch-learning-loop", "--retrain-request", str(retrain.pending))
                assert cli(retrain, patch, *args) != 0
            assert retrain.pending.exists()
            assert json.loads(retrain.pending.read_text())["status"] == "pending"
            assert "No step ran" in (capsys.readouterr().out + caplog.text)
        assert not retrain.calls

    halt.unlink()
    if entry == "watcher":
        dispatch._scan_watcher_requests(retrain.watcher)
        dispatch._scan_watcher_requests(retrain.watcher)
        assert retrain.calls == [3, 5, 6]
        assert watcher_records()[0]["approval_id"] == first["approval_id"]


@pytest.mark.parametrize("boundary", ["build", "intent", "cut_journal", "old_approval_cut_journal"])
def test_recover_after_kill_at_first_step_boundary(retrain, monkeypatch, caplog, boundary):
    import os
    import signal

    from agents import watcher_loop, watcher_trigger_approval as approval

    watcher_request(retrain, monkeypatch)
    journal_steps(retrain)

    def kill_after(real):
        def run_then_kill(*args, **kwargs):
            real(*args, **kwargs)
            os.kill(os.getpid(), signal.SIGKILL)
        return run_then_kill

    with monkeypatch.context() as patch:
        if boundary in ("build", "old_approval_cut_journal"):
            patch.setattr(dispatch.histories, "build_from_frozen", kill_after(dispatch.histories.build_from_frozen))
        else:
            patch.setattr(watcher_loop.ChildJournal, "intent", kill_after(watcher_loop.ChildJournal.intent))
        pid = os.fork()
        if pid == 0:
            try:
                dispatch._scan_watcher_requests(retrain.watcher)
            finally:
                os._exit(2)
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == -signal.SIGKILL
    if boundary == "cut_journal":
        journal, = Path("watcher_trigger_approvals").glob("children-*.jsonl")
        journal.write_bytes(b'{"event":')
    if boundary == "old_approval_cut_journal":
        directory = retrain.workspace / "watcher_trigger_approvals"
        state = approval._state(directory)
        decision, = state["decisions"].values()
        decision["launch"] = {"outcome": "approved", "time_utc": decision["approved_at"]}
        approval._save(directory, state)
        approval._journal(directory, decision).write_bytes(b'{"event":')
    for _ in range(2):
        dispatch._scan_watcher_requests(retrain.watcher)
    if boundary == "build":
        assert retrain.calls == [3, 5, 6]
        assert watcher_records()[0]["launch"]["outcome"] == "completed"
    else:
        assert not retrain.calls
        assert watcher_records()[0]["launch"]["reason"] == "LAUNCH_UNRESOLVED"
        notices = [n for n in approval_state()["notices"] if n["code"] == "LAUNCH_UNRESOLVED"]
        assert len(notices) == 1 and "child journal" in notices[0]["action"]
        assert caplog.text.count("Trigger approval owner notice") == 1


@pytest.mark.parametrize("entry", ["cli", "daemon", "manager", "dispatch"])
def test_person_entries_refuse_when_watcher_approves(retrain, monkeypatch, entry):
    import chapter_13_triggers as c13

    retrain.settings["trigger_approver"]["retrain"] = "watcher"
    write("watcher_policies.json", retrain.settings)
    write(retrain.pending, retrain.request)
    if entry == "manager":
        monkeypatch.setattr(c13, "APPROVAL_REQUEST_FILE", str(retrain.pending))
        manager = object.__new__(c13.Chapter13TriggerManager)
        manager.watcher_agent = retrain.watcher
        manager.policies_path = "watcher_policies.json"
        assert not manager.approve_request()
    elif entry == "daemon":
        retrain.watcher._poll_pending_approval()
    else:
        args = ("--approve",) if entry == "cli" else (
            "--dispatch-learning-loop", "--retrain-request", str(retrain.pending))
        assert cli(retrain, monkeypatch, *args) == 2
    assert not retrain.calls
    assert json.loads(retrain.pending.read_text())["status"] == "pending"


@pytest.mark.parametrize("status,bound", [("completed", False), ("rejected", False), ("pending", True)])
def test_explicit_dispatch_requires_unused_person_request(retrain, monkeypatch, status, bound):
    retrain.request["status"] = status
    if bound:
        retrain.request["bound_schema"] = 1
    write(retrain.pending, retrain.request)
    original = retrain.pending.read_bytes()
    assert cli(retrain, monkeypatch, "--dispatch-learning-loop",
               "--retrain-request", str(retrain.pending)) == 1
    assert not retrain.calls
    assert retrain.pending.read_bytes() == original


def test_mode_off_after_entry_validation_refuses_dispatch(retrain, monkeypatch, caplog):
    original = retrain.watcher.dispatch_learning_loop

    def turn_off_then_dispatch(*args, **kwargs):
        retrain.settings["retrain_histories"]["mode"] = "off"
        write("watcher_policies.json", retrain.settings)
        return original(*args, **kwargs)

    monkeypatch.setattr(retrain.watcher, "dispatch_learning_loop", turn_off_then_dispatch)
    ok, archived = approved_entry(retrain, monkeypatch, "dispatch")
    assert not ok and len(archived) == 1
    assert not retrain.calls
    assert "mode changed before dispatch" in caplog.text
