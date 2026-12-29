"""Synthetic exact-list dispatch regressions. All child launches are test doubles."""

import hashlib
import json
import os
from pathlib import Path
import shutil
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
        del manifest["default_params"]["step2_apply"]   # WATCHER would drop the request's value
        write(path, manifest)
        expected = "lacks step2_apply"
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
            del manifest["default_params"][field]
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
                        lambda root, request=None: {"grades": [grade], "current": current, "charges": []})
    request = dict(case.request, evaluation={"should_trigger": True, "action": "learning_loop"})
    path, _, sha = approval.write_bound(case.workspace, request,
                                        {"provenance": "accepted", "evidence": grade}, settings)
    return path, sha


def watcher_records():
    state = json.loads(Path("watcher_trigger_approvals/state.json").read_text())
    return sorted(state["decisions"].values(), key=lambda row: row["time_utc"])     # the file sorts by a random id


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
                        lambda root, request=None: dict(old, current=current, grades=[*old["grades"], grade]))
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
    ("settings", "lacks step2_apply", "approved"),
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
        write(manifest, {"default_params": {key: value for key, value in
                                            json.loads(saved)["default_params"].items() if key != "step2_apply"}})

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


def test_repeated_preflight_refusal_does_not_build_histories(retrain, monkeypatch):
    from utils import dataset_histories

    builds = []
    build = dataset_histories.build_from_frozen

    def record_build(*args, **kwargs):
        builds.append(args)
        return build(*args, **kwargs)

    monkeypatch.setattr(dataset_histories, "build_from_frozen", record_build)
    watcher_request(retrain, monkeypatch)
    journal_steps(retrain)
    for name in ("reinforcement.json", "full_scoring.json"):
        manifest = retrain.manifest_dir / name
        saved = manifest.read_bytes()
        write(manifest, {"default_params": {key: value for key, value in
                                            json.loads(saved)["default_params"].items() if key != "step2_apply"}})
        for _ in range(2):
            dispatch._scan_watcher_requests(retrain.watcher)
        manifest.write_bytes(saved)
    assert not builds
    assert not list((retrain.workspace / "watcher_requests").glob("learning_*"))
    notices = [n for n in approval_state()["notices"] if n["code"] == "RETRAIN_REFUSED"]
    assert len(notices) == 2
    assert all(n["action"] for n in notices)
    assert {n["detail"].split()[1] for n in notices} == {"3", "5"}


def test_unlisted_preflight_error_holds_without_silent_retry(retrain, monkeypatch):
    watcher_request(retrain, monkeypatch)
    journal_steps(retrain)
    attempts = []

    def fail(*args):
        attempts.append(args)
        raise RecursionError("synthetic nested manifest")

    monkeypatch.setattr(dispatch, "_request_step_params", fail)
    for _ in range(3):
        dispatch._scan_watcher_requests(retrain.watcher)
    assert len(attempts) == 1
    assert not retrain.calls
    notices = [n for n in approval_state()["notices"] if n["code"] == "RETRAIN_REFUSED"]
    assert len(notices) == 1 and "RecursionError" in notices[0]["detail"]
    assert "new" in notices[0]["action"]


@pytest.mark.parametrize(("margin", "floor", "reason"), [
    (None, None, "missing loss margin and broken hit floor"),
    (None, 1, "missing loss margin"),
    (0, None, "missing broken hit floor"),
])
def test_missing_replay_handoff_preserves_incumbent(retrain, monkeypatch, margin, floor, reason):
    retrain.settings["retrain_swap"] = {"holdback_draws": 300, "watch_draws": 300,
                                        "k_record": 20, "k_worse": 100, "k_broken": 300,
                                        "broken_floor": floor, "loss_margin": margin}
    watcher_request(retrain, monkeypatch)
    journal_steps(retrain)
    live = retrain.workspace / "synthetic-incumbent.bin"
    live.write_bytes(b"incumbent")
    dispatch._scan_watcher_requests(retrain.watcher)
    assert not retrain.calls
    assert live.read_bytes() == b"incumbent"
    row, = watcher_records()
    assert f"RETRAIN_SWAP_UNDECIDED: {reason}" in row["launch"]["reason"]
    dispatch._scan_watcher_requests(retrain.watcher)
    notices = [notice for notice in approval_state()["notices"] if notice["code"] == "RETRAIN_REFUSED"]
    assert len(notices) == 1
    assert reason in notices[0]["detail"]


@pytest.mark.parametrize("entry", ["cli", "daemon", "manager"])
def test_damaged_pending_approval_policy_preserves_request(retrain, monkeypatch, entry):
    import chapter_13_triggers as c13

    policy = Path("watcher_policies.json")
    write(retrain.pending, retrain.request)
    if entry == "daemon":
        run_pending = dispatch.run_pending

        def damage_at_handoff(*args, **kwargs):
            policy.write_text("{")
            return run_pending(*args, **kwargs)

        monkeypatch.setattr(dispatch, "run_pending", damage_at_handoff)
    else:
        policy.write_text("{")
    if entry == "cli":
        assert cli(retrain, monkeypatch, "--approve") == 2
    elif entry == "daemon":
        assert retrain.watcher._poll_pending_approval()
    else:
        monkeypatch.setattr(c13, "APPROVAL_REQUEST_FILE", str(retrain.pending))
        manager = object.__new__(c13.Chapter13TriggerManager)
        manager.policies_path = "watcher_policies.json"
        manager.watcher_agent = retrain.watcher
        manager._record_trigger = lambda *_: pytest.fail("approval archived")
        assert not manager.approve_request()
    assert not retrain.calls
    assert json.loads(retrain.pending.read_bytes()) == retrain.request


def test_manager_uses_configured_retrain_histories_policy(retrain, monkeypatch):
    import chapter_13_triggers as c13

    custom = retrain.workspace / "chapter-policy.json"
    write(custom, retrain.settings)
    write("watcher_policies.json", {"retrain_histories": {"mode": "off"},
                                     "trigger_approver": {"retrain": "watcher"}})
    write(retrain.pending, retrain.request)
    monkeypatch.setattr(c13, "APPROVAL_REQUEST_FILE", str(retrain.pending))
    manager = object.__new__(c13.Chapter13TriggerManager)
    manager.policies_path = custom
    manager.watcher_agent = retrain.watcher
    manager.cooldown = SimpleNamespace(save=lambda: None)
    manager._record_trigger = lambda _: None
    assert manager.approve_request()
    assert [step for step, _ in retrain.calls] == [3, 5, 6]
    assert retrain.calls[-1][1]["lottery_history"] == str(retrain.dataset)


@pytest.mark.parametrize("failure", ["io", "invalid-mode"])
def test_watcher_preparation_failures_keep_approval(retrain, monkeypatch, failure):
    if failure == "invalid-mode":
        retrain.settings["retrain_histories"]["mode"] = "invalid"
    watcher_request(retrain, monkeypatch)
    journal_steps(retrain)
    if failure == "io":
        def unreadable(*args, **kwargs):
            raise OSError("fixture history temporarily unreadable")

        monkeypatch.setattr(dispatch.histories, "build_from_frozen", unreadable)
    dispatch._scan_watcher_requests(retrain.watcher)
    row, = watcher_records()
    assert row["launch"]["outcome"] == ("approved" if failure == "io" else "prevented")
    detail = row["launch"]["reason"]
    assert ("fixture history temporarily unreadable" if failure == "io"
            else "retrain_histories.mode must be") in detail
    assert approval_state()["limits"]["global"]["approved_at_draw"] is None
    assert not retrain.calls


@pytest.mark.parametrize("stop", ["before-dispatch", "after-step-3"])
def test_watcher_stop_distinguishes_unstarted_approval(retrain, monkeypatch, stop):
    watcher_request(retrain, monkeypatch)
    journal_steps(retrain)
    halt = Path(retrain.watcher.config.halt_file)
    if stop == "before-dispatch":
        original = dispatch.dispatch_learning_loop

        def halt_before_dispatch(*args, **kwargs):
            halt.touch()
            return original(*args, **kwargs)

        monkeypatch.setattr(dispatch, "dispatch_learning_loop", halt_before_dispatch)
    else:
        step = retrain.watcher.run_step

        def halt_after_step(*args, **kwargs):
            result = step(*args, **kwargs)
            halt.touch()
            return result

        retrain.watcher.run_step = halt_after_step
    dispatch._scan_watcher_requests(retrain.watcher)
    row, = watcher_records()
    if stop == "before-dispatch":
        assert row["launch"]["outcome"] == "approved"
        assert approval_state()["limits"]["global"]["approved_at_draw"] is None
        assert not retrain.calls
    else:
        assert row["launch"]["outcome"] == "failed"
        assert retrain.calls == [3]
        assert approval_state()["limits"]["global"]["approved_at_draw"] == 1
        assert all("No step ran" not in str(notice) for notice in approval_state()["notices"])


def test_watcher_dispatch_uses_approval_policy_snapshot(retrain, monkeypatch):
    watcher_request(retrain, monkeypatch)
    journal_steps(retrain)
    read_policy = dispatch.enabled_policy

    def require_snapshot(*args, **kwargs):
        assert kwargs.get("settings") is not None
        return read_policy(*args, **kwargs)

    monkeypatch.setattr(dispatch, "enabled_policy", require_snapshot)
    dispatch._scan_watcher_requests(retrain.watcher)
    assert retrain.calls == [3, 5, 6]


def test_bound_request_preserves_existing_freeze(retrain):
    pointer = retrain.request["retrain_grade"]["snapshot_pointer"]["path"]
    existing = authority.resolve_pointer(pointer)
    authority.freeze_run_dataset(existing)
    assert run(retrain)
    assert authority.get_frozen_dataset() is existing


def test_refused_request_binding_removes_new_snapshot(retrain):
    ref = retrain.request["retrain_grade"]
    assert dispatch.publish_request_binding({
        "dataset_pointer": ref["snapshot_pointer"]["path"],
        "grading_version_id": ref["version_id"],
        "grading_dataset_sha256": ref["dataset_sha256"],
        "due_target": {"date": "2024-01-10", "session": "evening"},
    }, retrain.workspace) is None
    assert not list(retrain.workspace.glob("retrain_snapshot_*.json"))


# ------------------------------------------------------------------ M1 item 26: check, then live
VOTES = """import json, sys
at = sys.argv.index("--history")
assert "--allow-gpu" not in sys.argv
arg = dict(zip(sys.argv[1:at:2], sys.argv[2:at:2]))
assert arg["--seal-from"] == arg["--data-cutoff-index"] == arg["--block-start"]
assert sum(len(json.load(open(name))) for name in sys.argv[at + 1:]) == int(arg["--seal-from"])
rows, first = json.load(open(arg["--dataset"])), int(arg["--block-start"])
in_time = sorted(rows, key=lambda row: (row["date"], row["session"] == "evening"))      # vote i is for draw i in time
plan = json.load(open("plan.json"))
import hashlib, os
def digest(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()
record = arg["--models-dir"] + "/best_model.meta.json"
model = json.load(open(record))["checkpoint_path"]
assert (digest(record), digest(model)) == (arg["--expect-sidecar-sha256"], arg["--expect-checkpoint-sha256"])
assert json.load(open(record))["data_context"]["training_input"]["file_sha256"] == digest(arg["--survivors"])
who = "live" if digest(model) == plan["live_model"] else "new"
with open(plan["log"], "a") as log:
    log.write(json.dumps([who, arg["--out-dir"], sys.argv]) + "\\n")
hits, voted = plan["hits"], plan["voted"]
if who == "live":
    hits, voted = plan["live_hits"], plan["live_voted"]
os.mkdir(arg["--out-dir"])
with open(arg["--out-dir"] + "/pools.jsonl", "w") as out:
    for i in range(first, int(arg["--block-end"])):
        order = [v for v in range(1000) if v != in_time[i]["draw"]]
        order.insert(0 if len(rows) - i <= hits else 600, in_time[i]["draw"])
        votes = [-(5001)] * 1000
        for rank, value in enumerate(order[:voted], 1):
            votes[value] = -rank
        out.write(json.dumps({"target": {"combined_index": i, "date": in_time[i]["date"], "session": in_time[i]["session"]},
                              "abstain": False,
                              "dataset_sha256": plan["dataset_sha256"] if who == "new" else digest(arg["--dataset"]),
                              "value_scores": votes}) + "\\n")
if who == "new" and plan.get("new_fault"):
    lines = open(arg["--out-dir"] + "/pools.jsonl").read().splitlines()
    if plan["new_fault"] == "other-row":
        lines[9] = lines[9].replace(rows[first + 9]["date"], "2019-01-01")
    else:
        lines[9:10] = [] if plan["new_fault"] == "missing" else [lines[9]] * 2
    open(arg["--out-dir"] + "/pools.jsonl", "w").write("\\n".join(lines) + "\\n")
"""
MODEL, RECORD = "models/reinforcement/best_model.txt", "models/reinforcement/best_model.meta.json"
SCORED, BINDING = "survivors_with_scores.json", "survivors_with_scores.step2_binding.json"


@pytest.fixture
def checked(retrain, monkeypatch):
    """The retrain fixture with 1,511 draws, the shipped limits and stand-ins for Steps 3, 5, 6,
    the harness and the clone maker. Every file is under tmp_path; the clone sits beside it."""
    import datetime
    import shutil

    from agents import retrain_check, retrain_swap
    from utils import dataset_histories as histories
    from utils.training_input import record_for_file

    root = retrain.workspace / "live"
    root.mkdir()
    for path in list(retrain.workspace.iterdir()):
        if path != root:
            path.rename(root / path.name)
    monkeypatch.chdir(root)
    retrain.workspace, retrain.manifest_dir = root, root / "agent_manifests"
    retrain.pending = root / "pending.json"
    retrain.watcher.config.manifests_dir = str(root / "agent_manifests")
    retrain.watcher.config.halt_file = "relative_halt"
    retrain.watcher.config.pending_approval_file = str(retrain.pending)
    # Evening stands before midday in the file; the last date has a midday only.
    rows = []
    for i in range(755):
        day = str(datetime.date(2020, 1, 1) + datetime.timedelta(days=i))
        rows += [{"date": day, "session": s, "draw": (7 * i + n) % 1000} for n, s in enumerate(("evening", "midday"))]
    rows.append({"date": "2022-01-25", "session": "midday", "draw": 5})
    raw = json.dumps(rows).encode()
    sha = hashlib.sha256(raw).hexdigest()
    vid = f"daily3-20240110T000000000000Z-{sha[:12]}"
    retrain.dataset = root / f"{vid}.json"
    retrain.dataset.write_bytes(raw)
    snapshot = root / "snapshot.json"
    write(snapshot, dict(manifest_schema_version=1, version_id=vid, filename=retrain.dataset.name,
                         sha256=sha, size_bytes=len(raw), record_count=len(rows)))
    retrain.request["retrain_grade"] = {
        "snapshot_pointer": {"path": str(snapshot), "sha256": digest(snapshot)}, "version_id": vid,
        "dataset_sha256": sha, "target": {"date": "2022-01-25", "session": "midday"}}
    for name in ("full_scoring", "reinforcement"):      # as shipped: the manifests do not say "on"
        path = root / "agent_manifests" / f"{name}.json"
        write(path, {"default_params": dict(json.loads(path.read_text())["default_params"], step2_apply=None)})
    for name in retrain_swap.PROGRAMS:
        path = root / name.replace("*", "fixture")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"synthetic {name}")
    write("reinforcement_engine_config.json", {})
    retrain.settings["retrain_swap"] = json.loads(
        (Path(__file__).resolve().parents[1] / "watcher_policies.json").read_text())["retrain_swap"]
    retrain.settings["retrain_swap"]["refit_on_all_draws"] = False  # shipped on; the cases of the pair set it (refit_on)
    retrain.plan = {"hits": 75, "voted": 700, "live_hits": 75, "live_voted": 700, "dataset_sha256": sha,
                    "log": str(root / "votes.log")}
    retrain.log, retrain.step5_fault = root / "steps.log", None

    def make_clone(source, clone):
        shutil.copytree(source / "agent_manifests", clone / "agent_manifests")
        for name in retrain_swap.PROGRAMS:
            name = name.replace("*", "fixture")
            (clone / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, clone / name)
        (clone / "scripts/diagnostics").mkdir(parents=True)
        (clone / "scripts/diagnostics/e2e_vote_harness.py").write_text(VOTES)
        write(clone / "plan.json", dict(retrain.plan, live_model=digest(root / MODEL) if (root / MODEL).exists() else None))

    def step(number, params, *, _loop):
        from utils.step2_config import load_pinned

        here = Path.cwd()
        with open(retrain.log, "a") as log:
            log.write(f"{number} {'live' if here == root else 'clone'}\n")
        key = _loop.intent(number, ["synthetic"]) if _loop else None
        if key:
            _loop.started(key, 99999999)
        train(number, params, load_pinned("config.json").step5_record())
        if number == 5 and here != root and retrain.step5_fault:
            record = json.loads(Path(RECORD).read_text())
            retrain.step5_fault(record["data_context"])
            write(RECORD, record)
        if key:
            _loop.ended(key, 0)
        return {"success": True}

    def train(number, params, step2):
        if number == 3:
            assert params["step2_apply"] == "on"
            write(SCORED, [{"seed": 1, "labels": digest(params["holdout_history"])}])
            write(BINDING, {"scored": digest(SCORED)})
        elif number == 5:
            split, held = (len(json.loads(Path(params[key]).read_text())) for key in ("lottery_data", "holdout_history"))
            Path("diagnostics_outputs").mkdir(exist_ok=True)
            write("diagnostics_outputs/compare_models_summary_latest.json", {"models": {"catboost": {"score": 0.5}}})
            Path(MODEL).parent.mkdir(parents=True, exist_ok=True)
            Path(MODEL).write_text("model of " + digest(SCORED))
            recipe = retrain_swap.recipe_of(Path.cwd(), step2, {"step2_apply": params["step2_apply"]})
            write(RECORD, {"checkpoint_path": MODEL, "step5_identity": {"checkpoint_sha256": digest(MODEL)},
                           "data_context": {"retrain_recipe": recipe,
                                            "training_input": record_for_file(SCORED, 1),
                                            "training_window": {"start_draw": 1, "end_draw": split},
                                            "holdout_window": {"start_draw": split + 1, "end_draw": split + held},
                                            "lottery_data": {"file_sha256": digest(params["lottery_data"])},
                                            "holdout_data": {"file_sha256": digest(params["holdout_history"])}}})
        else:
            assert params == {"lottery_history": str(retrain.dataset)}
            write("prediction.txt", {"model": digest(MODEL)})

    monkeypatch.setattr(retrain_check, "_make_clone", make_clone)
    monkeypatch.setattr(retrain_swap, "verify_step6_bundle", lambda where, names, sums, timeout:
                        retrain_swap.verify_bundle(where, names, sums, lambda paths: True))
    monkeypatch.setattr(retrain_swap, "ordering_from_value_scores",
                        lambda votes, _, size, real=retrain_swap.ordering_from_value_scores: real(votes, 5000, size))
    retrain.watcher.run_step = lambda number, params=None, *, _loop=None: step(number, params, _loop=_loop)
    # The live model: made by the same recipe, with the first 1,150 draws; the check holds back from 1,211 on.
    def live_model(count, change=lambda draws: draws):
        _, *parts = histories.split_history(change([row["draw"] for row in rows[:count]]))
        for name, part in zip(("old_train.json", "old_holdout.json"), parts):
            (root / name).write_bytes(histories.encode_history(part))
        for number in (3, 5):
            train(number, {"step2_apply": "on", "holdout_history": root / "old_holdout.json",
                           "lottery_data": root / "old_train.json"}, load_pinned("config.json").step5_record())
        shutil.rmtree(root / "diagnostics_outputs")
        retrain.old = retrain.live()

    from utils.step2_config import load_pinned
    retrain.live = lambda: {name: digest(root / name) for name in (MODEL, BINDING, SCORED, RECORD)}
    retrain.live_model = live_model
    live_model(1150)
    watcher_request(retrain, monkeypatch)
    retrain.votes = lambda: [json.loads(line) for line in Path(retrain.plan["log"]).read_text().splitlines()
                             ] if Path(retrain.plan["log"]).exists() else []
    retrain.clones = lambda: list(root.parent.glob("live_retrain_*"))
    retrain.steps = lambda: retrain.log.read_text().splitlines() if retrain.log.exists() else []
    return retrain


def look(case):
    dispatch._scan_watcher_requests(case.watcher)
    return watcher_records()[0]["launch"]


def assert_whole(case):
    record = json.loads(Path(RECORD).read_text())
    live = case.live()
    assert record["step5_identity"]["checkpoint_sha256"] == live[MODEL]
    assert record["data_context"]["training_input"]["file_sha256"] == live[SCORED]
    assert json.loads(Path(BINDING).read_text())["scored"] == live[SCORED]


TRAINED, FULL = ["3 clone", "5 clone"], ["3 clone", "5 clone", "6 live"]


def test_checked_retrain_goes_live_by_itself(checked, capsys):
    launch = look(checked)
    assert launch["outcome"] == "completed", launch
    assert checked.steps() == FULL                       # one training
    assert_whole(checked)
    assert all(new != old for new, old in zip(checked.live().values(), checked.old.values()))
    check = launch["check"]
    assert check["verdict"] == "not refused"
    assert check["totals"]["300"]["challenger_hits"] == 75
    assert check["totals"]["100"]["incumbent_hits"] == check["totals"]["100"]["challenger_hits"]
    assert check["totals"]["100"]["difference"] == 0
    assert check["last_held_back"] == ["2022-01-25", "midday"] and check["held_back_draws"] == 300
    assert "not known" in check["search"]
    assert dict(launch["promoted"]["files"]) == checked.live()
    assert not checked.clones()
    printed = capsys.readouterr().out
    assert "300-number pool 75 of 300, floor 75" in printed and "trained without the last 301 draws" in printed
    assert "better" not in printed and "improved" not in printed
    look(checked)
    assert checked.steps() == FULL


@pytest.mark.parametrize("hits,verdict", [(80, "not refused"), (74, "refused: broken")])
def test_reports_that_do_not_fit_on_the_live_disk_cost_no_retrain(checked, monkeypatch, caplog, hits, verdict):
    """[B128 c] The kept copy of the reports breaks off half way; the vote alone decides, and the record tells it."""
    real = shutil.copytree

    def copytree(source, target, *args, **more):
        if Path(target).name.startswith("training-"):
            Path(target).mkdir(parents=True)
            (Path(target) / "half.json").write_text("{")
            raise shutil.Error([("a report", "its copy", "[Errno 28] No space left on device")])  # the reason is cut
        return real(source, target, *args, **more)

    monkeypatch.setattr("agents.retrain_check.shutil.copytree", copytree)
    checked.plan["hits"] = hits
    launch = look(checked)
    check = launch["check"]
    assert check["verdict"] == verdict
    assert (launch["outcome"] == "completed") == (checked.live() != checked.old) == (verdict == "not refused")
    assert checked.steps() == (FULL if verdict == "not refused" else TRAINED)
    assert check["training_reports"] is None and "[Errno 28]" in check["training_reports_lost"]
    assert "reports could not be kept" in caplog.text
    assert not list(Path("watcher_trigger_approvals").glob("training-*")) and not checked.clones()


def test_reports_that_do_not_fit_in_the_live_folder_do_not_stop_the_new_model(checked, monkeypatch, caplog):
    """[B128 c] The kernel itself cuts the large report off, in the copy into the live folder only."""
    import resource

    live, real = Path.cwd() / "diagnostics_outputs", shutil.copytree
    live.mkdir()
    (live / "neural_net_diagnostics.json").write_text('{"of": "an earlier training"}')

    def leave_reports(_context):
        write("diagnostics_outputs/neural_net_diagnostics.json", {"long": "x" * 200_000})
        Path("diagnostics_outputs/run").mkdir()
        write("diagnostics_outputs/run/large.json", {"long": "y" * 200_000})

    def copytree(source, target, *args, **more):
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        if Path(target) == live:
            resource.setrlimit(resource.RLIMIT_FSIZE, (100_000, hard))
        try:
            return real(source, target, *args, **more)
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))

    checked.step5_fault = leave_reports
    monkeypatch.setattr("agents.retrain_check.shutil.copytree", copytree)
    launch = look(checked)
    assert launch["outcome"] == "completed" and checked.steps() == FULL         # live, and the next prediction made
    assert checked.live() != checked.old and not checked.clones()
    assert_whole(checked)
    aside = launch["promoted"]["live_reports_set_aside"]["neural_net_diagnostics.json"]
    assert json.loads((live / aside).read_text()) == {"of": "an earlier training"}
    assert sorted(str(path.relative_to(live)) for path in live.rglob("*") if path.is_file()) == [
        aside, "compare_models_summary_latest.json"]    # what fits is there; nothing cut off, nothing old in its place
    assert launch["promoted"]["live_reports_missing"] == ["neural_net_diagnostics.json", "run/large.json"]
    assert "run/large.json" in caplog.text
    assert launch["promoted"]["live_reports_error"].startswith("[Errno 27] File too large; ")   # in front of folder names
    kept, = Path("watcher_trigger_approvals").glob("training-*")
    assert len(json.loads((kept / "neural_net_diagnostics.json").read_text())["long"]) == 200_000


POINTER, WINNER, CANONICAL = "compare_models_summary_latest.json", "catboost_diagnostics.json", "training_diagnostics.json"


def reports_of(run):
    """The three files of one training that Chapter 14's readers open in diagnostics_outputs/."""
    report = {"model_type": "catboost", "diagnostics_run_id": run, "diagnosis": {"severity": "critical", "issues": [run]},
              "training_summary": {"rounds_captured": 100, "best_val_round": 1, "final_train_loss": 0.1, "final_val_loss": 0.9}}
    return {POINTER: {"run_id": run, "diagnostics_run_id": run, "models": {"catboost": {}},
                      "winner_best_effort": {"model_type": "catboost"}}, WINNER: report, CANONICAL: report}


@pytest.mark.parametrize("lost", [(POINTER, WINNER, CANONICAL), (WINNER, CANONICAL), (POINTER,), (POINTER, CANONICAL), None])
@pytest.mark.parametrize("rename_works", [True, False])
def test_an_earlier_report_is_not_read_as_the_new_models(checked, monkeypatch, lost, rename_works):
    """X-B128C-CURVES R1 Q3: all old; new pointer and old report; the reverse; a training that left no reports (None).
    In every case the new model goes live and Step 6 runs once."""
    from agents import retrain_check
    from diagnostics_llm_analyzer import build_diagnostics_prompt
    from training_health_check import check_training_health

    live = Path.cwd() / "diagnostics_outputs"
    live.mkdir()
    for name, body in reports_of("run-A").items():
        write(live / name, body)
    before = {name: (live / name).read_bytes() for name in reports_of("run-A")}

    def leave_reports(_context):
        for name, body in reports_of("run-B").items():
            write(f"diagnostics_outputs/{name}", body)
        if lost is None:
            shutil.rmtree("diagnostics_outputs")
    checked.step5_fault = leave_reports
    whole, rename = retrain_check._copy_whole, os.replace

    def copy_whole(source, target):
        if Path(target).name in (lost or ()):
            raise OSError(28, "No space left on device", str(target))
        return whole(source, target)

    def replace(source, target):
        if ".before-" in Path(target).name and Path(target).parent == live and not rename_works:
            raise OSError(5, "Input/output error", str(target))
        return rename(source, target)
    monkeypatch.setattr(retrain_check, "_copy_whole", copy_whole)
    monkeypatch.setattr(retrain_check.os, "replace", replace)
    launch = look(checked)
    assert launch["outcome"] == "completed" and checked.steps() == FULL and checked.live() != checked.old
    gone, row = lost or tuple(before), launch["promoted"]
    assert set(row["live_reports_set_aside"]) == set(gone) and row["live_reports_missing"] == sorted(lost or ())
    assert row["live_reports_error"].startswith("[Errno 28] No space left on device; " if lost else "this training left no")
    if not rename_works:                    # then the record says which old names are still there, and nothing else changes
        assert all("STILL THERE" in why and "[Errno 5]" in why for why in row["live_reports_set_aside"].values())
        return
    for name in gone:                       # moved, with its bytes
        assert (live / row["live_reports_set_aside"][name]).read_bytes() == before[name] and not (live / name).exists()
    canonical = str(live / CANONICAL)
    for ask in ({}, {"binding_run_id": "run-B"}, {"expected_run_id": "run-B"}):    # the command line; WATCHER; a named run
        health = check_training_health(canonical, grading_rules="fixed", **ask)
        assert "run-A" not in json.dumps(health), ask
        assert health["severity"] == "absent" or health["freshness"]["report_run_id"] == "run-B"
    assert "run-A" not in build_diagnostics_prompt(canonical, prompt_fields="report")


@pytest.mark.parametrize("left_out", [("xgboost_diagnostics.json",), (WINNER,), (POINTER, WINNER, CANONICAL), ()])
def test_a_report_that_the_training_did_not_leave_is_not_read_from_the_earlier_run(checked, left_out):
    """[B128 c, s885a GAP 1] Every copy works, but the training left no report for one family; none for the pointer's
    winner; only a compare summary. The last case left them all: then the record says nothing."""
    from diagnostics_llm_analyzer import build_diagnostics_prompt
    from training_health_check import check_training_health

    def of(run):
        files = reports_of(run)
        files[POINTER]["models"]["xgboost"] = {}
        return dict(files, **{"xgboost_diagnostics.json": dict(files[WINNER], model_type="xgboost")})
    live = Path.cwd() / "diagnostics_outputs"
    live.mkdir()
    for name, body in of("run-A").items():
        write(live / name, body)
    before = {name: (live / name).read_bytes() for name in left_out}

    def leave_reports(_context):
        Path("diagnostics_outputs", POINTER).unlink()
        write("diagnostics_outputs/compare_models_summary_S88_2.json", {})
        for name, body in of("run-B").items():
            if name not in left_out and len(left_out) < 3:
                write(f"diagnostics_outputs/{name}", body)
    checked.step5_fault = leave_reports
    launch = look(checked)
    assert launch["outcome"] == "completed" and checked.steps() == FULL and checked.live() != checked.old
    canonical = str(live / CANONICAL)
    for ask in ({}, {"binding_run_id": "run-B"}, {"expected_run_id": "run-B"}):
        assert "run-A" not in json.dumps(check_training_health(canonical, grading_rules="fixed", **ask)), ask
    assert "run-A" not in build_diagnostics_prompt(canonical, prompt_fields="report")
    row = launch["promoted"]
    if not left_out:
        assert not [key for key in row if key.startswith("live_reports")]
        return
    aside = row["live_reports_set_aside"]
    assert set(aside) >= set(left_out) and row["live_reports_missing"] == []
    assert row["live_reports_error"] == "this training left no such reports"
    for name in left_out:
        assert (live / aside[name]).read_bytes() == before[name] and not (live / name).exists()


@pytest.mark.parametrize("hits,voted,words", [(74, 700, "refused: broken"), (80, 299, "Only 299")])
def test_refused_or_undecided_keeps_live(checked, hits, voted, words):
    checked.plan.update(hits=hits, voted=voted)
    launch = look(checked)
    assert words in launch["reason"]
    assert launch["outcome"] == "failed"
    assert checked.steps() == TRAINED
    assert checked.live() == checked.old and not checked.clones()
    if hits == 74:
        assert launch["check"]["totals"]["300"]["challenger_hits"] == 74
    state = approval_state()
    assert [n["code"] for n in state["notices"]] == ["RETRAIN_REFUSED"]
    assert state["limits"]["global"]["streak"] == 1


@pytest.mark.parametrize("change,why", [
    ("not-kept", "the live model's recipe is not kept"),
    ("step5-setting", "the recipe has changed since the live model was made"),
    ("damaged-record", "the live model's record cannot be read"),
    ("other-pin", "pin"),
    ("clone", "the clone was not made: disk full"),
])
def test_no_comparison_possible_keeps_live(checked, monkeypatch, change, why):
    from agents import retrain_check
    from agents import watcher_trigger_approval as approval

    record = Path(RECORD).read_bytes()
    manifest = checked.manifest_dir / "reinforcement.json"
    settings = manifest.read_bytes()
    pin = Path("config.json").read_bytes()
    make_clone = retrain_check._make_clone
    if change == "not-kept":
        kept = json.loads(record)
        del kept["data_context"]["retrain_recipe"]
        write(RECORD, kept)
    elif change == "damaged-record":
        Path(RECORD).write_text("{")
    elif change == "other-pin":
        write("config.json", {"another": "choice"})
    elif change == "clone":
        def full(source, clone):
            raise OSError("the clone was not made: disk full")
        monkeypatch.setattr(retrain_check, "_make_clone", full)
    else:
        write(manifest, {"default_params": dict(json.loads(settings)["default_params"], trials=21)})
    before = checked.live()
    launch = look(checked)
    assert launch["outcome"] == "prevented"
    assert "No comparison at 100 numbers was possible: " in launch["reason"] and why in launch["reason"]
    assert launch["reason"].endswith("Nothing was trained; the live model stays.")
    notice, = approval_state()["notices"]
    assert notice["code"] == "RETRAIN_REFUSED" and why in notice["detail"]
    assert "--approve" not in notice["action"]
    # The same request is not taken up again, also when the cause is gone.
    assert checked.live() == before
    Path(RECORD).write_bytes(record)
    manifest.write_bytes(settings)
    Path("config.json").write_bytes(pin)
    monkeypatch.setattr(retrain_check, "_make_clone", make_clone)
    look(checked)
    assert len(approval_state()["notices"]) == 1
    assert not checked.steps() and checked.live() == checked.old and not checked.clones()
    assert not Path(approval.APPROVAL_REQUEST_FILE).exists()


@pytest.mark.parametrize("hits", [75, 74])
def test_without_a_live_model_the_floor_alone_decides(checked, hits):
    from agents import watcher_trigger_approval as approval

    Path(RECORD).unlink()
    Path(MODEL).unlink()
    checked.plan["hits"] = hits
    launch = look(checked)
    check = launch["check"]
    assert [vote[0] for vote in checked.votes()] == ["new"] and check["live_model"] is None
    assert check["totals"]["300"]["challenger_hits"] == hits
    assert check["totals"]["100"]["incumbent_hits"] is check["totals"]["100"]["difference"] is None
    assert "no live model to compare with" in check["reason"]
    assert not Path(approval.APPROVAL_REQUEST_FILE).exists() and not checked.clones()
    if hits == 75:
        assert launch["outcome"] == "completed" and checked.steps() == FULL
        assert_whole(checked)
        assert not approval_state()["notices"]
    else:
        assert launch["outcome"] == "failed" and checked.steps() == TRAINED and not Path(RECORD).exists()
        notice, = approval_state()["notices"]
        assert notice["code"] == "RETRAIN_REFUSED" and notice["detail"].endswith("no model goes live")


@pytest.mark.parametrize("name", ["best_model.cbm", "best_model.pt", "best_model.pth", "best_model.txt",
                                  "best_model.json"])
def test_model_without_its_record_is_a_live_model_that_cannot_be_compared(checked, name):
    """Step 5 by hand that was cut off can leave this. The new model would pass the floor."""
    Path(RECORD).unlink()
    Path(MODEL).rename(Path(MODEL).with_name(name))
    folder = lambda: {path.name: digest(path) for path in Path(MODEL).parent.iterdir()}
    before, rows = folder(), digest(SCORED)
    launch = look(checked)
    look(checked)
    assert launch["outcome"] == "prevented" and launch["reason"].endswith(
        "No comparison at 100 numbers was possible: the live model's record is missing. "
        "Nothing was trained; the live model stays.")
    notice, = approval_state()["notices"]
    assert notice["code"] == "RETRAIN_REFUSED" and "the live model's record is missing" in notice["detail"]
    assert not checked.steps() and not checked.votes() and not checked.clones()
    assert list(before) == [name] and folder() == before and digest(SCORED) == rows


def test_live_model_that_ends_at_the_first_held_back_draw_is_compared(checked):
    checked.live_model(1210)        # the check holds back from draw 1,211 on
    check = look(checked)["check"]
    assert check["verdict"] == "not refused" and [vote[0] for vote in checked.votes()] == ["live", "new"]
    assert check["live_model"]["made_with_draws"] == check["new_model"]["made_with_draws"] == 1210


@pytest.mark.parametrize("new,live,verdict", [(80, 90, "not refused"), (80, 91, "refused: worse"),
                                              (75, 0, "not refused"), (74, 0, "refused: broken")])
def test_live_model_that_has_not_seen_them_is_compared(checked, new, live, verdict):
    checked.plan.update(hits=new, live_hits=live)
    old = checked.old
    launch = look(checked)
    check = launch["check"]
    assert check["verdict"] == verdict
    for k in ("20", "100", "300"):
        assert (check["totals"][k]["challenger_hits"], check["totals"][k]["incumbent_hits"]) == (new, live)
    assert f"300-number pool {new} of 300, floor 75; 100-number pool {new}, live model {live}" in check["reason"]
    # Two models, the live one first, each with its own rows and folder; every other argument is the same.
    votes = checked.votes()
    assert [vote[0] for vote in votes] == ["live", "new"] and votes[0][1] != votes[1][1]
    own = ("--expect-sidecar-sha256", "--expect-checkpoint-sha256", "--out-dir")
    first, second = ([value for at, value in enumerate(vote[2]) if vote[2][at - 1] not in own] for vote in votes)
    assert first == second
    assert check["live_model"]["files"] == {"model": old[MODEL], "binding": old[BINDING], "scored": old[SCORED],
                                            "sidecar": old[RECORD]}
    assert (check["live_model"]["made_with_draws"], check["new_model"]["made_with_draws"]) == (1150, 1210)
    assert (checked.live() == old) == (verdict != "not refused")
    # The scores of the training outlive the clone, also after a refusal.
    kept = Path("watcher_trigger_approvals") / check["training_reports"]
    assert json.loads((kept / "compare_models_summary_latest.json").read_text())["models"]


@pytest.mark.parametrize("fault,why", [
    ("one-draw", "the live model was made with the first 1211 draws of the file and the held-back draws start after "
                 "draw 1210, so it has seen 1 of them"),
    ("all-draws", "so it has seen 301 of them"),
    ("other-draws", "are not the beginning of today's file"),
    ("no-window", "does not say up to which draw"),
    ("vote", "for the live model: "), ("few-votes", "Only 299"), ("rows", "sidecar does not bind the scored rows")])
def test_live_model_that_cannot_be_compared_stays(checked, fault, why):
    if fault in ("one-draw", "all-draws"):
        checked.live_model(1211 if fault == "one-draw" else 1511)
    elif fault == "other-draws":
        checked.live_model(1150, lambda draws: [*draws[:7], 999, *draws[8:]])
    elif fault == "no-window":
        record = json.loads(Path(RECORD).read_text())
        del record["data_context"]["holdout_window"]["end_draw"]
        write(RECORD, record)
    elif fault == "rows":
        write(SCORED, [{"seed": 2}])
    else:
        checked.plan["live_voted"] = 299 if fault == "few-votes" else "no number"
    old = checked.live()
    launch = look(checked)
    look(checked)
    assert why in launch["reason"] and launch["reason"].rstrip(".").endswith("the live model stays")
    notice, = approval_state()["notices"]
    assert notice["code"] == "RETRAIN_REFUSED" and why in notice["detail"]
    assert not checked.steps() and checked.live() == old and not checked.clones()     # no training is spent


def test_step6_and_the_next_retrain_accept_the_model_that_went_live(checked, monkeypatch):
    """Its history ends 301 draws before the dataset does. 50 draws later it is a live model that has
    not seen the held-back draws, and the second retrain is decided by both rules."""
    import datetime

    from agents import watcher_trigger_approval as approval
    from prediction_generator import _w2_input_identity

    assert look(checked)["outcome"] == "completed"
    scored = json.loads(Path(SCORED).read_text())
    seal = _w2_input_identity(scored, Path(RECORD), 1511, SCORED)
    assert (seal["model_label_end_draw"], seal["model_label_end_field"]) == (1210, "holdout_window")
    assert seal["training_input_binding"]["binding"] == "training_input"
    with pytest.raises(ValueError, match="may have seen the target"):
        _w2_input_identity(scored, Path(RECORD), 1209, SCORED)

    rows = json.loads(checked.dataset.read_text())
    rows.insert(-1, {"date": "2022-01-25", "session": "evening", "draw": 6})      # it stands before the midday
    for i in range(49):
        day = str(datetime.date(2022, 1, 26) + datetime.timedelta(days=i // 2))
        rows.insert(len(rows) - i % 2, {"date": day, "session": ("midday", "evening")[i % 2], "draw": i})
    raw = json.dumps(rows).encode()
    sha = hashlib.sha256(raw).hexdigest()
    vid = f"daily3-20240111T000000000000Z-{sha[:12]}"
    checked.dataset = checked.workspace / f"{vid}.json"
    checked.dataset.write_bytes(raw)
    snapshot = checked.workspace / "snapshot2.json"
    write(snapshot, dict(manifest_schema_version=1, version_id=vid, filename=checked.dataset.name, sha256=sha,
                         size_bytes=len(raw), record_count=len(rows)))
    target = {"date": "2022-02-19", "session": "midday"}
    checked.request["retrain_grade"] = {"snapshot_pointer": {"path": str(snapshot), "sha256": digest(snapshot)},
                                        "version_id": vid, "dataset_sha256": sha, "target": target}
    checked.request["request_id"] = "second"
    checked.plan.update(dataset_sha256=sha, hits=80, live_hits=91)
    monkeypatch.setattr(approval, "_limits", lambda policies: (3, 0))       # the pause is not what is tested
    first = checked.live()
    read = approval.read_authority(Path("."))["grades"]
    watcher_request(checked, monkeypatch)
    now = approval.read_authority(Path("."))
    monkeypatch.setattr(approval, "read_authority", lambda root, request=None: dict(
        now, current=dict(now["current"], cycle_id="cycle-2"), grades=[*read, dict(now["grades"][0], cycle_id="cycle-2")]))
    for path in Path("watcher_trigger_approvals/requests").iterdir():
        path.unlink()
    approval.write_bound(checked.workspace, dict(checked.request, evaluation={
        "should_trigger": True, "action": "learning_loop"}),
        {"provenance": "accepted", "evidence": dict(now["grades"][0], cycle_id="cycle-2")}, checked.settings)
    look(checked)
    check = watcher_records()[1]["launch"]["check"]
    assert check["verdict"] == "refused: worse" and checked.live() == first
    assert check["live_model"]["files"]["model"] == first[MODEL]
    assert (check["live_model"]["made_with_draws"], check["new_model"]["made_with_draws"]) == (1210, 1260)


def test_uncommitted_live_program_starts_no_training(checked, monkeypatch):
    from agents import retrain_check

    real = retrain_check._make_clone

    def committed(source, clone):
        real(source, clone)
        (clone / "survivor_scorer.py").write_text("the committed text")

    monkeypatch.setattr(retrain_check, "_make_clone", committed)
    launch = look(checked)
    look(checked)
    assert "Nothing was trained" in json.dumps([launch, approval_state()["notices"]])
    assert not checked.steps() and checked.live() == checked.old and not checked.clones()


@pytest.mark.parametrize("after,seen", [(1, TRAINED[:1]), (2, TRAINED)])
def test_stop_between_parts_keeps_live(checked, after, seen):
    real = checked.watcher.run_step

    def step(*args, **kwargs):
        result = real(*args, **kwargs)
        if len(checked.steps()) == after:
            (checked.workspace / "relative_halt").touch()     # a relative stop file, WATCHER is in the clone
        return result

    checked.watcher.run_step = step
    launch = look(checked)
    assert checked.steps() == seen and "HALTED" in launch["reason"]
    assert checked.live() == checked.old and not checked.clones()


@pytest.mark.parametrize("part", ["clone", "live vote", "training", "new vote", "PROMOTING", "copy1", "copy2", "copy3",
                                  "copy4", "PROMOTED", "removed", "STEP6"])
def test_kill_in_each_part_then_second_start(checked, monkeypatch, part):
    import os
    import signal

    from agents import retrain_check, watcher_loop

    def die_after(real, when):
        seen = []

        def call(*args, **kwargs):
            result = real(*args, **kwargs)
            seen.append(args)
            if when(seen):
                os.kill(os.getpid(), signal.SIGKILL)
            return result
        return call

    with monkeypatch.context() as patch:
        if part == "clone":
            patch.setattr(retrain_check, "_make_clone", die_after(retrain_check._make_clone, bool))
        elif part == "training":
            patch.setattr(checked.watcher, "run_step", die_after(checked.watcher.run_step,
                                                                  lambda seen: len(checked.steps()) == 2))
        elif part.endswith("vote"):
            patch.setattr(watcher_loop.ChildJournal, "started", die_after(
                watcher_loop.ChildJournal.started,
                lambda seen: sum(args[2] != 99999999 for args in seen) == (1 if part == "live vote" else 2)))
        elif part.startswith("copy"):
            patch.setattr(retrain_check.os, "replace", die_after(os.replace, lambda seen: sum(
                str(args[0]).endswith(".promote") for args in seen) == int(part[4:])))
        else:
            event = "REMOVED" if part == "removed" else part
            patch.setattr(retrain_check, "append_jsonl", die_after(
                retrain_check.append_jsonl, lambda seen: seen[-1][1]["event"] == event))
        pid = os.fork()
        if pid == 0:
            try:
                dispatch._scan_watcher_requests(checked.watcher)
            finally:
                os._exit(2)
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == -signal.SIGKILL
    torn = checked.live()
    if part in ("PROMOTING", "copy1", "copy2", "copy3"):    # the record goes live last
        assert torn[RECORD] == checked.old[RECORD]
    live = part not in ("clone", "live vote", "training", "new vote")
    if not live:
        assert torn == checked.old
    if part == "PROMOTING" or part.startswith("copy"):    # also with the switch back at the person
        checked.settings["trigger_approver"]["retrain"] = "person"
        write("watcher_policies.json", checked.settings)
    if part.endswith("vote"):
        import time
        time.sleep(1)       # the harness child outlives its parent; it must be gone first
    launch = look(checked)
    look(checked)
    assert not checked.clones()
    if part == "clone":     # nothing had started: the kept approval runs again, whole
        assert launch["outcome"] == "completed" and checked.steps() == FULL
    elif live:
        journal, = Path("watcher_trigger_approvals").glob("swap-*.jsonl")
        want, = [row["files"] for row in map(json.loads, journal.read_text().splitlines())
                 if row["event"] == "PROMOTING"]
        assert checked.live() == dict(want) != checked.old
        assert launch["check"]["verdict"] == "not refused" and dict(launch["promoted"]["files"]) == dict(want)
        assert checked.steps() == FULL
        assert launch["outcome"] == ("interrupted" if part == "STEP6" else "completed"), launch
        assert approval_state()["limits"]["global"]["streak"] == 1
        if part != "STEP6":
            assert json.loads(Path("prediction.txt").read_text())["model"] == checked.live()[MODEL]
    else:
        assert checked.live() == checked.old and checked.steps() == ([] if part == "live vote" else TRAINED)
    assert_whole(checked)
    assert not leftovers()


def leftovers():
    return [str(path) for path in Path(".").rglob(".*") if path.suffix in (".promote", ".before")]


def killed(case, monkeypatch, module, name, when):
    """One look in a child process that dies right after the first call of module.name that `when` picks."""
    import os
    import signal

    real = getattr(module, name)

    def call(*args, **kwargs):
        result = real(*args, **kwargs)
        if when(args):
            os.kill(os.getpid(), signal.SIGKILL)
        return result

    pid = os.fork()
    if pid == 0:
        try:
            monkeypatch.setattr(module, name, call)
            dispatch._scan_watcher_requests(case.watcher)
        finally:
            os._exit(2)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == -signal.SIGKILL


def test_the_judged_bytes_go_live(checked, monkeypatch):
    """Trained without the last 301 draws, judged on the last 300, and live byte for byte."""
    from agents import retrain_check
    from utils import dataset_histories as histories

    judged, real = [], retrain_check._orderings

    def orderings(hook, clone, *args):
        result = real(hook, clone, *args)
        judged.append({name: digest(clone / name) for name in (MODEL, BINDING, SCORED, RECORD)})
        return result

    monkeypatch.setattr(retrain_check, "_orderings", orderings)
    launch = look(checked)
    assert judged == [checked.old, checked.live()] and judged[0] != judged[1]
    check, live = launch["check"], checked.live()
    assert check["new_model"]["files"] == {"model": live[MODEL], "binding": live[BINDING], "scored": live[SCORED],
                                           "sidecar": live[RECORD]}
    draws = [row["draw"] for row in json.loads(checked.dataset.read_text())]
    want = [hashlib.sha256(histories.encode_history(part)).hexdigest() for part in histories.split_history(draws, 301)[1:]]
    data = json.loads(Path(RECORD).read_text())["data_context"]
    assert [data[key]["file_sha256"] for key in ("lottery_data", "holdout_data")] == want
    assert [check["histories"][part] for part in ("train", "holdout")] == want


@pytest.mark.parametrize("name", [MODEL, BINDING, SCORED, RECORD])
def test_a_file_changed_after_the_vote_does_not_go_live(checked, monkeypatch, name):
    from agents import retrain_check

    real = retrain_check._orderings

    def orderings(hook, clone, *args):
        result = real(hook, clone, *args)
        if args[-1] == "new":
            (clone / name).write_bytes((clone / name).read_bytes() + b" ")
        return result

    monkeypatch.setattr(retrain_check, "_orderings", orderings)
    launch = look(checked)
    assert "bundle digest mismatch" in launch["reason"] and launch["reason"].endswith("the live model stays")
    assert checked.live() == checked.old and not checked.clones()


@pytest.mark.parametrize("fault,why", [
    ("recipe", "another recipe"), ("lottery_data", "not trained on the train history"),
    ("holdout_data", "not trained on the holdout history"), ("votes", "no vote for"),
    ("missing", "not one for each draw"), ("doubled", "not one for each draw"), ("other-row", "no vote for")])
def test_what_was_trained_and_voted_is_checked(checked, fault, why):
    if fault == "votes":
        checked.plan["dataset_sha256"] = "0" * 64
    elif fault in ("missing", "doubled", "other-row"):
        checked.plan["new_fault"] = fault
    elif fault == "recipe":
        checked.step5_fault = lambda data: data.update(retrain_recipe="0" * 64)
    else:
        checked.step5_fault = lambda data: data[fault].update(file_sha256="0" * 64)
    launch = look(checked)
    assert why in launch["reason"] and "the live model stays" in launch["reason"]
    assert checked.live() == checked.old and checked.steps() == TRAINED and not checked.clones()


@pytest.mark.parametrize("fault", ["full-1", "full-3", "full-6", "full-8", "too-small", "damaged"])
def test_fault_before_the_first_replacing_leaves_the_old_model_whole(checked, monkeypatch, fault):
    from agents import retrain_check

    real, seen = retrain_check.shutil.copyfile, []

    def copyfile(source, target, **more):
        if str(target).endswith((".promote", ".before")):
            seen.append(target)
            if fault.startswith("full") and len(seen) == int(fault[5:]):
                Path(target).write_bytes(b"cut")
                raise OSError(28, "No space left on device")
            if fault == "damaged" and str(target).endswith(".json.promote"):
                return Path(target).write_bytes(b"damaged")
        return real(source, target, **more)

    monkeypatch.setattr(retrain_check.shutil, "copyfile", copyfile)
    if fault == "too-small":
        monkeypatch.setattr(retrain_check.shutil, "disk_usage", lambda path: SimpleNamespace(free=10))
    launch = look(checked)
    assert (not seen) == (fault == "too-small")
    assert launch["reason"].endswith("the live model stays")
    look(checked)
    assert checked.live() == checked.old and not checked.clones() and not leftovers()
    assert checked.steps() == TRAINED
    assert [row["code"] for row in approval_state()["notices"]] == ["RETRAIN_REFUSED"]


@pytest.mark.parametrize("at", [1, 2, 3, 4])
@pytest.mark.parametrize("back", [True, False])
def test_failed_replacing_is_put_back_or_told_as_unfinished(checked, monkeypatch, at, back):
    from agents import retrain_check

    real, seen = retrain_check.os.replace, []

    def replace(source, target):
        if str(source).endswith(".promote"):
            seen.append(source)
            if len(seen) == at:
                raise OSError(5, "made-up disk error")
        if str(source).endswith(".before") and not back:
            raise OSError(5, "made-up disk error")
        return real(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(retrain_check.os, "replace", replace)
        launch = look(checked)
    if back or at == 1:
        assert checked.live() == checked.old and not checked.clones() and not leftovers()
        assert launch["reason"].startswith("RETRAIN_REFUSED") and launch["reason"].endswith("the live model stays")
        return
    assert launch["reason"].startswith("RETRAIN_PROMOTION_UNFINISHED")
    assert f"{at - 1} of 4 live files are new" in launch["reason"]
    assert "the live model stays" not in json.dumps([launch, approval_state()["notices"]])
    launch = look(checked)              # the disk works again
    assert launch["outcome"] == "completed" and dict(launch["promoted"]["files"]) == checked.live()
    assert checked.steps() == FULL and not checked.clones() and not leftovers()
    assert [row["code"] for row in approval_state()["notices"]] == ["RETRAIN_PROMOTION_UNFINISHED"]


def test_clone_damaged_after_a_kill_puts_the_old_model_back(checked, monkeypatch):
    from agents import retrain_check

    killed(checked, monkeypatch, retrain_check.os, "replace", lambda args: str(args[0]).endswith(".promote"))
    assert checked.live() != checked.old
    clone, = checked.clones()
    for path in [clone / SCORED, Path(f".{SCORED}.promote")]:
        path.write_bytes(b"damaged on disk")
    for _ in range(2):
        look(checked)
    assert checked.live() == checked.old and not checked.clones() and not leftovers()
    notice, = approval_state()["notices"]
    assert notice["code"] == "RETRAIN_REFUSED" and notice["detail"].endswith("the live model stays")
    assert checked.steps() == TRAINED


def test_disk_full_at_the_last_line_says_the_new_model_stands(checked, monkeypatch):
    from agents import retrain_check

    real = retrain_check.append_jsonl

    def append(path, row):
        if row["event"] == "PROMOTED":
            raise OSError(28, "No space left on device")
        real(path, row)

    with monkeypatch.context() as patch:
        patch.setattr(retrain_check, "append_jsonl", append)
        launch = look(checked)
    assert "the new model stands whole" in launch["reason"] and "stays" not in launch["reason"]
    assert_whole(checked)
    assert checked.live() != checked.old and checked.steps() == TRAINED
    assert look(checked)["outcome"] == "completed" and checked.steps() == FULL


@pytest.mark.parametrize("at", ["PROMOTING", "copy1"])
@pytest.mark.parametrize("made", ["whole", "scored-only"])
def test_newer_live_model_is_not_overwritten(checked, monkeypatch, at, made):
    from agents import retrain_check

    if at == "copy1":
        killed(checked, monkeypatch, retrain_check.os, "replace", lambda args: str(args[0]).endswith(".promote"))
    else:
        killed(checked, monkeypatch, retrain_check, "append_jsonl", lambda args: args[1]["event"] == "PROMOTING")
    write("later.json", [9, 9, 9])
    later = {"step2_apply": "on", "holdout_history": "later.json", "lottery_data": "later.json"}
    for number in (3, 5) if made == "whole" else (3,):
        checked.watcher.run_step(number, later)
    newer = checked.live()
    if made == "scored-only":           # the old model stands beside the newer rows, as without the retrain
        newer[MODEL] = checked.old[MODEL]
    for _ in range(3):
        look(checked)
    assert checked.live() == newer and not checked.clones() and not leftovers()
    notice, = approval_state()["notices"]
    assert notice["code"] == "RETRAIN_REFUSED" and "newer live files stay" in notice["detail"]
    assert SCORED in notice["detail"].split("The newer live files")[0]
    assert ("Step 6 refuses the folder" in notice["detail"]) == (made == "scored-only")
    assert "6 live" not in checked.steps()
    assert not retrain_check.unfinished("watcher_trigger_approvals")    # REFUSED closes the promotion


def test_rows_made_by_hand_beside_this_retrains_record_are_told_as_mixed(checked, monkeypatch):
    from agents import retrain_check

    seen = []
    killed(checked, monkeypatch, retrain_check.os, "replace",
           lambda args: str(args[0]).endswith(".promote") and (seen.append(1) or len(seen) == 4))
    write("later.json", [9, 9, 9])
    checked.watcher.run_step(3, {"step2_apply": "on", "holdout_history": "later.json"})
    for _ in range(2):
        look(checked)
    notice, = approval_state()["notices"]
    assert "the live folder is mixed" in notice["detail"] and SCORED in notice["detail"]
    assert "Step 6 refuses the folder. Step 5 by hand" in notice["detail"]
    assert "does not go live" not in notice["detail"] and "6 live" not in checked.steps()
    assert notice["detail"] in watcher_records()[0]["launch"]["reason"]


def test_model_made_right_before_the_first_rename_stays(checked, monkeypatch):
    from agents import retrain_check

    real, calls = retrain_check._copy_beside, []

    def copy(*args):
        real(*args)
        calls.append(1)
        if len(calls) == 2:
            record = json.loads(Path(RECORD).read_text())
            write(RECORD, dict(record, made="by hand"))
            checked.old = checked.live()

    monkeypatch.setattr(retrain_check, "_copy_beside", copy)
    assert "right before going live; the live model stays" in look(checked)["reason"]
    assert checked.live() == checked.old and not checked.clones() and not leftovers()


@pytest.mark.parametrize("killed_first", [False, True])
@pytest.mark.parametrize("how", ["raises", "refused", "fails"])
def test_step6_that_does_not_run_is_told_once(checked, monkeypatch, how, killed_first):
    from agents import retrain_check

    if killed_first:
        killed(checked, monkeypatch, retrain_check, "append_jsonl", lambda args: args[1]["event"] == "PROMOTED")
    real, tries = checked.watcher.run_step, []

    def step(number, params=None, *, _loop=None):
        if number != 6:
            return real(number, params, _loop=_loop)
        tries.append(1)
        if how == "raises":
            raise RuntimeError("made-up reason")
        if how == "fails":
            key = _loop.intent(6, ["synthetic"])
            _loop.started(key, 99999999)
            _loop.ended(key, 1)
        return {"success": False, "error": "made-up reason"}

    checked.watcher.run_step = step
    for _ in range(3):
        launch = look(checked)
    words = "Step 6 failed" if how == "fails" else "Step 6 did not start"
    notice, = approval_state()["notices"]
    for text in (notice["detail"], launch["reason"]):
        assert f"the new model is live, but {words}" in text and "made-up reason" in text
    assert len(tries) == (1 if how == "fails" else 3)
    assert_whole(checked)
    checked.watcher.run_step = real
    launch = look(checked)
    if how != "fails":
        assert checked.steps() == FULL and launch["outcome"] == "completed"
        assert launch["reason"] == "the new model is live and Step 6 ran at a later look"
    assert len(approval_state()["notices"]) == 1


@pytest.mark.parametrize("person", [False, True])
def test_no_second_retrain_starts_while_one_is_going_live(checked, monkeypatch, person):
    from agents import retrain_check
    from agents import watcher_trigger_approval as approval

    real, seen = retrain_check.os.replace, []

    def replace(source, target):
        if str(source).endswith(".promote"):
            seen.append(1)
        if (len(seen) >= 3 and str(source).endswith(".promote")) or str(source).endswith(".before"):
            raise OSError(5, "made-up disk error")
        return real(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(retrain_check.os, "replace", replace)
        look(checked)
        half = checked.live()
        if person:
            with pytest.raises(dispatch.RetrainHalted, match="Another retrain is still going live"):
                dispatch.dispatch_learning_loop(checked.watcher, "steps_3_5_6", _person_approval=True)
        else:
            authority = approval.read_authority(Path("."))
            grade = dict(authority["grades"][0], cycle_id="cycle-2", draw_id="2022-01-26:midday")
            patch.setattr(approval, "read_authority", lambda root, request=None: {
                "grades": [authority["grades"][0], grade], "charges": [],
                "current": dict(authority["current"], cycle_id="cycle-2", draw_id="2022-01-26:midday")})
            approval.write_bound(checked.workspace, dict(checked.request, request_id="second", evaluation={
                "should_trigger": True, "action": "learning_loop"}),
                {"provenance": "accepted", "evidence": grade}, checked.settings)
            for _ in range(2):
                look(checked)
            first, second = watcher_records()
            assert second["outcome"] == "pending" and second["reason"] == "RETRAIN_PROMOTION_UNFINISHED"
            assert [row["code"] for row in approval_state()["notices"]] == ["RETRAIN_PROMOTION_UNFINISHED"] * 2
        assert checked.steps() == TRAINED and checked.live() == half and leftovers() and checked.clones()
        patch.setattr(retrain_check.os, "replace", real)
        look(checked)
        assert not retrain_check.going_live("watcher_trigger_approvals")
        assert_whole(checked)
        assert checked.steps()[:3] == FULL
        if not person:              # the disk works again: the second one is no longer held for this
            assert watcher_records()[1]["reason"] != "RETRAIN_PROMOTION_UNFINISHED"


@pytest.mark.parametrize("at", ["training", "COPIES", "REFUSED"])
def test_retrain_cut_off_before_it_went_live_is_told_once(checked, monkeypatch, at):
    from agents import retrain_check

    if at == "training":
        killed(checked, monkeypatch, retrain_check, "_bundle", lambda args: True)
    elif at == "COPIES":
        killed(checked, monkeypatch, retrain_check, "append_jsonl", lambda args: args[1]["event"] == "COPIES")
    else:                           # the refusal was written down, but he had not been told
        with monkeypatch.context() as patch:
            patch.setattr(retrain_check, "_promote", lambda *args: (_ for _ in ()).throw(OSError("made-up fault")))
            killed(checked, patch, retrain_check, "append_jsonl", lambda args: args[1]["event"] == "REFUSED")
    for _ in range(3):
        launch = look(checked)
    notice, = approval_state()["notices"]
    assert notice["code"] == "RETRAIN_REFUSED" and notice["detail"].endswith("the live model stays")
    assert ("made-up fault" if at == "REFUSED" else "was cut off") in notice["detail"]
    assert launch["outcome"] == "interrupted" and launch["reason"] == f"RETRAIN_REFUSED: {notice['detail']}"
    assert approval_state()["limits"]["global"]["streak"] == 1      # it still counts, as before
    assert checked.live() == checked.old and not checked.clones() and not leftovers()


def after(case, count, act):
    real = case.watcher.run_step

    def step(*args, **kwargs):
        result = real(*args, **kwargs)
        if len(case.steps()) == count:
            act()
        return result

    case.watcher.run_step = step


def test_model_made_by_hand_during_the_training_stays(checked):
    def by_hand():
        record = json.loads((checked.workspace / RECORD).read_text())
        write(checked.workspace / RECORD, dict(record, made="by hand"))
        checked.old = checked.live()

    after(checked, 1, by_hand)
    launch = look(checked)
    assert "the newer live model stays" in launch["reason"]
    assert checked.live() == checked.old and "6 live" not in checked.steps()


@pytest.mark.parametrize("count", [1, 2])
def test_his_no_during_a_training_keeps_live(checked, count):
    from datetime import datetime, timezone

    after(checked, count, lambda: write(checked.workspace / "retrain_history.json", {"triggers": [
        {"action": "learning_loop", "steps": [3, 5, 6], "status": "rejected",
         "timestamp": datetime.now(timezone.utc).isoformat()}]}))
    launch = look(checked)
    assert launch["reason"] == "PERSON_REJECTED_DRAW" and "6 live" not in checked.steps()
    assert checked.live() == checked.old and not checked.clones() and not leftovers()


def test_stop_while_going_live_holds_step6_until_it_is_lifted(checked, monkeypatch):
    from agents import retrain_check

    real, halt = retrain_check.append_jsonl, checked.workspace / "relative_halt"

    def append(path, row):
        real(path, row)
        if row["event"] == "PROMOTING":
            halt.touch()

    monkeypatch.setattr(retrain_check, "append_jsonl", append)
    for _ in range(2):
        look(checked)
        assert_whole(checked)
        assert checked.live() != checked.old and checked.steps() == TRAINED
    halt.unlink()
    for _ in range(2):
        look(checked)
        assert checked.steps() == FULL


@pytest.mark.parametrize("second", [False, True])
def test_step6_that_never_started_is_started_again(checked, monkeypatch, second):
    from agents import retrain_check
    from agents import watcher_trigger_approval as approval

    killed(checked, monkeypatch, approval.ApprovalStepHook, "intent", lambda args: args[1] == 6)
    if second:                          # a second kill at the same place
        killed(checked, monkeypatch, retrain_check._Step6Hook, "intent", lambda args: True)
    Path("steps.log").unlink()
    for _ in range(2):
        look(checked)
    assert checked.steps() == ["6 live"]
    assert json.loads(Path("prediction.txt").read_text())["model"] == checked.live()[MODEL]


def test_failed_training_names_the_last_line_of_its_log(checked):
    real = checked.watcher.run_step

    def step(number, params=None, *, _loop=None):
        result = real(number, params, _loop=_loop)
        return result if number != 5 else {"success": False, "return_code": 1, "error": "",
                                           "reason_lines": ["first", "ERROR: made-up last line"]}

    checked.watcher.run_step = step
    launch = look(checked)
    assert "a training in the clone failed (Step 5: ERROR: made-up last line)" in launch["reason"]
    assert checked.live() == checked.old


@pytest.mark.parametrize("name,value,why", [
    ("k_worse", None, "k_worse is None; it must be a whole number"),
    ("k_worse", 500, "must rise from k_record over k_worse to k_broken"),
    ("loss_margin", "10", "loss_margin is '10'; it must be a whole number"),
    ("holdback_draws", 0, "holdback_draws is 0; it must be a whole number above 0"),
    ("vote-config", None, "the vote needs reinforcement_engine_config.json, which is not there")])
def test_wrong_limit_is_told_before_any_training(checked, monkeypatch, name, value, why):
    if name == "vote-config":
        Path("reinforcement_engine_config.json").unlink()
    else:
        checked.settings["retrain_swap"][name] = value
        for path in Path("watcher_trigger_approvals/requests").iterdir():
            path.unlink()
        watcher_request(checked, monkeypatch)
    launch = look(checked)
    assert why in launch["reason"] and launch["reason"].endswith("Nothing was trained; the live model stays.")
    assert not checked.steps() and checked.live() == checked.old and not checked.clones()


STEP6 = """import json, sys
sys.path.insert(0, sys.argv[1])
import logging
import prediction_generator as step6
config = step6.PredictionConfig.from_json("engine.json")
config.models_dir, config.k, config.pool_size, config.save_predictions = "models/reinforcement", 3000, 3000, False
generator = step6.PredictionGenerator(config, logging.getLogger("step6"))
rows = json.load(open("survivors_with_scores.json"))
pools = [generator.generate_predictions(rows, history, None)["predictions"] for history in json.load(open("before.json"))]
json.dump(pools, open("step6.json", "w"))
"""


@pytest.mark.parametrize("file_order", ["evening first", "midday first", "mixed", "last date midday only"])
def test_real_vote_harness_votes_as_step6_does(tmp_path, monkeypatch, file_order):
    """scripts/diagnostics/e2e_vote_harness.py itself, on the CPU, with a made-up model, rows and draws. Whatever
    the order of the file, a draw's votes are those Step 6 gives with exactly the draws before it in time."""
    import datetime
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    from agents import retrain_check
    from models.wrappers.neural_net_wrapper import SurvivorQualityNet
    from utils import dataset_histories as histories
    from utils.training_input import SCHEMA

    no_cupy = tmp_path / "no_cupy"      # Step 6 loads a neural net on the GPU wherever cupy can be imported
    no_cupy.mkdir()
    (no_cupy / "cupy.py").write_text("raise ImportError('kept out by this test')")
    monkeypatch.setenv("PYTHONPATH", str(no_cupy))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(gate_reservation, "check_range", lambda *a, **k: {"config_sha256": None})
    repository, clone = Path(__file__).resolve().parents[1], tmp_path / "clone"
    (clone / "scripts").mkdir(parents=True)
    (clone / "scripts/diagnostics").symlink_to(repository / "scripts/diagnostics")
    evening_first = {"midday first": 0, "mixed": 38}.get(file_order, 40)      # "mixed" changes within the held-back draws
    rows = [{"date": str(datetime.date(2020, 1, 1) + datetime.timedelta(days=i)), "session": session,
             "draw": (37 * i + n) % 1000} for i in range(40)
            for n, session in enumerate(("evening", "midday") if i < evening_first else ("midday", "evening"))]
    if file_order == "last date midday only":
        del rows[-2]
    data = tmp_path / "made_up_draws.json"
    write(data, rows)
    left_out, targets = retrain_check.held_back(rows, 6)
    assert left_out == (7 if file_order == "last date midday only" else 6)
    first = len(rows) - left_out
    histories.build_histories(str(data), digest(data), str(clone), leave_out_last=left_out)
    survivors = [{"seed": 104729 * i + 7, "features": {"synthetic": i / 3000}, "metadata": {"skip": 0}}
                 for i in range(3000)]
    write(clone / SCORED, survivors)
    models, model = "models/reinforcement", "models/reinforcement/best_model.pth"
    (clone / models).mkdir(parents=True)
    torch.manual_seed(0)       # some random nets give every survivor one score; then both models vote alike
    net = SurvivorQualityNet(input_size=1, hidden_layers=[4], dropout=0.0)
    torch.save({"state_dict": net.state_dict(), "feature_count": 1, "hidden_layers": [4], "dropout": 0.0,
                "normalize_features": True, "scaler_mean": [0.0], "scaler_scale": [1.0], "y_mean": 0.0,
                "y_std": 1.0}, clone / model)
    side = {"model_type": "neural_net", "checkpoint_path": model,
            "feature_schema": {"per_seed_feature_names": ["synthetic"], "feature_count": 1},
            "step5_identity": {"checkpoint_sha256": digest(clone / model)},
            "signal_quality": {"prediction_allowed": True},
            "data_context": {"training_input": {"schema": SCHEMA, "file_sha256": digest(clone / SCORED),
                                                "rows": len(survivors)}}}
    write(clone / RECORD, side)
    write(clone / "engine.json", {})
    names = {"model": model, "scored": SCORED, "sidecar": RECORD}
    codes, argvs = [], []
    hook = SimpleNamespace(intent=lambda step, argv: argvs.append(argv) or step, started=lambda key, pid: None,
                           ended=lambda key, code: codes.append(code))

    when = {"midday": 0, "evening": 1}
    write(clone / "before.json", [[row["draw"] for row in sorted(rows, key=lambda row: (row["date"], when[row["session"]]))
                                   if (row["date"], when[row["session"]]) < (date, when[session])] for date, session in targets])

    def step6():
        subprocess.run([sys.executable, "-c", STEP6, str(repository)], cwd=clone, check=True, capture_output=True)
        pools = json.loads((clone / "step6.json").read_text())
        return {target: list(dict.fromkeys(pool))[:300] for target, pool in zip(targets, pools, strict=True)}

    def vote(who):
        return retrain_check._orderings(
            hook, clone, SimpleNamespace(path=str(data), sha256=digest(data)), first, len(rows),
            (names, {role: digest(clone / name) for role, name in names.items()}, side), SCORED, models,
            {"config": "engine.json", "k": 20, "pool_size": 20}, 300, who)[0]

    votes = vote("new")
    assert {target: votes[target] for target in targets} == step6()
    # A live model has other histories than the files beside it. The harness takes it all the same.
    saved = torch.load(clone / model, weights_only=False)
    saved["state_dict"] = {key: -value for key, value in saved["state_dict"].items()}
    torch.save(saved, clone / model)
    side["step5_identity"]["checkpoint_sha256"] = digest(clone / model)
    side["data_context"].update(lottery_data={"file_sha256": "1" * 64}, holdout_data={"file_sha256": "2" * 64},
                                training_window={"end_draw": 50}, holdout_window={"end_draw": 60})
    write(clone / RECORD, side)
    live = vote("live")
    assert {target: live[target] for target in targets} == step6()
    assert sorted(live) == sorted(votes) and live != votes
    assert codes == [0, 0]
    assert all("--allow-gpu" in argv for argv in argvs)        # e2e_walk_forward.py asks the same of a neural net
    assert sorted(votes) == sorted((row["date"], row["session"]) for row in rows[first:])
    assert all(len(set(order)) == 300 for order in votes.values())


# ------------------------------------------------------------------ s924a: the judged model beside a refit on all draws
JUDGED_DIR = "judged_reference"
REFIT = ["3 clone", "5 clone", "3 clone", "5 clone", "6 live"]


def refit_on(case, monkeypatch, value=True):
    """The setting on, and the stand-in harness told which model votes for the live side."""
    from agents import retrain_check

    case.settings["retrain_swap"]["refit_on_all_draws"] = value
    for path in Path("watcher_trigger_approvals/requests").iterdir():
        path.unlink()
    watcher_request(case, monkeypatch)
    real = retrain_check._make_clone

    def make_clone(source, clone):
        real(source, clone)
        judged = source / JUDGED_DIR / MODEL
        if judged.exists():
            write(clone / "plan.json", dict(json.loads((clone / "plan.json").read_text()), live_model=digest(judged)))
    monkeypatch.setattr(retrain_check, "_make_clone", make_clone)


def pair_now(case):
    from agents import retrain_check

    return retrain_check._reference(case.workspace, {}, "models/reinforcement", SCORED)


def everything(case):
    return {str(path.relative_to(case.workspace)): digest(path) for path in sorted(case.workspace.rglob("*"))
            if path.is_file() and (path.parts[-2] == "reinforcement" or path.name in (SCORED, BINDING, "pair.json"))}


def last_look(case):
    dispatch._scan_watcher_requests(case.watcher)
    return watcher_records()[-1]["launch"]


def journal_rows():
    path, = Path("watcher_trigger_approvals").glob("swap-*.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines()]


def grow(checked, monkeypatch, hits, live_hits):
    """50 more draws and a second request, as in test_step6_and_the_next_retrain_accept_the_model_that_went_live."""
    import datetime

    from agents import watcher_trigger_approval as approval

    rows = json.loads(checked.dataset.read_text())
    rows.insert(-1, {"date": "2022-01-25", "session": "evening", "draw": 6})
    for i in range(49):
        day = str(datetime.date(2022, 1, 26) + datetime.timedelta(days=i // 2))
        rows.insert(len(rows) - i % 2, {"date": day, "session": ("midday", "evening")[i % 2], "draw": i})
    raw = json.dumps(rows).encode()
    sha = hashlib.sha256(raw).hexdigest()
    vid = f"daily3-20240111T000000000000Z-{sha[:12]}"
    checked.dataset = checked.workspace / f"{vid}.json"
    checked.dataset.write_bytes(raw)
    snapshot = checked.workspace / "snapshot2.json"
    write(snapshot, dict(manifest_schema_version=1, version_id=vid, filename=checked.dataset.name, sha256=sha,
                         size_bytes=len(raw), record_count=len(rows)))
    checked.request["retrain_grade"] = {"snapshot_pointer": {"path": str(snapshot), "sha256": digest(snapshot)},
                                        "version_id": vid, "dataset_sha256": sha,
                                        "target": {"date": "2022-02-19", "session": "midday"}}
    checked.request["request_id"] = "second"
    checked.plan.update(dataset_sha256=sha, hits=hits, live_hits=live_hits)
    monkeypatch.setattr(approval, "_limits", lambda policies: (3, 0))
    read = approval.read_authority(Path("."))["grades"]
    watcher_request(checked, monkeypatch)
    now = approval.read_authority(Path("."))
    monkeypatch.setattr(approval, "read_authority", lambda root, request=None: dict(
        now, current=dict(now["current"], cycle_id="cycle-2"), grades=[*read, dict(now["grades"][0], cycle_id="cycle-2")]))
    for path in Path("watcher_trigger_approvals/requests").iterdir():
        path.unlink()
    approval.write_bound(checked.workspace, dict(checked.request, evaluation={
        "should_trigger": True, "action": "learning_loop"}),
        {"provenance": "accepted", "evidence": dict(now["grades"][0], cycle_id="cycle-2")}, checked.settings)
    for path in Path("watcher_trigger_approvals").glob("swap-*.jsonl"):
        path.rename(path.with_name("first-" + path.name[len("swap-"):]))       # journal_rows() reads the second one


def test_refit_first_pair(checked, monkeypatch, capsys):
    """The live model has not seen the held-back draws: it is its own reference. The judged model goes into
    judged_reference/, the refit on all 1,511 draws goes live and Step 6 predicts with it."""
    from prediction_generator import _w2_input_identity

    refit_on(checked, monkeypatch)
    launch = look(checked)
    assert launch["outcome"] == "completed", launch
    assert checked.steps() == REFIT
    assert_whole(checked)
    check, promoted = launch["check"], launch["promoted"]
    judged = check["new_model"]["files"]
    assert "live_model" not in check and check["reference"]["made_with_draws"] == 1150
    assert check["compared"] == "the new model against the reference (the live model, which has not seen them)"
    assert "live model 75" not in check["reason"]
    files = [name for name, _ in promoted["files"]]
    assert files[:5] == [f"{JUDGED_DIR}/{name}" for name in (MODEL, BINDING, SCORED, RECORD, "pair.json")]
    assert files[5:] == [MODEL, BINDING, SCORED, RECORD]       # judged first, the operational record last
    live = checked.live()
    assert promoted["refit"]["files"] == {"model": live[MODEL], "binding": live[BINDING], "scored": live[SCORED],
                                          "sidecar": live[RECORD]}
    assert promoted["refit"]["words"] == f"refit of {judged['sidecar']}, not judged on held-back draws"
    assert digest(Path(JUDGED_DIR) / RECORD) == judged["sidecar"] != live[RECORD]
    record = json.loads(Path(RECORD).read_text())["data_context"]
    assert record["holdout_window"]["end_draw"] == 1511            # the refit has seen every draw
    folder, pair = pair_now(checked)
    assert folder.name == JUDGED_DIR and pair["judged"]["made_with_draws"] == 1210
    assert pair["judged"]["votes_sha256"] == check["new_model"]["votes_sha256"]
    assert pair["refit"]["files"]["sidecar"] == live[RECORD] and pair["judged"]["files"] == judged
    assert json.loads(Path("prediction.txt").read_text())["model"] == live[MODEL]      # Step 6: the refit only
    seal = _w2_input_identity(json.loads(Path(SCORED).read_text()), Path(RECORD), 1511, SCORED)
    assert seal["model_label_end_draw"] == 1511                     # the seal, unchanged, reads the refit
    with pytest.raises(ValueError, match="may have seen the target"):
        _w2_input_identity(json.loads(Path(SCORED).read_text()), Path(RECORD), 1510, SCORED)
    assert json.loads(Path("diagnostics_outputs/compare_models_summary_latest.json").read_text())
    printed = capsys.readouterr().out
    assert "not judged on held-back draws" in printed and "better" not in printed
    assert not checked.clones() and not leftovers()


def test_refit_next_retrain_is_judged_against_the_judged_reference(checked, monkeypatch):
    """The live model has seen all draws; the next check asks the judged model, which has not."""
    refit_on(checked, monkeypatch)
    assert look(checked)["outcome"] == "completed"
    before = everything(checked)
    judged = digest(Path(JUDGED_DIR) / MODEL)
    grow(checked, monkeypatch, hits=80, live_hits=91)
    count = len(checked.votes())
    look(checked)
    check = watcher_records()[1]["launch"]["check"]
    assert check["verdict"] == "refused: worse" and everything(checked) == before    # the old pair stays whole
    assert check["reference"]["files"]["model"] == judged and check["reference"]["made_with_draws"] == 1210
    assert check["compared"] == "the new model against the judged reference"
    assert "judged reference 91" in check["reason"] and "live model" not in check["reason"]
    voted = {who: argv[argv.index("--expect-checkpoint-sha256") + 1] for who, _, argv in checked.votes()[count:]}
    assert voted["live"] == judged != checked.live()[MODEL]     # the refit never votes in the comparison
    assert pair_now(checked)[0].name == JUDGED_DIR


@pytest.mark.parametrize("fault", ["other record", "damaged", "not whole", "judged changed"])
def test_refit_pair_that_does_not_fit_asks_the_live_model(checked, monkeypatch, fault):
    refit_on(checked, monkeypatch)
    assert look(checked)["outcome"] == "completed"
    pair = Path(JUDGED_DIR) / "pair.json"
    if fault == "other record":
        body = json.loads(pair.read_text())
        body["refit"]["files"]["sidecar"] = "0" * 64
        write(pair, body)
    elif fault == "damaged":
        pair.write_text("{")
    elif fault == "not whole":
        (Path(JUDGED_DIR) / BINDING).unlink()
    else:
        (Path(JUDGED_DIR) / MODEL).write_text("another model")
    before = everything(checked)
    grow(checked, monkeypatch, hits=80, live_hits=80)
    launch = last_look(checked)
    assert "so it has seen" in launch["reason"] and "Nothing was trained" in launch["reason"]
    assert everything(checked) == before and checked.steps() == REFIT


@pytest.mark.parametrize("fault", ["refused", "second training", "full disk", "stop", "his no"])
def test_refit_failure_leaves_the_old_pair(checked, monkeypatch, fault):
    from datetime import datetime, timezone

    from agents import retrain_check

    refit_on(checked, monkeypatch)
    assert look(checked)["outcome"] == "completed"
    grow(checked, monkeypatch, hits=74 if fault == "refused" else 80, live_hits=80)
    before = everything(checked)
    if fault == "second training":
        real = checked.watcher.run_step
        checked.watcher.run_step = lambda number, params=None, *, _loop=None: (
            None if number == 5 and checked.steps()[5:].count("5 clone") == 1 else real(number, params, _loop=_loop))
    elif fault == "full disk":
        monkeypatch.setattr(retrain_check.shutil, "disk_usage", lambda path: SimpleNamespace(free=10))
    elif fault == "stop":
        after(checked, 8, lambda: (checked.workspace / "relative_halt").write_text("stop"))
    elif fault == "his no":
        after(checked, 8, lambda: write(checked.workspace / "retrain_history.json", {"triggers": [
            {"action": "learning_loop", "steps": [3, 5, 6], "status": "rejected",
             "timestamp": datetime.now(timezone.utc).isoformat()}]}))
    launch = last_look(checked)
    assert everything(checked) == before and pair_now(checked)[0].name == JUDGED_DIR
    assert not checked.clones() and not leftovers() and "6 live" not in checked.steps()[5:]
    want = {"refused": "refused: broken", "second training": "the second training, on all draws, failed",
            "full disk": "the disk has 10 free", "stop": "HALTED_BETWEEN_STEPS", "his no": "PERSON_REJECTED_DRAW"}[fault]
    assert want in str(launch.get("reason")), launch
    assert checked.steps()[5:] == ["3 clone", "5 clone", "3 clone", "5 clone"][
        :{"refused": 2, "second training": 3, "stop": 3}.get(fault, 4)]


@pytest.mark.parametrize("part", ["new vote", "second 3", "second 5", *[f"copy{k}" for k in range(1, 10)],
                                  "PROMOTED"])
def test_refit_kill_at_every_place(checked, monkeypatch, part):
    """A kill in the check, in the second training, between any two renames of the one list and before
    Step 6. Until the record is in, the old live model stands; the next looks finish or keep it."""
    import os
    import time

    from agents import retrain_check, watcher_loop

    refit_on(checked, monkeypatch)
    assert look(checked)["outcome"] == "completed"
    grow(checked, monkeypatch, hits=80, live_hits=80)
    before, old_pair = everything(checked), pair_now(checked)[1]
    seen = []
    if part == "new vote":
        killed(checked, monkeypatch, watcher_loop.ChildJournal, "started", lambda args: args[2] != 99999999
               and seen.append(1) is None and len(seen) == 2)
    elif part.startswith("second"):
        killed(checked, monkeypatch, checked.watcher, "run_step",
               lambda args: len(checked.steps()) == (8 if part == "second 3" else 9))
    elif part.startswith("copy"):
        killed(checked, monkeypatch, retrain_check.os, "replace",
               lambda args: str(args[0]).endswith(".promote") and seen.append(1) is None and len(seen) == int(part[4:]))
    else:
        killed(checked, monkeypatch, retrain_check, "append_jsonl", lambda args: args[1]["event"] == "PROMOTED")
    torn = everything(checked)
    if part != "PROMOTED" and part != "copy9":
        assert torn[RECORD] == before[RECORD]                   # the operational record goes in last
    folder, pair = pair_now(checked)
    assert pair in (None, old_pair) or pair["refit"]["files"]["sidecar"] == torn[RECORD]   # never half a pair
    time.sleep(1 if part == "new vote" else 0)
    launch = last_look(checked)
    launch = last_look(checked)
    assert not checked.clones() and not leftovers()
    if part in ("new vote", "second 3", "second 5"):
        assert everything(checked) == before and pair_now(checked)[1] == old_pair
        return
    want, = [row for row in journal_rows() if row["event"] == "PROMOTING"]
    assert dict(want["files"]) == {name: sha for name, sha in everything(checked).items() if name in dict(want["files"])}
    assert pair_now(checked)[1]["refit"] == want["refit"] and launch["promoted"]["refit"] == want["refit"]
    assert json.loads(Path("prediction.txt").read_text())["model"] == checked.live()[MODEL]
    assert_whole(checked)


KEYS_9691F25 = {"verdict", "reason", "recipe", "held_back_draws", "first_held_back", "last_held_back", "totals",
                "broken_floor", "loss_margin", "search", "dataset_sha256", "inputs", "histories", "new_model",
                "live_model", "training_reports"}


def test_refit_off_is_as_today(checked):
    """Off (it ships on): one training, the judged model goes live, the records as on 9691f25."""
    assert json.loads((Path(__file__).resolve().parents[1] / "watcher_policies.json").read_text()
                      )["retrain_swap"]["refit_on_all_draws"] is True
    launch = look(checked)
    assert set(launch["check"]) == KEYS_9691F25 and "refit" not in launch["promoted"] and checked.steps() == FULL
    assert not Path(JUDGED_DIR).exists() and "live model 75" in launch["check"]["reason"]
    assert [row["event"] for row in journal_rows()] == ["CLONE", "CHECK", "COPIES", "PROMOTING", "PROMOTED",
                                                        "REMOVED", "STEP6"]


@pytest.mark.parametrize("how", ["loop_trigger, a later look fails", "accepted, a replay workspace"])
def test_refit_on_in_practice_is_as_today(checked, monkeypatch, how):
    """Practice by the owner's word of 2026-12-25: the judged model itself plays, also with the setting on.
    s943a (Beta R1 Q5): practice is what is already known, the dispatch's answer or the approved loop_trigger;
    a later look at the marker that fails (here: the workspace is not one) never makes a refit."""
    from agents import watcher_trigger_approval as approval

    refit_on(checked, monkeypatch)
    if how.startswith("accepted"):  # a person's yes in a replay workspace (s958a: an unreadable marker is refused)
        plant_marker(checked, monkeypatch, "replay")
    else:  # the approver's look at approval time found practice; every look after it fails
        monkeypatch.setattr(approval, "is_practice_workspace", lambda root, evidence: True)
        for path in Path("watcher_trigger_approvals/requests").iterdir():
            path.unlink()
        approval.write_bound(checked.workspace, dict(checked.request, evaluation={
            "should_trigger": True, "action": "learning_loop"}), {"provenance": "loop_trigger", "evidence": dict(
                approval.read_authority(Path("."))["grades"][0])}, checked.settings)
    launch = look(checked)
    # [s967a] a loop_trigger request never makes a pair, so the marker is not asked for it
    assert set(launch["check"]) == KEYS_9691F25 | ({"loop_marker"} if how.startswith("accepted") else set())
    assert checked.steps() == FULL
    assert not Path(JUDGED_DIR).exists()


def test_refit_setting_must_be_true_or_false(checked, monkeypatch):
    refit_on(checked, monkeypatch, value="yes")
    launch = look(checked)
    assert "refit_on_all_draws is 'yes'; it must be true or false" in launch["reason"]
    assert not checked.steps() and checked.live() == checked.old


def test_refit_row_says_all_draws(checked, monkeypatch):            # P2
    refit_on(checked, monkeypatch)
    launch = look(checked)
    assert launch["promoted"]["refit"]["made_with_draws"] == 1511
    assert json.loads((Path(JUDGED_DIR) / "pair.json").read_text())["refit"]["made_with_draws"] == 1511


@pytest.mark.parametrize("fault", [None, "one failed unlink", "setting aside fails"])
def test_refit_live_reports_are_not_the_judged_trainings(checked, monkeypatch, fault):     # P1
    """The judged training leaves a family report that the refit's training does not: it must not reach the
    live folder as the operational model's. s943a (Beta R1 Q3): also when one unlink of the clean-up fails;
    a separation that fails refuses the retrain and the old model stays."""
    import errno
    import os

    from agents import retrain_check

    refit_on(checked, monkeypatch)
    real = checked.watcher.run_step
    unlink, replace = os.unlink, retrain_check.os.replace

    def step(number, params=None, *, _loop=None):
        result = real(number, params, _loop=_loop)
        if number == 5 and checked.steps().count("5 clone") == 1:
            Path("diagnostics_outputs/xgboost_diagnostics.json").write_text('{"of": "the judged training"}')
        return result

    def failing_unlink(path, *args, **kwargs):     # Beta's fault: one EIO on that name inside a clean-up
        if os.path.basename(path) == "xgboost_diagnostics.json" and kwargs.get("dir_fd") is not None and not fired:
            fired.append(path)
            raise OSError(errno.EIO, "made-up unlink fault", str(path))
        return unlink(path, *args, **kwargs)

    def failing(call):
        def fault(path, *args, **kwargs):           # the first training's reports cannot be moved or removed
            if Path(path).name == "diagnostics_outputs" and checked.steps().count("5 clone") == 1:
                raise OSError(errno.EIO, "made-up clean-up fault", str(path))
            return call(path, *args, **kwargs)
        return fault

    checked.watcher.run_step = step
    before, fired = checked.live(), []
    if fault == "one failed unlink":
        monkeypatch.setattr(os, "unlink", failing_unlink)
    elif fault == "setting aside fails":
        monkeypatch.setattr(retrain_check.os, "replace", failing(replace))
        monkeypatch.setattr(retrain_check.shutil, "rmtree", failing(retrain_check.shutil.rmtree))
    launch = look(checked)
    assert not Path("diagnostics_outputs/xgboost_diagnostics.json").exists()
    assert fired or fault != "one failed unlink"        # the fault was met
    if fault == "setting aside fails":
        assert "the first training's reports could not be set aside" in launch["reason"], launch
        assert "the live model stays" in launch["reason"] and checked.live() == before
        assert checked.steps() == ["3 clone", "5 clone"] and not checked.clones()
    else:
        assert launch["outcome"] == "completed", launch


def test_refit_live_record_changed_while_the_judged_reference_is_read(checked, monkeypatch):     # P3
    from agents import retrain_check

    refit_on(checked, monkeypatch)
    assert look(checked)["outcome"] == "completed"
    grow(checked, monkeypatch, hits=80, live_hits=80)
    real, done = retrain_check._copy_checked, []

    def copy_checked(source, target):
        result = real(source, target)
        if JUDGED_DIR in str(source) and source.name == "best_model.meta.json" and not done:
            done.append(1)
            record = json.loads(Path(RECORD).read_text())
            record["by_hand"] = True
            Path(RECORD).write_text(json.dumps(record))
        return result

    monkeypatch.setattr(retrain_check, "_copy_checked", copy_checked)
    count = len(checked.steps())
    launch = last_look(checked)
    assert "the live model changed while it was read" in launch["reason"], launch
    assert len(checked.steps()) == count            # no training spent


@pytest.mark.parametrize("rollback", ["fails", "works"])
def test_refit_first_deployment_that_fails_claims_no_old_model(checked, monkeypatch, rollback):
    """s943a (Beta R1 Q4): an empty start, going live fails at pair.json's rename. No old model is claimed:
    the words say that the promotion is unfinished and that no operational model is available."""
    import errno

    from agents import retrain_check

    Path(RECORD).unlink()
    Path(MODEL).unlink()
    refit_on(checked, monkeypatch)
    replace, unlink = retrain_check.os.replace, Path.unlink

    def failing_replace(source, target, *args, **kwargs):
        if Path(target).name == "pair.json" and "_retrain_" not in str(target):
            raise OSError(errno.EIO, "made-up rename fault", str(target))
        return replace(source, target, *args, **kwargs)

    def failing_unlink(self, *args, **kwargs):
        if str(self).endswith(f"{JUDGED_DIR}/{MODEL}") and "_retrain_" not in str(self):
            raise OSError(errno.EIO, "made-up unlink fault", str(self))
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(retrain_check.os, "replace", failing_replace)
    if rollback == "fails":
        monkeypatch.setattr(Path, "unlink", failing_unlink)
    launch = look(checked)
    reason = str(launch.get("reason"))
    assert "made-up rename fault" in reason, launch
    assert "the old one, whole" not in reason and "predicts with it" not in reason and "live model stays" not in reason
    assert not Path(RECORD).exists()
    if rollback == "fails":
        assert "no operational model is available" in reason, reason
    else:
        assert "no model goes live" in reason and not Path(JUDGED_DIR, MODEL).exists(), reason


@pytest.mark.parametrize("refit", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_refit_words_when_the_new_model_stands_whole(checked, monkeypatch, refit, empty):
    """[s946a] Every new file is in place, then the last flush and the put-back fail: the new model stands whole, and
    neither "refuses the live folder" nor "no operational model" nor "the old one" is true."""
    import errno

    from agents import retrain_check

    if empty:
        Path(RECORD).unlink()
        Path(MODEL).unlink()
    if refit:
        refit_on(checked, monkeypatch)
    replace, flush, unlink, done = retrain_check.os.replace, retrain_check.fsync_dir, Path.unlink, []

    def failing_replace(source, target, *args, **kwargs):
        live = "_retrain_" not in str(target)
        if done and live and str(source).endswith(".before"):
            raise OSError(errno.EIO, "made-up put-back fault", str(target))
        result = replace(source, target, *args, **kwargs)
        if live and str(source).endswith(".promote") and str(target).endswith(RECORD) and JUDGED_DIR not in str(target):
            done.append(1)
        return result

    def failing_flush(path):
        if done == [1]:
            done.append(2)
            raise OSError(errno.EIO, "made-up flush fault", str(path))
        return flush(path)

    def failing_unlink(self, *args, **kwargs):
        if done and "_retrain_" not in str(self) and not self.name.startswith("."):
            raise OSError(errno.EIO, "made-up put-back fault", str(self))
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(retrain_check.os, "replace", failing_replace)
    monkeypatch.setattr(retrain_check, "fsync_dir", failing_flush)
    monkeypatch.setattr(Path, "unlink", failing_unlink)
    reason = str(look(checked).get("reason"))
    record = json.loads(Path(RECORD).read_text())
    assert record["step5_identity"]["checkpoint_sha256"] == digest(Path(MODEL))
    assert "The new model stands whole in the live folder" in reason, reason
    assert "refuses" not in reason and "no operational model" not in reason and "the old one, whole" not in reason


# ------------------------------------------------------------------ s958a (Beta R2 Q1, Q3, finding 2)
MARKER_STATES = ["none", "real", "EIO", "directory", "dangling", "mode real alone", "mode replay alone", "replay"]


def plant_marker(case, monkeypatch, state):
    """The loop marker of the live folder in one of eight states. "real", "EIO" and "replay" hold a whole marker, and the
    check of a workspace is a stand-in here; tests/test_model_pair_workspace_s958a.py asks the real one."""
    import errno
    import inspect

    from agents import watcher_loop

    path = Path(watcher_loop.MARKER_NAME)
    if state == "directory":
        path.mkdir()
    elif state == "dangling":
        path.symlink_to("nowhere.json")
    elif state == "mode real alone":
        path.write_text(json.dumps({"mode": "real"}))
    elif state == "mode replay alone":
        path.write_text(json.dumps({"mode": "replay"}))
    elif state != "none":
        path.write_text(json.dumps({"schema": "made-up", "mode": "replay" if state == "replay" else "real",
                                    "workspace": str(case.workspace)}))
    if state in ("real", "EIO", "replay"):
        load = watcher_loop.load_workspace

        def stand_in(root=None):
            if Path(root or os.getcwd()).resolve() != Path(case.workspace).resolve():
                return load(root)
            return SimpleNamespace(marker=json.loads(path.read_text()), root=str(case.workspace),
                                   stream_id="made-up", watch_pointer="none")
        monkeypatch.setattr(watcher_loop, "load_workspace", stand_in)
    asked, read, is_file = [], Path.read_bytes, Path.is_file

    def reads(self):
        if self.name == watcher_loop.MARKER_NAME:
            asked.append([frame.function for frame in inspect.stack(0)])
            if state == "EIO":
                raise OSError(errno.EIO, "made-up marker read fault", str(self))
        return read(self)

    def looks(self):
        if self.name == watcher_loop.MARKER_NAME:
            asked.append([frame.function for frame in inspect.stack(0)])
        return is_file(self)

    monkeypatch.setattr(Path, "read_bytes", reads)
    monkeypatch.setattr(Path, "is_file", looks)
    return asked


@pytest.mark.parametrize("state", MARKER_STATES)
@pytest.mark.parametrize("on", [True, False])
def test_refit_workspace_told_once(checked, monkeypatch, state, on):
    """[Beta R2 Q1] With the setting on: no marker or a verified real one, the pair; a replay one, one model, as today;
    a marker that is there and cannot be told, no training, the live model stays and the words say why. With it off:
    one model as on main, and the marker is asked at this place by nothing but main's own practice question."""
    from agents import watcher_loop

    if on:
        refit_on(checked, monkeypatch)
    asked = plant_marker(checked, monkeypatch, state)
    launch = look(checked)
    if not on:
        assert launch["outcome"] == "completed" and checked.steps() == FULL and set(launch["check"]) == KEYS_9691F25
        here = [stack for stack in asked if "_dispatch_checked_request" in stack]
        assert all("is_practice_workspace" in stack or "run" in stack for stack in here), here
        return
    if state in ("none", "real", "replay"):
        assert launch["outcome"] == "completed", launch
        assert checked.steps() == (FULL if state == "replay" else REFIT)
        check, = [row for row in journal_rows() if row["event"] == "CHECK"]
        path = checked.workspace / watcher_loop.MARKER_NAME
        assert check["loop_marker"] == ("absent" if state == "none" else
                                        {"path": str(path), "sha256": digest(path)})      # [Beta R2 finding 2]
        return
    reason = str(launch.get("reason"))
    assert not checked.steps() and checked.live() == checked.old and not Path(JUDGED_DIR).exists()
    assert "cannot be told for a workspace" in reason and "no training starts" in reason, reason
    assert "the live model stays" in reason and launch["outcome"] == "prevented", launch
    assert any("cannot be told for a workspace" in str(notice.get("detail")) for notice in approval_state()["notices"])


def test_a_failed_look_at_a_replay_marker_starts_no_training(checked, monkeypatch):
    """[Beta R3 Q1] One EIO on the look for a valid replay marker is not "no marker": no training, every file as before,
    the error in the reason and in the notice. The next approval, with the marker readable, trains the one model."""
    import errno
    import os

    from agents import watcher_loop

    refit_on(checked, monkeypatch)
    plant_marker(checked, monkeypatch, "replay")
    kind, before, left = dispatch._workspace_kind, everything(checked), [1]

    def once(real):
        def look_at(path, *args, **kwargs):
            if Path(path).name == watcher_loop.MARKER_NAME and left:
                left.pop()
                raise OSError(errno.EIO, "made-up lookup fault", str(path))
            return real(path, *args, **kwargs)
        return look_at

    def told():
        with monkeypatch.context() as fault:
            fault.setattr(os, "lstat", once(os.lstat))
            fault.setattr(Path, "lstat", once(Path.lstat))
            return kind()
    monkeypatch.setattr(dispatch, "_workspace_kind", told)
    launch = look(checked)
    reason = str(launch.get("reason"))
    assert not left and not checked.steps() and everything(checked) == before and not Path(JUDGED_DIR).exists()
    assert launch["outcome"] == "prevented" and "made-up lookup fault" in reason and "no training starts" in reason, launch
    assert any("made-up lookup fault" in str(notice.get("detail")) for notice in approval_state()["notices"])
    assert dispatch._workspace_kind()[0] == "single"


@pytest.mark.parametrize("pair", [False, True])
def test_a_read_fault_before_the_first_rename_is_no_refusal(checked, monkeypatch, pair):
    """[s987a] The first sum behind PROMOTING cannot be read: nothing is renamed, the promotion stays open, and the words
    say so. Before, it was told as RETRAIN_REFUSED, though the next look put the new model live."""
    import errno

    from agents import retrain_check

    if pair:
        refit_on(checked, monkeypatch)
        assert look(checked)["outcome"] == "completed"
        grow(checked, monkeypatch, hits=80, live_hits=80)
    before, real, add, left = everything(checked), retrain_check._finish, retrain_check._sum, [1]

    def finish(*args, **kwargs):
        def once(path):
            if left:
                left.pop()
                raise OSError(errno.EIO, "made-up read fault", str(path))
            return add(path)
        with monkeypatch.context() as fault:
            fault.setattr(retrain_check, "_sum", once)
            return real(*args, **kwargs)
    with monkeypatch.context() as faults:
        faults.setattr(retrain_check, "_finish", finish)
        launch = last_look(checked)
    reason = str(launch.get("reason"))
    assert not left and {n: s for n, s in everything(checked).items() if not Path(n).name.startswith(".")} == before
    assert "made-up read fault" in reason and "could not be verified" in reason, reason
    assert "RETRAIN_REFUSED" not in reason and "the live model stays" not in reason, reason
    assert [row["event"] for row in journal_rows()][-1] == "PROMOTING" and last_look(checked)["outcome"] == "completed"


@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("fault", ["a read behind the put back", "no file can be counted"])
def test_read_faults_while_putting_back_are_told_as_they_are(checked, monkeypatch, pair, fault):
    """[Beta R3 Q2] (1) The second rename fails, the one changed file is put back, then reading the next file fails once:
    all old, and the words name the read error and no flush. (2) The flush behind the last rename fails and the first
    file cannot be read again: all new, and the words say that the state could not be verified, not that the old model
    stays. The next look finishes both."""
    import errno

    from agents import retrain_check

    if pair:
        refit_on(checked, monkeypatch)
        assert look(checked)["outcome"] == "completed"
        grow(checked, monkeypatch, hits=80, live_hits=80)
    before, second = everything(checked), fault == "no file can be counted"
    replace, flush, add, seen, targets = retrain_check.os.replace, retrain_check.fsync_dir, retrain_check._sum, [], []

    def failing_replace(source, target, *args, **kwargs):
        live = "_retrain_" not in str(target)
        if live and str(source).endswith(".promote"):
            targets.append(Path(target))
            if len(targets) == 2 and not second:
                raise OSError(errno.EIO, "made-up rename fault", str(target))
        result = replace(source, target, *args, **kwargs)
        if live and str(source).endswith(".before"):
            seen.append("before")
        return result

    def failing_flush(path):
        if second and targets and "flush" not in seen and not list(checked.workspace.rglob(".*.promote")):
            seen.append("flush")
            raise OSError(errno.EIO, "made-up flush fault", str(path))
        return flush(path)

    def failing_sum(path):
        if seen[-1:] == ["before"] or ("flush" in seen and Path(path) == targets[0]):
            seen.extend([] if second else ["read"])
            raise OSError(errno.EIO, "made-up read fault", str(path))
        return add(path)

    with monkeypatch.context() as faults:
        faults.setattr(retrain_check.os, "replace", failing_replace)
        faults.setattr(retrain_check, "fsync_dir", failing_flush)
        faults.setattr(retrain_check, "_sum", failing_sum)
        launch = last_look(checked)
    reason = str(launch.get("reason"))
    now = {name: sha for name, sha in everything(checked).items() if not Path(name).name.startswith(".")}
    assert "made-up read fault" in reason and "only the flush" not in reason and "RETRAIN_REFUSED" not in reason, reason
    assert "the live model stays" not in reason and [row["event"] for row in journal_rows()][-1] == "PROMOTING", reason
    if second:
        assert now != before and "made-up flush fault" in reason and "could not be verified" in reason, reason
        assert "as they were" not in reason and "live files are new" not in reason, reason
    else:
        assert now == before and f"All {9 if pair else 4} files of this promotion are as they were" in reason, reason
    assert last_look(checked)["outcome"] == "completed"


@pytest.mark.parametrize("pair", [False, True])
def test_a_later_look_tells_its_own_diagnosis(checked, monkeypatch, pair):
    """[Beta R4 Q2] The first look fails at a rename and at putting back, the next two at reading. The saved reason is
    the last look's, the other words are told once, the first notice stays as it was, and the healthy look finishes."""
    import errno

    from agents import retrain_check

    if pair:
        refit_on(checked, monkeypatch)
        assert look(checked)["outcome"] == "completed"
        grow(checked, monkeypatch, hits=80, live_hits=80)
    replace, seen = retrain_check.os.replace, []

    def failing_replace(source, target, *args, **kwargs):
        if "_retrain_" not in str(target) and str(source).endswith((".promote", ".before")):
            seen.append(source)
            if len(seen) > 1:
                raise OSError(errno.EIO, "made-up rename fault", str(target))
        return replace(source, target, *args, **kwargs)

    def failing_sum(path):
        raise OSError(errno.EIO, "made-up read fault", str(path))

    def told():
        return [row for row in approval_state()["notices"] if row["code"] == "RETRAIN_PROMOTION_UNFINISHED"]

    with monkeypatch.context() as faults:
        faults.setattr(retrain_check.os, "replace", failing_replace)
        first = last_look(checked)["reason"]
    one = told()
    assert "made-up rename fault" in first and f"1 of {9 if pair else 4} live files are new" in first, first
    assert len(one) == 1 and first == f"RETRAIN_PROMOTION_UNFINISHED: {one[0]['detail']}"
    with monkeypatch.context() as faults:
        faults.setattr(retrain_check, "_sum", failing_sum)
        for _ in range(2):
            reason = last_look(checked)["reason"]
            assert "made-up read fault" in reason and "rename fault" not in reason, reason
            assert "live files are new" not in reason and "could not be verified" in reason, reason
            assert told()[0] == one[0] and len(told()) == 2
            assert reason == f"RETRAIN_PROMOTION_UNFINISHED: {told()[1]['detail']}"
    launch = last_look(checked)
    assert launch["outcome"] == "completed" and "UNFINISHED" not in launch["reason"] and len(told()) == 2, launch


def test_a_clone_that_stays_does_not_hide_a_failed_step6(checked, monkeypatch):
    """[s991a G1] The model is live and its Step 6 failed; then the clone cannot be removed at two looks. The saved reason
    goes on telling the failed Step 6, the clone's error is told once in a notice, and the third look removes the clone."""
    import errno

    from agents import retrain_check

    real, remove, calls = checked.watcher.run_step, retrain_check._remove_clone, []

    def step(number, params=None, *, _loop=None):
        if number != 6:
            return real(number, params, _loop=_loop)
        key = _loop.intent(6, ["synthetic"])
        _loop.started(key, 99999999)
        _loop.ended(key, 1)
        return {"success": False, "error": "made-up reason"}

    def stays(*args):
        calls.append(1)
        if len(calls) < 4:
            raise OSError(errno.EACCES, "made-up clone fault", "clone")
        return remove(*args)

    checked.watcher.run_step = step
    monkeypatch.setattr(retrain_check, "_remove_clone", stays)
    reasons = {look(checked)["reason"] for _ in range(4)}
    told = [row["detail"] for row in approval_state()["notices"]]
    assert len(reasons) == 1 and "the new model is live, but Step 6 failed" in min(reasons), reasons
    assert len(told) == 2 and "Step 6 failed" in told[0] and "made-up clone fault" in told[1], told
    assert len(calls) == 4 and not checked.clones()


@pytest.mark.parametrize("pair", [False, True])
def test_flush_fails_behind_the_last_file_put_back(checked, monkeypatch, pair):
    """[Beta R2 Q3] The second rename into the live folder fails, the one changed file is put back, and the flush
    behind it fails: every old file is there, and the words say so, nothing about Step 6 or the reference."""
    import errno

    from agents import retrain_check

    if pair:
        refit_on(checked, monkeypatch)
        assert look(checked)["outcome"] == "completed"
        grow(checked, monkeypatch, hits=80, live_hits=80)
    before = everything(checked)
    replace, flush, seen = retrain_check.os.replace, retrain_check.fsync_dir, []

    def failing_replace(source, target, *args, **kwargs):
        live = "_retrain_" not in str(target)
        if live and str(source).endswith(".promote"):
            seen.append("promote")
            if seen.count("promote") == 2:
                raise OSError(errno.EIO, "made-up rename fault", str(target))
        result = replace(source, target, *args, **kwargs)
        if live and str(source).endswith(".before"):
            seen.append("before")
        return result

    def failing_flush(path):
        if seen[-1:] == ["before"]:
            seen.append("flush")
            raise OSError(errno.EIO, "made-up flush fault", str(path))
        return flush(path)

    with monkeypatch.context() as faults:
        faults.setattr(retrain_check.os, "replace", failing_replace)
        faults.setattr(retrain_check, "fsync_dir", failing_flush)
        launch = last_look(checked)
    reason = str(launch.get("reason"))
    assert seen[-2:] == ["before", "flush"] and {name: sha for name, sha in everything(checked).items()
                                                 if not Path(name).name.startswith(".")} == before, seen
    assert "made-up flush fault" in reason and f"All {9 if pair else 4} files of this promotion are as they were" \
        in reason, reason
    assert "refuses" not in reason and "not whole" not in reason and "stands whole" not in reason
    assert last_look(checked)["outcome"] == "completed"        # the next look goes on as today


@pytest.mark.parametrize("fault", ["first Step 6 check", "judged set aside", "second bundle", "second Step 6 check",
                                   "pair.json", "COPIES", "newer live model"])
def test_refit_failure_from_the_check_to_promoting(checked, monkeypatch, fault):
    """[s958a] Every step from the passed check to PROMOTING fails once: nothing goes live, never one model in place
    of the pair; the live model stays and no Step 6 runs."""
    from agents import retrain_check

    refit_on(checked, monkeypatch)
    calls, replace, write_text = [], retrain_check.os.replace, Path.write_text

    def once(name, real, when=lambda *args: True):
        def failing(*args, **kwargs):
            calls.extend([name] if when(*args) else [])
            if when(*args) and calls.count(name) == (2 if name.startswith("second") else 1):
                raise ValueError(f"made-up fault: {fault}")
            return real(*args, **kwargs)
        return failing

    if fault.endswith("Step 6 check"):
        monkeypatch.setattr(retrain_check.swap, "verify_step6_bundle", once(fault.split()[0] + " step6",
                                                                            retrain_check.swap.verify_step6_bundle))
    elif fault == "second bundle":
        monkeypatch.setattr(retrain_check, "_bundle", once("second bundle", retrain_check._bundle))
    elif fault == "judged set aside":
        monkeypatch.setattr(retrain_check.os, "replace", lambda source, target, *a, **k: (_ for _ in ()).throw(
            OSError(5, "made-up fault: judged set aside")) if f"/{JUDGED_DIR}/" in str(target) and "_retrain_" in
            str(target) else replace(source, target, *a, **k))
    elif fault == "pair.json":
        monkeypatch.setattr(Path, "write_text", lambda self, *a, **k: (_ for _ in ()).throw(
            OSError(5, "made-up fault: pair.json")) if self.name == "pair.json" else write_text(self, *a, **k))
    elif fault == "COPIES":
        monkeypatch.setattr(retrain_check, "append_jsonl", once("COPIES", retrain_check.append_jsonl,
                                                                lambda path, row: row.get("event") == "COPIES"))
    else:
        live_record = checked.workspace / RECORD        # during a training the current folder is the clone
        after(checked, 4, lambda: write(live_record, dict(json.loads(live_record.read_text()), by_hand=True)))
    hand = digest(Path(RECORD))
    launch = look(checked)
    live = checked.live()
    assert "6 live" not in checked.steps() and not checked.clones() and not leftovers(), launch
    assert {name: live[name] for name in live if name != RECORD} == {
        name: checked.old[name] for name in checked.old if name != RECORD}
    assert (digest(Path(RECORD)) == hand) == (fault != "newer live model")      # a newer live model stays
    assert not Path(JUDGED_DIR, "pair.json").exists() and launch["outcome"] != "completed"
    assert ("another model went live" if fault == "newer live model" else "made-up fault") in str(launch.get("reason"))
