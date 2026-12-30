"""Synthetic entry and handoff tests for item 54."""
import importlib
import hashlib
import json
import os
import tempfile
import socket
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_watcher_loop_lane_a as lane

W = lane.WL()


def entry():
    try:
        return importlib.import_module("scripts.practice.run_practice_loop")
    except ModuleNotFoundError as exc:
        if exc.name != "scripts.practice.run_practice_loop":
            raise
        pytest.fail("item 54 practice entry is missing")


def test_candidate_handoff(tmp_path, monkeypatch):
    monkeypatch.setattr(lane, "WORK", tmp_path)
    if not (lane.REPO / "scripts/practice/run_practice_loop.py").exists():
        f = lane.make_ws("stock")
        rc, watcher = lane.run_loop(f)
        assert rc == 0 and [s for s, _ in watcher.calls] == [6]
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch) as args:
        ws, paths = runner.receivers(tmp_path / "learner")
        watcher = stand_in(runner, monkeypatch, tmp_path / "learner")
        before = paths["current"].read_bytes()
        original = runner.grade_candidate
        calls = []

        def check_grade(out, bound, receivers, arm, options):
            assert receivers["current"].read_bytes() == before
            assert receivers["candidate"].read_bytes() != before
            assert [step for step, _ in watcher.calls] == [6]
            assert Path(watcher.calls[-1][1]["survivors_scored"]).name == "scored.json"
            assert runner.PC.OutcomeKnown(receivers["known"]).known(("2020-01-22", "evening"))
            calls.append(arm)
            return original(out, bound, receivers, arm, options)

        monkeypatch.setattr(runner, "grade_candidate", check_grade)
        real = tmp_path / "real"
        real.mkdir()
        (real / "predictions").mkdir()
        for name in ("outcome_known.jsonl", "pool_grades.jsonl", "sealed_pools.jsonl",
                     "owner_notices.jsonl", "receipt.jsonl"):
            (real / "predictions" / name).write_text(name)
        (real / "daily3_current.json").write_text("stand-in pointer")
        real_before = lane.tree_hash(real)
        monkeypatch.chdir(real)
        protected_receivers = (paths["grades"], paths["release"], paths["notices"],
                               runner.PC.lock_path(paths["grades"]))
        for receiver in protected_receivers:
            receiver.symlink_to(real / "predictions" / "pool_grades.jsonl")
            assert runner.main(args) == 2
            receiver.unlink()
        os.link(real / "predictions" / "pool_grades.jsonl", paths["grades"])
        assert runner.main(args) == 2
        paths["grades"].unlink()
        assert not (tmp_path / "learner" / runner.CLAIM).exists()
        with runner.claim(tmp_path / "learner" / runner.CLAIM):
            assert runner.main(args) == 2
        assert not watcher.calls

        stage = runner.k3.do_stage
        def cut_before_stage(_args):
            raise OSError("test cut after seal")

        monkeypatch.setattr(runner.k3, "do_stage", cut_before_stage)
        assert runner.main(args) == 2
        assert not paths["candidate"].exists()

        def cut_after_stage(stage_args):
            stage(stage_args)
            raise OSError("test cut after stage")

        monkeypatch.setattr(runner.k3, "do_stage", cut_after_stage)
        assert runner.main(args) == 2
        assert paths["candidate"].exists()
        monkeypatch.setattr(runner.k3, "do_stage", stage)

        def cut_after_grade(*grade_args):
            check_grade(*grade_args)
            raise OSError("test cut after grade")

        monkeypatch.setattr(runner, "grade_candidate", cut_after_grade)
        assert runner.main(args) == 2
        assert paths["current"].read_bytes() == before
        monkeypatch.setattr(runner, "grade_candidate", check_grade)
        replace = runner.k3._replace_file

        def cut_after_move(path, payload):
            replace(path, payload)
            if path == paths["current"]:
                raise OSError("test cut after current move")

        monkeypatch.setattr(runner.k3, "_replace_file", cut_after_move)
        assert runner.main(args) == 2
        assert [r["phase"] for r in runner.k3._release_lines(paths["release"])] == ["releasing"]
        monkeypatch.setattr(runner.k3, "_replace_file", replace)
        monkeypatch.setattr(runner, "grade_candidate", original)
        assert runner.main(args) == 0
        assert calls == ["step6_k20", "step6_k20"]
        assert paths["current"].read_bytes() == paths["candidate"].read_bytes()
        all_grades = runner.PC._read_grades(ws.grades)
        genesis, *grades = all_grades
        assert genesis["state"] == "ERROR_MISSING"
        assert len(grades) == 3
        assert all(grade["state"] in {"GRADED_HIT", "GRADED_MISS"} for grade in grades)
        assert grades[-1]["grading_dataset_sha256"] == runner.read(paths["current"])["sha256"]
        releases = runner.k3._release_lines(paths["release"])
        assert [r["phase"] for r in releases] == ["releasing", "released"] * 3
        assert [r["sha256"] for r in releases[1::2]] == [
            grade["grading_dataset_sha256"] for grade in grades]
        assert runner.main(args) == 0
        assert len(watcher.calls) == 3
        assert runner.PC._read_grades(ws.grades) == all_grades
        assert lane.tree_hash(real) == real_before


def stand_in(runner, monkeypatch, out, modes=None, allowed_rc=0):
    class Watcher(lane.FakeWatcher):
        def _step5(self):
            super()._step5()
            side = out / "models" / "reinforcement" / "best_model.meta.json"
            metadata = runner.read(side)
            metadata["checkpoint_path"] = str(side.with_name("best_model.cbm"))
            side.write_text(json.dumps(metadata))

    watcher = Watcher(out, modes)

    def launch(a, out, request):
        _, paths = runner.receivers(out)
        assert request == runner.workspace.sha256_file(paths["current"])
        assert not paths["candidate"].exists() or (
            paths["current"].read_bytes() == paths["candidate"].read_bytes())
        ws, _ = runner.receivers(out)
        with runner.cwd(out):
            rc = runner.loop.LoopRunner(watcher, ws, primary_k=a.primary_k, seal_k=[a.primary_k],
                                        practice_request=request,
                                        fixture=getattr(a, "loop_replay_approval_fixture", None)).run()
            assert rc == allowed_rc, json.dumps(lane.cycle_state({"root": out}))

    monkeypatch.setattr(runner, "launch_learner", launch)
    return watcher


@contextmanager
def practice_setup(runner, tmp_path, monkeypatch, expected_setup=0, holdout=3, survivors=None,
                   calendar=None, first_model=None):
    from scripts.practice import practice_streams as generator

    set_synthetic_halt_paths(tmp_path, monkeypatch)
    real_git = runner.workspace._git

    def copy_test_programs(arguments, cwd=None):
        if arguments[0] != "clone":
            return real_git(arguments, cwd=runner.REPO)
        target = Path(arguments[-1])
        tracked = runner.subprocess.check_output(["git", "ls-files", "-z"], cwd=runner.REPO)
        configs = {"distributed_config.json", "rig_profiles_config.json",
                   "optimal_scorer_config.json", "models/feature_manifest.json"}
        packages = {"agents", "miner", "models", "scripts", "utils"}
        for name in filter(None, tracked.decode().split("\0")):
            rel = Path(name)
            if not (name in configs
                    or len(rel.parts) == 1 and rel.suffix in {".py", ".sh"}
                    or rel.parts[0] in packages and rel.suffix == ".py"
                    or rel.parts[0] == "agent_manifests" and rel.suffix == ".json"):
                continue
            dst = target / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(runner.REPO / rel, dst)
            dst.chmod(dst.stat().st_mode & ~0o022)

    monkeypatch.setattr(runner.workspace, "_git", copy_test_programs)
    resolve = runner.workspace.resolve_in_clone

    def local_resolve(clone, nodes):
        config = Path(clone) / "rig_profiles_config.json"
        text = config.read_text()
        config.write_text(text.replace('"zeus-ubuntu-vm"', json.dumps(socket.gethostname())))
        return resolve(clone, nodes)

    monkeypatch.setattr(runner.workspace, "resolve_in_clone", local_resolve)
    with tempfile.TemporaryDirectory(dir=tmp_path, prefix="lb54_test_") as storage:
        private = Path(storage) / "private"
        out = tmp_path / "learner"
        spec = {"calendar": calendar or {"n_days": 23}}
        spec_path = tmp_path / "spec.json"
        spec_path.write_text(json.dumps(spec))
        rows, _ = generator.build_practice(spec)
        prefix, _ = generator.split_published(rows, holdout)
        scored = tmp_path / "scored.json"
        model = tmp_path / "best_model.cbm"
        sidecar = tmp_path / "best_model.meta.json"
        scored.write_text('[{"seed": 1}]')
        model.write_text("synthetic model")
        sidecar.write_text(json.dumps({"checkpoint_path": str(model), "data_context": {
            "training_input": {"schema": "tfm.step5.training_input.v1", "rows": 1,
                               "file_sha256": runner.workspace.sha256_file(scored)}}}))
        if first_model is not None:
            first_model(scored, model, sidecar, prefix)
        proof = tmp_path / "proof.json"
        proof.write_text(json.dumps({"prefix_sha256": hashlib.sha256(
            generator._dumps_daily3(prefix)).hexdigest(), **{
            k + "_sha256": runner.workspace.sha256_file(v)
            for k, v in {"scored": scored, "model": model, "sidecar": sidecar}.items()}}))
        setup = ["setup", "--workspace", str(out), "--private", str(private), "--stream-id",
                 "synthetic", "--spec", str(spec_path), "--holdout", str(holdout),
                 "--scored", str(scored), "--sidecar", str(sidecar), "--model", str(model),
                 "--checkpoint-proof", str(proof)]
        if survivors is not None:
            setup += ["--survivors", str(survivors)]
        assert runner.main(setup) == expected_setup
        args = ["run", "--workspace", str(out), "--private", str(private), "--primary-k", "20"]
        yield args


def test_bound_replay_refuses_crossed_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(lane, "WORK", tmp_path)
    f = lane.make_ws("stock")
    rc, watcher = lane.run_loop(f, args=(str(tmp_path / "foreign.json"),))
    assert rc == "STREAM_CROSSED"
    assert not watcher.calls

    # Historical partial K2 invocation on a disposable stand-in real tree.
    from chapter_13_diagnostics import load_sealed_grading

    rc, _ = lane.run_loop(f)
    assert rc == 0
    lane.publish_next(f)
    real = tmp_path / "partial-k2"
    (real / "predictions").mkdir(parents=True)
    (real / "predictions" / "outcome_known.jsonl").write_bytes(
        (f["led"] / "outcome_known.jsonl").read_bytes())
    monkeypatch.chdir(real)
    _, _, result = load_sealed_grading(
        dataset_pointer=str(f["pub"] / "daily3_current.json"),
        sealed_ledger=str(f["led"] / "sealed_pools.jsonl"))
    assert result["due_grade"]["state"] in {"GRADED_HIT", "GRADED_MISS"}
    assert result["due_grade"]["newly_written"] is True
    assert (real / "predictions" / "pool_grades.jsonl").is_file()


def test_practice_marker_requires_bound_request(tmp_path, monkeypatch):
    monkeypatch.setattr(lane, "WORK", tmp_path)
    f = lane.make_ws("stock")
    path = f["root"] / "loop_workspace.json"
    marker = json.loads(path.read_text())
    marker["practice"] = {"schema": "tfm.practice_loop.v1"}
    path.write_text(json.dumps(marker))
    rc, watcher = lane.run_loop(f)
    assert rc == "PRACTICE_REQUEST_REQUIRED"
    assert not watcher.calls


def test_damaged_release_stops_next_cycle(tmp_path, monkeypatch):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch) as args:
        ws, paths = runner.receivers(tmp_path / "learner")
        watcher = stand_in(runner, monkeypatch, tmp_path / "learner")
        stage = runner.k3.do_stage

        def damage_after_stage(opts):
            stage(opts)
            Path(ws.ledger).write_bytes(b"")

        monkeypatch.setattr(runner.k3, "do_stage", damage_after_stage)
        assert runner.main(args) == 1
        assert runner.PC._read_grades(ws.grades)[-1]["state"] == "ERROR_SEAL_DAMAGED"
        assert paths["current"].read_bytes() == paths["candidate"].read_bytes()
        assert runner.k3._release_lines(paths["release"])[-1]["seal_damaged_not_counted"]
        assert paths["notices"].is_file()
        assert runner.main(args) == 2
        assert len(watcher.calls) == 1


def test_failed_step_stops_before_vault(tmp_path, monkeypatch):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch) as args:
        ws, paths = runner.receivers(tmp_path / "learner")
        watcher = stand_in(runner, monkeypatch, tmp_path / "learner", {6: "fail"}, allowed_rc=1)
        old_known = paths["known"].read_bytes()
        assert runner.main(args) == 2
        assert paths["known"].read_bytes() == old_known
        assert not paths["candidate"].exists()
        private = Path(args[args.index("--private") + 1])
        runner.k3.do_stage(SimpleNamespace(root=paths["root"], stream_id=ws.stream_id, primary_arm="step6_k20",
                                           delay_config=paths["root"] / "delay.json",
                                           source=f"vault:{runner.vault_path(private, ws.stream_id)}"))
        foreign = paths["candidate"].read_bytes()
        assert runner.main(args) == 2
        assert paths["candidate"].read_bytes() == foreign
        assert len(watcher.calls) == 1
        assert not paths["release"].exists()


def test_ready_publication_failure_refuses_partial_workspace(tmp_path, monkeypatch):
    runner = entry()

    saved_write = runner.workspace.write_json_atomic
    load = runner.load_generator

    def ready_write(path, payload):
        saved_write(path, payload)
        if Path(path).name == runner.READY:
            raise OSError("injected ready directory sync failure")

    def generator_with_failed_write(private):
        generator = load(private)

        def fail(path, data):
            raise OSError("injected generator write failure")

        generator._create = fail
        return generator

    def bad_sync(path):
        raise OSError("injected setup sync failure")

    for name, module, method, failure in (
            ("write", runner, "load_generator", generator_with_failed_write),
            ("sync", runner, "sync_tree", bad_sync),
            ("ready", runner.workspace, "write_json_atomic", ready_write)):
        case = tmp_path / name
        case.mkdir(mode=0o700)
        with monkeypatch.context() as patch:
            patch.setattr(module, method, failure)
            with practice_setup(runner, case, patch, expected_setup=2) as args:
                marker = case / "learner" / runner.READY
                assert not marker.exists()
                assert runner.main(args) == 2
                assert not (marker.parent / runner.CLAIM).exists()

    fresh = tmp_path / "fresh"
    fresh.mkdir(mode=0o700)
    with practice_setup(runner, fresh, monkeypatch):
        assert (fresh / "learner" / runner.READY).is_file()


def test_missing_known_key_stays_unproven(tmp_path, monkeypatch):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch) as args:
        ws, paths = runner.receivers(tmp_path / "learner")
        stand_in(runner, monkeypatch, tmp_path / "learner")
        before = paths["current"].read_bytes()
        stage = runner.k3.do_stage

        def remove_known_line(opts):
            stage(opts)
            lines = paths["known"].read_text().splitlines(keepends=True)
            target = runner.read(paths["candidate"])["last_draw"]
            paths["known"].write_text("".join(
                line for line in lines if any(json.loads(line).get(key) != value
                                              for key, value in target.items())))

        monkeypatch.setattr(runner.k3, "do_stage", remove_known_line)
        assert runner.main(args) == 2
        assert runner.PC._read_grades(ws.grades)[-1]["state"] == "ERROR_SEAL_UNPROVEN"
        assert paths["current"].read_bytes() == before
        assert not paths["release"].exists()


def cli_path(args, option):
    return Path(args[args.index(option) + 1])


def test_marker_does_not_lead_to_private_storage(tmp_path, monkeypatch):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch) as args:
        marker = runner.read(tmp_path / "learner" / runner.READY)
        assert "source" not in marker
        private = cli_path(args, "--private")
        assert runner.REPO not in private.parents


def test_setup_with_real_directory_check(tmp_path, monkeypatch):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch):
        assert (tmp_path / "learner" / runner.READY).exists()


def test_abstained_cycle_releases_and_next_draw_runs(tmp_path, monkeypatch):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch, holdout=2) as args:
        watcher = stand_in(runner, monkeypatch, tmp_path / "learner", {6: "abstain"})
        ws, _ = runner.receivers(tmp_path / "learner")
        run_step = watcher.run_step

        def abstain_once(step, params, _loop=None):
            result = run_step(step, params, _loop=_loop)
            watcher.modes.clear()
            return result

        monkeypatch.setattr(watcher, "run_step", abstain_once)
        assert runner.main(args) == 0
        genesis, first, second = runner.PC._read_grades(ws.grades)
        assert genesis["state"] == "ERROR_MISSING"
        assert first["state"] == "ABSTAINED"
        assert second["state"] in {"GRADED_HIT", "GRADED_MISS"}
        assert [s for s, _ in watcher.calls] == [6, 6]


@pytest.mark.parametrize("cut", ["after_seal", "before_dispatch"])
def test_learner_killed_mid_cycle_resumes(tmp_path, monkeypatch, cut):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch, holdout=1) as args:
        out = tmp_path / "learner"
        watcher = stand_in(runner, monkeypatch, out, {6: "ok_then_kill"} if cut == "after_seal" else {})
        original = watcher.run_step
        if cut == "before_dispatch":
            def interrupt(step, params, _loop=None):
                if step == 6:
                    raise lane.SimKill("before Step 6 dispatch")
                return original(step, params, _loop=_loop)

            watcher.run_step = interrupt
        ws, paths = runner.receivers(out)
        with pytest.raises(lane.SimKill):
            runner.main(args)
        watcher.modes, watcher.run_step = {}, original
        assert not paths["candidate"].exists()
        assert runner.main(args) == 0
        assert len(Path(ws.ledger).read_text().splitlines()) == 1
        assert sum(step == 6 for step, _ in watcher.calls) == 1


def test_direct_publisher_and_import_are_refused(tmp_path, monkeypatch):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch):
        out = str(tmp_path / "learner")
        with pytest.raises(runner.workspace.Refused):
            runner.workspace.cmd_publish(SimpleNamespace(workspace=out, history="x", upto=1,
                                                        lineage_id=None, published_utc=None,
                                                        no_outcome_known=False))
        with pytest.raises(runner.workspace.Refused):
            runner.workspace.cmd_import_checkpoint(SimpleNamespace(workspace=out, scored="x",
                                                                  sidecar="x", model="x"))


def test_learner_entry_forwards_device_setting(tmp_path, monkeypatch):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch, holdout=1) as args:
        out = tmp_path / "learner"
        private = cli_path(args, "--private")
        import agents.watcher_agent as agent
        original_launch = runner.launch_learner
        watcher = stand_in(runner, monkeypatch, out)
        monkeypatch.setattr(runner, "launch_learner", original_launch)
        monkeypatch.setattr(agent, "WatcherAgent", lambda config: watcher)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "item54-test-token")
        calls = []

        def dispatch(cmd, **kwargs):
            if "_learn" not in cmd:
                return original_run(cmd, **kwargs)
            calls.append(cmd)
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "item54-test-token"
            assert kwargs["env"]["TFM_WATCHER_HALT_PATH"] == os.environ["TFM_WATCHER_HALT_PATH"]
            assert all(str(private) not in str(value) for value in [cmd, kwargs["env"]])
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
            assert runner.main(cmd[3:]) == 0
            return SimpleNamespace(returncode=0)

        with monkeypatch.context() as scoped:
            original_run = runner.subprocess.run
            scoped.setattr(runner.subprocess, "run", dispatch)
            assert runner.main(args) == 0
        assert len(calls) == 1
        assert [step for step, _ in watcher.calls] == [6]
        assert runner.read(out / runner.PHASE)["learner_isolation"] == "separate_folders"
        assert all(str(private) not in str(params) for _, params in watcher.calls)


@pytest.mark.parametrize("marker", [None, {"practice": {"schema": "tfm.practice_loop.v1"}}])
def test_unapproved_extra_steps_are_refused(marker):
    ctx = {"cycle_id": "c", "watched_pointer": {"sha256": "0" * 64},
           "practice_request": "0" * 64, "params": {}}
    dec = {"cycle_id": "c", "steps": [1, 2, 3, 4, 5, 6], "needs_approval": False,
           "origin": "practice_full_cycle"}
    assert "step_rule" in W.decision_unbound(ctx, dec, marker)


def test_b179_holds_abstention_until_candidate_intake(tmp_path, monkeypatch):
    from chapter_13_diagnostics import load_sealed_grading

    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch, holdout=1) as args:
        out = tmp_path / "learner"
        ws, paths = runner.receivers(out)
        stand_in(runner, monkeypatch, out, {6: "abstain"})
        original_stage = runner.k3.do_stage
        with monkeypatch.context() as scoped:
            def interrupt(_opts):
                raise OSError("after seal, before intake")

            scoped.setattr(runner.k3, "do_stage", interrupt)
            assert runner.main(args) == 2
        with runner.cwd(out):
            load_sealed_grading(dataset_pointer=str(paths["current"]), sealed_ledger=ws.ledger,
                                pool_grades=ws.grades, sealed_arm="step6_k20",
                                producer_search_dirs=[str(paths["root"])], write_grades=True,
                                outcome_known_log=str(paths["known"]))
        assert runner.PC._read_grades(ws.grades)[-1]["state"] == "PENDING"
        assert not paths["candidate"].exists()
        assert runner.k3.do_stage is original_stage
        assert runner.main(args) == 0
        assert paths["candidate"].read_bytes() == paths["current"].read_bytes()
        grade = runner.PC._read_grades(ws.grades)[-1]
        assert grade["state"] == "ABSTAINED"
        assert grade["grading_dataset_sha256"] == runner.read(paths["current"])["sha256"]


def test_late_seal_is_not_frozen_at_candidate_grade(tmp_path, monkeypatch):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch) as args:
        ws, paths = runner.receivers(tmp_path / "learner")
        stand_in(runner, monkeypatch, tmp_path / "learner")
        before = paths["current"].read_bytes()
        target = runner.PC.next_draw_key(runner.PC.draw_key(runner.read(paths["current"])["last_draw"]))
        # Simulate a clock fault: the outcome was known before the learner sealed.
        runner.PC.append_outcome_known(paths["known"], [target], "2000-01-01T00:00:00Z",
                                       source="synthetic-test", run_id="late-seal")
        original = runner.grade_candidate

        def grade(out, bound, receivers, arm, options):
            assert receivers["current"].read_bytes() == before
            assert receivers["candidate"].read_bytes() != before
            return original(out, bound, receivers, arm, options)

        monkeypatch.setattr(runner, "grade_candidate", grade)
        assert runner.main(args) == 1
        candidate = runner.read(paths["candidate"])
        grade_record = runner.PC._read_grades(ws.grades)[-1]
        assert grade_record["state"] == "ERROR_NOT_FROZEN"
        assert grade_record["grading_dataset_sha256"] == candidate["sha256"]
        assert runner.read(paths["current"]) == candidate
        assert runner.main(args) == 2


def test_twelve_draws_with_replay_approval_and_real_kills(tmp_path, monkeypatch):
    import argparse
    import signal

    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch, holdout=12) as args:
        out = tmp_path / "learner"
        ws, paths = runner.receivers(out)
        watcher = stand_in(runner, monkeypatch, out)
        fixture = tmp_path / "requests.json"
        current = runner.read(paths["current"])["last_draw"]
        key = runner.PC.draw_key(current)
        for _ in range(6):
            key = runner.PC.next_draw_key(key)
        day, session = key
        fixture.write_text(json.dumps({"schema": W.SCHEMA_FIXTURE, "requests": [{
            "request_id": "practice-review", "graded_draw": {"date": day, "session": session},
            "steps": [3, 5, 6]}]}))
        args += ["--loop-replay-approval-fixture", str(fixture)]
        stage = runner.k3.do_stage
        sealed = []

        def check_before_intake(opts):
            latest = W._cycle_dirs(ws)[-1]
            hand = runner.read(Path(latest) / "cycle.json")["hand_on"]
            target = runner.PC.draw_key(hand["target"])
            assert not runner.PC.OutcomeKnown(paths["known"]).known(target)
            assert (hand["ledger_line"], hand["line_sha256"]) in runner.PC.read_receipts(ws.receipts)
            sealed.append(target)
            return stage(opts)

        monkeypatch.setattr(runner.k3, "do_stage", check_before_intake)
        released = []
        release = runner.k3.do_release

        def capture_release(opts):
            result = release(opts)
            published = runner.read(paths["current"])
            grade = runner.PC._read_grades(ws.grades)[-1]
            assert grade["grading_dataset_sha256"] == published["sha256"]
            assert grade["state"] in {runner.PC.GRADED_HIT, runner.PC.GRADED_MISS}
            released.append((published["last_draw"], grade["state"]))
            return result

        monkeypatch.setattr(runner.k3, "do_release", capture_release)
        assert runner.main(args) == 0
        assert len(released) == 6
        latest = Path(W._cycle_dirs(ws)[-1])
        pending = runner.read(latest / "pending.json")
        assert pending["request_id"] == "practice-review"
        assert runner.read(latest / "decision.json")["needs_approval"]
        before = paths["current"].read_bytes()
        assert [step for step, _ in watcher.calls] == [6] * 6
        assert runner.main(args) == 0
        assert paths["current"].read_bytes() == before
        assert [step for step, _ in watcher.calls] == [6] * 6
        assert len(sealed) == 6
        parser = argparse.ArgumentParser()
        W.add_arguments(parser)
        approval = parser.parse_args(["--approve-loop", latest.name, "--request-id",
                                      pending["request_id"]])
        with runner.cwd(out):
            wrong = parser.parse_args(["--approve-loop", latest.name, "--request-id", "wrong"])
            assert W.main_entry(watcher, wrong) == 2
            assert [step for step, _ in watcher.calls] == [6] * 6
            assert W.main_entry(watcher, approval) == 0
        assert runner.read(latest / "approval.json")["state"] == W.A_APPROVED_COMPLETE
        assert paths["current"].read_bytes() == before
        def cut_after(operation, should_cut):
            def cut(*op_args, **op_kwargs):
                result = operation(*op_args, **op_kwargs)
                if should_cut(*op_args):
                    os.kill(os.getpid(), signal.SIGKILL)
                return result
            return cut

        def kill_before_stage(_options):
            os.kill(os.getpid(), signal.SIGKILL)

        cuts = [
            (runner.k3, "do_stage", kill_before_stage),
            (runner.k3, "do_stage", cut_after(runner.k3.do_stage, lambda *_: True)),
            (runner, "grade_candidate", cut_after(runner.grade_candidate, lambda *_: True)),
            (runner.k3, "_replace_file", cut_after(runner.k3._replace_file,
                                                  lambda path, *_: path == paths["current"])),
        ]
        for module, name, replacement in cuts:
            with monkeypatch.context() as child:
                child.setattr(module, name, replacement)
                pid = os.fork()
                if pid == 0:
                    os._exit(runner.main(args))
                _, status = os.waitpid(pid, 0)
            assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL

        assert runner.main(args) == 0
        assert runner.main(args) == 0
        cycles = [d for d in W._cycle_dirs(ws) if (Path(d) / "cycle.json").exists()]
        releases = [r for r in runner.k3._release_lines(paths["release"]) if r["phase"] == "released"]
        grades = runner.PC._read_grades(ws.grades)[1:]
        seals = runner.PC.read_ledger(ws.ledger)
        assert len(cycles) == len(releases) == len(grades) == len(seals) == 12
        targets = [runner.PC.draw_key(release["keys"][0]) for release in releases]
        assert len(set(targets)) == 12
        assert targets == [runner.PC.draw_key(grade["target"]) for grade in grades]
        assert targets == [runner.PC.draw_key(record["target"]) for _, _, record, _ in seals]
        assert [g["grading_dataset_sha256"] for g in grades] == [r["sha256"] for r in releases]
        assert [step for step, _ in watcher.calls] == [6] * 6 + [3, 5, 6] + [6] * 5
        released = [(release["keys"][0], grade["state"]) for release, grade in zip(releases, grades)]
        for i, (directory, (draw, grade)) in enumerate(zip(cycles, released)):
            decision = runner.read(Path(directory) / "decision.json")
            steps = [child["step"] for child in
                     W.child_states(Path(directory) / "children.jsonl").values()
                     if child["kind"] == "step" and child["state"] == "ended"]
            assert steps == ([3, 5, 6] if i == 6 else [6])
            assert decision["needs_approval"] == (i == 6)
            print("DRAW", json.dumps([draw, steps, grade, decision["origin"]]))


def test_step1_dispatch_label_in_practice_and_replay(tmp_path, monkeypatch):
    runner = entry()
    monkeypatch.setattr(lane, "WORK", tmp_path)
    replay = lane.make_ws("ordinary")
    assert lane.run_loop(replay)[0] == 0
    replay_ctx = lane.jread(lane.last_cycle(replay) / "context.json")
    with practice_setup(runner, tmp_path, monkeypatch, holdout=1) as args:
        out = tmp_path / "learner"
        ws, _ = runner.receivers(out)
        stand_in(runner, monkeypatch, out)
        assert runner.main(args) == 0
        sealed_cycle, = (d for d in W._cycle_dirs(ws) if (d / "cycle.json").exists())
        practice_ctx = runner.read(sealed_cycle / "context.json")
    assert replay_ctx["histories"]["mode"] == practice_ctx["histories"]["mode"] == "step1"
    assert replay_ctx["labels"] == practice_ctx["labels"] == [
        "DEVELOPMENT_DATA", "DISPATCH_DEMONSTRATION"]


@pytest.mark.parametrize("cut_draw", [1, 2])
def test_restart_after_version_link(tmp_path, monkeypatch, cut_draw):
    import signal

    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch) as args:
        out = tmp_path / "learner"
        ws, paths = runner.receivers(out)
        stand_in(runner, monkeypatch, out)
        original_link = os.link
        initial_version = runner.read(paths["current"])
        stages = 0

        def kill_after_link(source, dest, *pargs, **kwargs):
            nonlocal stages
            original_link(source, dest, *pargs, **kwargs)
            dest = Path(dest)
            if dest.parent == paths["root"] and runner.k3.STRICT_VERSION_FILE_RE.fullmatch(dest.name):
                stages += 1
                if stages == cut_draw:
                    os.kill(os.getpid(), signal.SIGKILL)

        with monkeypatch.context() as child:
            child.setattr(os, "link", kill_after_link)
            pid = os.fork()
            if pid == 0:
                try:
                    rc = runner.main(args)
                except BaseException:
                    os._exit(99)
                os._exit(rc)
            _, status = os.waitpid(pid, 0)
        assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL
        temp, = paths["root"].glob(".*.part")
        final = temp.with_name(temp.name[1:].removesuffix(f".{pid}.part"))
        assert temp.samefile(final) and final.stat().st_nlink == 2

        if cut_draw == 1:
            def remains_refused(alias, version=final):
                before = paths["current"].read_bytes()
                assert runner.main(args) == 2
                assert paths["current"].read_bytes() == before
                assert alias.samefile(version)

            body = final.read_bytes()
            final.write_bytes(body[:-1])
            remains_refused(temp)
            final.write_bytes(body)

            # A complete version with its own correct digest that contains a different draw.
            wrong_rows = json.loads(body)
            wrong_rows[-1]["draw"] = (wrong_rows[-1]["draw"] + 1) % 1000
            wrong_body = json.dumps(wrong_rows, separators=(",", ":")).encode("ascii")
            wrong_final = final.with_name(final.name[:-18] + "-" +
                                          hashlib.sha256(wrong_body).hexdigest()[:12] + ".json")
            wrong_temp = wrong_final.with_name(f".{wrong_final.name}.{pid}.part")
            final.rename(wrong_final)
            temp.rename(wrong_temp)
            wrong_final.write_bytes(wrong_body)
            remains_refused(wrong_temp, wrong_final)
            wrong_final.write_bytes(body)
            wrong_temp.rename(temp)
            wrong_final.rename(final)

            external = tmp_path / temp.name
            temp.rename(external)
            remains_refused(external)
            external.rename(temp)

            third = tmp_path / "third"
            os.link(final, third)
            remains_refused(temp)
            assert third.samefile(final)
            third.unlink()

        assert runner.main(args) == 0
        assert not temp.exists() and final.stat().st_nlink == 1
        grades = runner.PC._read_grades(ws.grades)
        graded = grades[1:]
        releases = [r for r in runner.k3._release_lines(paths["release"]) if r["phase"] == "released"]
        target = runner.PC.draw_key(initial_version["last_draw"])
        keys = []
        for _ in range(3):
            target = runner.PC.next_draw_key(target)
            keys.append(target)
        assert [runner.PC.draw_key(r["keys"][0]) for r in releases] == keys
        assert [g["grading_dataset_sha256"] for g in graded] == [r["sha256"] for r in releases]
        assert all(g["state"] in (runner.PC.GRADED_HIT, runner.PC.GRADED_MISS) for g in graded)
        assert runner.main(args) == 0
        assert runner.PC._read_grades(ws.grades) == grades


def test_approved_retrain_receives_pinned_histories(tmp_path, monkeypatch):
    import argparse
    from agents import watcher_agent as agent
    from utils.dataset_histories import split_history

    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch, holdout=2) as args:
        out = tmp_path / "learner"
        ws, paths = runner.receivers(out)
        original_launch = runner.launch_learner
        watcher = stand_in(runner, monkeypatch, out)
        monkeypatch.setattr(runner, "launch_learner", original_launch)
        monkeypatch.setattr(agent, "WatcherAgent", lambda config: watcher)
        original_run = runner.subprocess.run

        def dispatch(cmd, **kwargs):
            if "_learn" not in cmd:
                return original_run(cmd, **kwargs)
            assert runner.main(cmd[3:]) == 0
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(runner.subprocess, "run", dispatch)
        fixture = tmp_path / "approval.json"
        cur = runner.current_pointer(paths, ws)
        day, session = runner.PC.next_draw_key(runner.PC.draw_key(cur.last_draw))
        fixture.write_text(json.dumps({"schema": W.SCHEMA_FIXTURE, "requests": [{
            "request_id": "pinned-review", "graded_draw": {"date": day, "session": session},
            "steps": [3, 5, 6]}]}))
        args += ["--loop-replay-approval-fixture", str(fixture)]
        assert runner.main(args) == 0
        assert [step for step, _ in watcher.calls] == [6]
        cycle = Path(W._cycle_dirs(ws)[-1])
        pending = runner.read(cycle / "pending.json")
        parser = argparse.ArgumentParser()
        W.add_arguments(parser)
        approval = parser.parse_args(["--approve-loop", cycle.name, "--request-id",
                                      pending["request_id"]])
        with runner.cwd(out):
            assert W.main_entry(watcher, approval) == 0
        assert [step for step, _ in watcher.calls] == [6, 3, 5, 6]
        rows = runner.PC.load_rows(runner.current_pointer(paths, ws).path)
        assert runner.PC.draw_key(rows[-1]) == (day, session)
        values = [r["draw"] for r in rows]
        split, train, holdout = split_history(values)
        assert train and holdout
        train_path = cycle / "train_history.json"
        holdout_path = cycle / "holdout_history.json"
        assert [params.get("training_curves") for _, params in watcher.calls] == [None, None, True, None]  # [B128 c]
        for _, params in watcher.calls[1:3]:
            assert params.get("train_history") == str(train_path)
            assert params.get("holdout_history") == str(holdout_path)
            assert params.get("lottery_data") == str(train_path)
            assert runner.read(train_path) == values[:split] == train
            assert runner.read(holdout_path) == values[split:] == holdout
        for directory in W._cycle_dirs(ws):
            context = runner.read(Path(directory) / "context.json")
            assert context["histories"]["mode"] == "pinned"
            assert context["labels"] == ["DEVELOPMENT_DATA"]


def test_four_draws_are_counted_before_release(tmp_path, monkeypatch):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch, holdout=4) as args:
        out = tmp_path / "learner"
        ws, paths = runner.receivers(out)
        stand_in(runner, monkeypatch, out)
        release = runner.k3.do_release
        counts = []

        def check_release(options):
            results = [runner.read(path) for path in sorted(out.glob("loop_runs/*/c13_result.json"))]
            result = results[-1]
            assert result["sealed"]["counted_due_new"] is True
            assert not result["result"]["steps"]["triggers"].get("skipped")
            assert result["outcome"] != "no_counted_grade"
            candidate = runner.read(paths["candidate"])
            assert result["grading_identity"]["grading_dataset_sha256"] == candidate["sha256"]
            assert runner.read(paths["current"])["sha256"] != candidate["sha256"]
            cooldown = runner.read(out / ".chapter13_cooldown_state.json")
            counts.append(cooldown["runs_since_retrain"])
            return release(options)

        monkeypatch.setattr(runner.k3, "do_release", check_release)
        assert runner.main(args) == 0
        assert counts == [1, 2, 3, 4]
        grades = runner.PC._read_grades(ws.grades)[1:]
        releases = [r for r in runner.k3._release_lines(paths["release"]) if r["phase"] == "released"]
        assert len(grades) == len(releases) == 4
        assert [g["grading_dataset_sha256"] for g in grades] == [r["sha256"] for r in releases]
        assert runner.main(args) == 0
        assert counts == [1, 2, 3, 4]


def test_torn_intake_then_stage_link_crash(tmp_path, monkeypatch):
    import signal

    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch, holdout=1) as args:
        out = tmp_path / "learner"
        ws, paths = runner.receivers(out)
        stand_in(runner, monkeypatch, out)
        append = runner.PC._append_meta_line
        link = os.link

        def tear(path, record):
            if record["schema"] == runner.PC.SCHEMA_OUTCOME_KNOWN_DONE:
                with open(path, "ab") as handle:
                    handle.write(b'{"schema":')
                    handle.flush()
                    os.fsync(handle.fileno())
                os.kill(os.getpid(), signal.SIGKILL)
            append(path, record)

        def cut(source, dest, *positional, **keywords):
            link(source, dest, *positional, **keywords)
            dest = Path(dest)
            if dest.parent == paths["root"] and runner.k3.STRICT_VERSION_FILE_RE.fullmatch(dest.name):
                os.kill(os.getpid(), signal.SIGKILL)

        for module, name, replacement in ((runner.PC, "_append_meta_line", tear), (os, "link", cut)):
            with monkeypatch.context() as child:
                child.setattr(module, name, replacement)
                pid = os.fork()
                if pid == 0:
                    try:
                        rc = runner.main(args)
                    except BaseException:
                        os._exit(99)
                    os._exit(rc)
                _, status = os.waitpid(pid, 0)
            assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL
        journal = paths["known"].read_bytes()
        assert runner.PC.TORN_CLOSER in journal
        for damage in (b"bad\n", b"{}\n"):
            paths["known"].write_bytes(journal.replace(b'{"schema":' + runner.PC.TORN_CLOSER,
                                                        damage))
            assert runner.main(args) == 2
        paths["known"].write_bytes(journal)
        assert runner.main(args) == 0
        assert not list(paths["root"].glob(".*.part"))


def test_foreign_practice_approval_refuses_before_watcher(tmp_path, monkeypatch, capsys):
    from agents import watcher_agent

    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch, holdout=1):
        out = tmp_path / "learner"
        monkeypatch.chdir(out)
        monkeypatch.setattr(runner.sys, "argv", ["watcher_agent", "--approve-loop", "synthetic",
                                                "--request-id", "synthetic"])

        def constructor(config):
            pytest.fail("foreign practice approval constructed WATCHER")

        monkeypatch.setattr(watcher_agent, "WatcherAgent", constructor)
        with pytest.raises(SystemExit) as result:
            watcher_agent.main()
        assert result.value.code == 2
        assert "PRACTICE_WORKSPACE_PROGRAM" in capsys.readouterr().out


def test_missing_survivors_leaves_setup_dirs_absent(tmp_path, monkeypatch):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch, expected_setup=2,
                        survivors=tmp_path / "missing.npz") as args:
        private = Path(args[args.index("--private") + 1])
        assert not private.exists()
        assert not (tmp_path / "learner").exists()


@pytest.mark.parametrize("practice", [True, False])
def test_step3_script_history_guard(tmp_path, monkeypatch, practice):
    from test_item54_inputs import write_survivors

    runner = entry()
    survivors = tmp_path / "synthetic-survivors.npz"
    write_survivors(survivors)
    with practice_setup(runner, tmp_path, monkeypatch, holdout=1, survivors=survivors):
        out = tmp_path / "learner"
        ws, paths = runner.receivers(out)
        if not practice:
            ws = runner.loop.Workspace(str(out), {k: v for k, v in ws.marker.items()
                                                  if k != "practice"})
            runner.workspace.write_json_atomic(out / runner.READY, ws.marker)
        current = runner.current_pointer(paths, ws)
        histories_dir = tmp_path / "pinned"
        histories_dir.mkdir()
        rows = runner.PC.load_rows(current.path)
        histories = W.derive_histories(histories_dir, rows if practice else rows[:-2])
        config = W.LoopRunner(None, ws, practice_request="synthetic" if practice else None)
        params = config._params({
            "training_checkpoint": W.load_checkpoint(ws), "dataset": {"path": current.path},
            "stream": {"sealed_ledger": ws.ledger}, "target_draw": {"date": "2020-01-23",
            "session": "midday"}, "seal_k": [20], "histories": histories,
        })
        # Keep the real source-file checks and confine any ramdisk writes to this fixture.
        preload = out / "ramdisk_preload.sh"
        original = preload.read_text()
        assert original.count('RAMDISK_BASE="/dev/shm/prng"') == 1
        preload.write_text(original.replace('RAMDISK_BASE="/dev/shm/prng"',
                                            f'RAMDISK_BASE="{tmp_path / "ramdisk"}"'))
        stand_ins = tmp_path / "bin"
        stand_ins.mkdir()
        for tool in ("ssh", "scp"):
            stub = stand_ins / tool
            stub.write_text('#!/bin/sh\ntouch unexpected-transport\nexit 97\n')
            stub.chmod(0o700)
        (out / "scripts_coordinator.py").write_text(
            'from pathlib import Path\nPath("unexpected-job").touch()\nraise SystemExit(97)\n')
        fleet = runner.read(out / "distributed_config.json")
        for node in fleet["nodes"]:
            if node["hostname"] == "localhost":
                node["python_env"] = runner.sys.executable
        runner.workspace.write_json_atomic(out / "distributed_config.json", fleet)
        argv = ["bash", "run_step3_full_scoring.sh",
                "--train-history", params["train_history"],
                "--holdout-history", params["holdout_history"]]
        if "step2_apply" in params:
            argv.extend(["--step2-apply", params["step2_apply"]])
        env = {**os.environ, "TFM_RIG_PROFILE": "config",
               "PATH": f"{stand_ins}{os.pathsep}{os.environ['PATH']}"}
        env.pop("TFM_RIG_SET_ID", None)
        env.pop("TFM_EXECUTION_SET_NODES", None)
        if practice:
            import execution_set
            from agents.watcher_agent import WatcherAgent

            frozen = execution_set.resolve_execution_set(
                backend="legacy", invoked_by="synthetic-step3", declared_nodes=["localhost"],
                repo_root=str(out))
            monkeypatch.setattr(execution_set, "_peek_execution_set", lambda: frozen)
            WatcherAgent._hand_down_rig_profile(None, env, 3)
        result = runner.subprocess.run(argv, cwd=out, env=env, capture_output=True,
                                       text=True, timeout=30)
        output = result.stdout + result.stderr
        assert not (out / "unexpected-transport").exists()
        assert not (out / "unexpected-job").exists()
        if practice:
            assert result.returncode == 1, output
            assert "[one-dataset guard]" not in output
            assert "Source file not found" not in output
            assert "optimal_scorer_config.pin.json is missing" in output
            assert not (out / "scoring_jobs.json").exists()
            assert not (out / "unexpected-transport").exists()
            assert not (out / "unexpected-job").exists()
        else:
            assert result.returncode == 3, output
            assert "[one-dataset guard]" in output
            assert "Ramdisk preload for Step" not in output


def test_practice_approval_uses_both_stop_files_and_config(tmp_path, monkeypatch, capsys):
    from agents import watcher_agent

    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch, holdout=1):
        out = tmp_path / "learner"
        monkeypatch.chdir(out)
        monkeypatch.setattr(watcher_agent, "REPO_ROOT", str(out))
        monkeypatch.setattr(runner.loop, "__file__", str(out / "agents" / "watcher_loop.py"))
        monkeypatch.setattr(runner.sys, "argv", ["watcher_agent", "--approve-loop", "synthetic",
                                                "--request-id", "synthetic"])
        foreign_stop = tmp_path / "other-stop"
        foreign_stop.write_text("synthetic")
        monkeypatch.setenv("TFM_WATCHER_HALT_PATH", str(foreign_stop))
        configs = []

        def construct(config):
            configs.append(config)
            return object()

        monkeypatch.setattr(watcher_agent, "WatcherAgent", construct)
        monkeypatch.setattr(runner.loop, "main_entry", lambda watcher, args: 0)
        stop = out / "STOP"
        stop.write_text("synthetic")
        with pytest.raises(SystemExit) as refusal:
            watcher_agent.main()
        assert refusal.value.code == 2
        assert str(stop) in capsys.readouterr().out
        assert not configs
        stop.unlink()
        with pytest.raises(SystemExit) as refusal:
            watcher_agent.main()
        assert refusal.value.code == 2
        assert str(foreign_stop) in capsys.readouterr().out
        assert not configs
        foreign_stop.unlink()
        with pytest.raises(SystemExit) as approved:
            watcher_agent.main()
        assert approved.value.code == 0
        config, = configs
        assert config.halt_file == str(stop)
        assert config.use_llm is False


def test_second_setup_names_both_directories(tmp_path, monkeypatch, capsys):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch) as args:
        out = tmp_path / "learner"
        private = cli_path(args, "--private")
        assert runner.main([
            "setup", "--workspace", str(out), "--private", str(private),
            "--stream-id", "synthetic", "--spec", "unused", "--holdout", "1",
            "--scored", "unused", "--sidecar", "unused", "--model", "unused",
            "--checkpoint-proof", "unused",
        ]) == 2
        refusal = capsys.readouterr().err
        assert str(out) in refusal and str(private) in refusal


def set_synthetic_halt_paths(tmp_path, monkeypatch):
    from agents.safety import kill_switch

    durable = tmp_path / "main-stop"
    monkeypatch.setenv(kill_switch.HALT_PATH_SETTING, str(durable))
    monkeypatch.setattr(kill_switch, "LEGACY_HALT_PATH", str(tmp_path / "legacy-stop"))
    monkeypatch.setattr(kill_switch, "VOLATILE_ROOTS", ())
    monkeypatch.setattr(kill_switch, "_alert", kill_switch.logger.error)
    return durable


@pytest.fixture(autouse=True)
def synthetic_halt_paths(tmp_path, monkeypatch):
    return set_synthetic_halt_paths(tmp_path, monkeypatch)


@pytest.mark.parametrize("main_stop", [False, True], ids=["workspace", "main"])
def test_practice_run_stop_writes_nothing(tmp_path, monkeypatch, capsys, synthetic_halt_paths,
                                         main_stop):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch) as args:
        out = tmp_path / "learner"
        stop = synthetic_halt_paths if main_stop else out / "STOP"
        old_umask = os.umask(0o002)
        try:
            stop.touch()
        finally:
            os.umask(old_umask)
        assert stop.stat().st_mode & 0o777 == 0o664
        before = {p.relative_to(out) for p in out.rglob("*")}
        monkeypatch.setattr(runner, "advance", lambda *a: pytest.fail("advanced with stop set"))
        assert runner.main(args) == 2
        output = capsys.readouterr().err
        assert "PRACTICE_STOP" in output
        assert str(stop) in output
        assert {p.relative_to(out) for p in out.rglob("*")} == before


@pytest.mark.parametrize("main_stop", [False, True], ids=["workspace", "main"])
def test_F01_practice_stop_between_steps(tmp_path, monkeypatch, synthetic_halt_paths, main_stop):
    stop = synthetic_halt_paths if main_stop else tmp_path / "STOP"
    calls = []

    def run_step(step, params, *, _loop):
        calls.append(step)
        stop.write_text("synthetic")
        return {"rc": 0}

    runner = entry()
    watcher = SimpleNamespace(config=SimpleNamespace(force_steps=None), run_step=run_step)
    loop = runner.loop.LoopRunner(watcher, SimpleNamespace(root=str(tmp_path)),
                                  practice_request="synthetic")
    monkeypatch.setattr(loop, "_freeze", lambda ctx: None)
    with pytest.raises(runner.loop.LoopRefusal, match=str(stop)):
        loop.run_steps(str(tmp_path), {"params": {}}, [3, 5, 6])
    assert calls == [3]


def test_F13_practice_stop_before_candidate_grade(tmp_path, monkeypatch, synthetic_halt_paths):
    runner = entry()
    ws = SimpleNamespace(root=str(tmp_path))
    loop = runner.loop.LoopRunner(None, ws, practice_request="synthetic")
    stop = tmp_path / "STOP"
    loop.claim = SimpleNamespace(release=lambda: None)

    def start(role):
        assert role == "practice_grade"
        stop.write_text("synthetic")

    monkeypatch.setattr(loop, "start", start)
    monkeypatch.setattr(loop, "latest", lambda: pytest.fail("continued with stop set"))
    with pytest.raises(runner.loop.LoopRefusal, match=str(stop)):
        loop.grade_practice_candidate(tmp_path / "made-up-candidate")


def test_F04_practice_rejects_result_that_disagrees_with_written_grade(tmp_path, monkeypatch, capsys):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch, holdout=1) as args:
        out = tmp_path / "learner"
        stand_in(runner, monkeypatch, out)
        ws, paths = runner.receivers(out)
        current = paths["current"].read_bytes()
        grade_candidate = runner.grade_candidate

        def disagree(*args):
            context, result = grade_candidate(*args)
            result["sealed"]["due_grade"]["record_sha256"] = "0" * 64
            result["payload_sha256"] = runner.loop.c13_payload_sha256(result)
            return context, result

        monkeypatch.setattr(runner, "grade_candidate", disagree)
        assert runner.main(args) == 2
        assert "Chapter 13 result does not match the durable grade" in capsys.readouterr().err
        assert paths["current"].read_bytes() == current


def test_practice_step5_accepts_step3_row_stamps(tmp_path, monkeypatch):
    from utils import step2_config

    runner = entry()
    config = tmp_path / "registered-scorer.json"
    config.write_text('{"synthetic": true}')
    manifests = tmp_path / "agent_manifests"
    manifests.mkdir()
    (manifests / "full_scoring.json").write_text(json.dumps({
        "default_params": {"config": config.name}}))
    sightings = {}
    rows = []

    def run_step(step, params, *, _loop):
        sightings[step] = params
        if step == 3:
            assert params["step2_apply"] == "on"
            rows.append({"seed": 1, "metadata": {step2_config.ROW_KEY: {
                "config_sha256": step2_config.sha256_file(config), "applied": True}}})
        if step == 5:
            assert step2_config.check_row_stamps(rows, params.get("step2_apply", "off")) == {
                "rows": 1, "stamped": 1, "unstamped": 0}
            assert Path(params["step2_config"]) == config
            assert params["step2_apply"] == sightings[3]["step2_apply"]
        return {"rc": 0}

    watcher = SimpleNamespace(config=SimpleNamespace(force_steps=None), run_step=run_step)
    loop = runner.loop.LoopRunner(watcher, SimpleNamespace(root=str(tmp_path)),
                                  practice_request="synthetic")
    monkeypatch.setattr(loop, "_freeze", lambda ctx: None)
    monkeypatch.setattr(runner.loop, "_ledger_stats", lambda path: {"ends_newline": True})
    monkeypatch.setattr(runner.loop, "write_pre_seal_boundary", lambda *a: None)
    loop.ws.ledger = str(tmp_path / "synthetic-ledger.jsonl")
    context = {"params": {"step2_apply": "on"}}
    assert loop.run_steps(str(tmp_path), context, [3, 5, 6])[0]
    assert list(sightings) == [3, 5, 6]
    for step in (3, 6):
        assert "step2_config" not in sightings[step]
    assert "step2_apply" not in sightings[6]
    # No v1 list holds Step 4. The list rule is widened here only, to keep the check that a step
    # other than 3 and 5 gets neither setting.
    sightings.clear()
    rows.clear()
    monkeypatch.setattr(runner.loop, "V1_ALLOWED_STEPS", (3, 4, 5, 6))
    assert loop.run_steps(str(tmp_path), context, [3, 4, 5, 6])[0]
    assert list(sightings) == [3, 4, 5, 6]
    for step in (3, 4, 6):
        assert "step2_config" not in sightings[step]
    for step in (4, 6):
        assert "step2_apply" not in sightings[step]


def test_practice_interrupted_grade_advice_repeats(tmp_path, monkeypatch):
    runner = entry()
    ws = SimpleNamespace(root=str(tmp_path), grades="synthetic",
                         ledger=str(tmp_path / "ledger.jsonl"),
                         receipts=str(tmp_path / "receipts.jsonl"))
    loop = runner.loop.LoopRunner(None, ws, practice_request="synthetic")
    cycle = tmp_path / "cyc_synthetic"
    cycle.mkdir()
    (cycle / "context.json").write_text(json.dumps({
        "seal_k": [20], "target_draw": {"date": "2020-01-02", "session": "midday"},
        "dataset": {"sha256": "synthetic", "version_id": "synthetic"}}))
    (cycle / "grade_call.json").write_text("{}")
    loop.claim = SimpleNamespace(release=lambda: None)
    monkeypatch.setattr(loop, "start", lambda role: None)
    monkeypatch.setattr(loop, "latest", lambda: str(cycle))
    monkeypatch.setattr(loop, "_terminal", lambda *a, **kw: (cycle / "cycle.json").write_text(
        json.dumps({"state": runner.loop.STOPPED, "reason": "grade_without_decision"})))
    monkeypatch.setattr(runner.loop, "assert_no_live_children", lambda *a: None)
    monkeypatch.setattr(runner.loop, "find_durable_grade", lambda *a: [{"state": "GRADED_HIT"}])
    for code in ("PRACTICE_GRADE_INTERRUPTED", "LATEST_CYCLE_STOPPED"):
        with pytest.raises(runner.loop.LoopRefusal) as refusal:
            loop.grade_practice_candidate(tmp_path / "synthetic")
        assert refusal.value.code == code
        assert ("Start a new practice workspace with made-up draws and leave the old workspace as it is."
                in refusal.value.detail)
        assert "scripts/practice/run_practice_loop.py setup" in refusal.value.detail
    # A grading record that cannot be read: each start names the file and the practice commands.
    (cycle / "cycle.json").unlink()
    (cycle / "pre_seal.json").write_text("")
    before = sorted(p.name for p in cycle.iterdir())
    for _ in range(2):
        with pytest.raises(runner.loop.LoopRefusal) as refusal:
            loop.grade_practice_candidate(tmp_path / "synthetic")
        assert refusal.value.code == "CYCLE_RECORD_UNREADABLE"
        assert str(cycle / "pre_seal.json") in refusal.value.detail
        assert "scripts/practice/run_practice_loop.py run again" in refusal.value.detail
        assert "scripts/practice/run_practice_loop.py setup" in refusal.value.detail
        assert "--loop again" not in refusal.value.detail
        assert sorted(p.name for p in cycle.iterdir()) == before
    # A half-written seal in the ledger stops the cycle: the same advice, both times.
    (cycle / "pre_seal.json").unlink()
    Path(ws.ledger).write_text("{")
    said = []
    monkeypatch.setattr(loop, "out", said.append)
    monkeypatch.setattr(loop, "_terminal", lambda cdir, ctx, state, reason, **kw: (
        cycle / "cycle.json").write_text(json.dumps({"state": state, "reason": reason})))
    for code in ("PRACTICE_GRADE_INTERRUPTED", "LATEST_CYCLE_STOPPED"):
        with pytest.raises(runner.loop.LoopRefusal) as refusal:
            loop.grade_practice_candidate(tmp_path / "synthetic")
        assert refusal.value.code == code and "partial_seal" in refusal.value.detail
        assert "scripts/practice/run_practice_loop.py setup" in refusal.value.detail
    assert "run_practice_loop.py setup" in said[0] and "make_loop_workspace" not in said[0]


@pytest.mark.parametrize("action", ["approve", "learn"])
def test_practice_direct_entry_checks_stop_before_work(tmp_path, monkeypatch, synthetic_halt_paths,
                                                      action):
    runner = entry()
    synthetic_halt_paths.write_text("synthetic")
    if action == "approve":
        ws = SimpleNamespace(root=str(tmp_path), marker={"practice": {}})
        loop = runner.loop.LoopRunner(None, ws, practice_request="synthetic")
        monkeypatch.setattr(runner.loop, "WorkspaceClaim",
                            lambda *a: pytest.fail("claimed while stopped"))
        call = lambda: loop.approve("synthetic", "synthetic")
    else:
        monkeypatch.setattr(runner, "claim", lambda *a, **kw: pytest.fail("claimed while stopped"))
        call = lambda: runner.learner(SimpleNamespace(workspace=str(tmp_path)))
    with pytest.raises(runner.loop.LoopRefusal, match=str(synthetic_halt_paths)):
        call()


def test_practice_stop_after_grade_blocks_release(tmp_path, monkeypatch, capsys):
    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch, holdout=1) as args:
        out = tmp_path / "learner"
        stand_in(runner, monkeypatch, out)
        _, paths = runner.receivers(out)
        current = paths["current"].read_bytes()
        grade_candidate = runner.grade_candidate
        stop = out / "STOP"

        def stop_after_grade(*args):
            graded = grade_candidate(*args)
            stop.write_text("synthetic")
            return graded

        monkeypatch.setattr(runner, "grade_candidate", stop_after_grade)
        assert runner.main(args) == 2
        assert str(stop) in capsys.readouterr().err
        assert paths["current"].read_bytes() == current


def test_named_step1_result_installs_default_histories(tmp_path, monkeypatch):
    from test_item54_inputs import write_survivors

    runner = entry()
    search = tmp_path / "search" / ".accumulator" / "finished"
    search.mkdir(parents=True)
    result = search / "survivors.npz"
    write_survivors(result)
    link = tmp_path / "search" / "bidirectional_survivors_binary.npz"
    link.symlink_to(result)
    with practice_setup(runner, tmp_path, monkeypatch, survivors=link.resolve()):
        out = tmp_path / "learner"
        ws, paths = runner.receivers(out)
        assert (out / runner.workspace.SURVIVORS).read_bytes() == result.read_bytes()
        expected = tmp_path / "histories"
        expected.mkdir()
        W.derive_histories(expected, runner.PC.load_rows(runner.current_pointer(paths, ws).path))
        for name in ("train_history.json", "holdout_history.json"):
            assert (out / name).read_bytes() == (expected / name).read_bytes()


def test_approval_records_stop_before_step5(tmp_path, monkeypatch, capsys):
    import argparse

    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch, holdout=2) as args:
        out = tmp_path / "learner"
        ws, paths = runner.receivers(out)
        watcher = stand_in(runner, monkeypatch, out)
        stop = out / "STOP"
        dispatch = watcher.run_step

        def stop_after_step3(step, params, **kwargs):
            result = dispatch(step, params, **kwargs)
            if step == 3:
                stop.touch(mode=0o600)
            return result

        watcher.run_step = stop_after_step3
        fixture = tmp_path / "requests.json"
        day, session = runner.PC.next_draw_key(runner.PC.draw_key(
            runner.read(paths["current"])["last_draw"]))
        fixture.write_text(json.dumps({"schema": W.SCHEMA_FIXTURE, "requests": [{
            "request_id": "practice-stop", "graded_draw": {"date": day, "session": session},
            "steps": [3, 5, 6]}]}))
        args += ["--loop-replay-approval-fixture", str(fixture)]
        assert runner.main(args) == 0
        cycle = Path(W._cycle_dirs(ws)[-1])
        parser = argparse.ArgumentParser()
        W.add_arguments(parser)
        approval = parser.parse_args(["--approve-loop", cycle.name, "--request-id", "practice-stop"])
        with runner.cwd(out):
            rc = W.main_entry(watcher, approval)
        assert "PRACTICE_STOP" in capsys.readouterr().out
        assert runner.main(args) == 2
        stop.unlink()
        assert runner.main(args) == 2
        assert "Start a new practice workspace" in capsys.readouterr().err
        assert rc == 1
        record = runner.read(cycle / "approval.json")
        assert record["state"] == W.A_FAILED
        assert record["failed"] == {"step": 5, "rc": "halt"}
        assert runner.read(cycle / "cycle.json")["state"] == W.STOPPED
        assert [step for step, _ in watcher.calls] == [6, 3]


def test_step23_resolves_only_frozen_nodes(tmp_path, monkeypatch):
    import execution_set
    import step23_endpoints as endpoints
    from agents.watcher_agent import WatcherAgent

    runner = entry()
    with practice_setup(runner, tmp_path, monkeypatch):
        out = tmp_path / "learner"
        for nodes in (["localhost"], None):
            frozen = execution_set.resolve_execution_set(
                backend="legacy", invoked_by="synthetic-approval", declared_nodes=nodes,
                repo_root=str(out))
            monkeypatch.setattr(execution_set, "_peek_execution_set", lambda: frozen)
            env = {}
            WatcherAgent._hand_down_rig_profile(None, env, 3)
            with monkeypatch.context() as scoped:
                for key, value in env.items():
                    scoped.setenv(key, value)
                resolved = endpoints.resolve_for_steps23(
                    env["TFM_RIG_PROFILE"], consumer="synthetic", repo_root=str(out))
            assert resolved.node_ids() == frozen.node_ids()
            if nodes is None:
                assert "TFM_EXECUTION_SET_NODES" not in env


def test_setup_installs_pin_beside_named_scored_rows(tmp_path, monkeypatch):
    from test_item54_inputs import write_survivors
    from utils import step2_config

    runner = entry()
    survivors = tmp_path / "finished.npz"
    write_survivors(survivors)
    config = tmp_path / "optimal_scorer_config.json"
    params = {"residue_mod_1": 7, "residue_mod_2": 75, "residue_mod_3": 777,
              "max_offset": 3, "temporal_window_size": 52, "temporal_num_windows": 4,
              "min_confidence_threshold": 0.1, "hidden_layers": "128_64",
              "dropout": 0.2, "learning_rate": 0.001, "batch_size": 32}
    monkeypatch.setattr(step2_config, "declared_search_space", lambda: {
        key: {"type": "categorical", "choices": [value]} for key, value in params.items()})
    pin = step2_config.write_config_and_pin(params, config, producer={"study_name": "synthetic"},
                                           inputs={"survivors_npz": step2_config.file_identity(survivors)})
    with practice_setup(runner, tmp_path, monkeypatch, survivors=survivors):
        out = tmp_path / "learner"
        installed = step2_config.load_pinned(out / config.name,
                                            expect_npz=out / runner.workspace.SURVIVORS)
        assert installed.pin == pin
        assert Path(installed.config_path).read_bytes() == config.read_bytes()
        assert Path(installed.pin_path).read_bytes() == step2_config.pin_path_for(config).read_bytes()


# ------------------------------------------------ M1 items 25 and 31: the loop's retrain and WATCHER's approver
LIVE_RECORD = "models/reinforcement/best_model.meta.json"
LIVE_MODEL = "models/reinforcement/best_model.cbm"
ROWS, ROWS_BINDING = "survivors_with_scores.json", "survivors_with_scores.step2_binding.json"


FAMILIES = ("neural_net", "xgboost", "lightgbm", "catboost")
REPORTS = ("compare_models_summary_S88_made_up.json", "compare_models_summary_latest.json",
           "training_diagnostics.json", *(f"{family}_diagnostics.json" for family in FAMILIES))


class Played:
    """A practice workspace of 1,506 made-up draws before the first played one. The runner, the loop,
    Chapter 13, WATCHER with its run_step, the approver and item 26's check are the real ones.
    Stand-ins: the programs of Steps 3, 5 and 6 and of the votes, and the maker of the clone."""

    def __init__(self, runner, out, args):
        self.runner, self.out, self.args = runner, out, args
        self.ws, self.paths = runner.receivers(out)
        self.started, self.step5_code, self.after_seal = [], 0, {}
        self.hits, self.live_hits = 75, 75          # of the new and of the live model, on the 300 draws
        self.votes = out.parent / "votes.log"

    def run(self, *more):
        return self.runner.main(self.args + list(more))

    def steps(self):
        return [(row["step"], "live" if row["cwd"] == str(self.out) else "clone") for row in self.started]

    def policy(self, **blocks):
        path = self.out / "watcher_policies.json"
        settings = json.loads(path.read_text())
        for name, values in blocks.items():
            settings.setdefault(name, {}).update(values)
        path.write_text(json.dumps(settings))

    def cycles(self):
        return [Path(d) for d in W._cycle_dirs(self.ws) if (Path(d) / "cycle.json").exists()]

    def record(self, cycle):
        path = cycle / "retrain.json"
        return json.loads(path.read_text()) if path.exists() else None

    def sealed(self):
        """The record sum of the model that each seal names, in the order of the seals."""
        return [row["w2_input"]["sidecar_sha256"] for _, _, row, error in
                self.runner.PC.read_ledger(self.ws.ledger) if not error and row["arm_id"] == "step6_k20"]

    def decisions(self):
        path = self.out / "watcher_trigger_approvals" / "state.json"
        return list(json.loads(path.read_text())["decisions"].values()) if path.exists() else []

    def whole(self):
        record = json.loads((self.out / LIVE_RECORD).read_text())
        digest = self.runner.workspace.sha256_file
        assert record["checkpoint_path"] == LIVE_MODEL      # a full path cannot be compared
        assert record["step5_identity"]["checkpoint_sha256"] == digest(self.out / LIVE_MODEL)
        assert record["data_context"]["training_input"]["file_sha256"] == digest(self.out / ROWS)
        assert json.loads((self.out / ROWS_BINDING).read_text())["scored"] == digest(self.out / ROWS)
        assert not list(self.out.parent.glob("learner_retrain_*"))
        W.load_checkpoint(self.ws)

    def once(self, draws):
        """Every played draw is sealed, graded and released exactly once."""
        PC = self.runner.PC
        seals = [PC.draw_key(row["target"]) for _, _, row, error in PC.read_ledger(self.ws.ledger) if not error]
        grades = [PC.draw_key(g["target"]) for g in PC._read_grades(self.ws.grades) if g["state"].startswith("GRADED")]
        releases = [r for r in self.runner.k3._release_lines(self.paths["release"]) if r["phase"] == "released"]
        assert len(seals) == len(set(seals)) == len(releases) == draws and seals == grades


@contextmanager
def played(tmp_path, monkeypatch, holdout, approver="watcher", pause=50, seen_more=0):
    """`pause`: the agreed 50 draws in both places. `seen_more`: draws of the 300 that the first model has seen. The cap stays 3, the 300 held-back draws and the
    floor of 75 stay as shipped."""
    import execution_set
    from agents import retrain_check, retrain_swap, watcher_agent, watcher_dispatch
    from miner import dataset_authority
    from test_item54_inputs import write_survivors
    from test_retrain_histories import VOTES
    from utils import dataset_histories, step2_config

    runner = entry()
    digest = runner.workspace.sha256_file
    survivors, config = tmp_path / "finished.npz", tmp_path / "optimal_scorer_config.json"
    write_survivors(survivors)
    params = {"residue_mod_1": 7, "residue_mod_2": 75, "residue_mod_3": 777, "max_offset": 3,
              "temporal_window_size": 52, "temporal_num_windows": 4, "min_confidence_threshold": 0.1,
              "hidden_layers": "128_64", "dropout": 0.2, "learning_rate": 0.001, "batch_size": 32}
    monkeypatch.setattr(step2_config, "declared_search_space", lambda: {
        key: {"type": "categorical", "choices": [value]} for key, value in params.items()})
    step2_config.write_config_and_pin(params, config, producer={"study_name": "synthetic"},
                                      inputs={"survivors_npz": step2_config.file_identity(survivors)})
    pin = step2_config.load_pinned(config)

    def score(scored, label):
        """What Step 3 leaves: rows and their binding."""
        scored.write_text(json.dumps([{"seed": seed, "score": 0.5, "features": {}, "label": label}
                                      for seed in range(60)]))
        scored.with_name(scored.stem + ".step2_binding.json").write_text(json.dumps({"scored": digest(scored)}))

    def train(scored, model, sidecar, root, train_history, holdout_history):
        """What Step 5 leaves: a model and its record."""
        model.write_text("model of " + digest(scored))
        split, held = (len(json.loads(Path(path).read_text())) for path in (train_history, holdout_history))
        here = Path(root) / "optimal_scorer_config.json"        # a rerun's copy, and item 26's of it, have their own
        own = Path(root) != runner.REPO and step2_config.pin_path_for(here).exists()
        recipe = retrain_swap.recipe_of(root, (step2_config.load_pinned(here) if own else pin).step5_record(),
                                        {"step2_apply": "on"})
        assert recipe
        sidecar.write_text(json.dumps({"model_type": "catboost", "feature_schema": {}, "checkpoint_path": LIVE_MODEL,
                                       "step5_identity": {"checkpoint_sha256": digest(model)}, "data_context": {
            "retrain_recipe": recipe,
            "training_window": {"start_draw": 1, "end_draw": split},
            "holdout_window": {"start_draw": split + 1, "end_draw": split + held},
            "lottery_data": {"file_sha256": digest(train_history)},
            "holdout_data": {"file_sha256": digest(holdout_history)}, "training_input": {
                "schema": "tfm.step5.training_input.v1", "rows": 60, "file_sha256": digest(scored)}}}))

    def first_model(scored, model, sidecar, prefix):
        """Made as the practice run's page says: from histories without the last 300 draws of the prefix."""
        draws = tmp_path / "prefix.json"
        draws.write_text(json.dumps(prefix))
        left_out, _ = retrain_check.held_back(prefix, 300)
        dataset_histories.build_histories(str(draws), digest(draws), str(tmp_path),
                                          leave_out_last=left_out - seen_more)
        score(scored, "first")
        train(scored, model, sidecar, runner.REPO, tmp_path / "train_history.json", tmp_path / "holdout_history.json")

    with practice_setup(runner, tmp_path, monkeypatch, holdout=holdout, survivors=survivors, calendar={
            "start_date": "2021-06-01", "n_days": (1507 + holdout) // 2}, first_model=first_model) as args:
        game = Played(runner, tmp_path / "learner", args)
        out = game.out
        shutil.copy2(runner.REPO / "watcher_policies.json", out)
        game.policy(trigger_approver={"retrain": approver}, retrain_histories={"mode": "on"},
                    acceptance_rules={"cooldown_runs": pause},
                    trigger_approval_limits={"cooldown_graded_draws": pause})
        (out / "reinforcement_engine_config.json").write_text('{"prediction": {"pool_size": 300}}')

        def make_clone(source, clone):
            assert source == out
            shutil.copytree(source / "agent_manifests", clone / "agent_manifests")
            for path in {p for pattern in retrain_swap.PROGRAMS for p in source.glob(pattern)}:
                (clone / path.relative_to(source)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, clone / path.relative_to(source))
            harness = clone / "scripts/diagnostics/e2e_vote_harness.py"
            harness.parent.mkdir(parents=True)
            harness.write_text(VOTES)
            (clone / "plan.json").write_text(json.dumps({
                "hits": game.hits, "voted": 700, "live_hits": game.live_hits, "live_voted": 700,
                "live_model": digest(out / LIVE_MODEL), "log": str(game.votes),
                "dataset_sha256": dataset_authority.get_frozen_dataset().sha256}))

        popen = runner.subprocess.Popen

        def start(cmd, *more, **options):
            """In the place of the three step programs; every other program is started as it is."""
            name = " ".join(map(str, cmd))
            step = next((number for number, program in (
                (3, "run_step3_full_scoring.sh"), (5, "meta_prediction_optimizer_anti_overfit.py"),
                (6, "prediction_generator.py")) if program in name), None)
            if step is None or "e2e_vote_harness" in name:
                return popen(cmd, *more, **options)
            here = Path.cwd()
            game.started.append({"step": step, "cmd": list(map(str, cmd)), "env": dict(options["env"]),
                                 "cwd": str(here), "nodes": execution_set._peek_execution_set().node_ids()})
            flag = lambda key: cmd[cmd.index("--" + key) + 1]
            code = game.step5_code if step == 5 else 0
            if step == 5:       # under the names the real Step 5 gives them (compare mode, level full)
                (here / "diagnostics_outputs").mkdir(exist_ok=True)
                for report in REPORTS:
                    (here / "diagnostics_outputs" / report).write_text(json.dumps({"models": {
                        family: {"score_best_effort": 0.5} for family in FAMILIES}, "start": len(game.started)}))
            if step == 3:
                score(here / ROWS, digest(flag("train-history")) + digest(flag("holdout-history")))
            elif step == 5 and not code:
                (here / "models/reinforcement").mkdir(parents=True, exist_ok=True)
                train(here / ROWS, here / LIVE_MODEL, here / LIVE_RECORD, here,
                      flag("lottery-data"), flag("holdout-history"))
            elif step == 6 and "--seal-pool-ledger" in cmd:
                sizes = cmd[cmd.index("--seal-k") + 1:]
                sizes = [int(k) for k in sizes[:next((i for i, k in enumerate(sizes) if k.startswith("--")), None)]]
                runner.PC.append_sealed(flag("seal-pool-ledger"), lane.FakeWatcher(out)._records({
                    "seal_k": sizes, **{key.replace("-", "_"): flag(key) for key in (
                        "lottery-history", "models-dir", "survivors-scored", "target-date", "target-session")}}))
                game.after_seal.pop(len(game.sealed()), lambda: None)()
            elif step == 6:
                (here / "predictions").mkdir(exist_ok=True)
                (here / "predictions/next_draw_prediction.json").write_text(json.dumps(
                    {"predictions": [7] * 20, "made_up": "x" * 600}))
            return popen(["sh", "-c", f"echo step {step}; exit {code}"], *more, **options)

        def learn(cmd, *more, **options):
            if "_learn" not in cmd:
                return real_run(cmd, *more, **options)
            execution_set.clear_execution_set()         # each learner is a process of its own
            dataset_authority.clear_frozen_dataset()
            return SimpleNamespace(returncode=runner.main(cmd[3:]))

        real_run, resolve = runner.subprocess.run, execution_set.resolve_execution_set
        monkeypatch.setattr(runner.subprocess, "run", learn)
        monkeypatch.setattr(runner.subprocess, "Popen", start)
        monkeypatch.setattr(execution_set, "resolve_execution_set",
                            lambda **asked: resolve(**dict(asked, repo_root=str(out))))
        for name, value in (("_run_preflight_check", (True, "")), ("_run_post_step_cleanup", None)):
            monkeypatch.setattr(watcher_agent.WatcherAgent, name, lambda *a, value=value, **k: value)
        monkeypatch.setattr(watcher_agent, "notify_telegram", lambda *a: None)
        monkeypatch.setattr(dataset_authority, "write_run_provenance", lambda *a, **k: None)
        monkeypatch.setattr(dataset_authority, "default_provisioning_manifest_path",
                            lambda: str(out / "dataset_provisioning.json"))
        monkeypatch.setattr(watcher_dispatch, "_project_root", lambda: out)      # the learner runs its own copy
        monkeypatch.setattr(retrain_check, "_make_clone", make_clone)
        monkeypatch.setattr(retrain_swap, "verify_step6_bundle", lambda where, names, sums, timeout:
                            retrain_swap.verify_bundle(where, names, sums, lambda paths: True))
        monkeypatch.setattr(retrain_swap, "ordering_from_value_scores", lambda votes, _, size,
                            real=retrain_swap.ordering_from_value_scores: real(votes, 5000, size))
        try:
            yield game
        finally:
            execution_set.clear_execution_set()
            dataset_authority.clear_frozen_dataset()


FULL_RETRAIN = [(3, "clone"), (5, "clone"), (6, "live")]        # one training for each retrain


def test_three_retrains_in_the_loop(tmp_path, monkeypatch, pause=50):
    """Three draws, then a retrain each time the pause of 50 is over. Each one meets a live model that has
    not seen the 300 draws: the first model, then the two that went live."""
    from agents import retrain_check

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "the-card")
    real_seen, asked = retrain_check._live_seen, []

    def live_seen(root, fit, rows, first, recipe):
        end = real_seen(root, fit, rows, first, recipe)
        asked.append((len(rows), first, end))
        return end

    monkeypatch.setattr(retrain_check, "_live_seen", live_seen)
    played_draws = 2 * pause + 8
    with played(tmp_path, monkeypatch, played_draws, pause=pause) as game:
        first = json.loads(Path(game.ws.checkpoint_path).read_text())
        given = json.loads((tmp_path / "proof.json").read_text())["sidecar_sha256"]

        # Chapter 13's own pause is near its end, so that it asks after the third graded draw only.
        (game.out / W.COOLDOWN_NAME).write_text(json.dumps(
            {"last_retrain_at": "2021-06-01T00:00:00+00:00", "runs_since_retrain": pause - 2}))

        def first_model_stands():
            game.whole()        # with Step 5's own record, byte for byte
            assert game.runner.workspace.sha256_file(game.out / LIVE_RECORD) == given
        game.after_seal[3] = first_model_stands
        assert game.run() == 0
        game.once(played_draws)
        game.whole()
        cycles = game.cycles()
        retrained = [i for i, cycle in enumerate(cycles) if "model" in (game.record(cycle) or {})]
        assert retrained == [3, pause + 4, 2 * pause + 5]       # 50 draws lie between
        for i in retrained:                         # the same cycle's seal names the model that went live
            record = game.record(cycles[i])
            assert record["outcome"] == "completed" and record["check"]["verdict"] == "not refused"
            assert game.sealed()[i] == record["sidecar"]["sha256"] != game.sealed()[i - 1]
            assert record["model"]["sha256"] == dict(record["promoted"]["files"])[LIVE_MODEL]
        assert len(set(game.sealed())) == 4 and game.sealed()[0] == first["sidecar"]["sha256"]
        assert game.steps() == ([(6, "live")] * 3 + (FULL_RETRAIN + [(6, "live")] * (pause + 1)) * 2 + FULL_RETRAIN
                                + [(6, "live")] * 3)

        # Compared with the live model each time: the first one, then the one the retrain before put live.
        checks = [game.record(cycles[i])["check"] for i in retrained]
        assert len(asked) == 4                      # once more before the first draw, by the runner
        for check, (rows, start, end) in zip(checks, asked[1:]):
            assert check["live_model"]["made_with_draws"] == end <= start == check["new_model"]["made_with_draws"]
            assert rows - start in (300, 301) and check["held_back_draws"] == 300
            assert check["totals"]["100"]["incumbent_hits"] == 75
        assert checks[0]["live_model"]["files"]["sidecar"] == given
        for before, after in zip(checks, checks[1:]):
            assert after["live_model"]["files"] == before["new_model"]["files"]
            assert after["live_model"]["made_with_draws"] == before["new_model"]["made_with_draws"]
        assert [json.loads(line)[0] for line in game.votes.read_text().splitlines()] == ["live", "new"] * 3

        # No step on a rig: the set, the commands and what each step's program is handed.
        own = {key: value for key, value in game.started[0]["env"].items()}
        for row in game.started:
            assert list(row["nodes"]) == ["localhost"]
            assert not any("192.168." in part or "rrig" in part for part in row["cmd"])
            handed = {key: row["env"].pop(key, None) for key in (
                "TFM_RIG_PROFILE", "TFM_RIG_SET_ID", "TFM_EXECUTION_SET_NODES")}
            assert row["env"] == own and own["CUDA_VISIBLE_DEVICES"] == "the-card"
            if row["step"] == 3:
                assert handed["TFM_EXECUTION_SET_NODES"] == "localhost" and handed["TFM_RIG_SET_ID"]
            else:
                assert not any(handed.values())


def test_training_history_is_on_in_practice_and_off_for_real_draws(tmp_path, monkeypatch):
    """[B128 c] The commands that the real run_step builds from the shipped manifest. After the practice retrains
    the last request is given twice more in the same folder, on the road without item 26's check: as it is, then for
    other draws than the made-up stream's. The reports of every practice training stay as they were written."""
    from agents import watcher_agent, watcher_dispatch
    from miner import dataset_authority

    def reports():
        return {str(path.relative_to(store)): path.read_bytes() for path in store.glob("training-*/*")}

    def switches():
        return ["--training-curves" in row["cmd"] for row in game.started if row["step"] == 5]

    with played(tmp_path, monkeypatch, 5, pause=1) as game:
        store, seen = game.out / "watcher_trigger_approvals", {}
        game.after_seal = {n: lambda n=n: seen.update({n: reports()}) for n in range(1, 6)}
        assert game.run() == 0
        assert switches() == [True, True]
        assert not any("--training-curves" in row["cmd"] for row in game.started if row["step"] != 5)
        kept = reports()
        assert len(kept) == 2 * len(REPORTS) and len(set(kept.values())) == 2      # one text for each training
        assert [len(files) for files in seen.values()] == sorted(len(files) for files in seen.values())
        assert len(REPORTS) in map(len, seen.values())                              # seen between the two
        for files in seen.values():
            assert files.items() <= kept.items()

        request = json.loads(sorted((store / "requests").glob("*.json"))[-1].read_text())
        for pointer in (request["evidence"]["dataset_pointer"], str(game.out / "daily3_current.json")):
            request["evidence"]["dataset_pointer"] = pointer
            with game.runner.cwd(game.out):
                watcher = watcher_agent.WatcherAgent(W.configure_practice_watcher(
                    watcher_agent.WatcherConfig(), game.out))
                dataset_authority.clear_frozen_dataset()        # a program of its own, as in learn()
                watcher_dispatch.dispatch_learning_loop(watcher, request=request)
        assert switches() == [True, True, True, False]
        assert reports() == kept


@pytest.mark.parametrize("fault", ["check", "training"])
def test_refused_retrain_goes_on_with_the_old_model(tmp_path, monkeypatch, fault):
    with played(tmp_path, monkeypatch, 4) as game:
        game.policy(acceptance_rules={"cooldown_runs": 1})      # Chapter 13 asks again at once
        old = {}
        game.after_seal[1] = lambda: old.update({name: (game.out / name).read_bytes() for name in (
            LIVE_RECORD, LIVE_MODEL, ROWS, ROWS_BINDING)})
        game.hits, game.step5_code = (74, 0) if fault == "check" else (75, 1)
        assert game.run() == 0
        game.once(4)
        game.whole()
        assert {name: (game.out / name).read_bytes() for name in old} == old != {}
        assert len(set(game.sealed())) == 1
        assert game.steps() == [(6, "live"), (3, "clone"), (5, "clone")] + [(6, "live")] * 3
        none, first, *later = [game.record(cycle) for cycle in game.cycles()]
        assert none is None and first["outcome"] == "failed" and first["reason"].startswith("RETRAIN_REFUSED")
        assert ("refused: broken" if fault == "check" else "a training in the clone failed") in first["reason"]
        assert [record["reason"] for record in later] == ["COOLDOWN"] * 2


def test_every_answer_once_through_the_loop(tmp_path, monkeypatch):
    """Not comparable, passed, broken, worse. After each the same cycle seals with the right model."""
    with played(tmp_path, monkeypatch, 7, pause=1) as game:
        live = game.out / LIVE_RECORD
        kept = {}

        def full_path():
            kept["record"] = live.read_bytes()
            given = json.loads((tmp_path / "proof.json").read_text())["sidecar_sha256"]
            assert hashlib.sha256(kept["record"]).hexdigest() == given      # Step 5's own record, byte for byte
            live.write_text(json.dumps(dict(json.loads(kept["record"]), checkpoint_path=str(game.out / LIVE_MODEL))))

        def set_hits(new, old):
            game.hits, game.live_hits = new, old

        game.after_seal = {1: full_path, 2: lambda: (live.write_bytes(kept["record"]), set_hits(80, 90)),
                           3: lambda: set_hits(74, 74), 5: lambda: set_hits(79, 90)}
        assert game.run() == 0
        game.once(7)
        game.whole()
        records = [game.record(cycle) for cycle in game.cycles()]
        store = game.out / "watcher_trigger_approvals"
        told = [record and (record.get("check", {}).get("verdict"), record["outcome"]) for record in records]
        # Nothing trained: asked again at the next draw. Live: Chapter 13 pauses for its one draw. The cap is 3.
        assert told == [None, (None, "prevented"), ("not refused", "completed"), None, ("refused: broken", "failed"),
                        ("refused: worse", "failed"), (None, "refused")]
        assert "No comparison at 100 numbers was possible: the record names its model as" in records[1]["reason"]
        assert "Nothing was trained; the live model stays" in records[1]["reason"]
        assert "74 of 300, floor 75" in records[4]["reason"]
        assert "pool 79, live model 90, at most 10 fewer" in records[5]["reason"]
        assert records[6]["reason"] == "CAP_REACHED"

        # The seal of the same cycle: only the accepted model changes it, and it goes on to the end.
        seals = game.sealed()
        assert seals[0] == seals[1] != seals[2] == records[2]["sidecar"]["sha256"] and set(seals[2:]) == {seals[2]}
        assert game.steps() == ([(6, "live")] * 2 + FULL_RETRAIN + [(6, "live")] * 2
                                + [(3, "clone"), (5, "clone"), (6, "live")] * 2 + [(6, "live")])

        # What is kept of each: the loop's file, WATCHER's decision and the check's journal say the same.
        by_request = {row["request_path"]: row for row in game.decisions()}
        for record, hits in zip(records, (None, None, (90, 80), None, (74, 74), (90, 79), None)):
            if record is None:
                continue
            row = by_request[record["request_path"]]
            launch = row.get("launch") or row
            assert (launch["outcome"], launch["reason"]) == (record["outcome"], record["reason"])
            assert launch.get("check") == record.get("check")
            training = store / f"training-{row['approval_id']}"
            assert training.exists() == (hits is not None)
            if hits is None:
                continue
            journal = [json.loads(line) for line in (store / f"swap-{row['approval_id']}.jsonl").read_text().splitlines()]
            check, = (line for line in journal if line["event"] == "CHECK")
            assert record["check"] == {key: value for key, value in check.items() if key != "event"}
            assert {k: (n["incumbent_hits"], n["challenger_hits"]) for k, n in check["totals"].items()} == (
                dict.fromkeys(("20", "100", "300"), hits))
            assert check["live_model"]["made_with_draws"] <= check["new_model"]["made_with_draws"]
            assert record["outcome"] == "completed" or check["reason"] in record["reason"]
            assert check["training_reports"] == training.name
            assert sorted(path.name for path in training.iterdir()) == sorted(REPORTS)
            families = json.loads((training / REPORTS[0]).read_text())["models"]
            assert {name: family["score_best_effort"] for name, family in families.items()} == dict.fromkeys(FAMILIES, 0.5)


def test_three_refused_retrains_reach_the_cap(tmp_path, monkeypatch):
    with played(tmp_path, monkeypatch, 6, pause=1) as game:
        game.hits = 74
        assert game.run() == 0
        game.once(6)
        reasons = [(game.record(cycle) or {}).get("reason", "") for cycle in game.cycles()]
        assert [reason[:15] for reason in reasons] == ["", *["RETRAIN_REFUSED"] * 3, *["CAP_REACHED"] * 2]
        assert [step for step, _ in game.steps()].count(5) == 3


def test_the_cap_sends_one_practice_text(tmp_path, monkeypatch):
    """[s928a] The whole road: one stand-in text at the limit, none at the later looks; it says practice."""
    import re

    from agents import watcher_agent
    with played(tmp_path, monkeypatch, 6, pause=1) as game:
        texts = []
        monkeypatch.setattr(watcher_agent, "notify_telegram", texts.append)    # never cluster_notify.sh
        game.hits = 74
        assert game.run() == 0
        game.once(6)
        reasons = [(game.record(cycle) or {}).get("reason", "") for cycle in game.cycles()]
        assert reasons.count("CAP_REACHED") == 2 and len(texts) == 1
        assert "(practice run, made-up draws)" in texts[0] and "Nothing to do in practice" in texts[0]
        assert "--step1-search-open" not in texts[0] and "ACTION REQUIRED" not in texts[0]
        assert "3 retrains in a row" in texts[0] and not re.search(r"\d{4}-\d{2}-\d{2}", texts[0])


@pytest.mark.parametrize("at", ["check", "training", "going live", "before the checkpoint", "after the checkpoint"])
def test_kill_in_a_retrain_and_the_same_command(tmp_path, monkeypatch, at):
    import signal

    from agents import retrain_check

    def die(*args, **kwargs):
        os.kill(os.getpid(), signal.SIGKILL)

    with played(tmp_path, monkeypatch, 4) as game:
        first = json.loads(Path(game.ws.checkpoint_path).read_text())["model"]["sha256"]
        with monkeypatch.context() as child:
            if at in ("check", "training"):
                part = "step:vote_harness:" if at == "check" else "step:5:"
                child.setattr(W.StepHook, "ended", lambda self, key, rc, real=W.StepHook.ended:
                              die() if key.startswith(part) else real(self, key, rc))
            elif at == "going live":
                def one_file_then_die(root, files, old):
                    os.replace(retrain_check._beside(root, files[0][0], "promote"), Path(root) / files[0][0])
                    die()
                child.setattr(retrain_check, "_promote", one_file_then_die)
            else:
                child.setattr(W, "checkpoint_from_step5", lambda *a, real=W.checkpoint_from_step5, **k:
                              (at.startswith("after") and real(*a, **k), die()))
            pid = os.fork()
            if pid == 0:
                try:
                    game.run()
                finally:
                    os._exit(99)                    # an error in the child must not go on with the tests
            assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == -signal.SIGKILL
        assert len(game.sealed()) == 1 and len(game.cycles()) == 1
        assert game.run() == 0                      # the same command
        game.once(4)
        game.whole()
        launches = [row["launch"] for row in game.decisions() if row.get("launch")]
        assert len(launches) == 1                   # never started a second time
        went_live = at not in ("check", "training")
        assert (game.runner.workspace.sha256_file(game.out / LIVE_MODEL) != first) == went_live
        assert not any(step in (3, 5) for step, _ in game.steps())
        one, two, *rest = game.sealed()
        assert (two != one) == went_live and set(rest) == {two}
        if not went_live:
            assert "cut off" in launches[0]["reason"]


def test_main_stop_during_the_new_models_vote(tmp_path, monkeypatch, synthetic_halt_paths):
    """X-M1-JOIN R1, Q3: only the main stop is set while the candidate votes. Nothing goes live behind it.
    Without the practice loop's word the approver asks what it asked before."""
    from agents import retrain_check, watcher_dispatch, watcher_trigger_approval as approval

    real = retrain_check._orderings

    def vote(*args, **kwargs):
        result = real(*args, **kwargs)
        if args[-1] == "new":
            synthetic_halt_paths.write_text("synthetic")
        return result

    with played(tmp_path, monkeypatch, 3) as game:
        monkeypatch.setattr(retrain_check, "_orderings", vote)
        first = json.loads((tmp_path / "proof.json").read_text())["sidecar_sha256"]
        assert game.run() == 2                                  # the loop stops too, and this draw is not sealed
        assert synthetic_halt_paths.exists() and not (game.out / "STOP").exists()
        assert game.runner.workspace.sha256_file(game.out / LIVE_RECORD) == first
        events = [json.loads(line)["event"] for path in (game.out / approval.DIRECTORY).glob("swap-*.jsonl")
                  for line in path.read_text().splitlines()]
        assert "CHECK" in events and not {"PROMOTING", "PROMOTED"} & set(events)
        assert game.steps() == [(6, "live"), (3, "clone"), (5, "clone")] and len(game.sealed()) == 1

        asked = {}      # the daemon and a real workspace: the workspace's own stop file only, as before
        with monkeypatch.context() as scoped:
            scoped.setattr(approval, "process", lambda *a, **callbacks: asked.update(callbacks) or 0)
            scoped.chdir(game.out)
            watcher = SimpleNamespace(config=game.runner.loop.configure_practice_watcher(
                SimpleNamespace(), game.out))
            watcher_dispatch._trigger_approval(watcher)
            assert asked["halted"]() is None
            (game.out / "STOP").write_text("synthetic")
            assert asked["halted"]() == str(game.out / "STOP")
            (game.out / "STOP").unlink()
            watcher_dispatch._trigger_approval(watcher, practice=lambda: None)
            assert str(synthetic_halt_paths) in asked["halted"]()

        synthetic_halt_paths.unlink()
        assert game.run() == 0
        game.once(3)
        game.whole()
        assert len(set(game.sealed())) == 1 and [step for step, _ in game.steps()].count(5) == 1


def test_promoted_model_is_never_left_behind(tmp_path, monkeypatch, capsys):
    """X-M1-JOIN R1, Q4: the model is live and its copy fails, twice. No seal until the loop has it."""
    real, broken, tried = W.write_bytes_atomic, [True], []

    def write(path, data):
        if broken[0] and Path(path).parent.name.startswith("swap-") and Path(path).name == ROWS:
            tried.append(path)
            raise OSError("made-up disk fault")
        return real(path, data)

    monkeypatch.setattr(W, "write_bytes_atomic", write)
    with played(tmp_path, monkeypatch, 4) as game:
        for turn in (1, 2):
            assert game.run() == 2
            said = capsys.readouterr().err
            assert "PROMOTED_MODEL_NOT_COPIED" in said and "made-up disk fault" in said
            assert len(tried) == turn                           # one try for each start, no circle
            assert len(game.sealed()) == len(game.cycles()) == 1
        broken[0] = False
        live = (game.out / LIVE_RECORD).read_bytes()
        (game.out / LIVE_RECORD).write_text("{}")               # replaced before the loop had its copy
        assert game.run() == 2 and "is not the file that went live" in capsys.readouterr().err
        assert len(game.sealed()) == len(game.cycles()) == 1
        (game.out / LIVE_RECORD).write_bytes(live)
        assert game.run() == 0                                  # the same command
        game.once(4)
        game.whole()
        seals, record = game.sealed(), game.record(game.cycles()[1])
        assert record["outcome"] == "completed" and seals[1] == record["sidecar"]["sha256"] != seals[0]
        assert set(seals[1:]) == {seals[1]}
        assert game.steps() == [(6, "live")] + FULL_RETRAIN + [(6, "live")] * 3     # one training


@pytest.mark.parametrize("live", ["empty", "another model", "another model file", "other rows"])
def test_switch_set_after_the_first_seal(tmp_path, monkeypatch, live):
    """X-M1-JOIN R1, Q6: the live folder does not hold the model that seals. Every retrain is refused with
    the reason, that model goes on, and the first model is not laid there."""
    with played(tmp_path, monkeypatch, 4, approver="person", pause=1) as game:
        def switch():
            game.policy(trigger_approver={"retrain": "watcher"})
            if live == "another model":
                (game.out / LIVE_MODEL).parent.mkdir(parents=True, exist_ok=True)
                (game.out / LIVE_MODEL).write_text("another")
                (game.out / LIVE_RECORD).write_text(json.dumps({"checkpoint_path": LIVE_MODEL}))
            elif live != "empty":       # the model that seals, but one of its files has a newline more
                sealing = {part: Path(row["path"]).read_text() for part, row in W.load_checkpoint(game.ws).items()
                           if part in ("sidecar", "model", "scored")}
                (game.out / LIVE_MODEL).parent.mkdir(parents=True, exist_ok=True)
                (game.out / LIVE_RECORD).write_text(json.dumps(dict(json.loads(sealing["sidecar"]), checkpoint_path=LIVE_MODEL)))
                (game.out / LIVE_MODEL).write_text(sealing["model"] + "\n" * (live == "another model file"))
                (game.out / ROWS).write_text(sealing["scored"] + "\n" * (live == "other rows"))
        game.after_seal[1] = switch
        assert game.run() == 0
        game.once(4)
        assert len(set(game.sealed())) == 1 and game.steps() == [(6, "live")] * 4
        none, *records = [game.record(cycle) for cycle in game.cycles()]
        assert none is None and [record["outcome"] for record in records] == ["prevented"] * 3
        why = "FileNotFoundError" if live == "empty" else "another model stands there"
        for record in records:
            assert record["reason"].startswith("RETRAIN_REFUSED: the model that seals does not stand in the live")
            assert why in record["reason"] and "Nothing was trained" in record["reason"]
        notices = json.loads((game.out / "watcher_trigger_approvals/state.json").read_text())["notices"]
        assert [notice["code"] for notice in notices] == ["RETRAIN_REFUSED"] * 3
        assert (game.out / LIVE_MODEL).exists() == (live != "empty")


def test_first_model_that_saw_some_of_the_draws_waits_for_the_window(tmp_path, monkeypatch):
    """X-M1-JOIN R1, Q6: no start condition. The check at each request refuses until the 300 have moved on."""
    with played(tmp_path, monkeypatch, 6, pause=1, seen_more=3) as game:
        assert game.run() == 0
        game.once(6)
        game.whole()
        told = [(record["outcome"], "so it has seen" in (record["reason"] or ""))
                for record in map(game.record, game.cycles()) if record]
        early = told.index(("completed", False))
        assert early > 0 and told[:early] == [("prevented", True)] * early


def masked(game):
    """Every file the learner has and what each step was given, without times, ids, sums and process numbers."""
    import re

    def mask(text):
        text = text.replace(str(game.out.parent), "TMP")
        for pattern, word in ((r"cyc_(\d{5})_\w+Z", r"cyc_\1"), (r"\d{8}T\d{6,}Z", "TIME"), (r"(?<!\d)20\d{6}_\d{6}(?!\d)", "TIME"),
                              (r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d[.,\d]*(Z|\+00:00)?", "TIME"),
                              (r"\b[0-9a-f]{64}\b|\b[0-9a-f]{12}\b|\b[0-9a-f]{32}\b", "SUM"),
                              (r"intake-TIME-\d+", "intake"), (r"lb54_test_\w+", "PRIVATE"),
                              (r":\d{19}:\d+", ":KEY"), (r"^pid \d+", "PROCESS"),
                              (r'"(pid|pgid|start|parent_pid|duration_seconds|elapsed_seconds|timestamp)": ?"?[-\d.e]+"?',
                               "PROCESS")):
            text = re.sub(pattern, word, text)
        return text

    files = {}
    for path in sorted(game.out.rglob("*")):
        if path.is_file() and not {"__pycache__", "random_control"} & set(path.parts):  # random in every run
            files[mask(str(path.relative_to(game.out)))] = mask(path.read_bytes().decode("latin-1"))
    steps = [(row["step"], mask(json.dumps(row["cmd"])), {k: mask(v) for k, v in row["env"].items()})
             for row in game.started]
    return files, steps


def test_at_person_the_cycle_is_as_before(tmp_path, monkeypatch):
    """At `person` the hand-over does nothing: with it and without it the runs leave the same files,
    ledger, commands and environments."""
    from agents import watcher_dispatch

    monkeypatch.setattr(watcher_dispatch, "_trigger_approval", lambda *a: pytest.fail("asked at person"))
    seen, results = [], []
    real = W.LoopRunner._watcher_retrain
    for folder_name, call in (("with", lambda self, *a: seen.append(real(self, *a)) or seen[-1]),
                              ("without", lambda self, *a: {})):
        folder = tmp_path / folder_name
        folder.mkdir()
        with monkeypatch.context() as scoped:
            scoped.setattr(W.LoopRunner, "_watcher_retrain", call)
            with played(folder, scoped, 3, approver="person") as game:
                assert game.run() == 0
                game.once(3)
                for name in ("watcher_trigger_approvals", LIVE_MODEL, LIVE_RECORD, ROWS, ROWS_BINDING):
                    assert not (game.out / name).exists()    # no first model's rows for Chapter 13 to count
                results.append(masked(game))
    assert seen == [{}] * 3
    (files, steps), (old_files, old_steps) = results
    assert sorted(files) == sorted(old_files)
    assert [name for name in files if files[name] != old_files[name]] == []
    assert steps == old_steps


def test_loop_trigger_counts_in_a_practice_workspace_only(tmp_path, monkeypatch):
    from agents import watcher_trigger_approval as approval

    with played(tmp_path, monkeypatch, 2) as game:
        assert game.run() == 0
        store = game.out / approval.DIRECTORY
        path, = (store / "requests").glob("*.json")
        raw, marker = path.read_bytes(), game.out / W.MARKER_NAME
        policies, kept = json.loads((game.out / approval.POLICY).read_text()), json.loads(marker.read_text())
        refusal = lambda **change: approval._request_refusal(
            store, dict(json.loads(raw), **change), hashlib.sha256(raw).hexdigest(), policies)
        assert json.loads(raw)["provenance"] == "loop_trigger" and refusal() is None
        for word in ("human_check_unavailable", "trigger_only"):
            assert refusal(provenance=word) == "HUMAN_CHECK_UNAVAILABLE"
        other = dict(json.loads(raw)["evidence"], dataset_pointer=str(game.out / "daily3_current.json"))
        assert refusal(evidence=other) == refusal(evidence=None) == refusal(evidence="x") == "UNVERIFIED_PROPOSAL"
        for change in ({"practice": None}, {"practice": {"schema": "other"}}, {"mode": "real"},
                       {"workspace": str(tmp_path)}, {"stream": dict(kept["stream"], stream_id="real")}):
            marker.write_text(json.dumps(dict(kept, **change)))
            assert refusal() == "UNVERIFIED_PROPOSAL", change
        marker.unlink()
        assert refusal() == "UNVERIFIED_PROPOSAL"


@pytest.mark.parametrize("missing, said_as", [
    ("reinforcement_engine_config.json",) * 2, ("Step 2 pin",) * 2, ("recipe", "the live model's recipe is not kept"),
    ("full path", "the record names its model as "), ("other draws", "are not the beginning of today's file"),
    ("identity", "step5_identity")])
def test_missing_retrain_input_is_named_before_the_first_draw(tmp_path, monkeypatch, capsys, missing, said_as):
    with played(tmp_path, monkeypatch, 1) as game:
        kept = Path(game.args[game.args.index("--private") + 1]) / "checkpoint" / game.runner.STEP5_RECORD
        record = json.loads(kept.read_text())
        data = record["data_context"]
        if missing == "recipe":
            del data["retrain_recipe"]
        elif missing == "full path":
            record["checkpoint_path"] = str(game.out / LIVE_MODEL)
        elif missing == "other draws":
            data["holdout_window"]["end_draw"] += 300
        elif missing == "identity":
            del record["step5_identity"]
        else:
            (game.out / (missing if missing.endswith(".json") else "optimal_scorer_config.pin.json")).unlink()
        kept.write_text(json.dumps(record))
        assert game.run() == 2
        said = capsys.readouterr().err
        assert "WATCHER approves the retrains" in said and said_as in said
        assert not game.started and not game.sealed() and not (game.out / game.runner.PHASE).exists()
        game.policy(trigger_approver={"retrain": "person"})     # nothing of this is asked at person
        assert game.run() == 0
        game.once(1)


def test_three_pool_sizes_in_one_run(tmp_path, monkeypatch):
    results = []
    for name, more in (("one", []), ("three", ["--seal-k", "20", "100", "300"])):
        folder = tmp_path / name
        folder.mkdir()
        with monkeypatch.context() as scoped, played(folder, scoped, 3, approver="person") as game:
            assert game.run(*more) == 0
            PC = game.runner.PC
            rows = [row for _, _, row, error in PC.read_ledger(game.ws.ledger) if not error]
            pools = {arm: [row["pool"] for row in rows if row["arm_id"] == arm] for arm in {r["arm_id"] for r in rows}}
            grades = {arm: [g["state"] for g in PC._read_grades(game.ws.grades) if g.get("arm_id") == arm
                            and g["state"].startswith("GRADED")] for arm in pools}
            released = [r for r in game.runner.k3._release_lines(game.paths["release"]) if r["phase"] == "released"]
            assert len(released) == 3
            results.append((pools, grades, [row["cmd"] for row in game.started]))
    (alone, _, alone_cmd), (three, grades, _) = results
    assert set(alone) == {"step6_k20"} and set(three) == {"step6_k20", "step6_k100", "step6_k300"}
    assert all(cmd[cmd.index("--seal-k") + 1:][:2] in (["20"], ["20", cmd[cmd.index("--seal-k") + 2]])
               for cmd in alone_cmd)
    assert json.dumps(three["step6_k20"]).encode() == json.dumps(alone["step6_k20"]).encode()
    assert {arm: len(states) for arm, states in grades.items()} == dict.fromkeys(three, 3)


def test_replaced_live_record_after_two_retrains_stops_nothing(tmp_path, monkeypatch):
    """X-M1-JOIN R1, Q4, the other side: the loop has both new models, so nothing is left to copy. The next
    retrain is refused and the second new model goes on sealing."""
    with played(tmp_path, monkeypatch, 6, pause=1) as game:
        game.after_seal[4] = lambda: (game.out / LIVE_RECORD).write_text("{}")
        assert game.run() == 0
        game.once(6)
        records = [game.record(cycle) or {} for cycle in game.cycles()]
        assert ["model" in record for record in records] == [False, True, False, True, False, False]
        assert "does not stand in the live folder" in records[5]["reason"]
        seals = game.sealed()
        assert len(set(seals)) == 3 and set(seals[3:]) == {records[3]["sidecar"]["sha256"]}


# ------------------------------------------------------------------ s943a: Beta X-M1-MODEL-PAIR R1, Q5 and Q2
def test_refit_setting_in_practice_with_a_marker_read_error(tmp_path, monkeypatch):
    """Q5, in Beta's own way: refit on, and every look at the practice marker made during the retrain fails
    (EIO). Practice is known from what was approved: one training, no pair, the judged model itself plays."""
    import errno

    from agents import retrain_check, watcher_dispatch

    real, armed = W.is_practice_workspace, []

    def looked(root, evidence):
        if not armed:
            return real(root, evidence)
        read = Path.read_bytes

        def broken(self):
            if self.name == W.MARKER_NAME:
                raise OSError(errno.EIO, "made-up read fault", str(self))
            return read(self)
        with monkeypatch.context() as scope:
            scope.setattr(Path, "read_bytes", broken)
            return real(root, evidence)

    def checked_request(*args, real_dispatch=watcher_dispatch._dispatch_checked_request, **kwargs):
        armed.append(1)
        try:
            return real_dispatch(*args, **kwargs)
        finally:
            armed.clear()

    with played(tmp_path, monkeypatch, 4) as game:
        game.policy(retrain_swap={"refit_on_all_draws": True})
        monkeypatch.setattr(W, "is_practice_workspace", looked)          # the dispatch's look
        monkeypatch.setattr(retrain_check, "is_practice_workspace", looked, raising=False)    # R1's second look
        monkeypatch.setattr(watcher_dispatch, "_dispatch_checked_request", checked_request)
        assert game.run() == 0
        game.once(4)
        game.whole()
        assert game.steps() == [(6, "live")] + FULL_RETRAIN + [(6, "live")] * 3     # one training, no refit
        assert not (game.out / "judged_reference").exists()


@pytest.mark.parametrize("winner", ["same family", "two families", "a model entry that is not the record's"])
def test_loop_takes_the_operational_model_of_a_pair(tmp_path, monkeypatch, capsys, winner):
    """Q2: a pair that reaches the loop (made here by hand; practice never makes one). The loop takes the
    operational entries only, and the model whose digest its own record names; a difference stops with the reason."""
    import inspect

    from agents import retrain_check

    real_run, popen = retrain_check.run, None

    def run(watcher, hook, *args, **kwargs):            # as a request on real draws would be
        hook.request = dict(hook.request, provenance="accepted")
        if "practice" in inspect.signature(real_run).parameters:
            kwargs["practice"] = False
        if "workspace" in inspect.signature(real_run).parameters:     # s958a: the dispatch's one reading
            kwargs["workspace"] = ("pair", "absent")
        return real_run(watcher, hook, *args, **kwargs)

    def start(cmd, *more, **options):
        result = popen(cmd, *more, **options)
        here = Path.cwd()
        if ("meta_prediction_optimizer" in " ".join(map(str, cmd)) and "_retrain_" in here.name
                and [step for step, where in game.steps()].count(5) == 2):         # the refit's Step 5
            record = json.loads((here / LIVE_RECORD).read_text())
            if winner != "same family":
                os.replace(here / LIVE_MODEL, here / "models/reinforcement/best_model.txt")
                record.update(model_type="lightgbm", checkpoint_path="models/reinforcement/best_model.txt")
            (here / LIVE_RECORD).write_text(json.dumps(record))
        return result

    with played(tmp_path, monkeypatch, 4) as game:
        game.policy(retrain_swap={"refit_on_all_draws": True})
        monkeypatch.setattr(retrain_check, "run", run)
        monkeypatch.setattr(retrain_check, "is_practice_workspace", lambda root, evidence: False, raising=False)
        popen = game.runner.subprocess.Popen
        monkeypatch.setattr(game.runner.subprocess, "Popen", start)
        if winner == "a model entry that is not the record's":     # the old model of the other family, still live
            owed = W.LoopRunner._promotion_to_copy

            def offered(self, cdir, store):
                found = owed(self, cdir, store)
                if found:
                    found = (found[0], [(LIVE_MODEL, game.runner.workspace.sha256_file(game.out / LIVE_MODEL))
                                        if name.endswith("best_model.txt") else (name, want) for name, want in found[1]])
                return found
            monkeypatch.setattr(W.LoopRunner, "_promotion_to_copy", offered)
        code = game.run()
        said = capsys.readouterr()
        assert (game.out / "judged_reference" / "pair.json").exists()
        record = json.loads((game.out / LIVE_RECORD).read_bytes())
        if winner == "a model entry that is not the record's":
            assert code == 2 and "is not the model that its record names" in said.err, said.err
            return
        assert code == 0, said.err
        ck = W.load_checkpoint(game.ws)
        assert ck["model"]["sha256"] == record["step5_identity"]["checkpoint_sha256"]       # one identity
        assert ck["model"]["sha256"] != game.runner.workspace.sha256_file(game.out / "judged_reference" / LIVE_MODEL)
        assert Path(ck["model"]["path"]).name == Path(record["checkpoint_path"]).name
        assert not list(Path(ck["model"]["path"]).parent.glob("best_model.cbm")) or winner == "same family"
# ------------------------------------------------------------------ s922a: the approved rerun after a regime day
NPZ, WINDOW, DB_NAME = "bidirectional_survivors_binary.npz", "optimal_window_config.json", "prng_analysis.db"
RUN_ID = "step1_" + "7" * 32


def regime_day(game, on=True):
    """Chapter 13 calls the next counted grade a regime day (both thresholds below any change), and the loop asks."""
    game.policy(regime_shift_triggers={"window_decay_threshold": -1 if on else 0.5,
                                       "survivor_churn_threshold": -1 if on else 0.4},
                loop_regime_search={"mode": "replay" if on else "off"})


@contextmanager
def rerun(tmp_path, monkeypatch, draws, pause=50, step3_code=0):
    """`played`, with stand-ins for Steps 1, 2 and 4 in the folder they start in: a new window with one Step 1 trial
    in that folder's database, new survivors, and Step 2's config and pin for them. Steps 3, 5 and 6 are played's."""
    from agents import watcher_agent
    from database_system import DistributedPRNGDatabase
    from test_item54_inputs import write_survivors
    from utils import dataset_histories, step2_config
    import numpy as np

    with played(tmp_path, monkeypatch, draws, pause=pause) as game:
        real, game.windows, game.found = watcher_agent.WatcherAgent.run_step, 0, []

        def run_step(self, step, params, *, _pin_bundle=None, _loop=None):
            here = Path.cwd()
            if step == 3 and here != game.out and step3_code:
                game.started.append({"step": 3, "cwd": str(here)})
                return {"success": False, "return_code": step3_code, "error": "the histories are not the first draws "
                        "of a practice stream with one session (it holds ['evening', 'midday'])"}
            if step not in (1, 2, 4):
                return real(self, step, params, _pin_bundle=_pin_bundle, _loop=_loop)
            game.started.append({"step": step, "cwd": str(here), "params": dict(params)})
            key = _loop.intent(step, ["stand-in", f"step{step}"])
            child = subprocess.Popen(["true"])
            _loop.started(key, child.pid)
            child.wait()
            if step == 1:
                game.windows += 1
                game.found.append(sorted(p.name for p in here.glob("*.npz")) + sorted(here.glob(ROWS)))
                write_survivors(here / NPZ, score=np.array([0.1 * game.windows, 0.9]))
                DistributedPRNGDatabase(str(here / DB_NAME)).write_step1_trial(
                    RUN_ID, "s", game.windows, "java_lcg", 0, 9, dict(window_size=8, offset=game.windows, skip_min=0,
                    skip_max=5, session="evening", forward_threshold=0.5, reverse_threshold=0.5), 3.0, 1, 1, 3)
                (here / WINDOW).write_text(json.dumps({"window_size": 8, "offset": game.windows,
                                                       "made_by": "stand-in Step 1"}))
                # [Beta R2 Q3] the real Step 1 (window_optimizer.py, "Create train/holdout split") writes its own full
                # split of the dataset under these two names in the folder it runs in: so does the stand-in
                rows = json.loads(Path(params["lottery_history"]).read_bytes())
                _, train, holdout = dataset_histories.split_history([r["draw"] if isinstance(r, dict) else r for r in rows])
                for name, part in (("train_history.json", train), ("holdout_history.json", holdout)):
                    (here / name).write_bytes(dataset_histories.encode_history(part))
            elif step == 2:
                given = json.loads((tmp_path / "optimal_scorer_config.json").read_text())
                params2 = {key: given[key] for key in given if key in step2_config.load_pinned(
                    tmp_path / "optimal_scorer_config.json").params}
                step2_config.write_config_and_pin(params2, here / "optimal_scorer_config.json",
                                                  producer={"study_name": f"rerun {game.windows}"},
                                                  inputs={"survivors_npz": step2_config.file_identity(here / NPZ)})
            _loop.ended(key, 0)
            return {"success": True}

        monkeypatch.setattr(watcher_agent.WatcherAgent, "run_step", run_step)
        regime_day(game)
        yield game


def asked(game):
    """(cycle folder, request id) of the request that waits."""
    cycle = Path(W._cycle_dirs(game.ws)[-1])
    return cycle, json.loads((cycle / "pending.json").read_text())["request_id"]


def approve(game, cycle, request, fork=False):
    """The person's yes, by the road that is there: --approve-loop in the workspace. fork: in a process of its own."""
    import argparse
    import execution_set
    from agents import watcher_agent
    from miner import dataset_authority

    parser = argparse.ArgumentParser()
    W.add_arguments(parser)
    yes = parser.parse_args(["--approve-loop", cycle.name, "--request-id", request])

    def run():
        execution_set.clear_execution_set()
        dataset_authority.clear_frozen_dataset()
        with game.runner.cwd(game.out):
            return W.main_entry(watcher_agent.WatcherAgent(W.configure_practice_watcher(
                watcher_agent.WatcherConfig(), game.out)), yes)
    if not fork:
        return run()
    pid = os.fork()
    if pid == 0:
        try:
            os._exit(run())
        finally:
            os._exit(99)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


def searches(game):
    import sqlite3
    path = game.out / DB_NAME
    if not path.exists():
        return []
    with sqlite3.connect(path) as db:
        return db.execute("SELECT search_id, opened_reason, opened_by_ref FROM step1_search ORDER BY opened_utc").fetchall()


def files_of(game):
    from utils.step2_config import pin_path_for # [Beta R3 finding 2] the pin that the swap moves
    return {name: (game.out / name).read_bytes() if (game.out / name).exists() else None for name in (
        LIVE_RECORD, LIVE_MODEL, ROWS, ROWS_BINDING, NPZ, WINDOW, DB_NAME, "optimal_scorer_config.json",
        str(pin_path_for("optimal_scorer_config.json")), "loop_runs/training_checkpoint.json")}


def no_copy_left(game):
    assert not list(game.out.parent.glob("learner_retrain_*"))
    assert not list(game.out.rglob(".*.promote")) and not list(game.out.rglob(".*.before"))


def test_approved_rerun_seals_with_the_new_window(tmp_path, monkeypatch, capsys):
    """A regime day asks; the person says yes; Steps 1 to 5 run in a copy that starts with no survivors, one search
    is opened for it, the result goes live and Step 6 seals that draw with the new model. Then the run goes on."""
    with rerun(tmp_path, monkeypatch, 4) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        decision = json.loads((cycle / "decision.json").read_text())
        assert decision["steps"] == [1, 2, 3, 4, 5, 6] and len(game.sealed()) == 1
        assert approve(game, cycle, request) == 0
        assert json.loads((cycle / "approval.json").read_text())["state"] == W.A_APPROVED_COMPLETE
        assert json.loads((cycle / "cycle.json").read_text())["state"] == W.COMPLETE
        assert game.steps()[1:7] == [(1, "clone"), (2, "clone"), (3, "clone"), (4, "clone"), (5, "clone"), (6, "live")]
        copy = Path(game.started[1]["cwd"])
        assert copy.name == f"learner_retrain_regime-{cycle.name}" and not copy.exists()
        assert game.started[1]["params"].get("survivors") is None          # nothing of the old window is handed on
        (search_id, reason, ref), = searches(game)
        assert reason == "regime_shift" and ref == decision["regime_search"]["opened_by_ref"]
        assert json.loads((game.out / WINDOW).read_text())["made_by"] == "stand-in Step 1"
        record = json.loads((game.out / LIVE_RECORD).read_text())
        sealed_by = json.loads((cycle / "regime" / "best_model.meta.json").read_text())
        assert game.sealed()[1] == game.runner.workspace.sha256_file(cycle / "regime" / "best_model.meta.json")
        assert game.sealed()[1] != game.sealed()[0] and dict(sealed_by, checkpoint_path=LIVE_MODEL) == record
        from agents import retrain_swap
        from utils.step2_config import load_pinned
        assert record["data_context"]["retrain_recipe"] == retrain_swap.recipe_of(game.out, load_pinned(
            game.out / "optimal_scorer_config.json", expect_npz=game.out / NPZ).step5_record(), {"step2_apply": "on"})
        no_copy_left(game)
        said = capsys.readouterr().out          # point 4: control pools and attribution as in every other cycle
        assert f"[LOOP] {cycle.name} attribution:" in said
        regime_day(game, on=False)
        assert game.run() == 0                      # the run goes on behind it
        game.once(4)
        game.whole()
        assert len(set(game.sealed()[1:])) == 1
        said = capsys.readouterr().out
        assert all(f"[LOOP] {c.name} attribution:" in said for c in game.cycles()[2:])
        assert said.count("[practice] random control, seal:") == 3     # the rerun's draw and the two after it
        assert not any(game.record(c) for c in game.cycles()[:2])      # no retrain in the rerun's cycle


@pytest.mark.parametrize("why", ["step 3 refuses", "stop between steps"])
def test_failed_rerun_seals_with_the_old_model(tmp_path, monkeypatch, why):
    """A rerun whose Step 3 refuses (as Correction 2's Step 3 refuses a search that chose another session, here a
    stand-in result), or that is stopped between two steps: [6] with the old model, by the road a rejection takes."""
    with rerun(tmp_path, monkeypatch, 3, step3_code=1 if why == "step 3 refuses" else 0) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before, at_seal = files_of(game), {}
        game.after_seal[2] = lambda: at_seal.update(files_of(game))
        if why == "stop between steps":
            from agents import watcher_agent
            two = watcher_agent.WatcherAgent.run_step
            monkeypatch.setattr(watcher_agent.WatcherAgent, "run_step", lambda self, step, params, **k: (
                two(self, step, params, **k), step == 2 and (game.out / "STOP").touch())[0])
        assert approve(game, cycle, request) == 1
        regime_day(game, on=False)
        failed = json.loads((cycle / "approval.json").read_text())
        assert failed["state"] == W.A_FAILED
        assert failed["failed"] == ({"step": 3, "rc": 1} if why == "step 3 refuses" else {"step": 3, "rc": "halt"})
        assert files_of(game) == before
        if why == "stop between steps":
            assert game.run() == 2                  # nothing while the stop stands
            (game.out / "STOP").unlink()
        assert game.run() == 0
        game.once(3)
        game.whole()
        no_copy_left(game)
        assert game.sealed()[1] == game.sealed()[0] and at_seal == before     # the old model sealed the draw
        assert json.loads((cycle / "cycle.json").read_text())["state"] == W.COMPLETE
        assert game.record(cycle) is None           # the old model's [6] hands no retrain on


def test_rerun_with_a_damaged_policy_file_does_not_start(tmp_path, monkeypatch):
    """watcher_policies.json says which draws Steps 3 and 5 of a rerun leave out. Damaged in the moment it is read:
    the rerun does not start (never one that learns from all draws), [6] with the old model."""
    from agents import retrain_check

    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before, policy = files_of(game), game.out / "watcher_policies.json"
        whole, made = policy.read_bytes(), retrain_check._remove_clone
        with monkeypatch.context() as fault:        # [s936a] the one read of it is now before the copy is made
            fault.setattr(retrain_check, "_remove_clone", lambda *a, **k: (made(*a, **k), policy.write_bytes(b"{")))
            assert approve(game, cycle, request) == 1
        policy.write_bytes(whole)
        failed = json.loads((cycle / "approval.json").read_text())
        assert (failed["state"], failed["failed"]) == (W.A_FAILED, {"step": 1, "rc": "regime_not_started"})
        regime_day(game, on=False)
        assert files_of(game) == before
        assert game.run() == 0
        game.once(3)
        game.whole()
        no_copy_left(game)
        assert game.sealed()[1] == game.sealed()[0]


@pytest.mark.parametrize("at", ["search", "between steps", "copying back", "before the seal"])
def test_kill_in_a_rerun_and_the_same_command(tmp_path, monkeypatch, at):
    import signal

    from agents import retrain_check

    def die(*args, **kwargs):
        os.kill(os.getpid(), signal.SIGKILL)

    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before, at_seal = files_of(game), {}
        game.after_seal[2] = lambda: at_seal.update(files_of(game))
        with monkeypatch.context() as child:
            if at in ("search", "between steps"):
                def ended(self, key, rc, real=W.StepHook.ended):
                    if at == "search" and key.startswith("step:1:"):
                        die()                       # while Step 1 runs, its search open
                    real(self, key, rc)
                    if at == "between steps" and key.startswith("step:3:"):
                        die()
                child.setattr(W.StepHook, "ended", ended)
            elif at == "copying back":
                def two_files_then_die(root, files, old):
                    moved = [name for name, _ in files if retrain_check._beside(root, name, "promote").exists()]
                    for name in moved[:2]:
                        os.replace(retrain_check._beside(root, name, "promote"), Path(root) / name)
                    assert len(moved) > 2
                    die()
                child.setattr(retrain_check, "_promote", two_files_then_die)
            else:
                child.setattr(W, "checkpoint_from_step5", lambda *a, real=W.checkpoint_from_step5, **k: (
                    real(*a, **k), die()))
            assert approve(game, cycle, request, fork=True) == -signal.SIGKILL
        regime_day(game, on=False)
        assert len(game.sealed()) == 1
        assert game.run() == 0                      # the same command
        assert game.run() == 0
        game.once(3)
        game.whole()
        no_copy_left(game)
        assert game.sealed()[1] == game.sealed()[0] and at_seal == before
        assert json.loads((cycle / "approval.json").read_text())["state"] == W.A_INTERRUPTED
        assert game.record(cycle) is None
        journal = retrain_check._journal(cycle, f"regime-{cycle.name}")
        assert [row["event"] for row in W.read_jsonl(journal)].count("PUT_BACK") == 1     # [NIT-1]


def test_second_rerun_replaces_the_first_search(tmp_path, monkeypatch):
    """Two regime days, each with its yes: one search for each, the second closes the first, nothing is merged."""
    import sqlite3

    with rerun(tmp_path, monkeypatch, 5, pause=1) as game:
        assert game.run() == 0
        assert approve(game, *asked(game)) == 0
        assert game.run() == 0                      # the next draw is a regime day again
        second, request = asked(game)
        assert approve(game, second, request) == 0
        regime_day(game, on=False)
        assert game.run() == 0
        game.once(5)
        game.whole()
        (one, why1, _), (two, why2, ref2) = searches(game)
        assert why1 == why2 == "regime_shift" and one != two
        assert ref2 == json.loads((second / "decision.json").read_text())["regime_search"]["opened_by_ref"]
        with sqlite3.connect(game.out / DB_NAME) as db:
            events = db.execute("SELECT search_id, event_type FROM step1_search_event ORDER BY seq").fetchall()
            trials = db.execute("SELECT trial_number FROM step1_trial_history").fetchall()
        assert (one, "closed") in events and (two, "closed") not in events
        assert trials == [(1,), (2,)]               # the database goes on; the search's survivor set starts empty
        assert game.found == [[], []]
        seals = game.sealed()
        at = [c.name for c in game.cycles()].index(second.name)
        assert len(set(seals)) == 3 and seals[0] != seals[1] and set(seals[1:at]) == {seals[1]}
        assert set(seals[at:]) == {seals[at]} != {seals[1]}       # each rerun seals its own draw with its new model
        decision = json.loads((second / "decision.json").read_text())
        assert decision["regime_search"].get("previous_rejected") is None


def test_retrain_behind_a_rerun_is_compared(tmp_path, monkeypatch):
    """Point 1: the rerun's Steps 3 and 5 leave out the last holdback_draws draws, so the next retrain compares the two
    models on them and is not refused because the live model has seen them."""
    pause = 2
    with rerun(tmp_path, monkeypatch, pause + 5, pause=pause) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        assert approve(game, cycle, request) == 0
        regime_day(game, on=False)
        assert game.run() == 0
        game.whole()
        held = [row["params"] for row in game.started if row["step"] in (1,) and "params" in row]
        assert held and held[0]["train_history"].startswith(str(game.out))     # Step 1: the cycle's own histories
        step5 = [row for row in game.started if row["step"] == 5 and row["cwd"] != str(game.out)][0]
        assert step5["cmd"][step5["cmd"].index("--lottery-data") + 1].startswith(step5["cwd"])
        retrains = [game.record(c) for c in game.cycles() if (game.record(c) or {}).get("check")]
        assert retrains, [game.record(c) for c in game.cycles()]
        check = retrains[0]["check"]
        assert check["live_model"]["files"]["model"] == game.runner.workspace.sha256_file(
            cycle / "regime" / "best_model.cbm")                               # the rerun's model was compared
        assert "has seen" not in json.dumps(retrains)
        assert check["live_model"]["made_with_draws"] <= check["new_model"]["made_with_draws"]


def test_write_back_in_the_practice_loop(tmp_path, monkeypatch):
    """[B161] The grade command carries --sealed-write-back on in practice; after the rerun its database and window
    are the workspace's own, and the next counted grade of a seal that names the rerun's trial writes its row."""
    import sqlite3

    def generation(**kw):
        sha = game.runner.workspace.sha256_file
        return {"schema": "tfm.e2e.pool_step1_generation.v1", "state": "bound", "reason": None,
                "generation_id": "gen-rerun", "generation_artifact_sha256": sha(game.out / NPZ),
                "generation_sidecar_sha256": "b" * 64, "step2_bound_artifact_sha256": sha(game.out / NPZ),
                "step2_pin_digest": "e" * 64, "upstream_config_sha256": "c" * 64,
                "model_sidecar_sha256": sha(game.out / LIVE_RECORD),
                "contributors": [{"generation_id": "gen-rerun", "generation_artifact_sha256": "c" * 64,
                                  "run_id": RUN_ID, "trial_number": 1, "study_name": "s", "row_trial_number": 1,
                                  "rows": 3}], "rows_total": 3}

    with rerun(tmp_path, monkeypatch, 3) as game:
        PCm = game.runner.PC
        build = PCm.build_pool_record
        monkeypatch.setattr(PCm, "build_pool_record", lambda **kw: build(**dict(
            kw, extra={**kw.get("extra", {}), "step1_generation": generation()}) if (game.out / DB_NAME).exists()
            else kw))
        assert game.run() == 0
        cycle, request = asked(game)
        argv = json.loads((cycle / "grade_call.json").read_text())["argv"]
        assert argv[-2:] == ["--sealed-write-back", "on"]
        assert approve(game, cycle, request) == 0
        game.policy(regime_shift_triggers={"window_decay_threshold": 0.5, "survivor_churn_threshold": 0.4})
        assert game.run() == 0                      # the switch stays on: the write-back goes on [GAP-3]
        game.once(3)
        with sqlite3.connect(game.out / DB_NAME) as db:
            rows = db.execute("SELECT run_id, trial_number FROM step1_sealed_grade").fetchall()
        assert rows and set(rows) == {(RUN_ID, 1)}


@pytest.mark.parametrize("kind", ["link", "hard link"])
def test_write_back_refuses_a_database_outside(tmp_path, monkeypatch, capsys, kind):
    """The runner refuses a link anywhere in the workspace before it starts. Behind that, the loop's own grade refuses a
    database of the write-back that is a link or lies outside, before Chapter 13 starts."""
    with played(tmp_path, monkeypatch, 3) as game:
        game.policy(loop_regime_search={"mode": "replay"})      # [GAP-3] the write-back goes with the switch
        outside = tmp_path / "elsewhere.db"
        outside.write_bytes(b"")
        (os.symlink if kind == "link" else os.link)(outside, game.out / DB_NAME)
        assert game.run() == 2
        assert "path:" in capsys.readouterr().err
        checked = game.runner.checked_path
        monkeypatch.setattr(game.runner, "checked_path", lambda path, **kw: Path(path) if Path(path).name == DB_NAME
                            else checked(path, **kw))
        assert game.run() != 0
        said = capsys.readouterr()
        assert "c13_database_outside" in said.out + said.err
        assert not list(game.out.glob("loop_runs/*/grade_call.json")) and outside.read_bytes() == b""


def test_outside_practice_the_command_and_the_refusal_are_as_before():
    """A loop workspace that is no practice: no write-back option is asked for or passed, a rerun still answers
    REGIME_DISPATCH_UNAVAILABLE."""
    ws = SimpleNamespace(root="/nonexistent", marker={"mode": "replay"})
    run = SimpleNamespace(stdout=f"{W.C13_FLAG_RESULT} {W.C13_FLAG_RESULT_ID} {W.C13_FLAG_REQUESTS} "
                                 f"{W.C13_FLAG_AUDIT_PATH} {W.C13_FLAG_WRITE_BACK}", stderr="")
    real = W.subprocess.run
    W.subprocess.run = lambda *a, **k: run
    try:
        plain = W.c13_interface(ws, ["c13"])
        ws.marker["practice"] = {}
        practice = W.c13_interface(ws, ["c13"])
    finally:
        W.subprocess.run = real
    assert plain == {"result_json": True, "audit_only": True} and practice == dict(plain, write_back=True)
    ctx = {"snapshot_pointer": {"path": "p"}, "primary_arm": "a", "cycle_id": "c", "c13_interface": practice,
           "stream": {"sealed_ledger": "l", "pool_grades": "g", "outcome_known_log": "o"}}
    assert W.C13_FLAG_WRITE_BACK not in W.grade_argv(ctx, "/x", [])
    assert W.C13_FLAG_WRITE_BACK not in W.grade_argv(dict(ctx, practice_request="r"), "/x", [])   # [GAP-3] switch off
    assert W.grade_argv(dict(ctx, practice_request="r", regime_policy={"sha256": "s"}), "/x", [])[-2:] == [
        W.C13_FLAG_WRITE_BACK, "on"]
    runner = W.LoopRunner.__new__(W.LoopRunner)
    runner.practice_request = None
    assert runner.run_steps("/x", {}, [1, 2, 3, 4, 5, 6], approval=True) == (False, 1, W.REGIME_DISPATCH_UNAVAILABLE)


# ------------------------------------------------------------------ s929a: the fix round on the rerun
def _die(*args, **kwargs):
    import signal
    os.kill(os.getpid(), signal.SIGKILL)


def test_kill_after_the_copies_beside_before_the_journal_line(tmp_path, monkeypatch):
    """[s927a A1, GAP-1] A kill after every copy beside the live files is made: the COPIES line is written first, so
    the next start puts back and removes them; nothing stays beside the live files."""
    import signal

    from agents import retrain_check

    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        with monkeypatch.context() as child:
            child.setattr(retrain_check, "_copy_beside", lambda *a, real=retrain_check._copy_beside: (real(*a), _die()))
            assert approve(game, cycle, request, fork=True) == -signal.SIGKILL
        regime_day(game, on=False)
        assert game.run() == 0
        assert game.run() == 0
        game.once(3)
        assert game.sealed()[1] == game.sealed()[0]
        no_copy_left(game)


@pytest.mark.parametrize("at", ["copying back", "before the seal"])
def test_undone_rerun_records_no_retrain(tmp_path, monkeypatch, at):
    """[s927a A6, BREAK-1] A kill after the copy's Step 5 ended with 0: the next start puts the old model back and
    records no retrain cooldown for a model that never went live."""
    import signal

    from agents import retrain_check

    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        with monkeypatch.context() as child:
            if at == "copying back":
                child.setattr(retrain_check, "_promote", _die)
            else:
                child.setattr(W, "checkpoint_from_step5", lambda *a, real=W.checkpoint_from_step5, **k: (
                    real(*a, **k), _die()))
            assert approve(game, cycle, request, fork=True) == -signal.SIGKILL
        regime_day(game, on=False)
        assert game.run() == 0
        approval = json.loads((cycle / "approval.json").read_text())
        assert game.sealed()[1] == game.sealed()[0]          # the old model sealed
        assert approval.get("cooldown") == "not_due (rerun interrupted before seal)"


def _rows(path):
    """Every row of every table, read from a copy of the database and its -wal (the original is not opened)."""
    import sqlite3
    import tempfile
    with tempfile.TemporaryDirectory() as there:
        for ending in ("", "-wal"):
            if Path(f"{path}{ending}").exists():
                shutil.copyfile(f"{path}{ending}", Path(there) / f"db{ending}")
        with sqlite3.connect(Path(there) / "db") as db:
            names = [n for n, in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
            return {n: sorted(map(repr, db.execute(f"SELECT * FROM {n}").fetchall())) for n in names}


def _killed_writer(path, note):
    """A writer that commits one row and is killed before it closes: the row lives in the -wal alone."""
    import signal
    import sqlite3
    pid = os.fork()
    if pid == 0:
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE IF NOT EXISTS s929a_note (note TEXT)")
        conn.execute("INSERT INTO s929a_note VALUES (?)", (note,))
        conn.commit()
        os.kill(os.getpid(), signal.SIGKILL)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == -signal.SIGKILL
    assert Path(f"{path}-wal").stat().st_size > 0


@pytest.mark.parametrize("end", ["sealed", "undone"])
def test_wal_of_a_killed_writer(tmp_path, monkeypatch, end):
    """[GAP-2] A row committed by a writer killed before it closed lies in prng_analysis.db-wal alone. The rerun folds
    it in before the copy is made, so it is in the rerun's database. undone: the rerun is killed before its seal; the next
    start puts the old database back, and the live database reads as before, the row included."""
    import signal

    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        live = game.out / DB_NAME
        _killed_writer(live, "committed, in the -wal only")
        before = _rows(live)
        assert before["s929a_note"] == [repr(("committed, in the -wal only",))]
        if end == "sealed":
            assert approve(game, cycle, request) == 0
            now = _rows(live)
            assert now["s929a_note"] == before["s929a_note"] and now["step1_trial_history"]
            assert game.sealed()[1] != game.sealed()[0]
        else:
            with monkeypatch.context() as child:
                child.setattr(W, "checkpoint_from_step5", lambda *a, real=W.checkpoint_from_step5, **k: (
                    real(*a, **k), _die()))
                assert approve(game, cycle, request, fork=True) == -signal.SIGKILL
            regime_day(game, on=False)
            assert game.run() == 0
            assert game.sealed()[1] == game.sealed()[0]
            assert {k: v for k, v in _rows(live).items() if v} == {k: v for k, v in before.items() if v}
        no_copy_left(game)


def test_readback_that_fails_after_the_seal_leaves_nothing_beside(tmp_path, monkeypatch):
    """[NIT-5] The draw is sealed with the new model, then the readback fails: the cycle stops for a person, and the
    old files beside the live ones, which no undo can use after a seal, are removed."""
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        monkeypatch.setattr(W.LoopRunner, "readback", lambda self, *a, real=W.LoopRunner.readback, **k: (
            real(self, *a, **k)[0], "w2_input_mismatch"))
        assert approve(game, cycle, request) == 1
        assert json.loads((cycle / "approval.json").read_text())["state"] == W.A_FAILED
        assert len(game.sealed()) == 2 and game.sealed()[1] != game.sealed()[0]
        no_copy_left(game)


def test_practice_with_the_switch_off_grades_as_before(tmp_path, monkeypatch, capsys):
    """[GAP-3, s927a's comparison] loop_regime_search off: no --sealed-write-back in the grade command, Chapter 13's
    S140b answer is the sentence of 9691f25, and no [B161] line is printed."""
    with played(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        game.once(3)
        for c in game.cycles():
            assert W.C13_FLAG_WRITE_BACK not in json.loads((c / "grade_call.json").read_text())["argv"]
            res = json.dumps(json.loads((c / "c13_result.json").read_text()))
            assert "rows_written" not in res
            assert "the S140b rank score is a legacy measure" in res or '"s140b"' not in res
        said = capsys.readouterr()
        assert "[B161]" not in said.out + said.err


def test_chapter13_without_the_write_back_flag_is_not_refused(tmp_path, monkeypatch):
    """[NIT-7] A Chapter 13 whose help has results and audit-only requests but no --sealed-write-back is not refused
    with PRACTICE_AUDIT_REQUIRED; it grades as before, without the write-back."""
    real = W.c13_interface
    monkeypatch.setattr(W, "c13_interface", lambda ws, cmd: dict(real(ws, cmd), write_back=False))
    with played(tmp_path, monkeypatch, 2) as game:
        assert game.run() == 0
        game.once(2)


# ---------------------------------------------------------------- s936a: Beta X-M1-REGIME-RERUN R1, Q1 to Q3 ----
def _kill_after_two_renames(game, cycle, request, monkeypatch):
    """Beta R1 Q1's kill: the first two renames of the swap are made, then the approval process dies."""
    import signal

    from agents import retrain_check

    def two_files_then_die(root, files, old):
        moved = [name for name, _ in files if retrain_check._beside(root, name, "promote").exists()]
        assert len(moved) > 2
        for name in moved[:2]:
            os.replace(retrain_check._beside(root, name, "promote"), Path(root) / name)
        _die()
    with monkeypatch.context() as child:
        child.setattr(retrain_check, "_promote", two_files_then_die)
        assert approve(game, cycle, request, fork=True) == -signal.SIGKILL


def _unreadable_once(monkeypatch, name):
    """The next read of `name` raises OSError once (a passing disk or permission fault); later reads are whole."""
    real, left = Path.read_bytes, [1]

    def read_bytes(self):
        if self.name == name and left:
            left.pop()
            raise OSError(5, "Input/output error (made up)", str(self))
        return real(self)
    monkeypatch.setattr(Path, "read_bytes", read_bytes)


def _clone_events(cycle):
    from agents import retrain_check
    return [row["event"] for row in W.read_jsonl(retrain_check._journal(cycle, f"regime-{cycle.name}"))].count("CLONE")


def test_q1_two_renames_a_kill_and_a_lost_decision(tmp_path, monkeypatch):
    """[Beta R1 Q1 a] Two renames, a kill, decision.json lost: the next start puts the old files back from the yes and
    the journal's COPIES line, makes the decision again, holds it against pending.json and the yes, and the old
    model seals [6]. A decision that cannot be made again the same stops, with the old files back."""
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before, at_seal = files_of(game), {}
        decision = json.loads((cycle / "decision.json").read_text())
        game.after_seal[2] = lambda: at_seal.update(files_of(game))
        _kill_after_two_renames(game, cycle, request, monkeypatch)
        assert files_of(game) != before
        (cycle / "decision.json").unlink()
        regime_day(game, on=False)
        assert game.run() == 0
        assert game.run() == 0
        game.once(3)
        game.whole()
        no_copy_left(game)
        assert game.sealed()[1] == game.sealed()[0] and at_seal == before
        assert json.loads((cycle / "decision.json").read_text()) == decision
        assert json.loads((cycle / "cycle.json").read_text())["state"] == W.COMPLETE


def test_q1_a_lost_decision_that_differs_stops_with_the_old_files_back(tmp_path, monkeypatch):
    """[Beta R1 Q1 a] As above, but pending.json no longer binds: the old files are back, nothing is sealed, the cycle
    stops decision_lost and the evidence is left as it is."""
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before = files_of(game)
        _kill_after_two_renames(game, cycle, request, monkeypatch)
        (cycle / "decision.json").unlink()
        pending = json.loads((cycle / "pending.json").read_text())
        (cycle / "pending.json").write_text(json.dumps(dict(pending, decision_sha256="0" * 64)))
        regime_day(game, on=False)
        assert game.run() == 2
        assert files_of(game) == before and len(game.sealed()) == 1
        stopped = json.loads((cycle / "cycle.json").read_text())
        assert (stopped["state"], stopped["reason"]) == (W.STOPPED, "decision_lost")
        assert not (cycle / "decision.json").exists() and (cycle / "c13_result.json").exists()


@pytest.mark.parametrize("missing", [WINDOW, NPZ, "optimal_scorer_config.json", ROWS, LIVE_MODEL])
def test_q1_a_needed_file_missing_in_the_copy_is_a_failed_rerun(tmp_path, monkeypatch, missing):
    """[Beta R1 Q1 b] A file the rerun must have made is missing in the copy: checked before the first rename, the
    rerun fails (regime_not_copied) and the old model seals [6]; no new file goes live beside the old window."""
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before = files_of(game)
        real = W.LoopRunner._regime_back

        def back(self, cdir, ctx, clone):
            (Path(clone) / missing).unlink()
            return real(self, cdir, ctx, clone)
        with monkeypatch.context() as fault:
            fault.setattr(W.LoopRunner, "_regime_back", back)
            assert approve(game, cycle, request) == 1
        failed = json.loads((cycle / "approval.json").read_text())
        assert (failed["state"], failed["failed"]) == (W.A_FAILED, {"step": 5, "rc": "regime_not_copied"})
        assert files_of(game) == before
        regime_day(game, on=False)
        assert game.run() == 0
        game.once(3)
        no_copy_left(game)
        assert game.sealed()[1] == game.sealed()[0]


@pytest.mark.parametrize("at", ["search opened", "two renames", "record_cooldown", "approval lost"])
def test_q2_the_same_command_after_a_kill_starts_no_second_search(tmp_path, monkeypatch, capsys, at):
    """[Beta R1 Q2] After a kill, the same --approve-loop with approval.json unreadable once (or lost): refused before
    anything is written or removed; one search start, one CLONE line. The next start then ends the cycle as the
    evidence says: unsealed, the old model seals [6]; sealed, the cycle completes with its seal (not step_failed)."""
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        if at in ("record_cooldown", "search opened"):
            import signal
            from utils.step1_search_ledger import Step1SearchLedger
            with monkeypatch.context() as child:
                if at == "record_cooldown":
                    child.setattr(W, "record_cooldown", _die)
                else:                               # the search is open, its CLONE line not yet written
                    child.setattr(Step1SearchLedger, "open_search", lambda *a, real=Step1SearchLedger.open_search,
                                  **k: (real(*a, **k), _die()))
                assert approve(game, cycle, request, fork=True) == -signal.SIGKILL
            assert len(game.sealed()) == (2 if at == "record_cooldown" else 1)
        else:
            _kill_after_two_renames(game, cycle, request, monkeypatch)
        sealed, kept, opened = list(game.sealed()), (cycle / "approval.json").read_bytes(), []
        from utils.step1_search_ledger import Step1SearchLedger
        real_open = Step1SearchLedger.open_search
        monkeypatch.setattr(Step1SearchLedger, "open_search", lambda *a, **k: (opened.append(1), real_open(*a, **k))[1])
        if at != "approval lost":                   # the loop's own start: refused with the read error, not "waiting"
            capsys.readouterr()
            with monkeypatch.context() as fault:
                _unreadable_once(fault, "approval.json")
                assert game.run() == 2
            said = capsys.readouterr()
            assert "Input/output error (made up)" in said.out + said.err and "WAITING_APPROVAL" not in said.out + said.err
        with monkeypatch.context() as fault:
            if at == "approval lost":
                (cycle / "approval.json").unlink()
            else:
                _unreadable_once(fault, "approval.json")
            assert approve(game, cycle, request) == 2
        said = capsys.readouterr()
        assert ("journal or seal boundary" if at == "approval lost" else "Input/output error (made up)") in said.out + said.err
        clones = 0 if at == "search opened" else 1
        assert (opened, _clone_events(cycle), game.sealed()) == ([], clones, sealed)  # no second search started
        if at == "approval lost":
            assert not (cycle / "approval.json").exists()
            (cycle / "approval.json").write_bytes(kept)     # the person puts it back
        assert (cycle / "approval.json").read_bytes() == kept
        regime_day(game, on=False)
        assert game.run() == 0
        assert game.run() == 0
        game.once(3)
        no_copy_left(game)
        assert (opened, _clone_events(cycle)) == ([], clones)
        state = json.loads((cycle / "cycle.json").read_text())["state"]
        if at == "record_cooldown":
            assert game.sealed()[:2] == sealed and state == W.COMPLETE_RECOVERED
        else:
            assert game.sealed()[1] == game.sealed()[0] and state == W.COMPLETE


@pytest.mark.parametrize("when", ["before the one read", "after the one read"])
def test_q3_policy_changed_after_the_yes(tmp_path, monkeypatch, when):
    """[Beta R1 Q3] watcher_policies.json changed after the yes, still readable, retrain_histories gone. Before the one
    read of it: the rerun does not start (regime_not_started) and the old model seals [6]. After it: the copy holds the
    approved bytes, and Step 5 learns from the held-back histories made in the copy, not from all draws."""
    from agents import retrain_check

    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before, policy = files_of(game), game.out / "watcher_policies.json"
        whole = policy.read_bytes()
        edited = {k: v for k, v in json.loads(whole).items() if k != "retrain_histories"}
        assert edited != json.loads(whole) and json.loads(whole)["retrain_histories"]["mode"] == "on"
        at = "_remove_clone" if when == "before the one read" else "_make_clone"
        real = getattr(retrain_check, at)
        with monkeypatch.context() as fault:
            fault.setattr(retrain_check, at, lambda *a, **k: (real(*a, **k), policy.write_text(json.dumps(edited)))[0])
            assert approve(game, cycle, request) == (1 if when == "before the one read" else 0)
        policy.write_bytes(whole)
        regime_day(game, on=False)
        if when == "after the one read":
            step5 = [row for row in game.started if row["step"] == 5 and row["cwd"] != str(game.out)]
            assert step5 and step5[0]["cmd"][step5[0]["cmd"].index("--lottery-data") + 1].startswith(step5[0]["cwd"])
            return
        failed = json.loads((cycle / "approval.json").read_text())
        assert (failed["state"], failed["failed"]) == (W.A_FAILED, {"step": 1, "rc": "regime_not_started"})
        assert not [row for row in game.started if row["cwd"] != str(game.out)]     # no step ran in a copy
        assert files_of(game) == before
        assert game.run() == 0
        game.once(3)
        no_copy_left(game)
        assert game.sealed()[1] == game.sealed()[0]


def test_q5_switch_off_context_has_no_write_back_key(tmp_path, monkeypatch):
    """[Beta R1 Q5] With the regime switch off the saved context's c13_interface is the one of 9691f25 (two keys)."""
    with played(tmp_path, monkeypatch, 2) as game:
        assert game.run() == 0
        for c in game.cycles():
            assert sorted(json.loads((c / "context.json").read_text())["c13_interface"]) == ["audit_only", "result_json"]


# ------------------------------------------ the short read s942a: what the third round had left half recovered ----
def _run_and_die(game, monkeypatch):
    """The next start: the old model's Step 6 seals, then the loop dies before the cycle is complete."""
    import signal

    with monkeypatch.context() as child:
        child.setattr(W.LoopRunner, "readback", _die)
        pid = os.fork()
        if pid == 0:
            try:
                os._exit(game.run())
            finally:
                os._exit(99)
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == -signal.SIGKILL


@pytest.mark.parametrize("how", ["killed", "killed, decision lost", "failed"])
def test_a_kill_after_the_old_model_sealed(tmp_path, monkeypatch, how):
    """A rerun put back, the old model's [6] sealed, then a kill: the cycle completes with that seal, as after a
    rejection; it is not stopped as a failed step, and the workspace goes on."""
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before = files_of(game)
        if how == "failed":
            real = W.LoopRunner._regime_back

            def back(self, cdir, ctx, clone):
                (Path(clone) / WINDOW).unlink()
                return real(self, cdir, ctx, clone)
            with monkeypatch.context() as fault:
                fault.setattr(W.LoopRunner, "_regime_back", back)
                assert approve(game, cycle, request) == 1
        else:
            _kill_after_two_renames(game, cycle, request, monkeypatch)
            if how.endswith("lost"):
                (cycle / "decision.json").unlink()
        regime_day(game, on=False)
        _run_and_die(game, monkeypatch)
        assert files_of(game) == before and len(game.sealed()) == 2
        assert (game.run(), game.run()) == (0, 0)
        game.once(3)
        no_copy_left(game)
        assert game.sealed()[1] == game.sealed()[0]
        assert json.loads((cycle / "cycle.json").read_text())["state"] == W.COMPLETE_RECOVERED


@pytest.mark.parametrize("which", ["pending.json", "earlier cycle.json", "earlier decision.json"])
def test_one_read_error_while_the_decision_is_made_again(tmp_path, monkeypatch, which):
    """decision.json lost, and ONE read of its evidence fails: refused with nothing written; the same start again ends it."""
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        earlier, name = Path(W._cycle_dirs(game.ws)[-2]), which.split()[-1]
        _kill_after_two_renames(game, cycle, request, monkeypatch)
        (cycle / "decision.json").unlink()
        regime_day(game, on=False)
        real, left = Path.read_bytes, [1]

        def read_bytes(self):
            if self == (earlier if which.startswith("earlier") else cycle) / name and left:
                left.pop()
                raise OSError(5, "Input/output error (made up)", str(self))
            return real(self)
        with monkeypatch.context() as fault:
            fault.setattr(Path, "read_bytes", read_bytes)
            assert game.run() == 2 and not left
        assert not (cycle / "cycle.json").exists() and len(game.sealed()) == 1
        assert (game.run(), game.run()) == (0, 0)
        game.once(3)
        assert game.sealed()[1] == game.sealed()[0]
        assert json.loads((cycle / "cycle.json").read_text())["state"] == W.COMPLETE


def test_a_whole_pending_record_of_another_request_stops(tmp_path, monkeypatch):
    """decision.json lost, and pending.json written anew, whole in itself: not the request that the yes names."""
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before = files_of(game)
        _kill_after_two_renames(game, cycle, request, monkeypatch)
        (cycle / "decision.json").unlink()
        body = {k: v for k, v in json.loads((cycle / "pending.json").read_text()).items() if k != "request_sha256"}
        body["made_up"] = True
        (cycle / "pending.json").write_text(json.dumps(dict(body, request_sha256=W.sha256_obj(body))))
        regime_day(game, on=False)
        assert game.run() == 2 and files_of(game) == before and len(game.sealed()) == 1
        assert json.loads((cycle / "cycle.json").read_text())["reason"] == "decision_lost"


# ------------------------------------------ Beta X-M1-REGIME-RERUN R2: the fourth fix round (s949a) ----
def _sums(game):
    return {name: None if data is None else hashlib.sha256(data).hexdigest() for name, data in files_of(game).items()}


def _fail_once(monkeypatch, path, in_the_loop=False, times=1):
    """The next read of exactly `path` raises OSError once (or `times`); later reads are whole. Returns what is left
    (empty: used). in_the_loop: only a read made by the loop's restart rule (LoopRunner.reconcile), not by the runner."""
    real, left, inside = Path.read_bytes, [1] * times, [not in_the_loop]

    def read_bytes(self):
        if self == path and left and inside[0]:
            left.pop()
            raise OSError(5, "Input/output error (made up)", str(self))
        return real(self)
    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    if in_the_loop:
        rule = W.LoopRunner.reconcile

        def reconcile(self, cdir):
            inside[0] = True
            try:
                return rule(self, cdir)
            finally:
                inside[0] = False
        monkeypatch.setattr(W.LoopRunner, "reconcile", reconcile)
    return left


@pytest.mark.parametrize("name", ["context.json", "approval.json", "decision.json"])
def test_r2_q1_one_read_error_after_two_renames(tmp_path, monkeypatch, capsys, name):
    """[Beta R2 Q1] A kill in the middle of the renames, then ONE read error on a record of the cycle, read by the loop
    (as Beta made it, inside the loop's restart rule): refused before anything is written; the next clean start brings
    every file back (each by its sum) and the old model seals once. (Killed mid-swap, the cycle has no cycle.json.)"""
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before, at_seal = _sums(game), {}
        game.after_seal[2] = lambda: at_seal.update(_sums(game))
        _kill_after_two_renames(game, cycle, request, monkeypatch)
        killed = _sums(game)
        assert killed != before and not (cycle / "cycle.json").exists()
        regime_day(game, on=False)
        capsys.readouterr()
        with monkeypatch.context() as fault:
            left = _fail_once(fault, cycle / name, in_the_loop=True)
            assert game.run() == 2 and not left
        said = capsys.readouterr()
        assert "Input/output error (made up)" in said.out + said.err
        assert _sums(game) == killed and not (cycle / "cycle.json").exists() and len(game.sealed()) == 1
        assert (game.run(), game.run()) == (0, 0)
        game.once(3)
        no_copy_left(game)
        assert at_seal == before and game.sealed()[1] == game.sealed()[0]     # every file back; the old model sealed once
        assert json.loads((cycle / "cycle.json").read_text())["state"] == W.COMPLETE


@pytest.mark.parametrize("damage", ["missing", "not json"])
def test_r2_q1_context_gone_beside_a_yes_is_refused_by_name(tmp_path, monkeypatch, capsys, damage):
    """[Beta R2 Q1] context.json gone or no JSON while approval.json and the swap's journal are there: the cycle is not
    ended as "no context"; it is refused by name. Put back, the next start brings every file back and seals once."""
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before = _sums(game)
        at_seal = {}
        game.after_seal[2] = lambda: at_seal.update(_sums(game))
        _kill_after_two_renames(game, cycle, request, monkeypatch)
        killed, kept = _sums(game), (cycle / "context.json").read_bytes()
        regime_day(game, on=False)
        (cycle / "context.json").unlink() if damage == "missing" else (cycle / "context.json").write_text("{")
        capsys.readouterr()
        assert game.run() == 2
        said = capsys.readouterr()
        assert "context.json" in said.out + said.err and "shows that this cycle's yes was used" in said.out + said.err
        assert _sums(game) == killed and not (cycle / "cycle.json").exists() and len(game.sealed()) == 1
        (cycle / "context.json").write_bytes(kept)               # the person puts it back
        assert (game.run(), game.run()) == (0, 0)
        game.once(3)
        no_copy_left(game)
        assert at_seal == before and game.sealed()[1] == game.sealed()[0]
        assert json.loads((cycle / "cycle.json").read_text())["state"] == W.COMPLETE


def test_r2_q1_pending_read_error_while_waiting_is_refused(tmp_path, monkeypatch, capsys):
    """[Beta R2 Q1] A cycle that waits for its yes, a read error on pending.json in the practice runner (which then
    starts the loop) and again in the loop's restart rule: refused, not STOPPED for good; the same command then waits."""
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        with monkeypatch.context() as fault:
            left = _fail_once(fault, cycle / "pending.json", times=2)
            assert game.run() == 2 and not left
        assert not (cycle / "cycle.json").exists()
        assert approve(game, cycle, request) == 0
        regime_day(game, on=False)
        assert game.run() == 0
        game.once(3)
        assert json.loads((cycle / "cycle.json").read_text())["state"] == W.COMPLETE


def test_r2_q3_step1_writes_its_split_and_three_retrains_are_compared(tmp_path, monkeypatch):
    """[Beta R2 Q3] The Step 1 stand-in writes its full split under the two names in the copy, as the real one does.
    Steps 3 and 5 still learn from the held-back histories in their own folder, and the next three retrains are
    compared, not refused because the live model has seen the held-back draws. (A compared retrain is followed by the
    pause of 2 draws; a refused one is not, so on the package three refusals came in 7 draws: 11 hold three comparisons.)"""
    pause = 2
    with rerun(tmp_path, monkeypatch, pause + 9, pause=pause) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        assert approve(game, cycle, request) == 0
        regime_day(game, on=False)
        assert game.run() == 0
        game.whole()
        records = [game.record(c) for c in game.cycles() if game.record(c)]
        assert "has seen" not in json.dumps(records), [r.get("reason") for r in records]    # not refused for overlap
        retrains = [r for r in records if r.get("check")]
        assert len(retrains) >= 3, records
        copy = [row for row in game.started if row["step"] in (3, 5) and f"regime-{cycle.name}" in row["cwd"]]
        assert [row["step"] for row in copy] == [3, 5]
        for row, key in zip(copy, ("train-history", "lottery-data")):
            for flag in (key, "holdout-history"):
                assert row["cmd"][row["cmd"].index("--" + flag) + 1].startswith(row["cwd"] + "/regime_histories/")
        record = json.loads((cycle / "regime" / Path(LIVE_RECORD).name).read_text())["data_context"]
        held = record["holdout_window"]["end_draw"] - record["holdout_window"]["start_draw"] + 1
        assert held < 300 and record["training_window"]["end_draw"] == record["holdout_window"]["start_draw"] - 1
        assert retrains[0]["check"]["live_model"]["files"]["model"] == game.runner.workspace.sha256_file(
            cycle / "regime" / Path(LIVE_MODEL).name)                # the rerun's model was compared


@pytest.mark.parametrize("before_step", [3, 5])
def test_r2_q3_histories_changed_in_the_copy_is_a_failed_rerun(tmp_path, monkeypatch, before_step):
    """[Beta R2 Q3] The held-back histories are checked (utils/dataset_histories.verify_histories, as item 26 does)
    right before Step 3 and right before Step 5. Changed in between: the road of a failed rerun, the old model seals."""
    from agents import watcher_agent
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before = files_of(game)
        inner = watcher_agent.WatcherAgent.run_step

        def run_step(self, step, params, **kw):
            done = inner(self, step, params, **kw)
            if step == before_step - 1 and Path.cwd() != game.out:
                path = Path.cwd() / "regime_histories" / "holdout_history.json"
                path.write_bytes(path.read_bytes() + b"\n")
            return done
        monkeypatch.setattr(watcher_agent.WatcherAgent, "run_step", run_step)
        assert approve(game, cycle, request) == 1
        failed = json.loads((cycle / "approval.json").read_text())["failed"]
        assert failed == {"step": before_step, "rc": "regime_histories_changed"}
        assert before_step not in [row["step"] for row in game.started if row["cwd"] != str(game.out)]
        assert files_of(game) == before
        regime_day(game, on=False)
        assert game.run() == 0
        game.once(3)
        no_copy_left(game)
        assert game.sealed()[1] == game.sealed()[0]
        assert json.loads((cycle / "cycle.json").read_text())["state"] == W.COMPLETE


def test_r2_3a_an_empty_decision_is_a_lost_one(tmp_path, monkeypatch):
    """[Beta R2] decision.json is {} after the kill: the yes with Steps 1 to 6 marks the rerun, the old files come
    back, the decision is made again bound to pending.json and the yes, and the old model seals once."""
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before, decision = _sums(game), json.loads((cycle / "decision.json").read_text())
        at_seal = {}
        game.after_seal[2] = lambda: at_seal.update(_sums(game))
        _kill_after_two_renames(game, cycle, request, monkeypatch)
        (cycle / "decision.json").write_text("{}")
        regime_day(game, on=False)
        assert (game.run(), game.run()) == (0, 0)
        game.once(3)
        no_copy_left(game)
        assert at_seal == before and game.sealed()[1] == game.sealed()[0]
        assert json.loads((cycle / "decision.json").read_text()) == decision
        assert json.loads((cycle / "cycle.json").read_text())["state"] == W.COMPLETE


def test_r2_3b_journal_lost_after_the_renames_is_refused(tmp_path, monkeypatch, capsys):
    """[Beta R2] The swap's journal lost after the renames: old files lie beside the live ones and there is no COPIES
    line. Refused by name, nothing put back, no PUT_BACK line; with the journal back, every file back and one seal."""
    from agents import retrain_check
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before = _sums(game)
        at_seal = {}
        game.after_seal[2] = lambda: at_seal.update(_sums(game))
        _kill_after_two_renames(game, cycle, request, monkeypatch)
        journal = retrain_check._journal(cycle, f"regime-{cycle.name}")
        killed, kept = _sums(game), journal.read_bytes()
        journal.unlink()
        regime_day(game, on=False)
        capsys.readouterr()
        assert game.run() == 2
        said = capsys.readouterr()
        assert journal.name in said.out + said.err and "no COPIES line" in said.out + said.err
        # [owner 12-29] approval.json was written before this refusal: never "nothing was written"
        assert "nothing was written" not in said.out + said.err
        assert "approval.json already records that the rerun did not finish" in said.out + said.err
        assert json.loads((cycle / "approval.json").read_text())["state"] == "INTERRUPTED"
        assert _sums(game) == killed and not journal.exists() and len(game.sealed()) == 1
        assert not (cycle / "cycle.json").exists()
        journal.write_bytes(kept)                               # the person puts it back
        assert (game.run(), game.run()) == (0, 0)
        game.once(3)
        no_copy_left(game)
        assert at_seal == before and game.sealed()[1] == game.sealed()[0]
        assert json.loads((cycle / "cycle.json").read_text())["state"] == W.COMPLETE


def test_r2_3c_decision_and_audit_lost(tmp_path, monkeypatch):
    """[Beta R2] decision.json and the audit both lost after the kill: the old files come back and the cycle stops
    decision_lost with nothing sealed (no UnboundLocalError, a terminal record is written)."""
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before = _sums(game)
        _kill_after_two_renames(game, cycle, request, monkeypatch)
        (cycle / "decision.json").unlink()
        (cycle / "c13_request_audit_only.json").unlink()
        regime_day(game, on=False)
        assert game.run() == 2
        assert _sums(game) == before and len(game.sealed()) == 1
        assert json.loads((cycle / "cycle.json").read_text())["reason"] == "decision_lost"


def test_r2_q2_waiting_text_names_the_missing_approval(tmp_path, monkeypatch, capsys):
    """[Beta R2 Q2] approval.json lost after a kill: the practice command still waits, and says which record is
    missing and that this yes was used."""
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        _kill_after_two_renames(game, cycle, request, monkeypatch)
        (cycle / "approval.json").unlink()
        regime_day(game, on=False)
        capsys.readouterr()
        assert game.run() == 0
        said = capsys.readouterr().out
        assert "[practice] waiting for approval" in said and "approval.json is missing, but" in said
        assert f"swap-regime-{cycle.name}.jsonl" in said
