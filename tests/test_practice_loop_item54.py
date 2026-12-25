"""Synthetic entry and handoff tests for item 54."""
import importlib
import hashlib
import json
import os
import tempfile
import socket
import shutil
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
def practice_setup(runner, tmp_path, monkeypatch, expected_setup=0, holdout=3, survivors=None):
    from scripts.practice import practice_streams as generator

    set_synthetic_halt_paths(tmp_path, monkeypatch)
    real_git = runner.workspace._git

    def copy_test_programs(arguments, cwd=None):
        if arguments[0] != "clone":
            return real_git(arguments, cwd=runner.REPO)
        target = Path(arguments[-1])
        tracked = runner.subprocess.check_output(["git", "ls-files", "-z"], cwd=runner.REPO)
        configs = {"distributed_config.json", "rig_profiles_config.json",
                   "optimal_scorer_config.json"}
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
        spec = {"calendar": {"n_days": 23}}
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
        runner.k3.do_stage(SimpleNamespace(root=paths["root"], stream_id=ws.stream_id,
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
        loop.run_steps(str(tmp_path), {"params": {}}, [3, 5])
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
    assert loop.run_steps(str(tmp_path), {"params": {"step2_apply": "on"}}, [3, 5, 4, 6])[0]
    for step in (3, 4, 6):
        assert "step2_config" not in sightings[step]
    for step in (4, 6):
        assert "step2_apply" not in sightings[step]


def test_practice_interrupted_grade_advice_repeats(tmp_path, monkeypatch):
    runner = entry()
    loop = runner.loop.LoopRunner(None, SimpleNamespace(root=str(tmp_path), grades="synthetic"),
                                  practice_request="synthetic")
    cycle = tmp_path / "cyc_synthetic"
    cycle.mkdir()
    (cycle / "context.json").write_text("{}")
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
