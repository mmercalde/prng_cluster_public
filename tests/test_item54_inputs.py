"""Synthetic input and workspace import regressions for item 54."""
import argparse
import stat
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agents import watcher_agent as watcher
from preflight_check import PreflightChecker
from scripts import make_loop_workspace as workspace
from utils.canonical_arrays import CANONICAL_ARRAY_CONTRACT


@pytest.mark.parametrize("step,key,default", [
    (3, "survivors", "bidirectional_survivors_binary.npz"),
    (3, "config", "optimal_scorer_config.json"),
    (3, "train_history", "train_history.json"),
    (3, "holdout_history", "holdout_history.json"),
    (5, "survivors", "survivors_with_scores.json"),
    (5, "lottery_data", "train_history.json"),
])
def test_named_file_replaces_default(tmp_path, monkeypatch, step, key, default):
    monkeypatch.chdir(tmp_path)
    checker = PreflightChecker(config_file=str(tmp_path / "no-config.json"))
    for filename in checker.STEP_INPUTS[step]:
        Path(filename).touch()
    override = tmp_path / "named"
    answer = checker.check_step_inputs(step, {key: override})
    assert answer["missing"] == [str(override)]
    override.touch()
    Path(default).unlink()
    answer = checker.check_step_inputs(step, {key: override})
    assert answer["all_present"]
    assert str(override) in answer["present"]


def test_step2_and_step6_fixed_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checker = PreflightChecker(config_file=str(tmp_path / "no-config.json"))
    params = dict(survivors="unused", train_history="unused", holdout_history="unused")
    assert checker.check_step_inputs(2, params)["missing"] == checker.STEP_INPUTS[2]
    assert checker.check_step_inputs(6, params) == {"all_present": True, "present": [], "missing": []}


def test_watcher_handoff(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    manifest = {"default_params": {"train_history": "manifest.json", "holdout_history": "default.json"}}
    (manifest_dir / watcher.STEP_MANIFESTS[3]).write_text(json.dumps(manifest))
    agent = object.__new__(watcher.WatcherAgent)
    agent.config = SimpleNamespace(manifests_dir=str(manifest_dir))
    monkeypatch.setattr(agent, "_ensure_execution_set", lambda params: None)
    seen = []

    def check(step, params=None):
        seen.append((step, params))
        return False, "Primary input missing: synthetic"

    monkeypatch.setattr(agent, "_run_preflight_check", check)
    params = {"holdout_history": "explicit.json", "survivors": "undeclared.npz"}
    for step in (1, 3):
        answer = agent.run_step(step, params)
        assert answer["blocked_by"] == "preflight_hard_failure"
    assert seen[0] == (1, None)
    assert seen[1] == (3, {"train_history": "manifest.json", "holdout_history": "explicit.json"})


def write_survivors(path, **overrides):
    arrays = {name: np.array([1, 2], dtype=dtype) for name, dtype in CANONICAL_ARRAY_CONTRACT}
    for name in ("forward_matches", "reverse_matches", "score"):
        arrays[name].fill(0.5)
    arrays.update(overrides)
    np.savez(path, **arrays)


@pytest.fixture
def import_args(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    marker = {"schema": workspace.MARKER_SCHEMA, "workspace": str(ws)}
    workspace.write_json_atomic(ws / workspace.MARKER, marker)
    scored = tmp_path / "scored.json"
    scored.write_bytes(b'[{"seed": 1}]')
    model = tmp_path / "model.cbm"
    model.write_bytes(b"synthetic model")
    sidecar = tmp_path / "sidecar.json"
    sidecar.write_text(json.dumps({"checkpoint_path": str(model), "data_context": {
        "training_input": {"schema": workspace.TRAINING_INPUT_SCHEMA, "rows": 1,
                           "file_sha256": workspace.sha256_file(scored)}}}))
    source = tmp_path / "finished.npz"
    write_survivors(source)
    return SimpleNamespace(workspace=ws, scored=scored, model=model, sidecar=sidecar,
                           survivors=source)


def test_import_records_verified_copy(import_args):
    workspace.cmd_import_checkpoint(import_args)
    src = import_args.survivors
    dst = import_args.workspace / "bidirectional_survivors_binary.npz"
    assert dst.read_bytes() == src.read_bytes()
    assert stat.S_IMODE(dst.stat().st_mode) == 0o600
    record = json.loads((import_args.workspace / workspace.CHECKPOINT).read_text())
    assert record["source"]["survivors"] == str(src)
    assert workspace.load_marker(import_args.workspace)["survivors"] == {
        "name": dst.name, "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "size_bytes": src.stat().st_size}


@pytest.mark.parametrize("fault", ["existing", "symlink", "hardlink", "broken", "missing-seeds",
                                   "float-seeds", "matrix-seeds", "object-array", "changed", "bad-copy"])
def test_import_refuses_bad_survivors(import_args, tmp_path, monkeypatch, fault):
    args = import_args
    original = args.survivors
    if fault == "existing":
        (args.workspace / "bidirectional_survivors_binary.npz").touch()
    elif fault in {"symlink", "hardlink"}:
        args.survivors = tmp_path / "alias.npz"
        if fault == "symlink":
            args.survivors.symlink_to(original)
        else:
            os.link(original, args.survivors)
    elif fault == "broken":
        original.write_bytes(original.read_bytes()[:24])
    elif fault == "missing-seeds":
        np.savez(original, irrelevant=np.array([1]))
    elif fault == "float-seeds":
        write_survivors(original, seeds=np.array([1.5]))
    elif fault == "matrix-seeds":
        write_survivors(original, seeds=np.array([[1]]))
    elif fault == "object-array":
        write_survivors(original, seeds=np.array([1], dtype=object))
    else:
        copy = workspace.shutil.copyfileobj

        def intervene(src, dest, *args, **kwargs):
            copy(src, dest, *args, **kwargs)
            dest.flush()
            changed = original if fault == "changed" else Path(dest.name)
            write_survivors(changed, seeds=np.array([5, 6], dtype=np.uint32))

        monkeypatch.setattr(workspace.shutil, "copyfileobj", intervene)
    marker = args.workspace / workspace.MARKER
    before = marker.read_bytes()
    with pytest.raises(workspace.Refused, match="survivors"):
        workspace.cmd_import_checkpoint(args)
    assert marker.read_bytes() == before
    assert not (args.workspace / workspace.CHECKPOINT).exists()


@pytest.mark.parametrize("missing", [None, "survivors", "history"])
def test_practice_approval_checks_real_inputs(tmp_path, monkeypatch, caplog, missing):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    import test_practice_loop_item54 as item54
    from miner import dataset_authority as authority

    runner = item54.entry()
    root = tmp_path / "learner"
    source = tmp_path / "finished.npz"
    write_survivors(source)
    survivor_arg = None if missing == "survivors" else source
    with item54.practice_setup(runner, tmp_path, monkeypatch, holdout=2, survivors=survivor_arg) as args:
        ws, paths = runner.receivers(root)
        private = Path(args[args.index("--private") + 1])
        if survivor_arg is None:
            assert "survivors" not in ws.marker
            assert not (root / workspace.SURVIVORS).exists()
        else:
            assert ws.marker["survivors"] == {
                "name": workspace.SURVIVORS,
                "sha256": workspace.sha256_file(source),
                "size_bytes": source.stat().st_size,
            }
            assert workspace.sha256_file(root / workspace.SURVIVORS) == workspace.sha256_file(source)
            assert runner.read(private / "checkpoint_provenance.json")["survivors"] == str(source)
            assert "source" not in runner.read(ws.checkpoint_path)
        assert runner.read(private / "binding.json")["marker_sha256"] == runner.loop.sha256_obj(ws.marker)
        preflight = watcher.WatcherAgent._run_preflight_check
        watcher_run = watcher.WatcherAgent.run_step
        launch = runner.launch_learner
        agent = item54.stand_in(runner, monkeypatch, root)
        monkeypatch.setattr(runner, "launch_learner", launch)
        monkeypatch.setattr(watcher, "WatcherAgent", lambda config: agent)
        subprocess_run = runner.subprocess.run

        def dispatch(cmd, **kwargs):
            if "_learn" not in cmd:
                return subprocess_run(cmd, **kwargs)
            assert runner.main(cmd[3:]) == 0
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(runner.subprocess, "run", dispatch)
        fake_run = agent.run_step
        command_log = []
        active = {}
        agent.config.manifests_dir = str(root / "agent_manifests")
        agent.config.get_step_timeout_minutes = lambda step: 1
        agent._ensure_execution_set = lambda params: None
        agent._run_preflight_check = preflight.__get__(agent)
        agent._run_post_step_cleanup = lambda step: None
        agent._find_results = lambda step: None
        monkeypatch.setattr(watcher, "PreflightChecker", lambda: checker)
        monkeypatch.setattr(authority, "_active_execution_set", lambda: None)
        monkeypatch.setattr(authority, "load_provisioning_nodes", lambda: [])
        monkeypatch.setattr(authority, "default_provisioning_manifest_path",
                            lambda: str(root / "dataset_provisioning.json"))
        monkeypatch.setattr(authority, "write_run_provenance", lambda *a, **kw: None)
        config = tmp_path / "no-nodes.json"
        config.write_text('{"nodes": []}')
        checker = PreflightChecker(config_file=str(config), repo_root=str(root))
        monkeypatch.setattr(checker, "check_ramdisk", lambda step: {"populated": True})
        monkeypatch.setattr(watcher, "check_output_freshness", lambda step: pytest.fail("loop forced freshness"))

        def run(step, params, *, _pin_bundle=None, _loop=None):
            active.update(params=params, hook=_loop)
            if missing == "history" and step == 3:
                Path(params["train_history"]).unlink(missing_ok=True)
            return watcher_run(agent, step, params, _pin_bundle=_pin_bundle, _loop=_loop)

        def stream(cmd, step, timeout):
            command_log.append((step, cmd))
            params = active["params"]
            if step == 3:
                for flag in ("train-history", "holdout-history"):
                    assert cmd[cmd.index("--" + flag) + 1] == params[flag.replace("-", "_")]
                assert cmd[cmd.index("--survivors") + 1] == workspace.SURVIVORS
                (root / "survivors_with_scores.json").write_text('[{"seed": 1}]')
            if step == 5:
                assert cmd[cmd.index("--lottery-data") + 1] == params["train_history"]
                assert cmd[cmd.index("--holdout-history") + 1] == params["holdout_history"]
                assert cmd[cmd.index("--survivors") + 1] == "survivors_with_scores.json"
            if step == 6:
                assert cmd[cmd.index("--lottery-history") + 1] == params["lottery_history"]
            result = fake_run(step, params, _loop=active["hook"])
            return SimpleNamespace(returncode=0 if result["success"] else 1, stdout="", stderr="")

        agent.run_step = run
        agent._run_step_streaming = stream
        current = runner.current_pointer(paths, ws)
        day, session = runner.PC.next_draw_key(runner.PC.draw_key(current.last_draw))
        fixture = tmp_path / "approval.json"
        fixture.write_text(json.dumps({"schema": item54.W.SCHEMA_FIXTURE, "requests": [{
            "request_id": "input-review", "graded_draw": {"date": day, "session": session},
            "steps": [3, 5, 6]}]}))

        try:
            assert runner.main(args + ["--loop-replay-approval-fixture", str(fixture)]) == 0
            cycle = Path(item54.W._cycle_dirs(ws)[-1])
            assert runner.read(cycle / "grade_check.json")["ok"]
            pending = runner.read(cycle / "pending.json")
            parser = argparse.ArgumentParser()
            item54.W.add_arguments(parser)
            approval = parser.parse_args(["--approve-loop", cycle.name, "--request-id", pending["request_id"]])
            with runner.cwd(root):
                code = item54.W.main_entry(agent, approval)
            if missing is None:
                assert code == 0
                assert [step for step, _ in command_log] == [6, 3, 5, 6]
            else:
                assert code != 0
                assert [step for step, _ in command_log] == [6]
                missing_path = workspace.SURVIVORS if missing == "survivors" else str(cycle / "train_history.json")
                assert "Primary input missing" in caplog.text
                assert missing_path in caplog.text
        finally:
            authority.clear_frozen_dataset()


@pytest.mark.parametrize("step", range(1, 7))
def test_ordinary_preflight_matches_main(tmp_path, monkeypatch, capsys, caplog, step):
    import ast
    import inspect
    import logging
    import re
    import subprocess
    import sys
    from types import ModuleType

    repo = Path(__file__).resolve().parents[1]
    config = tmp_path / "distributed_config.json"
    config.write_text('{"nodes": []}')
    manifests = tmp_path / "agent_manifests"
    manifests.mkdir()
    dataset = tmp_path / "synthetic.json"
    (manifests / "window_optimizer.json").write_text(json.dumps({"required_inputs": [dataset.name]}))
    monkeypatch.chdir(tmp_path)
    before = {}
    for name in ("preflight_check.py", "agents/watcher_agent.py"):
        before[name] = subprocess.check_output(["git", "-C", str(repo), "show", f"8b4c015:{name}"])
    old = ModuleType("lp54_baseline_preflight")
    old.__file__ = str(tmp_path / "preflight_check.py")
    monkeypatch.setitem(sys.modules, old.__name__, old)
    exec(compile(before["preflight_check.py"], old.__file__, "exec"), vars(old))
    old.logger = logging.getLogger("preflight_check")
    syntax = ast.parse(before["agents/watcher_agent.py"])
    agent_node = next(node for node in syntax.body if isinstance(node, ast.ClassDef)
                      and node.name == "WatcherAgent")
    check_node = next(node for node in agent_node.body if isinstance(node, ast.FunctionDef)
                      and node.name == "_run_preflight_check")
    namespace = vars(watcher).copy()
    exec(compile(ast.Module(body=[check_node], type_ignores=[]), "baseline", "exec"), namespace)
    from preflight_check import PreflightChecker as CurrentChecker
    filenames = (dataset.name,) if step == 1 else CurrentChecker.STEP_INPUTS[step]
    caplog.set_level(logging.INFO)

    def without_elapsed(text):
        if text is None:
            return text
        return re.sub(r"(?<=Duration: )\d+\.\d+s|(?<=, )\d+\.\d+s(?=\)$)", "<elapsed>", text)

    for complete in (False, True):
        if complete:
            for filename in filenames:
                Path(filename).write_text('[{"date":"2020-01-01","session":"midday","draw":"123"}]')
        observations = []
        for checker_class, method in (
            (old.PreflightChecker, namespace["_run_preflight_check"]),
            (CurrentChecker, watcher.WatcherAgent._run_preflight_check),
        ):
            checker = checker_class(config_file=str(config), repo_root=str(tmp_path))
            monkeypatch.setitem(method.__globals__, "PreflightChecker", lambda: checker)
            result = method(object(), step)
            printed = without_elapsed(capsys.readouterr().out)
            logged = [(r.name, r.levelno, without_elapsed(r.getMessage())) for r in caplog.records]
            caplog.clear()
            details = checker.check_all(step).to_dict()
            caplog.clear()
            details.pop("duration_seconds")
            details.pop("timestamp")
            observations.append(((result[0], without_elapsed(result[1])), printed, logged, details))
        assert observations[0] == observations[1]
        assert observations[1][0][0] == (complete or step == 6)

        cli = tmp_path / "preflight_check.py"
        results = []
        for source in (before["preflight_check.py"], Path(inspect.getfile(CurrentChecker)).read_bytes()):
            cli.write_bytes(source)
            proc = subprocess.run(
                [sys.executable, str(cli), "--step", str(step), "--save", "--no-remediate"],
                cwd=tmp_path, capture_output=True, check=False,
                env=dict(os.environ, PYTHONPATH=str(repo)))
            artifact = json.loads((tmp_path / "preflight_result.json").read_bytes())
            artifact.pop("duration_seconds")
            artifact.pop("timestamp")
            log = re.sub(rb"(?m)^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+ ", b"", proc.stderr)
            results.append((proc.returncode, without_elapsed(proc.stdout.decode()),
                            [without_elapsed(line) for line in log.decode().splitlines()], artifact))
        assert results[0] == results[1]
        assert results[1][0] == (0 if complete or step == 6 else 1)


def test_import_without_survivors_keeps_marker(import_args):
    path = import_args.workspace / workspace.MARKER
    original = path.read_bytes()
    del import_args.survivors
    workspace.cmd_import_checkpoint(import_args)
    assert path.read_bytes() == original
    assert not (import_args.workspace / workspace.SURVIVORS).exists()


def test_import_refusal_preserves_competing_checkpoint_files(import_args, monkeypatch):
    args = import_args
    winner = args.workspace / workspace.IMPORT_DIR
    rename = workspace.os.rename

    def publish_first(source, dest, *args, **kwargs):
        if Path(dest) == winner:
            winner.mkdir()
            (winner / "other-model.cbm").write_bytes(b"another import")
        return rename(source, dest, *args, **kwargs)

    monkeypatch.setattr(workspace.os, "rename", publish_first)
    with pytest.raises(OSError):
        workspace.cmd_import_checkpoint(args)
    assert (winner / "other-model.cbm").read_bytes() == b"another import"
    assert not (args.workspace / workspace.SURVIVORS).exists()


@pytest.mark.parametrize("step,key,value", [
    (1, "train_history", "other.json"),
    (3, "train_history", "train_history.json"),
    (3, "train_history", None),
    (3, "train_history", ""),
    (3, "train_history", False),
    (4, "lottery_data", "other.json"),
    (5, "lottery_data", "daily3.json"),
])
def test_ordinary_call_keeps_one_argument(tmp_path, monkeypatch, step, key, value):
    monkeypatch.chdir(tmp_path)
    manifest = tmp_path / watcher.STEP_MANIFESTS[step]
    manifest.write_text(json.dumps({"default_params": {key: value}}))
    agent = object.__new__(watcher.WatcherAgent)
    agent.config = SimpleNamespace(manifests_dir=str(tmp_path))
    agent._ensure_execution_set = lambda params: None
    agent._run_preflight_check = lambda step: (False, "Primary input missing: synthetic")
    assert agent.run_step(step, {})["blocked_by"] == "preflight_hard_failure"


@pytest.mark.parametrize("column,values,message", [
    ("score", [0.1, 99.0], "frozen bound"),
    ("score", [0.1, np.nan], "non-finite"),
    ("forward_count", [0, -5], "negative count"),
    ("seeds", [3, 3], "unique"),
])
def test_import_rejects_invalid_values(import_args, column, values, message):
    write_survivors(import_args.survivors, **{
        column: np.array(values, dtype=dict(CANONICAL_ARRAY_CONTRACT)[column]),
    })
    with pytest.raises(workspace.Refused, match=message):
        workspace.cmd_import_checkpoint(import_args)
    assert not (import_args.workspace / workspace.SURVIVORS).exists()


@pytest.mark.parametrize("replaced", [None, "survivors", "checkpoint"])
def test_marker_failure_rolls_back_only_owned_files(import_args, monkeypatch, capsys, replaced):
    ws = import_args.workspace
    installed = {"survivors": ws / workspace.SURVIVORS, "checkpoint": ws / workspace.CHECKPOINT}
    write = workspace.write_json_atomic

    def interfere(path, obj, **kwargs):
        if Path(path) == ws / workspace.MARKER:
            if replaced:
                replacement = ws / "competitor"
                replacement.write_bytes(b"other writer")
                os.replace(replacement, installed[replaced])
            raise OSError("marker write failed")
        return write(path, obj, **kwargs)

    monkeypatch.setattr(workspace, "write_json_atomic", interfere)
    with pytest.raises(OSError, match="marker write failed"):
        workspace.cmd_import_checkpoint(import_args)
    diagnostic = capsys.readouterr().err
    for role, path in installed.items():
        if role == replaced:
            assert path.read_bytes() == b"other writer"
            assert f"Import rollback left a changed file: {path}" in diagnostic
        else:
            assert not path.exists()


def test_step1_direct_check_uses_manifest_dataset(tmp_path, monkeypatch):
    config = tmp_path / "nodes.json"
    config.write_text('{"nodes": []}')
    manifests = tmp_path / "agent_manifests"
    manifests.mkdir()
    dataset = tmp_path / "manifest.json"
    dataset.write_text('[{"date":"2020-01-01","session":"midday","draw":"123"}]')
    (manifests / "window_optimizer.json").write_text(
        json.dumps({"required_inputs": [dataset.name]}))
    checker = PreflightChecker(config_file=str(config), repo_root=str(tmp_path))
    monkeypatch.setattr(checker, "check_ramdisk", lambda step: {"populated": True})
    monkeypatch.setattr(watcher, "PreflightChecker", lambda: checker)
    passed, _ = watcher.WatcherAgent._run_preflight_check(
        object(), 1, {"lottery_file": str(tmp_path / "absent.json")})
    assert passed


@pytest.mark.parametrize("fresh", [True, False])
def test_dataset_pointer_is_read_only_when_step_is_due(tmp_path, monkeypatch, fresh):
    from miner import dataset_authority

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(watcher, "REPO_ROOT", str(tmp_path))
    (tmp_path / "daily3_current.json").write_text("broken pointer")
    (tmp_path / watcher.STEP_MANIFESTS[5]).write_text(
        json.dumps({"default_params": {"lottery_data": "daily3.json"}}))
    agent = object.__new__(watcher.WatcherAgent)
    agent.config = SimpleNamespace(manifests_dir=str(tmp_path))
    agent._ensure_execution_set = lambda params: None
    agent._run_preflight_check = lambda *args: (True, "")
    agent._run_step_streaming = lambda *args: pytest.fail("step was dispatched")
    monkeypatch.setattr(watcher, "check_output_freshness", lambda step: (fresh, "synthetic", False))
    dataset_authority.clear_frozen_dataset()
    answer = agent.run_step(5)
    if fresh:
        assert answer["skipped"]
    else:
        assert answer["blocked_by"] == "dataset_authority_p0_5"


@pytest.mark.parametrize("passed", [True, False])
def test_manifest_messages_follow_preflight(tmp_path, monkeypatch, caplog, passed):
    import logging

    monkeypatch.chdir(tmp_path)
    (tmp_path / watcher.STEP_MANIFESTS[3]).write_text(
        json.dumps({"default_params": {"train_history": "named.json"}}))
    agent = object.__new__(watcher.WatcherAgent)
    agent.config = SimpleNamespace(manifests_dir=str(tmp_path))
    agent._ensure_execution_set = lambda params: None

    def preflight(*args):
        watcher.logger.debug("synthetic preflight")
        return passed, "Primary input missing: synthetic"

    agent._run_preflight_check = preflight
    monkeypatch.setattr(watcher, "check_output_freshness", lambda step: (False, "synthetic", True))
    with caplog.at_level(logging.DEBUG, logger=watcher.logger.name):
        agent.run_step(3, {"unused": 1})
    relevant = [msg for msg in caplog.messages if msg.startswith(
        ("synthetic preflight", "Loaded default params", "Skipping param"))]
    expected = ["synthetic preflight"]
    if passed:
        expected.extend(["Loaded default params: ['train_history']",
                         "Skipping param 'unused' - not declared in step 3 manifest"])
    assert relevant == expected


def test_named_directory_is_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checker = PreflightChecker(config_file=str(tmp_path / "no-config.json"))
    for filename in checker.STEP_INPUTS[3]:
        Path(filename).touch()
    Path("directory").mkdir()
    assert checker.check_step_inputs(3, {"train_history": "directory"})["missing"] == ["directory"]


@pytest.mark.parametrize("state,message", [
    ("already-named", "already present"),
    ("missing", "requires the workspace marker"),
    ("ordinary-practice-import", "registered during setup only"),
])
def test_import_respects_existing_marker(import_args, state, message):
    marker_path = import_args.workspace / workspace.MARKER
    marker = workspace.load_marker(import_args.workspace)
    kwargs = {}
    if state == "already-named":
        marker["survivors"] = {"name": workspace.SURVIVORS}
        workspace.write_json_atomic(marker_path, marker)
    elif state == "missing":
        kwargs["practice_setup"] = True
    else:
        marker["practice"] = {}
        workspace.write_json_atomic(marker_path, marker)
    with pytest.raises(workspace.Refused, match=message):
        workspace.cmd_import_checkpoint(import_args, **kwargs)
    assert not (import_args.workspace / workspace.CHECKPOINT).exists()


def test_opened_source_must_match_initial_file(import_args, tmp_path, monkeypatch):
    source = import_args.survivors
    replacement = tmp_path / "replacement.npz"
    write_survivors(replacement)
    open_file = os.open

    def swap_before_open(path, flags, *args, **kwargs):
        if Path(path) == source:
            os.replace(replacement, source)
        return open_file(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap_before_open)
    copy_attempts = []
    monkeypatch.setattr(workspace.shutil, "copyfileobj", lambda *args: copy_attempts.append(True))
    with pytest.raises(workspace.Refused, match="source changed"):
        workspace.cmd_import_checkpoint(import_args)
    assert not copy_attempts


def test_source_change_time_catches_restored_write_time(import_args, monkeypatch):
    copy = workspace.shutil.copyfileobj
    fstat = os.fstat

    def touch_source(src, dest, *args):
        copy(src, dest, *args)
        original_fd = src.fileno()

        def changed_info(fd):
            info = fstat(fd)
            if fd != original_fd:
                return info
            fields = ("st_dev", "st_ino", "st_mode", "st_nlink", "st_size", "st_mtime_ns")
            return SimpleNamespace(**{field: getattr(info, field) for field in fields},
                                   st_ctime_ns=info.st_ctime_ns + 1)

        monkeypatch.setattr(os, "fstat", changed_info)

    monkeypatch.setattr(workspace.shutil, "copyfileobj", touch_source)
    with pytest.raises(workspace.Refused, match="source changed"):
        workspace.cmd_import_checkpoint(import_args)


def test_import_install_does_not_overwrite(import_args, monkeypatch):
    target = import_args.workspace / workspace.SURVIVORS
    stage = workspace.stage_survivors

    def competing_stage(*args):
        record = stage(*args)
        target.write_bytes(b"other import")
        return record

    monkeypatch.setattr(workspace, "stage_survivors", competing_stage)
    with pytest.raises(workspace.Refused, match="already present"):
        workspace.cmd_import_checkpoint(import_args)
    assert target.read_bytes() == b"other import"


def test_import_as_script(import_args, tmp_path):
    import subprocess
    import sys

    cmd = [sys.executable, str(Path(workspace.__file__).resolve()), "import-checkpoint"]
    for key, value in vars(import_args).items():
        cmd.extend([f"--{key}", str(value)])
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (import_args.workspace / workspace.SURVIVORS).is_file()


def test_refuses_source_in_linked_folder(import_args, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(import_args.survivors.parent, target_is_directory=True)
    import_args.survivors = alias / import_args.survivors.name
    with pytest.raises(workspace.Refused, match="linked"):
        workspace.cmd_import_checkpoint(import_args)


def test_step3_true_is_named(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checker = PreflightChecker(config_file=str(tmp_path / "absent.json"))
    for name in checker.STEP_INPUTS[3]:
        Path(name).touch()
    manifest = tmp_path / watcher.STEP_MANIFESTS[3]
    manifest.write_text(json.dumps({"default_params": {"train_history": None}}))
    agent = object.__new__(watcher.WatcherAgent)
    agent.config = SimpleNamespace(manifests_dir=str(tmp_path))
    agent._ensure_execution_set = lambda params: None

    def check(step, params=None):
        missing = checker.check_step_inputs(step, params)["missing"]
        assert missing == ["--train-history requires a filename"]
        return False, f"Primary input missing: {missing[0]}"

    agent._run_preflight_check = check
    assert agent.run_step(3, {"train_history": True})["blocked_by"] == "preflight_hard_failure"


@pytest.mark.parametrize("manifest,warning", [('{"default_params": null}', None), ("{", "Could not load")])
def test_bad_manifest_reaches_ordinary_preflight(tmp_path, monkeypatch, caplog, manifest, warning):
    (tmp_path / watcher.STEP_MANIFESTS[3]).write_text(manifest)
    agent = object.__new__(watcher.WatcherAgent)
    agent.config = SimpleNamespace(manifests_dir=str(tmp_path))
    agent._ensure_execution_set = lambda params: None
    agent._run_preflight_check = lambda step: (False, "Primary input missing: synthetic")
    assert agent.run_step(3)["blocked_by"] == "preflight_hard_failure"
    agent._run_preflight_check = lambda step: (True, "")
    if warning is None:
        with pytest.raises(TypeError, match="NoneType.*not a mapping"):
            agent.run_step(3)
    else:
        # A successful preflight reaches the deferred manifest messages.
        def stop(step):
            raise RuntimeError("synthetic freshness")
        monkeypatch.setattr(watcher, "check_output_freshness", stop)
        with pytest.raises(RuntimeError, match="synthetic freshness"):
            agent.run_step(3)
        assert any(warning in record.message and record.levelname == "WARNING"
                   for record in caplog.records)


@pytest.mark.parametrize("alias", ["daily3.json", "nested/daily3.json"])
def test_step5_alias_keeps_named_survivors(tmp_path, monkeypatch, alias):
    (tmp_path / watcher.STEP_MANIFESTS[5]).write_text(json.dumps({
        "default_params": {"survivors": "survivors_with_scores.json", "lottery_data": None},
    }))
    agent = object.__new__(watcher.WatcherAgent)
    agent.config = SimpleNamespace(manifests_dir=str(tmp_path))
    agent._ensure_execution_set = lambda params: None
    calls = []

    def check(step, params=None):
        calls.append((step, params))
        return False, "Primary input missing: synthetic"

    monkeypatch.setattr(agent, "_run_preflight_check", check)
    assert agent.run_step(5, {"lottery_data": alias, "survivors": "named.json"})[
        "blocked_by"] == "preflight_hard_failure"
    assert calls == [(5, {"lottery_data": None, "survivors": "named.json"})]


@pytest.mark.parametrize("change", ["identity", "bytes", "during_digest"])
def test_rollback_preserves_changed_file(tmp_path, monkeypatch, change):
    installed = tmp_path / "installed"
    installed.write_bytes(b"original")
    identity = installed.stat()
    digest = workspace.sha256_file(installed)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"original")
    if change == "identity":
        replacement.replace(installed)
    elif change == "bytes":
        installed.write_bytes(b"changed")
    else:
        real_digest = workspace.sha256_file

        def replace_after_digest(path):
            result = real_digest(path)
            replacement.replace(installed)
            return result

        monkeypatch.setattr(workspace, "sha256_file", replace_after_digest)
    workspace.remove_owned_file(installed, identity, digest)
    assert installed.read_bytes() == (b"changed" if change == "bytes" else b"original")


def test_rollback_recognizes_checkpoint_after_publish_sync_failure(import_args, monkeypatch):
    checkpoint = import_args.workspace / workspace.CHECKPOINT
    sync = workspace._fsync_dir

    def fail_after_publish(directory):
        if Path(directory) == checkpoint.parent and checkpoint.exists():
            raise OSError("synthetic checkpoint directory sync failure")
        sync(directory)

    monkeypatch.setattr(workspace, "_fsync_dir", fail_after_publish)
    with pytest.raises(OSError, match="synthetic checkpoint directory sync failure"):
        workspace.cmd_import_checkpoint(import_args)
    assert not checkpoint.exists()
    assert not (import_args.workspace / workspace.SURVIVORS).exists()
