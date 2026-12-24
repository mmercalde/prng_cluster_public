"""B97 proofs. All halt paths and command execution are private fixtures."""
import errno
import os
from pathlib import Path
import subprocess
import sys

import pytest

from agents.safety import kill_switch as halt

PRODUCTION_VOLATILE_ROOTS = halt.VOLATILE_ROOTS


@pytest.fixture
def paths(tmp_path, monkeypatch):
    durable = tmp_path / "state" / "halt"
    legacy = tmp_path / "volatile" / "halt"
    durable.parent.mkdir()
    legacy.parent.mkdir()
    monkeypatch.setenv("TFM_WATCHER_HALT_PATH", str(durable))
    monkeypatch.delenv("TFM_WATCHER_HALT_LEGACY", raising=False)
    monkeypatch.setattr(halt, "_alert", halt.logger.error)
    monkeypatch.setattr(halt, "_last_lookup_issue", {})
    monkeypatch.setattr(halt, "_unconfirmed", {})
    monkeypatch.setattr(halt, "VOLATILE_ROOTS", ())
    monkeypatch.setattr(halt, "LEGACY_HALT_PATH", str(legacy), raising=False)
    return durable, legacy


def test_default_reads_flag_in_fresh_process(paths, tmp_path):
    durable, _ = paths
    for name in ("first", "second"):
        (tmp_path / name).mkdir()
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    command = [sys.executable, "-c",
               "from agents.safety import kill_switch as k; import sys; "
                "k.LEGACY_HALT_PATH = sys.argv[1]; k.VOLATILE_ROOTS = (); "]
    writer = command[:-1] + [command[-1] + "k.KillSwitch().create_halt_file('fixture stop')",
                             str(paths[1])]
    reader = command[:-1] + [
        command[-1] + "print(k.KillSwitch()._check_halt_file().message)", str(paths[1])]
    # On BASE, avoid running its default writer against the live path.
    assert halt.KillSwitch().halt_file_path == str(durable)
    subprocess.run(writer, cwd=tmp_path / "first", env=env, check=True)
    assert durable.read_text() == "fixture stop"
    result = subprocess.run(reader, cwd=tmp_path / "second", env=env,
                            capture_output=True, text=True, check=True)
    assert "fixture stop" in result.stdout and str(durable) in result.stdout


def test_legacy_keeps_reason_until_confirmed_clear(paths):
    durable, legacy = paths
    ks = halt.KillSwitch(halt_file_path=str(durable))
    legacy.write_bytes(b"original\r\n")
    assert not ks._check_halt_file().passed
    ks.create_halt_file("later")
    assert durable.read_bytes() == b"original\r\n"
    legacy.unlink()
    assert not ks._check_halt_file().passed
    ks.clear_halt_file()
    ks.clear_halt_file()
    assert ks._check_halt_file().passed


def test_repeated_set_keeps_reason(paths):
    durable, _ = paths
    ks = halt.KillSwitch(halt_file_path=str(durable))
    ks.create_halt_file("first")
    ks.create_halt_file("second")
    assert durable.read_text() == "first"


@pytest.mark.parametrize("kind", ["missing_parent", "directory", "broken_link", "denied_lookup"])
def test_lookup_failure_blocks(paths, monkeypatch, kind):
    durable, _ = paths
    ks = halt.KillSwitch(halt_file_path=str(durable))
    assert ks._check_halt_file().passed
    if kind == "missing_parent":
        durable.parent.rmdir()
    elif kind == "directory":
        durable.mkdir()
    elif kind == "broken_link":
        durable.symlink_to("missing")
    else:
        real = os.lstat

        def lstat(path, *args, **kwargs):
            if os.fspath(path) == str(durable):
                raise PermissionError(errno.EACCES, "fixture lookup denied")
            return real(path, *args, **kwargs)

        monkeypatch.setattr(os, "lstat", lstat)
    result = ks._check_halt_file()
    assert not result.passed and str(durable) in result.message


def test_killed_reason_writer_leaves_flag(paths):
    durable, legacy = paths
    child = subprocess.run(
        [sys.executable, "-c",
         "import os, sys; from agents.safety import kill_switch as k; "
         "k.LEGACY_HALT_PATH = sys.argv[1]; k.VOLATILE_ROOTS = (); "
         "k.os.fsync = lambda fd: os._exit(71); "
         "k.KillSwitch().create_halt_file('fixture stop')", str(legacy)],
        timeout=10,
    )
    assert child.returncode == 71
    assert durable.is_file() and halt.probe_halt().blocked
    assert list(durable.parent.iterdir()) == [durable]


@pytest.mark.parametrize("sync", ["file", "directory"])
def test_sync_error_is_reported(paths, monkeypatch, sync):
    import stat

    durable, _ = paths
    ks = halt.KillSwitch(halt_file_path=str(durable))
    real = os.fsync

    def fsync(fd):
        kind = "directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
        if kind == sync:
            raise OSError(errno.EIO, "fixture sync failure")
        return real(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    with pytest.raises(OSError, match="fixture sync failure"):
        ks.create_halt_file("stop")
    assert durable.is_file() and halt.probe_halt().blocked


def test_failed_second_clear_keeps_durable_stop(paths, monkeypatch):
    durable, legacy = paths
    ks = halt.KillSwitch(halt_file_path=str(durable))
    durable.write_text("durable")
    legacy.write_text("old")
    real = os.unlink

    def unlink(path, *args, **kwargs):
        if os.fspath(path) == str(durable):
            raise PermissionError(errno.EACCES, "fixture clear denied")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    with pytest.raises(PermissionError, match="fixture clear denied"):
        ks.clear_halt_file()
    assert not legacy.exists()
    assert durable.read_text() == "durable"


def test_launcher_checks_before_any_launch():
    script = (Path(__file__).resolve().parents[1] / "gate12_launch.sh").read_text()
    assert "--clear-halt" not in script
    probe = script.index("from agents.safety.kill_switch import")
    for launch in ("mkdir -p logs", "launch_fleet_manual.sh", "gate12_concurrency_sampler.py",
                   "agents/watcher_agent.py --run-pipeline"):
        assert probe < script.index(launch, script.index("set -u"))


@pytest.mark.parametrize("writer", ["manual", "escalation", "b109"])
def test_writer_round_trip(writer, paths, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from agents import watcher_agent as wa

    durable, legacy = paths
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.kill_switch = halt.KillSwitch(halt_file_path=str(durable))
    agent.retry_counts = {}
    agent._lb_writer = True
    log = []
    alerts = []
    agent._log_decision = log.append
    agent._notify_escalation = lambda *args: None
    monkeypatch.setattr(wa, "notify_telegram", alerts.append)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--halt", "manual fixture"])
    assert agent.kill_switch.halt_file_path == str(durable)
    if writer == "manual":
        # BASE did not resolve CLI halt through WatcherConfig. Guard its default writer.
        assert wa.WatcherConfig().halt_file == str(durable)
        wa.main()
    elif writer == "escalation":
        decision = SimpleNamespace(reasoning="escalation fixture", warnings=[])
        assert not agent._handle_escalate(3, decision, SimpleNamespace(results={}))
        assert log[0]["action"] == "halt_written" and len(alerts) == 1
    else:
        agent._loopback_log_unwritable(3, OSError(errno.ENOSPC, "b109 fixture"))
        assert len(alerts) == 1 and "durable halt confirmed" in alerts[0]
    reason = durable.read_text()
    assert f"{writer} fixture" in reason
    legacy.parent.rmdir()
    legacy.parent.mkdir()
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; from agents.safety import kill_switch as k; "
          "k.LEGACY_HALT_PATH = sys.argv[1]; k.VOLATILE_ROOTS = (); "
         "halt=k.probe_halt(); print(halt.message); raise SystemExit(int(halt.blocked))",
         str(legacy)],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert result.returncode == 1 and reason in result.stdout


def test_failed_escalation_still_alerts_without_settlement(paths, monkeypatch):
    from types import SimpleNamespace

    from agents import watcher_agent as wa

    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.kill_switch = halt.KillSwitch(halt_file_path=str(paths[0]))
    agent.retry_counts = {}
    agent._lb_writer = True
    log = []
    alerts = []
    agent._log_decision = log.append
    agent._notify_escalation = lambda *args: None
    monkeypatch.setattr(wa, "notify_telegram", alerts.append)

    def fail(*args, **kwargs):
        raise OSError(errno.EIO, "fixture write failed")

    monkeypatch.setattr(os, "fsync", fail)
    decision = SimpleNamespace(reasoning="fixture", warnings=[])
    assert not agent._handle_escalate(3, decision, SimpleNamespace(results={}))
    assert log[0]["action"] == "halt_write_failed"
    assert len(alerts) == 1 and "restart hold" in alerts[0]


def test_clear_is_standalone_and_failure_never_constructs_watcher(paths, monkeypatch):
    from agents import watcher_agent as wa

    durable, _ = paths
    durable.write_text("fixture stop")
    assert wa.WatcherConfig().halt_file == str(durable)
    monkeypatch.setattr(wa, "WatcherAgent", lambda *args: pytest.fail("constructed WATCHER"))
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--clear-halt", "--status"])
    with pytest.raises(SystemExit) as failure:
        wa.main()
    assert failure.value.code == 2 and durable.read_text() == "fixture stop"

    real = os.unlink

    def unlink(path, *args, **kwargs):
        if os.fspath(path) == str(durable):
            raise PermissionError(errno.EACCES, "fixture clear denied")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--clear-halt"])
    with pytest.raises(SystemExit) as failure:
        wa.main()
    assert failure.value.code == 1 and durable.read_text() == "fixture stop"


@pytest.mark.parametrize("trigger", ["flag", "missing_parent"])
def test_reader_matrix_on_flag_added_after_first_check(paths, monkeypatch, tmp_path, trigger):
    from types import SimpleNamespace

    from agents import walk_forward_gate_io as gate, watcher_agent as wa, watcher_dispatch as wd
    from agents.watcher_loop import LoopRunner
    from chapter_13_orchestrator import Chapter13Orchestrator

    durable, _ = paths
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gate, "AGENT_HALT_PATH", str(durable))
    monkeypatch.setattr(gate, "_dangling_sets", lambda paths: [])
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.kill_switch = halt.KillSwitch(halt_file_path=str(durable))
    agent.config = SimpleNamespace(halt_file=str(durable))
    agent._pipeline_running = True
    loop = LoopRunner.__new__(LoopRunner)
    loop.watcher = agent
    loop.out = lambda text: None
    ch13 = Chapter13Orchestrator.__new__(Chapter13Orchestrator)
    ch13.policies = {"test_mode": True}
    gate_paths = SimpleNamespace(stop=tmp_path / "gate-stop")
    monkeypatch.setattr(halt.KillSwitch, "_check_disk", lambda self: halt.SafetyCheck(name="disk", passed=True))
    monkeypatch.setattr(halt.KillSwitch, "_check_memory", lambda self: halt.SafetyCheck(name="memory", passed=True))

    assert not wd._halt_requested(agent)
    assert not loop._halted()
    assert gate.stop_present(gate_paths) is None
    if trigger == "flag":
        durable.write_text("matrix reason")
    else:
        durable.parent.rmdir()
    default = halt.KillSwitch()
    assert default.halt_file_path == str(durable)
    assert not default._check_halt_file().passed
    assert not agent._safety_ok()
    expected = "stopped by the halt file" if trigger == "flag" else wa.LOOPBACK_SAFETY_STOP
    monkeypatch.setattr(wa, "check_safety", lambda: True)
    assert agent._loopback_stop() == expected
    assert wd._halt_requested(agent) == str(durable)
    assert loop._halted()
    assert not ch13._check_safety()
    assert gate.stop_present(gate_paths)["source"] == "agent_halt"


def test_unreadable_reason_alerts_on_changes(paths, monkeypatch):
    durable, _ = paths
    durable.write_text("stop")
    alerts = []
    monkeypatch.setattr(halt, "_alert", alerts.append, raising=False)
    real = os.open
    detail = "first failure"

    def open_file(path, *args, **kwargs):
        if os.fspath(path) == str(durable):
            raise PermissionError(errno.EACCES, detail)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_file)
    ks = halt.KillSwitch(halt_file_path=str(durable))
    for _ in range(2):
        assert "first failure" in ks._check_halt_file().message
    detail = "second failure"
    result = ks._check_halt_file()
    assert not result.passed and "second failure" in result.message
    assert len(alerts) == 2


def test_gate12_barrier_refuses_before_stub_launch(paths, tmp_path):
    repo = Path(__file__).resolve().parents[1]
    script = (repo / "gate12_launch.sh").read_text()
    assert "check_watcher_halt || exit 1" in script
    block = script[script.index("check_watcher_halt()"):script.index("STAMP=")]
    env = dict(os.environ, PYTHONPATH=str(repo), TFM_WATCHER_HALT_LEGACY="off")
    driver = ("import sys; from agents.safety import kill_switch as k; "
              "k.LEGACY_HALT_PATH = sys.argv[1]; k.VOLATILE_ROOTS = (); exec(sys.stdin.read())")
    env.update(TEST_PYTHON=sys.executable, TEST_DRIVER=driver, TEST_LEGACY=str(paths[1]))
    shim = 'python3() { "$TEST_PYTHON" -c "$TEST_DRIVER" "$TEST_LEGACY"; };\n'
    command = ["bash", "-c", shim + block + "\nprintf 'launch-stub\n'"]
    result = subprocess.run(command, cwd=tmp_path, env=env, text=True, capture_output=True, timeout=10)
    assert result.returncode == 0 and "launch-stub" in result.stdout
    paths[0].write_text("fixture stop")
    result = subprocess.run(command, cwd=tmp_path, env=env, text=True, capture_output=True, timeout=10)
    assert result.returncode == 1 and "fixture stop" in result.stderr
    assert "launch-stub" not in result.stdout
    paths[0].unlink()
    paths[0].parent.rmdir()
    result = subprocess.run(command, cwd=tmp_path, env=env, text=True, capture_output=True, timeout=10)
    assert result.returncode == 1 and "lookup failed" in result.stderr
    assert "launch-stub" not in result.stdout


def test_watcher_admission_and_status_use_private_writer_path(paths, monkeypatch, capsys):
    from types import SimpleNamespace

    from agents import watcher_agent as wa

    durable, _ = paths
    private = durable.with_name("private")
    private.write_text("configured writer reason")
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent.config = wa.WatcherConfig(halt_file=str(private), poll_interval_seconds=0)
    agent.kill_switch = halt.KillSwitch(halt_file_path=str(private))
    agent.run_step = lambda *args, **kwargs: pytest.fail("started a step under halt")
    monkeypatch.setattr(wa, "_why_run_start", lambda *args: None)
    monkeypatch.setattr(halt.KillSwitch, "_check_disk", lambda self: halt.SafetyCheck(name="disk", passed=True))
    monkeypatch.setattr(halt.KillSwitch, "_check_memory", lambda self: halt.SafetyCheck(name="memory", passed=True))

    # Avoid BASE's default probe, which would inspect the live legacy path.
    assert wa.WatcherConfig().halt_file == str(durable)
    assert agent.run_pipeline(3, 3)["safety_start_blocked"]
    assert "configured writer reason" in capsys.readouterr().out

    daemon_states = []
    agent._write_pid = lambda: True
    agent._setup_signal_handlers = lambda: None
    agent._load_daemon_state = dict
    agent._remove_pid = lambda: None

    def save():
        daemon_states.append(agent._daemon_state)
        if agent._daemon_state == "HALTED":
            agent.running = False

    agent._save_daemon_state = save
    agent._scan_watcher_requests = lambda: pytest.fail("scanned for work under halt")
    agent.config.results_dir = str(private.parent / "no-results")
    monkeypatch.setattr(wa, "notify_telegram", lambda message: None)
    agent.run_daemon()
    assert daemon_states == ["WAITING", "HALTED", "STOPPED"]

    agent.history = SimpleNamespace(runs=[], get_success_rate=lambda: 0.0)
    agent.llm_router = None

    def watcher(config):
        return agent

    watcher._read_pid = lambda path: None
    monkeypatch.setattr(wa, "WatcherAgent", watcher)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", "--status"])
    wa.main()
    status = capsys.readouterr().out
    assert "Safety: HALTED" in status and str(private) in status and "configured writer reason" in status

    agent.kill_switch.clear_halt_file()
    assert agent._safety_ok() and not private.exists() and not durable.exists()


def test_cutover_surprise_legacy_blocks_and_is_reported(paths, monkeypatch, caplog):
    durable, legacy = paths
    monkeypatch.setenv("TFM_WATCHER_HALT_LEGACY", "off")
    legacy.write_text("surprise stop")
    status = halt.probe_halt()
    assert status.blocked and status.path == str(legacy)
    assert "after cutover" in status.message and "after cutover" in caplog.text
    assert not durable.exists()


def test_unset_setting_keeps_main_flag_and_message(paths, monkeypatch):
    _, legacy = paths
    monkeypatch.delenv("TFM_WATCHER_HALT_PATH")
    assert halt.KillSwitch().halt_file_path == str(legacy)
    assert halt.KillSwitch()._check_halt_file().message == "No halt file present"
    legacy.write_text("legacy reason")
    result = halt.KillSwitch()._check_halt_file()
    assert not result.passed and result.message == "legacy reason"
    assert halt.probe_halt().blocked


def test_last_clear_sync_failure_restores_flag(paths, monkeypatch):
    durable, _ = paths
    switch = halt.KillSwitch()
    switch.create_halt_file("keep this reason")
    sync_parent = halt._sync_parent

    def fail_after_unlink(path):
        if path == str(durable) and not durable.exists():
            raise OSError(errno.EIO, "fixture clear sync failure")
        sync_parent(path)

    monkeypatch.setattr(halt, "_sync_parent", fail_after_unlink)
    with pytest.raises(OSError, match="fixture clear sync failure"):
        switch.clear_halt_file()
    assert durable.read_text() == "keep this reason"


def test_legacy_writer_and_noarg_clear_are_isolated(paths):
    durable, legacy = paths
    durable.write_text("persistent stop")
    halt.KillSwitch(halt_file_path=str(legacy)).create_halt_file("old writer")
    assert legacy.read_text() == "old writer"
    halt.clear_halt()
    assert not legacy.exists() and durable.read_text() == "persistent stop"


def test_failed_set_latches_even_after_folder_is_repaired(paths, monkeypatch, caplog):
    durable, _ = paths
    monkeypatch.setattr(halt, "_unconfirmed", {})
    durable.parent.rmdir()
    with pytest.raises(OSError):
        halt.KillSwitch().create_halt_file("fixture stop")
    durable.parent.mkdir()
    assert halt.probe_halt().blocked
    assert "restart" in halt.probe_halt().message.lower()
    assert "Halt set could not be confirmed" in caplog.text


@pytest.mark.parametrize("path", ["relative", ""])
def test_invalid_setting_refuses(paths, monkeypatch, path):
    monkeypatch.setenv("TFM_WATCHER_HALT_PATH", path)
    assert "absolute" in halt.probe_halt().message


def test_configured_volatile_path_refuses(paths, monkeypatch):
    monkeypatch.setattr(halt, "VOLATILE_ROOTS", (str(paths[0].parent),))
    assert "persistent" in halt.probe_halt().message


@pytest.mark.parametrize("name", [
    "sweep_test.sh", "sweep_run1.sh", "sweep_preprod.sh", "s145r1_smoke_tests.sh",
])
def test_hand_run_clear_line_leaves_durable_halt(name, paths):
    repo = Path(__file__).resolve().parents[1]
    durable, legacy = paths
    durable.write_text("operator stop")
    legacy.write_text("legacy stop")
    line = next(line.strip() for line in (repo / name).read_text().splitlines()
                if line.strip().startswith("PYTHONPATH=")
                and ("--clear-halt" in line or "clear_halt()" in line))
    # Execute just the script's clear line, mapping the historical flag to our
    # fixture before entering either the script or the convenience helper.
    driver = (
        "import runpy, sys; from agents.safety import kill_switch as k; "
        "k.LEGACY_HALT_PATH = sys.argv.pop(1); k.VOLATILE_ROOTS = (); "
        "target = sys.argv.pop(1); sys.argv[0] = target; "
        "exec(sys.argv[1]) if target == '-c' else "
        "runpy.run_path(target, run_name='__main__')"
    )
    result = subprocess.run(
        ["bash", "-c", 'python3() { "$TEST_PYTHON" -c "$TEST_DRIVER" "$TEST_LEGACY" "$@"; };\n' + line],
        cwd=repo, env=dict(os.environ, TEST_PYTHON=sys.executable,
                           TEST_DRIVER=driver, TEST_LEGACY=str(legacy)),
        timeout=15, capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert durable.read_text() == "operator stop"
    assert not legacy.exists()
    if name != "s145r1_smoke_tests.sh":
        assert "durable halt still stands" in result.stdout


def test_overlapping_writer_keeps_the_winners_reason(paths, monkeypatch):
    durable, _ = paths
    real_open = os.open

    def open_flag(path, flags, *args):
        if path == str(durable) and flags & os.O_EXCL:
            durable.write_text("earlier reason")
        return real_open(path, flags, *args)

    monkeypatch.setattr(os, "open", open_flag)
    halt.KillSwitch().create_halt_file("overlapping reason")
    assert durable.read_text() == "earlier reason"


def test_clear_reports_flag_that_reappears(paths, monkeypatch):
    durable, _ = paths
    switch = halt.KillSwitch()
    switch.create_halt_file("initial reason")
    sync_parent = halt._sync_parent

    def sync_and_set_again(path):
        sync_parent(path)
        if path == str(durable) and not durable.exists():
            durable.write_text("new reason")

    monkeypatch.setattr(halt, "_sync_parent", sync_and_set_again)
    with pytest.raises(OSError, match="reappeared"):
        switch.clear_halt_file()
    assert durable.read_text() == "new reason"


def test_legacy_flag_refused_as_configured_path(paths, monkeypatch):
    _, legacy = paths
    monkeypatch.setenv("TFM_WATCHER_HALT_PATH", str(legacy))
    assert "persistent" in halt.probe_halt().message
    with pytest.raises(ValueError, match="persistent"):
        halt.KillSwitch().create_halt_file("fixture")
    assert not legacy.exists()


@pytest.mark.parametrize("failure", ["size_limit", "full_disk"])
def test_reason_write_failure_leaves_fresh_process_halted(paths, failure, tmp_path):
    durable, legacy = paths
    setup = (
        "signal.signal(signal.SIGXFSZ, signal.SIG_IGN); "
        "resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0));"
        if failure == "size_limit" else
        "\nfrom contextlib import contextmanager\n"
        "from unittest.mock import Mock\n"
        "real_fdopen = k.os.fdopen\n"
        "@contextmanager\n"
        "def fdopen(*args, **kwargs):\n"
        "    with real_fdopen(*args, **kwargs):\n"
        "        writer = Mock()\n"
        "        writer.write.side_effect = OSError(errno.ENOSPC, 'fixture disk full')\n"
        "        yield writer\n"
        "k.os.fdopen = fdopen\n"
    )
    common = (
        "import errno, signal, resource, sys; from agents.safety import kill_switch as k; "
        "k.LEGACY_HALT_PATH = sys.argv[1]; k.VOLATILE_ROOTS = (); k._alert = k.logger.error; "
    )
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    child = subprocess.run(
        [sys.executable, "-c", common + setup + "k.KillSwitch().create_halt_file('reason')",
         str(legacy)],
        env=env, cwd=tmp_path, timeout=10, capture_output=True, text=True,
    )
    assert child.returncode == 1 and durable.is_file()
    status = subprocess.run(
        [sys.executable, "-c", common + "raise SystemExit(42 if k.probe_halt().blocked else 0)",
         str(legacy)],
        env=env, cwd=tmp_path, timeout=10,
    )
    assert status.returncode == 42


def test_gate_falls_back_to_legacy_flag_when_unset(paths, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agents import walk_forward_gate_io as gate

    _, legacy = paths
    monkeypatch.delenv("TFM_WATCHER_HALT_PATH")
    monkeypatch.setattr(gate, "AGENT_HALT_PATH", str(legacy))
    monkeypatch.setattr(gate, "_dangling_sets", lambda paths: [])
    gate_paths = SimpleNamespace(stop=tmp_path / "gate-stop")
    assert gate.stop_present(gate_paths) is None
    legacy.write_text("legacy stop")
    assert gate.stop_present(gate_paths) == {"source": "agent_halt", "path": str(legacy)}
    monkeypatch.setenv("TFM_WATCHER_HALT_PATH", "")
    monkeypatch.setattr(gate, "AGENT_HALT_PATH", "/tmp/agent_halt")
    assert gate.stop_present(gate_paths)["source"] == "agent_halt"


@pytest.mark.parametrize("args,final_reason", [
    (["--clear-halt", "--status"], None),
    (["--clear-halt"], None),
    (["--clear-halt", "--halt", "new reason"], "new reason"),
    (["--halt", "", "--status"], "old reason"),
])
def test_unset_cli_preserves_main_flow(paths, monkeypatch, capsys, args, final_reason):
    from types import SimpleNamespace
    from agents import watcher_agent as wa

    _, legacy = paths
    legacy.write_text("old reason")
    monkeypatch.delenv(halt.HALT_PATH_SETTING)
    constructed = []

    def watcher(config):
        constructed.append(config)
        return SimpleNamespace(
            llm_router=None, _safety_ok=lambda: not legacy.exists(),
            history=SimpleNamespace(runs=[], get_success_rate=lambda: 0.0),
        )

    watcher._read_pid = lambda path: None
    monkeypatch.setattr(wa, "WatcherAgent", watcher)
    monkeypatch.setattr(sys, "argv", ["watcher_agent.py", *args])
    wa.main()
    output = capsys.readouterr().out
    assert bool(constructed) == ("new reason" not in args)
    if "--status" in args:
        assert "Watcher Agent Status" in output
    if final_reason is None:
        assert not legacy.exists()
    else:
        assert legacy.read_text() == final_reason
    if "new reason" in args:
        assert "reboot" in output


def test_noarg_set_and_legacy_only_clear_messages(paths, capsys):
    durable, legacy = paths
    halt.create_halt("operator reason")
    assert durable.read_text() == "operator reason" and not legacy.exists()
    assert "Durable halt confirmed" in capsys.readouterr().out
    legacy.write_text("old stop")
    halt.clear_halt()
    assert not legacy.exists() and durable.read_text() == "operator reason"
    output = capsys.readouterr().out
    assert "durable halt still stands" in output
    assert "python3 -m agents.watcher_agent --clear-halt" in output


@pytest.mark.parametrize("standing", [False, True])
def test_clear_during_final_set_sync_cannot_be_confirmed(paths, monkeypatch, standing):
    durable, _ = paths
    sync_parent = halt._sync_parent
    switch = halt.KillSwitch()
    for _ in range(150):
        if standing:
            durable.write_text("standing stop")

        def clear_during_set(path):
            monkeypatch.setattr(halt, "_sync_parent", sync_parent)
            switch.clear_halt_file()
            sync_parent(path)

        monkeypatch.setattr(halt, "_sync_parent", clear_during_set)
        with pytest.raises(OSError, match="disappeared"):
            switch.create_halt_file("new stop")
        assert not durable.exists()
        halt._unconfirmed.clear()


@pytest.mark.parametrize("read_only", [False, True])
def test_failed_clear_preserves_reason_or_reports_read_only(paths, monkeypatch, caplog, read_only):
    durable, _ = paths
    durable.write_text("operator reason")
    real_open = os.open

    def fail_sync(fd):
        raise OSError(errno.EIO, "fixture sync failure")

    def open_file(path, flags, *args, **kwargs):
        if read_only and path == str(durable) and flags & os.O_CREAT:
            raise OSError(errno.EROFS, "fixture read-only filesystem")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "fsync", fail_sync)
    monkeypatch.setattr(os, "open", open_file)
    with pytest.raises(OSError, match="read-only" if read_only else "fixture sync failure"):
        halt.KillSwitch().clear_halt_file()
    if read_only:
        assert "read-only" in caplog.text
    else:
        assert durable.read_text() == "operator reason"


@pytest.mark.parametrize("sync", ["file", "directory"])
def test_repeated_set_requires_both_syncs(paths, monkeypatch, sync):
    import stat

    durable, _ = paths
    durable.write_text("standing reason")
    real_fsync = os.fsync

    def fsync(fd):
        kind = "directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
        if kind == sync:
            raise OSError(errno.EIO, "fixture repeated-set sync failure")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    with pytest.raises(OSError, match="repeated-set sync failure"):
        halt.KillSwitch().create_halt_file("later reason")
    assert durable.read_text() == "standing reason"


def test_clear_validates_both_paths_before_unlink(paths):
    durable, legacy = paths
    durable.mkdir()
    legacy.write_text("old reason")
    with pytest.raises(OSError, match="unexpected halt file type"):
        halt.KillSwitch().clear_halt_file()
    assert legacy.read_text() == "old reason"


def test_noarg_clear_rejects_legacy_alias(paths, monkeypatch):
    durable, legacy = paths
    legacy.write_text("old reason")
    durable.symlink_to(legacy)
    with pytest.raises(ValueError, match="aliases the legacy halt"):
        halt.clear_halt()
    assert legacy.read_text() == "old reason"


@pytest.mark.parametrize("root", ["/tmp", "/run", "/dev/shm"])
def test_each_volatile_root_is_refused(paths, monkeypatch, root):
    # Classify a synthetic resolution without referring to any live flag.
    monkeypatch.setattr(halt, "VOLATILE_ROOTS", PRODUCTION_VOLATILE_ROOTS)
    monkeypatch.setattr(os.path, "realpath", lambda path: root + "/fixture/halt")
    assert "persistent" in halt.probe_halt().message


def test_configured_parent_link_to_volatile_folder_is_refused(paths, monkeypatch, tmp_path):
    _, legacy = paths
    link = tmp_path / "state-link"
    link.symlink_to(legacy.parent, target_is_directory=True)
    monkeypatch.setenv(halt.HALT_PATH_SETTING, str(link / "another-flag"))
    monkeypatch.setattr(halt, "VOLATILE_ROOTS", (str(legacy.parent),))
    assert "persistent" in halt.probe_halt().message


def test_unset_watcher_start_shows_reason(paths, monkeypatch, capsys):
    from agents import watcher_agent as wa

    _, legacy = paths
    legacy.write_text("private operator reason")
    monkeypatch.delenv(halt.HALT_PATH_SETTING)
    agent = wa.WatcherAgent.__new__(wa.WatcherAgent)
    agent._safety_ok = lambda: False
    monkeypatch.setattr(wa, "_why_run_start", lambda *args: None)
    agent.run_step = lambda *args: pytest.fail("started under halt")
    assert agent.run_pipeline(3, 3)["safety_start_blocked"]
    assert "private operator reason" in capsys.readouterr().out


def test_unset_chapter13_refuses_legacy_flag(paths, monkeypatch, tmp_path):
    import chapter_13_orchestrator as ch13

    _, legacy = paths
    monkeypatch.delenv(halt.HALT_PATH_SETTING)
    monkeypatch.setattr(ch13, "HALT_FLAG", str(legacy))
    monkeypatch.setattr(ch13, "CHAPTER_13_HALT", str(tmp_path / "chapter-halt"))
    orchestrator = ch13.Chapter13Orchestrator.__new__(ch13.Chapter13Orchestrator)
    orchestrator.policies = {"test_mode": True}
    assert orchestrator._check_safety()
    legacy.write_text("old reason")
    assert not orchestrator._check_safety()
