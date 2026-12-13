#!/usr/bin/env python3
"""tests/test_s295a_lock_and_trap.py -- s295a: one Step 3 at a time per run folder, and the EXIT trap.

Fix round after attack s293a (A1 to A4) on the one-dataset package (s287a). Stand-ins for ssh, scp, the
coordinator and the workers come from the guard suite (tests/test_step3_history_guard.py). Synthetic
draws only; no GPU, no rig, nothing written to /dev/shm. Nothing here measures hit rate.

    python3 -B -m pytest -q tests/test_s295a_lock_and_trap.py --basetemp logs/s295a/bt_own
"""
import fcntl
import json
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO))
import test_step3_history_guard as G          # noqa: E402

MERGED = G.MERGED
LOCK = ".step3_run.lock.json"
EARLIER = '[{"seed": 1, "EARLIER": 1}]'


def test_lock_refuses_a_second_start_without_waiting_or_touching_anything(tmp_path):
    """A Step 3 already holds the run folder's lock (held here by the test process): a second start is
    refused at once, exit 1, with one "What to do:" sentence inside WATCHER's 600 characters; nothing is
    removed, copied, generated or sent, and the running start's survivors_with_scores.json stays. Once
    the lock is free, the same start runs and merges (exit 0)."""
    run = G.tree(tmp_path, G.live())
    (run / MERGED).write_text(EARLIER)
    held = open(run / LOCK, "a")
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    release = threading.Timer(5.0, held.close)       # a start that waited would run once this fires
    release.start()
    try:
        p = G.go(run)
    finally:
        release.cancel()
        held.close()
    assert p.returncode == 1, p.stdout[-1500:]
    line, = [x for x in (p.stdout + p.stderr).splitlines() if x.startswith("ERROR: Step 3 refused")]
    assert "another Step 3 is running in this run folder" in line
    from agents.watcher_agent import step_reason_lines
    cut, = step_reason_lines(line)
    assert cut.count(" What to do: ") == 1 and "start Step 3 again" in cut, cut
    assert (run / MERGED).read_text() == EARLIER, "a refused second start removed the running start's file"
    assert G.calls(run) == "" and not any((run / n).exists() for n in (
        "_ramdisk", "scoring_jobs.json", "DISPATCHED", "scoring_chunks", "full_scoring_results")), \
        "the refused start copied, generated or sent something"
    q = G.go(run)                                   # lock released: runs
    assert q.returncode == 0 and "VALIDATION PASSED" in q.stdout, q.stdout[-1500:]
    assert EARLIER not in (run / MERGED).read_text()


def test_trap_removes_the_result_when_the_run_is_killed(tmp_path):
    """The run is killed (SIGTERM) while the jobs run: the earlier survivors_with_scores.json is removed
    and the shell still dies by SIGTERM (exit status unchanged: -15, not a number of its own)."""
    run = G.tree(tmp_path, G.live())
    (run / MERGED).write_text(EARLIER)
    G.before(run, "scripts_coordinator.py",
             "import os, signal\n"
             "pid = os.getppid()\n"
             "while pid > 1 and b'run_step3_full_scoring.sh' not in open(f'/proc/{pid}/cmdline', 'rb').read():\n"
             "    pid = int(open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()[1])\n"
             "os.kill(pid, signal.SIGTERM)\n")
    p = G.go(run)
    assert p.returncode == -15, f"rc {p.returncode}\n{p.stdout[-1500:]}"
    assert (run / "DISPATCHED").exists(), "the jobs did not run before the kill was handled"
    assert not (run / MERGED).exists(), "killed run kept the earlier aggregate"


def test_dry_run_keeps_the_file_when_it_stops(tmp_path):
    """A dry run writes nothing, so it keeps an earlier survivors_with_scores.json whether it ends with
    exit 0 or stops before its end (here the preload: a source file missing)."""
    for case in ("ends", "stops"):
        (tmp_path / case).mkdir()
        run = G.tree(tmp_path / case, G.live())
        (run / MERGED).write_text(EARLIER)
        if case == "stops":
            (run / G.CFG_NAME).unlink()
        p = G.go(run, G.DEFAULTS[0], G.DEFAULTS[1], "--dry-run")
        assert (p.returncode == 0) == (case == "ends"), f"{case}: rc {p.returncode}\n{p.stdout[-1500:]}"
        assert not (run / "DISPATCHED").exists()
        assert (run / MERGED).read_text() == EARLIER, f"{case}: a dry run removed the earlier file"
