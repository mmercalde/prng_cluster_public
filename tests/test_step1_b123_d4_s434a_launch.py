"""[B123 d4, row B166; s434a refit] The owner's point 2 test (owner 2026-12-19 2:24 PM, verbatim):
"a child process started the way Step 1 actually starts its workers (the real launch call, not a
bare fork) does not hold the checkpoint lock after the parent is killed."

One case per real child-process launch on the Step 1 path (inventory with file:line in
READY_s434a.md, "Point 2"). Each case, each run:

1. the parent (tests/b123_d4_s434a_launch_helper.py) takes the lock through the production
   wrapper (WOIF `_take_checkpoint_folder_lock`) and starts the child with that site's call;
2. the child is alive, holds no fd of `checkpoint.lock`, and has not called the lock module
   beyond what the real worker code does;
3. a third process is BUSY while the parent lives (the lock was really held);
4. the parent is SIGKILLed;
5. a third process must TAKE the folder at once, while the child is still alive.

Runs per case: S434A_LAUNCH_RUNS (default 3; the READY's evidence is 20 per case).
CPU only, synthetic data, every process started is killed by pid or by the parent's own process
group (all are this test's descendants). Nothing here measures hit rate.
"""
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "tests" / "b123_d4_s434a_launch_helper.py"
sys.path.insert(0, str(ROOT))
L = pytest.importorskip("utils.checkpoint_folder_lock")
sys.path.insert(0, str(ROOT / "tests"))
import b123_d4_s434a_launch_helper as H  # noqa: E402

RUNS = int(os.environ.get("S434A_LAUNCH_RUNS", "3"))
PY = sys.executable

TAKE = textwrap.dedent(f"""
    import sys; sys.path.insert(0, {str(ROOT)!r})
    from utils import checkpoint_folder_lock as L
    try:
        L.take_checkpoint_folder_lock(sys.argv[1], run_id='third', role='probe')
        print('TAKEN')
    except L.CheckpointFolderLockError as e:
        print(type(e).__name__ + ': ' + str(e))
""")

SH_SLEEPER = '#!/bin/sh\necho child > "$S434A_PIDDIR/$$"\nexec sleep 300\n'
PY_SLEEPER = ('import os, time\n'
              'open(os.path.join(os.environ["S434A_PIDDIR"], str(os.getpid())), "w").write("child")\n'
              'time.sleep(300)\n')


def _third(d):
    return subprocess.run([PY, "-c", TAKE, str(d)], capture_output=True, text=True,
                          timeout=60).stdout.strip()


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:                                  # a zombie is not alive
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _holds_lock_fd(pid, lock):
    try:
        names = os.listdir(f"/proc/{pid}/fd")
    except OSError:
        return False
    for n in names:
        try:
            if os.readlink(f"/proc/{pid}/fd/{n}") == lock:
                return True
        except OSError:
            pass
    return False


def _setup(tmp_path):
    work = tmp_path / "work"
    (work / "pids").mkdir(parents=True)
    fb = work / "fakebin"
    fb.mkdir()
    for name in ("ssh", "git", "tmux", "pgrep", "lsof", "fuser", "worker"):
        p = fb / name
        p.write_text(SH_SLEEPER)
        p.chmod(0o755)
    (fb / "sleeper.py").write_text(PY_SLEEPER)
    (fb / "convert_survivors_to_binary.py").write_text(PY_SLEEPER)
    folder = tmp_path / ".s172_checkpoint" / ("step1_" + "c" * 32)
    env = dict(os.environ, S434A_PIDDIR=str(work / "pids"),
               PATH=str(fb) + os.pathsep + os.environ.get("PATH", ""),
               PRNG_CHECKPOINT_ROOT=str(tmp_path / ".s172_checkpoint"))
    return work, folder, env


def _child_pids(work, parent_pid=None):
    """The children that marked themselves; for the real `vote_matrix` case (its spawn workers
    run the real `_vote_chunk` and mark nothing) the parent's descendants that run
    multiprocessing's `spawn_main`."""
    pids = sorted(int(p.name) for p in (work / "pids").iterdir())
    if pids or parent_pid is None:
        return pids
    return [d for d in _descendants(parent_pid) if b"spawn_main" in _cmdline(d)]


def _cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            return fh.read()
    except OSError:
        return b""


def _descendants(root):
    kids = {}
    for n in os.listdir("/proc"):
        if n.isdigit():
            try:
                with open(f"/proc/{n}/stat") as fh:
                    ppid = int(fh.read().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            kids.setdefault(ppid, []).append(int(n))
    out, todo = [], [root]
    while todo:
        for c in kids.get(todo.pop(), []):
            out.append(c)
            todo.append(c)
    return sorted(out)


def _kill(pid):
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


@pytest.mark.parametrize("run", range(RUNS))
@pytest.mark.parametrize("case", sorted(H.CASES))
def test_point2_a_child_started_by_a_real_step1_launch_does_not_keep_the_lock(tmp_path, case, run):
    work, folder, env = _setup(tmp_path)
    lock = os.path.realpath(folder / "checkpoint.lock") if folder.exists() else None
    parent = subprocess.Popen([PY, str(HELPER), case, str(folder), str(work)], env=env,
                              cwd=str(work), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              start_new_session=True)
    kids = []
    try:
        deadline = time.time() + 90
        ppid = parent.pid if case == "step1screen432_vote_matrix_real" else None
        need = 2 if ppid else 1
        while time.time() < deadline and len(_child_pids(work, ppid)) < need:
            assert parent.poll() is None, parent.communicate()[1][-3000:]
            time.sleep(0.05)
        kids = _child_pids(work, ppid)
        assert kids, "no child started"
        time.sleep(0.2)
        kids = _child_pids(work, ppid)
        lock = os.path.realpath(folder / "checkpoint.lock")
        # 2. the child is alive and holds no fd of the lock file
        for k in kids:
            assert _alive(k), f"child {k} is not alive"
            assert not _holds_lock_fd(k, lock), f"child {k} holds an fd of {lock}"
        # 3. the lock is really held while the parent lives
        got = _third(folder)
        assert got.startswith("CheckpointFolderBusyError"), got
        # 4. SIGKILL the parent
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=30)
        assert parent.returncode == -signal.SIGKILL
        # 5. a third process takes the folder at once, while the child is still alive
        alive_before = [k for k in kids if _alive(k)]
        got = _third(folder)
        alive_after = [k for k in kids if _alive(k)]
        assert alive_before and alive_after, (kids, alive_before, alive_after)
        assert got == "TAKEN", f"{case}: child(ren) {alive_after} alive, third process: {got}"
    finally:
        if parent.poll() is None:
            _kill(parent.pid)
            parent.wait(timeout=30)
        for k in set(kids) | set(_child_pids(work)):
            _kill(k)
        try:                                     # descendants still in the parent's group
            os.killpg(parent.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
