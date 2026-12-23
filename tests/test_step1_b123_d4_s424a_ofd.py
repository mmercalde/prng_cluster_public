#!/usr/bin/env python3
"""[B123 d4, row B166; s424a, owner 2026-12-19 11:18 AM option (b)] The checkpoint-folder lock as an
open-file-description (OFD) lock: the fork requirement (owner 2026-12-14 13:58, "a test proving no
process forked after the lock is taken keeps it"; 11:18 AM item c: "a forked child closes its copy
and is refused; the parent keeps the lock"), the lock kind, the reduced self-check, and the NITs of
s418a fixed in utils/checkpoint_folder_lock.py.

Every fork test uses REAL processes: a parent (tests/b123_d4_s424a_fork_helper.py) takes the lock
with the production helper and creates one child by one of the ways this code base creates a
process (READY_s424a step 0c lists each with file:line); a THIRD process (the probe's `try`, the
production take) asks for the folder: BUSY while the parent lives, and TAKEN once the parent has
ended, WHILE THE CHILD IS STILL ALIVE. A child that kept its copy of the lock would make that
last answer BUSY. CPU only; no network.
"""
import errno
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from utils import checkpoint_folder_lock as L  # noqa: E402

HELPER = REPO / "tests" / "b123_d4_s424a_fork_helper.py"
PROBE = REPO / "tests" / "b123_d4_lock_probe.py"


def _try(d, hold=0):
    r = subprocess.run([sys.executable, str(PROBE), "try", "--dir", str(d), "--run-id",
                        "third-process", "--hold", str(hold)], capture_output=True, text=True,
                       cwd=str(REPO), timeout=60)
    return r.stdout.strip()


def _wait(p, t=30):
    t0 = time.time()
    while not Path(p).exists():
        if time.time() - t0 > t:
            raise AssertionError(f"timed out waiting for {p}")
        time.sleep(0.02)
    return json.loads(Path(p).read_text())


def _alive(pid):
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return st.rsplit(")", 1)[1].split()[0] != "Z"


def _gone(pid, t=20):
    t0 = time.time()
    while _alive(pid):
        if time.time() - t0 > t:
            return False
        time.sleep(0.02)
    return True


@pytest.fixture
def released():
    files = []
    yield files
    for f in files:
        Path(f).write_text("x")


FORK_MODES = [
    # (mode, where in the code base this way of creating a process is used, kind)
    ("os.fork", "multiprocessing fork start method; b123 probe; any os.fork", "fork"),
    ("mp-fork", "window_optimizer_integration_final.py:3695 fork forced, :3744 partition workers",
     "fork"),
    ("mp-default-after-force-fork", "after WOIF's set_start_method('fork', force=True), any "
     "default-context multiprocessing", "fork"),
    ("ppe-default-after-force-fork", "a ProcessPoolExecutor on the default context after the "
     "forced fork", "fork"),
    ("os.forkpty", "pty forks (none in the code base; covered for completeness)", "fork"),
    ("raw-libc-fork", "a C-level fork that runs no Python at-fork hook (C extensions)", "fork"),
    ("mp-spawn", "utils/step1_screen.py:432; miner/assembly_shard_worker.py:637 (spawn)", "exec"),
    ("mp-forkserver", "miner/assembly_shard_worker.py:637 (forkserver)", "exec"),
    ("subprocess", "subprocess.run/Popen everywhere (coordinator.py, scripts_coordinator.py, "
     "persistent_worker_coordinator.py, zmq_sqlite_coordinator.py, WOIF:150-153, 3709, 3727, "
     "miner/dataset_authority.py:711): fork+exec without a hook, close_fds=False here", "exec"),
    ("subprocess-preexec", "coordinator.py:874 (preexec_fn=os.setsid)", "exec"),
    ("posix_spawn", "os.posix_spawn (multiprocessing internals, none direct)", "exec"),
    ("libc-system", "C libraries' fork+exec (libgfortran, libcuda, libnvrtc: system/popen)",
     "exec"),
]


@pytest.mark.parametrize("mode,where,kind", FORK_MODES, ids=[m[0] for m in FORK_MODES])
def test_s424a_fork_no_child_keeps_the_lock_after_its_parent_ends(tmp_path, released, mode,
                                                                  where, kind):
    """Owner 2026-12-14 fork requirement and 11:18 AM item c, for every way this code base makes a
    process after the lock is taken: the child closes (or never has) its copy and is refused as a
    non-holder; the parent keeps the lock while it lives; once the parent ends, a third process
    TAKES the folder while the child is still alive."""
    d = tmp_path / "ck" / ".s172_checkpoint" / "run"
    out = str(tmp_path / "rep")
    released.append(out + ".release")
    parent = subprocess.Popen([sys.executable, str(HELPER), mode, str(d), out], cwd=str(REPO))
    child = None
    try:
        prep = _wait(out + ".parent")
        crep = _wait(out + ".child")
        child = crep["pid"]
        assert prep["fds"], f"{mode}: the parent does not hold its fd"
        # the child holds no fd of the lock file (closed by the at-fork hook, or never had it)
        if mode == "raw-libc-fork":
            # no Python hook ran: the child still had the inherited fd until its first check;
            # the pid check (i) then refused it and closed its copy
            assert crep["fds_after"] == [], crep
        else:
            assert crep["fds"] == [], f"{mode}: the child still has the lock fd {crep['fds']}"
        if kind == "fork":
            assert crep["held"] == [], crep
            assert crep["requires_lock"] is True, crep
            assert crep["verify"].startswith("CheckpointFolderLockLostError"), crep
            assert "check i" in crep["verify"], crep
            assert crep["take"].startswith("CheckpointFolderBusyError"), crep
        # the parent keeps the lock while it lives (a third process is refused)
        assert _try(d).startswith("BUSY"), f"{mode}: the parent lost the lock to its child"
        assert _alive(child)
        Path(out + ".end").write_text("x")
        parent.wait(timeout=30)
        assert _alive(child), f"{mode}: the child ended with the parent; the test needs it alive"
        # the parent has ended: no process holds the folder, though the child still lives
        got = _try(d)
        assert got == "TAKEN", f"{mode} ({where}): a child kept the lock after its parent: {got}"
        assert _alive(child)
    finally:
        Path(out + ".end").write_text("x")
        Path(out + ".release").write_text("x")
        try:
            parent.kill()
        except OSError:
            pass
        parent.wait(timeout=30)
        # the child ends once released; a test leaves no process behind
        if child is not None and not _gone(child, 20):
            try:
                os.kill(child, signal.SIGKILL)
            except OSError:
                pass


def test_s424a_fork_child_is_refused_and_the_parent_keeps_the_lock_after_the_child_exits(tmp_path):
    """11:18 AM item c in this process: a forked child closes its copy and is refused; after the
    child has exited the parent still holds (a third process is BUSY) and passes the self-check."""
    d = tmp_path / ".s172_checkpoint" / "f"
    proc = subprocess.run([sys.executable, "-c", f"""
import json, os, sys, subprocess
sys.path.insert(0, {str(REPO)!r})
from utils import checkpoint_folder_lock as L
L.take_checkpoint_folder_lock({str(d)!r}, run_id="p", role="t")
r, w = os.pipe()
pid = os.fork()
if pid == 0:
    os.close(r)
    rep = {{"held": list(L.held_checkpoint_folders())}}
    try:
        L.verify_checkpoint_folder_held({str(d)!r}); rep["verify"] = "held"
    except L.CheckpointFolderLockError as e:
        rep["verify"] = type(e).__name__ + ": " + str(e)
    try:
        L.take_checkpoint_folder_lock({str(d)!r}, run_id="c", role="t"); rep["take"] = "TAKEN"
    except L.CheckpointFolderLockError as e:
        rep["take"] = type(e).__name__
    os.write(w, json.dumps(rep).encode()); os._exit(0)
os.close(w)
child = json.loads(os.read(r, 100000)); os.waitpid(pid, 0)
third = subprocess.run([sys.executable, {str(PROBE)!r}, "try", "--dir", {str(d)!r}],
                       capture_output=True, text=True, cwd={str(REPO)!r}).stdout.strip()
L.verify_checkpoint_folder_held({str(d)!r})
print(json.dumps({{"child": child, "third": third[:4], "parent_verify": "held"}}))
"""], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    rep = json.loads(proc.stdout.strip().splitlines()[-1])
    assert rep["child"]["held"] == []
    assert "check i" in rep["child"]["verify"]
    assert rep["child"]["take"] == "CheckpointFolderBusyError"
    assert rep["third"] == "BUSY"
    assert rep["parent_verify"] == "held"


def test_s424a_fork_during_a_take_waits_for_it_and_the_child_holds_nothing(tmp_path):
    """A fork from another thread while a take is between its lock call and the recording of its
    fd waits for the take (`_FORK_GUARD`); the child then has the fd closed by the hook."""
    d = tmp_path / ".s172_checkpoint" / "g"
    proc = subprocess.run([sys.executable, "-c", f"""
import json, os, sys, threading, time
sys.path.insert(0, {str(REPO)!r})
from utils import checkpoint_folder_lock as L
inside, go = threading.Event(), threading.Event()
real = L._ofd_setlk
def slow(fd):
    real(fd); inside.set(); go.wait(5)
L._ofd_setlk = slow
t = threading.Thread(target=L.take_checkpoint_folder_lock, args=({str(d)!r},),
                     kwargs=dict(run_id="p", role="t"))
t.start(); inside.wait(5)
res = {{}}
def forker():
    r, w = os.pipe()
    t0 = time.time()
    pid = os.fork()
    if pid == 0:
        st = os.stat(os.path.join({str(d)!r}, "checkpoint.lock"))
        fds = [n for n in os.listdir("/proc/self/fd")
               if os.path.exists(f"/proc/self/fd/{{n}}") and
               (os.stat(f"/proc/self/fd/{{n}}").st_ino == st.st_ino)]
        os.write(w, json.dumps(fds).encode()); os._exit(0)
    res["waited"] = time.time() - t0
    os.close(w); res["child_fds"] = json.loads(os.read(r, 1000)); os.waitpid(pid, 0)
f = threading.Thread(target=forker); f.start()
time.sleep(0.5); res["fork_done_before_take"] = "waited" in res
go.set(); t.join(); f.join()
print(json.dumps(res))
"""], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    rep = json.loads(proc.stdout.strip().splitlines()[-1])
    assert rep["fork_done_before_take"] is False, rep
    assert rep["waited"] >= 0.4, rep
    assert rep["child_fds"] == [], rep


# ------------------------------------------------------------------------------- the lock kind
def test_s424a_closing_another_fd_keeps_the_lock_real_process(tmp_path):
    """The POSIX hazard is gone by construction: the holder opens and closes a second fd of
    checkpoint.lock (what lost s414a's lock) and still holds; a third process is BUSY."""
    d = tmp_path / ".s172_checkpoint" / "h2"
    p = subprocess.Popen([sys.executable, str(PROBE), "hold", "--dir", str(d), "--drop-by-close",
                          "--hold", "30"], stdout=subprocess.PIPE, text=True, cwd=str(REPO))
    try:
        line = json.loads(p.stdout.readline())
        assert line["dropped"] is True
        assert _try(d).startswith("BUSY"), "the holder lost its lock when it closed a second fd"
    finally:
        p.kill()
        p.wait()
    assert _try(d) == "TAKEN"


def test_s424a_take_uses_the_linux_ofd_command_with_its_source():
    import fcntl
    assert L.LINUX_F_OFD_SETLK == 37
    if hasattr(fcntl, "F_OFD_SETLK"):
        assert fcntl.F_OFD_SETLK == L.LINUX_F_OFD_SETLK
    src = Path(L.__file__).read_text()
    assert "include/uapi/asm-generic/fcntl.h" in src
    assert "F_SETLK," not in src and "lockf(" not in src.replace("`lockf`", "")


def test_s424a_the_lock_fd_is_cloexec(tmp_path):
    import fcntl
    d = tmp_path / ".s172_checkpoint" / "c"
    code = f"""
import fcntl, sys
sys.path.insert(0, {str(REPO)!r})
from utils import checkpoint_folder_lock as L
L.take_checkpoint_folder_lock({str(d)!r}, run_id="x", role="t")
fd = [e[0] for e in L._HELD.values()][0]
print(bool(fcntl.fcntl(fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC))
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "True", out.stderr


@pytest.mark.parametrize("err", [errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP])
def test_s424a_a_kernel_or_filesystem_that_rejects_the_ofd_call_is_refused(tmp_path, monkeypatch,
                                                                           err):
    """Answer 4's spirit: no other lock kind, no override; named cause; nothing held after."""
    d = tmp_path / ".s172_checkpoint" / "u"

    def reject(fd):
        raise OSError(err, os.strerror(err))
    monkeypatch.setattr(L, "_ofd_setlk", reject)
    with pytest.raises(L.CheckpointLockUnsupportedError) as ei:
        L.take_checkpoint_folder_lock(str(d), run_id="u", role="t")
    msg = str(ei.value)
    assert f"REFUSED B148_CAUSE={L.B148_CAUSE_CHECKPOINT_LOCK_UNSUPPORTED}" in msg
    assert errno.errorcode[err] in msg and "no override" in msg
    assert L.B148_CAUSE_CHECKPOINT_LOCK_UNSUPPORTED in L.B148_ESCALATE_NEVER_RETRY_CAUSES
    assert L.held_checkpoint_folders() == ()
    monkeypatch.undo()
    assert _try(d) == "TAKEN"


def test_s424a_a_real_kernel_einval_reaches_the_unsupported_refusal(tmp_path, monkeypatch):
    """The real kernel answers EINVAL to a malformed OFD request (l_pid != 0): the same errno a
    kernel without OFD locks gives. The refusal path is driven by the real call."""
    import fcntl
    import struct
    d = tmp_path / ".s172_checkpoint" / "v"
    bad = struct.pack("hhqqi", fcntl.F_WRLCK, 0, 0, 0, os.getpid()) + b"\0" * 8
    monkeypatch.setattr(L, "_flock_request", lambda: bad)
    with pytest.raises(L.CheckpointLockUnsupportedError, match="EINVAL"):
        L.take_checkpoint_folder_lock(str(d), run_id="v", role="t")


def test_s424a_other_lock_call_errors_are_storage_errors(tmp_path, monkeypatch):
    d = tmp_path / ".s172_checkpoint" / "n"

    def nolck(fd):
        raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))
    monkeypatch.setattr(L, "_ofd_setlk", nolck)
    with pytest.raises(L.CheckpointLockStorageError, match="ENOLCK"):
        L.take_checkpoint_folder_lock(str(d), run_id="n", role="t")


# ------------------------------------------------------------------------------- the self-check
def test_s424a_self_check_has_no_proc_locks_and_no_nonce():
    src = Path(L.__file__).read_text()
    assert not hasattr(L, "read_proc_locks") and not hasattr(L, "_kernel_lists_my_lock")
    assert "/proc/locks\"" not in src and "LOCKS_PATH" not in src
    assert "def read_proc_locks" not in src and "def _kernel_lists_my_lock" not in src


def test_s424a_held_entries_and_the_holder_record_carry_no_nonce(tmp_path):
    d = tmp_path / ".s172_checkpoint" / "nn"
    rec = L.take_checkpoint_folder_lock(str(d), run_id="nn", role="t")
    try:
        assert "nonce" not in rec and rec["lock_kind"] == "ofd"
        assert "nonce" not in (d / L.CHECKPOINT_LOCK_NAME).read_text()
        assert all(len(v) == 3 for v in L._HELD.values())
    finally:
        for k in [k for k, v in L._HELD.items() if v[1] == os.path.realpath(d)]:
            os.close(L._HELD.pop(k)[0])
        L._TAKEN.pop(os.path.realpath(d), None)


def test_s424a_replaced_lock_file_is_seen_and_the_deliberate_lock_break_works(tmp_path):
    """The only loss left: checkpoint.lock replaced by rename while held. The holder's check (ii)
    sees it; a second process takes the new file (the deliberate lock-break)."""
    d = tmp_path / ".s172_checkpoint" / "r"
    L.take_checkpoint_folder_lock(str(d), run_id="r", role="t")
    try:
        new = d / "checkpoint.lock.new"
        new.write_text("")
        os.rename(new, d / "checkpoint.lock")
        with pytest.raises(L.CheckpointFolderLockLostError, match=r"replaced.*\(check ii\)"):
            L.verify_checkpoint_folder_held(str(d))
        assert _try(d) == "TAKEN"
    finally:
        for k in list(L._HELD):
            os.close(L._HELD.pop(k)[0])
        L._TAKEN.pop(os.path.realpath(d), None)


def test_s424a_removed_lock_file_is_seen(tmp_path):
    d = tmp_path / ".s172_checkpoint" / "rm"
    L.take_checkpoint_folder_lock(str(d), run_id="r", role="t")
    try:
        os.unlink(d / "checkpoint.lock")
        with pytest.raises(L.CheckpointFolderLockLostError, match=r"gone.*\(check ii\)"):
            L.verify_checkpoint_folder_held(str(d))
    finally:
        for k in list(L._HELD):
            os.close(L._HELD.pop(k)[0])
        L._TAKEN.pop(os.path.realpath(d), None)


def test_s424a_busy_refusal_names_the_holder_from_its_record(tmp_path):
    """Answer 1 with an OFD lock: the kernel names no pid; the holder record names pid, host and
    run id, and whether that pid is alive with its recorded start time."""
    d = tmp_path / ".s172_checkpoint" / "b"
    p = subprocess.Popen([sys.executable, str(PROBE), "hold", "--dir", str(d), "--run-id",
                          "HOLDER-RUN", "--hold", "30"], stdout=subprocess.PIPE, text=True,
                         cwd=str(REPO))
    try:
        hp = json.loads(p.stdout.readline())["pid"]
        got = _try(d)
        assert got.startswith("BUSY REFUSED B148_CAUSE=checkpoint_folder_busy")
        assert f'"pid": {hp}' in got and "HOLDER-RUN" in got
        assert f"pid {hp} is alive with the recorded start time" in got
        assert "the kernel names no pid for this lock kind" in got
    finally:
        p.kill()
        p.wait()


# ------------------------------------------------------------------------------- s418a's NITs
@pytest.mark.parametrize("err", [errno.ENOSPC, errno.EROFS, errno.EDQUOT, errno.EIO])
def test_s424a_nit5_storage_error_at_the_open_is_named(tmp_path, monkeypatch, err):
    d = tmp_path / ".s172_checkpoint" / "o"
    d.mkdir(parents=True)
    real_open = os.open

    def bad_open(path, *a, **k):
        if str(path).endswith(L.CHECKPOINT_LOCK_NAME):
            raise OSError(err, os.strerror(err))
        return real_open(path, *a, **k)
    monkeypatch.setattr(L.os, "open", bad_open)
    with pytest.raises(L.CheckpointLockStorageError) as ei:
        L.take_checkpoint_folder_lock(str(d), run_id="o", role="t")
    assert errno.errorcode[err] in str(ei.value)
    assert "another process" not in str(ei.value)


def test_s424a_nit3_fstat_error_leaks_no_lock(tmp_path, monkeypatch):
    d = tmp_path / ".s172_checkpoint" / "fs"
    real_fstat = os.fstat
    calls = []

    def bad_fstat(fd):
        calls.append(fd)
        raise OSError(errno.EIO, os.strerror(errno.EIO))
    monkeypatch.setattr(L.os, "fstat", bad_fstat)
    with pytest.raises(L.CheckpointLockStorageError, match="EIO"):
        L.take_checkpoint_folder_lock(str(d), run_id="f", role="t")
    monkeypatch.setattr(L.os, "fstat", real_fstat)
    assert L.held_checkpoint_folders() == ()
    assert _try(d) == "TAKEN", "an fstat error left a lock nobody knows about"


def test_s424a_nit4_a_stopped_child_does_not_write_its_parents_pending_output(tmp_path):
    d = tmp_path / ".s172_checkpoint" / "o4"
    log = tmp_path / "out.txt"
    code = f"""
import os, sys
sys.path.insert(0, {str(REPO)!r})
from utils import checkpoint_folder_lock as L
L.take_checkpoint_folder_lock({str(d)!r}, run_id="p", role="t")
sys.stdout.write("PARENT-PENDING-LINE\\n")       # not flushed: stdout is a file
pid = os.fork()
if pid == 0:
    L.stop_unless_held({str(d)!r}, where="child write")
    os._exit(0)
_, st = os.waitpid(pid, 0)
sys.stdout.write("child-status %d\\n" % os.waitstatus_to_exitcode(st))
"""
    with open(log, "w") as fh:
        subprocess.run([sys.executable, "-c", code], stdout=fh, stderr=subprocess.PIPE,
                       env={k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"},
                       timeout=60)
    text = log.read_text()
    assert text.count("PARENT-PENDING-LINE") == 1, text
    assert "child-status 1" in text
