"""s411a ATTACK on the d4 build s409a (row B166): utils/checkpoint_folder_lock.py, with REAL second
processes (tests/b123_d4_lock_probe.py). Team Alpha attack agent; wrote none of the code under test.

Every wrong behaviour is an `xfail(strict=True, raises=AssertionError)`: the assertion states the
behaviour the owner's answers and READY_s409a claim, and fails today. A test that is plain (no
xfail) records a measured status or a HELD result, and passes.

CPU only, no network, no GPU. Locks taken in this process are on pytest tmp folders (or a private
folder under a tmpfs, A3) and are dropped at the end of each test. Nothing here measures hit rate.
"""
import errno
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parents[1]
REPO = TESTS.parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(REPO))
from utils import checkpoint_folder_lock as L   # noqa: E402

PROBE = str(TESTS / "b123_d4_lock_probe.py")
PY = sys.executable
XF = dict(strict=True, raises=AssertionError)


@pytest.fixture(autouse=True)
def _drop_locks_taken_here():
    """Each test stands for one holder process: drop what it took (close = release), keep the rest."""
    before = set(L._HELD)
    yield
    for key in [k for k in list(L._HELD) if k not in before]:
        fd, _r, pid = L._HELD.pop(key)[:3]          # [s424a] 3-tuple (no nonce)
        if pid == os.getpid():
            try:
                os.close(fd)
            except OSError:
                pass


def _spawn_try(folder, hold=30):
    """A real second process tries the lock once; returns (proc, first line: TAKEN | BUSY ...)."""
    p = subprocess.Popen([PY, PROBE, "try", "--dir", str(folder), "--run-id", "X",
                          "--hold", str(hold)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, cwd=str(REPO))
    return p, p.stdout.readline().strip()


def _kill(p):
    if p is not None and p.poll() is None:
        p.kill()
    if p is not None:
        p.wait(10)


# ============================================================ A1: a stat error releases a live lock
# [s414a] gap 2 fixed (`_forget_vanished` forgets only a vanished file): the mark is off.
def test_a1_one_failed_stat_at_a_retake_releases_the_live_lock(tmp_path, monkeypatch):
    """Owner answer 3 ("hold until the process ends"); READY: `_HELD` is "never unlocked or closed
    while its lock file exists". `_forget_vanished` (checkpoint_folder_lock.py:311-325) runs at
    EVERY take; on ANY OSError from os.stat of the lock path (EIO, ESTALE, ENOMEM: a storage
    failure, in scope) it drops the entry and CLOSES the held fd, which releases this process's
    POSIX lock although the file is still there. The take then opens a new fd and tries again.
    Between the close and the new lockf a real second process takes the folder.

    Production path: a fresh n_parallel > 1 run takes the lock before its partition phase (O2,
    WOIF:3281) and again in `_prepare_checkpoint_run_context` (WOIF:1188), hours later.
    Wanted: the live holder keeps its lock (the second process is BUSY)."""
    folder = tmp_path / ".s172_checkpoint" / ("ck--step1_" + "0" * 32)
    L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh-before-partitions")
    lock_path = os.path.join(os.path.realpath(folder), L.CHECKPOINT_LOCK_NAME)
    real_stat, real_open = os.stat, os.open
    state = {"stat_failed": False, "x": None, "x_line": None}

    def stat(p, *a, **k):
        if os.fspath(p) == lock_path and not state["stat_failed"]:
            state["stat_failed"] = True
            raise OSError(errno.EIO, "injected EIO (storage failure)")
        return real_stat(p, *a, **k)

    def open_(p, flags, *a, **k):
        if os.fspath(p) == lock_path and state["stat_failed"] and state["x"] is None:
            # the held fd was just closed by _forget_vanished: a real process tries now
            state["x"], state["x_line"] = _spawn_try(folder)
        return real_open(p, flags, *a, **k)
    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(os, "open", open_)
    try:
        try:
            L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
            outcome = "returned"
        except L.CheckpointFolderLockError as e:
            outcome = type(e).__name__
        monkeypatch.undo()
        assert state["stat_failed"], "the injected stat error was not reached"
        if state["x"] is None:
            # [s414a] the fixed take never reopens the lock file, so the hook above never ran:
            # the real process tries now, after the take, while this live holder should hold it
            state["x"], state["x_line"] = _spawn_try(folder)
        # measured: x_line == "TAKEN", outcome == "CheckpointFolderBusyError" (this live run is
        # refused on its own folder, naming the other process as the holder)
        assert state["x_line"] is not None and state["x_line"].startswith("BUSY"), \
            (state["x_line"], outcome)
    finally:
        _kill(state["x"])


# ============================================ A2: a replaced lock file is re-taken without a word
# [s424a] fixed (`_forget_vanished` forgets only a vanished FOLDER; the re-take's check ii
# refuses): the mark is off. X taking the new file while H holds the old one is the deliberate
# lock-break, stated in READY_s424a.
def test_a2_retake_after_the_lock_file_was_replaced_takes_a_new_lock_silently(tmp_path):
    """READY (O1): "This module never takes a held folder's lock again: a re-take runs this check
    instead of lockf", and "the run does not re-take the lock: what X did to the folder is not
    known to it". The lock file is replaced by rename while H holds it; a real X takes the NEW
    file (two processes now hold 'the folder' at once) and exits. H's next take (the prepare point
    after the O2 early take) does not fail closed: `_forget_vanished` drops H's entry without a
    word and `take` locks the new file and writes a new nonce, so every later self-check passes.
    Reachable only by a replacement of checkpoint.lock (no code in the tree renames it; a hand
    action is out of scope, owner 2026-12-14 16:18), so this is a fault-only gap.
    Wanted: the re-take raises CheckpointFolderLockLostError."""
    folder = tmp_path / ".s172_checkpoint" / "ck"
    L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh-before-partitions")
    new = tmp_path / "other.lock"
    new.write_text("")
    os.rename(new, folder / L.CHECKPOINT_LOCK_NAME)        # rename(2) only: no fd opened here
    x, line = _spawn_try(folder, hold=0)
    x.wait(30)
    assert line == "TAKEN"                                  # X held the folder while H held it
    try:
        L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
        outcome = "returned: holds the new file"            # measured
    except L.CheckpointFolderLockLostError:
        outcome = "lost"
    assert outcome == "lost", outcome


def test_a2b_measured_the_self_check_alone_does_catch_the_replacement(tmp_path):
    """HELD part of A2: without a re-take, check ii catches the replaced file at the next trial
    start or publication (verify_checkpoint_folder_held, :379-386)."""
    folder = tmp_path / ".s172_checkpoint" / "ck"
    L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
    new = tmp_path / "other.lock"
    new.write_text("")
    os.rename(new, folder / L.CHECKPOINT_LOCK_NAME)
    with pytest.raises(L.CheckpointFolderLockLostError, match=r"replaced by another file"):
        L.verify_checkpoint_folder_held(str(folder))


# =========================== A3: check iii and iv pass on a lost lock (same inode, other device)
def _tmpfs_mounts():
    out = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        parts = line.split()
        sep = parts.index("-")
        mnt, fstype = parts[4], parts[sep + 1]
        if fstype == "tmpfs" and os.access(mnt, os.W_OK | os.X_OK) and "inode64" in line:
            out.append(mnt)
    return out


def _file_with_inode(dirpath, target, limit=400_000):
    """Create files in `dirpath` (a tmpfs with its own inode counter) until one has inode
    `target`; return its path, or None when the counter is already past it."""
    for i in range(limit):
        p = os.path.join(dirpath, f"f{i}")
        fd = os.open(p, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        ino = os.fstat(fd).st_ino
        os.close(fd)
        if ino == target:
            return p
        os.unlink(p)
        if ino > target:
            return None
    return None


def test_a3_lost_lock_passes_the_self_check_via_a_same_numbered_inode_on_another_device():
    """READY (O1 iii): "The device field is not compared ... Check iv is the second factor."
    Real, no seam: the checkpoint folder is on one tmpfs; this process also holds a whole-file
    POSIX write lock on a file with THE SAME INODE NUMBER on another tmpfs (each tmpfs has its own
    inode counter, `inode64`). The process then loses its checkpoint lock by closing a second fd
    (the POSIX hazard). Nobody rewrote the holder record, so check iv passes too, and
    `verify_checkpoint_folder_held` says the lock is held, while a real second process TAKES it.
    Reachable only in a process that holds a second whole-file POSIX write lock on another
    filesystem AND loses its own by a close (no code in the tree does either). Wanted: raises.
    [s424a] The premise is gone: the OFD lock is NOT lost by the close, and the self-check no
    longer reads /proc/locks. Now a test of the fix: after the same steps the self-check says
    held AND a real second process is BUSY (the mark is off)."""
    mounts = _tmpfs_mounts()
    pairs = []
    for a in mounts:
        for b in mounts:
            if a != b and os.stat(a).st_dev != os.stat(b).st_dev:
                pairs.append((a, b))
    if not pairs:
        pytest.skip("needs two writable tmpfs mounts with their own inode counters")
    tmp_dirs, x, side_fd = [], None, None
    try:
        for a, b in pairs:
            da = Path(a) / f".s411a_a3_{os.getpid()}"
            db = Path(b) / f".s411a_a3_{os.getpid()}"
            da.mkdir()
            db.mkdir()
            tmp_dirs += [da, db]
            folder = da / ".s172_checkpoint" / "ck"
            L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
            ino = os.stat(folder / L.CHECKPOINT_LOCK_NAME).st_ino
            other = _file_with_inode(str(db), ino)
            if other is not None:
                break
        else:
            pytest.skip("no tmpfs pair whose inode counter can reach the lock file's inode")
        import fcntl
        side_fd = os.open(other, os.O_RDWR)
        fcntl.lockf(side_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)        # same inode, other device
        os.close(os.open(str(folder / L.CHECKPOINT_LOCK_NAME), os.O_RDONLY))   # lock lost
        try:
            L.verify_checkpoint_folder_held(str(folder))
            verdict = "held"                                        # measured
        except L.CheckpointFolderLockLostError:
            verdict = "lost"
        x, line = _spawn_try(folder)
        assert line.startswith("BUSY"), line  # [s424a] no loss: the close kept the OFD lock
        assert verdict == "held", verdict
    finally:
        _kill(x)
        if side_fd is not None:
            os.close(side_fd)
        import shutil
        for d in tmp_dirs:
            shutil.rmtree(d, ignore_errors=True)


def test_a3b_seam_form_device_is_not_compared(tmp_path, monkeypatch):
    """[s424a] s414a's form (check iii ignored the device through the /proc/locks seam) is gone
    with check iii. Now a test of the fix: check ii compares (device, inode); a held fd whose
    fstat reports the same inode on another device fails closed."""
    folder = tmp_path / ".s172_checkpoint" / "ck"
    L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
    L.verify_checkpoint_folder_held(str(folder))
    real_fstat = os.fstat

    def other_dev(fd):
        st = real_fstat(fd)
        f = list(st)
        f[2] = st.st_dev + 1                                    # st_dev, same st_ino
        return os.stat_result(f)
    monkeypatch.setattr(L.os, "fstat", other_dev)
    with pytest.raises(L.CheckpointFolderLockLostError, match=r"now another file \(check ii\)"):
        L.verify_checkpoint_folder_held(str(folder))


# ======================================= A4: a holder record that could not be written (storage)
# [s414a] gap 1 fixed (the take refuses, naming the storage error): the mark is off.
@pytest.mark.parametrize("fails", ["pwrite_ENOSPC", "ftruncate_EIO"])
def test_a4_unwritten_holder_record_is_reported_as_another_process(tmp_path, monkeypatch, fails):
    """take_checkpoint_folder_lock swallows every OSError of the holder-record write (:283-289).
    With a full disk (pwrite ENOSPC) or a failing one (ftruncate EIO; in a resume the folder's lock
    file still carries the PREVIOUS run's record) the take returns normally, and the first
    self-check (trial start) raises CheckpointFolderLockLostError saying "its holder record was
    rewritten by pid ... another process took the lock" (in the EIO case naming the dead previous
    run). The run does stop (fail closed), but the refusal names to the owner a second process
    that never existed, under the cause checkpoint_folder_lock_lost, and the storage
    error is printed nowhere. A single ordinary run reaches this on a storage fault.
    Wanted: the take refuses naming the storage error, or the check names an unwritten record."""
    folder = tmp_path / ".s172_checkpoint" / "ck"
    folder.mkdir(parents=True)
    (folder / L.CHECKPOINT_LOCK_NAME).write_text(json.dumps(
        {"pid": 4242, "run_id": "ck-previous-dead-run"}))
    name = "pwrite" if fails == "pwrite_ENOSPC" else "ftruncate"
    code = errno.ENOSPC if fails == "pwrite_ENOSPC" else errno.EIO
    real = getattr(os, name)

    def boom(*a, **k):
        raise OSError(code, f"injected {errno.errorcode[code]}")
    monkeypatch.setattr(os, name, boom)
    took = None
    try:
        took = L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="resume")
    except (OSError, L.CheckpointFolderLockError):
        pass
    monkeypatch.setattr(os, name, real)
    if took is None:
        return                                            # wanted: refused at the take
    with pytest.raises(L.CheckpointFolderLockLostError) as e:
        L.verify_checkpoint_folder_held(str(folder))
    # measured: "... rewritten by pid None|4242 ... another process took the lock (check iv)"
    assert "another process took the lock" not in str(e.value), str(e.value)


# ======================================== A5: the refusal can name a stale holder record (NIT)
# [s424a] the kernel names no pid for an OFD lock; the refusal now says whether the record's pid
# is alive with its recorded start time, so a stale record is named as an earlier holder's, not as
# the holder: the mark is off (READY_s424a, test changes).
def test_a5_refusal_in_the_take_window_names_the_previous_runs_record(tmp_path):
    """Between a holder's lockf (:259) and its record write (:285-287) the file still holds the
    previous (dead) run's record. A process refused in that window gets a message whose kernel
    pid is right but whose 'holder record' is another, dead run's (pid, run id, since). Modelled by
    a real holder that has taken the lock and not yet written (a raw lockf). NIT: the kernel pid
    is correct; the record text in the escalation names the wrong run."""
    folder = tmp_path / ".s172_checkpoint" / "ck"
    folder.mkdir(parents=True)
    lock = folder / L.CHECKPOINT_LOCK_NAME
    lock.write_text(json.dumps({"pid": 4242, "run_id": "ck-previous-dead-run"}))
    code = ("import fcntl,os,sys,time\n"
            f"fd=os.open({str(lock)!r},os.O_RDWR)\n"
            "import struct\nfcntl.fcntl(fd,37,struct.pack('hhqqi',fcntl.F_WRLCK,0,0,0,0)+b'\\0'*8)\n"
            "print('LOCKED',flush=True)\n"
            "time.sleep(30)\n")
    h = subprocess.Popen([PY, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert h.stdout.readline().strip() == "LOCKED"
        with pytest.raises(L.CheckpointFolderBusyError) as e:
            L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="resume")
        msg = str(e.value)
        assert "the kernel names no pid for this lock kind" in msg
        # [s424a] the stale record is not named as the holder (pid 4242 is not this run).
        # [s550a, Beta R5 Q7] an unreadable /proc record is not proof that pid 4242 is dead:
        # the text says "liveness unverified" and "holder unknown", no more
        # (a live pid 4242 on the box gives "is now another process" instead)
        assert (("holder unknown" in msg and "liveness unverified" in msg)
                or "is now another process" in msg), msg
        assert "is not alive" not in msg, msg
    finally:
        _kill(h)


# ================================================================ HELD probes of O1 factors
def test_held_dup_closed_by_a_second_thread_is_detected(tmp_path):
    """O1 item: a second thread of the holder closes a duplicate (dup) fd. [s424a] Under the POSIX
    lock this dropped the lock (check iii caught it). The OFD lock is shared by the dup and is
    NOT dropped: the self-check passes and a real second process is BUSY (a test of the fix)."""
    import threading
    folder = tmp_path / ".s172_checkpoint" / "ck"
    L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
    fd = [e[0] for e in L._HELD.values() if e[1] == os.path.realpath(folder)][0]
    t = threading.Thread(target=lambda: os.close(os.dup(fd)))
    t.start()
    t.join()
    L.verify_checkpoint_folder_held(str(folder))
    x, line = _spawn_try(folder, hold=0)
    x.wait(30)
    assert line.startswith("BUSY"), line


def test_held_forked_child_fails_check_i_and_parent_keeps_the_lock(tmp_path):
    """O1 item: dup/fork children. A forked child's self-check fails at check i; its own take is
    BUSY naming the parent; the parent still passes its self-check afterwards (the child closing
    its inherited fd in `_own_entry` released nothing)."""
    folder = tmp_path / ".s172_checkpoint" / "ck"
    L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        rep = {}
        try:
            L.verify_checkpoint_folder_held(str(folder))
            rep["verify"] = "held"
        except L.CheckpointFolderLockLostError as e:
            rep["verify"] = "check i" if "check i)" in str(e) else str(e)
        try:
            L.take_checkpoint_folder_lock(str(folder), run_id="c", role="child")
            rep["take"] = "TAKEN"
        except L.CheckpointFolderBusyError as e:
            rep["take"] = "BUSY" if f'"pid": {os.getppid()}' in str(e) else str(e)
        os.write(w, json.dumps(rep).encode())
        os._exit(0)
    os.close(w)
    os.waitpid(pid, 0)
    rep = json.loads(os.read(r, 65536))
    os.close(r)
    assert rep == {"verify": "check i", "take": "BUSY"}
    L.verify_checkpoint_folder_held(str(folder))


def test_held_proc_locks_truncated_or_huge_fails_closed_or_passes_correctly(tmp_path, monkeypatch):
    """O1 item, /proc/locks. [s424a] Check iii is removed with the POSIX lock (s418a finding 2:
    /proc/locks is not a consistent snapshot). Now: the self-check opens no file at all (no
    /proc read, no second fd of the lock file) and passes while held."""
    import builtins
    folder = tmp_path / ".s172_checkpoint" / "ck"
    L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
    opened = []
    real_open, real_osopen = builtins.open, os.open
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (opened.append(str(f)),
                                                               real_open(f, *a, **k))[1])
    monkeypatch.setattr(os, "open", lambda f, *a, **k: (opened.append(str(f)),
                                                         real_osopen(f, *a, **k))[1])
    for _ in range(100):
        L.verify_checkpoint_folder_held(str(folder))
    monkeypatch.undo()
    assert opened == [], opened


def test_held_holder_killed_mid_record_does_not_block_the_next_taker(tmp_path):
    """O1 item: a holder record half written by a kill (truncated JSON) is harmless: the kernel
    dropped the dead holder's lock, the next process takes the folder and rewrites the record,
    and a refused third process reads it whole."""
    folder = tmp_path / ".s172_checkpoint" / "ck"
    folder.mkdir(parents=True)
    (folder / L.CHECKPOINT_LOCK_NAME).write_text('{"pid": 4242, "run_id": "half')
    x, line = _spawn_try(folder)
    try:
        assert line == "TAKEN"
        with pytest.raises(L.CheckpointFolderBusyError) as e:
            L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="resume")
        assert f"pid {x.pid} is alive with the recorded start time" in str(e.value)
        assert '"run_id": "X"' in str(e.value) and "unreadable" not in str(e.value)
    finally:
        _kill(x)


def test_held_retake_after_a_loss_by_close_fails_closed_and_never_relocks(tmp_path):
    """O1 item, re-take. [s424a] A close of a second fd no longer loses the lock: the re-take
    passes and a real second process is BUSY. The loss that remains in-process, the held fd
    closed behind the module's back, makes the re-take raise CheckpointFolderLockLostError
    (check ii) and NOT lock again: a real second process then takes the folder."""
    folder = tmp_path / ".s172_checkpoint" / "ck"
    L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh-before-partitions")
    os.close(os.open(str(folder / L.CHECKPOINT_LOCK_NAME), os.O_RDONLY))
    L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
    x, line = _spawn_try(folder, hold=0)
    x.wait(30)
    assert line.startswith("BUSY"), line
    key, (fd, _r, _p) = [(k, v) for k, v in L._HELD.items()
                         if v[1] == os.path.realpath(folder)][0]
    os.close(fd)
    try:
        with pytest.raises(L.CheckpointFolderLockLostError, match=r"is closed .*\(check ii\)"):
            L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
        x, line = _spawn_try(folder, hold=0)
        x.wait(30)
        assert line == "TAKEN"
    finally:
        L._HELD.pop(key, None)                        # its fd is closed already
