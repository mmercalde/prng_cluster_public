"""[s418a attack, d4 round 2 of 2; row B166] Unit-level attacks on the s414a fix round:
gap 1 (storage errors at the take), gap 2 (a failed stat at a re-take), gap 3 (forks), and what
`stop_unless_held`'s os._exit leaves (attack items 3, 5, 6, 7).

Every wrong behaviour is `xfail(strict=True, raises=AssertionError)`; plain tests pin a HELD
behaviour or a MEASUREMENT. Real second processes are `tests/attack_s418a/s418a_writes.py holdx`
(the production take, in its own process). CPU only, no network. Nothing here measures hit rate.
"""
import errno
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
from utils import checkpoint_folder_lock as L   # noqa: E402

DRV = str(HERE / "s418a_writes.py")
PY = sys.executable


def _try_take(folder, hold=0):
    """A real second process tries the production take once: 'TAKEN' or 'BUSY <msg>'."""
    r = subprocess.run([PY, DRV, "holdx", "--tree", str(REPO), "--dir", str(folder),
                        "--hold", str(hold)], capture_output=True, text=True, timeout=60)
    return r.stdout.strip()


def _spawn_take(folder, hold=30):
    """A real second process that, when TAKEN, keeps the folder for `hold` seconds."""
    x = subprocess.Popen([PY, DRV, "holdx", "--tree", str(REPO), "--dir", str(folder),
                          "--hold", str(hold)], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    return x, x.stdout.readline().strip()


def _drop_all():
    """Forget every lock this pytest process took (as the end of a real run's process would)."""
    for key, (fd, real, pid) in list(L._HELD.items()):      # [s424a] 3-tuple (no nonce)
        L._HELD.pop(key, None)
        L._TAKEN.pop(real, None)
        try:        # [s424a] never close a reused fd number (a test may have closed it already)
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) == key:
                os.close(fd)
        except OSError:
            pass
    L.set_run_folder(None)


@pytest.fixture(autouse=True)
def _clean():
    _drop_all()
    yield
    _drop_all()


def _folder(tmp_path, name="ck--step1_" + "a" * 32):
    return tmp_path / ".s172_checkpoint" / name


# ----------------------------------------------------------------------------- item 5 (gap 1)
@pytest.mark.parametrize("call", ["ftruncate", "pwrite", "fsync"])
@pytest.mark.parametrize("code", ["ENOSPC", "EIO", "EROFS", "EDQUOT"])
def test_item5_storage_error_writing_the_holder_record_is_named_and_gives_the_lock_up(
        tmp_path, monkeypatch, call, code):
    """HELD. Every storage errno at ftruncate/pwrite/fsync refuses with
    checkpoint_lock_storage_error naming the errno, never 'another process', and gives the lock
    up: a real second process then takes the folder."""
    folder = _folder(tmp_path)
    num = getattr(errno, code)

    def boom(*a, **k):
        raise OSError(num, f"injected {code}")
    monkeypatch.setattr(os, call, boom)
    with pytest.raises(L.CheckpointLockStorageError) as e:
        L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
    monkeypatch.undo()
    msg = str(e.value)
    assert msg.startswith("REFUSED B148_CAUSE=checkpoint_lock_storage_error:"), msg
    assert code in msg and "another process" not in msg
    assert L.held_checkpoint_folders() == ()
    assert os.path.realpath(folder) not in L._TAKEN
    assert _try_take(folder) == "TAKEN"


# [s424a] fixed (NIT 5: the open's OSError is CheckpointLockStorageError naming the errno): the
# mark is off.
@pytest.mark.parametrize("code", ["ENOSPC", "EROFS", "EDQUOT", "EIO"])
def test_item5_storage_error_at_the_open_of_checkpoint_lock_is_not_named(tmp_path, monkeypatch,
                                                                         code):
    folder = _folder(tmp_path)
    folder.mkdir(parents=True)
    num, real_open = getattr(errno, code), os.open

    def op(p, flags, *a, **k):
        if os.fspath(p).endswith(L.CHECKPOINT_LOCK_NAME):
            raise OSError(num, f"injected {code}")
        return real_open(p, flags, *a, **k)
    monkeypatch.setattr(os, "open", op)
    try:
        L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
        got = "returned"
    except Exception as e:                       # noqa: BLE001 (measured, then asserted)
        got = e
    monkeypatch.undo()
    assert isinstance(got, L.CheckpointLockStorageError), f"measured: {got!r}"


# [s424a] fixed (NIT 3: the fstat comes BEFORE the lock call; an error closes the fd, nothing is
# locked, and the take refuses with CheckpointLockStorageError naming the errno): the mark is
# off; the raw OSError the test expected is now the named refusal.
def test_item5_fstat_error_after_lockf_leaks_a_lock_nobody_knows_about(tmp_path, monkeypatch):
    folder = _folder(tmp_path)
    real_fstat, n = os.fstat, []

    def fstat(fd, *a, **k):
        n.append(1)
        if len(n) == 1:                           # the first fstat of the take (after lockf)
            raise OSError(errno.EIO, "injected EIO")
        return real_fstat(fd, *a, **k)
    monkeypatch.setattr(os, "fstat", fstat)
    with pytest.raises(L.CheckpointLockStorageError, match="EIO"):      # [s424a] named
        L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
    monkeypatch.undo()
    assert L.held_checkpoint_folders() == ()        # the module believes it holds nothing
    other = _try_take(folder)
    # measured on s414a: 'BUSY ... held by another live process: pid <this pytest pid> ...'
    assert other == "TAKEN", f"the failed take left the lock held: {other[:160]}"


# ----------------------------------------------------------------------------- item 6 (gap 2)
@pytest.mark.parametrize("code", ["EIO", "ESTALE", "ENOMEM", "EACCES", "ELOOP", "ENAMETOOLONG"])
def test_item6_a_failed_stat_at_a_retake_never_releases_the_lock(tmp_path, monkeypatch, code):
    """HELD for every non-vanishing errno: the entry, its fd and the lock stay; the re-take
    refuses naming the storage error (check ii); a real second process is BUSY."""
    folder = _folder(tmp_path)
    L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh-before-partitions")
    lock_path = os.path.join(os.path.realpath(folder), L.CHECKPOINT_LOCK_NAME)
    real_stat, num = os.stat, getattr(errno, code)

    def stat(p, *a, **k):
        if os.fspath(p) == lock_path:
            raise OSError(num, f"injected {code}")
        return real_stat(p, *a, **k)
    monkeypatch.setattr(os, "stat", stat)
    with pytest.raises(L.CheckpointLockStorageError, match=code):
        L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
    monkeypatch.undo()
    assert os.path.realpath(folder) in L.held_checkpoint_folders()
    assert _try_take(folder).startswith("BUSY ")
    L.verify_checkpoint_folder_held(str(folder))


def test_item6_measured_transient_enoent_at_a_retake_releases_the_live_lock(tmp_path,
                                                                           monkeypatch):
    """[s424a] was a MEASUREMENT of s414a (ONE stat answering ENOENT at the n_parallel>1 re-take
    made `_forget_vanished` close the held fd and release the live lock). Now a test of the fix:
    `_forget_vanished` tests the FOLDER, so the entry and the lock stay; the re-take refuses at
    check ii (the lock file is "gone"), never reopens the file, and a real second process
    started afterwards is BUSY."""
    folder = _folder(tmp_path)
    L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh-before-partitions")
    real = os.path.realpath(folder)
    lock_path = os.path.join(real, L.CHECKPOINT_LOCK_NAME)
    real_stat, real_open, seen = os.stat, os.open, {}

    def stat(p, *a, **k):
        if os.fspath(p) == lock_path and "enoent" not in seen:
            seen["enoent"] = 1
            raise OSError(errno.ENOENT, "injected transient ENOENT")
        return real_stat(p, *a, **k)

    def op(p, flags, *a, **k):
        if os.fspath(p) == lock_path:
            seen["reopened"] = 1
        return real_open(p, flags, *a, **k)
    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(os, "open", op)
    try:
        L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
        outcome = "returned"
    except L.CheckpointFolderLockLostError as e:
        outcome = "lost: " + ("gone" if "is gone" in str(e) else str(e))
    monkeypatch.undo()
    assert (seen.get("enoent"), seen.get("reopened"), outcome) == (1, None, "lost: gone")
    assert real in L.held_checkpoint_folders()
    assert _try_take(folder).startswith("BUSY ")


# ----------------------------------------------------------------------------- item 7 (gap 3)
CHILD = textwrap.dedent("""
    import json, os, sys, time
    sys.path.insert(0, {repo!r})
    from utils import checkpoint_folder_lock as L
    folder, rep, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    L.take_checkpoint_folder_lock(folder, run_id="parent", role="fresh")
    if mode != "before-run-folder":
        L.set_run_folder(folder)
    sys.stdout.write("PARENT-PENDING-LINE\\n")   # left in the buffer (stdout is a file)
    def child_body(tag):
        held = list(L.held_checkpoint_folders())
        open(rep + "." + tag + ".pre", "w").write(json.dumps({{"held": held,
            "requires": L.folder_requires_lock(folder), "run_folder": L.run_folder()}}))
        L.guard_run_write("s418a child write")      # the guarded write of a run
        open(os.path.join(folder, "child-wrote-" + tag), "w").write("x")   # reached = no stop
        os._exit(0)
    if mode == "before-run-folder":
        pid = os.fork()
        if pid == 0:
            L.set_run_folder(None)
            child_body("c")
        L.set_run_folder(folder)
    elif mode == "exec":
        pid = os.fork()
        if pid == 0:
            os.execv(sys.executable, [sys.executable, "-c",
                "import sys,json,os; sys.path.insert(0, %r); "
                "from utils import checkpoint_folder_lock as L; "
                "json.dump({{'requires': L.folder_requires_lock(%r), 'run_folder': L.run_folder(),"
                " 'held': list(L.held_checkpoint_folders())}}, open(%r, 'w'))"
                % ({repo!r}, folder, rep + '.c.pre')])
    elif mode == "grandchild":
        pid = os.fork()
        if pid == 0:
            g = os.fork()
            if g == 0:
                child_body("g")
            _p, st = os.waitpid(g, 0)
            open(rep + ".g.rc", "w").write(str(os.waitstatus_to_exitcode(st)))
            os._exit(0)
    else:
        pid = os.fork()
        if pid == 0:
            child_body("c")
    _p, st = os.waitpid(pid, 0)
    out = {{"child_rc": os.waitstatus_to_exitcode(st)}}
    try:
        L.verify_checkpoint_folder_held(folder)
        out["parent_still_holds"] = True
    except L.CheckpointFolderLockError as e:
        out["parent_still_holds"] = str(e)
    json.dump(out, open(rep, "w"))
    sys.stdout.flush()
""")


def _fork_case(tmp_path, mode):
    folder = _folder(tmp_path)
    folder.parent.mkdir(parents=True, exist_ok=True)
    script = tmp_path / "parent.py"
    script.write_text(CHILD.format(repo=str(REPO)))
    rep = str(tmp_path / "rep.json")
    out = tmp_path / "parent.out"
    with open(out, "w") as fh:
        r = subprocess.run([PY, str(script), str(folder), rep, mode], stdout=fh,
                           stderr=subprocess.PIPE, text=True, timeout=60)
    res = json.loads(Path(rep).read_text())
    pre = {}
    for tag in ("c", "g"):
        p = Path(rep + f".{tag}.pre")
        if p.exists():
            pre[tag] = json.loads(p.read_text())
    return r, res, pre, folder, out.read_text(), r.stderr


def test_item7_forked_child_after_the_run_folder_is_named_stops_at_a_guarded_write(tmp_path):
    """HELD. A child forked after the take and after set_run_folder holds nothing, its guarded
    write ends it (rc 1, REFUSED ... check i), it writes nothing, and the parent still holds."""
    r, res, pre, folder, out, err = _fork_case(tmp_path, "child")
    assert pre["c"]["held"] == [] and pre["c"]["requires"] is True
    assert res == {"child_rc": 1, "parent_still_holds": True}, res
    assert not list(folder.glob("child-wrote-*"))
    assert "s418a child write: REFUSED B148_CAUSE=checkpoint_folder_lock_lost" in err
    assert "(check i)" in err


def test_item7_grandchild_stops_too(tmp_path):
    """HELD. A grandchild (fork of a fork) inherits the same state and stops the same way."""
    r, res, pre, folder, out, err = _fork_case(tmp_path, "grandchild")
    assert pre["g"]["held"] == []
    assert (tmp_path / "rep.json.g.rc").read_text() == "1"
    assert res["parent_still_holds"] is True
    assert not list(folder.glob("child-wrote-*"))


def test_item7_measured_a_child_forked_before_set_run_folder_is_not_checked(tmp_path):
    """MEASUREMENT (ALREADY RECORDED: s411a item 7 / READY_s414a 'For the owner' 3, the
    n_parallel>1 partition phase is unchecked). A child forked between the take and
    set_run_folder (where the O2 partition children are forked, WOIF:3282-3292 then :3741) has no
    run folder: its guard_run_write checks nothing and its write lands in the folder the parent
    holds. `folder_requires_lock` is True in it: only the flush would stop it."""
    r, res, pre, folder, out, err = _fork_case(tmp_path, "before-run-folder")
    assert pre["c"]["run_folder"] is None and pre["c"]["requires"] is True
    assert res["child_rc"] == 0
    assert [p.name for p in folder.glob("child-wrote-*")] == ["child-wrote-c"]


def test_item7_measured_an_execd_child_starts_with_nothing_to_check(tmp_path):
    """MEASUREMENT. A child that execs starts with an empty _TAKEN and no run folder: nothing
    would be checked in it (folder_requires_lock False). No production path execs a writer of
    the folder (READY_s409a test (a); the partition children are multiprocessing fork children).
    If multiprocessing's start method becomes 'forkserver' or 'spawn' (Python 3.14 changes the
    Linux default to forkserver; this venv is Python 3.10), partition children would be in this
    case."""
    r, res, pre, folder, out, err = _fork_case(tmp_path, "exec")
    assert pre["c"] == {"requires": False, "run_folder": None, "held": []}
    assert res["parent_still_holds"] is True


# [s424a] fixed (NIT 4: a process that did not take the folder flushes no Python buffer before
# os._exit): the mark is off.
def test_item7_a_stopped_child_does_not_duplicate_the_parents_pending_output(tmp_path):
    r, res, pre, folder, out, err = _fork_case(tmp_path, "child")
    assert res["child_rc"] == 1
    assert out.count("PARENT-PENDING-LINE") == 1, f"measured {out.count('PARENT-PENDING-LINE')}"


# ----------------------------------------------------------------------------- item 3 (exit)
EXIT = textwrap.dedent("""
    import os, sys
    sys.path.insert(0, {repo!r})
    from utils import checkpoint_folder_lock as L
    folder, how = sys.argv[1], sys.argv[2]
    L.take_checkpoint_folder_lock(folder, run_id="r", role="fresh")
    # [s424a] the loss: the lock file replaced by rename (a close no longer loses an OFD lock)
    open(os.path.join(os.path.realpath(folder), "new.lock"), "w").close()
    os.rename(os.path.join(os.path.realpath(folder), "new.lock"),
              os.path.join(os.path.realpath(folder), "checkpoint.lock"))
    print("BEFORE-STOP")
    if how == "stderr-closed":
        os.close(2)
    if how == "stdout-closed":
        sys.stdout.flush(); os.close(1)
    L.stop_unless_held(folder, where="s418a exit probe")
    print("NOT-REACHED")
""")


@pytest.mark.parametrize("how", ["pipe", "file", "stdout-closed", "stderr-closed"])
def test_item3_measured_the_refused_line_and_the_exit_status(tmp_path, how):
    """MEASUREMENT. Exit status is 1 in every case. The REFUSED line goes to fd 2 only: it is
    there with stdout a pipe, a file or closed; with fd 2 closed nothing at all says why the run
    ended (a Python traceback would be lost the same way)."""
    folder = _folder(tmp_path)
    script = tmp_path / "exit.py"
    script.write_text(EXIT.format(repo=str(REPO)))
    if how == "file":
        so, se = open(tmp_path / "o", "w"), open(tmp_path / "e", "w")
        rc = subprocess.run([PY, str(script), str(folder), how], stdout=so, stderr=se,
                            timeout=60).returncode
        so.close(); se.close()
        text = (tmp_path / "o").read_text() + (tmp_path / "e").read_text()
    else:
        r = subprocess.run([PY, str(script), str(folder), how], capture_output=True, text=True,
                           timeout=60)
        rc, text = r.returncode, r.stdout + r.stderr
    assert rc == 1
    assert "NOT-REACHED" not in text
    refused = "REFUSED B148_CAUSE=checkpoint_folder_lock_lost" in text
    assert refused is (how != "stderr-closed"), (how, text[-400:])
