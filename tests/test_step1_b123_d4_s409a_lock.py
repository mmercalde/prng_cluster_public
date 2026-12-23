"""B123 d4, row B166 (s409a; s384a's tests ported to main 59256bd): the per-checkpoint-folder
lock, its self-check, and Gemini X-B123-D3 R1 finding 5.

Owner answers 2026-12-14 13:58 (the spec):
  1 refuse at once, non-zero exit, naming the holder      -> test_d4_c_*, test_d4_d_*
  2 lock both fresh and resume runs                       -> test_d4_d_*, test_d4_o2_*
  3 hold until the process ends                           -> test_d4_e_*
  4 refuse a checkpoint root not on a local filesystem    -> test_d4_b_*
  5 a busy folder is a named B148 cause (B148 policy)      -> test_d4_item5_*
  6 Steps 2-6 readers stay lock-free                       -> test_d4_f_*
  8 the P2 flip -> tests/test_step1_b123_s370a_round.py::test_f2_closed_second_run_on_a_held_folder_is_refused
    (and the three B160 overlap probes, flipped in tests/attack_s393a, tests/attack_s397a)
Brief: a process forked (or exec'd) after the lock is taken does not keep it -> test_d4_a_*.
Owner 2026-12-18 21:45: O1 the self-check, fail closed -> test_d4_o1_*; O2 a fresh n_parallel > 1
run is locked before its partition phase -> test_d4_o2_*.
CLAUDE.md rule 9: checkpoint.lock changes nothing recovery, the purge or a hash step reads ->
test_d4_hash_*.
Finding 5: two writers at one row number never share a temporary file nor install damaged JSON
-> test_d4_finding5_*.

Second processes are real (tests/b123_d4_lock_probe.py run with the venv's python). Every
in-process lock taken here is on a pytest tmp folder. CPU only, no network. Nothing here measures
hit rate.
"""
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import test_step1_b123_published_trial_config as base   # noqa: E402
from test_step1_b123_published_trial_config import root, A, B   # noqa: E402,F401
from utils import checkpoint_folder_lock as L          # noqa: E402

wob, wif, rf = base.wob, base.wif, base.rf
PROBE = str(HERE / "b123_d4_lock_probe.py")
PY = sys.executable


def _probe(*args, timeout=180):
    return subprocess.run([PY, PROBE, *map(str, args)], capture_output=True, text=True,
                          timeout=timeout, cwd=str(REPO))


def _spawn(*args):
    return subprocess.Popen([PY, PROBE, *map(str, args)], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, cwd=str(REPO))


def _spawn_run(log, *args):
    """A long `run` probe: its output goes to `log` (a pipe nobody reads could fill and stall)."""
    fh = open(log, "w")
    return subprocess.Popen([PY, PROBE, "run", *map(str, args)], stdout=fh,
                            stderr=subprocess.STDOUT, text=True, cwd=str(REPO))


def _wait_file(p, proc=None, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        if Path(p).exists() and Path(p).stat().st_size:
            return
        if proc is not None and proc.poll() is not None:
            out = (proc.stdout.read()[-2000:] + proc.stderr.read()[-3000:]) if proc.stdout \
                else f"see {proc.args}"
            raise AssertionError(f"probe ended early rc={proc.returncode}: {out}")
        time.sleep(0.05)
    raise AssertionError(f"timeout waiting for {p}")


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _kill(*pids):
    for p in pids:
        try:
            os.kill(p, signal.SIGKILL)
        except (ProcessLookupError, TypeError):
            pass


def _tree_bytes(*folders):
    """sha256 of every file under `folders`. Read from a process that does NOT hold the lock of
    any folder read here (s409a/s414a: closing an fd of a lock file dropped a POSIX lock of its own
    process; [s424a] the OFD lock is not dropped by such a close, and the rule is kept anyway)."""
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for f in folders for p in sorted(Path(f).rglob("*")) if p.is_file()}


def _ckdir(ckpt_root, run_id):
    return Path(ckpt_root) / ".s172_checkpoint" / run_id


def _ran(stdout):
    return json.loads(stdout.split("RAN ", 1)[1].splitlines()[0])


# ==================================================================== (a) fork and exec
def test_d4_a_forked_and_execd_children_do_not_keep_the_lock(tmp_path):
    """A real holder process takes the lock, then fork()s a child that keeps the inherited fd open
    and sleeps, and fork()+exec()s a python that reports whether it has the fd. The holder then
    exits. While the forked child is still alive and still has the fd, a new process takes the
    lock. The exec'd program never had the fd (O_CLOEXEC). [s424a] Mechanism: the lock is an OFD
    lock, which a forked child would share; the at-fork hook closes the child's copy before any
    child code runs, so the child lives on WITHOUT the fd (s409a: with the fd open, under the
    POSIX lock that a child does not share)."""
    d = tmp_path / "ckpt" / ".s172_checkpoint" / "ck"
    rep = tmp_path / "exec.json"
    h = _spawn("hold", "--dir", d, "--run-id", "ck", "--fork-child-sleep", 60,
               "--exec-report", rep, "--hold", 3)
    info = json.loads(h.stdout.readline())
    kids = [info["fork_child"], info["exec_child"]]
    try:
        busy = _probe("try", "--dir", d, "--run-id", "other")
        assert busy.stdout.startswith("BUSY ") and f"pid {info['pid']} " in busy.stdout, busy
        assert json.loads(rep.read_text())["fd_open"] is False      # exec: no fd at all
        h.wait(timeout=30)                                          # the holder has exited
        assert h.returncode == 0 and not _alive(info["pid"])
        assert _alive(info["fork_child"])                           # the forked child lives on
        fds = os.listdir(f"/proc/{info['fork_child']}/fd")
        # [s424a] ... WITHOUT any fd of the lock file (the at-fork hook closed its copy)
        assert not [n for n in fds if os.readlink(f"/proc/{info['fork_child']}/fd/{n}").endswith(
            L.CHECKPOINT_LOCK_NAME)], fds
        got = _probe("try", "--dir", d, "--run-id", "next")
        assert got.stdout.strip() == "TAKEN", got                   # and does not block it
    finally:
        _kill(*kids)


def test_d4_a_forked_child_never_believes_it_holds_its_parents_lock(tmp_path):
    """s409a (not in s384a). A child forked after the take inherits the module's `_HELD` table.
    It must not reuse its parent's entry: it lists no held folder, its self-check fails closed
    (check i), and its own take is refused naming the parent, which still holds the lock."""
    d = tmp_path / "ckpt" / ".s172_checkpoint" / "ck"
    rep = tmp_path / "child.json"
    h = _spawn("hold", "--dir", d, "--run-id", "ck", "--fork-child-check", rep, "--hold", 30)
    info = json.loads(h.stdout.readline())
    try:
        got = json.loads(rep.read_text())
        assert got["held_before"] == []
        assert got["verify"]["held"] is False
        assert "is not that process" in got["verify"]["error"]       # [s424a] names the taker
        assert "(check i)" in got["verify"]["error"]
        assert got["take"].startswith(f"BUSY REFUSED B148_CAUSE={L.B148_CAUSE_CHECKPOINT_FOLDER_BUSY}")
        assert f"pid {info['pid']} is alive with the recorded start time" in got["take"]
        busy = _probe("try", "--dir", d, "--run-id", "other")      # the parent still holds it
        assert busy.stdout.startswith("BUSY ") and f"pid {info['pid']} " in busy.stdout, busy
    finally:
        _kill(info["pid"])
        h.wait()


# ==================================================================== (b) non-local root
NFS_MOUNTINFO = ("22 1 8:2 / / rw,relatime shared:1 - ext4 /dev/sda2 rw\n"
                 "99 22 0:55 / {root} rw,relatime shared:9 - nfs4 server:/export rw,vers=4.2\n")


@pytest.mark.parametrize("fstype, ok", [("nfs4", False), ("nfs", False), ("cifs", False),
                                         ("smb3", False), ("fuse.sshfs", False), ("9p", False),
                                         ("ceph", False), ("overlay", False), ("ext4", True),
                                         ("xfs", True), ("tmpfs", True), ("btrfs", True)])
def test_d4_b_filesystem_type_decides(tmp_path, fstype, ok):
    text = NFS_MOUNTINFO.replace("nfs4", fstype).format(root=tmp_path)
    if ok:
        assert L.require_local_filesystem(str(tmp_path), mountinfo_text=text) == fstype
    else:
        with pytest.raises(L.CheckpointRootNotLocalError) as e:
            L.require_local_filesystem(str(tmp_path), mountinfo_text=text)
        assert f"REFUSED B148_CAUSE={L.B148_CAUSE_CHECKPOINT_ROOT_NOT_LOCAL}" in str(e.value)
        assert fstype in str(e.value) and "no override" in str(e.value)


def test_d4_b_unreadable_or_unmatched_mountinfo_refuses(tmp_path, monkeypatch):
    with pytest.raises(L.CheckpointRootNotLocalError):
        L.require_local_filesystem(str(tmp_path), mountinfo_text="garbage\n")

    def boom():
        raise OSError("no /proc")
    monkeypatch.setattr(L, "read_mountinfo", boom)
    with pytest.raises(L.CheckpointRootNotLocalError) as e:
        L.require_local_filesystem(str(tmp_path))
    assert "UNKNOWN" in str(e.value)


def test_d4_b_mount_path_escapes_and_longest_match():
    text = ("1 0 8:2 / / rw - ext4 /dev/sda2 rw\n"
            "2 1 0:5 / /mnt/my\\040share rw - cifs //h/s rw\n"
            "3 1 0:6 / /mnt/my rw - ext4 /dev/sdb rw\n")
    assert L.filesystem_of("/mnt/my share/x", text) == ("cifs", "/mnt/my share")
    assert L.filesystem_of("/mnt/my/x", text) == ("ext4", "/mnt/my")
    assert L.filesystem_of("/mnt/myx", text) == ("ext4", "/")


def test_d4_b_non_local_root_refuses_to_start(tmp_path):
    """Owner item 4, required test. A real Step 1 run whose checkpoint root reads as nfs4 (the
    mountinfo text handed to the check; no real network mount): non-zero exit, the reason named,
    no checkpoint folder made, no trial run. Both id forms (legacy and B160)."""
    for modern in (False, True):
        ck = tmp_path / f"ckpt{int(modern)}"
        mi = tmp_path / "mountinfo"
        mi.write_text(NFS_MOUNTINFO.format(root=tmp_path))
        r = _probe("run", "--tmp", tmp_path / f"t{int(modern)}", "--ckpt-root", ck,
                   "--run-id", "ck", "--mountinfo", mi, *(["--modern"] if modern else []))
        assert r.returncode != 0, r.stdout[-2000:]
        assert f"REFUSED B148_CAUSE={L.B148_CAUSE_CHECKPOINT_ROOT_NOT_LOCAL}" in r.stderr
        assert "nfs4" in r.stderr and "RAN " not in r.stdout
        assert not (ck / ".s172_checkpoint").exists() or not any(
            (ck / ".s172_checkpoint").iterdir())


def test_d4_b_no_override_exists():
    """Answer 4: no override. The module reads no environment variable and takes no override
    argument; no Step 1 command-line option or environment name offers one."""
    src = Path(L.__file__).read_text()
    assert "os.environ" not in src and "getenv" not in src
    import inspect
    assert set(inspect.signature(L.require_local_filesystem).parameters) == {
        "folder", "mountinfo_text"}
    for f in ("window_optimizer.py", "window_optimizer_integration_final.py",
              "window_optimizer_bayesian.py"):
        text = (REPO / f).read_text()
        assert not re.search(r"add_argument\(\s*['\"]--[^'\"]*(non.?local|nfs|remote.?check|"
                             r"allow.?(remote|network)|skip.?(local|lock))", text, re.I), f
        assert not re.search(r"CHECKPOINT_(ALLOW|SKIP|NO)_?(LOCK|LOCAL|REMOTE)", text), f


# ==================================================================== (c) names the holder
def test_d4_c_refusal_names_the_holder(tmp_path):
    d = tmp_path / "ckpt" / ".s172_checkpoint" / "ck"
    h = _spawn("hold", "--dir", d, "--run-id", "holder-run-7", "--hold", 60)
    info = json.loads(h.stdout.readline())
    try:
        with pytest.raises(L.CheckpointFolderBusyError) as e:
            wif._take_checkpoint_folder_lock(str(d), run_id="ck", role="resume")
        msg = str(e.value)
        assert msg.startswith(f"REFUSED B148_CAUSE={L.B148_CAUSE_CHECKPOINT_FOLDER_BUSY}:"), msg
        assert f"pid {info['pid']} is alive with the recorded start time" in msg
        assert '"run_id": "holder-run-7"' in msg and f'"pid": {info["pid"]}' in msg
        assert f'"host": "{os.uname().nodename}"' in msg
        assert "nonce" not in msg
        assert e.value.cause == L.B148_CAUSE_CHECKPOINT_FOLDER_BUSY
        assert str(d) not in L.held_checkpoint_folders()
    finally:
        _kill(info["pid"])
        h.wait()


# ==================================================================== (d) fresh and resume
@pytest.mark.parametrize("kind", ["fresh", "resume"])
def test_d4_d_fresh_and_resume_runs_both_lock(tmp_path, kind):
    """B160 ids. Run A (a real process) runs and stays alive; run B (a real process) on A's
    checkpoint folder is refused at once with a non-zero exit, naming A, and leaves the folder's
    and the studies' bytes unchanged.
    Fresh: A is a fresh run (folder `ck--step1_<hex>`, locked at its start); B resumes it by its
    exact id. (Two fresh runs never share a folder under B160: each mints its own id.)
    Resume: P0 crashes leaving `ck--step1_<hex>`; A resumes it by the label `ck`; B does too."""
    ck = tmp_path / "ckpt"
    t = tmp_path / "t"
    res = []
    if kind == "resume":
        p0 = _probe("run", "--modern", "--tmp", t, "--ckpt-root", ck, "--run-id", "ck",
                    "--checkpoint-only", "--params", "B", "--bidi", 3)
        assert p0.returncode == 0, p0.stderr[-3000:]
        res = ["--resume-study", _ran(p0.stdout)["studies"][0], "--resume-checkpoint", "ck"]
    ready = tmp_path / "a.ready"
    a = _spawn_run(tmp_path / "a.log", "--modern", "--tmp", t, "--ckpt-root", ck,
                   "--run-id", "ck", "--checkpoint-only", "--hold-after", 90, "--ready", ready,
                   *res)
    try:
        _wait_file(ready, a)
        ran = json.loads(ready.read_text())
        a_pid = ran["pid"]
        folders = list((ck / ".s172_checkpoint").iterdir())
        assert len(folders) == 1 and folders[0].name.startswith("ck--step1_"), folders
        folder = folders[0]
        assert ran["held"] == [str(folder.resolve())]
        study = ran["studies"][0] if kind == "fresh" else res[1]
        before = _tree_bytes(folder, t / "optuna_studies")
        b = _probe("run", "--modern", "--tmp", t, "--ckpt-root", ck, "--run-id", "ck",
                   "--params", "A", "--resume-study", study,
                   "--resume-checkpoint", folder.name if kind == "fresh" else "ck")
        assert b.returncode != 0, b.stdout[-2000:]
        assert f"REFUSED B148_CAUSE={L.B148_CAUSE_CHECKPOINT_FOLDER_BUSY}" in b.stderr, \
            b.stderr[-3000:]
        assert f"pid {a_pid} is alive with the recorded start time" in b.stderr
        assert "it is not retried" in b.stderr and "RAN " not in b.stdout
        assert _tree_bytes(folder, t / "optuna_studies") == before
        assert [p.name for p in (ck / ".s172_checkpoint").iterdir()] == [folder.name]
    finally:
        _kill(a.pid)
        a.wait()


# ==================================================================== (e) held until exit
def test_d4_e_lock_held_until_the_process_ends(tmp_path):
    """A real run completes and publishes, then its process stays alive: the folder stays locked
    after the run returned. It is SIGKILLed (no clean-up runs): the folder is free at once, no
    stale lock, no cleaning step."""
    ck = tmp_path / "ckpt"
    ready = tmp_path / "a.ready"
    a = _spawn_run(tmp_path / "a.log", "--modern", "--tmp", tmp_path / "t", "--ckpt-root", ck,
                   "--run-id", "ck", "--hold-after", 90, "--ready", ready)
    try:
        _wait_file(ready, a)
        ran = json.loads(ready.read_text())
        a_pid = ran["pid"]
        assert ran["published_generation_id"]
        d, = [Path(p) for p in ran["held"]]
        assert d.parent == (ck / ".s172_checkpoint").resolve()
        busy = _probe("try", "--dir", d, "--run-id", "later")
        assert busy.stdout.startswith("BUSY ") and f"pid {a_pid} " in busy.stdout, busy
        os.kill(a_pid, signal.SIGKILL)
        a.wait(timeout=30)
        got = _probe("try", "--dir", d, "--run-id", "later")
        assert got.stdout.strip() == "TAKEN", got
    finally:
        _kill(a.pid)


# ==================================================================== (f) readers lock-free
def test_d4_f_reader_reads_with_the_lock_held_and_takes_no_lock(tmp_path, monkeypatch):
    """A run publishes from checkpoint 'ck' (a real process, which then exits); another real
    process holds the folder. The Steps 2-6 reader (`describe_published_generation`) reads the
    published rows and their settings with the lock held, and takes, tries or opens no lock."""
    ck = tmp_path / "ckpt"
    t = tmp_path / "t"
    p0 = _probe("run", "--tmp", t, "--ckpt-root", ck, "--run-id", "ck")
    assert p0.returncode == 0, p0.stderr[-3000:]
    h = _spawn("hold", "--dir", _ckdir(ck, "ck"), "--run-id", "holder", "--hold", 60)
    info = json.loads(h.stdout.readline())
    calls = []
    import fcntl
    # [s424a] the OFD lock call goes through fcntl.fcntl: watched too
    for mod, name in ((fcntl, "lockf"), (fcntl, "flock"), (fcntl, "fcntl"),
                      (L, "take_checkpoint_folder_lock"), (L, "_ofd_setlk"),
                      (L, "verify_checkpoint_folder_held"),
                      (wif, "_take_checkpoint_folder_lock")):
        real = getattr(mod, name)
        monkeypatch.setattr(mod, name, lambda *a, _n=name, _r=real, **k: (calls.append(_n),
                                                                           _r(*a, **k))[1])
    real_open = os.open
    monkeypatch.setattr(os, "open", lambda p, *a, **k: (calls.append(("open", str(p)))
                                                        if str(p).endswith(L.CHECKPOINT_LOCK_NAME)
                                                        else None, real_open(p, *a, **k))[1])
    try:
        monkeypatch.chdir(t)
        monkeypatch.setenv("PRNG_CHECKPOINT_ROOT", str(ck))
        monkeypatch.setattr(wob, "_OPTUNA_STORAGE_BASE", str(t))
        got = wob.describe_published_generation()
        assert got["published_trials"], got
        assert {e["settings_source"] for e in got["published_trials"]} == {"settings_file"}
        assert calls == [], calls
        assert str(_ckdir(ck, "ck")) not in L.held_checkpoint_folders()
    finally:
        _kill(info["pid"])
        h.wait()


# ==================================================================== item 5: WATCHER
def test_d4_item5_watcher_escalates_a_busy_folder_never_retries(tmp_path):
    """The refusal's own output, as WATCHER's run_step returns a non-zero Step 1 (success False,
    return_code, reason_lines), is graded `escalate` by the explicit-step-failure branch of
    `evaluate_results`, never `retry`, and the reason lines carry the named B148 cause."""
    import agents.watcher_agent as W
    d = tmp_path / "ckpt" / ".s172_checkpoint" / "ck"
    h = _spawn("hold", "--dir", d, "--run-id", "holder", "--hold", 60)
    info = json.loads(h.stdout.readline())
    try:
        b = _probe("run", "--tmp", tmp_path / "t", "--ckpt-root", tmp_path / "ckpt",
                   "--run-id", "ck")
    finally:
        _kill(info["pid"])
        h.wait()
    assert b.returncode != 0
    lines = W.step_reason_lines(b.stdout + "\n" + b.stderr)
    assert any(f"B148_CAUSE={L.B148_CAUSE_CHECKPOINT_FOLDER_BUSY}" in x for x in lines), lines
    agent = W.WatcherAgent.__new__(W.WatcherAgent)
    agent.config = W.WatcherConfig(use_llm=False, manifests_dir=str(REPO / "agent_manifests"))
    agent.history, agent.retry_counts = None, {}
    dec, _ = agent.evaluate_results(1, {"success": False, "return_code": b.returncode,
                                        "error": "", "reason_lines": lines}, 1)
    assert (dec.recommended_action, dec.parse_method) == ("escalate", "step_failed")
    assert agent.retry_counts == {}
    assert L.B148_ESCALATE_NEVER_RETRY_CAUSES == {L.B148_CAUSE_CHECKPOINT_FOLDER_BUSY,
                                                  L.B148_CAUSE_CHECKPOINT_ROOT_NOT_LOCAL,
                                                  L.B148_CAUSE_CHECKPOINT_FOLDER_LOCK_LOST,
                                                  # [s414a, gap 1] NEW cause, for the owner
                                                  L.B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR,
                                                  # [s424a] NEW cause, for the owner
                                                  L.B148_CAUSE_CHECKPOINT_LOCK_UNSUPPORTED}


# ==================================================================== O1: the self-check
def test_d4_o1_lock_lost_by_a_close_in_the_holder_is_detected(tmp_path):
    """[s424a: the defect this pinned is gone by construction; now a test of the fix] The POSIX
    hazard, real: the holding process opens and closes a second fd of checkpoint.lock. Under
    s409a/s414a that silently dropped its lock (check iii caught it). The OFD lock is NOT dropped:
    the self-check passes and another process is BUSY."""
    d = tmp_path / "ckpt" / ".s172_checkpoint" / "ck"
    rep = tmp_path / "verify.json"
    h = _spawn("hold", "--dir", d, "--run-id", "ck", "--drop-by-close", "--verify-report", rep,
               "--hold", 30)
    info = json.loads(h.stdout.readline())
    try:
        assert info["dropped"] is True
        _wait_file(rep, h)
        got = json.loads(rep.read_text())
        assert got == {"held": True}, got
        t = _probe("try", "--dir", d, "--run-id", "other")
        assert t.stdout.startswith("BUSY ") and f"pid {info['pid']} " in t.stdout, t
    finally:
        _kill(info["pid"])
        h.wait()


def test_d4_o1_another_process_took_and_released_in_between(tmp_path):
    """Owner O1: 'what happens if another process took and released the lock in between'. [s424a]
    With the OFD lock another process can take the folder only after the lock file was replaced
    (a hand action or a deliberate lock-break). H takes; checkpoint.lock is replaced; X takes the
    new file (writing its holder record) and exits, releasing it. H's self-check fails closed at
    check ii (the path is no longer H's inode), after X has gone as well as while X held it."""
    d = tmp_path / "ckpt" / ".s172_checkpoint" / "ck"
    rep, go = tmp_path / "verify.json", tmp_path / "go"
    h = _spawn("hold", "--dir", d, "--run-id", "ck", "--replace-lock-file", "--verify-after", go,
               "--verify-report", rep, "--hold", 30)
    info = json.loads(h.stdout.readline())
    try:
        assert info["replaced"] is True
        x = _probe("try", "--dir", d, "--run-id", "intruder-x")
        assert x.stdout.strip() == "TAKEN", x                       # X took it, and has exited
        go.write_text("1")
        _wait_file(rep, h)
        got = json.loads(rep.read_text())
        assert got["held"] is False
        assert got["error"].startswith(
            f"REFUSED B148_CAUSE={L.B148_CAUSE_CHECKPOINT_FOLDER_LOCK_LOST}:")
        assert "replaced by another file" in got["error"] and "(check ii)" in got["error"], got
    finally:
        _kill(info["pid"])
        h.wait()


def test_d4_o1_unit_checks(tmp_path, monkeypatch):
    """Check i (never taken), check ii (the held fd closed behind the module's back; the lock
    file replaced by another file). [s424a] s414a's check iii (/proc/locks) and its parser are
    removed with the POSIX lock."""
    d = tmp_path / "ckpt" / ".s172_checkpoint" / "u"
    with pytest.raises(L.CheckpointFolderLockLostError, match=r"never took it \(check i\)"):
        L.verify_checkpoint_folder_held(str(d))
    L.take_checkpoint_folder_lock(str(d), run_id="u", role="unit")
    L.verify_checkpoint_folder_held(str(d))                         # held: passes
    assert not hasattr(L, "read_proc_locks") and not hasattr(L, "_kernel_lists_my_lock")
    # check ii: the held fd closed by foreign code (EBADF), and its number reused by another file
    (key, (fd, _r, _p)), = [(k, v) for k, v in L._HELD.items() if v[1] == os.path.realpath(d)]
    os.close(fd)
    with pytest.raises(L.CheckpointFolderLockLostError, match=r"is closed .*\(check ii\)"):
        L.verify_checkpoint_folder_held(str(d))
    other = os.open(str(tmp_path / "other-file"), os.O_RDWR | os.O_CREAT)
    try:
        if other == fd:
            with pytest.raises(L.CheckpointFolderLockLostError, match=r"now another file"):
                L.verify_checkpoint_folder_held(str(d))
    finally:
        os.close(other)
        L._HELD.pop(key, None)
    # check ii: the lock file replaced by another file (a new inode at the path)
    e = tmp_path / "ckpt" / ".s172_checkpoint" / "v"
    L.take_checkpoint_folder_lock(str(e), run_id="v", role="unit")
    keep = e / "keep"
    os.link(e / L.CHECKPOINT_LOCK_NAME, keep)                       # the old inode stays alive
    (e / "new").write_text("x")
    os.replace(e / "new", e / L.CHECKPOINT_LOCK_NAME)
    with pytest.raises(L.CheckpointFolderLockLostError, match=r"replaced by another file"):
        L.verify_checkpoint_folder_held(str(e))


def _close_held_fd(folder):
    """[s424a] A loss in this process: the held fd closed behind the module's back (foreign code
    closing a wrong fd). The OFD lock goes with it; check ii sees the closed fd."""
    real = os.path.realpath(folder)
    fd, = [v[0] for v in L._HELD.values() if v[1] == real]
    os.close(fd)


# ============================================ s414a, P1 option B: a lost lock writes nothing more
def _snapshot(*tops):
    """sha256 of every file under `tops`, checkpoint.lock excepted (the probe's own rule)."""
    return {str(q): hashlib.sha256(q.read_bytes()).hexdigest()
            for top in tops for q in sorted(Path(top).rglob("*"))
            if q.is_file() and q.name != L.CHECKPOINT_LOCK_NAME}


def _lose_run(tmp_path, point, *extra, resume=()):
    """A real Step 1 run (tests/b123_d4_lock_probe.py `run --lose-at`) that loses its folder's
    lock at `point`; a real second process takes the folder at that moment and keeps it.
    Returns (completed process, report written at the loss, snapshot after the run ended)."""
    t, ck, rep = tmp_path / "t", tmp_path / "ckpt", tmp_path / f"loss_{point}.json"
    r = _probe("run", "--modern", "--tmp", t, "--ckpt-root", ck, "--run-id", "ck",
               "--lose-at", point, "--lose-report", rep, *extra, *resume, timeout=300)
    assert rep.exists(), (r.returncode, r.stdout[-3000:], r.stderr[-3000:])
    return r, json.loads(rep.read_text()), _snapshot(t, ck)


def _assert_stopped_writing_nothing(r, report, after, where):
    """The owner's outcome (2026-12-19 08:49, P1): after the loss the run wrote NOTHING (every file
    under the run's working folder, i.e. the study database, prng_analysis.db with the trial
    history and the search ledger, optimal_window_config.json, bidirectional_survivors.json, the
    diagnostics and the publication, and every file of the checkpoint folder: byte-identical to
    the moment of the loss); it ended non-zero with the B148 cause, at the guard named `where`;
    and the second process held the folder throughout."""
    out = r.stdout + "\n" + r.stderr
    try:
        assert report["x_line"] == "TAKEN", report["x_line"]
        assert r.returncode == L.LOCK_LOST_EXIT_CODE, (r.returncode, out[-3000:])
        assert "RAN " not in r.stdout
        refused = [x for x in out.splitlines() if "REFUSED B148_CAUSE=" in x]
        assert len(refused) == 1, refused
        assert refused[0].startswith(
            f"[B123-D4-LOCK] {where}: REFUSED B148_CAUSE={L.B148_CAUSE_CHECKPOINT_FOLDER_LOCK_LOST}:"), \
            refused
        assert after == report["snapshot"], sorted(
            k for k in set(after) | set(report["snapshot"])
            if after.get(k) != report["snapshot"].get(k))
        assert _alive(report["x_pid"])                     # the second process holds it still
        held = json.loads((Path(report["folder"]) / L.CHECKPOINT_LOCK_NAME).read_text())
        assert held["run_id"] == "X-second-process" and held["pid"] == report["x_pid"]
    finally:
        _kill(report["x_pid"])


#: (loss point, probe options, the guarded write the run stops at)
P1_POINTS = [
    ("after-run-folder", (), "Optuna create_study"),
    ("before-trial-start", ("--two-trials",), "trial start"),
    ("after-trial-start", (), "row binding"),
    ("before-sieve", (), "checkpoint flush"),
    ("in-sieve", (), "checkpoint flush"),
    ("after-flush-1", (), "Optuna storage set_trial_user_attr"),
    ("after-tell", (), "trial-end optimal_window_config.json"),
    ("after-flush-2", (), "trial-end trial history (prng_analysis.db)"),
    ("after-flush-2", ("--survivors",), "trial-end bidirectional_survivors.json"),
    ("between-trials", ("--two-trials",), "Optuna storage set_trial_state_values"),
    ("after-trials", (), "end of study.optimize"),
    ("after-finalize", (), "end of trials"),
    ("after-finalizer-input", (), "diagnostics"),
    ("after-diagnostics", (), "credit gate"),
    ("before-publication", (), "publication"),
]


@pytest.mark.parametrize("point, extra, where", P1_POINTS,
                         ids=[f"{p}{'+' + e[0][2:] if e else ''}" for p, e, _w in P1_POINTS])
def test_s414a_p1_a_lost_lock_stops_the_run_before_its_next_write(tmp_path, point, extra, where):
    """[s414a; owner 2026-12-19 08:49, P1 option B, judged by outcome] The loss at each point of a
    trial (before the sieve, in the sieve before the first flush, between the trial's flushes,
    after its last flush and before the trial-end writes, between trials) and of the run around
    it. Real run process, real second process; bytes of every file before the loss and after the
    run ended."""
    r, report, after = _lose_run(tmp_path, point, *extra)
    _assert_stopped_writing_nothing(r, report, after, where)


def test_s414a_p1_resume_lost_before_its_checkpoint_record_writes_nothing(tmp_path):
    """A B160 resume writes its repaired pair and provenance into the folder after the study
    checks (`persist_checkpoint_resume`); a loss before that is stopped before it, the folder
    untouched. [s550a, Beta R5 Q5] The stop is now one check earlier: the check before the
    resume candidate study is opened (WOB, 'Optuna resume candidate open')."""
    t, ck = tmp_path / "t", tmp_path / "ckpt"
    p0 = _probe("run", "--modern", "--tmp", t, "--ckpt-root", ck, "--run-id", "ck",
                "--checkpoint-only", "--params", "B", "--bidi", 3)
    assert p0.returncode == 0, p0.stderr[-3000:]
    res = ("--resume-study", _ran(p0.stdout)["studies"][0], "--resume-checkpoint", "ck")
    r, report, after = _lose_run(tmp_path, "after-run-folder", resume=res)
    _assert_stopped_writing_nothing(r, report, after, "Optuna resume candidate open")


def test_s414a_p1_search_chunk_lost_between_trials_writes_nothing_in_the_ledger(tmp_path):
    """With step1_search_id set (a search opened in the run's own ledger, prng_analysis.db): the
    chunk-open of trial 0 is in the ledger before the loss; after a loss between the trials the
    ledger (and every other file) is byte-identical when the run has ended: no second chunk
    event, no non-certifying record (`record_uncredited`), no coverage or link."""
    import sqlite3
    r, report, after = _lose_run(tmp_path, "between-trials", "--two-trials", "--search")
    db = tmp_path / "t" / "prng_analysis.db"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        from utils import step1_search_ledger as SL
        tables = (SL.T_SEARCH, SL.T_EVENT, SL.T_CHUNK, SL.T_LINK, SL.T_UNCREDITED, SL.T_PENDING,
                  "step1_trial_history")
        rows = {n: con.execute(f"SELECT COUNT(*) FROM {n}").fetchone()[0] for n in tables}
    finally:
        con.close()
    print("S414A_LEDGER_ROWS", json.dumps(rows, sort_keys=True))
    # the ledger was exercised before the loss (the search opened, trial 0's chunk-open, trial 0
    # in the trial history) and holds nothing written after it (no uncredited record, link,
    # pending link, second trial)
    assert rows == {SL.T_SEARCH: 1, SL.T_EVENT: 1, SL.T_CHUNK: 1, SL.T_LINK: 0,
                    SL.T_UNCREDITED: 0, SL.T_PENDING: 0, "step1_trial_history": 1}, rows
    _assert_stopped_writing_nothing(r, report, after, "Optuna storage set_trial_state_values")


@pytest.mark.parametrize("where", ["trial start", "publication"])
def test_d4_o1_a_run_that_loses_its_lock_stops_and_publishes_nothing(tmp_path, where):
    """[s409a; s414a: now a REAL run process, because a lost lock ends the process] 'trial start':
    the loss comes after trial 1's Optuna ask and suggests, before its start check: trial 2
    (ordinal 2) never binds a row number nor runs its sieve. 'publication': the loss comes just
    before the publication check. Either way the run exits non-zero with the B148 cause naming
    the failed check, nothing is published, and the second process took the folder."""
    point = "before-trial-start" if where == "trial start" else "before-publication"
    extra = ("--two-trials",) if where == "trial start" else ()
    r, report, after = _lose_run(tmp_path, point, *extra)
    assert "replaced by another file" in r.stderr and "(check ii)" in r.stderr   # [s424a]
    assert report["ordinals_at_loss"] == [1]
    assert not (tmp_path / "t" / rf.ACCUMULATOR_DIRNAME / rf.CURRENT_POINTER_NAME).exists()
    _assert_stopped_writing_nothing(r, report, after, where)


# ======================================== s414a gaps 1-3 and the re-take (gap 4: X1, X3 killers)
@pytest.mark.parametrize("fails", ["pwrite_ENOSPC", "ftruncate_EIO", "fsync_EIO", "short_write"])
def test_s414a_gap1_unwritten_holder_record_refuses_naming_the_storage_error(tmp_path,
                                                                            monkeypatch, fails):
    """Gap 1: a holder record that could not be written is a storage failure: the take refuses
    with B148 cause checkpoint_lock_storage_error naming the error, gives the lock up (a real
    second process takes the folder), and is never reported as another process."""
    import errno
    folder = tmp_path / ".s172_checkpoint" / "ck"
    folder.mkdir(parents=True)
    (folder / L.CHECKPOINT_LOCK_NAME).write_text(json.dumps(
        {"pid": 4242, "run_id": "ck-previous-dead-run"}))
    name, code = {"pwrite_ENOSPC": ("pwrite", errno.ENOSPC), "ftruncate_EIO": ("ftruncate", errno.EIO),
                  "fsync_EIO": ("fsync", errno.EIO), "short_write": ("pwrite", None)}[fails]
    real = getattr(os, name)

    def boom(*a, **k):
        if code is None:
            return 3                                            # a short write
        raise OSError(code, f"injected {errno.errorcode[code]}")
    monkeypatch.setattr(os, name, boom)
    with pytest.raises(L.CheckpointLockStorageError) as e:
        L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="resume")
    monkeypatch.setattr(os, name, real)
    msg = str(e.value)
    assert msg.startswith(f"REFUSED B148_CAUSE={L.B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR}:")
    assert ("ENOSPC" if code in (None, errno.ENOSPC) else "EIO") in msg
    assert "another process" not in msg and "ck-previous-dead-run" not in msg
    assert L.B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR in L.B148_ESCALATE_NEVER_RETRY_CAUSES
    assert os.path.realpath(folder) not in L.held_checkpoint_folders()   # given up
    t = _probe("try", "--dir", folder, "--run-id", "other")
    assert t.stdout.strip() == "TAKEN", t


def test_s414a_gap2_a_failed_stat_at_a_retake_keeps_the_live_lock(tmp_path, monkeypatch):
    """Gap 2: a stat of checkpoint.lock that fails with EIO at a re-take never releases the lock:
    `_forget_vanished` keeps the entry; the re-take's self-check then refuses NAMING the storage
    error (the path cannot be read: fail closed). A real second process is BUSY throughout,
    naming this pid. Only a vanished file (ENOENT) is forgotten."""
    import errno
    folder = tmp_path / ".s172_checkpoint" / ("ck--step1_" + "0" * 32)
    L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh-before-partitions")
    try:
        lock_path = os.path.join(os.path.realpath(folder), L.CHECKPOINT_LOCK_NAME)
        real_stat = os.stat

        def stat(p, *a, **k):
            if os.fspath(p) == lock_path:
                raise OSError(errno.EIO, "injected EIO")
            return real_stat(p, *a, **k)
        monkeypatch.setattr(os, "stat", stat)
        with pytest.raises(L.CheckpointLockStorageError, match=r"EIO .*\(check ii\)"):
            L.take_checkpoint_folder_lock(str(folder), run_id="ck", role="fresh")
        monkeypatch.undo()
        assert os.path.realpath(folder) in L.held_checkpoint_folders()
        busy = _probe("try", "--dir", folder, "--run-id", "x")
        assert busy.stdout.startswith("BUSY ") and f"pid {os.getpid()} " in busy.stdout, busy
        L.verify_checkpoint_folder_held(str(folder))                 # still held, verified
    finally:
        base._end_of_run_drops_its_locks(set())


def test_s414a_gap3_forked_child_with_the_flush_context_writes_nothing(root):
    """Gap 3 (owner 2026-12-14: no process forked after the lock is taken keeps it): a child forked
    by a holding run after its flush context is installed holds nothing; its flush fails the
    self-check at check i and the child ENDS, non-zero, having written nothing into the folder
    its parent holds. The parent's run is unharmed and publishes."""
    root.legacy_checkpoint = False
    real = wif._flush_npz_incremental
    seen = {}

    def fork_then_flush(*a, **k):
        if "child" not in seen:
            mine = str((root.tmp / "ckpt" / ".s172_checkpoint").resolve())
            folder, = [f for f in L.held_checkpoint_folders() if f.startswith(mine + "/")]
            r_fd, w_fd = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(r_fd)
                os.write(w_fd, json.dumps({"held": list(L.held_checkpoint_folders()),
                                           "requires": L.folder_requires_lock(folder)}).encode())
                os.close(w_fd)
                real(*a, **k)                              # the flush: must end this child
                os._exit(0)                                # reached only if it did not
            os.close(w_fd)
            before = _snapshot(folder)
            seen["child_report"] = json.loads(os.read(r_fd, 65536).decode())
            os.close(r_fd)
            _p, status = os.waitpid(pid, 0)
            seen["child"] = (os.WIFEXITED(status), os.WEXITSTATUS(status))
            seen["new_files"] = sorted(set(_snapshot(folder)) - set(before))
            seen["changed"] = _snapshot(folder) != before
        return real(*a, **k)
    with root.mp.context() as m:
        m.setattr(wif, "_flush_npz_incremental", fork_then_flush)
        cfg = root.run([(A, 4)])
    assert seen["child_report"] == {"held": [], "requires": True}, seen
    assert seen["child"] == (True, L.LOCK_LOST_EXIT_CODE), seen
    assert seen["new_files"] == [] and seen["changed"] is False, seen
    assert cfg.get("published_generation_id")                      # the parent went on


def test_s414a_x1_flush_with_a_lost_lock_writes_nothing_and_ends_the_run(tmp_path):
    """Gap 4, X1: the flush's own self-check is the only check between a loss in the sieve and the
    first flush's members (in-sieve point): removing it lets the members be written."""
    r, report, after = _lose_run(tmp_path, "in-sieve")
    _assert_stopped_writing_nothing(r, report, after, "checkpoint flush")


def test_s414a_x3_retake_runs_the_self_check_and_never_relocks(tmp_path):
    """Gap 4, X3: a re-take in the same process (the prepare point after the O2 early take) of a
    folder whose lock was lost raises and does NOT lock again: a real second process takes the
    folder afterwards. [s424a] The loss is the held fd closed behind the module's back (s414a: a
    close of a second fd, which no longer loses an OFD lock); the re-take fails at check ii."""
    d = tmp_path / ".s172_checkpoint" / "ck"
    L.take_checkpoint_folder_lock(str(d), run_id="ck", role="fresh-before-partitions")
    try:
        _close_held_fd(d)
        with pytest.raises(L.CheckpointFolderLockLostError, match=r"is closed .*\(check ii\)"):
            L.take_checkpoint_folder_lock(str(d), run_id="ck", role="fresh")
        t = _probe("try", "--dir", d, "--run-id", "other")
        assert t.stdout.strip() == "TAKEN", t
    finally:
        base._end_of_run_drops_its_locks(set())


# ==================================================================== O2: before the partitions
class _AtPartitions(BaseException):
    """Stops the run at the first statement of its partition phase (not an Exception, so the
    partition block's broad excepts do not swallow it)."""


def test_d4_o2_fresh_parallel_run_is_locked_before_its_partition_phase(root):
    """Owner O2 (2026-12-18 21:45): a fresh n_parallel > 1 run takes its folder's lock before the
    partition phase. The run is stopped at the partition phase's first action (the warm-start
    database read, before the shared study, the fleet step and the fork): at that moment this
    process already holds `<label>--step1_<hex>`, and a real second process is refused naming
    this pid."""
    import database_system
    root.legacy_checkpoint = False
    seen = {}

    def first_partition_action(*a, **k):
        seen["held"] = L.held_checkpoint_folders()
        d = [p for p in seen["held"] if "/.s172_checkpoint/ck--step1_" in p]
        seen["try"] = _probe("try", "--dir", d[0], "--run-id", "x") if d else None
        raise _AtPartitions()
    with root.mp.context() as m:
        m.setenv("PRNG_CHECKPOINT_RUN_ID", "ck")
        m.setattr(database_system, "DistributedPRNGDatabase", first_partition_action)
        with pytest.raises(_AtPartitions):
            root.run([(A, 4), (B, 3)], n_parallel=2)
    held = [p for p in seen["held"] if "/.s172_checkpoint/ck--step1_" in p]
    assert len(held) == 1, seen["held"]
    assert seen["try"].stdout.startswith("BUSY ") and f"pid {os.getpid()} " in seen["try"].stdout
    assert root.ordinals == []                                      # no trial, no partition
    assert os.listdir(held[0]) == [L.CHECKPOINT_LOCK_NAME]


def test_d4_o2_early_and_prepare_points_name_one_folder(root, monkeypatch):
    """The early take (optimize_window) and `_prepare_checkpoint_run_context` compute the fresh id
    through one function, `_fresh_checkpoint_run_id`, so they name the same folder."""
    monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", "lbl")
    assert wif._fresh_checkpoint_run_id("step1_" + "a" * 32, "") == "lbl--step1_" + "a" * 32
    assert wif._fresh_checkpoint_run_id("step1_" + "a" * 32, "sel") == "sel--step1_" + "a" * 32
    monkeypatch.delenv("PRNG_CHECKPOINT_RUN_ID")
    assert wif._fresh_checkpoint_run_id("step1_" + "a" * 32, "") == "step1_" + "a" * 32
    import inspect
    src = inspect.getsource(wif)
    assert src.count("_fresh_checkpoint_run_id(") == 3              # def, early take, prepare


# ==================================================================== rule 9: hashes
def test_d4_hash_lock_file_changes_nothing_recovery_or_the_purge_reads(root):
    """CLAUDE.md rule 9. checkpoint.lock in the folder changes nothing that recovery, the crashed
    temp purge or the label selection reads: recovery's outcome (row, sequence, state digest,
    records) is the same with and without it, the purge never removes it, the label selection
    picks the same id, and the row-binding reader never lists it."""
    from utils import checkpoint_d6_2 as ck
    root.legacy_checkpoint = False
    base._checkpoint_only(root, [(A, 8)], run_id="h")
    d, = (root.tmp / "ckpt" / ".s172_checkpoint").iterdir()
    assert (d / L.CHECKPOINT_LOCK_NAME).exists()

    def outcome():
        ident, _, _ = ck.read_member(d / ck.MEMBER_B_NAME)
        o = ck.recover_checkpoint(d, run_id=d.name, run_context_digest=ident["run_context_digest"])
        return (o.row, o.checkpoint_sequence, o.canonical_state_digest,
                sorted(json.dumps(r, sort_keys=True, default=str) for r in o.records))
    with_lock = outcome()
    sel_with = wif._select_checkpoint_run_id("h")
    assert wif._flush_purge_stale_temps(str(d)) == 0 and (d / L.CHECKPOINT_LOCK_NAME).exists()
    assert set(wob.read_row_run_bindings(str(d), d.name)) == {1}
    # move the lock file away by rename (no fd of it is opened or closed here)
    os.rename(d / L.CHECKPOINT_LOCK_NAME, root.tmp / "lock.aside")
    try:
        assert outcome() == with_lock
        assert wif._select_checkpoint_run_id("h") == sel_with == d.name
    finally:
        os.rename(root.tmp / "lock.aside", d / L.CHECKPOINT_LOCK_NAME)


# ==================================================================== finding 5
def _binding(n, who):
    return wob.step1_row_run_binding(checkpoint_run_id="ck", record_trial_number=n,
                                     run_identity=who, study_name="s")


def _two_identities():
    out = [c * 32 for c in "ab"]
    assert all(wob._b123_is_run_identity(x) for x in out)
    return tuple(out)


def test_d4_finding5_two_writers_one_row_never_share_a_temp_or_damage_json(tmp_path,
                                                                            monkeypatch):
    """Gemini X-B123-D3 R1 finding 5. Two writers at one row number, interleaved at the worst
    point (both temporary files written before either rename): each writer has its own temporary
    file (O_EXCL, never shared), both renames succeed, `<row>.json` is one writer's whole binding,
    and no temporary file is left. Then 2 x 200 threaded writers race at one row: every read of
    the file is a whole, sealed binding."""
    a_id, b_id = _two_identities()
    temps, real_open = [], os.open
    gate = threading.Barrier(2, timeout=20)
    real_replace = os.replace

    def opening(p, flags, *a, **k):
        if str(p).endswith(".tmp"):
            temps.append((str(p), bool(flags & os.O_EXCL)))
        return real_open(p, flags, *a, **k)

    def replacing(src, dst, *a, **k):
        if str(src).endswith(".tmp"):
            gate.wait()                    # both temporaries exist before either rename
        return real_replace(src, dst, *a, **k)
    monkeypatch.setattr(os, "open", opening)
    monkeypatch.setattr(os, "replace", replacing)
    errs = []

    def w(who):
        try:
            wob.write_row_run_binding(str(tmp_path), _binding(2, who))
        except BaseException as e:          # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=w, args=(x,)) for x in (a_id, b_id)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert errs == []
    assert len(temps) == 2 and len({p for p, _x in temps}) == 2 and all(x for _p, x in temps)
    folder = tmp_path / wob.STEP1_ROW_RUNS_DIRNAME
    assert sorted(p.name for p in folder.iterdir()) == ["2.json"]
    got = wob.read_row_run_bindings(str(tmp_path), "ck")
    assert got[2] in (a_id, b_id), got

    monkeypatch.setattr(os, "replace", real_replace)
    stop, bad = threading.Event(), []

    def reader():
        while not stop.is_set():
            try:
                raw = (folder / "3.json").read_bytes()
            except FileNotFoundError:
                continue
            v = wob.read_row_run_bindings(str(tmp_path), "ck").get(3)
            if v not in (a_id, b_id) and json.loads(raw).get("run_identity") not in (a_id, b_id):
                bad.append(raw[:200])
    r = threading.Thread(target=reader)
    r.start()
    ws = [threading.Thread(target=lambda x=x: [wob.write_row_run_binding(
        str(tmp_path), _binding(3, x)) for _ in range(200)]) for x in (a_id, b_id)]
    [t.start() for t in ws]
    [t.join() for t in ws]
    stop.set()
    r.join()
    assert bad == []
    assert sorted(p.name for p in folder.iterdir()) == ["2.json", "3.json"]
    assert wob.read_row_run_bindings(str(tmp_path), "ck")[3] in (a_id, b_id)


def test_d4_finding5_failed_write_leaves_no_temp_and_keeps_the_old_file(tmp_path, monkeypatch):
    a_id, b_id = _two_identities()
    wob.write_row_run_binding(str(tmp_path), _binding(4, a_id))
    folder = tmp_path / wob.STEP1_ROW_RUNS_DIRNAME
    before = (folder / "4.json").read_bytes()

    def no(*a, **k):
        raise OSError("injected")
    monkeypatch.setattr(os, "fsync", no)
    with pytest.raises(OSError):
        wob.write_row_run_binding(str(tmp_path), _binding(4, b_id))
    assert sorted(p.name for p in folder.iterdir()) == ["4.json"]
    assert (folder / "4.json").read_bytes() == before
