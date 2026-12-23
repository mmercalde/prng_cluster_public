#!/usr/bin/env python3
"""[B123 d4, s424a] The parent process of the fork tests in tests/test_step1_b123_d4_s424a_ofd.py.
Not a test. CPU only; no network.

    python b123_d4_s424a_fork_helper.py MODE DIR OUT

Takes the folder lock of DIR with the production helper, then creates ONE child process by MODE
(every way this code base creates a process after the lock is taken; see READY_s424a, step 0c),
writes OUT.parent (JSON: its pid, the child's pid) and waits until OUT.child exists (the child's
report, JSON) or 20 s, then waits until the file OUT.end exists and exits with os._exit(0)
(after `--keep` it does not wait for OUT.end: the test kills it).

The child (every MODE) reports and then lives until OUT.release exists (or 60 s), so it outlives
the parent:
    pid, ppid; fds: every fd of the child that is open on the lock file's inode;
    python children of a fork without exec also report `held` (held_checkpoint_folders), `verify`
    (the self-check: "held" or the exception) and `take` (a take of DIR: TAKEN or the exception).
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

CHILD_EXEC = r"""
import json, os, sys, time
d, out = sys.argv[1], sys.argv[2]
st = os.stat(os.path.join(d, "checkpoint.lock"))
fds = []
for n in os.listdir("/proc/self/fd"):
    try:
        s = os.stat(f"/proc/self/fd/{n}")
    except OSError:
        continue
    if (s.st_dev, s.st_ino) == (st.st_dev, st.st_ino):
        fds.append(int(n))
tmp = out + ".child.tmp"
open(tmp, "w").write(json.dumps({"pid": os.getpid(), "ppid": os.getppid(), "fds": fds,
                                 "kind": "exec"}))
os.replace(tmp, out + ".child")
t0 = time.time()
while not os.path.exists(out + ".release") and time.time() - t0 < 60:
    time.sleep(0.05)
"""


def lock_fds(d):
    st = os.stat(os.path.join(d, "checkpoint.lock"))
    fds = []
    for n in os.listdir("/proc/self/fd"):
        try:
            s = os.stat(f"/proc/self/fd/{n}")
        except OSError:
            continue
        if (s.st_dev, s.st_ino) == (st.st_dev, st.st_ino):
            fds.append(int(n))
    return fds


def python_child_report(d, out):
    """Runs in a child made without exec: what it holds, what the self-check and a take say."""
    from utils import checkpoint_folder_lock as L
    rep = {"pid": os.getpid(), "ppid": os.getppid(), "fds": lock_fds(d), "kind": "fork",
           "held": list(L.held_checkpoint_folders()),
           "requires_lock": L.folder_requires_lock(d)}
    try:
        L.verify_checkpoint_folder_held(d)
        rep["verify"] = "held"
    except L.CheckpointFolderLockError as e:
        rep["verify"] = f"{type(e).__name__}: {e}"
    try:
        L.take_checkpoint_folder_lock(d, run_id="fork-child", role="probe-child")
        rep["take"] = "TAKEN"
    except L.CheckpointFolderLockError as e:
        rep["take"] = f"{type(e).__name__}: {e}"
    rep["fds_after"] = lock_fds(d)
    tmp = out + ".child.tmp"
    with open(tmp, "w") as fh:
        fh.write(json.dumps(rep))
    os.replace(tmp, out + ".child")


def child_wait(out):
    t0 = time.time()
    while not os.path.exists(out + ".release") and time.time() - t0 < 60:
        time.sleep(0.05)


def python_child(d, out):
    try:
        python_child_report(d, out)
        child_wait(out)
    finally:
        os._exit(0)


def mp_target(d, out):
    python_child_report(d, out)
    child_wait(out)


def main():
    mode, d, out = sys.argv[1], sys.argv[2], sys.argv[3]
    keep = "--keep" in sys.argv
    from utils import checkpoint_folder_lock as L
    L.take_checkpoint_folder_lock(d, run_id="fork-parent", role="probe-parent")
    child = None
    exe = [sys.executable, "-I", "-c", CHILD_EXEC, d, out]
    if mode == "os.fork":
        pid = os.fork()
        if pid == 0:
            python_child(d, out)
        child = pid
    elif mode == "os.forkpty":
        pid, _master = os.forkpty()
        if pid == 0:
            import signal
            signal.signal(signal.SIGHUP, signal.SIG_IGN)   # outlive the parent's pty master
            python_child(d, out)
        child = pid
    elif mode == "raw-libc-fork":
        # a C-level fork that runs NO Python at-fork hook (as a C extension's fork would); the
        # child runs Python only to report: the pid check (i) is then the guard
        import ctypes
        pid = ctypes.CDLL(None, use_errno=True).fork()
        if pid == 0:
            python_child(d, out)
        child = pid
    elif mode in ("mp-fork", "mp-spawn", "mp-forkserver", "mp-default-after-force-fork",
                  "ppe-default-after-force-fork"):
        import multiprocessing as mp
        if mode in ("mp-default-after-force-fork", "ppe-default-after-force-fork"):
            # what window_optimizer_integration_final.py does before its partition workers
            mp.set_start_method("fork", force=True)
            ctx = mp.get_context()
        else:
            ctx = mp.get_context(mode[3:])
        if mode == "ppe-default-after-force-fork":
            import concurrent.futures as cf
            ex = cf.ProcessPoolExecutor(max_workers=1, mp_context=ctx)
            # python_child ends the worker with os._exit once released: a pool worker would
            # otherwise wait for work forever (it holds both ends of its forked task queue)
            fut = ex.submit(python_child, d, out)
            child = None
            # the worker's pid is reported by the worker itself (OUT.child)
        else:
            p = ctx.Process(target=mp_target, args=(d, out))
            p.start()
            child = p.pid
    elif mode == "subprocess":
        import subprocess
        child = subprocess.Popen(exe, close_fds=False).pid        # _posixsubprocess, no hook
    elif mode == "subprocess-preexec":
        import subprocess
        child = subprocess.Popen(exe, preexec_fn=os.setsid).pid   # as coordinator.py:874
    elif mode == "posix_spawn":
        child = os.posix_spawn(sys.executable, exe, dict(os.environ))
    elif mode == "libc-system":
        # a C library's fork+exec (libgfortran, libcuda, libnvrtc import fork with exec/system):
        # system() -> /bin/sh, which starts the child in the background and returns
        import ctypes
        import shlex
        cmd = " ".join(shlex.quote(x) for x in exe) + " >/dev/null 2>&1 &"
        ctypes.CDLL(None).system(cmd.encode())
    else:
        raise SystemExit(f"unknown mode {mode}")
    tmp = out + ".parent.tmp"
    with open(tmp, "w") as fh:
        fh.write(json.dumps({"pid": os.getpid(), "child": child, "mode": mode,
                             "fds": lock_fds(d)}))
    os.replace(tmp, out + ".parent")
    t0 = time.time()
    while not os.path.exists(out + ".child") and time.time() - t0 < 20:
        time.sleep(0.02)
    if keep:
        time.sleep(120)
    while not os.path.exists(out + ".end") and time.time() - t0 < 60:
        time.sleep(0.02)
    os._exit(0)                 # the parent ends; its child lives on


if __name__ == "__main__":
    main()
