#!/usr/bin/env python3
"""[s418a attack] Does the O1 self-check (check iii, /proc/locks) report a HELD lock as lost while
OTHER processes take and release POSIX locks? Not a test; driven by test_s418a_proc_locks.py.

holder: takes the folder lock with the production helper, then runs
verify_checkpoint_folder_held N times and reports how many raised, and why.
static: one process holding `--static` whole-file POSIX locks on its own files (a larger
/proc/locks, as on a busy box: SQLite, other runs, other services).
churn: `--churn` processes, each locking and unlocking its own files as fast as it can.
CPU only; every file is under --work."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ME = os.path.abspath(__file__)


def _pin(a, role):
    """--pin: the holder on the LAST cpu, the helpers on the others. A POSIX lock is listed on
    the per-cpu list of the cpu that took it, and /proc/locks walks the cpus in order, so the
    holder's line comes after every helper line (after the read's first chunk boundaries)."""
    if not a.pin:
        return
    cpus = list(range(os.cpu_count()))           # every cpu (a child inherits a pinned mask)
    os.sched_setaffinity(0, {cpus[-1]} if role == "holder" else set(cpus[:-1]))


def static(a):
    _pin(a, "helper")
    fds = []
    for i in range(a.static):
        fd = os.open(os.path.join(a.work, f"static.{i}"), os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fds.append(fd)
    print("READY", flush=True)
    time.sleep(a.seconds)


def churn(a):
    _pin(a, "helper")
    fds = [os.open(os.path.join(a.work, f"churn.{a.idx}.{i}"), os.O_RDWR | os.O_CREAT, 0o644)
           for i in range(8)]
    print("READY", flush=True)
    end = time.time() + a.seconds
    while time.time() < end:
        for fd in fds:
            fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for fd in fds:
            fcntl.lockf(fd, fcntl.LOCK_UN)


def holder(a):
    sys.path.insert(0, a.tree)
    from utils import checkpoint_folder_lock as L
    _pin(a, "holder")
    folder = os.path.join(a.work, ".s172_checkpoint", "ck--step1_" + "c" * 32)
    L.take_checkpoint_folder_lock(folder, run_id="h", role="fresh")
    helpers = []
    pin = ["--pin"] if a.pin else []
    if a.static:
        helpers.append(subprocess.Popen([sys.executable, ME, "static", "--work", a.work,
                                         "--static", str(a.static), "--seconds", "600", *pin],
                                        stdout=subprocess.PIPE, text=True))
    for i in range(a.churn):
        helpers.append(subprocess.Popen([sys.executable, ME, "churn", "--work", a.work,
                                         "--idx", str(i), "--seconds", "600", *pin],
                                        stdout=subprocess.PIPE, text=True))
    for h in helpers:
        assert h.stdout.readline().strip() == "READY"
    size = len(open("/proc/locks").read())
    fails, reasons = 0, {}
    t0 = time.time()
    for _ in range(a.n):
        try:
            L.verify_checkpoint_folder_held(folder)
        except L.CheckpointFolderLockError as e:
            fails += 1
            why = str(e).split(": ")[-1][:120]
            reasons[why] = reasons.get(why, 0) + 1
    took = time.time() - t0
    # is the lock REALLY held at the end? a real second process must be BUSY
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(ME), "s418a_writes.py"),
                        "holdx", "--tree", a.tree, "--dir", folder, "--hold", "0"],
                       capture_output=True, text=True, timeout=60)
    for h in helpers:
        h.kill()
    print(json.dumps({"n": a.n, "false_losses": fails, "reasons": reasons,
                      "proc_locks_bytes": size, "seconds": round(took, 2),
                      "second_process": r.stdout.strip()[:4]}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["holder", "static", "churn"])
    p.add_argument("--tree", default=str(Path(ME).resolve().parents[2]))
    p.add_argument("--work")
    p.add_argument("--static", type=int, default=0)
    p.add_argument("--churn", type=int, default=0)
    p.add_argument("--idx", type=int, default=0)
    p.add_argument("--pin", action="store_true")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seconds", type=float, default=60)
    a = p.parse_args()
    {"holder": holder, "static": static, "churn": churn}[a.mode](a)


if __name__ == "__main__":
    main()
