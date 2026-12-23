"""[s418a attack, d4 round 2 of 2; row B166] Check iii of the O1 self-check reads /proc/locks.
That file is produced in 4 KB chunks, one read() each, walking the kernel's lock lists by
position; when other processes on the host release POSIX locks listed before ours between two
chunks, a line at the chunk boundary is skipped (others are listed twice). A HELD lock is then
reported lost. Under s414a every self-check that fails ends the run (os._exit(1)) with B148 cause
checkpoint_folder_lock_lost, escalated to the owner and never retried.

Seen first by accident: two of this attack's healthy resume-sweep runs (no loss injected) were
stopped with '... lists no POSIX write lock of this pid on inode ... (check iii)' while 8 runs
and their second processes ran side by side (/tmp/s418a/sw_res/event0047/setup.txt,
event0135/out.txt).

CPU only; every lock is on files under the test's tmp folder. Nothing here measures hit rate."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
from utils import checkpoint_folder_lock as L   # noqa: E402

CHURN = str(HERE / "s418a_proc_locks_churn.py")
DRV = str(HERE / "s418a_writes.py")


def _helpers(work, static, churn):
    hs = [subprocess.Popen([sys.executable, CHURN, "static", "--work", str(work), "--static",
                            str(static), "--seconds", "120"], stdout=subprocess.PIPE, text=True)]
    for i in range(churn):
        hs.append(subprocess.Popen([sys.executable, CHURN, "churn", "--work", str(work),
                                    "--idx", str(i), "--seconds", "120"],
                                   stdout=subprocess.PIPE, text=True))
    for h in hs:
        assert h.stdout.readline().strip() == "READY"
    return hs


def test_proc_locks_is_not_a_consistent_snapshot_under_lock_churn(tmp_path):
    """MEASUREMENT (the mechanism). One process holds 300 whole-file POSIX locks for the whole
    test; 12 others take and release locks on their own files. 2000 reads of /proc/locks: the
    number of the 300 lines seen varies, below and above 300."""
    hs = _helpers(tmp_path, 300, 12)
    try:
        sp, seen = str(hs[0].pid), set()
        for _ in range(2000):
            t = open("/proc/locks").read()
            seen.add(sum(1 for ln in t.splitlines() if ln.split()[4:5] == [sp]))
    finally:
        for h in hs:
            h.kill()
    assert min(seen) < 300 < max(seen), sorted(seen)


# [s424a] fixed (check iii is removed; the OFD lock needs no /proc/locks): the mark is off.
_S418A_REASON = ((
    "NEW (single run + other processes on the host taking/releasing POSIX locks; no fault, no "
    "second process on the folder). Check iii (checkpoint_folder_lock.py "
    "_kernel_lists_my_lock / verify_checkpoint_folder_held, the read_proc_locks() read) "
    "reports a HELD lock as lost when its /proc/locks line sits at a 4 KB read boundary while "
    "other processes release locks: under s414a the healthy run is ended (os._exit(1)) and "
    "escalated as never-retry checkpoint_folder_lock_lost"))


def test_a_held_lock_is_never_reported_lost_while_other_processes_churn_locks(tmp_path):
    folder = tmp_path / ".s172_checkpoint" / ("ck--step1_" + "e" * 32)
    L.take_checkpoint_folder_lock(str(folder), run_id="h", role="fresh")
    false_losses, why, tried = 0, "", []
    try:
        for static in range(20, 140, 4):            # moves our line across the 4 KB boundaries
            work = tmp_path / f"w{static}"
            work.mkdir()
            hs = _helpers(work, static, 8)
            try:
                for _ in range(1500):
                    try:
                        L.verify_checkpoint_folder_held(str(folder))
                    except L.CheckpointFolderLockError as e:
                        false_losses += 1
                        why = str(e)
            finally:
                for h in hs:
                    h.kill()
            tried.append(static)
            if false_losses:
                break
        # the lock WAS held throughout: a real second process is refused
        r = subprocess.run([sys.executable, DRV, "holdx", "--tree", str(REPO), "--dir",
                            str(folder), "--hold", "0"], capture_output=True, text=True,
                           timeout=60)
        assert r.stdout.startswith("BUSY ")
        assert false_losses == 0, (f"{false_losses} false losses (static={tried[-1]}): "
                                   f"{why[why.find('lock table'):][:120]}")
    finally:
        for key, (fd, real, _p) in list(L._HELD.items()):      # [s424a] 3-tuple
            L._HELD.pop(key, None)
            L._TAKEN.pop(real, None)
            os.close(fd)
