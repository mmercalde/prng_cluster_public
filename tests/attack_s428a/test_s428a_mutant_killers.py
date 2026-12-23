"""[s428a attack, B123 d4 round 3; joined to the d4 package by the s434a refit, owner 2026-12-19
2:24 PM] The attacker's two plain tests that kill its surviving mutants M7 (`_forget_vanished`
forgets on any stat error) and M14 (the non-Linux refusal removed). The test bodies, the helpers
and the imports are copied unchanged from s428a's `tests/attack_s428a/test_s428a_ofd_attack.py`
(package_s428a_tests.diff, sha 47eecb3f...05cf). s428a's four strict-xfail tests (its findings 2,
3, 4 and 6) are NOT here: by the owner's ruling those findings are stated limits (READY_s434a).

CPU only. Every file is under pytest's tmp_path; every process started is reaped.
Nothing here measures hit rate.
"""
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
L = pytest.importorskip("utils.checkpoint_folder_lock")
if not hasattr(L, "LINUX_F_OFD_SETLK"):
    pytest.skip("not the s424a OFD lock module", allow_module_level=True)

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


def _third(d):
    return subprocess.run([PY, "-c", TAKE, str(d)], capture_output=True, text=True,
                          timeout=60).stdout.strip()


def _folder(tmp_path, name="f"):
    return tmp_path / name / ".s172_checkpoint" / ("step1_" + "a" * 32)


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _drop_own(d):
    """Close this process's entry for `d` (the test's own end of the lock)."""
    real = os.path.realpath(d)
    for key, (fd, r, pid) in list(L._HELD.items()):
        if r == real and pid == os.getpid():
            try:
                if (os.fstat(fd).st_dev, os.fstat(fd).st_ino) == key:
                    os.close(fd)
            except OSError:
                pass
            del L._HELD[key]
    L._TAKEN.pop(real, None)



def test_a_stat_error_on_a_held_folder_keeps_its_lock_at_another_take(tmp_path):
    """Kills s428a mutant M7 (gap 2 back in `_forget_vanished`: any stat error forgets the entry and
    closes its fd, which releases the lock), which survives every shipped suite. Held folder A; its
    parent made unsearchable (EACCES on stat, not ENOENT); a take of another folder B runs
    `_forget_vanished`: A must stay held. Passes on s424a."""
    if os.geteuid() == 0:
        pytest.skip("root ignores directory modes")
    a = _folder(tmp_path, "A")
    b = _folder(tmp_path, "B")
    L.take_checkpoint_folder_lock(str(a), run_id="a", role="fresh")
    gate = a.parent
    try:
        os.chmod(gate, 0)
        try:
            L.take_checkpoint_folder_lock(str(b), run_id="b", role="fresh")
            kept = os.path.realpath(a) in L.held_checkpoint_folders()
        finally:
            os.chmod(gate, 0o755)
        assert kept, "a take of another folder dropped A's lock on a stat error that is not ENOENT"
        assert _third(a).startswith("CheckpointFolderBusyError")
    finally:
        _drop_own(a)
        _drop_own(b)


def test_a_non_linux_platform_is_refused_as_unsupported(tmp_path, monkeypatch):
    """Kills s428a mutant M14 (the platform check removed), which survives every shipped suite on
    Linux. Passes on s424a."""
    monkeypatch.setattr(L.sys, "platform", "darwin")
    d = _folder(tmp_path)
    try:
        L.take_checkpoint_folder_lock(str(d), run_id="p", role="fresh")
        got = "taken"
    except L.CheckpointFolderLockError as e:
        got = e.cause
    finally:
        monkeypatch.undo()
        _drop_own(d)
    assert got == L.B148_CAUSE_CHECKPOINT_LOCK_UNSUPPORTED, got
