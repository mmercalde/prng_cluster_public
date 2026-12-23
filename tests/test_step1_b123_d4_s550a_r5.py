#!/usr/bin/env python3
"""[B123 d4, row B166; s550a] Beta round 5 (X-B123-SETTINGS R5), the four LIVE objections, as tests
that were red on the package of s540a and are green after the s550a fix round (owner 2026-12-22
1:40 PM part B, 1:20 PM items 2-5).

Q3  a failure before the next ownership check (Beta: OSError on the rename of
    optimal_window_config.tmp in the trial-end callback, after a takeover) writes no search-ledger
    row: the check at entry to `Step1ChunkState.record_uncredited` (WOIF) ends the process.
    With a search and without one; and an intact-lock control that still records the row.
Q4  a loss at the finalizer's return writes neither file of the published-trial settings pair;
    the committed generation stays intact.
Q5  a loss before automatic study resume opens a candidate leaves the candidate file's bytes
    unchanged (Beta: an empty candidate became 114,688 bytes of Optuna schema).
Q7  storage refusals with a named cause: the checkpoint folder creation (ENOSPC), the holder
    record reread on a re-take (EIO, empty record); the holder text says "holder unknown" or
    "liveness unverified" where that is all the evidence supports.

The run cases drive tests/attack_s418a/s418a_writes.py (Beta used the same harness): a real Step 1
run process (only the coordinator and the sieve are stubbed), the lock replaced by rename at the
loss, a real second process takes the folder and keeps it. Refusals are judged by their cause
token (`B148_CAUSE=<cause>`) and the guard that printed them, never by the closing sentence.
CPU only, no network, synthetic data under pytest's tmp_path. Nothing here measures hit rate.
"""
import errno
import importlib.util
import json
import os
import socket
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from utils import checkpoint_folder_lock as L  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "s418a_p1_runs", HERE / "attack_s418a" / "test_s418a_p1_runs.py")
P1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P1)

LOST = f"B148_CAUSE={L.B148_CAUSE_CHECKPOINT_FOLDER_LOCK_LOST}"
STORAGE = f"B148_CAUSE={L.B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR}"


def _uncredited(tmp_path):
    db = tmp_path / "t" / "prng_analysis.db"
    if not db.exists():
        return []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return [r[0] for r in con.execute("select reason_code from step1_uncredited_attempt")]
    except sqlite3.OperationalError:          # the table was never created: no row
        return []
    finally:
        con.close()


# ============================================================================== Q3
@pytest.mark.parametrize("search", [True, False], ids=["with-search", "no-search"])
def test_q3_trial_end_oserror_after_takeover_writes_no_ledger_row(tmp_path, search):
    """Beta R5 Q3: after the trial-end check passed, the lock is lost and a second process takes
    the folder; the rename of optimal_window_config.tmp then raises OSError(EIO). The search's
    `except` reaches record_uncredited: its entry check ends the process, rc 1, one REFUSED
    line with the lost cause, printed by that check; no ledger row; nothing but the callback's
    own temp file (written inside the check-then-write window) changes."""
    args = ["--two-trials", "--lose-after-where", "trial-end optimal_window_config.json",
            "--rename-eio", "after-loss"] + (["--search"] if search else [])
    r = P1._run(tmp_path, *args)
    assert r["x_line"] == "TAKEN" and r["x_alive"]
    assert r["rc"] == 1 and len(r["refused"]) == 1, (r["rc"], r["refused"], r["out"][-2000:])
    assert r["refused"][0].startswith("[B123-D4-LOCK] search ledger non-certifying record: "
                                      f"REFUSED {LOST}"), r["refused"]
    assert _uncredited(tmp_path) == []
    assert [c for c in r["changed"] if not c.endswith("optimal_window_config.tmp")] == [], \
        r["changed"]


@pytest.mark.parametrize("search", [True, False], ids=["with-search", "no-search"])
def test_q3_control_intact_lock_still_records_the_error_row(tmp_path, search):
    """The intact-lock control: the same OSError at the same rename, no loss. The search raised,
    so the non-certifying `search_raised` row is written as before s550a; no REFUSED line; the
    exception ends the run non-zero."""
    args = ["--two-trials", "--rename-eio", "always"] + (["--search"] if search else [])
    r = P1._run(tmp_path, *args)
    assert "changed" not in r                       # no loss happened
    assert r["refused"] == [], r["refused"]
    assert r["rc"] != 0
    assert "s550a: injected I/O error on rename" in r["out"]
    assert _uncredited(tmp_path) == ["search_raised"]


# ============================================================================== Q4
def test_q4_loss_at_finalizer_return_writes_no_settings_pair(tmp_path):
    """Beta R5 Q4: the real finalizer publishes and returns; the lock is lost there. The check
    before the published-trial settings pair ends the run: rc 1, one REFUSED line printed by that
    check; step1_published_trials/<generation>.json and its sha256 file are absent; no file
    changed after the loss, so the committed generation is as the finalizer left it."""
    r = P1._run(tmp_path, "--two-trials", "--survivors", "--search", "--lose-at-finalizer-return")
    assert r["x_line"] == "TAKEN" and r["x_alive"]
    assert r["rc"] == 1 and len(r["refused"]) == 1, (r["rc"], r["refused"], r["out"][-2000:])
    assert r["refused"][0].startswith("[B123-D4-LOCK] published-trial settings file: "
                                      f"REFUSED {LOST}"), r["refused"]
    acc = tmp_path / "t" / ".s172_accumulator"
    assert sorted(acc.glob("step1_published_trials*/*")) == []
    assert r["changed"] == [], r["changed"]
    from utils.run_finalizer import CURRENT_POINTER_NAME
    cur = (acc / CURRENT_POINTER_NAME).resolve()
    assert cur.is_dir() and any(cur.iterdir()), cur          # the committed generation


# ============================================================================== Q5
def test_q5_loss_before_automatic_resume_leaves_candidate_bytes_unchanged(tmp_path):
    """Beta R5 Q5: automatic study resume (no study name), an empty candidate
    optuna_studies/window_opt_123.db (an interrupted creation), the lock lost right after the run
    names its folder. The check before the candidate open ends the run: rc 1, one REFUSED line
    printed by that check; the candidate is still 0 bytes (no Optuna schema); nothing changed."""
    r = P1._run(tmp_path, "--two-trials", "--auto-resume", "--empty-candidate", "window_opt_123",
                "--lose-after-set-run-folder")
    assert r["x_line"] == "TAKEN" and r["x_alive"]
    assert r["rc"] == 1 and len(r["refused"]) == 1, (r["rc"], r["refused"], r["out"][-2000:])
    assert r["refused"][0].startswith("[B123-D4-LOCK] Optuna resume candidate open: "
                                      f"REFUSED {LOST}"), r["refused"]
    assert (tmp_path / "t" / "optuna_studies" / "window_opt_123.db").stat().st_size == 0
    assert r["changed"] == [], r["changed"]


# ============================================================================== Q7 (unit)
@pytest.fixture
def held(tmp_path):
    """Folders taken in this test process are given up at the end (as a process end would)."""
    taken = []
    yield taken
    for d in taken:
        real = os.path.realpath(d)
        for k, (fd, r, _pid) in list(L._HELD.items()):
            if r == real:
                L._HELD.pop(k)
                try:
                    os.close(fd)
                except OSError:
                    pass
        L._TAKEN.pop(real, None)


@pytest.mark.parametrize("err", [errno.ENOSPC, errno.EIO, errno.EROFS])
def test_q7a_checkpoint_folder_creation_failure_is_the_storage_refusal(tmp_path, monkeypatch,
                                                                       err):
    """Beta R5 Q7: a failure creating the checkpoint folder (Beta injected ENOSPC) is the storage
    refusal with its B148 cause, never a bare OSError; nothing is created, nothing is held."""
    d = tmp_path / ".s172_checkpoint" / "mk"
    real_makedirs = os.makedirs

    def makedirs(path, *a, **k):
        if os.path.abspath(path) == str(d):
            raise OSError(err, os.strerror(err))
        return real_makedirs(path, *a, **k)
    monkeypatch.setattr(os, "makedirs", makedirs)
    with pytest.raises(L.CheckpointLockStorageError) as e:
        L.take_checkpoint_folder_lock(str(d), run_id="mk", role="fresh")
    assert e.value.cause == L.B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR
    assert str(e.value).startswith(f"REFUSED {STORAGE}")
    assert errno.errorcode[err] in str(e.value)
    assert not d.exists() and L.held_checkpoint_folders() == ()


def test_q7b_retake_with_an_empty_holder_record_is_a_named_refusal(tmp_path, held):
    """Beta R5 Q7: a re-take by the holding process rereads the holder record. An empty record
    (Beta: an empty mapping, then WOIF indexes `pid`) is a storage refusal with its cause, both
    in the module and through the WOIF helper; never an empty mapping or a KeyError."""
    import window_optimizer_integration_final as wif
    d = tmp_path / ".s172_checkpoint" / "rt"
    held.append(d)
    L.take_checkpoint_folder_lock(str(d), run_id="rt", role="fresh")
    os.truncate(d / L.CHECKPOINT_LOCK_NAME, 0)
    with pytest.raises(L.CheckpointLockStorageError) as e:
        L.take_checkpoint_folder_lock(str(d), run_id="rt", role="resume")
    assert e.value.cause == L.B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR
    with pytest.raises(L.CheckpointLockStorageError):
        wif._take_checkpoint_folder_lock(str(d), run_id="rt", role="resume")
    # the lock itself is still held by this process: the refusal is about the record
    L.verify_checkpoint_folder_held(str(d))


def test_q7b_retake_reread_storage_error_is_translated(tmp_path, monkeypatch, held):
    """Beta R5 Q7: the reread of the holder record on a re-take was outside the error
    translation. An EIO there is the storage refusal with its cause, not a raw OSError."""
    d = tmp_path / ".s172_checkpoint" / "rr"
    held.append(d)
    L.take_checkpoint_folder_lock(str(d), run_id="rr", role="fresh")
    real_pread = os.pread

    def pread(fd, n, off):
        raise OSError(errno.EIO, "s550a: injected")
    monkeypatch.setattr(os, "pread", pread)
    with pytest.raises(L.CheckpointLockStorageError) as e:
        L.take_checkpoint_folder_lock(str(d), run_id="rr", role="resume")
    monkeypatch.setattr(os, "pread", real_pread)
    assert e.value.cause == L.B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR
    assert "EIO" in str(e.value)


def test_q7b_retake_with_a_garbled_holder_record_is_a_named_refusal(tmp_path, held):
    d = tmp_path / ".s172_checkpoint" / "gb"
    held.append(d)
    L.take_checkpoint_folder_lock(str(d), run_id="gb", role="fresh")
    (d / L.CHECKPOINT_LOCK_NAME).write_bytes(b"\xff\xfe not json")
    with pytest.raises(L.CheckpointLockStorageError) as e:
        L.take_checkpoint_folder_lock(str(d), run_id="gb", role="resume")
    assert e.value.cause == L.B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR


def test_q7b_retake_with_an_intact_record_still_returns_it(tmp_path, held):
    """Control: a re-take with the record as written returns it (unchanged behaviour)."""
    d = tmp_path / ".s172_checkpoint" / "ok"
    held.append(d)
    first = L.take_checkpoint_folder_lock(str(d), run_id="ok", role="fresh")
    assert L.take_checkpoint_folder_lock(str(d), run_id="ok", role="resume") == first


def _text_of(tmp_path, payload: bytes):
    p = tmp_path / "rec.lock"
    p.write_bytes(payload)
    fd = os.open(p, os.O_RDONLY)
    try:
        return L._holder_text(fd)
    finally:
        os.close(fd)


def test_q7c_empty_holder_record_says_holder_unknown(tmp_path):
    t = _text_of(tmp_path, b"")
    assert "holder unknown" in t
    assert "had not yet written" not in t                  # no claim about timing


def test_q7c_unreadable_holder_record_says_holder_unknown(tmp_path):
    assert "holder unknown" in _text_of(tmp_path, b"\x00garbled")


def test_q7c_unreadable_proc_record_says_liveness_unverified(tmp_path):
    """A recorded pid whose /proc record cannot be read is not shown to be dead."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()                                           # reaped: /proc/<pid> is gone
    t = _text_of(tmp_path, json.dumps({"pid": child.pid, "host": socket.gethostname(),
                                       "process_start_ticks": 1}).encode())
    assert "liveness unverified" in t and "holder unknown" in t, t
    assert "is not alive" not in t


def test_q7c_alive_holder_text_is_unchanged(tmp_path):
    """Control: the recorded pid alive with its recorded start time is still named so."""
    me = os.getpid()
    t = _text_of(tmp_path, json.dumps({"pid": me, "host": socket.gethostname(),
                                       "process_start_ticks": L._process_start_ticks(me)}
                                      ).encode())
    assert f"pid {me} is alive with the recorded start time" in t


def test_q7_item5_every_refusal_keeps_its_cause_token_and_the_owner_sentence(tmp_path,
                                                                             monkeypatch):
    """Owner 2026-12-22 1:40 PM item 10: the cause token is unchanged; the closing sentence is
    the module's STOP_SENTENCE (checked by reference, not by its English), and no refusal
    promises what WATCHER does."""
    d = tmp_path / ".s172_checkpoint" / "nl"
    with pytest.raises(L.CheckpointRootNotLocalError) as e:
        L.take_checkpoint_folder_lock(str(d), run_id="nl", role="fresh",
                                      mountinfo_text="36 1 0:1 / / rw - nfs4 srv:/x rw\n")
    msg = str(e.value)
    assert msg.startswith(f"REFUSED B148_CAUSE={L.B148_CAUSE_CHECKPOINT_ROOT_NOT_LOCAL}")
    assert msg.endswith(L.STOP_SENTENCE) and "WATCHER" not in msg
    assert e.value.cause == L.B148_CAUSE_CHECKPOINT_ROOT_NOT_LOCAL
