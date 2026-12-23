"""[s552b] Attack on s550a's Q7 fixes (B166 d4): refusals at the checkpoint and lock folder
creation, and the holder record. Unit level, in this process; real filesystem permissions where
possible (no injection). Its two strict xfails (GAP-1, NIT-1) became ordinary tests when
s557a fixed both (owner 2026-12-22 3:24 PM item 1). CPU only. Nothing here measures hit rate."""
import errno
import json
import os
import socket
import stat
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils import checkpoint_folder_lock as L  # noqa: E402

STORAGE = f"B148_CAUSE={L.B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR}"
ROOT_UID = os.geteuid() == 0


@pytest.fixture
def held():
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


@pytest.fixture
def readonly(tmp_path):
    made = []

    def ro(p):
        p.mkdir(parents=True, exist_ok=True)
        os.chmod(p, stat.S_IRUSR | stat.S_IXUSR)
        made.append(p)
        return p
    yield ro
    for p in made:
        os.chmod(p, stat.S_IRWXU)


@pytest.mark.skipif(ROOT_UID, reason="root ignores directory permissions")
def test_eacces_at_checkpoint_folder_creation_real_permissions(tmp_path, readonly, held):
    """A real EACCES (the checkpoint root's parent is read-only), no injection: the storage
    refusal with its B148 cause and the errno named; nothing created, nothing held."""
    parent = readonly(tmp_path / "ro")
    d = parent / ".s172_checkpoint" / "run1"
    with pytest.raises(L.CheckpointLockStorageError) as e:
        L.take_checkpoint_folder_lock(str(d), run_id="run1", role="fresh")
    assert str(e.value).startswith(f"REFUSED {STORAGE}"), str(e.value)
    assert "EACCES" in str(e.value)
    assert not (parent / ".s172_checkpoint").exists()
    assert L.held_checkpoint_folders() == ()


@pytest.mark.skipif(ROOT_UID, reason="root ignores directory permissions")
def test_eacces_at_lock_file_creation_in_an_existing_read_only_folder(tmp_path, readonly, held):
    """The folder exists but is read-only: the lock file cannot be created. Named storage
    refusal (EACCES), no traceback, nothing held."""
    d = readonly(tmp_path / "ck" / "run2")
    with pytest.raises(L.CheckpointLockStorageError) as e:
        L.take_checkpoint_folder_lock(str(d), run_id="run2", role="fresh")
    assert str(e.value).startswith(f"REFUSED {STORAGE}") and "EACCES" in str(e.value)
    assert not (d / L.CHECKPOINT_LOCK_NAME).exists()
    assert L.held_checkpoint_folders() == ()


def test_partial_makedirs_enospc_is_named(tmp_path, monkeypatch, held):
    """ENOSPC part-way through creating the path (the first missing level is made, the next is
    refused): the storage refusal, named; the error is not a bare OSError."""
    d = tmp_path / "a" / "b" / "c"
    real_mkdir = os.mkdir

    def mkdir(path, *a, **k):
        if os.fspath(path).endswith(os.sep + "b"):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return real_mkdir(path, *a, **k)
    monkeypatch.setattr(os, "mkdir", mkdir)
    with pytest.raises(L.CheckpointLockStorageError) as e:
        L.take_checkpoint_folder_lock(str(d), run_id="p", role="fresh")
    assert str(e.value).startswith(f"REFUSED {STORAGE}") and "ENOSPC" in str(e.value)


def _own_record_bytes(d, data: bytes):
    """Overwrite this process's own holder record in place (same inode: the lock stays held)."""
    with open(Path(d) / L.CHECKPOINT_LOCK_NAME, "r+b") as fh:
        fh.truncate(0)
        fh.write(data)


@pytest.mark.parametrize("data", [b"\xff\xfe garbage", b"[1, 2]", b'{"pid": "12"}', b"{}"],
                         ids=["not-utf8", "json-list", "pid-string", "empty-object"])
def test_retake_with_a_damaged_own_record_is_named(tmp_path, held, data):
    """s550a's (b), other damaged records: a named storage refusal on the re-take, never a
    traceback; the lock itself is still held after the refusal (nothing was given up)."""
    d = tmp_path / "ck" / "r"
    L.take_checkpoint_folder_lock(str(d), run_id="r", role="fresh")
    held.append(str(d))
    _own_record_bytes(d, data)
    with pytest.raises(L.CheckpointLockStorageError) as e:
        L.take_checkpoint_folder_lock(str(d), run_id="r", role="fresh")
    assert str(e.value).startswith(f"REFUSED {STORAGE}")
    L.verify_checkpoint_folder_held(str(d))          # still held


def test_retake_with_a_deeply_nested_own_record_is_named(tmp_path, held):
    """s552b GAP-1 (fixed in s557a, owner 2026-12-22 3:24 PM item 1): a deeply nested JSON
    holder record makes json.loads raise RecursionError; the re-take gives the named storage
    refusal with its cause, not a traceback, and the lock is still held after it."""
    d = tmp_path / "ck" / "deep"
    L.take_checkpoint_folder_lock(str(d), run_id="deep", role="fresh")
    held.append(str(d))
    _own_record_bytes(d, b"[" * 60000)
    with pytest.raises(L.CheckpointLockStorageError) as e:
        L.take_checkpoint_folder_lock(str(d), run_id="deep", role="fresh")
    assert str(e.value).startswith(f"REFUSED {STORAGE}")
    assert "RecursionError" in str(e.value), str(e.value)     # the cause is named
    L.verify_checkpoint_folder_held(str(d))          # still held


def test_busy_text_with_a_deeply_nested_record_says_holder_unknown(tmp_path):
    """The BUSY path's holder text catches every exception: holder unknown, no traceback."""
    p = tmp_path / "lockfile"
    p.write_bytes(b"[" * 60000)
    fd = os.open(p, os.O_RDONLY)
    try:
        txt = L._holder_text(fd)
    finally:
        os.close(fd)
    assert txt.startswith("holder unknown"), txt


def test_holder_text_with_null_start_ticks_and_a_live_pid_makes_no_claim(tmp_path):
    """s552b NIT-1 (fixed in s557a, owner 2026-12-22 3:24 PM item 1): a record whose own start
    time was not recorded (process_start_ticks null) and whose pid is alive is not described as
    'another process' or 'an earlier holder'; the text says the start time was not recorded and
    the holder is unknown."""
    p = tmp_path / "lockfile"
    p.write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname(),
                             "process_start_ticks": None}))
    fd = os.open(p, os.O_RDONLY)
    try:
        txt = L._holder_text(fd)
    finally:
        os.close(fd)
    assert "another process" not in txt and "earlier holder" not in txt, txt
    assert (f"pid {os.getpid()} alive, start time not recorded; holder unknown") in txt, txt


def test_refusal_texts_end_with_the_ruled_sentence_and_keep_their_tokens():
    """Item 3: the ruled sentence, exactly, by its English (this test pins the constant only;
    behaviour tests elsewhere use the cause token)."""
    assert L.STOP_SENTENCE == ("Step 1 stopped. B148 policy calls for owner escalation without "
                               "automatic retry.")
    assert (L.B148_CAUSE_CHECKPOINT_FOLDER_BUSY, L.B148_CAUSE_CHECKPOINT_ROOT_NOT_LOCAL,
            L.B148_CAUSE_CHECKPOINT_FOLDER_LOCK_LOST, L.B148_CAUSE_CHECKPOINT_LOCK_STORAGE_ERROR,
            L.B148_CAUSE_CHECKPOINT_LOCK_UNSUPPORTED) == (
        "checkpoint_folder_busy", "checkpoint_root_not_local", "checkpoint_folder_lock_lost",
        "checkpoint_lock_storage_error", "checkpoint_lock_unsupported")
    src = (REPO / "utils" / "checkpoint_folder_lock.py").read_text()
    assert "never retries it" not in src.replace('replaces "WATCHER escalates this to the owner '
                                                 'and\n#: never retries it"', "")
