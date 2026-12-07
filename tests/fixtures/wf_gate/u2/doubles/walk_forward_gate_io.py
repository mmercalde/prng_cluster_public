"""TEST DOUBLE of agents/walk_forward_gate_io.py (U3, milestone M0), for U2's own tests only.

Build brief item 7 Lane 1 §2.1 is the contract this double follows. It is installed as
sys.modules["agents.walk_forward_gate_io"] by tests/test_walk_forward_gate_core.py ONLY when the
real module cannot be imported. After the merge the real module is used and this file is inert.
It is never imported by production code.
"""
import contextlib
import errno
import fcntl
import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DOUBLE = True
JOURNAL_SCHEMA = "tfm.gate.journal.v1"
STOP_SCHEMA = "tfm.gate.stop.v1"
HALT_FILE = "/tmp/agent_halt"          # agents/safety/kill_switch.py:60


class GateError(Exception):
    code = "GATE_ERROR"

    def __init__(self, code_or_detail="", detail=None):
        if detail is None:
            detail, code = code_or_detail, type(self).code
        else:
            code = code_or_detail
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


class LockBusy(GateError):
    code = "LOCK_BUSY"


class StopPresent(GateError):
    code = "STOP_PRESENT"


class JournalCorrupt(GateError):
    code = "JOURNAL_CORRUPT"


class StateRootRefused(GateError):
    code = "STATE_ROOT_REFUSED"


@dataclass(frozen=True)
class GatePaths:
    root: Path
    journal: Path
    journal_lock: Path
    instance_lock: Path
    stop: Path
    stop_history: Path
    active: Path
    blobs: Path
    checkpoints: Path
    staging: Path
    tries: Path
    exposures: Path
    inspected: Path
    requests: Path


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def gate_paths(cfg, repo_root):
    root = Path(cfg.get("state_root") or (Path(repo_root) / "gate_state")).resolve()
    for bad in ("/tmp", "/dev/shm"):
        if str(root) == bad or str(root).startswith(bad + "/"):
            raise StateRootRefused(f"state_root {root} under {bad}")
    stop = Path(cfg.get("stop_file") or (root / "STOP"))
    if str(stop).startswith("/tmp/") or str(stop).startswith("/dev/shm/"):
        raise StateRootRefused(f"stop_file {stop} under /tmp or /dev/shm")
    return GatePaths(root=root, journal=root / "journal.jsonl", journal_lock=root / ".journal.lock",
                     instance_lock=root / ".instance.lock", stop=stop,
                     stop_history=root / "stop_history.jsonl", active=root / "active.json",
                     blobs=root / "blobs", checkpoints=root / "checkpoints",
                     staging=root / "staging", tries=root / "tries",
                     exposures=root / "gate_exposures.jsonl",
                     inspected=root / "inspected_ranges.jsonl", requests=root / "requests.jsonl")


def _fsync_dir(d):
    fd = os.open(str(d), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    b = _canon(obj).encode("ascii")
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)
    return _sha(b)


def append_jsonl_fsync(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = _canon(obj).encode("ascii")
    with open(path, "ab") as f:
        f.write(line + b"\n")
        f.flush()
        os.fsync(f.fileno())
    return _sha(line)


def put_blob(paths, src_bytes):
    sha = _sha(src_bytes)
    p = Path(paths.blobs) / sha
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        if _sha(p.read_bytes()) != sha:
            raise GateError("BLOB_MISMATCH", f"existing blob {sha} differs")
        return sha
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(src_bytes)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, 0o444)
    os.replace(tmp, p)
    return sha


def read_blob(paths, sha):
    p = Path(paths.blobs) / sha
    if not p.is_file():
        raise GateError("BLOB_MISSING", f"blob {sha} not found")
    b = p.read_bytes()
    if _sha(b) != sha:
        raise GateError("BLOB_MISMATCH", f"blob {sha} re-hash differs")
    return b


@contextlib.contextmanager
def _flock(path, block, timeout_s, what):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
    t0 = time.monotonic()
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as e:
                if e.errno not in (errno.EAGAIN, errno.EACCES):
                    raise
                if not block and (timeout_s is None or time.monotonic() - t0 >= timeout_s):
                    raise LockBusy(f"{what} {path} is held")
                time.sleep(0.02)
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def instance_lock(paths, *, role, block=False):
    with _flock(paths.instance_lock, block, 0.0, f"instance lock ({role})"):
        yield


@contextlib.contextmanager
def journal_lock(paths, *, timeout_s):
    with _flock(paths.journal_lock, False, timeout_s, "journal lock"):
        yield


def journal_read(paths):
    p = Path(paths.journal)
    if not p.is_file():
        return []
    out, prev = [], "0" * 64
    for i, raw in enumerate(p.read_bytes().splitlines()):
        try:
            rec = json.loads(raw)
        except ValueError as e:
            raise JournalCorrupt(f"line {i + 1}: {e}")
        if rec.get("prev_sha256") != prev:
            raise JournalCorrupt(f"line {i + 1}: prev_sha256 chain broken")
        prev = _sha(raw)
        out.append(rec)
    return out


def journal_append(paths, rec):
    recs = journal_read(paths)
    p = Path(paths.journal)
    prev = _sha(p.read_bytes().splitlines()[-1]) if recs else "0" * 64
    full = {"schema": JOURNAL_SCHEMA, "decision_id": None, "slice": None, "try_index": None}
    full.update(rec)
    full.update({"seq": len(recs) + 1, "time_utc": _now(), "prev_sha256": prev})
    append_jsonl_fsync(p, full)
    return full


def stop_present(paths):
    p = Path(paths.stop)
    if p.is_file():
        try:
            return json.loads(p.read_bytes())
        except ValueError:
            return {"path": str(p), "unreadable": True}
    if os.path.exists(HALT_FILE):
        return {"path": HALT_FILE, "kill_switch": True}
    return None


def write_stop(paths, *, reason, who):
    hist = Path(paths.stop_history)
    epoch = 1 + sum(1 for _ in open(hist)) if hist.is_file() else 1
    rec = {"schema": STOP_SCHEMA, "set_utc": _now(), "who": who, "reason": reason, "epoch": epoch}
    atomic_write_json(paths.stop, rec)
    append_jsonl_fsync(hist, rec)
    return rec


def clear_stop(paths, *, reason, who="owner"):
    rec = {"schema": STOP_SCHEMA, "cleared_utc": _now(), "who": who, "reason": reason}
    if Path(paths.stop).exists():
        os.unlink(paths.stop)
    append_jsonl_fsync(paths.stop_history, rec)
    return rec
