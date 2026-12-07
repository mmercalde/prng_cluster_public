"""REFERENCE DOUBLE of agents/walk_forward_gate_io.py, written by T from brief section 2.1 only.

Purpose: check that the blind tests are not themselves wrong or vacuous (run the suite with
`-p selfcheck_plugin`). It is NOT the unit's code, is never imported by production, and is not
a candidate implementation. Mutants are switched on with env WF_GATE_BLIND_MUTANT.
"""
import fcntl
import hashlib
import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

MUT = os.environ.get("WF_GATE_BLIND_MUTANT", "")
MAIN = Path("/home/michael/distributed_prng_analysis")


class GateError(Exception):
    code = "GATE_ERROR"

    def __init__(self, detail="", code=None):
        if code:
            self.code = code
        super().__init__(f"{self.code}: {detail}")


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


def _refused(p: Path) -> bool:
    rp = Path(os.path.realpath(p))
    return any(rp == b or b in rp.parents for b in (Path("/tmp"), Path("/dev/shm"), MAIN))


def gate_paths(cfg, repo_root):
    root = Path(cfg.get("state_root") or (Path(repo_root) / "gate_state"))
    stop = Path(cfg.get("stop_file") or (root / "STOP"))
    if MUT != "io_no_root_check" and (_refused(root) or _refused(stop)):
        raise StateRootRefused(str(root))
    return GatePaths(root, root / "journal.jsonl", root / ".journal.lock", root / ".instance.lock", stop,
                     root / "stop_history.jsonl", root / "active.json", root / "blobs", root / "checkpoints",
                     root / "staging", root / "tries", root / "gate_exposures.jsonl",
                     root / "inspected_ranges.jsonl", root / "requests.jsonl")


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("ascii")


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def atomic_write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    b = _canon(obj) if MUT != "io_pretty_json" else json.dumps(obj, indent=1).encode()
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)
    return _sha(b)


def append_jsonl_fsync(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = _canon(obj)
    with open(path, "ab") as f:
        f.write(line + b"\n")
        f.flush()
        os.fsync(f.fileno())
    return _sha(line)


def put_blob(paths, src_bytes):
    s = _sha(src_bytes)
    p = Path(paths.blobs) / s
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        if MUT != "io_blob_overwrite" and p.read_bytes() != src_bytes:
            raise GateError(f"existing blob {s} differs", code="BLOB_MISMATCH")
        return s
    p.write_bytes(src_bytes)
    p.chmod(0o444)
    return s


def read_blob(paths, sha):
    b = (Path(paths.blobs) / sha).read_bytes()
    if MUT != "io_blob_no_rehash" and _sha(b) != sha:
        raise GateError(sha, code="BLOB_MISMATCH")
    return b


def _flock(path, block, timeout_s=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")
    t0 = time.time()
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except BlockingIOError:
            if not block and timeout_s is None:
                f.close()
                raise LockBusy(str(path))
            if timeout_s is not None and time.time() - t0 > timeout_s:
                f.close()
                raise LockBusy(str(path))
            time.sleep(0.02)


@contextmanager
def instance_lock(paths, *, role, block=False):
    f = _flock(paths.instance_lock, block)
    try:
        yield
    finally:
        f.close()


@contextmanager
def journal_lock(paths, *, timeout_s):
    f = _flock(paths.journal_lock, True, timeout_s)
    try:
        yield
    finally:
        f.close()


def _lines(paths):
    p = Path(paths.journal)
    return p.read_bytes().splitlines() if p.exists() else []


def journal_append(paths, rec):
    lines = _lines(paths)
    prev = _sha(lines[-1]) if lines else "0" * 64
    seq = (json.loads(lines[-1])["seq"] + 1) if lines else 0
    r = dict(rec)
    r.update(seq=seq, time_utc=_now(), prev_sha256=prev)
    r.setdefault("schema", "tfm.gate.journal.v1")
    append_jsonl_fsync(paths.journal, r)
    return r


def journal_read(paths):
    out, prev = [], "0" * 64
    for i, ln in enumerate(_lines(paths)):
        r = json.loads(ln)
        if MUT != "io_no_chain_check" and (r.get("prev_sha256") != prev or r.get("seq") != i):
            raise JournalCorrupt(f"line {i}")
        prev = _sha(ln)
        out.append(r)
    return out


def stop_present(paths):
    for p in (Path(paths.stop), Path("/tmp/agent_halt")):
        if p.exists():
            try:
                return json.loads(p.read_text() or "{}") or {"path": str(p)}
            except ValueError:
                return {"path": str(p)}
    return None


def write_stop(paths, *, reason, who):
    if MUT == "io_stop_takes_journal_lock":
        with journal_lock(paths, timeout_s=30):
            pass
    rec = {"schema": "tfm.gate.stop.v1", "set_utc": _now(), "who": who, "reason": reason, "epoch": time.time()}
    atomic_write_json(paths.stop, rec)
    append_jsonl_fsync(paths.stop_history, dict(rec, action="set"))
    return rec


def clear_stop(paths, *, reason, who="owner"):
    Path(paths.stop).unlink(missing_ok=True)
    rec = {"schema": "tfm.gate.stop.v1", "set_utc": _now(), "who": who, "reason": reason, "epoch": time.time(),
           "action": "clear"}
    append_jsonl_fsync(paths.stop_history, rec)
    return rec
