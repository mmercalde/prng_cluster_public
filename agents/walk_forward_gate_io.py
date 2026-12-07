#!/usr/bin/env python3
"""[ITEM7 Lane 1, U3, milestone M0] Gate state I/O, the journal and the locks.

Contract: docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md section 2.1 (frozen interface),
section 2.5 (files under gate_state/) and section 4.2 (Q6: two locks, STOP without the journal lock,
one generation reference). Plan v3 section B.10 (one journal, one commit point).

Shared by the gate core (U2: agents/walk_forward_gate.py, scripts/walk_forward_gate.py) and the
apply path (U3: agents/walk_forward_gate_apply.py, the loop hook in agents/watcher_loop.py).

Rules this module enforces itself (not left to callers):
  * Lock order (Q6): instance_lock -> loop WorkspaceClaim -> journal_lock. A process that holds a
    later lock and asks for an earlier one gets GateError LOCK_ORDER. The loop registers its
    WorkspaceClaim with note_workspace_claim() so the order can be checked in-process.
  * journal_lock is not re-entrant (flock is per open file description; a second flock from the
    same process on a new descriptor would wait on itself): LOCK_REENTRY.
  * journal_append refuses unless the caller holds journal_lock (JOURNAL_LOCK_NOT_HELD).
  * assert_no_journal_lock() is called before any child process starts (the journal lock is never
    held across a child, section 4.2 item 1).
  * write_stop takes no lock at all (section 4.2 item 2).
  * The state root and the stop file are refused under /tmp or /dev/shm, and the state root is
    refused inside the main tree when the repository is a different working tree (STATE_ROOT_REFUSED).

Nothing here reads a draw value. Nothing here starts a process.
"""
import contextlib
import errno
import fcntl
import hashlib
import json
import os
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_JOURNAL = "tfm.gate.journal.v1"
SCHEMA_STOP = "tfm.gate.stop.v1"
SCHEMA_ACTIVE = "tfm.gate.active.v1"
SCHEMA_LOCK_HOLDER = "tfm.gate.lock_holder.v1"

GENESIS_PREV_SHA256 = "0" * 64

# /tmp/agent_halt is honoured as a stop (plan v2 B.11). Value read from the landed kill switch's
# default: agents/safety/kill_switch.py:60 `halt_file_path: str = "/tmp/agent_halt"`. A test
# (tests/test_walk_forward_gate_apply.py G25 agent_halt) re-reads that default so a change there
# turns this red instead of drifting.
AGENT_HALT_PATH = "/tmp/agent_halt"

# Paths refused for durable gate state (brief 2.1 StateRootRefused; v2 B.11 "/tmp stop path refused").
REFUSED_PREFIXES = ("/tmp", "/dev/shm")

# Journal record types and their writer unit (brief 2.1 table). An unknown type is refused, so a
# typo cannot create a record no reader understands.
JOURNAL_TYPES = frozenset({
    # U2
    "TRY_DECLARED", "TRY_ENDED", "SLICE_EXPOSURE_READ", "REQUEST_SEEN", "INTAKE_STATE",
    "ENTITLEMENT",
    # U3
    "INTENT", "STAGING_CLAIM", "STAGED", "COMMITTED", "CONFIRMED", "FAILED", "PASS_STALE",
    "ABORTED", "COOLDOWN_RESET",
    "ROLLBACK_INTENT", "ROLLBACK_STAGING_CLAIM", "ROLLBACK_STAGED", "ROLLBACK_COMMITTED",
    "ROLLBACK_CONFIRMED",
    # [s99f P-3a/P-3b] U3: active.json not bound to the last commit line (refused by the loop
    # hook); the owner's restore of it from that line
    "ACTIVE_REFUSED", "ACTIVE_RESTORED",
    # [s99f4 X3-3] the owner adopted the journal head as it is (no head mark, or a mark refused)
    "JOURNAL_HEAD_ADOPTED",
    # [s109p A5-2c] U2: one calibration run (its write-once record's sha256), so the geometry's
    # first and governing runs are read from the chained journal, not calibration/runs.jsonl
    "CALIBRATION_RUN",
})
COMMIT_TYPES = ("COMMITTED", "ROLLBACK_COMMITTED")
COMMON_FIELDS = ("schema", "seq", "time_utc", "prev_sha256", "type", "decision_id", "slice",
                 "try_index")

# lock ranks (Q6 order)
RANK_INSTANCE, RANK_WORKSPACE, RANK_JOURNAL = 0, 1, 2
_RANK_NAME = {RANK_INSTANCE: "instance_lock", RANK_WORKSPACE: "workspace_claim",
              RANK_JOURNAL: "journal_lock"}


# --------------------------------------------------------------------------- errors ----
class GateError(Exception):
    """Base of every gate error. `.code` is UPPER_SNAKE; str(e) = f"{code}: {detail}".

    Subclasses fix their code: LockBusy("detail"). The base takes the code first:
    GateError("BLOB_MISMATCH", "detail")."""

    code = None

    def __init__(self, *args, code=None, detail=None):
        cls_code = type(self).__dict__.get("code") if type(self) is not GateError else None
        if cls_code is None:
            # walk the MRO for a fixed code (a subclass of a subclass keeps its parent's code)
            for k in type(self).__mro__[:-2]:
                if k is not GateError and k.__dict__.get("code"):
                    cls_code = k.__dict__["code"]
                    break
        if cls_code is not None and code is None:
            c = cls_code
            d = detail if detail is not None else (args[0] if args else "")
        else:
            c = code if code is not None else (args[0] if args else "GATE_ERROR")
            d = detail if detail is not None else (args[1] if len(args) > 1 else "")
        self.code = str(c)
        self.detail = d if isinstance(d, str) else canonical(d)
        super().__init__(f"{self.code}: {self.detail}" if self.detail else self.code)

    def __str__(self):
        return f"{self.code}: {self.detail}" if self.detail else self.code


class LockBusy(GateError):
    code = "LOCK_BUSY"


class StopPresent(GateError):
    code = "STOP_PRESENT"


class JournalCorrupt(GateError):
    code = "JOURNAL_CORRUPT"


class JournalHeadMismatch(JournalCorrupt):
    """[s99f4 X3-3] The journal does not reach the head mark kept beside it (shorter, or another
    line at the mark's seq), or the mark is absent for a journal that has lines."""
    code = "JOURNAL_HEAD_MISMATCH"


class StateRootRefused(GateError):
    code = "STATE_ROOT_REFUSED"


class StateRootUnset(StateRootRefused):
    """[s99f R-4] config state_root null/empty/relative (or a relative stop_file): each clone or
    worktree would resolve its own <repo>/gate_state, its own journal, its own try budget and its own
    alpha on the active slice. One absolute folder, set by the owner, is the only accepted value."""
    code = "STATE_ROOT_UNSET"


# --------------------------------------------------------------------------- basics ----
def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_bytes(obj):
    return canonical(obj).encode("ascii")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_obj(obj):
    return sha256_bytes(canonical_bytes(obj))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _real(p):
    return os.path.realpath(os.path.abspath(str(p)))


def _inside(child, parent):
    c, r = _real(child), _real(parent)
    return c == r or c.startswith(r.rstrip(os.sep) + os.sep)


def _mkdirs(path):
    """mkdir -p with a directory fsync of every parent that was created."""
    p = Path(path)
    created = []
    probe = p
    while not probe.exists():
        created.append(probe)
        probe = probe.parent
    p.mkdir(parents=True, exist_ok=True)
    for c in reversed(created):
        fsync_dir(c.parent)


# --------------------------------------------------------------------------- paths ----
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


def main_tree_of(repo_root):
    """The main working tree of the repository that holds repo_root (live check: the parent of
    `git rev-parse --git-common-dir`). None when repo_root is not in a git repository."""
    try:
        p = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "--path-format=absolute",
                            "--git-common-dir"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0 or not p.stdout.strip():
        return None
    common = Path(p.stdout.strip())
    return Path(_real(common.parent)) if common.name == ".git" else None


def _refused_prefix(path):
    r = _real(path)
    for pre in REFUSED_PREFIXES:
        if r == pre or r.startswith(pre + os.sep):
            return pre
    return None


def _resolve(repo_root, value, default):
    v = value if value not in (None, "") else default
    p = Path(str(v)).expanduser()
    if not p.is_absolute():
        p = Path(repo_root) / p
    return Path(os.path.abspath(str(p)))


def gate_paths(cfg, repo_root):
    """GatePaths from the config's "state_root" and "stop_file" (default <state_root>/STOP).
    [s99f R-4/R-5] state_root must be an absolute path (null, empty or relative: StateRootUnset,
    code STATE_ROOT_UNSET), so every clone, worktree and the reservation (utils/gate_reservation.py)
    resolve the same folder; a relative stop_file is refused the same way. Refused
    (StateRootRefused): either path under /tmp or /dev/shm; the state root inside the main tree
    while repo_root is another working tree (the optuna-storage leak pattern)."""
    cfg = cfg if isinstance(cfg, dict) else {}
    repo_root = Path(_real(repo_root))
    sr = cfg.get("state_root")
    if not isinstance(sr, str) or not sr.strip() or not Path(sr).expanduser().is_absolute():
        raise StateRootUnset(f"state_root {sr!r} is not an absolute path; the gate state is one "
                             f"folder shared by every tree (set it in the gate config)")
    sf = cfg.get("stop_file")
    if sf not in (None, "") and (not isinstance(sf, str)
                                 or not Path(sf).expanduser().is_absolute()):
        raise StateRootUnset(f"stop_file {sf!r} is not an absolute path (null = <state_root>/STOP)")
    root = _resolve(repo_root, sr, "gate_state")
    stop = _resolve(repo_root, sf, str(root / "STOP"))
    for what, p in (("state_root", root), ("stop_file", stop)):
        pre = _refused_prefix(p)
        if pre:
            raise StateRootRefused(f"{what} {p} is under {pre} (durable gate state only)")
    main = main_tree_of(repo_root)
    if main is not None and _real(main) != _real(repo_root):
        for what, p in (("state_root", root), ("stop_file", stop)):
            if _inside(p, main):
                raise StateRootRefused(f"{what} {p} is inside the main tree {main} while the "
                                       f"repository is {repo_root}")
    return GatePaths(
        root=root, journal=root / "journal.jsonl", journal_lock=root / ".journal.lock",
        instance_lock=root / ".instance.lock", stop=stop,
        stop_history=root / "stop_history.jsonl", active=root / "active.json",
        blobs=root / "blobs", checkpoints=root / "checkpoints", staging=root / "staging",
        tries=root / "tries", exposures=root / "gate_exposures.jsonl",
        inspected=root / "inspected_ranges.jsonl", requests=root / "requests.jsonl")


def gate_paths_if_set(cfg, repo_root):
    """[s99f R-4/D-STATE] For READERS of gate state (utils/gate_reservation.py, status views): the
    same resolution as gate_paths, except that an unset state_root (null, empty or relative:
    StateRootUnset) returns None instead of raising, so the reader can fail closed on its own terms
    (e.g. the reservation verifies no gate_try). Every other refusal (/tmp, /dev/shm, the main tree
    from a worktree, a relative stop_file) still raises. Writers call gate_paths."""
    cfg = cfg if isinstance(cfg, dict) else {}
    sr = cfg.get("state_root")
    if not isinstance(sr, str) or not sr.strip() or not Path(sr).expanduser().is_absolute():
        return None
    return gate_paths(cfg, repo_root)


def ensure_root(paths):
    _mkdirs(paths.root)
    return paths.root


# --------------------------------------------------------------------------- writes ----
def atomic_write_json(path, obj):
    """Canonical JSON (ASCII), temp in the same directory, fsync, os.replace, directory fsync.
    Returns the sha256 of the bytes written."""
    p = Path(path)
    _mkdirs(p.parent)
    data = canonical_bytes(obj)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink()
    fsync_dir(p.parent)
    return sha256_bytes(data)


def _write_all(fd, b):
    view = memoryview(b)
    while view:
        n = os.write(fd, view)
        view = view[n:]


def append_jsonl_fsync(path, obj):
    """One canonical line, one O_APPEND write, fsync of the file (and of the directory when the file
    is new). Returns the sha256 of the line bytes without the trailing newline."""
    p = Path(path)
    _mkdirs(p.parent)
    line = canonical_bytes(obj)
    new = not p.exists()
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o644)
    try:
        _write_all(fd, line + b"\n")
        os.fsync(fd)
    finally:
        os.close(fd)
    if new:
        fsync_dir(p.parent)
    return sha256_bytes(line)


def put_blob(paths, src_bytes):
    """Write-once content-addressed blob, mode 0444. An existing blob must hash to its name
    (BLOB_MISMATCH otherwise). Returns the sha256."""
    if not isinstance(src_bytes, (bytes, bytearray)):
        raise GateError("BLOB_TYPE", "put_blob takes bytes")
    sha = sha256_bytes(bytes(src_bytes))
    _mkdirs(paths.blobs)
    final = Path(paths.blobs) / sha
    if final.exists():
        if sha256_file(final) != sha:
            raise GateError("BLOB_MISMATCH", f"{final} does not hash to its name")
        return sha
    tmp = final.with_name(f".{sha}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "wb") as f:
            f.write(bytes(src_bytes))
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o444)
        try:
            os.link(tmp, final)          # fails if another writer got there first: never replaced
        except FileExistsError:
            if sha256_file(final) != sha:
                raise GateError("BLOB_MISMATCH", f"{final} does not hash to its name")
    finally:
        if tmp.exists():
            tmp.unlink()
    fsync_dir(paths.blobs)
    return sha


def read_blob(paths, sha):
    """The blob's bytes, re-hashed. Missing: BLOB_MISSING. Changed: BLOB_MISMATCH."""
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise GateError("BLOB_REF_INVALID", repr(sha))
    p = Path(paths.blobs) / sha
    try:
        data = p.read_bytes()
    except FileNotFoundError:
        raise GateError("BLOB_MISSING", str(p))
    if sha256_bytes(data) != sha:
        raise GateError("BLOB_MISMATCH", str(p))
    return data


# --------------------------------------------------------------------------- locks ----
_held = threading.local()


def _held_ranks():
    s = getattr(_held, "ranks", None)
    if s is None:
        s = _held.ranks = []
    return s


def held_locks():
    """Names of the gate-order locks this thread holds, in acquisition order."""
    return [_RANK_NAME[r] for r in _held_ranks()]


def _check_order(rank):
    held = _held_ranks()
    if rank in held:
        raise GateError("LOCK_REENTRY", f"{_RANK_NAME[rank]} is already held by this process")
    later = [r for r in held if r > rank]
    if later:
        raise GateError("LOCK_ORDER", f"acquiring {_RANK_NAME[rank]} while holding "
                                      f"{', '.join(_RANK_NAME[r] for r in later)} (Q6 order: "
                                      "instance_lock -> workspace_claim -> journal_lock)")


def journal_lock_held():
    return RANK_JOURNAL in _held_ranks()


def assert_no_journal_lock(what="a child process"):
    """Called before any child starts: the journal lock is never held across a child (Q6)."""
    if journal_lock_held():
        raise GateError("JOURNAL_LOCK_ACROSS_CHILD", f"journal_lock is held while starting {what}")


@contextlib.contextmanager
def note_workspace_claim():
    """The loop's WorkspaceClaim (agents/watcher_loop.py WorkspaceClaim) registered in the gate lock
    order. The claim itself is taken by the loop; this only checks and records the order."""
    _check_order(RANK_WORKSPACE)
    _held_ranks().append(RANK_WORKSPACE)
    try:
        yield
    finally:
        _held_ranks().remove(RANK_WORKSPACE)


def _holder_text(fd):
    try:
        return os.pread(fd, 4096, 0).decode("ascii", "replace").strip() or "?"
    except OSError:
        return "?"


@contextlib.contextmanager
def instance_lock(paths, *, role, block=False):
    """flock LOCK_EX on <root>/.instance.lock, held for one --serve life or one --test. Busy and
    block False: LockBusy naming the holder. The fd is O_CLOEXEC; children never inherit it."""
    _check_order(RANK_INSTANCE)
    ensure_root(paths)
    fd = os.open(str(paths.instance_lock), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if block else fcntl.LOCK_NB))
        except OSError as e:
            if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                raise LockBusy(f"instance lock held: {_holder_text(fd)}")
            raise
    except BaseException:
        os.close(fd)
        raise
    try:
        os.ftruncate(fd, 0)
        os.pwrite(fd, canonical_bytes({"schema": SCHEMA_LOCK_HOLDER, "pid": os.getpid(),
                                        "role": str(role), "since": utc_now()}), 0)
        _held_ranks().append(RANK_INSTANCE)
        yield fd
    finally:
        if RANK_INSTANCE in _held_ranks():
            _held_ranks().remove(RANK_INSTANCE)
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


LOCK_POLL_S = 0.01


@contextlib.contextmanager
def journal_lock(paths, *, timeout_s):
    """flock LOCK_EX on <root>/.journal.lock for one SHORT section (append one record, or
    read-decide-append). Waits at most timeout_s, then LockBusy. Never held across a child."""
    _check_order(RANK_JOURNAL)
    ensure_root(paths)
    fd = os.open(str(paths.journal_lock), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as e:
                if e.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                    raise
                if time.monotonic() >= deadline:
                    raise LockBusy(f"journal lock not acquired in {timeout_s}s")
                time.sleep(LOCK_POLL_S)
    except BaseException:
        os.close(fd)
        raise
    _held_ranks().append(RANK_JOURNAL)
    try:
        yield fd
    finally:
        if RANK_JOURNAL in _held_ranks():
            _held_ranks().remove(RANK_JOURNAL)
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


# --------------------------------------------------------------------------- journal ----
def _journal_lines(paths):
    """[(line_bytes, obj)] of complete lines; raises JournalCorrupt on a torn tail or a line that
    is not a record. A torn tail is reported with code JOURNAL_CORRUPT and detail 'torn tail'."""
    p = Path(paths.journal)
    if not p.is_file():
        return []
    data = p.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        raise JournalCorrupt(f"torn tail at byte {cut} of {p}")
    out = []
    for i, line in enumerate(data.split(b"\n")[:-1] if data else []):
        try:
            obj = json.loads(line.decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            raise JournalCorrupt(f"line {i + 1} of {p} is not JSON")
        if not isinstance(obj, dict):
            raise JournalCorrupt(f"line {i + 1} of {p} is not an object")
        out.append((line, obj))
    return out


SCHEMA_JOURNAL_HEAD = "tfm.gate.journal_head.v1"


def journal_head_path(paths):
    """[s99f4 X3-3] <root>/journal.head.json: {seq, line_sha256} of the newest durable journal line,
    rewritten after every append. The chain alone cannot see a journal cut back to an earlier
    whole-line prefix; the mark, kept outside the journal, can."""
    return Path(paths.root) / "journal.head.json"


def _read_head(paths):
    """The head mark, or None when absent. Unreadable or malformed: JournalHeadMismatch."""
    obj, err = _read_json_file(journal_head_path(paths))
    if obj is None and err == "missing":
        return None
    if not isinstance(obj, dict) or obj.get("schema") != SCHEMA_JOURNAL_HEAD or \
            not isinstance(obj.get("seq"), int) or isinstance(obj.get("seq"), bool) or \
            obj["seq"] < 1 or not isinstance(obj.get("line_sha256"), str):
        raise JournalHeadMismatch(f"{journal_head_path(paths)} is not a head mark ({err or 'fields'})")
    return obj


def _check_head(paths, head, lines):
    """The journal must reach the mark: at least head.seq lines, line head.seq hashing to the mark.
    No mark with lines present is refused too (a removed mark would otherwise hide a cut); the
    owner's repair is journal_head_adopt()."""
    if head is None:
        if lines:
            raise JournalHeadMismatch(f"{journal_head_path(paths)} is absent for a journal of "
                                      f"{len(lines)} lines; the owner adopts the head "
                                      "(walk_forward_gate_io.journal_head_adopt)")
        return
    if len(lines) < head["seq"]:
        raise JournalHeadMismatch(f"the journal has {len(lines)} lines; its head mark names line "
                                  f"{head['seq']} (durable lines are missing)")
    if sha256_bytes(lines[head["seq"] - 1][0]) != head["line_sha256"]:
        raise JournalHeadMismatch(f"line {head['seq']} is not the line the head mark names "
                                  f"({head['line_sha256'][:12]})")


def _write_head(paths, seq, line_sha256):
    atomic_write_json(journal_head_path(paths), {"schema": SCHEMA_JOURNAL_HEAD, "seq": int(seq),
                                                 "line_sha256": line_sha256})


def journal_read(paths):
    """Every record, after verifying the chain: schema, seq = 1, 2, ..., prev_sha256 = sha256 of the
    previous line's bytes (genesis = 64 zeros), each line canonical. JournalCorrupt on any break.
    [s99f4 X3-3] Then the head mark (journal_head_path): JournalHeadMismatch when the journal does
    not reach it. The mark is read BEFORE the journal: a line is appended before its mark, so an
    append running meanwhile never looks like a cut."""
    head = _read_head(paths)
    lines = _journal_lines(paths)
    recs = _verify_chain(lines)
    _check_head(paths, head, lines)
    return recs


def _verify_chain(lines):
    recs = []
    prev = GENESIS_PREV_SHA256
    for i, (line, obj) in enumerate(lines):
        if obj.get("schema") != SCHEMA_JOURNAL:
            raise JournalCorrupt(f"line {i + 1}: schema {obj.get('schema')!r}")
        if obj.get("seq") != i + 1:
            raise JournalCorrupt(f"line {i + 1}: seq {obj.get('seq')!r}")
        if obj.get("prev_sha256") != prev:
            raise JournalCorrupt(f"line {i + 1}: prev_sha256 chain broken")
        if canonical_bytes(obj) != line:
            raise JournalCorrupt(f"line {i + 1}: not canonical (edited after writing)")
        if obj.get("type") not in JOURNAL_TYPES:
            raise JournalCorrupt(f"line {i + 1}: unknown type {obj.get('type')!r}")
        prev = sha256_bytes(line)
        recs.append(obj)
    return recs


def journal_tail_sha256(paths):
    lines = _journal_lines(paths)
    return sha256_bytes(lines[-1][0]) if lines else GENESIS_PREV_SHA256


def journal_append(paths, rec):
    """Append one record. The caller MUST hold journal_lock (JOURNAL_LOCK_NOT_HELD otherwise).
    Adds schema, seq, time_utc and prev_sha256; decision_id, slice and try_index default to null.
    The chain is verified first (JournalCorrupt refuses the append). Returns the record written."""
    if not journal_lock_held():
        raise GateError("JOURNAL_LOCK_NOT_HELD", "journal_append outside journal_lock")
    if not isinstance(rec, dict) or rec.get("type") not in JOURNAL_TYPES:
        raise GateError("JOURNAL_TYPE_UNKNOWN", repr(rec.get("type") if isinstance(rec, dict)
                                                     else rec))
    # [s99f blind F5] brief 2.1 :129 / :138: schema is a common field the caller may name; it must
    # be the journal schema. seq, time_utc and prev_sha256 are added here and never supplied.
    if "schema" in rec and rec["schema"] != SCHEMA_JOURNAL:
        raise GateError("JOURNAL_FIELD_RESERVED", f"schema {rec['schema']!r} != {SCHEMA_JOURNAL}")
    for k in ("seq", "time_utc", "prev_sha256"):
        if k in rec:
            raise GateError("JOURNAL_FIELD_RESERVED", k)
    recs = journal_read(paths)
    out = dict(rec)
    out.setdefault("decision_id", None)
    out.setdefault("slice", None)
    out.setdefault("try_index", None)
    out.update(schema=SCHEMA_JOURNAL, seq=len(recs) + 1, time_utc=utc_now(),
               prev_sha256=journal_tail_sha256(paths))
    ensure_root(paths)
    line_sha = append_jsonl_fsync(paths.journal, out)
    _write_head(paths, out["seq"], line_sha)          # [s99f4 X3-3] after the line is durable
    return out


def journal_head_adopt(paths, *, reason, who="owner"):
    """[s99f4 X3-3] The owner's repair when journal_read refuses JOURNAL_HEAD_MISMATCH (no head mark
    for an existing journal, or a journal that does not reach its mark), never automatic. Under
    journal_lock: the chain must verify; the refused mark (if any) is kept aside as
    journal.head.json.refused.<time>; one JOURNAL_HEAD_ADOPTED line records the mark found and the
    line count adopted, and the mark is rewritten from that line. Returns the line."""
    if who != "owner":
        raise GateError("HEAD_ADOPT_REFUSED", f"who={who!r}; only the owner adopts the journal head")
    if not str(reason or "").strip():
        raise GateError("HEAD_ADOPT_REASON", "adopting the journal head needs a reason")
    if not journal_lock_held():
        raise GateError("JOURNAL_LOCK_NOT_HELD", "journal_head_adopt outside journal_lock")
    hp = journal_head_path(paths)
    found, _err = _read_json_file(hp)
    lines = _journal_lines(paths)
    _verify_chain(lines)
    aside = None
    if os.path.lexists(hp):
        aside = str(hp) + ".refused." + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        os.replace(hp, aside)
        fsync_dir(hp.parent)
    out = {"type": "JOURNAL_HEAD_ADOPTED", "decision_id": None, "slice": None, "try_index": None,
           "who": who, "reason": str(reason), "adopted_lines": len(lines),
           "mark_found": found if isinstance(found, dict) else None, "mark_set_aside": aside,
           "schema": SCHEMA_JOURNAL, "seq": len(lines) + 1, "time_utc": utc_now(),
           "prev_sha256": sha256_bytes(lines[-1][0]) if lines else GENESIS_PREV_SHA256}
    _write_head(paths, out["seq"], append_jsonl_fsync(paths.journal, out))
    journal_read(paths)
    return out


def journal_repair_torn_tail(paths, *, who):
    """A crash inside append_jsonl_fsync can leave a last line without its newline. That record was
    never durable (the append returns only after fsync), so it never happened. Under journal_lock:
    the torn bytes are saved to <root>/journal_torn/<time>.bin and cut off. Returns the saved path
    or None. Any other corruption is left alone and raised by journal_read."""
    if not journal_lock_held():
        raise GateError("JOURNAL_LOCK_NOT_HELD", "journal_repair_torn_tail outside journal_lock")
    p = Path(paths.journal)
    if not p.is_file():
        return None
    data = p.read_bytes()
    if not data or data.endswith(b"\n"):
        return None
    cut = data.rfind(b"\n") + 1
    torn = data[cut:]
    # [s99f4 X3-3] a line is marked only after its fsync, so a crash tail is never a marked line:
    # cutting one would drop a durable record (refused; the owner looks)
    head = _read_head(paths)
    if head is not None and data[:cut].count(b"\n") < head["seq"]:
        raise JournalHeadMismatch(f"the torn tail at byte {cut} is line {head['seq']}, which the "
                                  "head mark names as durable; not a crash tail, nothing cut")
    side = Path(paths.root) / "journal_torn" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".bin")
    _mkdirs(side.parent)
    with open(side, "wb") as f:
        f.write(canonical_bytes({"who": str(who), "offset": cut, "len": len(torn)}) + b"\n" + torn)
        f.flush()
        os.fsync(f.fileno())
    fsync_dir(side.parent)
    fd = os.open(str(p), os.O_RDWR)
    try:
        os.ftruncate(fd, cut)
        os.fsync(fd)
    finally:
        os.close(fd)
    journal_read(paths)          # what is left must verify
    return str(side)


# --------------------------------------------------------------------------- stop ----
def _read_json_file(p):
    try:
        return json.loads(Path(p).read_bytes().decode("utf-8")), None
    except FileNotFoundError:
        return None, "missing"
    except (ValueError, UnicodeDecodeError, OSError) as e:
        return None, f"malformed: {type(e).__name__}"


def stop_present(paths, *, agent_halt=None):
    """The gate STOP file or the WATCHER kill-switch file (/tmp/agent_halt,
    agents/safety/kill_switch.py:60). Returns a dict naming which, or None. Fail closed: a STOP
    that cannot be read (malformed, permission) still counts as present."""
    halt = AGENT_HALT_PATH if agent_halt is None else agent_halt
    try:
        exists = os.path.lexists(paths.stop)
    except OSError:
        exists = True
    if exists:
        obj, err = _read_json_file(paths.stop)
        out = {"source": "gate_stop", "path": str(paths.stop)}
        if isinstance(obj, dict):
            out.update({k: obj.get(k) for k in ("set_utc", "who", "reason", "epoch")})
        else:
            out["unreadable"] = err or "not an object"
        return out
    dangling = _dangling_sets(paths)
    if dangling:
        # [s99f F-2] a SET line with no CLEAR and no STOP file (write_stop crashed after its first
        # write, or clear_stop after its unlink): fail closed, the stop holds until clear_stop
        e = dangling[-1]
        return {"source": "gate_stop", "path": str(paths.stop), "no_stop_file": True,
                **{k: e.get(k) for k in ("set_utc", "who", "reason", "epoch")}}
    if halt and os.path.lexists(halt):
        return {"source": "agent_halt", "path": str(halt)}
    return None


def _dangling_sets(paths):
    """SET lines of stop_history with no CLEAR for their epoch (any STOP file is not looked at)."""
    open_ = {}
    for e in read_stop_history(paths):
        if e.get("event") == "SET":
            open_[e.get("epoch")] = e
        elif e.get("event") == "CLEAR":
            open_.pop(e.get("epoch"), None)
    return list(open_.values())


def read_stop_history(paths):
    out = []
    p = Path(paths.stop_history)
    if not p.is_file():
        return out
    for line in p.read_bytes().split(b"\n"):
        if not line.strip():
            continue
        try:
            o = json.loads(line.decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            continue                 # a torn history line is not an event
        if isinstance(o, dict) and o.get("schema") == SCHEMA_STOP:
            out.append(o)
    return out


def _file_set_utc(paths, obj):
    """set_utc of a live STOP file: its own field, else (hand-made or unreadable) the file mtime.
    [s99f4 X3-7] The field counts only when it parses as an ISO-8601 time with a zone; it is then
    written in this module's form (intervals are compared as strings). Otherwise: the mtime."""
    su = obj.get("set_utc") if isinstance(obj, dict) else None
    if isinstance(su, str) and su:
        try:
            dt = datetime.fromisoformat(su[:-1] + "+00:00" if su.endswith("Z") else su)
        except ValueError:
            dt = None
        if dt is not None and dt.tzinfo is not None:
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    try:
        t = os.lstat(paths.stop).st_mtime
    except OSError:
        t = time.time()
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _orphan_stop(paths, hist=None):
    """[s99f F-2] A live STOP file whose epoch has no SET line in stop_history (a crash between the
    two writes of an older write_stop, or a STOP made by hand). Returns the SET line it should have
    ({epoch, set_utc, ...}) or None when the file is absent or already recorded."""
    try:
        exists = os.path.lexists(paths.stop)
    except OSError:
        exists = True
    if not exists:
        return None
    obj, _err = _read_json_file(paths.stop)
    hist = read_stop_history(paths) if hist is None else hist
    sets, open_ = set(), set()
    for e in hist:
        if e.get("event") == "SET":
            sets.add(e.get("epoch"))
            open_.add(e.get("epoch"))
        elif e.get("event") == "CLEAR":
            open_.discard(e.get("epoch"))
    ep = obj.get("epoch") if isinstance(obj, dict) else None
    if ep is not None and ep in open_:
        return None                  # recorded and not yet cleared: the file is that epoch
    if ep is None or ep in sets:
        ep = 1 + max([e for e in sets if isinstance(e, int)] or [0])
    su = _file_set_utc(paths, obj)
    return {"schema": SCHEMA_STOP, "event": "SET", "epoch": ep, "set_utc": su, "time_utc": su,
            "who": (obj or {}).get("who") if isinstance(obj, dict) else None,
            "reason": (obj or {}).get("reason") if isinstance(obj, dict) else None,
            "recovered": True}


def write_stop(paths, *, reason, who):
    """Set the gate STOP. No journal lock, no instance lock. [s99f F-2] The stop_history SET line is
    written FIRST, then the STOP file atomically: a crash between the two leaves an open interval in
    the history (fail closed: requests made then are STOPPED; clear_stop closes it) and never a live
    STOP that the history does not know. A STOP already present is kept as it is (its epoch stands)
    and a SET_REPEAT line is added (with a recovered SET line first if the file had none). Returns
    the STOP record in force."""
    if not str(reason or "").strip() or not str(who or "").strip():
        raise GateError("STOP_FIELDS", "--stop needs --reason and --who")
    ensure_root(paths)
    cur = stop_present(paths, agent_halt="")
    if cur is not None and cur.get("no_stop_file"):
        # the history holds the SET (an earlier write_stop crashed before the file): write the file
        # for that epoch, then a SET_REPEAT line
        rec = {"schema": SCHEMA_STOP, "set_utc": cur.get("set_utc"), "who": cur.get("who"),
               "reason": cur.get("reason"), "epoch": cur.get("epoch")}
        _mkdirs(Path(paths.stop).parent)
        atomic_write_json(paths.stop, rec)
        append_jsonl_fsync(paths.stop_history, {"schema": SCHEMA_STOP, "event": "SET_REPEAT",
                                                "time_utc": utc_now(), "who": str(who),
                                                "reason": str(reason), "epoch": cur.get("epoch")})
        return dict(rec, source="gate_stop", path=str(paths.stop))
    if cur is not None:
        orphan = _orphan_stop(paths)
        if orphan is not None:
            append_jsonl_fsync(paths.stop_history, orphan)
        append_jsonl_fsync(paths.stop_history, {"schema": SCHEMA_STOP, "event": "SET_REPEAT",
                                                "time_utc": utc_now(), "who": str(who),
                                                "reason": str(reason),
                                                "epoch": orphan["epoch"] if orphan is not None
                                                else cur.get("epoch")})
        return cur
    hist = read_stop_history(paths)
    epoch = 1 + max([e.get("epoch") for e in hist if e.get("event") == "SET"
                     and isinstance(e.get("epoch"), int)] or [0])
    rec = {"schema": SCHEMA_STOP, "set_utc": utc_now(), "who": str(who), "reason": str(reason),
           "epoch": epoch}
    _mkdirs(Path(paths.stop).parent)
    append_jsonl_fsync(paths.stop_history, dict(rec, event="SET", time_utc=rec["set_utc"]))
    atomic_write_json(paths.stop, rec)
    return dict(rec, source="gate_stop", path=str(paths.stop))


def clear_stop(paths, *, reason, who="owner"):
    """Owner only (q6: only the owner removes it; no automatic clearing, P10). Removes the gate STOP
    file and writes a CLEAR line with the epoch it ends. /tmp/agent_halt is not touched; if present
    the result says so. [s99f F-2] A STOP file with no SET line gets a recovered SET line before the
    CLEAR; an open SET interval with no STOP file (a crash after write_stop's first write) is closed
    by a CLEAR line."""
    if who != "owner":
        raise GateError("STOP_CLEAR_REFUSED", f"who={who!r}; only the owner clears the stop")
    if not str(reason or "").strip():
        raise GateError("STOP_FIELDS", "--clear-stop needs --reason")
    cur = stop_present(paths, agent_halt="")
    if cur is None or cur.get("no_stop_file"):
        dangling = [iv for iv in stop_intervals(paths) if iv["clear_utc"] is None]
        if not dangling:
            raise GateError("STOP_ABSENT", str(paths.stop))
        recs = []
        for iv in dangling:
            rec = {"schema": SCHEMA_STOP, "event": "CLEAR", "time_utc": utc_now(), "who": who,
                   "reason": str(reason), "epoch": iv["epoch"], "no_stop_file": True}
            append_jsonl_fsync(paths.stop_history, rec)
            recs.append(rec)
        return dict(recs[-1], cleared=None, still_stopped=stop_present(paths))
    orphan = _orphan_stop(paths)
    if orphan is not None:
        append_jsonl_fsync(paths.stop_history, orphan)
    epoch = orphan["epoch"] if orphan is not None else cur.get("epoch")
    rec = {"schema": SCHEMA_STOP, "event": "CLEAR", "time_utc": utc_now(), "who": who,
           "reason": str(reason), "epoch": epoch}
    os.unlink(paths.stop)
    fsync_dir(Path(paths.stop).parent)
    append_jsonl_fsync(paths.stop_history, rec)
    for e in _dangling_sets(paths):       # [s99f F-2] older SET lines left open by a crash
        append_jsonl_fsync(paths.stop_history, dict(rec, epoch=e.get("epoch"), no_stop_file=True))
    still = stop_present(paths)
    return dict(rec, cleared=str(paths.stop), still_stopped=still)


def stop_intervals(paths):
    """[{epoch, set_utc, clear_utc|None}] from stop_history (Q9c STOP epochs). A request whose
    created_at falls in an interval is STOPPED even when first read after the clear. [s99f F-2] A
    live STOP file with no SET line counts as an open interval from its set_utc (or mtime)."""
    out, open_ = [], {}
    hist = read_stop_history(paths)
    for e in hist:
        if e.get("event") == "SET":
            iv = {"epoch": e.get("epoch"), "set_utc": e.get("set_utc"), "clear_utc": None}
            open_.setdefault(e.get("epoch"), []).append(iv)
            out.append(iv)
        elif e.get("event") == "CLEAR" and e.get("epoch") in open_:
            # [s99f4 X3-6] write_stop takes no lock, so two writers at once can both write SET of
            # the same epoch; the CLEAR of that epoch closes every interval it opened
            for iv in open_.pop(e.get("epoch")):
                iv["clear_utc"] = e.get("time_utc")
    orphan = _orphan_stop(paths, hist)
    if orphan is not None:
        out.append({"epoch": orphan["epoch"], "set_utc": orphan["set_utc"], "clear_utc": None})
    return out


def stopped_at(paths, time_utc):
    """True if time_utc (ISO-8601 Z) falls inside a recorded STOP interval."""
    for iv in stop_intervals(paths):
        if iv["set_utc"] is not None and iv["set_utc"] <= time_utc and \
                (iv["clear_utc"] is None or time_utc < iv["clear_utc"]):
            return True
    return False


# --------------------------------------------------------------------------- active ----
def read_active_raw(paths):
    """active.json as it is on disk (schema checked), or None when absent. No journal check: only the
    commit redo (walk_forward_gate_apply._finish_commit) and reconcile use it."""
    obj, err = _read_json_file(paths.active)
    if obj is None:
        if err == "missing":
            return None
        raise GateError("ACTIVE_CORRUPT", f"{paths.active}: {err}")
    if not isinstance(obj, dict) or obj.get("schema") != SCHEMA_ACTIVE:
        raise GateError("ACTIVE_CORRUPT", f"{paths.active}: schema")
    return obj


def last_commit(recs):
    """The newest COMMITTED or ROLLBACK_COMMITTED line (the generation in force), or None."""
    for r in reversed(recs):
        if r.get("type") in COMMIT_TYPES:
            return r
    return None


def read_active(paths):
    """active.json (tfm.gate.active.v1) or None when absent. The one generation reference
    (section 4.2 item 4): readers use nothing else. Malformed: GateError ACTIVE_CORRUPT.
    [s99f P-3a/P-3b] The journal is the authority: active.json must hash to the active_sha256 of the
    last COMMITTED / ROLLBACK_COMMITTED line (else ACTIVE_MISMATCH: settings written by hand reach no
    step); absent while a commit line exists is ACTIVE_MISSING (never read as genesis); present with
    no commit line is ACTIVE_UNBOUND. Repair: reconcile redoes a commit still open; otherwise the
    owner's walk_forward_gate_apply.restore_active (journaled). The loop hook journals the refusal."""
    obj = read_active_raw(paths)
    recs = journal_read(paths)
    last = last_commit(recs)
    if obj is None:
        if last is not None:
            raise GateError("ACTIVE_MISSING", f"{paths.active} is absent but the journal holds "
                                              f"generation {last.get('generation')} "
                                              f"({last.get('decision_id')}); the owner restores it")
        return None
    if last is None:
        raise GateError("ACTIVE_UNBOUND", f"{paths.active} exists but no commit line names it")
    if sha256_obj(obj) != last.get("active_sha256"):
        raise GateError("ACTIVE_MISMATCH", f"{paths.active} sha256 {sha256_obj(obj)[:12]} is not "
                                           f"the last commit's {str(last.get('active_sha256'))[:12]} "
                                           f"({last.get('decision_id')}); not used")
    why = _commit_unproven(paths, recs, last, obj)
    if why:
        raise GateError("ACTIVE_UNPROVEN", f"{last.get('decision_id')} (seq {last.get('seq')}): "
                                           f"{why}; not used")
    return obj


def _commit_unproven(paths, recs, last, obj):
    """[s99f4 X3-4] A commit line is proven only by what came before it: its own INTENT (or
    ROLLBACK_INTENT) names, as target_settings_blob, the sha256 of the settings in force; and that
    INTENT's source resolves: a settings change to a TRY_ENDED PASS (published PASS, same slice and
    try, its gate_result.json still hashing to the line), a retrain to a standing ENTITLEMENT with
    the settings unchanged, a rollback to a committed change whose previous settings it restores.
    Returns the reason it is not proven, or None."""
    before = [r for r in recs if r["seq"] < last["seq"]]
    want = "ROLLBACK_INTENT" if last.get("type") == "ROLLBACK_COMMITTED" else "INTENT"
    it = next((r for r in before if r.get("type") == want
               and r.get("decision_id") == last.get("decision_id")), None)
    if it is None:
        return f"no {want} line before the commit"
    s_sha = sha256_obj(obj.get("settings"))
    if s_sha != it.get("target_settings_blob") or obj.get("settings_blob_sha256") != s_sha:
        return "the settings in force are not the INTENT's target_settings_blob"
    if want == "ROLLBACK_INTENT":
        tgt = [r for r in before if r.get("decision_id") == it.get("rolls_back")]
        ti = next((r for r in tgt if r.get("type") == "INTENT"), None)
        if ti is None or not any(r.get("type") == "COMMITTED" for r in tgt):
            return f"the rollback names {it.get('rolls_back')!r}, not a committed change"
        if ti.get("prev_settings_blob") != it.get("target_settings_blob"):
            return "the rollback does not restore the settings before the change it undoes"
        return None
    ref = it.get("try_ref") or {}
    if it.get("kind") == "retrain":
        ent = next((r for r in before if r.get("seq") == ref.get("entitlement_seq")), None)
        if ent is None or ent.get("type") != "ENTITLEMENT" or ent.get("state") != "standing":
            return "the retrain names no standing ENTITLEMENT line"
        if it.get("target_settings_blob") != it.get("prev_settings_blob"):
            return "a retrain changed the settings"
        return None
    te = next((r for r in before if r.get("seq") == ref.get("try_ended_seq")), None)
    if te is None or te.get("type") != "TRY_ENDED" or te.get("verdict") != "PASS" or \
            te.get("published") != "PASS" or te.get("slice") != ref.get("slice") or \
            te.get("try_index") != ref.get("try_index") or \
            te.get("gate_result_sha256") != ref.get("gate_result_sha256"):
        return "the INTENT's try_ref is not a TRY_ENDED PASS line"
    gr = Path(paths.tries) / str(te.get("slice")) / str(te.get("try_index")) / "gate_result.json"
    try:
        if sha256_file(gr) != te.get("gate_result_sha256"):
            return f"{gr} does not hash to its TRY_ENDED line"
    except OSError:
        return f"{gr} is missing"
    return None
