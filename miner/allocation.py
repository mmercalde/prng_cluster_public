"""
miner/allocation.py
===================
U-34 option (b): RANGE-MINER workers that stay up across trials. CPU build of
design note v6 (`docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v6.md`),
brief s356a (owner go 2026-12-13 19:21), with attack s352a's G1-G7 and N1-N5
folded in.

One `Allocation` per Step 1 study. It owns (v6 2.1): the id, the record file,
the listening socket, the worker and start tables, the boundary table, the cancel
observer and the reaper thread, the registry of sockets accepted on its listener,
and the close report. It does NOT own leases, stripes, the cohort or the trial's
terminal state: the coordinator stays the only authority for that.

IMPORT RULE (v6 2.1). `miner/range_miner_coordinator.py` must NOT import this
module (the worker reaches the coordinator, and the rig parity gate governs every
file the worker can import). Step 1 imports it and passes the object through; the
coordinator only calls methods on the object it was handed (duck typing). The
per-trial admission logic (`TrialBoundaryGate`) lives here for the same reason and
is driven by the coordinator at its hook points; every terminal decision it makes
is returned to the coordinator, which calls `fail_trial` itself.

ONE CLOCK (attack s352a G3). Every cause offer, every deadline and every ordering
comparison in this module uses ONE monotonic clock of the Step 1 process,
`Allocation.clock` (default `time.perf_counter`, the clock the coordinator's
reader already stamps on every frame, COORD `FRAME_ARRIVAL_ATTR`). Wall time is
carried BESIDE it, for the record only, and every recorded time field names its
clock in its key (`*_mono` / `*_wall`).

With no allocation open, nothing in this module runs, and every existing path is
today's (v6 section 7).
"""
from __future__ import annotations

import base64
import errno
import hashlib
import json
import logging
import os
import queue
import select
import signal
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from miner.range_miner_protocol import (
    BoundaryAckMessage,
    MinerShutdownMessage,
    TrialBoundaryMessage,
    TrialCompleteMessage,
    message_to_bytes,
)

logger = logging.getLogger("miner.allocation")

# ---------------------------------------------------------------------------
# States and names
# ---------------------------------------------------------------------------
ALLOC_NEW = "NEW"
ALLOC_OPEN = "OPEN"
ALLOC_CLOSING = "CLOSING"
ALLOC_CLOSED = "CLOSED"

TC_BOUNDARY_UNCONFIRMED = "boundary_unconfirmed"
TC_CANCELLED = "cancelled"
TC_WORKER_ADMISSION_TIMEOUT = "worker_admission_timeout"   # == COORD's value

UNAVAILABLE = "UNAVAILABLE"
# [s398a X4] the boundary_ack outcome a worker sends when its kernel action (the
# per_trial cache folder) failed; the same string as the worker's stop cause.
ACK_OUTCOME_KERNEL_ACTION_FAILED = "kernel_action_failed"
NOT_RECORDED = "NOT RECORDED"

RECORD_FILE = "allocation_record.json"
CLOSE_REPORT_FILE = "close_report.json"
CANCEL_FILE = "CANCEL"

# Starting values that are DESIGN CHOICES, not measurements (v6 4.3, 9). Each is a
# setting; the measurement that sets its final value is named.
DEFAULT_OBSERVER_PERIOD_S = 0.5          # M6
DEFAULT_SEND_TIMEOUT_S = 2.0             # M4
DEFAULT_BOUNDARY_ACK_TIMEOUT_S = 15.0    # = serve_read_deadline (COORD:9646); M7
DEFAULT_GRACE_S = 15.0                   # PWC:285; M2
DEFAULT_POST_KILL_CHECK_S = 10.0         # PWC:1817-1822
# [s352a G1] How many serve passes an expired ack window may be deferred because
# the drain ended on its budget. A design choice (bounded by construction); the
# expiry is ALSO declared at once on a pass that dequeued a frame stamped after
# the deadline, or on an `empty` drain, whichever comes first.
DEFAULT_EXPIRY_MAX_DEFERRED_PASSES = 8


class AllocationError(RuntimeError):
    """`open()` refused, or the allocation used outside its state machine."""


class BetweenTrialCheckFailed(AllocationError):
    """[s365a] `begin_trial()`: one of the seven checks of v6 Q9 failed (or could
    not be observed). The reserved tuple is voided, the allocation closes, and
    this names the check and what it read."""

    def __init__(self, check: str, detail: str):
        super().__init__(f"between-trial check {check} failed: {detail}")
        self.check, self.detail = check, detail


_NOT_GIVEN = object()

# The seven between-trial checks of v6 Q9, in the order listed there (the first
# failure is the cause). Names are this build's; the content is v6's.
BETWEEN_TRIAL_CHECKS = (
    "1_commit_read_back",
    "2_ingest_and_checkpoint",
    "3_held_reservations_zero",
    "4_old_coordinator_stopped",
    "5_listener_same_and_open",
    "6_workers_alive",
    "7_per_run_provenance",
)


def _resolve_staging_or_refuse(staging_dir: Optional[str],
                               miner_output_dir: Optional[str]) -> str:
    """v6 3.6 [v5.1 R5]: the coordinator's own resolver, same two inputs as
    `run_trial_miner`; only its refusal becomes `OPEN_FAILED: no staging_dir`.
    Imported here, lazily: COORD must not import this module (v6 2.1); the other
    direction is allowed."""
    from miner.range_miner_coordinator import resolve_coordinator_staging_dir
    try:
        return resolve_coordinator_staging_dir(staging_dir, miner_output_dir, warn=False)
    except Exception as exc:                          # noqa: BLE001 - named below
        raise AllocationError(f"no staging_dir: {type(exc).__name__}: {exc}") from exc


def held_reservations_by_run(db_path: str) -> Dict[str, int]:
    """Held reservations across ALL runs in that ledger (v6 Q9 item 3; the sum
    is global, COORD:1505-1523), by run id. Plain read through the coordinator's
    own ledger class, the way every trial opens it."""
    from miner.range_miner_coordinator import MinerLedger
    led = MinerLedger(db_path)
    with led._conn() as conn:
        rows = conn.execute(
            "SELECT run_id, COUNT(*) AS n FROM reservations WHERE status='held' "
            "GROUP BY run_id").fetchall()
    return {r["run_id"]: int(r["n"]) for r in rows if int(r["n"])}


class AllocationReaders:
    """[s398a X5, s352a G6] The step-5 helpers for the production route. Step 1
    builds one, passes `staging` and `census` to `Allocation(...)` and then binds
    the allocation (`readers.alloc = alloc`); both run on the reaper's bounded
    helpers. `staging` reads the held reservations from the ledger the allocation
    resolved at `open()` (`ledger_db_path`), split into this allocation's runs and
    the others (another study sharing the ledger, READY_s365a §7 q5); `census`
    re-observes the reader threads the coordinator handed over (`keep_readers`)."""

    def __init__(self) -> None:
        self.alloc: Optional["Allocation"] = None

    def staging(self, run_ids: List[str]) -> Any:
        a = self.alloc
        db = getattr(a, "ledger_db_path", None)
        if not db:
            return f"{NOT_RECORDED}: no ledger path resolved at open"
        if not os.path.exists(db):
            return f"{NOT_RECORDED}: no ledger at {db}"
        held = held_reservations_by_run(db)
        mine = set(run_ids)
        return {"ledger_db_path": db,
                "held_by_run": {r: held.get(r, 0) for r in run_ids},
                "held_total_this_allocation": sum(held.get(r, 0) for r in run_ids),
                "held_other_runs": {r: n for r, n in held.items() if r not in mine}}

    def census(self) -> Any:
        a = self.alloc
        if a is None:
            return f"{NOT_RECORDED}: no allocation bound"
        with a._lock:
            kept = [(rid, k) for rid, ks in a._kept_readers.items() for k in ks]
        alive = [{"run_id": rid, "connection_id": k["connection_id"]}
                 for rid, k in kept if k["thread"].is_alive()]
        return {"kept_total": len(kept), "kept_alive": len(alive), "alive": alive}


def read_trial_row(db_path: str, run_id: str) -> Optional[Dict[str, Any]]:
    """`get_trial` (COORD:1816-1821) on the ledger the trial used (v6 Q9 item 1
    [v5 N5])."""
    from miner.range_miner_coordinator import MinerLedger
    return MinerLedger(db_path).get_trial(run_id)


class BoundaryAckTypeError(RuntimeError):
    """[s352a N2] The `boundary_ack` message type cannot carry the reader's
    arrival stamp. Every ack would then be refused as late and every study end
    `boundary_unconfirmed`; refused at gate construction instead."""


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, allow_nan=False, default=str,
                      separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# Record storage and the ONE record-writer thread (v6 4.2 [v6 Q4a]; s352a G4, G5)
# ---------------------------------------------------------------------------
class FileRecordStore:
    """Atomic file writes in two stages so the writer can decide, just before the
    rename, whether a close report is late (s352a G4)."""

    def write_tmp(self, path: str, data: bytes) -> str:
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return tmp

    def commit(self, tmp: str, path: str) -> None:
        os.replace(tmp, path)

    def read(self, path: str) -> bytes:
        with open(path, "rb") as f:
            return f.read()


@dataclass
class _WriteJob:
    name: str            # file name inside the record dir
    payload: Dict[str, Any]
    kind: str            # "record" | "close_report" | "addendum"
    queued_mono: float
    done: threading.Event = field(default_factory=threading.Event)
    ok: Optional[bool] = None
    error: Optional[str] = None
    sha256: Optional[str] = None
    completed_mono: Optional[float] = None
    completed_wall: Optional[float] = None
    deadline_mono: Optional[float] = None      # [s398a X3] close reports only


class RecordWriter:
    """Writes snapshots in the order they were queued (temp file, fsync, rename).

    [s352a G5] A DAEMON thread: a writer stalled on storage never keeps the Step 1
    process alive (P2d: a non-daemon writer turned a stalled disk into a hung
    Step 1). `close(timeout)` joins it with the time it is given and returns the
    names still unflushed, which the caller puts into its in-memory UNAVAILABLE
    cause (and G4's marker covers anything that lands later).

    [s352a G4] Before the rename of a CLOSE REPORT the writer checks, under the
    allocation lock, whether the reaper has already returned the close report
    UNAVAILABLE. If so it rewrites the temp file with `written_after_deadline`
    (the deadline and the completion time) and only then renames, so a report that
    lands late never reads clean on disk. Every record carries its own write time.

    [s398a X3] The check before the rename cannot see a stall IN the rename (or the
    read-back after it). So a close report whose late flag is not yet set lands
    first PRESUMED LATE (`written_after_deadline` with `state:
    landing_unconfirmed`, its deadline, no completion time); once the landing is
    read back, the writer rewrites it either with `landed_by_deadline` (deadline
    and completion time, completion <= deadline, flag still unset) or with the
    full `written_after_deadline` (deadline and the first landing's completion
    time). Every close report therefore carries its own deadline, and either its
    completion time or the presumption, and is judged from the file alone.
    """

    def __init__(self, record_dir: str, store: Any, lock: threading.Lock,
                 late_flag: Callable[[], Optional[Dict[str, Any]]],
                 clock: Callable[[], float]):
        self.record_dir = record_dir
        self.store = store
        self._lock = lock
        self._late_flag = late_flag
        self._clock = clock
        self._q: "queue.Queue[Optional[_WriteJob]]" = queue.Queue()
        self._pending: List[_WriteJob] = []
        self._pending_lock = threading.Lock()
        self.completed: List[Dict[str, Any]] = []
        self.thread = threading.Thread(target=self._run, name="alloc-record-writer",
                                       daemon=True)      # [s352a G5]
        self.thread.start()

    def submit(self, name: str, payload: Dict[str, Any], kind: str = "record",
               deadline_mono: Optional[float] = None) -> _WriteJob:
        job = _WriteJob(name=name, payload=dict(payload), kind=kind,
                        queued_mono=self._clock(), deadline_mono=deadline_mono)
        with self._pending_lock:
            self._pending.append(job)
        self._q.put(job)
        return job

    def unflushed(self) -> List[str]:
        with self._pending_lock:
            return [j.name + ":" + j.kind for j in self._pending if not j.done.is_set()]

    def oldest_unflushed_mono(self) -> Optional[float]:
        with self._pending_lock:
            q = [j.queued_mono for j in self._pending if not j.done.is_set()]
        return min(q) if q else None

    def _run(self) -> None:
        while True:
            job = self._q.get()
            if job is None:
                return
            try:
                path = os.path.join(self.record_dir, job.name)
                body = dict(job.payload)
                body["written_at_wall"] = time.time()
                late = None
                if job.kind == "close_report":
                    # [s398a X3] the first landing is PRESUMED LATE (class doc).
                    body["written_after_deadline"] = {"state": "landing_unconfirmed",
                                                      "deadline_mono": job.deadline_mono,
                                                      "completed_mono": None}
                data = _canonical(body)
                tmp = self.store.write_tmp(path, data)
                if job.kind == "close_report":
                    with self._lock:                      # state read only
                        late = self._late_flag()
                    if late is not None:                  # [s352a G4]
                        body["written_after_deadline"] = {
                            "deadline_mono": late.get("deadline_mono"),
                            "unavailable_returned_mono": late.get("returned_mono"),
                            "completed_mono": self._clock(),
                            "completed_wall": time.time(),
                        }
                        data = _canonical(body)
                        tmp = self.store.write_tmp(path, data)
                done = self._land(job, path, data, tmp=tmp)
                if job.kind == "close_report" and late is None and job.ok:
                    self._settle_close_report(job, path, body, done)      # [s398a X3]
            except Exception as exc:          # noqa: BLE001 - recorded, never raised
                job.ok = False
                job.error = f"{type(exc).__name__}: {exc}"
            finally:
                job.completed_mono = self._clock()
                job.completed_wall = time.time()
                self.completed.append({"name": job.name, "kind": job.kind,
                                       "ok": job.ok, "error": job.error,
                                       "sha256": job.sha256,
                                       "completed_mono": job.completed_mono})
                job.done.set()

    def _land(self, job: _WriteJob, path: str, data: bytes,
              tmp: Optional[str] = None) -> float:
        """temp file (unless given), rename, read back. Returns the clock at the
        end of the read-back (the landing's completion time)."""
        if tmp is None:
            tmp = self.store.write_tmp(path, data)
        self.store.commit(tmp, path)
        back = self.store.read(path)
        job.sha256 = hashlib.sha256(back).hexdigest()
        job.ok = back == data
        if not job.ok:
            job.error = "read-back differs from the bytes written"
        return self._clock()

    def _settle_close_report(self, job: _WriteJob, path: str, body: Dict[str, Any],
                             done: float) -> None:
        """[s398a X3] The presumed-late landing has been read back at `done`.
        Rewrite it `landed_by_deadline` if it landed by the deadline and the reaper
        has not returned it UNAVAILABLE; otherwise with the full
        `written_after_deadline` (deadline and this landing's completion time)."""
        with self._lock:                                  # state read only
            late = self._late_flag()
        on_time = late is None and (job.deadline_mono is None
                                    or done <= job.deadline_mono)
        if on_time:
            del body["written_after_deadline"]
            body["landed_by_deadline"] = {"deadline_mono": job.deadline_mono,
                                          "completed_mono": done,
                                          "completed_wall": time.time()}
        else:
            body["written_after_deadline"] = {
                "deadline_mono": (late or {}).get("deadline_mono", job.deadline_mono),
                "unavailable_returned_mono": (late or {}).get("returned_mono"),
                "completed_mono": done,
                "completed_wall": time.time(),
            }
        self._land(job, path, _canonical(body))
        if not on_time:
            return
        # [s403a F1] The second landing can itself stall past the reaper's
        # deadline (job.done is set only after it), and the reaper then sets the
        # late flag and returns UNAVAILABLE. Read the flag again under the lock;
        # if it is now set, land a third time as written_after_deadline, with
        # the deadline, the FIRST landing's completion time (`done`) and the
        # time the reaper returned UNAVAILABLE. Residual (stated limit, READY
        # s403a): the instant between this re-read and the reaper setting the
        # flag; the file then reads landed_by_deadline.
        with self._lock:                                  # state read only
            late = self._late_flag()
        if late is not None:
            del body["landed_by_deadline"]
            body["written_after_deadline"] = {
                "deadline_mono": late.get("deadline_mono", job.deadline_mono),
                "unavailable_returned_mono": late.get("returned_mono"),
                "completed_mono": done,
                "completed_wall": time.time(),
            }
            self._land(job, path, _canonical(body))

    def close(self, timeout: float) -> List[str]:
        """Bounded join (s352a G5). Returns the jobs not flushed in time."""
        self._q.put(None)
        self.thread.join(max(0.0, timeout))
        return self.unflushed()


# ---------------------------------------------------------------------------
# Helper-thread runner: every wait the reaper makes is joined with the time left
# (v6 4.2 [v4 Q3b]; s352a G6 adds the ledger read and the log hashing).
# ---------------------------------------------------------------------------
def _kernel_failures_from_m7(m7: Any) -> List[Dict[str, Any]]:
    """[s403a L3] The distinct `prior_kernel_action_failure` entries of a trial
    result's M7 rows (a connection's later rows repeat its entry)."""
    out: List[Dict[str, Any]] = []
    for row in (m7 or []):
        rec = (row or {}).get("prior_kernel_action_failure") if isinstance(row, dict) else None
        if rec and rec not in out:
            out.append(dict(rec))
    return out


def run_bounded(fn: Callable[[], Any], timeout: float, name: str) -> Tuple[bool, Any]:
    """Run `fn` on a short-lived daemon helper; join it with `timeout`.
    Returns (finished, result_or_exception_text)."""
    box: Dict[str, Any] = {}

    def _target():
        try:
            box["value"] = fn()
        except Exception as exc:                  # noqa: BLE001
            box["error"] = f"{type(exc).__name__}: {exc}"

    th = threading.Thread(target=_target, name=f"alloc-helper-{name}", daemon=True)
    th.start()
    th.join(max(0.0, timeout))
    if th.is_alive():
        return False, None
    if "error" in box:
        return True, {"error": box["error"]}
    return True, box.get("value")


# ---------------------------------------------------------------------------
# Process identity on this host (v6 4.2 [v6 Q2b])
# ---------------------------------------------------------------------------
def read_proc_identity(pid: int) -> Optional[Tuple[List[str], int]]:
    """argv (NUL-split) and the start time (field 22 of /proc/<pid>/stat), or None."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read()
        with open(f"/proc/{pid}/stat", "rb") as f:
            stat = f.read().decode("ascii", "replace")
    except OSError:
        return None
    argv = [t.decode("utf-8", "surrogateescape") for t in raw.split(b"\0") if t]
    rest = stat[stat.rfind(")") + 2:].split()
    try:
        start = int(rest[19])
    except (IndexError, ValueError):
        return None
    return argv, start


def argv_matches_token(argv: List[str], allocation_id: str, incarnation: int) -> bool:
    """Exact-token match (v6 4.2): argv[1]'s last two path components are exactly
    `miner`, `range_miner_worker.py`; each flag appears exactly once and the token
    after it equals the value exactly. No substring or prefix match."""
    if len(argv) < 2:
        return False
    parts = os.path.normpath(argv[1]).split(os.sep)
    if parts[-2:] != ["miner", "range_miner_worker.py"]:
        return False
    for flag, value in (("--allocation-id", allocation_id),
                        ("--incarnation", str(incarnation))):
        idx = [i for i, t in enumerate(argv) if t == flag]
        if len(idx) != 1 or idx[0] + 1 >= len(argv) or argv[idx[0] + 1] != value:
            return False
    return True


def _excluded_pids() -> set:
    """v6 4.2 [v5.1 R2]: the scan excludes its own pid and every ancestor, so
    neither the search helper nor a `timeout`/`nice` wrapper carrying the same
    tokens is matched or signalled."""
    out, pid = set(), os.getpid()
    while pid and pid not in out:
        out.add(pid)
        try:
            with open(f"/proc/{pid}/stat", "rb") as f:
                st = f.read().decode("ascii", "replace")
            pid = int(st[st.rfind(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def _signal_verified(pid: int, ident: Tuple[List[str], int], grace_s: float) -> List[Dict[str, Any]]:
    """SIGTERM, grace, SIGKILL; before EACH signal the start time and cmdline are
    read again and must equal the first read (v6 Q2b (v)); otherwise nothing is
    signalled (a reused pid)."""
    done: List[Dict[str, Any]] = []
    for sig in (signal.SIGTERM, signal.SIGKILL):
        again = read_proc_identity(pid)
        if again is None:
            break
        if again != ident:
            done.append({"pid": pid, "signal": None, "note": "identity changed: not signalled"})
            return done
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            break
        done.append({"pid": pid, "signal": int(sig)})
        end = time.monotonic() + (grace_s if sig == signal.SIGTERM else DEFAULT_POST_KILL_CHECK_S)
        while time.monotonic() < end:
            cur = read_proc_identity(pid)
            if cur is None or cur[1] != ident[1] or _is_zombie(pid):
                return done
            time.sleep(0.05)
    return done


def _is_zombie(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            st = f.read().decode("ascii", "replace")
        return st[st.rfind(")") + 2:].split()[0] == "Z"
    except (OSError, IndexError):
        return True


def reap_by_token(allocation_id: str, incarnation: int, *, grace_s: float) -> List[Dict[str, Any]]:
    """The exact token search (`argv_matches_token`) over every local process,
    own pid and ancestors excluded, and a verified reap of each match."""
    if not allocation_id:
        return []
    skip = _excluded_pids()
    out: List[Dict[str, Any]] = []
    try:
        pids = [int(p) for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return [{"search": f"{UNAVAILABLE}: /proc not readable"}]
    for pid in pids:
        if pid in skip:
            continue
        ident = read_proc_identity(pid)
        if ident is None or _is_zombie(pid):
            continue
        if argv_matches_token(ident[0], allocation_id, incarnation):
            out.append({"pid": pid, "incarnation": incarnation,
                        "signals": _signal_verified(pid, ident, grace_s)})
    return out


def _addendum_path(d: str) -> str:
    return os.path.join(d, f"close_report_addendum_{time.strftime('%Y%m%d', time.gmtime())}.json")


def _read_addenda(d: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    try:
        names = sorted(n for n in os.listdir(d) if n.startswith("close_report_addendum_"))
    except OSError:
        return out
    for n in names:
        try:
            with open(os.path.join(d, n), "rb") as f:
                for item in json.loads(f.read()):
                    out.append(item)
                    out.extend(item.get("starts") or [])
        except (OSError, ValueError, TypeError):
            continue
    return out


def _append_addendum(d: str, item: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """A dated addendum BESIDE the closed record, never into the close report
    (v6 4.2 [v5.1 R3]); atomic (temp, fsync, rename); returns its sha256."""
    path = _addendum_path(d)
    try:
        try:
            with open(path, "rb") as f:
                items = json.loads(f.read())
        except (OSError, ValueError):
            items = []
        items.append(item)
        data = json.dumps(items, sort_keys=True, default=str, indent=1).encode("utf-8")
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return path, _sha256_file(path)
    except OSError as exc:
        return path, f"{UNAVAILABLE}: {exc}"


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
@dataclass
class WorkerEntry:
    worker_id: str
    incarnation: int
    host: str = ""
    card: str = ""                 # card type key for per-card settings (N4)
    kernel_action: str = "keep"
    slot: str = ""                 # host:gpu, for the slot disposition (v6 Q2c)
    pid: Optional[int] = None
    proc_start: Optional[int] = None
    status: str = "expected"       # expected|started|quarantined|dead|released|...
    status_reason: str = ""
    exit_code: Optional[int] = None
    last_stop_cause: Optional[str] = None
    log_path: Optional[str] = None
    log_sha256: Optional[str] = None


@dataclass
class StartRow:
    start_id: str
    worker_id: str
    incarnation: int
    host: str
    slot: str
    state: str                     # starting|started|start_failed
    queued_mono: float
    returned: threading.Event = field(default_factory=threading.Event)
    pid: Optional[int] = None
    proc_start: Optional[int] = None
    error: Optional[str] = None
    resolution: Optional[str] = None
    popen: Any = None


# ---------------------------------------------------------------------------
# The allocation
# ---------------------------------------------------------------------------
class Allocation:
    """One set of workers for one Step 1 study (v6 sections 1-4)."""

    def __init__(self, record_dir: str, *, reaper_deadline_s: float,
                 host: str = "127.0.0.1", port: int = 0, backlog: int = 8,
                 start_resolution_deadline_s: Optional[float] = None,
                 observer_period_s: float = DEFAULT_OBSERVER_PERIOD_S,
                 send_timeout_s: float = DEFAULT_SEND_TIMEOUT_S,
                 grace_s: float = DEFAULT_GRACE_S,
                 post_kill_check_s: float = DEFAULT_POST_KILL_CHECK_S,
                 boundary_ack_timeout_s: float = DEFAULT_BOUNDARY_ACK_TIMEOUT_S,
                 boundary_ack_timeout_by_card: Optional[Dict[str, float]] = None,
                 expiry_max_deferred_passes: int = DEFAULT_EXPIRY_MAX_DEFERRED_PASSES,
                 helper_timeout_s: Optional[float] = None,
                 record_store: Any = None,
                 staging_reader: Optional[Callable[[List[str]], Any]] = None,
                 reader_census: Optional[Callable[[], Any]] = None,
                 clock: Callable[[], float] = time.perf_counter,
                 install_sigterm: bool = True,
                 max_record_versions: int = 64):
        if not (reaper_deadline_s and reaper_deadline_s > 0):
            # v6 4.2: a setting with no number yet (M4). No hidden default.
            raise AllocationError("reaper_deadline_s must be set (M4 sets its value)")
        self.record_dir = record_dir
        self.clock = clock                       # [s352a G3] THE one clock
        self._clock_floor = clock()
        self.reaper_deadline_s = float(reaper_deadline_s)
        self.start_resolution_deadline_s = (
            float(start_resolution_deadline_s) if start_resolution_deadline_s
            else self.reaper_deadline_s / 2.0)
        self.host, self.port, self.backlog = host, port, backlog
        self.observer_period_s = float(observer_period_s)
        self.send_timeout_s = float(send_timeout_s)
        self.grace_s = float(grace_s)
        self.post_kill_check_s = float(post_kill_check_s)
        self.boundary_ack_timeout_s = float(boundary_ack_timeout_s)
        self.boundary_ack_timeout_by_card = dict(boundary_ack_timeout_by_card or {})
        self.expiry_max_deferred_passes = int(expiry_max_deferred_passes)
        # [s352a G6] each step-5/6 helper (ledger read, log hashing, reader census)
        # is joined with min(this, time left), so the close report keeps the rest
        # of the total deadline. A setting; a quarter of the deadline to start (M4).
        self.helper_timeout_s = (float(helper_timeout_s) if helper_timeout_s
                                 else self.reaper_deadline_s / 4.0)
        self.store = record_store or FileRecordStore()
        self.staging_reader = staging_reader
        self.reader_census = reader_census
        self.install_sigterm = install_sigterm

        self._lock = threading.Lock()
        self.state = ALLOC_NEW
        self.allocation_id = ""
        self.listener: Optional[socket.socket] = None
        self.workers: Dict[str, WorkerEntry] = {}
        self.starts: Dict[str, StartRow] = {}
        self._registry: Dict[int, socket.socket] = {}     # id(sock) -> sock
        self.triggers: List[Dict[str, Any]] = []
        self.causes: List[Dict[str, Any]] = []
        self.primary_cause: Optional[Dict[str, Any]] = None
        self.reap_errors: List[Dict[str, Any]] = []
        self.run_ids: List[str] = []
        self.boundary_history: List[Dict[str, Any]] = []
        self.admissible: Optional[Dict[str, Any]] = None
        self.reserved: Optional[Dict[str, Any]] = None
        self.evicted_readers: List[Dict[str, Any]] = []
        self.close_outcome: Optional[Dict[str, Any]] = None
        self._late_close: Optional[Dict[str, Any]] = None
        self._cancel_event = threading.Event()
        self._observer: Optional[threading.Thread] = None
        self._observer_stop = threading.Event()
        self._reaper: Optional[threading.Thread] = None
        self._reaper_done = threading.Event()
        self._prev_sigterm: Any = None
        self._sigterm_installed = False
        self.record_versions: List[Dict[str, Any]] = []
        # [s365a A16] the in-memory list of record versions is capped (oldest
        # dropped); the files themselves are overwritten in place. A setting; the
        # starting value is a design choice, not a measurement.
        self.max_record_versions = int(max_record_versions)
        self.writer: Optional[RecordWriter] = None
        # [s365a] Step 1 side (v6 Q9, Q13).
        self.staging_dir_resolved: Optional[str] = None
        self.ledger_db_path: Optional[str] = None
        self._listener_at_open: Optional[socket.socket] = None
        self._last_result: Optional[Dict[str, Any]] = None
        self.ingest: Dict[str, Dict[str, Any]] = {}
        self._kept_readers: Dict[str, List[Dict[str, Any]]] = {}
        self._alive_probes: Dict[str, Callable[[], Any]] = {}
        self.trials_begun = 0
        self.between_trial_checks: List[Dict[str, Any]] = []
        self.late_start_addenda: List[Dict[str, Any]] = []
        # [s407a Q6a, Q6b] every retried trial_complete kernel-action failure that
        # reached this allocation, one entry per failure (deduplicated by
        # `_kernel_failure_key`), kept for the whole study: every record version
        # and the close report carry the list, so a later snapshot never drops it.
        self.kernel_action_failures: List[Dict[str, Any]] = []
        # [s407a F4] set (under the lock) when the reaper queues the FINAL record
        # version (state CLOSED); `queue_record` writes no record file after it.
        self._final_record_queued = False
        # [s407a Q3b] the address of a listener bound by open() but disposed
        # unpublished because close won the race (cancel during open()).
        self.listener_disposed_at_open: Optional[Dict[str, Any]] = None
        # [s352a N5] TEST-ONLY hooks. `_test_hook_inside_fence` runs UNDER the
        # allocation lock inside the accept fence: it is a TEST-ONLY EXCEPTION to
        # the lock rule ("the fence never waits"), used by A21(h2) to hold the
        # fence on purpose. Production never sets it, and the production fence
        # holds the lock for one non-blocking accept() and one insert only.
        self._test_hook_inside_fence: Optional[Callable[[], None]] = None
        # [s352a G7] TEST-ONLY: runs AFTER the fence is released, BEFORE the wrap.
        self._test_hook_after_fence: Optional[Callable[[], None]] = None

    # ----------------------------------------------------------------- clock
    def check_mono(self, t: float) -> float:
        """[s352a G3] A cause time must be on THIS allocation's monotonic clock.
        A wall-clock value (about 1.8e9) or anything from another clock is refused
        loudly instead of silently winning or losing the earliest-wins rule."""
        now = self.clock()
        if not isinstance(t, (int, float)) or not (self._clock_floor - 1.0 <= t <= now + 1e-3):
            raise ValueError(
                f"cause time {t!r} is not on the allocation's monotonic clock "
                f"(floor {self._clock_floor:.3f}, now {now:.3f})")
        return float(t)

    # ------------------------------------------------------------- open/close
    def open(self, *, workers: Optional[List[Dict[str, Any]]] = None,
             n_parallel: int = 1,
             staging_dir: Any = _NOT_GIVEN, miner_output_dir: Optional[str] = None,
             ledger_db_path: Optional[str] = None,
             sweep: bool = False) -> "Allocation":
        """v6 1 line 2: mint the id, start the cancel observer FIRST, bind the
        listener, write the record, then the caller starts workers.

        [s365a] Refusals at open (each goes through the OPEN_FAILED close path, so
        it is recorded `CLOSED` with the cause, v6 4.4):
          * `n_parallel > 1` with an allocation (v6 8.2, last lines);
          * `OPEN_FAILED: no staging_dir` (v6 3.6 [v5 G7], [v5.1 R5]): decided by
            `resolve_coordinator_staging_dir(staging_dir, miner_output_dir)`, the
            same resolver and inputs `run_trial_miner` uses, never Step 1's raw
            `staging_dir`; only the resolver's own refusal (rules 3, 4) refuses,
            naming its reason. Checked only when the caller passes `staging_dir`
            (Step 1 always does);
          * held reservations left in the ledger (v6 Q9, last paragraph), listed by
            run id, when `ledger_db_path` names an existing ledger;
          * `sweep=True`: the next-open orphan sweep of the sibling record folders
            (v6 2.3, 4.2 [v5.1 R3], [v6 Q2c], 4.4 last rows; A12) and the slot
            disposition (a start left unresolved on a slot this open needs)."""
        with self._lock:
            if self.state != ALLOC_NEW:
                raise AllocationError(f"open() in state {self.state}")
            self.allocation_id = uuid.uuid4().hex
            self.state = ALLOC_OPEN
        os.makedirs(self.record_dir, exist_ok=True)
        self.writer = RecordWriter(self.record_dir, self.store, self._lock,
                                   lambda: self._late_close, self.clock)
        self._observer = threading.Thread(target=self._observe_cancel,
                                          name="alloc-cancel-observer", daemon=True)
        self._observer.start()
        if self.install_sigterm and threading.current_thread() is threading.main_thread():
            self._prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, self._on_sigterm)
            self._sigterm_installed = True
        try:
            if int(n_parallel) > 1:
                raise AllocationError(
                    f"n_parallel={n_parallel}: an allocation is refused with "
                    f"n_parallel > 1 (v6 8.2)")
            if staging_dir is not _NOT_GIVEN:
                self.staging_dir_resolved = _resolve_staging_or_refuse(
                    staging_dir, miner_output_dir)
                if ledger_db_path is None:
                    # the ledger every trial opens: COORD run_trial_miner,
                    # db_path=os.path.join(base_dir, "miner_ledger.db")
                    ledger_db_path = os.path.join(self.staging_dir_resolved,
                                                  "miner_ledger.db")
            if ledger_db_path and os.path.exists(ledger_db_path):
                held = held_reservations_by_run(ledger_db_path)
                if held:
                    raise AllocationError(
                        "held reservations left in the ledger refuse the open "
                        f"(v6 Q9): {held}")
            self.ledger_db_path = ledger_db_path
            sweep_rec: Dict[str, Any] = {}
            if sweep:
                sweep_rec = self._sweep_siblings()
                need = {w.get("slot") for w in (workers or []) if w.get("slot")}
                for slot in sorted(need):
                    hit = sweep_rec["unresolved_slots"].get(slot)
                    if hit:
                        raise AllocationError(
                            f"slot {slot} has an unresolved start {hit['start_id']} "
                            f"of allocation {hit['allocation_id']}")
            ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                ls.bind((self.host, self.port))
                ls.listen(max(self.backlog, len(workers or []) + 2))   # A14: sized here
                ls.setblocking(False)                                  # accept fence
            except BaseException:
                ls.close()                       # [s407a F2a] a failed bind leaks no fd
                raise
            # [s407a Q3b] publish the listener only while the state is OPEN, under
            # the same lock as the state. If close won (a cancel seen during
            # open(), e.g. during the startup sweep), the reaper has no listener
            # to close: dispose of this one here and refuse the open (the except
            # below unwinds it fully).
            with self._lock:
                won = self.state == ALLOC_OPEN
                if won:
                    self.listener = ls
                    self._listener_at_open = ls                    # Q9 check 5
            if not won:
                addr = ls.getsockname()
                self.listener_disposed_at_open = {"host": addr[0], "port": addr[1]}
                try:
                    ls.close()
                except OSError:
                    pass
                raise AllocationError(
                    f"close won during open() (state {self.state}, first trigger "
                    f"{self.first_trigger()!r}): listener {addr[0]}:{addr[1]} "
                    f"disposed unpublished")
            for w in workers or []:
                self.add_worker(**w)
            self.boundary_history.append(self._seq0())
            self.admissible = self.boundary_history[-1]
            self.queue_record("OPEN", extra=({"sweep": sweep_rec} if sweep else None))
        except Exception as exc:
            # [s407a F2a] every refusal unwinds FULLY before the exception
            # leaves: the same close() Step 1's finally runs (reaper joined, state
            # CLOSED and recorded, observer stopped and joined, writer stopped and
            # joined, the previous SIGTERM handler restored).
            self.close(f"OPEN_FAILED: {type(exc).__name__}: {exc}")
            raise
        return self

    def _seq0(self) -> Dict[str, Any]:
        # v6 3.5, pinned: empty run_id and prev_run_id, trial_number -1.
        return {"allocation_id": self.allocation_id, "boundary_seq": 0, "run_id": "",
                "trial_number": -1, "prev_run_id": "", "state": "admissible"}

    def add_worker(self, worker_id: str, incarnation: int = 1, host: str = "",
                   card: str = "", kernel_action: str = "keep", **extra: Any) -> WorkerEntry:
        with self._lock:
            e = WorkerEntry(worker_id=worker_id, incarnation=int(incarnation),
                            host=host, card=card, kernel_action=kernel_action)
            for k, v in extra.items():
                if hasattr(e, k):
                    setattr(e, k, v)
            self.workers[worker_id] = e
            return e

    @property
    def closing(self) -> bool:
        return self.state in (ALLOC_CLOSING, ALLOC_CLOSED)

    def is_closing(self) -> bool:
        with self._lock:
            return self.state in (ALLOC_CLOSING, ALLOC_CLOSED)

    def first_trigger(self) -> Optional[str]:
        with self._lock:
            return self.triggers[0]["trigger"] if self.triggers else None

    # ------------------------------------------------------------- causes
    def offer_cause(self, kind: str, detail: str, observed_mono: Optional[float] = None,
                    **facts: Any) -> Dict[str, Any]:
        """v6 4.2 [v5 N3]: each cause is offered with the time it was observed;
        the earliest offer sets `primary_cause` and it is never overwritten.
        [s352a G3] The time is on the allocation's ONE monotonic clock (checked);
        wall time is derived beside it for the record only."""
        t = self.clock() if observed_mono is None else self.check_mono(observed_mono)
        wall = time.time() - (self.clock() - t)
        rec = {"kind": kind, "detail": detail, "observed_mono": t,
               "observed_wall": wall, **facts}
        with self._lock:
            self.causes.append(rec)
            if self.primary_cause is None or t < self.primary_cause["observed_mono"]:
                self.primary_cause = rec
        return rec

    # ------------------------------------------------------------- cancel
    def _on_sigterm(self, signum, frame):          # noqa: ARG002 - sets an event only
        self._cancel_event.set()

    def request_cancel_file(self, allocation_id: str) -> str:
        """Write the cancel request file (the main route, v6 4.1)."""
        path = os.path.join(self.record_dir, CANCEL_FILE)
        with open(path, "w") as f:
            f.write(allocation_id)
        return path

    def _cancel_requested(self) -> Tuple[bool, str]:
        if self._cancel_event.is_set():
            return True, "SIGTERM"
        path = os.path.join(self.record_dir, CANCEL_FILE)
        try:
            with open(path) as f:
                named = f.read().strip()
        except OSError:
            return False, ""
        if named == self.allocation_id:
            return True, "cancel file"
        if named and named not in getattr(self, "_refused_cancels", set()):
            self._refused_cancels = getattr(self, "_refused_cancels", set()) | {named}
            logger.warning("[ALLOC] cancel refused: names %r, not %r", named,
                           self.allocation_id)
        return False, ""

    def _observe_cancel(self) -> None:
        """v6 4.1: (1) set the flag in memory, under the lock, stamped on the ONE
        monotonic clock [G3]; (2) the close transition starts the reaper at once;
        (3) only then hand CANCEL_SEEN to the record writer, never written here."""
        while not self._observer_stop.is_set():
            hit, route = self._cancel_requested()
            if hit and self._observer_stop.is_set():
                return            # [s407a F2a] close() woke us to stop, not a cancel
            if hit:
                seen = self.clock()                                  # [s352a G3]
                with self._lock:
                    self._cancelled = True
                self.offer_cause(TC_CANCELLED, f"cancel via {route}", observed_mono=seen)
                self.begin_close(TC_CANCELLED, observed_mono=seen)
                try:
                    self.queue_record("CANCEL_SEEN", extra={"cancel_route": route,
                                                            "cancel_seen_mono": seen})
                except Exception as exc:             # noqa: BLE001
                    self.reap_errors.append({"cancel_seen_write_failed": str(exc)})
                return
            self._cancel_event.wait(self.observer_period_s)

    # ------------------------------------------------------------- records
    def _snapshot_locked(self, label: str, owner_start: Any = _NOT_GIVEN) -> Dict[str, Any]:
        # [s407a F4] the reaper's final version passes `owner_start`, read before
        # the lock was taken, so that snapshot does no procfs read under the lock.
        # Every other caller keeps the read here (Q3a is a separate, open row).
        if owner_start is _NOT_GIVEN:
            owner_start = (read_proc_identity(os.getpid()) or ([], None))[1]
        return {
            "label": label,
            "allocation_id": self.allocation_id,
            "state": self.state,
            "owner_pid": os.getpid(),
            "owner_start": owner_start,
            "triggers": list(self.triggers),
            "primary_cause": self.primary_cause,
            "workers": {k: vars(v).copy() for k, v in self.workers.items()},
            "starts": {k: {f: getattr(r, f) for f in ("start_id", "worker_id",
                                                     "incarnation", "host", "slot",
                                                     "state", "pid", "proc_start",
                                                     "error", "resolution")}
                       for k, r in self.starts.items()},
            "boundary": [dict(b) for b in self.boundary_history],
            "run_ids": list(self.run_ids),
            # [s407a Q6a] in every version, so no later snapshot drops one.
            "kernel_action_failures": [dict(k) for k in self.kernel_action_failures],
            "snapshot_mono": self.clock(),
        }

    def queue_record(self, label: str, extra: Optional[Dict[str, Any]] = None) -> _WriteJob:
        """Snapshot under the lock, release it, then queue (v6 4.2 [v6 Q4a]: no
        file I/O under the lock, anywhere)."""
        with self._lock:
            final = self._final_record_queued
            snap = None if final else self._snapshot_locked(label)
        if final:
            # [s407a F4] the reaper's CLOSED version is the last one written; a
            # later write (a CANCEL_SEEN racing the close) must not replace it.
            job = _WriteJob(name=RECORD_FILE, payload={"label": label}, kind="record",
                            queued_mono=self.clock())
            job.ok, job.error = False, "not written: after the final record version"
            job.done.set()
            return job
        if extra:
            snap.update(extra)
        return self._submit_record(label, snap)

    def _submit_record(self, label: str, snap: Dict[str, Any]) -> _WriteJob:
        job = self.writer.submit(RECORD_FILE, snap, kind="record")
        self.record_versions.append({"label": label, "job": job})
        if len(self.record_versions) > self.max_record_versions:     # [s365a A16]
            del self.record_versions[:len(self.record_versions) - self.max_record_versions]
        return job

    # [s407a Q6a, Q6b] ---------------------------------------------------------
    @staticmethod
    def _kernel_failure_key(rec: Dict[str, Any]) -> Tuple[Any, ...]:
        """One failure = the failed frame's worker, incarnation, boundary seq and
        run, with its cause and time (a reconnect repeating it is the same one)."""
        return tuple(rec.get(k) for k in ("failed_worker_id", "failed_incarnation",
                                          "failed_boundary_seq", "failed_run_id",
                                          "why", "failed_wall"))

    def note_kernel_action_failures(self, recs: List[Dict[str, Any]]) -> int:
        """Keep each retried kernel-action failure on the allocation (one entry
        per failure). Called by the gate the moment an ack carries one (so an
        exception out of the trial afterwards cannot lose it, Q6b) and by
        `note_trial_result` from the result's M7 rows. Returns how many were new."""
        added = 0
        with self._lock:
            have = {self._kernel_failure_key(k) for k in self.kernel_action_failures}
            for rec in recs or []:
                if not isinstance(rec, dict) or not rec:
                    continue
                key = self._kernel_failure_key(rec)
                if key in have:
                    continue
                have.add(key)
                self.kernel_action_failures.append(dict(rec))
                added += 1
        return added

    # ------------------------------------------------------------- boundary table
    def reserve_boundary(self, run_id: str, trial_number: int,
                         wait_s: Optional[float] = None) -> Dict[str, Any]:
        """v6 3.5 Reserve. Mints seq = admissible.seq + 1. A second reserve while
        one is held is refused. The record write is waited on (bounded); its
        read-back decides `boundary_reserve_failed` (the caller's cause)."""
        with self._lock:
            if self.state != ALLOC_OPEN:
                raise AllocationError(f"reserve in state {self.state}")
            if self.reserved is not None:
                raise AllocationError("a reserved tuple is already held")
            adm = self.admissible
            tup = {"allocation_id": self.allocation_id,
                   "boundary_seq": int(adm["boundary_seq"]) + 1,
                   "run_id": run_id, "trial_number": int(trial_number),
                   "prev_run_id": adm["run_id"], "state": "reserved"}
            self.reserved = tup
            self.boundary_history.append(tup)
            if run_id not in self.run_ids:
                self.run_ids.append(run_id)
        job = self.queue_record("RESERVED")
        if not job.done.wait(self.reaper_deadline_s if wait_s is None else wait_s) \
                or not job.ok:
            raise AllocationError(f"reserve record not read back: {job.error or 'timeout'}")
        return {k: tup[k] for k in ("allocation_id", "boundary_seq", "run_id",
                                    "trial_number", "prev_run_id")}

    def promote_reserved(self) -> Dict[str, Any]:
        with self._lock:
            if self.reserved is None:
                raise AllocationError("no reserved tuple to promote")
            self.reserved["state"] = "admissible"
            self.admissible, self.reserved = self.reserved, None
        self.queue_record("PROMOTED")
        return self.admissible

    def void_reserved(self, failed_check: str) -> None:
        with self._lock:
            if self.reserved is not None:
                self.reserved["state"] = "void"
                self.reserved["void_check"] = failed_check
                self.reserved = None
        self.queue_record("VOID")

    def admissible_tuple(self) -> Dict[str, Any]:
        with self._lock:
            a = self.admissible
            return {k: a[k] for k in ("allocation_id", "boundary_seq", "run_id",
                                      "trial_number", "prev_run_id")}

    # ------------------------------------------------------------- registry / fence
    def fence_accept(self, listen_sock: socket.socket) -> Optional[socket.socket]:
        """v6 4.2 step 2 (a) [v6 Q4b]: under the allocation lock: state OPEN check,
        ONE non-blocking accept(), registry insert. Nothing else, never waits.
        On CLOSING it does not accept at all and leaves the queue to the reaper."""
        with self._lock:
            if self.state != ALLOC_OPEN:
                return None
            try:
                csock, _ = listen_sock.accept()
            except (BlockingIOError, InterruptedError, OSError):
                return None
            self._registry[id(csock)] = csock
            if self._test_hook_inside_fence is not None:     # [N5] TEST-ONLY
                self._test_hook_inside_fence()
        if self._test_hook_after_fence is not None:          # [G7] TEST-ONLY
            self._test_hook_after_fence()
        return csock

    def prepare_accepted(self, csock: socket.socket) -> bool:
        """The wrap's first step after the fence (v6 4.2 step 2 (a)): set the
        accepted socket's blocking mode explicitly to what today's listener gives
        (blocking, no timeout; s352a P3d) and assert it.

        [s352a G7] The reaper may have closed this socket between the fence and
        here. A socket whose fileno() is -1, or whose mode change raises OSError,
        while the state is CLOSING is "closed by the reaper": return False; the
        caller makes no reader, no maps and offers no cause. Outside CLOSING an
        OSError is re-raised (a real fault)."""
        try:
            if csock.fileno() == -1:
                raise OSError(errno.EBADF, "socket closed")
            csock.setblocking(True)
            if csock.gettimeout() is not None:
                raise AssertionError("accepted socket not in blocking mode")
            return True
        except OSError:
            if self.is_closing():
                self.discard_socket(csock)
                return False
            raise

    def discard_socket(self, csock: Any) -> None:
        with self._lock:
            self._registry.pop(id(csock), None)

    def registry_size(self) -> int:
        with self._lock:
            return len(self._registry)

    def note_evicted_reader(self, connection_id: Any, thread: Optional[threading.Thread],
                            site: str) -> None:
        """Q9 item 4 / A26: an evicted reader's handle is kept, not dropped."""
        if thread is None:
            return
        with self._lock:
            self.evicted_readers.append({"connection_id": connection_id,
                                         "thread": thread, "site": site})

    def live_evicted_readers(self) -> List[Dict[str, Any]]:
        """Re-observes each handle; a handle leaves the list only once dead."""
        with self._lock:
            self.evicted_readers = [r for r in self.evicted_readers
                                    if r["thread"].is_alive()]
            return [{"connection_id": r["connection_id"], "site": r["site"]}
                    for r in self.evicted_readers]

    # ------------------------------------------------------------- between trials
    # [s365a] v6 2.1 STEP1 row, 3.5 Promote/Void, Q9, Q13, 4.6.
    def keep_readers(self, run_id: str, handles: List[Tuple[Any, Any]]) -> None:
        """v6 Q9 item 4 [v5 G6]: the coordinator hands the reader thread objects
        themselves at teardown (COORD never imports this module; duck typing);
        check 4 re-observes them at `begin_trial()`."""
        with self._lock:
            self._kept_readers[run_id] = [{"connection_id": cid, "thread": th}
                                          for cid, th in handles if th is not None]

    def set_alive_probe(self, worker_id: str, probe: Callable[[], Any]) -> None:
        """Check 6 liveness for a worker the local starter did not start (a test
        harness thread, or later the rig starter's wait record). The probe returns
        True (alive), False (gone) or a string (gone, with the reason)."""
        with self._lock:
            self._alive_probes[worker_id] = probe

    def note_trial_result(self, result: Dict[str, Any]) -> None:
        """Step 1 hands each coordinator result here as soon as `run_trial_miner`
        returns, before its own ingest. The per-worker end frames are copied into
        the worker table (v6 4.6 [v5 G1])."""
        alloc_part = (result or {}).get("allocation") or {}
        self.note_kernel_action_failures(                         # [s407a Q6a]
            _kernel_failures_from_m7(alloc_part.get("m7")))
        with self._lock:
            self._last_result = result
            for wid, ef in (alloc_part.get("end_frames") or {}).items():
                e = self.workers.get(wid)
                if e is not None:
                    e.last_end_frame = dict(ef)            # type: ignore[attr-defined]
        self.queue_record("TRIAL_RESULT", extra={
            "trial_result": {"run_id": (result or {}).get("run_id"),
                             "state": (result or {}).get("state"),
                             "end_frames": alloc_part.get("end_frames"),
                             "provenance_sha256": alloc_part.get("provenance_sha256"),
                             "cause": alloc_part.get("cause"),
                             # [s403a L3] retried trial_complete kernel failures,
                             # from the trial result's M7 rows (one per failure).
                             "kernel_action_failures": _kernel_failures_from_m7(
                                 alloc_part.get("m7"))}})

    def record_ingest(self, run_id: str, ok: bool, *,
                      checkpoint_sequence: Optional[int] = None,
                      checkpoint_digest: Optional[str] = None,
                      pending: Optional[int] = None,
                      member_sha256: Optional[Dict[str, str]] = None,
                      checkpoint_note: Optional[str] = None,
                      decided_provenance_sha256: Optional[str] = None,
                      error: Optional[str] = None) -> Dict[str, Any]:
        """v6 Q9 item 2 [v4 Q5a, v5 N4, v6 Q5]. Step 1 calls this after the
        provenance wall, the assembly check and the forced flush, with `ok` read
        from the checkpoint state (pending 0 and no new flush failure), never from
        the flush returning. `null` checkpoint fields need a `checkpoint_note`; a
        `null` after an earlier trial recorded a sequence is a failure (a
        checkpoint cannot disappear)."""
        ok = bool(ok)
        why = error
        if checkpoint_sequence is None:
            if not checkpoint_note:
                ok, why = False, why or "null checkpoint fields with no checkpoint_note"
            elif any(r.get("checkpoint_sequence") is not None for r in self.ingest.values()):
                ok, why = False, why or ("checkpoint disappeared: null after an earlier "
                                         "trial recorded a sequence")
        rec = {"run_id": run_id, "ok": ok, "checkpoint_sequence": checkpoint_sequence,
               "checkpoint_digest": checkpoint_digest, "pending": pending,
               "member_sha256": dict(member_sha256 or {}),
               "checkpoint_note": checkpoint_note,
               "decided_provenance_sha256": decided_provenance_sha256,
               "error": why, "recorded_mono": self.clock(), "recorded_wall": time.time()}
        with self._lock:
            self.ingest[run_id] = rec
        self.queue_record("INGEST", extra={"ingest": rec})
        return rec

    def begin_trial(self) -> Dict[str, Any]:
        """v6 2.1 STEP1 row and 3.5 Promote/Void. Before the FIRST trial: refuses
        only on a closing allocation. Before every later trial: the seven checks
        of Q9, read back, in order, first failure the cause. All pass: the
        reserved tuple becomes admissible (no field changes) and is returned.
        Any failure, or anything that cannot be observed: the tuple is voided with
        the check named, the cause offered, the allocation closes (option A) and
        `BetweenTrialCheckFailed` is raised. No coordinator is started, so no
        `trial_boundary` ever carries a voided tuple."""
        with self._lock:
            if self.state != ALLOC_OPEN:
                raise AllocationError(f"begin_trial in state {self.state}")
            prev, reserved = self._last_result, self.reserved
            first = self.trials_begun == 0 and prev is None
        if first:
            self.trials_begun += 1
            return self.admissible_tuple()
        results: List[Dict[str, Any]] = []
        failed: Optional[Tuple[str, str]] = None
        if prev is None:
            failed = ("0_trial_result", "no trial result handed in since the last "
                      "begin_trial (note_trial_result not called)")
        elif reserved is None:
            cause = ((prev.get("allocation") or {}).get("cause") or {})
            failed = ("0_reserved_tuple", "the last trial reserved no boundary tuple "
                      f"(state {prev.get('state')!r}; cause {cause or NOT_RECORDED})")
        else:
            for name, fn in zip(BETWEEN_TRIAL_CHECKS, (
                    self._chk1_commit, self._chk2_ingest, self._chk3_held,
                    self._chk4_stopped, self._chk5_listener, self._chk6_alive,
                    self._chk7_provenance)):
                try:
                    why = fn(prev)
                except Exception as exc:              # noqa: BLE001 - unobservable
                    why = f"could not be observed: {type(exc).__name__}: {exc}"
                results.append({"check": name, "ok": not why, "detail": why or ""})
                if why:
                    failed = (name, why)
                    break
        self.between_trial_checks.append({"run_id": (prev or {}).get("run_id"),
                                          "checks": results,
                                          "failed": failed})
        if failed is None:
            tup = self.promote_reserved()
            with self._lock:
                self._last_result = None
                self.trials_begun += 1
            return {k: tup[k] for k in ("allocation_id", "boundary_seq", "run_id",
                                        "trial_number", "prev_run_id")}
        name, why = failed
        self.void_reserved(f"{name}: {why}")
        self.offer_cause("between_trial_check_failed", f"{name}: {why}",
                         run_id=(prev or {}).get("run_id"), check=name)
        self.begin_close(f"between_trial_check_failed: {name}")
        raise BetweenTrialCheckFailed(name, why)

    # -- the seven (v6 Q9) --------------------------------------------------
    def _chk1_commit(self, prev: Dict[str, Any]) -> str:
        run_id = prev.get("run_id")
        db = (prev.get("allocation") or {}).get("ledger_db_path") or self.ledger_db_path
        if not db:
            return "no ledger path to read the trial row from"
        row = read_trial_row(db, run_id) or {}
        got = {k: row.get(k) for k in ("state", "commit_delivery_status",
                                       "commit_cleanup_status")}
        if got != {"state": "committed", "commit_delivery_status": "done",
                   "commit_cleanup_status": "done"}:
            return f"run {run_id} read back {got}"
        return ""

    def _chk2_ingest(self, prev: Dict[str, Any]) -> str:
        rec = self.ingest.get(prev.get("run_id"))
        if rec is None:
            return f"no record_ingest for run {prev.get('run_id')}"
        if not rec["ok"]:
            return (f"ingest/checkpoint not durable for run {rec['run_id']}: pending "
                    f"{rec['pending']}, error {rec['error'] or NOT_RECORDED}")
        return ""

    def _chk3_held(self, prev: Dict[str, Any]) -> str:
        db = (prev.get("allocation") or {}).get("ledger_db_path") or self.ledger_db_path
        if not db:
            return "no ledger path to read held reservations from"
        held = held_reservations_by_run(db)
        return f"held reservations (all runs): {held}" if held else ""

    def _chk4_stopped(self, prev: Dict[str, Any]) -> str:
        run_id = prev.get("run_id")
        td = (prev.get("allocation") or {}).get("teardown")
        if not isinstance(td, dict):
            return "no teardown facts on the trial result"
        with self._lock:
            kept = list(self._kept_readers.get(run_id, []))
        if run_id not in self._kept_readers:
            return f"no reader handles kept for run {run_id}"
        alive = [k["connection_id"] for k in kept if k["thread"].is_alive()]
        ev = self.live_evicted_readers()
        bad = []
        if alive:
            bad.append(f"reader threads alive: {alive}")
        if ev:
            bad.append(f"evicted readers alive: {ev}")
        if td.get("executors_shut_down") is not True:
            bad.append(f"executors shut down: {td.get('executors_shut_down')!r}")
        if td.get("orphan_fetch_residual") != 0:
            bad.append(f"orphan fetch residual {td.get('orphan_fetch_residual')!r}")
        return "; ".join(bad)

    def _chk5_listener(self, prev: Dict[str, Any]) -> str:     # noqa: ARG002
        ls = self.listener
        if ls is None or ls is not self._listener_at_open:
            return "listener is not the one bound at open()"
        if ls.fileno() == -1:
            return "listener closed"
        return ""

    def _chk6_alive(self, prev: Dict[str, Any]) -> str:
        frames = (prev.get("allocation") or {}).get("end_frames") or {}
        for wid, ef in frames.items():
            if ef.get("frame") != "trial_complete":
                e = self.workers.get(wid)
                if e is not None and e.status == "quarantined":
                    return f"worker_quarantined: {e.status_reason} ({wid})"
                return f"{ef.get('reason')} ({wid}: got {ef.get('frame')})"
        for wid, e in list(self.workers.items()):
            if e.status == "quarantined":
                return f"worker_quarantined: {e.status_reason} ({wid})"
            alive, why = self._observe_alive(wid, e)
            if not alive:
                facts = self.process_facts(wid)
                return (f"worker {wid} incarnation {e.incarnation} host "
                        f"{e.host or 'local'} pid {facts['pid']} not alive: {why}; exit "
                        f"{facts['exit_code']}, last stop {facts['last_stop_cause']}, "
                        f"log {facts['log_sha256']}")
        return ""

    def _observe_alive(self, wid: str, e: WorkerEntry) -> Tuple[bool, str]:
        probe = self._alive_probes.get(wid)
        if probe is not None:
            v = probe()
            return (True, "") if v is True else (False, str(v or "probe says gone"))
        if e.pid is None:
            return False, f"cannot be observed ({NOT_RECORDED}: no pid, no probe)"
        row = next((r for r in self.starts.values()
                    if r.worker_id == wid and r.pid == e.pid), None)
        if row is not None and row.popen is not None:
            code = row.popen.poll()
            if code is not None:
                e.exit_code = code
                return False, f"exited {code}"
        ident = read_proc_identity(e.pid)
        if ident is None or ident[1] != e.proc_start:
            return False, "pid gone or reused"
        return True, ""

    def _chk7_provenance(self, prev: Dict[str, Any]) -> str:
        ap = prev.get("allocation") or {}
        path, sha = ap.get("provenance_path"), ap.get("provenance_sha256")
        if not path or not sha:
            return "no per-run provenance path/sha256 on the trial result"
        if not ap.get("provenance_written_before_end_frame"):
            return "per-run provenance not recorded as written before the end frame"
        try:
            disk = _sha256_file(path)
        except OSError as exc:
            return f"{path}: {exc}"
        if disk != sha:
            return f"{path}: sha256 on disk {disk} != trial result {sha}"
        rec = self.ingest.get(prev.get("run_id")) or {}
        if rec.get("decided_provenance_sha256") != sha:
            return (f"{path}: Step 1 decided on {rec.get('decided_provenance_sha256')}, "
                    f"trial result names {sha}")
        return ""

    # ------------------------------------------------------------- next-open sweep
    def _sweep_siblings(self) -> Dict[str, Any]:
        """v6 2.3 last row, 4.2 [v5.1 R3] and [v6 Q2c], 4.4 crash row; A12.

        For every OTHER record folder beside this one:
          * the record is ORPHANED only if no process has its owner pid with its
            owner start time; an orphaned record's workers are found by the exact
            token search (never by name, never by pid alone) and reaped;
          * every start a record left unresolved (`UNAVAILABLE`, or still
            `starting` in a record with no close report) is searched again; a
            worker found is reaped and the start reads REAPED in the addendum; an
            EMPTY search does NOT resolve the start (Q2c (i));
          * every sweep writes a dated addendum beside that record (never into the
            close report), and its sha256 goes into this allocation's record;
          * the starts still unresolved are returned by slot, for the slot
            disposition (Q2c (iii))."""
        root = os.path.dirname(os.path.abspath(self.record_dir))
        out: Dict[str, Any] = {"swept_mono": self.clock(), "swept_wall": time.time(),
                               "records": [], "unresolved_slots": {}}
        try:
            names = sorted(os.listdir(root))
        except OSError:
            return out
        me = os.path.abspath(self.record_dir)
        for n in names:
            d = os.path.join(root, n)
            if os.path.abspath(d) == me or not os.path.isfile(os.path.join(d, RECORD_FILE)):
                continue
            out["records"].append(self._sweep_one(d, out["unresolved_slots"]))
        return out

    def _sweep_one(self, d: str, unresolved: Dict[str, Any]) -> Dict[str, Any]:
        entry: Dict[str, Any] = {"dir": d}
        try:
            with open(os.path.join(d, RECORD_FILE), "rb") as f:
                rec = json.loads(f.read())
        except (OSError, ValueError) as exc:
            entry["record"] = f"{UNAVAILABLE}: {exc}"
            return entry
        aid = rec.get("allocation_id") or ""
        entry["allocation_id"] = aid
        try:
            with open(os.path.join(d, CLOSE_REPORT_FILE), "rb") as f:
                report = json.loads(f.read())
        except (OSError, ValueError):
            report = None
        owner = read_proc_identity(int(rec.get("owner_pid") or 0)) if rec.get("owner_pid") else None
        owner_live = owner is not None and owner[1] == rec.get("owner_start")
        entry["owner_live"] = owner_live
        starts = dict(rec.get("starts") or {})
        for sid, s in ((report or {}).get("starts") or {}).items():
            starts.setdefault(sid, {}).update(s)
        resolved_later = {a.get("start_id") for a in _read_addenda(d)
                          if a.get("resolution") == "REAPED"}
        incs = sorted({int(w.get("incarnation") or 0)
                       for w in (rec.get("workers") or {}).values()} |
                      {int(s.get("incarnation") or 0) for s in starts.values()})
        reaped: List[Dict[str, Any]] = []
        if not owner_live and aid:
            for inc in incs:
                reaped += reap_by_token(aid, inc, grace_s=min(self.grace_s, 5.0))
        swept_starts = []
        for sid, s in starts.items():
            res = str(s.get("resolution") or "")
            unres = (res.startswith(UNAVAILABLE)
                     or (report is None and s.get("state") == "starting"))
            if not unres or sid in resolved_later:
                continue
            inc = int(s.get("incarnation") or 0)
            # a worker of this start's token already reaped above (orphan record)
            # resolves it as well as one found now
            found = [r for r in reaped if r.get("incarnation") == inc and r.get("pid")]
            new = reap_by_token(aid, inc, grace_s=min(self.grace_s, 5.0)) if aid else []
            reaped += new
            found += new
            row = {"start_id": sid, "slot": s.get("slot"), "searched_mono": self.clock(),
                   "found": len(found),
                   "resolution": "REAPED" if found else res or UNAVAILABLE}
            swept_starts.append(row)
            if not found and s.get("slot"):
                unresolved[s["slot"]] = {"start_id": sid, "allocation_id": aid}
        add = {"kind": "next_open_sweep", "by_allocation": self.allocation_id,
               "at_wall": time.time(), "owner_live": owner_live,
               "reaped": reaped, "starts": swept_starts}
        entry["addendum"], entry["addendum_sha256"] = _append_addendum(d, add)
        entry["reaped"] = reaped
        return entry

    def _late_start_returned(self, row: "StartRow") -> None:
        """v6 [v6 Q2c] (ii): a start that returns with a pid AFTER the reaper
        resolved it `UNAVAILABLE` triggers a TARGETED verification and reap of
        that pid by the exact match, recorded in the dated addendum."""
        found = []
        ident = read_proc_identity(row.pid) if row.pid else None
        if ident is not None and argv_matches_token(ident[0], self.allocation_id,
                                                    row.incarnation):
            found = _signal_verified(row.pid, ident, self.grace_s)
        add = {"kind": "late_start_return", "start_id": row.start_id,
               "slot": row.slot, "pid": row.pid, "at_wall": time.time(),
               "reaped": found,
               "resolution": "REAPED" if found else f"{UNAVAILABLE}: pid not matched"}
        path, sha = _append_addendum(self.record_dir, add)
        self.late_start_addenda.append({"path": path, "sha256": sha, **add})

    # ------------------------------------------------------------- per-trial gate
    def trial_gate(self, run_id: str, expected_workers: int, cutoff_s: float,
                   ack_type: type = BoundaryAckMessage,
                   frame_stamp_attr: str = "_h1h2_rx_monotonic") -> "TrialBoundaryGate":
        return TrialBoundaryGate(self, run_id, expected_workers, cutoff_s,
                                 ack_type=ack_type, frame_stamp_attr=frame_stamp_attr)

    def ack_timeout_for(self, worker_id: str) -> float:
        """[s352a N4] The window is the CARD's `boundary_ack_timeout` (M7 per card
        type and kernel action), the starting value only where none is set."""
        e = self.workers.get(worker_id)
        if e is not None:
            for key in (f"{e.card}:{e.kernel_action}", e.card):
                if key and key in self.boundary_ack_timeout_by_card:
                    return float(self.boundary_ack_timeout_by_card[key])
        return self.boundary_ack_timeout_s

    def note_quarantine(self, worker_id: str, reason: Optional[str]) -> None:
        """v6 3.3 [v5 G1]: recorded in the worker table with the reason, so check 6
        of the next `begin_trial()` names `worker_quarantined: <reason>`."""
        with self._lock:
            e = self.workers.get(worker_id)
            if e is not None:
                e.status, e.status_reason = "quarantined", str(reason or "")

    def process_facts(self, worker_id: str) -> Dict[str, Any]:
        """[s352a N3] The process facts owner answer 2b names (exit code, last stop
        cause, log sha256), from what the starter has; `NOT RECORDED` otherwise."""
        e = self.workers.get(worker_id)
        if e is None:
            return {"pid": NOT_RECORDED, "exit_code": NOT_RECORDED,
                    "last_stop_cause": NOT_RECORDED, "log_sha256": NOT_RECORDED}
        code = e.exit_code
        row = next((r for r in self.starts.values() if r.worker_id == worker_id
                    and r.popen is not None), None)
        if code is None and row is not None:
            code = row.popen.poll()
        log_sha = e.log_sha256
        if log_sha is None and e.log_path:
            ok, val = run_bounded(lambda: _sha256_file(e.log_path), 1.0, "facts-log")
            log_sha = val if ok and isinstance(val, str) else UNAVAILABLE
        return {"pid": e.pid if e.pid is not None else NOT_RECORDED,
                "exit_code": code if code is not None else NOT_RECORDED,
                "last_stop_cause": e.last_stop_cause or NOT_RECORDED,
                "log_sha256": log_sha or NOT_RECORDED}

    # ------------------------------------------------------------- starts
    def start_local_worker(self, worker_id: str, argv: List[str], *,
                           slot: str = "", env: Optional[Dict[str, str]] = None,
                           log_path: Optional[str] = None,
                           spawn: Optional[Callable[..., Any]] = None) -> StartRow:
        """Register `starting` BEFORE dispatch (v6 4.2 [v4 Q3a]); refuse on CLOSING."""
        import subprocess
        with self._lock:
            if self.state != ALLOC_OPEN:
                raise AllocationError(f"start refused in state {self.state}")
            # [s407a Q3b] the state is checked first: after a refused open the
            # worker table may be empty, and the refusal must name the state.
            e = self.workers[worker_id]
            row = StartRow(start_id=uuid.uuid4().hex[:12], worker_id=worker_id,
                           incarnation=e.incarnation, host="local", slot=slot,
                           state="starting", queued_mono=self.clock())
            self.starts[row.start_id] = row
        try:
            fh = open(log_path, "ab") if log_path else subprocess.DEVNULL
            p = (spawn or subprocess.Popen)(argv, env=env, stdout=fh, stderr=fh)
        except Exception as exc:                    # noqa: BLE001
            with self._lock:
                row.state = "start_failed"
                row.error = f"{type(exc).__name__}: {exc}"
                row.resolution = "NEVER_STARTED"   # the spawn itself raised
            row.returned.set()
            return row
        ident = read_proc_identity(p.pid)
        with self._lock:
            late = row.resolution is not None and row.resolution.startswith(UNAVAILABLE)
            row.state = "started"
            row.pid = p.pid
            row.popen = p
            row.proc_start = ident[1] if ident else None
            e.pid, e.proc_start, e.status = p.pid, row.proc_start, "started"
            e.log_path = log_path
        row.returned.set()
        if late:                                     # [s365a] v6 [v6 Q2c] (ii)
            self._late_start_returned(row)
        return row

    # ------------------------------------------------------------- close
    def begin_close(self, trigger: str, observed_mono: Optional[float] = None) -> None:
        """v6 4.2 [v4 Q3]: the ONLY way into closing. The first call sets CLOSING,
        records the trigger and starts the ONE reaper; a later call adds its
        trigger and joins the same reaper."""
        t = self.clock() if observed_mono is None else self.check_mono(observed_mono)
        start = False
        with self._lock:
            self.triggers.append({"trigger": trigger, "at_mono": t,
                                  "at_wall": time.time() - (self.clock() - t)})
            if self.state in (ALLOC_NEW, ALLOC_OPEN):
                self.state = ALLOC_CLOSING
                start = True
        if start:
            if trigger.startswith("OPEN_FAILED"):
                self.offer_cause("open_failed", trigger, observed_mono=t)
            self._reaper = threading.Thread(target=self._reap, name="alloc-reaper",
                                            daemon=True)
            self._reaper.start()

    def join_close(self, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        self._reaper_done.wait(self.reaper_deadline_s + 5.0 if timeout is None else timeout)
        return self.close_outcome

    def close(self, trigger: str = "step1_close") -> Dict[str, Any]:
        """STEP1's `finally`. Joins the reaper, then the writer with the time left
        of the total deadline (s352a G5), then restores the SIGTERM handler LAST."""
        t0 = self.clock()
        self.begin_close(trigger)
        self.join_close()
        outcome = dict(self.close_outcome or {"close_report": UNAVAILABLE,
                                              "reason": "reaper did not finish"})
        self._observer_stop.set()
        self._cancel_event.set()
        left = max(0.0, self.reaper_deadline_s - (self.clock() - t0))
        obs = self._observer
        if obs is not None and obs is not threading.current_thread():
            obs.join(left)                               # [s407a F2a] bounded
        unflushed = self.writer.close(left) if self.writer else []
        if unflushed:                                       # [s352a G5]
            outcome["record_writer_unflushed"] = unflushed
            outcome["record_writer"] = (f"{UNAVAILABLE}: record storage stalled; "
                                        f"{len(unflushed)} write(s) unflushed at close")
        with self._lock:
            self.state = ALLOC_CLOSED
        if self._sigterm_installed:
            signal.signal(signal.SIGTERM, self._prev_sigterm)
            self._sigterm_installed = False
        self.close_outcome = outcome
        return outcome

    # ------------------------------------------------------------- reaper
    def _reap(self) -> None:
        t0 = self.clock()
        deadline = t0 + self.reaper_deadline_s
        left = lambda: max(0.0, deadline - self.clock())       # noqa: E731
        rep: Dict[str, Any] = {"allocation_id": self.allocation_id,
                               "reaper_start_mono": t0}
        try:
            # step 1: queued, never waited on (v6 4.2 [v6 Q4a]).
            try:
                self.queue_record("CLOSING")
            except Exception as exc:                 # noqa: BLE001
                self.reap_errors.append({"closing_write": str(exc)})
            # step 2 (a): close the registry; the lock is taken with the time left.
            got = self._lock.acquire(timeout=left())
            if got:
                inventory = list(self._registry.values())
                self._lock.release()
            else:
                inventory = []
                rep["accept_fence"] = (f"{UNAVAILABLE}: accept fence not acquired by "
                                       f"{self.clock():.3f}")
            # step 2 (b): drain the listener queue, courtesy frame on a helper.
            drained: List[Dict[str, Any]] = []
            ls = self.listener
            if ls is not None and ls.fileno() != -1:
                try:
                    ls.setblocking(False)
                except OSError:
                    pass
                while left() > 0:
                    try:
                        q, _ = ls.accept()
                    except (BlockingIOError, InterruptedError):
                        break
                    except OSError:
                        break
                    drained.append(self._courtesy_close(q, min(self.send_timeout_s, left())))
            rep["drained_from_listener"] = drained
            # step 2 (c): then shut down and close the listener.
            if ls is not None:
                try:
                    ls.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    ls.close()
                except OSError:
                    pass
            rep["listener_closed_mono"] = self.clock()
            # step 2 (d): close every registry socket, without sending on it.
            with self._lock:
                inventory = list({id(s): s for s in inventory + list(self._registry.values())}.values())
                self._registry.clear()
            for s in inventory:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    s.close()
                except OSError:
                    pass
            rep["registry_sockets_closed"] = len(inventory)
            rep["registry_closed_mono"] = self.clock()
            # step 3: resolve starts, SIGTERM by identity, grace, SIGKILL.
            rep["starts"] = self._resolve_starts(deadline)
            rep["workers"] = self._terminate_processes(deadline, rep)
            # step 5: separate observed facts; the ledger read is on a helper [G6].
            rep["staging_release"] = self._bounded_staging_read(
                min(self.helper_timeout_s, left()))
            rep["evicted_readers_alive"] = len(self.live_evicted_readers())
            if self.reader_census is not None:
                ok, val = run_bounded(self.reader_census,
                                      min(self.helper_timeout_s, left()), "reader-census")
                rep["reader_threads_alive"] = val if ok else f"{UNAVAILABLE}: no census by deadline"
            # step 6: log hashing on a helper [G6]; then the report.
            rep["log_sha256"] = self._bounded_log_hashes(
                min(self.helper_timeout_s, left()))
        except Exception as exc:                      # noqa: BLE001
            self.reap_errors.append({"reaper_exception": f"{type(exc).__name__}: {exc}"})
        # [s407a F4] the FINAL record version: the tuple's final disposition and
        # the final state (CLOSED) go to allocation_record.json BEFORE the close
        # report, so the two files agree. The procfs read of the owner's start
        # time is made here, before the lock (no file I/O under the lock).
        try:
            owner_start = (read_proc_identity(os.getpid()) or ([], None))[1]
        except Exception:                             # noqa: BLE001
            owner_start = None
        with self._lock:
            if self.reserved is not None:                # v6 3.5 [v5 N6]
                self.reserved["state"] = "unpromoted_at_close"
                self.reserved["trigger"] = self.triggers[0]["trigger"] if self.triggers else None
                self.reserved = None
            self.state = ALLOC_CLOSED                    # [s407a F4] the reap is done
            final = self._snapshot_locked("CLOSED", owner_start=owner_start)
            self._final_record_queued = True
            # the close report reads the same state as the final record
            rep["triggers"] = list(self.triggers)
            rep["primary_cause"] = self.primary_cause
            rep["causes"] = list(self.causes)
            rep["boundary"] = [dict(b) for b in self.boundary_history]
            rep["kernel_action_failures"] = [dict(k) for k in self.kernel_action_failures]
        final_job: Optional[_WriteJob] = None
        why = ""
        try:
            final_job = self._submit_record("CLOSED", final)
            if not final_job.done.wait(left()):
                why = f"{UNAVAILABLE}: not landed by {self.clock():.3f} (mono)"
            elif not final_job.ok:
                why = f"{UNAVAILABLE}: {final_job.error}"
        except Exception as exc:                      # noqa: BLE001
            why = f"{UNAVAILABLE}: not queued: {type(exc).__name__}: {exc}"
        if not why:
            rep["final_record"] = {"label": "CLOSED", "state": ALLOC_CLOSED,
                                   "written": True, "sha256": final_job.sha256}
        else:
            rep["final_record"] = {"label": "CLOSED", "state": ALLOC_CLOSED,
                                   "written": False, "detail": why}
            self.reap_errors.append({"final_record": why})
        with self._lock:
            rep["reap_errors"] = list(self.reap_errors)
        job = self.writer.submit(CLOSE_REPORT_FILE, rep, kind="close_report",
                                 deadline_mono=deadline)              # [s398a X3]
        finished = job.done.wait(left())
        outcome: Dict[str, Any] = {"primary_cause": rep.get("primary_cause"),
                                   "triggers": rep.get("triggers"),
                                   "reaper_start_mono": t0,
                                   "listener_closed_mono": rep.get("listener_closed_mono"),
                                   "registry_closed_mono": rep.get("registry_closed_mono"),
                                   "workers": rep.get("workers"),
                                   "starts": rep.get("starts"),
                                   "staging_release": rep.get("staging_release"),
                                   "log_sha256": rep.get("log_sha256")}
        if finished and job.ok:
            outcome["close_report"] = "written"
            outcome["close_report_sha256"] = job.sha256
        else:
            returned = self.clock()
            with self._lock:                                   # [s352a G4] flag
                self._late_close = {"deadline_mono": deadline, "returned_mono": returned}
            stalled = self.writer.oldest_unflushed_mono()
            stalled = t0 if stalled is None else stalled
            outcome["close_report"] = (f"{UNAVAILABLE}: record storage stalled since "
                                       f"{stalled:.3f}" if not finished
                                       else f"{UNAVAILABLE}: {job.error}")
            outcome["close_report_sha256"] = None
        outcome["reaper_finished_mono"] = self.clock()
        self.close_outcome = outcome
        self._reaper_done.set()

    def _courtesy_close(self, q: socket.socket, timeout: float) -> Dict[str, Any]:
        def _send():
            q.settimeout(max(0.01, timeout))
            q.sendall(message_to_bytes(MinerShutdownMessage(reason="allocation_closing")))
        ok, val = run_bounded(_send, timeout, "courtesy")
        res = {"courtesy": ("SENT" if ok and not (isinstance(val, dict) and "error" in val)
                            else "SHUTDOWN_NOT_DELIVERED")}
        try:
            q.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        q.close()
        return res

    def _resolve_starts(self, deadline: float) -> Dict[str, Any]:
        res_deadline = min(deadline, self.clock() + self.start_resolution_deadline_s)
        out = {}
        for sid, row in list(self.starts.items()):
            row.returned.wait(max(0.0, res_deadline - self.clock()))
            with self._lock:
                if row.state == "starting":
                    row.resolution = (f"{UNAVAILABLE}: start unresolved by "
                                      f"{self.clock():.3f}")
                out[sid] = {"worker_id": row.worker_id, "state": row.state,
                            "pid": row.pid, "resolution": row.resolution}
        return out

    def _terminate_processes(self, deadline: float, rep: Dict[str, Any]) -> Dict[str, Any]:
        targets = []
        for row in list(self.starts.values()):
            if row.state != "started" or row.pid is None:
                continue
            ident = read_proc_identity(row.pid)
            # v6 Q2b (v): read start time and cmdline again before signalling.
            if ident is None or ident[1] != row.proc_start:
                targets.append((row, "gone_or_reused"))
                continue
            try:
                os.kill(row.pid, signal.SIGTERM)
                targets.append((row, "sigterm"))
            except ProcessLookupError:
                targets.append((row, "gone_or_reused"))
        rep["sigterm_sent_mono"] = self.clock()
        grace_end = min(deadline, self.clock() + self.grace_s)
        out = {}
        for row, how in targets:
            code = None
            if row.popen is not None:
                try:
                    code = row.popen.wait(timeout=max(0.0, grace_end - self.clock()))
                except Exception:                       # noqa: BLE001
                    code = None
            if code is None and how == "sigterm":
                ident = read_proc_identity(row.pid)
                if ident is not None and ident[1] == row.proc_start:
                    try:
                        os.kill(row.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    if row.popen is not None:
                        try:
                            code = row.popen.wait(timeout=max(0.0, min(
                                self.post_kill_check_s, deadline - self.clock())))
                        except Exception:               # noqa: BLE001
                            code = None
            alive = read_proc_identity(row.pid)
            gone = alive is None or alive[1] != row.proc_start
            disp = "RELEASED" if gone else "STILL_HELD"
            with self._lock:
                row.resolution = "REAPED" if gone else "STILL_HELD"
                e = self.workers.get(row.worker_id)
                if e is not None:
                    e.status = "released" if gone else "still_held"
                    e.exit_code = code if code is not None else e.exit_code
            out[row.worker_id] = {"disposition": disp,
                                  "exit": code if code is not None else NOT_RECORDED,
                                  "at_mono": self.clock()}
        return out

    def _bounded_staging_read(self, timeout: float) -> Any:
        """[s352a G6] step 5's ledger read on a helper, joined with the time left."""
        if self.staging_reader is None:
            return NOT_RECORDED
        ok, val = run_bounded(lambda: self.staging_reader(list(self.run_ids)),
                              timeout, "staging-read")
        if not ok:
            return f"{UNAVAILABLE}: staging ledger read not finished by deadline"
        return val

    def _bounded_log_hashes(self, timeout: float) -> Dict[str, Any]:
        """[s352a G6] step 6's log hashing on a helper, joined with the time left."""
        paths = sorted({e.log_path for e in self.workers.values() if e.log_path})
        if not paths:
            return {}
        box: Dict[str, Any] = {}

        def _hash_all():
            for p in paths:
                try:
                    box[p] = _sha256_file(p)
                except OSError as exc:
                    box[p] = f"{UNAVAILABLE}: {exc}"
            return box

        ok, _ = run_bounded(_hash_all, timeout, "log-hash")
        out = dict(box)
        for p in paths:
            if p not in out:
                out[p] = f"{UNAVAILABLE}: not hashed by deadline"
        if not ok:
            out["_note"] = f"{UNAVAILABLE}: log hashing not finished by deadline"
        return out


# ---------------------------------------------------------------------------
# The per-trial boundary gate (v6 3.5 [v6 Q3]; s352a G1, G2, G3, N1-N4)
# ---------------------------------------------------------------------------
@dataclass
class _ConnBoundary:
    worker_id: str
    incarnation: int
    register_arrival_mono: Optional[float]
    qualified_mono: Optional[float] = None
    send_mono: Optional[float] = None
    send_wall: Optional[float] = None
    deadline_mono: Optional[float] = None
    window_s: Optional[float] = None
    outcome: str = "awaiting"        # awaiting|accepted|refused|expired|late|dropped|send_failed
    #                                  |dropped_after_accept [s403a F2]
    detail: str = ""
    event_mono: Optional[float] = None
    ack_arrival_mono: Optional[float] = None
    ack_dequeue_mono: Optional[float] = None
    deferred_passes: int = 0
    # [s398a X1] the latest arrival stamp of any frame dequeued FROM THIS
    # connection. Each connection has one reader, which stamps at decode and puts
    # in stamp order, so a frame of this connection stamped after the deadline
    # proves this connection's ack is not still in flight. Another connection's
    # stamp proves nothing (readers' puts interleave out of stamp order).
    last_frame_mono: Optional[float] = None
    facts: Dict[str, Any] = field(default_factory=dict)
    # [s403a L3] a kernel-action failure at an earlier trial_complete that this
    # connection's boundary retried, as the gate recorded it from the ack.
    prior_kernel_failure: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GateDecision:
    kind: str                         # "wait" | "proceed" | "fail" | "none"
    terminal_class: str = ""
    reason: str = ""
    worker_id: Optional[str] = None
    observed_mono: Optional[float] = None


class TrialBoundaryGate:
    """Driven by ONE trial's coordinator, from its serve thread only."""

    def __init__(self, allocation: Allocation, run_id: str, expected_workers: int,
                 cutoff_s: float, *, ack_type: type = BoundaryAckMessage,
                 frame_stamp_attr: str = "_h1h2_rx_monotonic"):
        self.alloc = allocation
        self.run_id = run_id
        self.expected = int(expected_workers)
        self.cutoff_s = float(cutoff_s)
        self.stamp_attr = frame_stamp_attr
        self.ack_type = ack_type
        self._assert_ack_takes_stamp()                     # [s352a N2]
        self.clock = allocation.clock                      # [s352a G3]
        self.conns: Dict[Any, _ConnBoundary] = {}
        self.stage_idx: Optional[int] = None
        self.stage_start_mono: Optional[float] = None
        self.stage_start_wall: Optional[float] = None
        self.m7: List[Dict[str, Any]] = []
        self.lost_in_stage: List[Dict[str, Any]] = []
        # [s403a L3] every retried trial_complete kernel-action failure an ack
        # carried to this trial (also in that connection's M7 rows).
        self.kernel_action_failures: List[Dict[str, Any]] = []
        self.terminal_set = False

    # -- N2 ----------------------------------------------------------------
    def _assert_ack_takes_stamp(self) -> None:
        probe = self.ack_type()
        try:
            object.__setattr__(probe, self.stamp_attr, 0.0)
        except (AttributeError, TypeError) as exc:
            raise BoundaryAckTypeError(
                f"{self.ack_type.__name__} refuses the reader's arrival stamp "
                f"({self.stamp_attr}): every ack would be refused as late") from exc
        if getattr(probe, self.stamp_attr, None) != 0.0:
            raise BoundaryAckTypeError(f"{self.ack_type.__name__} drops the arrival stamp")

    # -- N1 ----------------------------------------------------------------
    def closing(self) -> bool:
        return self.alloc.is_closing()

    def register_refusal(self, msg: Any) -> Optional[str]:
        """v6 3.3: the pair check, BEFORE any bind; [s352a N1] and CLOSING refused
        at REGISTER disposition."""
        if self.closing():
            return "allocation CLOSING: registration refused"
        wid = getattr(msg, "worker_id", "")
        aid = getattr(msg, "allocation_id", "") or ""
        inc = getattr(msg, "incarnation", 0)
        e = self.alloc.workers.get(wid)
        if e is None:
            return f"worker {wid!r} not in allocation {self.alloc.allocation_id}"
        if aid != self.alloc.allocation_id or int(inc or 0) != e.incarnation:
            return (f"pair mismatch for {wid!r}: presented ({aid!r}, {inc!r}), "
                    f"expected ({self.alloc.allocation_id!r}, {e.incarnation})")
        return None

    # -- stage arming --------------------------------------------------------
    def arm_stage(self, stage_idx: int) -> None:
        if self.stage_idx != stage_idx:
            self.stage_idx = stage_idx
            self.stage_start_mono = self.clock()
            self.stage_start_wall = time.time()
            self.lost_in_stage = []

    def cutoff_mono(self) -> Optional[float]:
        return None if self.stage_start_mono is None else self.stage_start_mono + self.cutoff_s

    # -- registration --------------------------------------------------------
    def boundary_message(self, worker_id: str) -> TrialBoundaryMessage:
        t = self.alloc.admissible_tuple()
        return TrialBoundaryMessage(worker_id=worker_id, admitting_run_id=self.run_id, **t)

    def note_boundary_sent(self, conn: Any, register_msg: Any, ok: bool,
                           error: Optional[str] = None) -> None:
        wid = register_msg.worker_id
        e = self.alloc.workers.get(wid)
        send = self.clock()
        arrival = getattr(register_msg, self.stamp_attr, None)
        cb = _ConnBoundary(worker_id=wid, incarnation=(e.incarnation if e else 0),
                           register_arrival_mono=arrival)
        cb.send_mono, cb.send_wall = send, time.time()
        # [s352a G2] a registration QUALIFIES at its REGISTER frame's arrival stamp
        # (provided the boundary send then succeeds), not at the send: a held serve
        # pass must not turn an in-time registration into an admission timeout.
        # A REGISTER with no stamp (never accepted/stamped) qualifies at the send.
        cb.qualified_mono = arrival if arrival is not None else send
        cb.window_s = self.alloc.ack_timeout_for(wid)                    # [N4]
        cb.deadline_mono = send + cb.window_s
        if not ok:
            cb.outcome, cb.detail, cb.event_mono = ("send_failed",
                                                    f"trial_boundary_send_failed: {error}",
                                                    send)
            cb.qualified_mono = None
            self._lost(cb)
        self.conns[conn] = cb
        self._m7(cb)

    def note_drop(self, conn: Any, cause: str) -> None:
        cb = self.conns.get(conn)
        if cb is None or cb.outcome not in ("awaiting", "accepted"):
            return
        if cb.outcome == "accepted":
            # [s403a F2] a connection whose ack was accepted and which then
            # drops no longer counts: it leaves confirmed_workers() (outcome is
            # no longer "accepted") and qualified() (outcome listed there) until
            # that worker's NEXT connection is registered and accepted on its own
            # window. Recorded in M7 and lost_in_stage like a drop while awaiting,
            # so a cutoff failure names it.
            cb.outcome = "dropped_after_accept"
            cb.detail = f"dropped after boundary_ack accepted ({cause})"
        else:
            cb.outcome = "dropped"
            cb.detail = f"dropped awaiting boundary_ack ({cause})"
        cb.event_mono = self.clock()
        cb.facts = self.alloc.process_facts(cb.worker_id)                # [N3]
        self._lost(cb)
        self._m7(cb)

    def _lost(self, cb: _ConnBoundary) -> None:
        self.lost_in_stage.append({"worker_id": cb.worker_id, "incarnation": cb.incarnation,
                                   "cause": cb.detail, "at_mono": cb.event_mono,
                                   **(cb.facts or {})})

    # -- acks ----------------------------------------------------------------
    def note_ack(self, conn: Any, bound_worker_id: Optional[str], ack: Any,
                 dequeue_mono: Optional[float] = None) -> str:
        """Returns the outcome recorded, or "ignored"."""
        dq = self.clock() if dequeue_mono is None else dequeue_mono
        cb = self.conns.get(conn)
        if cb is None or self.terminal_set or cb.outcome != "awaiting":
            logger.warning("[ALLOC] boundary_ack ignored on %r (no awaiting window)", conn)
            return "ignored"
        if bound_worker_id is None or getattr(ack, "worker_id", None) != bound_worker_id \
                or bound_worker_id != cb.worker_id:
            logger.warning("[ALLOC] boundary_ack ignored: envelope %r vs bound %r",
                           getattr(ack, "worker_id", None), bound_worker_id)
            return "ignored"
        arrival = getattr(ack, self.stamp_attr, None)
        cb.ack_arrival_mono, cb.ack_dequeue_mono = arrival, dq
        self._note_prior_kernel_failure(cb, ack)                     # [s403a L3]
        if arrival is None or arrival > cb.deadline_mono:
            cb.outcome, cb.event_mono = "late", (arrival if arrival is not None else dq)
            cb.detail = (f"ack arrived {arrival} after deadline {cb.deadline_mono:.3f}"
                         if arrival is not None else "ack carries no arrival stamp")
            self._m7(cb)
            return cb.outcome
        why = self._check_ack(cb, ack)
        if why:
            cb.outcome, cb.event_mono, cb.detail = "refused", arrival, why
        else:
            cb.outcome, cb.event_mono = "accepted", arrival
        self._m7(cb)
        return cb.outcome

    def _note_prior_kernel_failure(self, cb: _ConnBoundary, ack: Any) -> None:
        """[s403a L3] A kernel-action failure at an earlier trial_complete, which
        this boundary retried, travels on this ack (`prior_kernel_action_failure`,
        set by the worker). It is recorded whatever this ack's outcome (accepted,
        refused, late, or the retry's own kernel_action_failed): on the connection
        (so every later M7 row of it carries it) and in `kernel_action_failures`.
        The coordinator copies M7 into the trial result (`allocation.m7`) and Step
        1's `Allocation.note_trial_result` writes the list into the record."""
        prior = getattr(ack, "prior_kernel_action_failure", None)
        if not isinstance(prior, dict) or not prior:
            return
        rec = {"worker_id": cb.worker_id, "incarnation": cb.incarnation,
               "frame": prior.get("frame"),
               "failed_worker_id": prior.get("worker_id"),
               "failed_incarnation": prior.get("incarnation"),
               "failed_boundary_seq": prior.get("boundary_seq"),
               "failed_run_id": prior.get("run_id"),
               "why": prior.get("why"),
               "failed_wall": prior.get("failed_wall"),
               "retried_by_run_id": self.run_id,
               "retry_ack_outcome": getattr(ack, "outcome", None),
               "retry_ack_arrival_mono": cb.ack_arrival_mono}
        cb.prior_kernel_failure = rec
        self.kernel_action_failures.append(dict(rec))
        # [s407a Q6b] handed to the allocation at once, with this (the retrying)
        # trial's run id: from here every record version and the close report
        # carry it, whether or not the trial then returns a result.
        self.alloc.note_kernel_action_failures([rec])

    def _check_ack(self, cb: _ConnBoundary, ack: Any) -> str:
        adm = self.alloc.admissible_tuple()
        e = self.alloc.workers.get(cb.worker_id)
        exp_kernel = e.kernel_action if e else ""
        seq = adm["boundary_seq"]
        checks = [
            (ack.allocation_id == self.alloc.allocation_id, "allocation_id"),
            (int(ack.incarnation) == cb.incarnation, "incarnation"),
            (int(ack.boundary_seq) == seq, "boundary_seq"),
            (ack.run_id == adm["run_id"], "run_id"),
            (ack.admitting_run_id == self.run_id, "admitting_run_id"),
            (ack.outcome in ("applied", "repeat"), "outcome"),
            (int(ack.resets_for_seq) == (1 if seq > 0 else 0), "resets_for_seq"),
            (ack.state == "idle" and not ack.current_stripe_id, "state"),
            (ack.kernel_action == exp_kernel, "kernel_action"),
            (int(ack.kernel_action_seq) == seq, "kernel_action_seq"),
        ]
        bad = [n for ok, n in checks if not ok]
        if not bad:
            return ""
        if ack.outcome == ACK_OUTCOME_KERNEL_ACTION_FAILED:          # [s398a X4]
            return (f"kernel_action_failed on worker {cb.worker_id} (incarnation "
                    f"{cb.incarnation}, pid {ack.pid}, kernel_action "
                    f"{ack.kernel_action!r}, cache root {ack.cache_dir!r}) applying "
                    f"seq {seq}, run {adm['run_id']!r}: the worker stopped; see its log")
        return (f"wrong boundary_ack from {cb.worker_id} (incarnation {cb.incarnation}, "
                f"pid {ack.pid}): fields {bad}; expected (seq {seq}, run {adm['run_id']!r}), "
                f"got (seq {ack.boundary_seq}, run {ack.run_id!r}, outcome {ack.outcome!r})")

    # -- G1: expiry ------------------------------------------------------------
    def note_frame(self, conn: Any, arrival: Optional[float]) -> None:
        """[s398a X1] Keep the latest frame stamp per connection (every frame the
        drain dequeues, any type)."""
        cb = self.conns.get(conn)
        if cb is None or arrival is None:
            return
        if cb.last_frame_mono is None or arrival > cb.last_frame_mono:
            cb.last_frame_mono = arrival

    def note_drain_pass(self, drain_stop: str,
                        per_conn_max: Optional[Any] = None) -> None:
        """[s352a G1, s398a X1] An awaiting window past its deadline is declared
        expired when the drain ended `empty`, OR a frame FROM THAT CONNECTION
        stamped after its deadline has been dequeued (that connection's reader puts
        in stamp order, so its ack, if sent in time, is already out), OR after
        `expiry_max_deferred_passes` deferred passes, whichever comes first.

        `per_conn_max` maps connection -> the latest stamp dequeued from it this
        pass (folded into `note_frame`). A bare number names no connection and
        proves nothing about any window: it is ignored (s385a X1 was exactly a
        stamp of connection c0 expiring connection c1's in-time ack)."""
        if isinstance(per_conn_max, dict):
            for conn, arr in per_conn_max.items():
                self.note_frame(conn, arr)
        now = self.clock()
        for cb in self.conns.values():
            if cb.outcome != "awaiting" or now <= cb.deadline_mono:
                continue
            later = (cb.last_frame_mono is not None
                     and cb.last_frame_mono > cb.deadline_mono)
            if drain_stop == "empty" or later or \
                    cb.deferred_passes >= self.alloc.expiry_max_deferred_passes:
                cb.outcome, cb.event_mono = "expired", cb.deadline_mono
                cb.detail = (f"no ack by {cb.deadline_mono:.3f} (mono; window "
                             f"{cb.window_s}s from send)")
                self._m7(cb)
            else:
                cb.deferred_passes += 1

    # -- the decision ----------------------------------------------------------
    def qualified(self) -> List[_ConnBoundary]:
        """Registrations that qualified by the cutoff. A window that later expired,
        or an ack refused or late, still QUALIFIED (the worker registered in time,
        so the missing or wrong ack is the cause, v6 3.5 row 2); only a drop or a
        failed send leaves the count (row 3)."""
        cut = self.cutoff_mono()
        return [cb for cb in self.conns.values()
                if cb.outcome not in ("dropped", "dropped_after_accept",   # [s403a F2]
                                      "send_failed")
                and cb.qualified_mono is not None
                and (cut is None or cb.qualified_mono <= cut)]

    def confirmed_conns(self) -> List[Any]:
        return [k for k, cb in self.conns.items() if cb.outcome == "accepted"]

    def qualified_workers(self) -> set:
        """[s398a X2] the gate counts distinct WORKERS: a reconnect of an accepted
        worker (a second connection, same worker_id) does not qualify twice."""
        return {cb.worker_id for cb in self.qualified()}

    def confirmed_workers(self) -> set:
        """[s398a X2] distinct workers with an accepted connection."""
        return {cb.worker_id for cb in self.conns.values() if cb.outcome == "accepted"}

    def is_confirmed(self, conn: Any) -> bool:
        cb = self.conns.get(conn)
        return cb is not None and cb.outcome == "accepted"

    def dispatch_allowed(self, conn: Any) -> bool:
        """v6 3.5 [v4 Q1b] the send gate; [s352a N1] also refused on CLOSING."""
        return (not self.closing()) and self.is_confirmed(conn)

    def admission_end_if_sent_by_cutoff_s(self) -> float:
        """[s352a N4; s407a Q2b: renamed from `admission_bound_s`, which claimed
        a bound the code does not keep] The cutoff plus the LONGEST per-card
        `boundary_ack_timeout` among the workers, in seconds after the stage start.

        This is where the stage's admission phase ends ONLY IF every qualified
        registration's `trial_boundary` is sent by the cutoff and no expiry is
        deferred. It is NOT a bound on the admission phase: each window runs from
        its own send (`note_boundary_sent`), and a serve pass held past the cutoff
        sends later than the REGISTER's arrival stamp, so a window can end after
        this number by the send delay; an expired window may further be deferred
        by up to `expiry_max_deferred_passes` serve passes (counted in passes, not
        time), so no number in seconds bounds it. Reported, not enforced."""
        ids = list(self.alloc.workers) or [""]
        return self.cutoff_s + max(self.alloc.ack_timeout_for(w) for w in ids)

    _LOST_OUTCOMES = ("dropped", "dropped_after_accept", "send_failed")

    def _qualified_workers_at(self, t: float) -> set:
        """[s407a Q2c] distinct workers qualified by the cutoff whose qualifying
        connection had not been lost at time `t` (a loss with no time counts as
        lost, as in `qualified()`)."""
        cut = self.cutoff_mono()
        out = set()
        for cb in self.conns.values():
            if cb.qualified_mono is None or (cut is not None and cb.qualified_mono > cut):
                continue
            if cb.qualified_mono > t:
                continue
            if cb.outcome in self._LOST_OUTCOMES and (cb.event_mono is None
                                                      or cb.event_mono <= t):
                continue
            out.add(cb.worker_id)
        return out

    def decide(self, stage_idx: int, stage_assigned: bool) -> GateDecision:
        """Earliest wins on the ONE monotonic clock; on equal times rows 1-4 order."""
        if self.terminal_set:
            return GateDecision("none")
        if not stage_assigned:
            self.arm_stage(stage_idx)
        now = self.clock()
        cands: List[Tuple[float, int, GateDecision]] = []
        for cb in self.conns.values():
            if cb.outcome in ("refused", "late"):
                cands.append((cb.event_mono, 1, self._unconfirmed(cb)))
            elif cb.outcome == "expired":
                cands.append((cb.event_mono, 2, self._unconfirmed(cb)))
        if not stage_assigned:
            cut = self.cutoff_mono()
            if now > cut and len(self.qualified_workers()) < self.expected:
                # [s407a Q2c] v6 3.5 rows 3-4, earliest wins: a shortage that
                # exists AT the cutoff is the cause, at the cutoff, with the count
                # at the cutoff (row 4). Only when the count at the cutoff was
                # enough is the cause the FIRST later loss (in time order) that
                # brought it below expected (row 3); later losses never move it.
                n_cut = len(self._qualified_workers_at(cut))
                t, order, n_at = cut, 4, n_cut
                if n_cut >= self.expected:
                    late = sorted(l["at_mono"] for l in self.lost_in_stage
                                  if l["at_mono"] is not None and l["at_mono"] > cut)
                    for lt in late:
                        n_lt = len(self._qualified_workers_at(lt))
                        if n_lt < self.expected:
                            t, order, n_at = lt, 3, n_lt
                            break
                    else:
                        t, order, n_at = (late[-1], 3, len(self.qualified_workers())) \
                            if late else (now, 3, len(self.qualified_workers()))
                lost = "; ".join(
                    f"{l['worker_id']} {l['cause']} at {l['at_mono']} (exit "
                    f"{l.get('exit_code')}, last stop {l.get('last_stop_cause')}, log "
                    f"{l.get('log_sha256')})"
                    for l in sorted(self.lost_in_stage,
                                    key=lambda l: (l["at_mono"] is None,
                                                   l["at_mono"] or 0.0))) or "none"
                when = ("by the cutoff" if order == 4 else
                        f"after a loss at {t:.3f} (mono; {n_cut} by the cutoff)")
                reason = (f"stage {stage_idx}: expected {self.expected} qualified "
                          f"worker(s), {n_at} {when} "
                          f"({self.cutoff_s:.1f}s, mono); connections lost awaiting "
                          f"boundary_ack: {lost}")
                cands.append((t, order, GateDecision(
                    "fail", TC_WORKER_ADMISSION_TIMEOUT, reason, None, t)))
        if cands:
            cands.sort(key=lambda c: (c[0], c[1]))
            d = cands[0][2]
            self.terminal_set = True
            self.alloc.offer_cause(d.terminal_class, d.reason, observed_mono=d.observed_mono,
                                   run_id=self.run_id, worker_id=d.worker_id)
            return d
        if not stage_assigned:
            if len(self.confirmed_workers()) >= self.expected:    # [s398a X2]
                return GateDecision("proceed")
            return GateDecision("wait")
        return GateDecision("none")

    def _unconfirmed(self, cb: _ConnBoundary) -> GateDecision:
        e = self.alloc.workers.get(cb.worker_id)
        adm = self.alloc.admissible_tuple()
        reason = (f"boundary_unconfirmed: worker {cb.worker_id} incarnation "
                  f"{cb.incarnation} host {e.host if e else NOT_RECORDED} pid "
                  f"{(e.pid if e and e.pid else NOT_RECORDED)}; expected (seq "
                  f"{adm['boundary_seq']}, run {adm['run_id']!r}); {cb.detail}")
        return GateDecision("fail", TC_BOUNDARY_UNCONFIRMED, reason, cb.worker_id,
                            cb.event_mono)

    # -- end frame (v6 3.6 [v5 G1, G2]) ---------------------------------------
    def end_frame(self, worker_id: str, conn: Any,
                  reserved: Optional[Dict[str, Any]]) -> Tuple[Any, str]:
        if reserved is not None and self.is_confirmed(conn):
            return TrialCompleteMessage(worker_id=worker_id, **reserved), "trial_complete"
        cb = self.conns.get(conn)
        why = ("unconfirmed at trial end" if cb is not None and cb.outcome == "awaiting"
               else "trial did not reserve a boundary" if reserved is None
               else f"not confirmed ({cb.outcome if cb else 'no boundary sent'})")
        return MinerShutdownMessage(worker_id=worker_id, reason=why), why

    # -- M7 (v6 3.5; s352a G3: every field names its clock) -------------------
    def _m7(self, cb: _ConnBoundary) -> None:
        self.m7.append({
            "run_id": self.run_id, "worker_id": cb.worker_id,
            "incarnation": cb.incarnation, "outcome": cb.outcome,
            "register_arrival_mono": cb.register_arrival_mono,
            "qualified_mono": cb.qualified_mono,
            "send_mono": cb.send_mono, "send_wall": cb.send_wall,
            "deadline_mono": cb.deadline_mono, "window_s": cb.window_s,
            "ack_arrival_mono": cb.ack_arrival_mono,
            "ack_dequeue_mono": cb.ack_dequeue_mono,
            "latency_s": (None if cb.ack_arrival_mono is None or cb.send_mono is None
                          else cb.ack_arrival_mono - cb.send_mono),
            "detail": cb.detail, "facts": dict(cb.facts),
            "prior_kernel_action_failure": dict(cb.prior_kernel_failure),   # [s403a L3]
        })
