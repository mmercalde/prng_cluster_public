#!/usr/bin/env python3
"""
[ITEM6 lane A+B] The TFM loop: one cycle per newly published draw, in an isolated workspace.

Plan: docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md §3 (lane A: context, snapshot, successor,
histories, checkpoint, cycle, decision, restart, workspace claim, child liveness, seal class,
seal_k; lane B: the bound approval route). Owner rulings 2026-11-30 govern over the plan:
  - no manual approval as the normal path (OWNER_RULING_no_manual_approval_20261130.txt): the loop
    runs [6] every cycle (predict, seal, grade). --approve-loop / --reject-loop are kept only as a
    test hook and emergency override for bound replay requests.
  - Q12 = yes: Chapter 13 requests written during the loop are RECORD-ONLY (Chapter 13
    --approval-requests audit_only --audit-request-path, lane G). Fallback when those flags are
    absent: the loop refuses to start while an actionable request is pending, and a cycle whose
    Chapter 13 call wrote an actionable request stops before Step 6.
  - AMENDED by the owner, 2026-12-25, 1:21 PM: "The November 30 record-only restriction is amended to
    allow the learning loop to pass retraining requests to the existing approval system." Chapter 13
    still writes a record. With trigger_approver.retrain = watcher a practice cycle hands it to
    WATCHER's approver (_watcher_retrain); at person nothing changes. Real draws need the owner's separate word.
  - Item 27 can record a full-rerun request for review in replay. Dispatch requires the
    Step 1 child dataset and Step 2 pin contracts.
Beta X-ITEM6-PLAN R3 required gates are closed here: one claim at a fixed path (Q1), the
Chapter 13 child journaled like step children (Q1), grade-call recovery by pinned identity (Q1),
terminal and approval records before generic rows (Q1), the selected grade read from Chapter 13's
own result file (Q2), exact genesis ERROR_MISSING (Q2), audit-only requests (Q3), an unexplained
open tail classified before any seal retry (Finding 2), and the stream bound at entry (Finding 1).

Nothing here measures hit rate. Every cycle is labelled DEVELOPMENT_DATA.
"""
import errno
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import closing, nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path

# --------------------------------------------------------------------------- names ----
SCHEMA_WORKSPACE = "tfm.loop.workspace.v1"
SCHEMA_CONTEXT = "tfm.loop.context.v1"
SCHEMA_CYCLE = "tfm.loop.cycle.v1"
SCHEMA_DECISION = "tfm.loop.decision.v1"
SCHEMA_PENDING = "tfm.loop.pending.v1"
SCHEMA_APPROVAL = "tfm.loop.approval.v1"
SCHEMA_CHECKPOINT = "tfm.loop.training_checkpoint.v1"
SCHEMA_FIXTURE = "tfm.loop.replay_approval_fixture.v1"
SCHEMA_BINDING = "tfm.loop.stream_binding.v1"
SCHEMA_CHILD = "tfm.loop.child.v1"

MARKER_NAME = "loop_workspace.json"            # written by scripts/make_loop_workspace.py (lane D)
CLAIM_NAME = ".loop_workspace.claim"           # fixed: <workspace>/.loop_workspace.claim (R3 Q1)
RUNS_NAME = "loop_runs"                        # fixed: <workspace>/loop_runs
CHECKPOINT_NAME = "training_checkpoint.json"   # <workspace>/loop_runs/training_checkpoint.json
BINDING_NAME = "loop_stream_binding.json"      # <ledger dir>/loop_stream_binding.json
LEDGER_NAME = "sealed_pools.jsonl"
GRADES_NAME = "pool_grades.jsonl"
KNOWN_NAME = "outcome_known.jsonl"
PENDING_APPROVAL_NAME = "pending_approval.json"   # Chapter 13's actionable request (c13t:57)
COOLDOWN_NAME = ".chapter13_cooldown_state.json"  # c13t:56

# The loop-scoped list encoding (plan §3.1a): only these keys, only with run_step(_loop=...).
LOOP_LIST_KEYS = frozenset({"seal_k"})
# Legacy step lists and the exact full-rerun proposal available in opted-in replay.
V1_ALLOWED_STEPS = (3, 5, 6)
FULL_REPLAY_STEPS = (1, 2, 3, 4, 5, 6)
REGIME_ORIGIN = "chapter13_regime"
REGIME_POLICY = "loop_regime_search"
REGIME_DISPATCH_UNAVAILABLE = "REGIME_DISPATCH_UNAVAILABLE"
# Why a regime day is graded and sealed with [6] and no proposal is made.
REGIME_HOLDS = {
    "REGIME_POLICY_CHANGED": "watcher_policies.json changed after this cycle started",
    "REGIME_EXECUTION_SET": "the workspace names another node; a full rerun requires localhost",
    "REGIME_HISTORIES_REQUIRED": "pinned histories are missing (--loop-histories pinned)"}
REGIME_PREV_UNKNOWN = "unknown"     # the link to an earlier rejection could not be worked out
# Step 5 report level the loop always passes (owner ruling 2026-11-30 evening, item 1,
# logs/e2e_session/OWNER_RULING_evening_diagnostics_frontier_20261130.txt; closes the 2026-11-23
# ruling "full diagnostics by default", OWNER_RULING_defaults_20261123.txt item 3). WATCHER drops it
# for a step whose manifest does not declare diagnostics_level (Steps 3 and 6), and it would drop it
# for Step 5 too if the workspace's agent_manifests/reinforcement.json did not declare it
# (agents/watcher_agent.py run_step, "Skipping param ... not declared"). So the loop RELIES on that
# declaration: run() and approve() refuse STEP5_DIAGNOSTICS_UNDECLARED without it
# (require_step5_diagnostics_declared; attack s26c N5).
LOOP_DIAGNOSTICS_LEVEL = "full"
STEP5_MANIFEST = os.path.join("agent_manifests", "reinforcement.json")

# Chapter 13 result handoff (lane G). The loop reads the selected grade and grading identity from
# a file Chapter 13 writes for this invocation only, never from stdout (Beta R3 Q2).
C13_SCRIPT = "chapter_13_orchestrator.py"
C13_FLAG_RESULT = "--result-json"
C13_FLAG_RESULT_ID = "--loop-cycle-id"
C13_FLAG_REQUESTS = "--approval-requests"
C13_FLAG_AUDIT_PATH = "--audit-request-path"
C13_FLAG_RETRY = "--loop-cycle-retry"
C13_FLAG_WRITE_BACK = "--sealed-write-back"
C13_RESULT_SCHEMA = "tfm.c13.once_result.v1"   # lane G draft, 2026-11-30
C13_AUDIT_STATUS = "audit_only"

C13_ALLOWED_OUTCOMES = ("no_counted_grade", "no_action_needed", "pending_approval", "escalated")
C13_REQUEST_OUTCOMES = ("pending_approval", "escalated")

# cycle.json states
COMPLETE = "COMPLETE"
COMPLETE_ABSTAINED = "COMPLETE_ABSTAINED"
COMPLETE_RECOVERED = "COMPLETE_RECOVERED"
COMPLETE_ABSTAINED_RECOVERED = "COMPLETE_ABSTAINED_RECOVERED"
STOPPED = "STOPPED"
ABANDONED_BEFORE_GRADE = "ABANDONED_BEFORE_GRADE"
APPROVAL_STALE = "APPROVAL_STALE"
# [M1 item 16] real mode only: the cycle is over without a whole seal (too late for the draw, or a
# seal cut short), and the next version goes on
COMPLETE_UNSEALED = "COMPLETE_UNSEALED"
HANDING_STATES = (COMPLETE, COMPLETE_ABSTAINED, COMPLETE_RECOVERED, COMPLETE_ABSTAINED_RECOVERED,
                  APPROVAL_STALE, COMPLETE_UNSEALED)
TERMINAL_STATES = HANDING_STATES + (STOPPED, ABANDONED_BEFORE_GRADE)

# approval.json states
A_RUNNING = "RUNNING"
A_APPROVED_COMPLETE = "APPROVED_COMPLETE"
A_REJECTED = "REJECTED"
A_FAILED = "APPROVAL_FAILED"
A_STALE = "APPROVAL_STALE"
A_INTERRUPTED = "INTERRUPTED"

# seal classes (plan §3.7c, R3 Finding 2)
SEALED = "SEALED"
SEALED_ABSTAINED = "SEALED_ABSTAINED"
UNSEALED = "UNSEALED"
PARTIAL_SEAL = "PARTIAL_SEAL"
FOREIGN_SEAL = "FOREIGN_SEAL"

LABEL_DEV = "DEVELOPMENT_DATA"
LABEL_DEMO = "DISPATCH_DEMONSTRATION"
LABEL_REAL = "REAL_STREAM"

# [M1 item 16] the switch of real mode: watcher_policies.json, block "loop_real_mode", "mode": "on"
POLICIES_NAME = "watcher_policies.json"
REAL_SWITCH = "loop_real_mode"
VERIFY_SCRIPT = os.path.join("scripts", "verify_dataset_publication.py")    # item 7's two checks
PREVIEW_SCRIPT = "chapter_13_diagnostics.py"
RELEASE_SCRIPT = os.path.join("scripts", "stage_release.py")                # item 6: status, release
CHILD_MARK = "TFM_LOOP_CHILD"                   # real mode, in every child's environment: which loop process started it
MARKS_NAME = "marks"                            # <workspace>/loop_runs: the file look's own marks
STEP6_ENDED = "ended_by_the_loop"               # the loop ended it: Step 6 at the draw time, a silent rebuild step at its limit
STANDING_NAME = "real_standing.json"            # <workspace>/loop_runs: since when a fault or a wait stands
REAL_STOPS = {                                  # what the release program refuses -> (code, what he reads)
    "REAL_LINEAGE": ("lineage_correction", "the staged version belongs to another lineage"),
    "REAL_LINEAGE_UNPROVEN": ("lineage_unproven", "the staged version does not follow from the released one"),
    "STAGE_REPORT_MISMATCH": ("STAGE_REPORT_MISMATCH",
                              "the stage report of the staged version is missing or changed; by hand: put the "
                              "report back that the candidate pointer names in its notes, with the same sha256"),
}


class LoopRefusal(Exception):
    """Refused before anything changed (exit 2)."""

    def __init__(self, code, detail=""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


class Waiting(Exception):
    """[M1 item 16] Real mode: nothing more to do now ("halt", or what is waited for). The open cycle
    stays as it is, and the next look goes on with it."""


# --------------------------------------------------------------------------- I/O ----
def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_obj(obj):
    return sha256_bytes(canonical(obj).encode("ascii"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fsync_dir(path):
    """fsync a directory; a failure is raised, never swallowed (pool_contract._fsync_dir swallows)."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json_atomic(path, obj):
    """temp in the same directory, write, flush, fsync, os.replace, directory fsync."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    data = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    fsync_dir(p.parent)
    return sha256_bytes(data)


def write_bytes_atomic(path, data):
    p = Path(path)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    fsync_dir(p.parent)


def append_jsonl(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "ab") as f:
        f.write((canonical(obj) + "\n").encode("ascii"))
        f.flush()
        os.fsync(f.fileno())
    if new:
        fsync_dir(p.parent)


def read_json(path):
    """(obj, None) | (None, 'missing') | (None, 'malformed: ...')."""
    p = Path(path)
    if not p.is_file():
        return None, "missing"
    try:
        return json.loads(p.read_bytes().decode("utf-8")), None
    except (ValueError, UnicodeDecodeError, OSError) as e:
        return None, f"malformed: {type(e).__name__}: {e}"


def read_jsonl(path):
    p = Path(path)
    if not p.is_file():
        return []
    out = []
    for line in p.read_bytes().split(b"\n"):
        if not line.strip():
            continue
        try:
            o = json.loads(line.decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            continue                     # a torn journal line is not a record
        if isinstance(o, dict):
            out.append(o)
    return out


def fold_wal(db):
    """[B236] The bytes of a -wal beside a database go into it (wal_checkpoint TRUNCATE). Bytes still there: OSError."""
    import sqlite3
    wal = Path(f"{db}-wal")
    if wal.is_file() and wal.stat().st_size and Path(db).is_file():
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    if wal.is_file() and wal.stat().st_size:
        raise OSError(f"{wal} still holds rows that are not in {Path(db).name} after a checkpoint: another program "
                      "has the database open; close it before the next regime request")


def _real(p):
    return os.path.realpath(os.path.abspath(str(p)))


def _inside(child, parent):
    c, r = _real(child), _real(parent)
    return c == r or c.startswith(r.rstrip(os.sep) + os.sep)


# --------------------------------------------------------------------------- workspace ----
class Workspace:
    """The loop workspace (plan §3.11): an isolated clone holding loop_workspace.json. Every path
    the loop owns is derived from its root, never from a command-line directory (R3 Q1)."""

    def __init__(self, root, marker):
        self.root = _real(root)
        self.marker = marker
        self.runs_dir = os.path.join(self.root, RUNS_NAME)
        self.claim_path = os.path.join(self.root, CLAIM_NAME)
        st = marker.get("stream") or {}
        self.stream_id = st.get("stream_id")
        self.watch_pointer = _real(st["watch_pointer"]) if st.get("watch_pointer") else None
        self.ledger_dir = _real(st["ledger_dir"]) if st.get("ledger_dir") else None
        # [item 17] what note_version learned; stays empty on a replay workspace
        self.released_names = set()
        self.withheld_digests = set()
        self.withheld_beside = {}       # withheld digest -> (name, sha256) it stood beside, each pair
        # [M1 item 16] item 6's binding of the real stream; None on a replay workspace
        self.real = None

    @property
    def ledger(self):
        return os.path.join(self.ledger_dir, LEDGER_NAME)

    @property
    def receipts(self):
        import pool_contract as PC
        return str(PC.receipts_path(self.ledger))

    @property
    def grades(self):
        return os.path.join(self.ledger_dir, GRADES_NAME)

    @property
    def known_log(self):
        return os.path.join(self.ledger_dir, KNOWN_NAME)

    @property
    def checkpoint_path(self):
        return os.path.join(self.runs_dir, CHECKPOINT_NAME)


def load_workspace(cwd=None):
    """Refuse unless cwd is a loop workspace whose marker names this very directory."""
    root = _real(cwd or os.getcwd())
    marker, err = read_json(os.path.join(root, MARKER_NAME))
    if marker is None:
        raise LoopRefusal("NOT_A_LOOP_WORKSPACE",
                          f"{os.path.join(root, MARKER_NAME)} is {err}; a workspace is made by "
                          "scripts/make_loop_workspace.py, never by --loop")
    if not isinstance(marker, dict) or marker.get("schema") != SCHEMA_WORKSPACE:
        raise LoopRefusal("NOT_A_LOOP_WORKSPACE", f"marker schema is not {SCHEMA_WORKSPACE}")
    real = real_binding(root, marker)
    if marker.get("mode") != "replay" and real is None:
        raise LoopRefusal("WORKSPACE_MODE", f"mode {marker.get('mode')!r}; " + (
            real_fault(root) if real_switch_on(root, marker) else "v1 runs replay only"))
    if not marker.get("workspace") or _real(marker["workspace"]) != root:
        raise LoopRefusal("WORKSPACE_PATH_MISMATCH",
                          f"marker names {marker.get('workspace')!r}, cwd is {root}")
    st = marker.get("stream")
    if not isinstance(st, dict) or not all(st.get(k) for k in ("stream_id", "watch_pointer",
                                                                 "ledger_dir")):
        raise LoopRefusal("WORKSPACE_STREAM_UNDECLARED",
                          "marker 'stream' must name stream_id, watch_pointer and ledger_dir")
    require_execution_set(marker)
    ws = Workspace(root, marker)
    ws.real = real
    return ws


# --------------------------------------------------------------------------- real stream ----
# [M1 item 16, part 1] Real mode is on only when all three hold: the switch, configs/real_stream.json
# as item 6 reads it, and a marker that scripts/make_loop_workspace.py create --real wrote. A replay
# marker asks none of this, and nothing below is imported for it.
def real_binding(root, marker):
    """Item 6's binding (scripts/stage_release.py load_real_binding) when real mode is on, else None."""
    if not real_switch_on(root, marker):
        return None
    from scripts.make_loop_workspace import stage_release
    SR = stage_release()
    try:
        return SR.load_real_binding(root)
    except SR.Refused:
        return None


def real_switch_on(root, marker):
    if marker.get("mode") != "real":
        return False
    from chapter_13_triggers import read_trigger_policy
    block = read_trigger_policy(os.path.join(root, POLICIES_NAME)).get(REAL_SWITCH)
    return isinstance(block, dict) and block.get("mode") == "on"


def real_fault(root):
    """The switch is on and item 6's loader refused: what is wrong, in one sentence. Only words and
    fixed names, never the text of a file."""
    from scripts.make_loop_workspace import stage_release
    from utils import gate_reservation
    SR = stage_release()
    path = os.path.join(root, SR.REAL_CONFIG_REL)
    said = f"the switch {REAL_SWITCH} is on, but "
    if not os.path.lexists(path):
        return said + f"{SR.REAL_CONFIG_REL} is not there"
    doc, _ = read_json(path)
    if not isinstance(doc, dict):
        return said + f"{SR.REAL_CONFIG_REL} cannot be read"
    home, delay = doc.get("root"), doc.get("delay_config")
    if isinstance(home, str) and os.path.isabs(home):
        if not os.path.lexists(home):
            return said + "the stream's root folder is not there"
        if os.path.realpath(home) != home:
            return said + "the stream's root folder is reached through a link"
        if not os.path.isdir(home):
            return said + "the stream's root is no folder"
    if isinstance(delay, str) and not os.path.isfile(os.path.join(root, delay)):
        return said + "the delay file it names is not there"
    try:
        gate_reservation.load_reservation(os.path.join(root, gate_reservation.DEFAULT_CONFIG_REL))
    except Exception:  # noqa: BLE001 - its text could quote the file
        return said + f"the reservation in {gate_reservation.DEFAULT_CONFIG_REL} is missing or cannot be read"
    return said + f"a field of {SR.REAL_CONFIG_REL} is missing or wrong"


def require_real_binding(ws):
    """The marker against the config of this start: the config's sha256 and the root's real path, then
    every stream path. Device and inode are not compared (a restart or a restore changes them)."""
    from scripts.make_loop_workspace import real_marker
    now = real_marker(ws.real)
    pinned = ws.marker.get("real")
    if not isinstance(pinned, dict) or any(pinned.get(k) != now["real"][k]
                                           for k in ("root", "config_sha256")):
        raise LoopRefusal("REAL_BINDING_CHANGED",
                          "configs/real_stream.json or the stream's root is not the one this workspace "
                          "was set up with; set up a new one with make_loop_workspace.py create --real")
    if ws.marker["stream"] != now["stream"]:
        raise LoopRefusal("STREAM_CROSSED", "the marker's stream is not the one of configs/real_stream.json")
    require_plain_files(ws)


def require_plain_files(ws):
    """The three files that say what is released are plain files of the root, by item 6's own rule
    (_isolated_file); the readers of utils/dataset_release.py would follow a link. A file that is
    not there passes."""
    from scripts.make_loop_workspace import stage_release
    SR = stage_release()
    p = SR.stream_paths(ws.real.root)
    for path in (p["current"], p["candidate"], p["release"]):
        try:
            SR._isolated_file(path)
        except (SR.Refused, OSError, RuntimeError):
            text = f"{path.name} is a link, has a second name or is no plain file; it was not read"
            write_notice(ws, "LOOP_STREAM_FILE_NOT_PLAIN", text, file=path.name,
                         since=standing_since(ws, f"not_plain:{path.name}"))
            raise LoopRefusal("STREAM_FILE_NOT_PLAIN", text) from None
        standing_over(ws, f"not_plain:{path.name}")


def require_set_up(ws):
    """The ledger, the receipts file and the floor log each begin with the set-up header line (row B176). A
    file that does not open, or that is gone after the loop has known it, is the file look's (_need_files)."""
    import pool_contract as PC
    for path in (ws.ledger, ws.receipts, ws.known_log):
        name = os.path.basename(path)
        try:
            with open(path, "rb") as f:
                line = f.readline(PC.SETUP_HEADER_LEN + 1)
        except FileNotFoundError:
            if os.path.exists(os.path.join(ws.runs_dir, MARKS_NAME, name + ".mark.json")):
                continue
            line = b""
        except OSError:
            continue
        if line.endswith(b"\n") and PC.is_setup_header(line[:-1]):
            standing_over(ws, f"not_set_up:{name}")
            continue
        text = f"{name} does not begin with the set-up header line, so " + (
            "it is damaged, for the loop has worked on this stream before; repair the file and do not run the set-up command"
            if any(os.path.exists(x) for x in (os.path.join(ws.runs_dir, MARKS_NAME, name + ".mark.json"),
                                               os.path.join(ws.ledger_dir, BINDING_NAME)))
            else "it is not set up; the set-up command of row B176 writes it, once, before the first stage")
        write_notice(ws, "LOOP_REAL_REFUSED", f"The loop does not go on: {text}.", fault="STREAM_FILES_NOT_SET_UP",
                     file=name, since=standing_since(ws, f"not_set_up:{name}"))
        raise LoopRefusal("STREAM_FILES_NOT_SET_UP", text)


def standing_since(ws, what, about=None):
    """Since when this fault or wait stands (about the same thing). With it in a notice, one event has
    one notice, and the same fault after a repair is a new event."""
    import pool_contract as PC
    path = os.path.join(ws.runs_dir, STANDING_NAME)
    doc, _ = read_json(path)
    doc = doc if isinstance(doc, dict) else {}
    one = doc.get(what)
    if not (isinstance(one, dict) and one.get("about") == about and PC.parse_utc(one.get("since"))):
        doc[what] = one = {"about": about, "since": PC.utc_now_z()}
        os.makedirs(ws.runs_dir, exist_ok=True)
        write_json_atomic(path, doc)
    return one["since"]


def standing_about(ws, what):
    """What this standing fault is about, or "" when none stands."""
    doc, _ = read_json(os.path.join(ws.runs_dir, STANDING_NAME))
    one = doc.get(what) if isinstance(doc, dict) else None
    return one.get("about") if isinstance(one, dict) else ""


def standing_over(ws, what):
    path = os.path.join(ws.runs_dir, STANDING_NAME)
    doc, _ = read_json(path)
    if isinstance(doc, dict) and doc.pop(what, None) is not None:
        write_json_atomic(path, doc)


def require_released(ws, sha256):
    """Real mode: this process opens no version that is not released; unknown is not released."""
    if not version_released(ws, sha256):
        raise LoopRefusal("VERSION_NOT_RELEASED", "the loop opens a version after its release only")


def write_notice(ws, code, message, **facts):
    """One line in the stream's owner notices, through the writer the release uses
    (pool_contract.append_owner_notice; the same facts give no second line). The line keeps real
    names (item 16, L2). Returns its notice_key, or None when it could not be written."""
    import pool_contract as PC
    from scripts.make_loop_workspace import stage_release
    SR = stage_release()
    core = dict(facts, code=code)
    path = SR.stream_paths(ws.real.root)["notices"]
    notice = dict(core, schema=PC.SCHEMA_OWNER_NOTICE, notice_key=sha256_obj(core),
                  noted_at_utc=PC.utc_now_z(), written_by="watcher", message=message)
    try:
        for f in (path, Path(PC.lock_path(path))):
            SR._isolated_file(f)
        ws.notice_is_new = PC.append_owner_notice(path, notice)
    except (SR.Refused, OSError, RuntimeError):
        return None
    return notice["notice_key"]


def shown_notice(ws, key, released):
    """The written notice as it may be shown: a version that is not released goes by its label."""
    from utils import owner_notice as ON
    path = os.path.join(ws.ledger_dir, ON.OWNER_NOTICES_NAME)
    try:
        for n in ON.read_owner_notices(Path(path)):
            if n.get("notice_key") == key:
                return canonical(ON.notice_for_output(n, released=released, practice=False))
    except (ON.NoticeValidationError, ON.NoticeWriteError):
        pass
    return "written, and it cannot be shown"


def real_of(ws):
    """The real stream's binding, or None (replay, or an object that knows no real mode)."""
    return getattr(ws, "real", None)


def stream_home(ws):
    """The folder that must hold every stream file: the real root, or the workspace itself."""
    return ws.root if real_of(ws) is None else str(ws.real.root)


def stream_label(ws):
    return LABEL_DEV if real_of(ws) is None else LABEL_REAL


def require_manual_route(ws):
    """--approve-loop and --reject-loop in real mode are the person's route: they follow Chapter 13's
    approver switch (trigger_approver, item 25). The stop is not asked here and always remains."""
    if ws.real is None:
        return
    from chapter_13_triggers import read_trigger_policy, select_trigger_approver
    if select_trigger_approver(read_trigger_policy(os.path.join(ws.root, POLICIES_NAME))) != "person":
        raise LoopRefusal("MANUAL_ROUTE_CLOSED", "trigger_approver says WATCHER approves; "
                                                 "--approve-loop and --reject-loop are the person's")


def require_execution_set(marker):
    """Beta R3 Q4 (offline fleet), attack s26c N4: the loop never relies on the marker HAVING the
    explicit execution set. A marker without a non-empty execution_set_nodes (a comma list string,
    as scripts/make_loop_workspace.py writes it, or a list of names) is refused, so WATCHER is never
    left to resolve the full fleet. Called by load_workspace and again by LoopRunner.start (run,
    approve, reject), before the first child."""
    esn = (marker or {}).get("execution_set_nodes") if isinstance(marker, dict) else None
    ok = (isinstance(esn, str) and any(x.strip() for x in esn.split(","))) or \
        (isinstance(esn, list) and bool(esn) and all(isinstance(x, str) and x.strip() for x in esn))
    if not ok:
        raise LoopRefusal("WORKSPACE_EXECUTION_SET_UNDECLARED",
                          f"marker key 'execution_set_nodes' is missing or empty ({esn!r}); the "
                          "loop needs the workspace's explicit local-only execution set (Beta R3 Q4). "
                          "Make the workspace with scripts/make_loop_workspace.py create")
    return esn


def require_step5_diagnostics_declared(ws):
    """Attack s26c N5: WATCHER drops a param the step's manifest does not declare
    (agents/watcher_agent.py run_step), so the loop's diagnostics_level reaches Step 5 only when
    <workspace>/agent_manifests/reinforcement.json declares it in default_params. Refused otherwise."""
    p = os.path.join(ws.root, STEP5_MANIFEST)
    man, err = read_json(p)
    dp = man.get("default_params") if isinstance(man, dict) else None
    if not isinstance(dp, dict) or "diagnostics_level" not in dp:
        raise LoopRefusal("STEP5_DIAGNOSTICS_UNDECLARED",
                          f"{p}: default_params does not declare 'diagnostics_level' "
                          f"({err or 'key absent'}); WATCHER would drop the loop's "
                          f"--diagnostics-level {LOOP_DIAGNOSTICS_LEVEL}. Apply "
                          "docs/drafts/item6_v1/manifest_fragments/reinforcement.default_params.json "
                          "(owner hand step) or make the workspace with --manifest-fragments")
    return dp["diagnostics_level"]


STEP1_MANIFEST = os.path.join("agent_manifests", "window_optimizer.json")


def require_step1_execution_set_declared(ws):
    """Attack s26e N-a: WATCHER keeps the loop's execution_set_nodes for the execution-set freeze
    only when the Step 1 manifest declares it (agents/watcher_agent.py _ensure_execution_set, the
    "if key in declared" filter); without it WATCHER resolves the full fleet. The marker check
    (require_execution_set) is not enough, so <workspace>/agent_manifests/window_optimizer.json
    must declare the key in default_params. scripts/make_loop_workspace.py create adds it (null)."""
    p = os.path.join(ws.root, STEP1_MANIFEST)
    man, err = read_json(p)
    dp = man.get("default_params") if isinstance(man, dict) else None
    if not isinstance(dp, dict) or "execution_set_nodes" not in dp:
        raise LoopRefusal("STEP1_EXECUTION_SET_UNDECLARED",
                          f"{p}: default_params does not declare 'execution_set_nodes' "
                          f"({err or 'key absent'}); WATCHER would drop the workspace's local-only "
                          "execution set and resolve the full fleet (Beta R3 Q4). Make the "
                          "workspace with scripts/make_loop_workspace.py create")
    return True


def step5_argv_problem(argv):
    """Attack s26e N-c (i): the built Step 5 command must carry --diagnostics-level <loop level>.
    WATCHER re-reads the manifest at each run_step, so a manifest edited after start drops it."""
    a = [str(x) for x in (argv or [])]
    for i, x in enumerate(a):
        if x == "--diagnostics-level" and i + 1 < len(a) and a[i + 1] == LOOP_DIAGNOSTICS_LEVEL:
            return None
        if x == f"--diagnostics-level={LOOP_DIAGNOSTICS_LEVEL}":
            return None
    return f"Step 5 argv lacks --diagnostics-level {LOOP_DIAGNOSTICS_LEVEL}"


PRACTICE_SCHEMA = "tfm.practice_loop.v1"
PRACTICE_GRADE_RECOVERY = (
    "Start a new practice workspace with made-up draws and leave the old workspace as it is. "
    "Command: python3 scripts/practice/run_practice_loop.py setup, with new folders for --workspace "
    "and --private and the other options as in the first setup."
)
PRACTICE_RECOVERY_REASONS = ("grade_without_decision", "step_failed", "interrupted", "partial_seal",
                             "readback_mismatch")


def practice_stop_path(root):
    return str(Path(root) / "STOP")


def require_practice_running(root):
    from agents.safety.kill_switch import probe_halt

    for path in (practice_stop_path(root), None):
        status = probe_halt(path)
        if status.blocked:
            raise LoopRefusal("PRACTICE_STOP", status.message)


def configure_practice_watcher(config, root):
    config.use_llm = False
    config.halt_file = practice_stop_path(root)
    return config


def practice_aligned(marker):
    """True when this practice was set up with sequence_alignment (utils/sequence_alignment.py)."""
    practice = (marker or {}).get("practice")
    return isinstance(practice, dict) and practice.get("sequence_alignment") == "practice"


def practice_sessions(marker, rows):
    """The sessions the next draw can have: both, but with sequence_alignment the one session of the stream."""
    import pool_contract as PC
    return {r["session"] for r in rows} if practice_aligned(marker) else PC.SESSIONS


def is_practice_workspace(root, evidence):
    """True when root is a synthetic practice workspace and the graded draws are its made-up stream's."""
    try:
        ws = load_workspace(root)
        stream = Path(ws.root) / "data" / "practice" / ws.stream_id
        return (ws.marker["mode"] == "replay" and ws.marker["practice"]["schema"] == PRACTICE_SCHEMA
                and Path(ws.watch_pointer).parent == stream == Path(evidence["dataset_pointer"]).parent)
    except (LoopRefusal, OSError, ValueError, KeyError, TypeError):
        return False


def _alignment_root(root):
    """This folder, or the practice workspace that a retrain's clone of it was made from (agents/retrain_check.py
    _clone_path; the clone's marker names its source)."""
    root = Path(root).resolve()
    marker = read_json(root / MARKER_NAME)[0]
    source = Path(str(marker.get("source"))) if isinstance(marker, dict) and marker.get("source") else root
    if root.parent == source.parent and root.name.startswith(f"{source.name}_retrain_"):
        return source
    return root


def aligned_workspace(root):
    """The practice workspace that was set up with sequence_alignment: this folder, or the one that a retrain's
    clone was made from. None for every other folder, so for every real one."""
    root = _alignment_root(root)
    try:
        ws = load_workspace(root)
    except LoopRefusal:
        return None
    if practice_aligned(ws.marker) and is_practice_workspace(root, {"dataset_pointer": ws.watch_pointer}):
        return ws
    return None


def practice_pregrade(ctx, ws):
    """Return the checked grade already written against this released practice version."""
    import pool_contract as PC
    exp = ctx["expected_seal"]
    if not ctx.get("practice_request") or exp["kind"] == "none":
        return None
    ds, target = ctx["dataset"], ctx["graded_draw"]
    if ws.marker.get("practice", {}).get("schema") != PRACTICE_SCHEMA:
        return None
    grades = PC.key_grade_lines(PC._read_grades(ws.grades), target["date"], target["session"],
                                ctx["primary_arm"], ds["version_id"], ds["sha256"])
    grade = PC.governing_grade(grades)
    if not grade or grade.get("state") not in ("GRADED_HIT", "GRADED_MISS", "ABSTAINED"):
        return None
    if any(grade.get(k) != exp[k] for k in ("ledger_line", "line_sha256", "record_sha256")):
        return None
    match = (exp["ledger_line"], exp["line_sha256"])
    if (match not in PC.read_receipts(ws.receipts)
            or not any((n, digest) == match and err is None
                       for n, digest, _, err in PC.read_ledger(ws.ledger))):
        return None
    from scripts.stage_release import _release_lines

    for release in _release_lines(Path(ws.ledger_dir) / "release_record.jsonl"):
        if (release.get("phase") == "released" and release.get("stream_id") == ws.stream_id
                and release.get("sha256") == ds["sha256"] and release.get("version_id") == ds["version_id"]
                and release.get("dataset_lineage_id") == ds["lineage_id"]
                and release.get("predecessor_sha256") == ds["predecessor_sha256"]
                and release.get("candidate_pointer_sha256") == ctx["watched_pointer"]["sha256"]
                and release.get("primary_arm") == ctx["primary_arm"] and release.get("keys") == [target]
                and {"grade_key": grade["grade_key"], "state": grade["state"],
                     "arm_id": ctx["primary_arm"]} in release.get("grade_refs", [])):
            return grade
    return None


def decision_unbound(ctx, dec, marker, *, allow_full=False):
    """Attack s26e R1, N-b, N-c (ii): the one check that a saved decision may become steps. Used by
    _advance (resume 'run', run6_after_reject), write_pending, and _pending_unbound (reconcile with
    a pending.json, approve, reject). Returns {} when bound, else {check: detail}; the key
    'step_rule' is set only by the step-list rule (not 'steps': _pending_unbound uses that one).
      - decision.json hashes to its decision_sha256; context.json to its context_sha256; the
        decision names this context and cycle;
      - the list passes validate_steps; a decision that needs no approval runs [6] only (decide
        makes a longer list only from a fixture request, and that always needs approval);
      - the context's params carry the marker's execution set and the loop's diagnostics level
        (a re-hashed forged context.json cannot drop either)."""
    if not isinstance(ctx, dict):
        return {"context": "unreadable"}
    if not isinstance(dec, dict):
        return {"decision": "unreadable"}
    bad = {}
    if sha256_obj({k: v for k, v in dec.items() if k != "decision_sha256"}) \
            != dec.get("decision_sha256"):
        bad["decision_sha256_recomputed"] = "decision.json does not hash to its digest"
    if ctx.get("context_sha256") != _ctx_digest(ctx):
        bad["context_sha256_recomputed"] = "context.json does not hash to its digest"
    if dec.get("context_sha256") != ctx.get("context_sha256"):
        bad["decision_context_sha256"] = (dec.get("context_sha256"), ctx.get("context_sha256"))
    if dec.get("cycle_id") != ctx.get("cycle_id"):
        bad["decision_cycle_id"] = (dec.get("cycle_id"), ctx.get("cycle_id"))
    steps = dec.get("steps")
    try:
        validate_steps(steps if isinstance(steps, list) else [], allow_full=allow_full)
        if dec.get("needs_approval") is not True and steps != [6] and \
                not gate_rebuild_bound(ctx, dec):
            bad["step_rule"] = {"steps": steps, "needs_approval": dec.get("needs_approval"),
                            "detail": "a decision without approval runs [6] only"}
    except LoopRefusal as e:
        bad["step_rule"] = {"steps": steps, "detail": e.detail}
    params = ctx.get("params") if isinstance(ctx.get("params"), dict) else {}
    want_esn = (marker or {}).get("execution_set_nodes") if isinstance(marker, dict) else None
    if not want_esn or params.get("execution_set_nodes") != want_esn:
        bad["params_execution_set_nodes"] = (params.get("execution_set_nodes"), want_esn)
    if params.get("diagnostics_level") != LOOP_DIAGNOSTICS_LEVEL:
        bad["params_diagnostics_level"] = (params.get("diagnostics_level"), LOOP_DIAGNOSTICS_LEVEL)
    return bad


STEP_HOOK_REFUSALS = ("STEP5_DIAGNOSTICS_UNDECLARED", "STEP5_DIAGNOSTICS_ARGV",
                      "N1_LOCK_TIMEOUT", "REBUILD_FAILED", "STOP_PRESENT")

# [ITEM7 U3] the gate-applied rebuild route (plan v3 B.10, brief 3.3): a non-approval list (3, 5, 6)
# that validate_steps already admits, only for a cycle whose context names the gate decision.
GATE_REBUILD_STEPS = [3, 5, 6]
GATE_ORIGIN = "gate_rebuild"


def gate_rebuild_bound(ctx, dec):
    """True only for the gate rebuild list of this very context's gate decision."""
    g = ctx.get("gate") if isinstance(ctx, dict) else None
    return (isinstance(g, dict) and g.get("rebuild") is True and bool(g.get("decision_id"))
            and dec.get("origin") == GATE_ORIGIN and dec.get("steps") == GATE_REBUILD_STEPS
            and dec.get("request_id") == g.get("decision_id"))


def unbound_code(bad):
    """STEPS_NOT_ALLOWED_V1 when the step-list rule is the only failure, else BINDING_MISMATCH."""
    return "STEPS_NOT_ALLOWED_V1" if set(bad) == {"step_rule"} else "BINDING_MISMATCH"


class WorkspaceClaim:
    """One exclusive claim per workspace (plan §3.7a, R3 Q1): a non-blocking flock on the fixed
    file <workspace>/.loop_workspace.claim, held for the life of the process. The fd is opened
    O_CLOEXEC and children are started with close_fds, so no child holds it."""

    def __init__(self, ws):
        self.ws = ws
        self.fd = None

    def acquire(self, role):
        fd = os.open(self.ws.claim_path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            try:
                holder = os.pread(fd, 4096, 0).decode("ascii", "replace").strip()
            except OSError:
                holder = "?"
            os.close(fd)
            raise LoopRefusal("WORKSPACE_BUSY", f"the workspace claim is held: {holder or '?'}")
        os.ftruncate(fd, 0)
        os.pwrite(fd, canonical({"pid": os.getpid(), "role": role,
                                 "start": proc_start_time(os.getpid()),
                                 "since": utc_now()}).encode("ascii"), 0)
        self.fd = fd
        return self

    def release(self):
        if self.fd is not None:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)
                self.fd = None


def check_runs_dir(ws, runs_dir_arg):
    """--loop-runs-dir is accepted only when it is the workspace's own loop_runs (R3 Q1): a second
    runs directory in one workspace would be a second set of records over one ledger."""
    if runs_dir_arg is not None and _real(runs_dir_arg) != ws.runs_dir:
        raise LoopRefusal("RUNS_DIR_NOT_CANONICAL",
                          f"--loop-runs-dir {runs_dir_arg!r} is not {ws.runs_dir}")


# --------------------------------------------------------------------------- stream ----
def bind_stream(ws, watch_pointer_arg=None, ledger_dir_arg=None):
    """Bind the dataset pointer (and so its resolved version), known log, seal ledger and receipts,
    and grade output to the declared stream, before any file changes (R3 Finding 1; K125 Q3).
    Refused: a pointer or ledger dir that is not the marker's (partly crossed), both from another
    stream (fully crossed), anything outside the workspace, a ledger dir bound to another stream,
    or a ledger with records and no binding. Returns the binding to write on success.
    [M1 item 16] On a real workspace the marker must first match the real stream of this start, and
    the files must lie inside the real root instead of the workspace."""
    if real_of(ws) is not None:
        require_real_binding(ws)
    crossed = []
    if watch_pointer_arg is not None and _real(watch_pointer_arg) != ws.watch_pointer:
        crossed.append(f"--loop-watch-pointer {watch_pointer_arg!r} != declared {ws.watch_pointer}")
    if ledger_dir_arg is not None and _real(ledger_dir_arg) != ws.ledger_dir:
        crossed.append(f"--loop-ledger-dir {ledger_dir_arg!r} != declared {ws.ledger_dir}")
    if crossed:
        raise LoopRefusal("STREAM_CROSSED", "; ".join(crossed))
    for name, p in (("watch pointer", ws.watch_pointer), ("publication dir",
                                                         os.path.dirname(ws.watch_pointer)),
                    ("ledger dir", ws.ledger_dir)):
        if not _inside(p, stream_home(ws)):
            raise LoopRefusal("STREAM_OUTSIDE_WORKSPACE", f"{name} {p} is not inside {stream_home(ws)}")
    if real_of(ws) is not None:
        require_set_up(ws)
    want = {"schema": SCHEMA_BINDING, "stream_id": ws.stream_id, "workspace": ws.root,
            "watch_pointer": ws.watch_pointer, "ledger_dir": ws.ledger_dir,
            "sealed_ledger": ws.ledger, "receipts": ws.receipts, "pool_grades": ws.grades,
            "outcome_known_log": ws.known_log}
    bpath = os.path.join(ws.ledger_dir, BINDING_NAME)
    have, err = read_json(bpath)
    if have is not None:
        diff = sorted(k for k in want if have.get(k) != want[k])
        if diff:
            raise LoopRefusal("STREAM_CROSSED",
                              f"{bpath} binds this ledger dir to another stream (fields {diff})")
        return want, False
    if err != "missing":
        raise LoopRefusal("STREAM_BINDING_UNREADABLE", f"{bpath}: {err}")
    import pool_contract as PC
    # B183 ruling (b), owner 2026-12-19 8:54 PM: a header-only sealed ledger is the empty state;
    # owner 2026-12-20 7:55 AM (A1): the same for a header-only receipts file (same predicate)
    used = [p for p in (ws.ledger, ws.receipts, ws.grades, ws.known_log)
            if os.path.isfile(p) and os.path.getsize(p) > 0
            and not (p in (ws.ledger, ws.receipts) and PC.ledger_is_header_only(p))]
    # the known log is written by intake for this stream before the first grade; it may exist
    if [p for p in used if p != ws.known_log]:
        raise LoopRefusal("STREAM_UNBOUND_LEDGER",
                          f"{used} hold records but {bpath} is absent: not this stream's ledger")
    return want, True


# --------------------------------------------------------------------------- messages ----
# [M1 item 17, row B140; owner 2026-12-11 9:17 AM and 9:52 AM; REV9 5.8.1] Outside replay no message
# of this file shows the version id, file name, path or digest of a version that is not released, or
# whose release state cannot be read: it shows the label staged-<time stamp>Z. The records in the
# cycle folder keep the real values (REV9 5.8.1 rule 4). A replay workspace keeps every message as
# it is and asks nothing about release (rule 6).
NAME_WITHHELD = "VERSION_NAME_WITHHELD"
_VERSION_IN_TEXT = re.compile(r"(daily3-[0-9]{8}T[0-9]{12}Z)-[0-9a-f]*(\.json)?", re.ASCII | re.I)
# a whole version name standing by itself: only blanks, quotes and the marks of a path, an option or
# a list may touch it
_WHOLE_NAME = re.compile(r"""(?<![^\s'"/=(\[])(daily3-[0-9]{8}T[0-9]{12}Z-[0-9a-f]{12})(?:\.json)?"""
                         r"""(?![^\s'",:;)\]])""", re.ASCII)
# 5 is the shortest part of a digest that is looked for: runs of 4 are ordinary here (the year of a
# draw key). A time stamp, alone or in a cycle id or label, is no digest and is stepped over.
DIGEST_PART = 5
_HEX_IN_TEXT = re.compile(r"((?:cyc_[0-9]{5}_)?[0-9]{8}T[0-9]{12}Z)|[0-9a-f]{%d,}" % DIGEST_PART,
                          re.ASCII | re.I)


def is_replay(ws):
    return ws.marker.get("mode") == "replay"


def version_released(ws, sha256):
    """True only when the publication folder's current pointer or release record says so. That folder
    is the one of the pointer the workspace marker declares (bind_stream: "publication dir")."""
    from utils.dataset_release import release_status
    if ws.real is not None:
        require_plain_files(ws)
    return release_status(sha256, root=os.path.dirname(ws.watch_pointer)).released is True


def note_version(ws, version_id, sha256, *more_digests):
    """Remember for shown_text whether this version may be named. True when it may."""
    if is_replay(ws):
        return True
    name = str(version_id)
    digests = {d for d in (sha256, *more_digests) if isinstance(d, str) and d}
    # a name counts as released only when it is a whole version name with its own digest: it ends in
    # the first 12 characters
    ok = (isinstance(sha256, str)
          and re.fullmatch("daily3-[0-9]{8}T[0-9]{12}Z-" + re.escape(sha256[:12]), name) is not None
          and version_released(ws, sha256))
    if ok:
        ws.released_names.add(name)
        ws.withheld_beside.pop(sha256, None)
        ws.withheld_digests.discard(sha256)
        # another digest here is only claimed to be this version's: one that was withheld beside
        # another pair of name and sha256 stays withheld until that pair is found released too. A
        # damaged pair never is: nothing noted tells whose digest stood in it
        for d in digests - {sha256}:
            beside = ws.withheld_beside.get(d, set())
            beside.discard((name, sha256))
            if not beside:
                ws.withheld_digests.discard(d)
    else:
        ws.released_names.discard(name)
        ws.withheld_digests |= digests
        for d in digests:
            ws.withheld_beside.setdefault(d, set()).add((name, str(sha256)))
    return ok


def note_block(ws, block, *more_digests):
    """note_version for a pointer manifest or a context's dataset block, whatever it holds."""
    if not is_replay(ws) and isinstance(block, dict):
        note_version(ws, block.get("version_id"), block.get("sha256"),
                     block.get("manifest_sha256"), *more_digests)


def shown_version(ws, name, sha256):
    """`name` (a version id or version file name) as a message may show it."""
    if is_replay(ws):
        return name
    from utils.staged_label import StagedLabelError, name_for_output
    try:
        return name_for_output(name, note_version(ws, str(name).removesuffix(".json"), sha256))
    except StagedLabelError:
        return NAME_WITHHELD


def shown_text(ws, text):
    """The last pass over every line this file prints. Outside replay a version name becomes its label
    unless it is the whole name of a version found released, standing by itself. A run of hex digits
    that shares DIGEST_PART digits in a row with a withheld digest becomes NAME_WITHHELD. Capitals
    count as small letters in both. Before there is a workspace (ws None: a damaged marker is refused with its
    own values in the text) no release can be asked about: every version name becomes its label and
    every run of 64 or more hex digits NAME_WITHHELD."""
    if ws is not None and is_replay(ws):
        return text
    released = ws.released_names if ws is not None else ()

    def name(m):
        whole = _WHOLE_NAME.match(m.string, m.start())
        if whole and whole.group(1) in released:
            return m.group(0)
        return "staged-" + m.group(1)[len("daily3-"):]

    withheld = [d.lower() for d in ws.withheld_digests] if ws is not None else []

    def digest(m):
        run = m.group(0).lower()
        if ws is None and len(run) >= 64:
            return NAME_WITHHELD
        parts = () if m.group(1) else {run[i:i + DIGEST_PART] for i in range(len(run) - DIGEST_PART + 1)}
        return NAME_WITHHELD if any(p in d for d in withheld for p in parts) else m.group(0)

    return _HEX_IN_TEXT.sub(digest, _VERSION_IN_TEXT.sub(name, str(text)))


def snapshot_changed_text(ws, fr, dataset):
    """The refusal of _freeze: the frozen version against the pinned dataset block. The block holds
    the version id, digests and path, so it is shown whole only when every version in it is
    released and no digest in it is still withheld; else both labels and the names of the fields
    that differ."""
    whole = f"{fr.version_id} != {dataset}"
    if is_replay(ws):
        return whole
    got, want = str(dataset.get("version_id")), dataset.get("sha256")
    frozen, pinned = shown_version(ws, fr.version_id, fr.sha256), shown_version(ws, got, want)
    pred = dataset.get("predecessor_sha256")
    if frozen == fr.version_id and pinned == got and \
            os.path.basename(str(dataset.get("path"))) in (got, f"{got}.json") and \
            (pred is None or version_released(ws, pred)) and \
            not any(d.lower() in whole.lower() for d in ws.withheld_digests):
        return whole
    differ = [k for k in ("version_id", "sha256") if getattr(fr, k) != dataset.get(k)]
    return f"{frozen} != {pinned} (differs: {', '.join(differ)})"


# --------------------------------------------------------------------------- children ----
def proc_start_time(pid):
    """/proc/<pid>/stat field 22 (start time in clock ticks), or None."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    try:
        return raw[raw.rindex(")") + 2:].split()[19]
    except (ValueError, IndexError):
        return None


def pid_alive(pid, start):
    st = proc_start_time(pid)
    return st is not None and (start is None or st == start)


class ChildJournal:
    """Durable intent and identity for every child the loop or the approval route starts (plan
    §3.7b; R3 Q1: the Chapter 13 grade child too). intent before Popen, started after, ended after
    wait. Each line is fsynced."""

    def __init__(self, path):
        self.path = str(path)

    def intent(self, kind, step, argv):
        key = f"{kind}:{step}:{time.time_ns()}:{os.getpid()}"
        append_jsonl(self.path, {"schema": SCHEMA_CHILD, "event": "intent", "key": key,
                                 **({"mark": os.environ[CHILD_MARK]} if CHILD_MARK in os.environ else {}),
                                 "kind": kind, "step": step, "argv": [str(a) for a in argv],
                                 "argv_sha256": sha256_obj([str(a) for a in argv]),
                                 "parent_pid": os.getpid(), "time_utc": utc_now()})
        return key

    def started(self, key, pid):
        append_jsonl(self.path, {"schema": SCHEMA_CHILD, "event": "started", "key": key,
                                 "pid": pid, "pgid": pid, "start": proc_start_time(pid),
                                 "time_utc": utc_now()})

    def ended(self, key, rc):
        append_jsonl(self.path, {"schema": SCHEMA_CHILD, "event": "ended", "key": key,
                                 "rc": rc, "time_utc": utc_now()})

    def launch_failed(self, key, err=""):
        append_jsonl(self.path, {"schema": SCHEMA_CHILD, "event": "launch_failed", "key": key,
                                 "error_type": err, "time_utc": utc_now()})


class StepHook:
    """What run_step(_loop=...) receives: the child journal hooks (wa _run_step_streaming) and the
    loop-scoped list keys (wa run_step encoder)."""
    list_keys = LOOP_LIST_KEYS
    ends_at = timer = None              # real mode: when the step is ended, on time.monotonic()'s clock
    ended_by_loop = False

    def __init__(self, journal, ws=None):
        self.journal = journal
        self.ws = ws
        self.refusal = None

    def intent(self, step, argv):
        # attack s26e N-c (i): immediately before Step 5's child starts (WATCHER calls this after it
        # built argv from the manifest it just re-read, before Popen), the declaration is re-checked
        # and the argv must carry the loop's level. A refusal raises here, so no child starts;
        # run_steps reads self.refusal (WATCHER turns the raise into a failed result).
        if step == 5 and self.ws is not None:
            try:
                require_step5_diagnostics_declared(self.ws)
                why = step5_argv_problem(argv)
                if why:
                    raise LoopRefusal("STEP5_DIAGNOSTICS_ARGV", why)
            except LoopRefusal as e:
                self.refusal = e
                raise
        return self.journal.intent("step", step, argv)

    def started(self, key, pid):
        self.journal.started(key, pid)
        self.ended_by_loop = False
        if self.ends_at is not None:        # WATCHER looks at its limit only when the step prints a line
            self.timer = threading.Timer(max(0, self.ends_at - time.monotonic()), self._end, (pid, proc_start_time(pid)))
            self.timer.daemon = True
            self.timer.start()

    def _end(self, pid, start):
        """The time is over and this very child still runs: it and its group are ended."""
        if start is not None and pid_alive(pid, start):
            self.ended_by_loop = True
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                self.ended_by_loop = False

    def ended(self, key, rc):
        if self.timer is not None:
            self.timer.cancel()
        self.journal.ended(key, rc)

    def launch_failed(self, key, err=""):
        self.journal.launch_failed(key, err)

    def refuse(self, code, detail=""):
        """[ITEM7 U3] WATCHER refused the launch before Popen (N1 gate intent row not durable)."""
        self.refusal = LoopRefusal(code, detail)


def _group_lives(pgid, mark):
    """The child is gone; does its group still work? A group number alone says nothing, for it is given out again.
    With a mark (real mode) a program in the group must carry it; one that hides counts when it is a step program.
    Without a mark: a leader there is now another program (the child's start time did not fit)."""
    try:
        os.killpg(pgid, 0)
    except OSError:
        return False
    if not mark:
        return proc_start_time(pgid) is None
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        cmd = b""
        try:
            stat = (d / "stat").read_text()
            if int(stat[stat.rindex(")") + 2:].split()[2]) != pgid:
                continue
            cmd = (d / "cmdline").read_bytes()
            if f"{CHILD_MARK}={mark}".encode() in (d / "environ").read_bytes().split(b"\0"):
                return True
        except PermissionError:
            if any(x.encode() in cmd for x in _CHILD_SCRIPTS + (RELEASE_SCRIPT,)):
                return True
        except (OSError, ValueError, IndexError):
            continue                # it ended while it was looked at
    return False


def child_states(journal_path):
    """{key: {kind, step, argv, state}} with state ended | launch_failed | alive | dead | unknown.
    alive: /proc/<pid> with the recorded start time, or a program of the child in the recorded process
    group (_group_lives). unknown: an intent with no started line (killed between the two)."""
    out = {}
    for o in read_jsonl(journal_path):
        if o.get("schema") != SCHEMA_CHILD or not o.get("key"):
            continue
        k = o["key"]
        e = out.setdefault(k, {"key": k, "state": "unknown"})
        ev = o.get("event")
        if ev == "intent":
            e.update(kind=o.get("kind"), step=o.get("step"), argv=o.get("argv"))
            if o.get("mark"):
                e["mark"] = str(o["mark"])
        elif ev == "started":
            e.update(pid=o.get("pid"), pgid=o.get("pgid"), start=o.get("start"))
            if e["state"] == "unknown":
                e["state"] = "started"
        elif ev == "ended":
            e.update(state="ended", rc=o.get("rc"))
        elif ev == "launch_failed":
            e["state"] = "launch_failed"
    for e in out.values():
        if e["state"] != "started":
            continue
        alive = pid_alive(e.get("pid"), e.get("start"))
        if not alive and isinstance(e.get("pgid"), int):
            alive = _group_lives(e["pgid"], e.get("mark"))
        e["state"] = "alive" if alive else "dead"
    return out


_CHILD_SCRIPTS = ("trse_step0.py", "window_optimizer.py", "run_scorer_meta_optimizer.sh",
                  "run_step3_full_scoring.sh", "adaptive_meta_optimizer.py",
                  "meta_prediction_optimizer_anti_overfit.py", "prediction_generator.py",
                  C13_SCRIPT)


CHILD_END_SECONDS = 30          # how long an ended child may take to go; one that stays is told, not waited for


def _ancestors():
    out, pid = set(), os.getpid()
    for _ in range(64):
        out.add(pid)
        try:
            raw = Path(f"/proc/{pid}/stat").read_text()
            pid = int(raw[raw.rindex(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            break
        if pid <= 1:
            break
    return out


def scan_workspace_processes(ws):
    """Backstop, not the proof (plan §3.7b): processes outside our own ancestry whose cwd is in the
    workspace and whose command line names a step or Chapter 13 script."""
    hits, mine = [], _ancestors()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) in mine:
            continue
        try:
            cwd = os.readlink(str(d / "cwd"))
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if _inside(cwd, ws.root) and any(os.path.basename(x.strip("'\";")) in _CHILD_SCRIPTS for x in cmd.split()):
            hits.append({"pid": int(d.name), "cmd": cmd[:200]})
    return hits


def marked_child_gone(ws, mark):
    """The loop died between a child's first journal line and its second. True only when no process on this
    machine carries that loop's mark: it never started, or it has ended. False: one does, or it cannot be told
    (a step program that does not show its environment, or a copy of the loop that is not its program yet)."""
    mine, want = _ancestors(), f"{CHILD_MARK}={mark}".encode()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) in mine:
            continue
        cmd = b""
        try:
            cmd = (d / "cmdline").read_bytes()
            if want in (d / "environ").read_bytes().split(b"\0") or (
                    b"--loop" in cmd.split(b"\0") and _inside(os.readlink(str(d / "cwd")), ws.root)):
                return False
        except PermissionError:
            if any(x.encode() in cmd for x in _CHILD_SCRIPTS + (RELEASE_SCRIPT,)):
                return False
        except OSError:
            continue                # it ended while it was looked at
    return True


def assert_no_live_children(ws, cycle_dir, *, scan=True):
    """Refuse (and change no record) while any recorded child is alive or unknown. scan: look for others too."""
    if cycle_dir is None:
        return
    states = child_states(os.path.join(cycle_dir, "children.jsonl"))
    alive = [e for e in states.values() if e["state"] == "alive"]
    unknown = [e for e in states.values() if e["state"] == "unknown"
               and not (e.get("mark") and marked_child_gone(ws, e["mark"]))]
    if alive or unknown:
        code = "CHILD_STILL_RUNNING" if alive else "CHILD_UNKNOWN"
        _refusal_line(cycle_dir, code, [{k: e.get(k) for k in ("key", "kind", "step", "pid",
                                                               "state")}
                                        for e in alive + unknown])
        raise LoopRefusal(code, f"{len(alive)} alive, {len(unknown)} unknown in "
                                f"{cycle_dir}/children.jsonl; nothing is killed, operator decides")
    stray = scan_workspace_processes(ws) if scan else None
    if stray:
        _refusal_line(cycle_dir, "CHILD_UNKNOWN", stray)
        # [item 17] a stray command line can name the cycle's version file
        if not is_replay(ws):
            try:
                ctx, _ = read_json(os.path.join(cycle_dir, "context.json"))
                note_block(ws, ctx.get("dataset") if isinstance(ctx, dict) else None)
            except Exception:  # noqa: BLE001 - e.g. RecursionError: the refusal below still comes
                pass
        raise LoopRefusal("CHILD_UNKNOWN", shown_text(
            ws, f"processes in the workspace not in the journal: {stray}"))


def _refusal_line(cycle_dir, code, detail):
    try:
        append_jsonl(os.path.join(cycle_dir, "refusals.jsonl"),
                     {"code": code, "detail": detail, "pid": os.getpid(), "time_utc": utc_now()})
    except OSError:
        pass


# --------------------------------------------------------------------------- seal_k ----
def effective_step6_pool_size(config_path):
    """The pool_size Step 6 checks --seal-k against: PredictionConfig.from_json(--config), else
    PredictionConfig() (prediction_generator.py main, the same try/except). WATCHER's manifest
    'pool_size' reaches Step 6 as --k (args_map 'k': 'pool_size'), not as --pool-size."""
    import prediction_generator as PG
    try:
        return int(PG.PredictionConfig.from_json(config_path).pool_size)
    except Exception:  # noqa: BLE001 — the same fallback Step 6 applies
        return int(PG.PredictionConfig().pool_size)


def validate_seal_k(seal_k, primary_k, pool_size):
    """Step 6's own rule (pg:1473-1478), applied before any call: ints, each once, in
    [1, pool_size]; and primary_k in seal_k. Returns the list; raises LoopRefusal."""
    if not isinstance(seal_k, (list, tuple)) or not seal_k:
        raise LoopRefusal("SEAL_K_INVALID", f"seal_k {seal_k!r} is not a non-empty list")
    for k in list(seal_k) + [primary_k]:
        if isinstance(k, bool) or not isinstance(k, int):
            raise LoopRefusal("SEAL_K_INVALID", f"{k!r} is not an int")
    if len(set(seal_k)) != len(seal_k):
        raise LoopRefusal("SEAL_K_INVALID", f"seal_k {list(seal_k)} repeats a k")
    bad = [k for k in seal_k if k < 1 or k > pool_size]
    if bad:
        raise LoopRefusal("SEAL_K_INVALID", f"seal_k {bad} outside [1, pool_size={pool_size}]")
    if primary_k not in seal_k:
        raise LoopRefusal("SEAL_K_INVALID", f"primary_k {primary_k} is not in seal_k {list(seal_k)}")
    return [int(k) for k in seal_k]


def argv_seal_k(argv):
    """The ints after --seal-k in a logged argv, up to the next flag; None if absent."""
    if "--seal-k" not in argv:
        return None
    out = []
    for tok in argv[argv.index("--seal-k") + 1:]:
        if tok.startswith("--"):
            break
        out.append(tok)
    return out


# --------------------------------------------------------------------------- seal class ----
def _ledger_stats(path):
    p = Path(path)
    if not p.is_file():
        return {"exists": False, "bytes": 0, "lines": 0, "ends_newline": True}
    raw = p.read_bytes()
    return {"exists": True, "bytes": len(raw), "lines": raw.count(b"\n"),
            "ends_newline": raw.endswith(b"\n") or not raw,
            "prefix_sha256": sha256_bytes(raw)}


def write_pre_seal_boundary(cycle_dir, ws):
    """Before Step 6 is dispatched: the ledger's size, line count and digest (R3 Finding 2). Bytes
    after it that are not this cycle's receipt-backed records are unexplained."""
    b = {"ledger": _ledger_stats(ws.ledger), "receipts": _ledger_stats(ws.receipts),
         "time_utc": utc_now()}
    if real_of(ws) is not None and not b["ledger"]["ends_newline"]:
        b["ledger"]["lines"] += 1       # an earlier seal was cut there; the writer closes that line
    write_json_atomic(os.path.join(cycle_dir, "pre_seal.json"), b)
    return b


def seal_class(ws, ctx, boundary):
    """Classify this cycle's seal from receipt-backed records (plan §3.7c; R3 Finding 2).
    Matching line: a pool record for the cycle's target, the pinned dataset sha and version, and an
    arm in seal_k. SEALED: every arm exactly one matching line with a receipt. UNSEALED: no matching
    line and nothing unexplained after the pre-seal boundary (and no open tail at all when Step 6
    was never dispatched). PARTIAL_SEAL: anything else (a line without receipt, some arms only, two
    lines for one arm, an open tail, a torn or malformed line after the boundary, a changed prefix).
    FOREIGN_SEAL: a record for this target after the boundary carrying another dataset identity;
    anywhere in the ledger when the boundary is gone, so that no draw is sealed twice (limit 36)."""
    import pool_contract as PC
    entries = PC.read_ledger(ws.ledger)
    rc = PC.read_receipts(ws.receipts)
    arms = [f"step6_k{k}" for k in ctx["seal_k"]]
    tgt = ctx["target_draw"]
    ds = ctx["dataset"]
    per_arm = {a: [] for a in arms}
    unexplained, foreign = [], []
    after = boundary["ledger"]["lines"] if boundary else None
    if boundary:
        raw = Path(ws.ledger).read_bytes() if Path(ws.ledger).is_file() else b""
        if len(raw) < boundary["ledger"]["bytes"] or (
                boundary["ledger"].get("prefix_sha256")
                and sha256_bytes(raw[:boundary["ledger"]["bytes"]])
                != boundary["ledger"]["prefix_sha256"]):
            unexplained.append({"reason": "ledger prefix changed after the pre-seal boundary"})
    for lineno, lsha, obj, err in entries:
        if err is not None:
            if err == PC.OPEN_TAIL or (after is not None and lineno > after):
                unexplained.append({"ledger_line": lineno, "error": err})
            continue
        t = obj.get("target") if isinstance(obj.get("target"), dict) else {}
        same_target = (t.get("date"), t.get("session")) == (tgt["date"], tgt["session"])
        same_ds = (obj.get("dataset_sha256") == ds["sha256"]
                   and obj.get("dataset_version_id") == ds["version_id"])
        if same_target and same_ds and obj.get("arm_id") in per_arm:
            per_arm[obj["arm_id"]].append({
                "ledger_line": lineno, "line_sha256": lsha,
                "record_sha256": obj.get("record_sha256"),
                "receipt": (lineno, lsha) in rc, "abstain": bool(obj.get("abstain")),
                "w2_input": obj.get("w2_input"), "dataset_version_id": obj.get("dataset_version_id"),
                "dataset_sha256": obj.get("dataset_sha256"), "arm_id": obj["arm_id"]})
        elif lineno > after if after is not None else same_target:     # no boundary: any such line
            if same_target and not same_ds:
                foreign.append({"ledger_line": lineno, "arm_id": obj.get("arm_id"),
                                "dataset_sha256": obj.get("dataset_sha256"),
                                "dataset_version_id": obj.get("dataset_version_id")})
            else:
                unexplained.append({"ledger_line": lineno, "error": "not this cycle's record"})
    lines = {a: v for a, v in per_arm.items()}
    out = {"arms": lines, "unexplained": unexplained, "foreign": foreign,
           "boundary": bool(boundary)}
    if foreign:
        out["class"] = FOREIGN_SEAL
        return out
    n_lines = sum(len(v) for v in per_arm.values())
    if n_lines == 0 and not unexplained:
        out["class"] = UNSEALED
        return out
    whole = (not unexplained and all(len(v) == 1 and v[0]["receipt"] for v in per_arm.values()))
    if not whole:
        out["class"] = PARTIAL_SEAL
        return out
    out["class"] = SEALED_ABSTAINED if all(v[0]["abstain"] for v in per_arm.values()) else SEALED
    return out


def seal_refs(sc):
    """{arm: {kind, ledger_line, line_sha256, record_sha256, dataset_version_id}} of a SEALED*."""
    return {a: {"kind": "abstain" if v[0]["abstain"] else "record",
                "ledger_line": v[0]["ledger_line"], "line_sha256": v[0]["line_sha256"],
                "record_sha256": v[0]["record_sha256"],
                "dataset_version_id": v[0]["dataset_version_id"]}
            for a, v in sc["arms"].items()}


# --------------------------------------------------------------------------- checkpoint ----
MODEL_FILES = ("best_model.cbm", "best_model.pt", "best_model.pth", "best_model.txt",
               "best_model.json")


def load_checkpoint(ws):
    """Read and verify loop_runs/training_checkpoint.json (plan §3.9). Refused when missing or when
    any file, digest, row count or the sidecar's training_input does not match."""
    ck, err = read_json(ws.checkpoint_path)
    if ck is None:
        raise LoopRefusal("NO_TRAINING_CHECKPOINT", f"{ws.checkpoint_path} is {err}")
    try:
        if ck.get("schema") != SCHEMA_CHECKPOINT:
            raise ValueError(f"schema is not {SCHEMA_CHECKPOINT}")
        sc, sd = ck["scored"], ck["sidecar"]
        for name, ent in (("scored", sc), ("sidecar", sd)):
            if not os.path.isfile(ent["path"]) or sha256_file(ent["path"]) != ent["sha256"]:
                raise ValueError(f"{name} file {ent['path']} is missing or its sha256 changed")
        if os.path.basename(sd["path"]) != "best_model.meta.json":
            raise ValueError("sidecar must be <models_dir>/best_model.meta.json")
        m = ck.get("model")
        if m and (not os.path.isfile(m["path"]) or sha256_file(m["path"]) != m["sha256"]):
            raise ValueError(f"model file {m['path']} is missing or its sha256 changed")
        rows = json.loads(Path(sc["path"]).read_text())
        if not isinstance(rows, list) or len(rows) != sc["rows"]:
            raise ValueError(f"scored file holds {len(rows) if isinstance(rows, list) else '?'} "
                             f"rows, checkpoint says {sc['rows']}")
        side = json.loads(Path(sd["path"]).read_text())
        ti = (side.get("data_context") or {}).get("training_input") or {}
        if ti.get("file_sha256") != sc["sha256"] or ti.get("rows") != sc["rows"]:
            raise ValueError("sidecar data_context.training_input does not name the scored file")
    except (KeyError, TypeError, ValueError, OSError) as e:
        raise LoopRefusal("CHECKPOINT_MISMATCH", f"{ws.checkpoint_path}: {e}")
    ck["checkpoint_sha256"] = sha256_file(ws.checkpoint_path)
    return ck


def checkpoint_from_step5(ws, cycle_id, scored_path, models_dir, *, practice=False):
    """After a successful Step 5 in an approved run: the new checkpoint from the sidecar."""
    sd = os.path.join(models_dir, "best_model.meta.json")
    side = json.loads(Path(sd).read_text())
    ti = (side.get("data_context") or {}).get("training_input") or {}
    rows = json.loads(Path(scored_path).read_text())
    model = next((os.path.join(models_dir, f) for f in MODEL_FILES
                  if os.path.isfile(os.path.join(models_dir, f))), None)
    if practice:
        declared = side.get("checkpoint_path")
        if declared is None and side.get("prediction_allowed") is False:
            model = None
        else:
            choices = {name: os.path.join(models_dir, name) for name in MODEL_FILES}
            model = choices.get(os.path.basename(declared or ""))
            if not model or not os.path.isfile(model) or _real(declared) != _real(model):
                raise LoopRefusal("CHECKPOINT_MISMATCH", "Step 5 sidecar names no local model")
    ck = {"schema": SCHEMA_CHECKPOINT, "origin": f"step5:{cycle_id}", "cycle_id": cycle_id,
          "scored": {"path": _real(scored_path), "sha256": sha256_file(scored_path),
                     "rows": len(rows)},
          "sidecar": {"path": _real(sd), "sha256": sha256_file(sd)},
          "model": ({"path": _real(model), "sha256": sha256_file(model)} if model else None),
          "time_utc": utc_now()}
    if ti.get("file_sha256") != ck["scored"]["sha256"] or ti.get("rows") != ck["scored"]["rows"]:
        raise LoopRefusal("CHECKPOINT_MISMATCH", "Step 5 sidecar training_input does not name "
                                                 f"{scored_path}")
    write_json_atomic(ws.checkpoint_path, ck)
    return ck


# --------------------------------------------------------------------------- Chapter 13 ----
def c13_interface(ws, c13_cmd):
    """Probe the landed Chapter 13 parser (CLAUDE.md rule 7) for the lane G flags."""
    try:
        p = subprocess.run(list(c13_cmd) + ["--help"], cwd=ws.root, capture_output=True,
                           text=True, timeout=300, stdin=subprocess.DEVNULL)
        txt = p.stdout + p.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        raise LoopRefusal("C13_INTERFACE_UNREADABLE", f"{type(e).__name__}: {e}")
    known = {"result_json": C13_FLAG_RESULT in txt and C13_FLAG_RESULT_ID in txt,
             "audit_only": C13_FLAG_REQUESTS in txt and C13_FLAG_AUDIT_PATH in txt}
    if "practice" in ws.marker:         # [B161] the sealed write-back, in a practice workspace only
        known["write_back"] = C13_FLAG_WRITE_BACK in txt
    return known


def grade_argv(ctx, cycle_dir, c13_cmd):
    a = list(c13_cmd) + [
        "--once", "--json", "--no-llm", "--pool-source", "sealed",
        "--dataset-pointer", ctx["snapshot_pointer"]["path"],
        "--sealed-arm", ctx["primary_arm"],
        "--sealed-ledger", ctx["stream"]["sealed_ledger"],
        "--pool-grades", ctx["stream"]["pool_grades"],
        "--outcome-known-log", ctx["stream"]["outcome_known_log"],
        C13_FLAG_RESULT, os.path.join(cycle_dir, "c13_result.json"),
        C13_FLAG_RESULT_ID, ctx["cycle_id"]]
    if ctx["c13_interface"]["audit_only"]:
        a += [C13_FLAG_REQUESTS, "audit_only",
              C13_FLAG_AUDIT_PATH, os.path.join(cycle_dir, "c13_request_audit_only.json")]
    if ctx.get("practice_request") and ctx.get("regime_policy") and ctx["c13_interface"].get("write_back"):
        a += [C13_FLAG_WRITE_BACK, "on"]
    return a


def find_durable_grade(ctx, grades_path):
    """A grade line already durable for this cycle's grade call (R3 Q1). kind record/abstain:
    matched by the expected ledger line and record sha256; kind none: by the pinned grading
    version and sha, the due target (graded draw) and the primary arm."""
    import pool_contract as PC
    exp = ctx["expected_seal"]
    ds = ctx["dataset"]
    gd = ctx["graded_draw"]
    hits = []
    for g in PC._read_grades(grades_path):
        if g.get("grading_version_id") != ds["version_id"] or \
                g.get("grading_dataset_sha256") != ds["sha256"]:
            continue
        if exp["kind"] in ("record", "abstain"):
            if g.get("ledger_line") == exp["ledger_line"] and \
                    g.get("record_sha256") == exp["record_sha256"]:
                hits.append(g)
        else:
            t = g.get("target") or {}
            if (t.get("date"), t.get("session")) == (gd["date"], gd["session"]) and \
                    g.get("arm_id") == ctx["primary_arm"]:
                hits.append(g)
    return hits


def c13_payload_sha256(obj):
    """Lane G's payload digest (build_once_result): canonical JSON, default=str, UTF-8."""
    return sha256_bytes(json.dumps({k: v for k, v in obj.items() if k != "payload_sha256"},
                                   sort_keys=True, separators=(",", ":"),
                                   default=str).encode("utf-8"))


def check_grade(ctx, res, ws, workspace_pending=False):
    """Pure check of Chapter 13's result against the pinned context (plan §3.3, R3 Q2). Returns
    None when the cycle may go on, else (reason, detail). Every value compared is in the detail."""
    if not isinstance(res, dict) or res.get("schema") != C13_RESULT_SCHEMA:
        return "c13_result_malformed", {"schema": (res or {}).get("schema")
                                        if isinstance(res, dict) else type(res).__name__}
    if res.get("payload_sha256") != c13_payload_sha256(res):
        return "c13_result_malformed", {"payload_sha256": res.get("payload_sha256")}
    if res.get("loop_cycle_id") != ctx["cycle_id"]:
        return "c13_result_binding", {"loop_cycle_id": res.get("loop_cycle_id"),
                                      "cycle_id": ctx["cycle_id"]}
    outcome = res.get("outcome")
    sg = res.get("sealed")
    gi = res.get("grading_identity") if isinstance(res.get("grading_identity"), dict) else {}
    ds = ctx["dataset"]
    if outcome == "error":
        return "c13_error", {"outcome": outcome, "error": str(res.get("error"))[:300]}
    if outcome not in C13_ALLOWED_OUTCOMES:
        return "c13_outcome_not_allowed", {"outcome": outcome}
    if not isinstance(sg, dict):
        return "c13_result_malformed", {"sealed_grading": type(sg).__name__}
    ident = {k: (gi.get(k), sg.get(k), want) for k, want in (
        ("grading_version_id", ds["version_id"]), ("grading_dataset_sha256", ds["sha256"]),
        # [M1 item 16] real mode takes the draw from the grader's result: before the release this
        # process does not open the version, so it cannot name the draw itself
        ("due_target", ctx["graded_draw"] if real_of(ws) is None else sg.get("due_target")),
        ("primary_arm", ctx["primary_arm"]),
        ("dataset_pointer", ctx["snapshot_pointer"]["path"]),
        ("sealed_ledger", ctx["stream"]["sealed_ledger"]),
        ("pool_grades", ctx["stream"]["pool_grades"]))}
    ident["outcome_known_log"] = (gi.get("outcome_known_log"),
                                  ((res.get("inputs") or {}).get("outcome_known_log")),
                                  ctx["stream"]["outcome_known_log"])
    bad = {k: v for k, v in ident.items() if not (v[0] == v[1] == v[2])}
    if bad:
        return "identity_mismatch", bad
    dg = sg.get("due_grade")
    exp = ctx["expected_seal"]
    if real_of(ws) is not None:
        bad = real_seal_grade(ctx, ws, sg)[1]
        if bad:
            return bad
    elif exp["kind"] == "none":
        # R3 Q2: exactly the expected absence (ERROR_MISSING, primary arm, no ledger line, written
        # by this call) for the pinned identity and due target checked above; nothing else
        ok = (isinstance(dg, dict) and dg.get("state") == "ERROR_MISSING"
              and dg.get("arm_id") == ctx["primary_arm"] and dg.get("ledger_line") is None
              and dg.get("newly_written") is True)
        if not ok or outcome != "no_counted_grade":
            return "grade_not_counted", {"expected": exp, "due_grade": dg, "outcome": outcome}
    else:
        if not isinstance(dg, dict):
            return "grade_not_counted", {"expected": exp, "due_grade": dg, "outcome": outcome}
        pairs = {"arm_id": (dg.get("arm_id"), ctx["primary_arm"]),
                 "ledger_line": (dg.get("ledger_line"), exp["ledger_line"]),
                 "record_sha256": (dg.get("record_sha256"), exp["record_sha256"])}
        badp = {k: v for k, v in pairs.items() if v[0] != v[1]}
        if badp:
            return "identity_mismatch", {"selected": badp, "due_grade": dg}
        import pool_contract as PC
        cur = next((e for e in PC.read_ledger(ws.ledger) if e[0] == exp["ledger_line"]), None)
        if cur is None or cur[1] != exp["line_sha256"]:
            return "identity_mismatch", {"ledger_line": exp["ledger_line"],
                                         "line_sha256": (cur[1] if cur else None,
                                                         exp["line_sha256"])}
        if dg.get("newly_written") is not True:
            return "grade_not_counted", {"due_grade": dg, "why": "not written by this call"}
        if exp["kind"] == "abstain":
            if dg.get("state") != "ABSTAINED" or outcome != "no_counted_grade":
                return "grade_not_counted", {"due_grade": dg, "outcome": outcome}
        elif dg.get("state") not in ("GRADED_HIT", "GRADED_MISS") or \
                sg.get("counted_due_new") is not True:
            return "grade_not_counted", {"due_grade": dg, "outcome": outcome}
    if outcome in C13_REQUEST_OUTCOMES:
        if not ctx["c13_interface"]["audit_only"]:
            return "actionable_request_created", {"outcome": outcome}
        ar = res.get("approval_request") or {}
        if ar.get("status") != C13_AUDIT_STATUS or not ar.get("path") or \
                read_json(ar["path"])[0] is None or \
                (read_json(ar["path"])[0] or {}).get("status") != C13_AUDIT_STATUS:
            return "audit_request_missing", {"outcome": outcome, "audit_request": ar}
    if workspace_pending:
        return "actionable_request_created", {"path": PENDING_APPROVAL_NAME}
    return None


def real_seal_grade(ctx, ws, sealed):
    """[M1 item 16, REV9 5.4.7 rule 4] The grade of the draw this stream's last seal was for, on this
    cycle's version: (grade or None, None or (reason, detail)). Odd days do not stop the loop: a draw
    that is not in the version is PENDING and the loop carries on. Whether a grade may be released is
    asked by the release program only."""
    import pool_contract as PC
    due, exp, ds = sealed.get("due_target"), ctx["expected_seal"], ctx["dataset"]
    if not isinstance(due, dict) or not PC.valid_target(due.get("date"), due.get("session")):
        return None, ("c13_result_malformed", {"due_target": due})
    if exp["kind"] not in ("record", "abstain"):
        return None, None
    t = exp["target"]
    g = PC.governing_grade(PC.key_grade_lines(PC._read_grades(ws.grades), t["date"], t["session"],
                                              ctx["primary_arm"], ds["version_id"], ds["sha256"]))
    if g is None:
        return None, ("grade_not_counted", {"expected": exp, "why": "no governing grade on this version"})
    # a grade of the whole draw (a damaged seal) names no line
    if g.get("ledger_line") is not None and any(
            g.get(k) != exp[k] for k in ("ledger_line", "line_sha256", "record_sha256")):
        return g, ("identity_mismatch", {"selected": {k: (g.get(k), exp[k]) for k in (
            "ledger_line", "line_sha256", "record_sha256")}})
    return g, None


def decide(ctx, res, fixture_req, result_sha256=None, *, regime=None,
           regime_not_proposed=None, regime_conflict=None):
    """Build the cycle decision from its verified replay request or gate context. Since the owner's
    amendment of 2026-12-25, 1:21 PM, _watcher_retrain may hand a Chapter 13 request to WATCHER's
    approver before a [6] runs; the list itself stays as decided here."""
    steps, needs, origin = [6], False, "routine"
    gate = ctx.get("gate") if isinstance(ctx.get("gate"), dict) else None
    if regime is not None:
        steps, needs, origin = list(FULL_REPLAY_STEPS), True, regime["origin"]
        fixture_req = {"request_id": regime["request_id"]}
    elif fixture_req is not None:
        steps, needs, origin = list(fixture_req["steps"]), True, "replay_fixture"
    elif gate is not None and gate.get("rebuild") is True:      # [ITEM7 U3] gate-applied rebuild
        steps, needs, origin = list(GATE_REBUILD_STEPS), False, GATE_ORIGIN
        fixture_req = {"request_id": gate["decision_id"]}
    audit = None
    if res.get("outcome") in C13_REQUEST_OUTCOMES:
        audit = res.get("approval_request")
    d = {"schema": SCHEMA_DECISION, "cycle_id": ctx["cycle_id"], "steps": steps,
         "needs_approval": needs, "origin": origin,
         "request_id": fixture_req.get("request_id") if fixture_req else None,
         "c13_outcome": res.get("outcome"), "c13_result_sha256": result_sha256,
         "audit_request_ref": audit, "context_sha256": ctx["context_sha256"]}
    if regime is not None:
        d["regime_search"] = regime
    if regime_not_proposed is not None:
        d["regime_not_proposed"] = regime_not_proposed
    if regime_conflict is not None:
        d["regime_conflict"] = regime_conflict
    d["decision_sha256"] = sha256_obj(d)
    return d


def validate_steps(steps, *, allow_full=False):
    s = list(steps)
    if (allow_full and isinstance(steps, list) and tuple(s) == FULL_REPLAY_STEPS
            and all(type(step) is int for step in s)):
        return s
    if not s or any(isinstance(x, bool) or x not in V1_ALLOWED_STEPS for x in s) or \
            s != sorted(set(s)) or s[-1] != 6:
        raise LoopRefusal("STEPS_NOT_ALLOWED_V1",
                          f"{s}: v1 lists are increasing subsets of {list(V1_ALLOWED_STEPS)} ending "
                          "in 6 (regime route waits for item 7)")
    return s


# --------------------------------------------------------------------------- fixture ----
def load_fixture(path):
    fx, err = read_json(path)
    if fx is None or fx.get("schema") != SCHEMA_FIXTURE or not isinstance(fx.get("requests"),
                                                                           list):
        raise LoopRefusal("FIXTURE_INVALID", f"{path}: {err or 'schema'}")
    for r in fx["requests"]:
        validate_steps(r.get("steps") or [])
        if not r.get("request_id") or not isinstance(r.get("graded_draw"), dict):
            raise LoopRefusal("FIXTURE_INVALID", f"{path}: a request needs request_id, graded_draw")
    return fx


def fixture_request(pinned_fixture_path, graded_draw):
    if not pinned_fixture_path:
        return None
    fx, _ = read_json(pinned_fixture_path)
    for r in (fx or {}).get("requests", []):
        g = r["graded_draw"]
        if (g.get("date"), g.get("session")) == (graded_draw["date"], graded_draw["session"]):
            # attack s26c B1: the pinned copy is re-read from the source every cycle, so its step
            # list is checked here, on every use (a resume at decide comes through here too), not
            # only by load_fixture at start. Raises STEPS_NOT_ALLOWED_V1.
            validate_steps(r.get("steps") or [])
            return r
    return None


def read_owned_json(path, *, strict=False):
    """Read and hash the same bytes from a named workspace file. strict: an error of the reading
    (not a missing file, not a malformed one) is raised."""
    if _real(path) != path:
        return None, None
    try:
        raw = Path(path).read_bytes()
        obj = json.loads(raw)
    except (OSError, ValueError) as e:
        if strict and isinstance(e, OSError) and not isinstance(e, (FileNotFoundError, IsADirectoryError)):
            raise
        return None, None
    return (obj, sha256_bytes(raw)) if isinstance(obj, dict) else (None, None)


def replay_regime_policy(ws):
    if ws.marker.get("mode") != "replay":
        return None
    policy, digest = read_owned_json(os.path.join(ws.root, "watcher_policies.json"))
    section = (policy or {}).get(REGIME_POLICY)
    if isinstance(section, dict) and section.get("mode") == "replay":
        return {"sha256": digest}
    return None


def regime_grade_eligible(ctx, res):
    """Additional eligibility for a full replay after the ordinary grade check."""
    sealed = res.get("sealed") or {}
    grade = sealed.get("due_grade") or {}
    return (ctx["expected_seal"]["kind"] == "record" and sealed.get("grades_written") is True
            and sealed.get("counted_due_new") is True and grade.get("newly_written") is True
            and grade.get("arm_id") == ctx["primary_arm"]
            and grade.get("state") in ("GRADED_HIT", "GRADED_MISS"))


def regime_trigger(ctx, res):
    """Return the producer's typed trigger only for a newly counted primary grade."""
    if res.get("outcome") not in C13_REQUEST_OUTCOMES or not regime_grade_eligible(ctx, res):
        return None
    result = res.get("result")
    steps = result.get("steps") if isinstance(result, dict) else None
    trigger = steps.get("triggers") if isinstance(steps, dict) else None
    if (isinstance(trigger, dict) and trigger.get("should_trigger") is True
            and trigger.get("trigger_type") == "regime_shift"
            and trigger.get("action") == "full_pipeline"):
        return trigger


def regime_audit(ws, cdir, ctx, res, trigger):
    """Bind the audit bytes to the successful journaled invocation and its durable grade."""
    path = os.path.join(cdir, "c13_request_audit_only.json")
    audit, digest = read_owned_json(path)
    ref = res.get("approval_request")
    invocation = res.get("invocation")
    if not isinstance(ref, dict) or not audit or not isinstance(invocation, dict):
        raise LoopRefusal("REGIME_AUDIT_UNBOUND", "missing audit or invocation evidence")
    request = audit.get("request_id")
    pid = invocation.get("pid")
    if (not isinstance(request, str) or not request or type(pid) is not int or pid < 1
            or ref != {"path": path, "sha256": digest, "request_id": request,
                       "status": C13_AUDIT_STATUS, "mode": C13_AUDIT_STATUS}
            or audit.get("schema") != "tfm.c13.audit_only_request.v1"
            or audit.get("status") != C13_AUDIT_STATUS or audit.get("record_only") is not True
            or audit.get("audit_context") != {"loop_cycle_id": ctx["cycle_id"]}
            or audit.get("action_requested") != "full_pipeline"
            or audit.get("evaluation") != trigger or audit.get("pid") != pid
            or invocation.get("cwd") != ws.root):
        raise LoopRefusal("REGIME_AUDIT_UNBOUND", "audit identity does not match the result")
    call, _ = read_owned_json(os.path.join(cdir, "grade_call.json"))
    call_argv = (call or {}).get("argv")
    argv = invocation.get("argv")
    tail = grade_argv(ctx, cdir, [])
    children = child_states(os.path.join(cdir, "children.jsonl"))
    matches = [e for e in children.values() if e.get("kind") == "c13"
               and e.get("step") == "grade" and e.get("state") == "ended"
               and e.get("rc") == 0 and e.get("pid") == pid and e.get("argv") == call_argv]
    if (not isinstance(call_argv, list) or call_argv[-len(tail):] != tail
            or not isinstance(argv, list) or argv[-len(tail):] != tail
            or argv != call_argv[-len(argv):]
            or call.get("argv_sha256") != sha256_obj(call_argv) or len(matches) != 1):
        raise LoopRefusal("REGIME_AUDIT_UNBOUND", "grading invocation does not match the journal")
    grade = res["sealed"]["due_grade"]
    keys = set(grade) - {"newly_written"}
    durable = [g for g in find_durable_grade(ctx, ws.grades)
               if isinstance(g.get("target"), dict)
               and all(g["target"].get(k) == v for k, v in ctx["graded_draw"].items())
               and g.get("in_hit_rate") is True
               and g.get("line_sha256") == ctx["expected_seal"]["line_sha256"]
               and all(g.get(k) == grade[k] for k in keys)]
    if len(durable) != 1:
        raise LoopRefusal("REGIME_AUDIT_UNBOUND", "the audited primary grade is not unique")
    return request


# --------------------------------------------------------------------------- histories ----
def derive_histories(cycle_dir, rows):
    """--loop-histories pinned (plan §3.8): the pinned version's rows through D, split with Step 1's
    own function, written in Step 1's shape (a list of draw values). Paths and digests only leave
    this function; no value is printed."""
    from utils.dataset_histories import encode_history, split_history     # one split, one format
    split, train, holdout = split_history([r["draw"] for r in rows])
    out = {"mode": "pinned", "split_index": split, "rows": len(rows),
           "cutoff_key": {"date": rows[split - 1]["date"], "session": rows[split - 1]["session"]}
           if split > 0 else None}
    for name, part in (("train", train), ("holdout", holdout)):
        p = os.path.join(cycle_dir, f"{name}_history.json")
        data = encode_history(part)
        write_bytes_atomic(p, data)
        out[name] = {"path": p, "sha256": sha256_bytes(data), "rows": len(part)}
    return out


# --------------------------------------------------------------------------- the loop ----
def _git_head(root):
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, timeout=30).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _cycle_dirs(ws):
    d = Path(ws.runs_dir)
    if not d.is_dir():
        return []
    return sorted((p for p in d.iterdir() if p.is_dir() and p.name.startswith("cyc_")),
                  key=lambda p: p.name)


def _key(k):
    return {"date": k[0], "session": k[1]}


class LoopRunner:
    """One process of --loop, --approve-loop or --reject-loop. Takes the claim first."""

    practice_request = role = None

    def __init__(self, watcher, ws, *, primary_k=None, seal_k=None, histories="step1",
                 fixture=None, c13_cmd=None, out=print, max_cycles=1, poll_seconds=0.0,
                 gate_settings=None, gate_config=None, practice_request=None):
        self.practice_request = practice_request
        self.watcher = watcher
        self.ws = ws
        self.primary_k = primary_k
        self.seal_k_arg = seal_k
        self.histories = histories
        self.fixture = fixture
        self.c13_cmd = list(c13_cmd or [sys.executable, C13_SCRIPT])
        self.out = lambda text: out(shown_text(ws, text))      # [item 17]
        self.max_cycles = max_cycles
        self.poll_seconds = poll_seconds
        self.claim = None
        self.binding = None
        # [ITEM7 U3] --loop-gate-settings <state_root>: None = today (no gate import, no ctx key)
        self.gate_settings = gate_settings
        self.gate_config = gate_config
        self.gate = None
        self._hung = None               # real mode: the last short program, when the loop had to end it
        self._step6_minutes = None      # real mode: WATCHER's own limit for Step 6, before _limit_step6

    # ----------------------------------------------------------- gate (ITEM7 U3) ----
    def _gate_open(self):
        """Load the gate config (U2 agents.walk_forward_gate.load_gate_config) and its paths; the
        state root must be the one named by --loop-gate-settings. Refused before any cycle file."""
        from agents import walk_forward_gate_io as GIO
        try:
            from agents import walk_forward_gate as GW
        except ImportError as e:
            raise LoopRefusal("GATE_MODULE_MISSING", f"agents.walk_forward_gate ({e}); "
                                                     "--loop-gate-settings needs the gate core")
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cfg_path = self.gate_config or os.path.join(repo, "configs", "walk_forward_gate.json")
        try:
            cfg = GW.load_gate_config(Path(cfg_path))
            paths = GIO.gate_paths(cfg, Path(repo))
        except GIO.GateError as e:
            raise LoopRefusal(e.code, e.detail)
        if _real(paths.root) != _real(self.gate_settings):
            raise LoopRefusal("GATE_STATE_ROOT_MISMATCH",
                              f"--loop-gate-settings {self.gate_settings} is not the config's "
                              f"state_root {paths.root}")
        self.gate = {"cfg": cfg, "paths": paths, "config_path": _real(cfg_path)}

    def _gate_hook(self, ck):
        """loop_cycle_hook at the cycle start (before the cycle directory and the params hash)."""
        from agents import walk_forward_gate_apply as GA
        from agents import walk_forward_gate_io as GIO
        last = self.latest()
        res = None
        if last is not None:
            res, _ = read_json(os.path.join(last, "c13_result.json"))
        gctx = {"n1_on": getattr(self.watcher, "_n1_record", None) is not None,
                "checkpoint": ck, "last_c13_result": res,
                "cooldown_reset": lambda: record_cooldown(self.ws, None)}
        try:
            out = GA.loop_cycle_hook(self.ws, self.gate["paths"], self.gate["cfg"], gctx)
        except GIO.GateError as e:
            raise LoopRefusal(e.code, e.detail)
        return out

    def _gate_ctx(self, out):
        """The context's gate block (hashed with the context)."""
        sp = out.get("step_params") or {}
        return {"state_root": str(self.gate["paths"].root),
                "config_path": self.gate["config_path"],
                "active_sha256": out.get("active_sha256"), "generation": out.get("generation"),
                "decision_id": out.get("decision_id"), "rebuild": bool(out.get("rebuild")),
                "active_decision_id": out.get("active_decision_id"),
                "confirm": out.get("confirm"), "kind": out.get("kind"),
                "n1_source": out.get("n1_source"),
                "settings_blob_sha256": out.get("settings_blob_sha256"),
                "params_merge": out.get("params_merge") or {},
                "step_params": {str(k): v for k, v in sp.items()},
                "notes": list(out.get("notes") or []),
                # [s99f P-7] the generation in force failed its readback: this cycle is not counted
                "uncounted": out.get("uncounted")}

    # ----------------------------------------------------------- shared start ----
    def start(self, role, watch_pointer_arg=None, ledger_dir_arg=None, runs_dir_arg=None):
        """claim, then validate. Nothing is written before the claim; nothing but the claim file
        before every refusal below."""
        if "practice" in self.ws.marker:
            require_practice_running(self.ws.root)
            if not self.practice_request or self.gate_settings \
                    or self.max_cycles != 1:
                raise LoopRefusal("PRACTICE_REQUEST_REQUIRED", "use the explicit practice runner")
            from scripts import stage_release as K3
            paths = K3.guard_root(Path(self.ws.watch_pointer).parent, self.ws.stream_id)
            cur = K3.read_pointer(paths["current"], self.ws.stream_id)
            grading_candidate = role == "practice_grade"
            watched = paths["candidate"] if grading_candidate else paths["current"]
            expected = f"practice-{self.ws.stream_id}-L001"
            if (self.ws.marker["practice"].get("schema") != PRACTICE_SCHEMA
                    or cur.dataset_lineage_id != expected
                    or str(paths["current"]) != self.ws.watch_pointer
                    or self.ws.watch_pointer != str(Path(self.ws.root) / "data" / "practice"
                                                     / self.ws.stream_id / paths["current"].name)
                    or self.ws.ledger_dir != str(paths["grades"].parent)
                    or sha256_file(watched) != self.practice_request):
                raise LoopRefusal("PRACTICE_BINDING", "practice request does not match current")
            if paths["candidate"].exists():
                candidate = K3.read_pointer(paths["candidate"], self.ws.stream_id)
                if grading_candidate:
                    if (candidate.dataset_lineage_id != expected
                            or candidate.predecessor_sha256 != cur.sha256):
                        raise LoopRefusal("PRACTICE_BINDING", "candidate is not the next practice draw")
                elif candidate.sha256 != cur.sha256:
                    raise LoopRefusal("PRACTICE_CANDIDATE_PENDING", "candidate has not been released")
        elif self.practice_request:
            raise LoopRefusal("PRACTICE_BINDING", "workspace lacks the practice marker")
        self.claim, self.role = WorkspaceClaim(self.ws).acquire(role), role
        try:
            check_runs_dir(self.ws, runs_dir_arg)
            require_execution_set(self.ws.marker)      # attack s26c N4: not only in load_workspace
            require_step1_execution_set_declared(self.ws)   # attack s26e N-a, before any child
            self.binding, self._binding_new = bind_stream(self.ws, watch_pointer_arg,
                                                          ledger_dir_arg)
        except BaseException:
            self.claim.release()
            raise
        cfg = getattr(self.watcher, "config", None)
        if cfg is not None:
            cfg.progress_file = os.path.join(self.ws.runs_dir, "cluster_progress.json")
        Path(self.ws.runs_dir).mkdir(exist_ok=True)
        if self.ws.real is not None:
            os.environ[CHILD_MARK] = f"{os.getpid()}:{time.time_ns()}"      # a later start can look for our children
            # a note of what this start saw; device and inode are written down, never compared
            from scripts.make_loop_workspace import real_marker
            write_json_atomic(os.path.join(self.ws.runs_dir, "real_root.json"),
                              dict(real_marker(self.ws.real)["real"], time_utc=utc_now()))

    def _halted(self):
        cfg = getattr(self.watcher, "config", None)
        hf = getattr(cfg, "halt_file", None)
        from agents.safety.kill_switch import configured_halt, probe_halt

        if self.practice_request:
            require_practice_running(self.ws.root)
            return False
        if configured_halt():
            real = real_of(getattr(self, "ws", None))
            status = probe_halt(hf, withhold_reason=real is not None)
            if status.blocked:
                self.out(f"[LOOP] {status.message}")
            return status.blocked
        return bool(hf) and os.path.exists(hf)

    def _freeze(self, ctx):
        """Freeze this process on the cycle's snapshot (never the legacy alias, F37)."""
        from miner import dataset_authority as DA
        snap = ctx["snapshot_pointer"]
        note_block(self.ws, ctx.get("dataset"))
        if self.ws.real is not None:
            require_released(self.ws, ctx["dataset"]["sha256"])
            # the pinned bytes now stand in the current pointer; the candidate pointer may move on
            snap = dict(snap, path=self.ws.watch_pointer)
        if sha256_file(snap["path"]) != snap["sha256"]:
            raise LoopRefusal("SNAPSHOT_CHANGED", snap["path"])
        DA.clear_frozen_dataset()
        fr = DA.freeze_run_dataset(DA.resolve_pointer(snap["path"]), run_label=ctx["cycle_id"])
        if self.practice_request and (
                ctx.get("practice_request") != self.practice_request
                or ctx.get("context_sha256") != _ctx_digest(ctx)
                or snap["sha256"] != self.practice_request or fr.path != ctx["dataset"]["path"]
                or not _inside(fr.path, self.ws.root)
                or any(ctx["stream"].get(k) != self.binding[k] for k in (
                    "stream_id", "watch_pointer", "ledger_dir", "sealed_ledger", "pool_grades",
                    "outcome_known_log", "receipts"))
                or ctx["params"] != self._params(ctx)):
            raise LoopRefusal("PRACTICE_BINDING", "saved cycle does not match the practice request")
        if fr.sha256 != ctx["dataset"]["sha256"] or fr.version_id != ctx["dataset"]["version_id"]:
            raise LoopRefusal("SNAPSHOT_CHANGED", snapshot_changed_text(self.ws, fr, ctx["dataset"]))
        return fr

    def _pending_in_workspace(self):
        p = os.path.join(self.ws.root, PENDING_APPROVAL_NAME)
        o, err = read_json(p)
        if o is not None and o.get("status") == "pending":
            return p
        return None

    # ----------------------------------------------------------- reconcile ----
    def latest(self):
        ds = _cycle_dirs(self.ws)
        return str(ds[-1]) if ds else None

    def last_handing(self):
        """(cycle record, blocked): the newest terminal record that hands something on, skipping
        abandoned cycles. blocked = a newer terminal record hands nothing on (or is missing)."""
        for d in reversed(_cycle_dirs(self.ws)):
            cy, _ = read_json(d / "cycle.json")
            if cy is None:
                return None, True
            if cy.get("state") == ABANDONED_BEFORE_GRADE:
                continue
            return (cy, False) if cy.get("state") in HANDING_STATES else (None, True)
        return None, False

    def reconcile(self, cdir):
        """Apply the restart rule for the latest cycle (plan §3.7d, R3 Q1 precedence): terminal
        cycle.json first, then approval-specific records, then pending, then generic decision rows,
        then the grade boundary. Returns ('new', None) | ('resume', phase) | ('stop', code)."""
        if cdir is None:
            return "new", None
        cy, cerr = read_json(os.path.join(cdir, "cycle.json"))
        if cy is not None:
            st = cy.get("state")
            if st in HANDING_STATES or st == ABANDONED_BEFORE_GRADE:
                return "new", None
            reason = cy.get("reason")
            advice = (PRACTICE_GRADE_RECOVERY if self.practice_request and reason in PRACTICE_RECOVERY_REASONS
                      else "operator decides" if real_of(self.ws) is None else self._way_back(cdir))
            raise LoopRefusal("LATEST_CYCLE_STOPPED",
                              f"{os.path.basename(cdir)} STOPPED {reason}; {advice}")
        if cerr != "missing":
            raise LoopRefusal("CYCLE_RECORD_UNREADABLE", f"{cdir}/cycle.json {cerr}")
        assert_no_live_children(self.ws, cdir)
        if real_of(self.ws) is not None:
            self._reopened(cdir)
        ctx = self._context_of(cdir)
        if ctx is None:
            self._terminal(cdir, None, ABANDONED_BEFORE_GRADE, "no context")
            return "new", None
        dec = self._read_or_refuse(cdir, "decision.json")
        ap, aerr = read_json(os.path.join(cdir, "approval.json"))
        self._unreadable_refused(cdir, ("approval.json", aerr))
        if ap is not None:
            return self._reconcile_approval(cdir, ctx, ap, dec)
        pend, perr = self._cycle_read(cdir, "pending.json")
        if pend is not None or perr not in ("missing",):
            try:
                bad = self._pending_unbound(cdir, ctx, dec, pend, check_policy=False)
            except LoopRefusal as e:
                if e.code == "CYCLE_RECORD_UNREADABLE":
                    raise
                self._terminal(cdir, ctx, STOPPED, e.code, detail=e.detail)
                return "stop", e.code
            if bad:
                self._terminal(cdir, ctx, STOPPED, "binding_mismatch", detail=bad)
                return "stop", "binding_mismatch"
            if isinstance(dec, dict) and dec.get("regime_search"):
                raise LoopRefusal("WAITING_APPROVAL",
                                  self._regime_waiting_msg(os.path.basename(cdir),
                                                           pend.get("request_id"), dec))
            raise LoopRefusal("WAITING_APPROVAL", f"{os.path.basename(cdir)} request "
                                                  f"{pend.get('request_id')}")
        if dec is not None:
            if dec.get("needs_approval"):
                return "resume", "pending"
            if ctx.get("regime_policy") and self._decision_refused(cdir, ctx, dec):
                return "stop", "binding_mismatch"
            return self._reconcile_seal(cdir, ctx, dec)
        sealed = self._seal_without_decision(cdir, ctx)
        if sealed == "in the ledger":           # real mode: the seal's own evidence decides, Step 6 does not run
            return self._reconcile_seal(cdir, ctx, {"audit_request_ref": self._audit_ref(cdir)})
        if sealed:
            return "stop", sealed
        res = self._read_or_refuse(cdir, "c13_result.json")
        if res is not None:
            return "resume", "decide"
        if os.path.isfile(os.path.join(cdir, "grade_call.json")):
            if real_of(self.ws) is not None:
                return "resume", "grade"        # the grader adds nothing twice to one version
            hits = find_durable_grade(ctx, self.ws.grades)
            if hits:
                self._terminal(cdir, ctx, STOPPED, "grade_without_decision",
                               due_grade=[{k: g.get(k) for k in ("state", "reason", "arm_id",
                                                                 "ledger_line", "record_sha256")}
                                          for g in hits],
                               audit_request_ref=self._audit_ref(cdir))
                return "stop", "grade_without_decision"
            return "resume", "grade"
        snap = ctx["snapshot_pointer"]
        if real_of(self.ws) is not None and os.path.isfile(snap["path"]) and sha256_file(snap["path"]) == snap["sha256"]:
            return "resume", "grade"            # checked and pinned, and still the version there is
        self._terminal(cdir, ctx, ABANDONED_BEFORE_GRADE, "pinned only")
        return "new", None

    def _read_or_refuse(self, cdir, name):
        """One read of a cycle record, parsed from the same bytes. None when it is missing or
        malformed; an error of the reading is refused, not "lost" (Beta X-M1-ITEM27 R1, finding 2)."""
        p = Path(cdir, name)
        try:
            raw = p.read_bytes() if p.is_file() else b""
        except OSError as e:
            raise self._record_refused(cdir, p, e)
        self._record_read(p)
        try:
            return json.loads(raw.decode("utf-8"))
        except ValueError:
            return None

    def _c13_or_refuse(self, cdir):
        """read_owned_json of c13_result.json, with the refusal of _read_or_refuse (limit 35)."""
        p = os.path.join(cdir, "c13_result.json")
        try:
            return read_owned_json(p, strict=True)
        except OSError as e:
            raise self._record_refused(cdir, p, e)

    def _context_of(self, cdir):
        """A cycle's context, or None when it has none. Real mode: one that is there and cannot be read is
        asked again at the next look; the second time in a row the loop ends and he is told."""
        ctx, err = self._cycle_read(cdir, "context.json")
        if real_of(self.ws) is None:
            if ctx is None and self.practice_request and any(os.path.lexists(os.path.join(cdir, name)) for name in (
                    "approval.json", f"swap-regime-{os.path.basename(cdir)}.jsonl")):    # [Beta R2 Q1] not "no context"
                raise self._record_refused(cdir, os.path.join(cdir, "context.json"), FileNotFoundError(
                    f"it is {err}, but approval.json or the swap's journal shows that this cycle's yes was used"))
            return ctx
        what = f"context:{os.path.basename(cdir)}"
        if isinstance(ctx, dict) or err == "missing":
            standing_over(self.ws, what)
            standing_over(self.ws, f"refused:{what}")
            if err == "missing":        # moved out by the written step below: made again from its first part
                first = self._read_or_refuse(cdir, "context_pinned.json")
                if not isinstance(first, dict):
                    return None
                if os.path.exists(os.path.join(cdir, "c13_result.json")) and version_released(
                        self.ws, first["dataset"]["sha256"]):
                    return self._whole_context(cdir, first)
                write_json_atomic(os.path.join(cdir, "context.json"), first)    # before the release: the same cycle goes on
                return first
            return ctx
        if standing_about(self.ws, what) == "":
            standing_since(self.ws, what)
            raise Waiting(f"context.json of {os.path.basename(cdir)} could not be read; the next look reads it again")
        raise self._refused_by(what, "CONTEXT_UNREADABLE", (
            f"context.json of {os.path.basename(cdir)} cannot be read. If it is only shut, make it open. If it is damaged, "
            f"move context.json out of {RUNS_NAME}/{os.path.basename(cdir)} (do not delete). Then start --loop again; it "
            "goes on where it was"))

    def _audit_ref(self, cdir):
        p = os.path.join(cdir, "c13_request_audit_only.json")
        try:
            ref = {"path": p, "sha256": sha256_file(p)} if os.path.isfile(p) else None
        except OSError as e:                    # before the terminal record (finding 4)
            raise self._record_refused(cdir, p, e)
        self._record_read(p)
        return ref

    def _pending_unbound(self, cdir, ctx, dec, pend, *, check_policy=False):
        if pend is None:
            return {"pending": "unreadable"}
        want = {"cycle_id": ctx["cycle_id"], "context_sha256": ctx["context_sha256"],
                "decision_sha256": (dec or {}).get("decision_sha256"),
                "steps": (dec or {}).get("steps")}
        bad = {k: (pend.get(k), v) for k, v in want.items() if pend.get(k) != v}
        body = {k: v for k, v in pend.items() if k != "request_sha256"}
        if pend.get("request_sha256") != sha256_obj(body):
            bad["request_sha256"] = (pend.get("request_sha256"), sha256_obj(body))
        if (dec or {}).get("regime_search") is not None:
            for k in ("origin", "request_id"):
                if pend.get(k) != (dec or {}).get(k):
                    bad[k] = (pend.get(k), (dec or {}).get(k))
            if pend.get("schema") != SCHEMA_PENDING:
                bad["schema"] = "pending schema mismatch"
        bad.update(self._decision_binding(cdir, ctx, dec, check_policy=check_policy))
        return bad

    def _decision_binding(self, cdir, ctx, dec, *, check_policy=False):
        # The legacy rule still applies if the cycle never opted into regime replay.
        allow_full = isinstance(ctx, dict) and bool(ctx.get("regime_policy"))
        bad = decision_unbound(ctx, dec, self.ws.marker, allow_full=allow_full)
        if (allow_full and isinstance(dec, dict) and dec.get("steps") == list(FULL_REPLAY_STEPS)
                and dec.get("needs_approval") is not True):
            bad["regime_source"] = "full replay requires person approval"
        if bad or not allow_full:
            return bad
        res, digest = self._c13_or_refuse(cdir)
        if res is None:
            return {"regime_source": "grading result unreadable"}
        bound = self._replay_decision(cdir, ctx, res, digest, saved=dec,
                                      check_policy=check_policy, emit_notice=False)
        return {} if bound == dec else {"regime_source": "saved decision differs from its source"}

    def _decision_refused(self, cdir, ctx, dec):
        """Attack s26e R1: before a saved decision becomes steps or a pending.json. Refused =
        cycle STOPPED with the code as reason; no step, no pending.json. Returns 1 or None."""
        try:
            bad = self._decision_binding(cdir, ctx, dec, check_policy=False)
        except LoopRefusal as e:
            if e.code == "CYCLE_RECORD_UNREADABLE":
                raise
            self._terminal(cdir, ctx, STOPPED, e.code, detail=e.detail)
            return 1
        if not bad:
            return None
        self._terminal(cdir, ctx, STOPPED, unbound_code(bad), detail=bad)
        return 1

    def _reconcile_seal(self, cdir, ctx, dec):
        bnd = self._read_or_refuse(cdir, "pre_seal.json")
        sc = seal_class(self.ws, ctx, bnd)
        if sc["class"] == UNSEALED or (sc["class"] not in (SEALED, SEALED_ABSTAINED)       # a whole seal wins
                                       and real_of(self.ws) is not None and self._step6_never_sent(cdir)):
            return "resume", "run"
        if sc["class"] in (SEALED, SEALED_ABSTAINED):
            if self.practice_request or real_of(self.ws) is not None:
                if self.practice_request and self._decision_refused(cdir, ctx, dec):
                    return "stop", "binding_mismatch"
                sc, why = self.readback(cdir, ctx, recovering=True)
                if why and why != self._tries(cdir)[1]:     # a stop for it, told and reopened, was the word
                    self._terminal(cdir, ctx, STOPPED, why, seal=sc)
                    return "stop", why
            st = COMPLETE_ABSTAINED_RECOVERED if sc["class"] == SEALED_ABSTAINED \
                else COMPLETE_RECOVERED
            self._complete(cdir, ctx, st, sc, dec)
            return "new", None
        if real_of(self.ws) is not None and sc["class"] == PARTIAL_SEAL:
            self._unsealed(cdir, ctx, "partial_seal", seal=sc)
            return "new", None
        self._terminal(cdir, ctx, STOPPED, "partial_seal" if sc["class"] == PARTIAL_SEAL
                       else "readback_mismatch", seal=sc)
        return "stop", "partial_seal"

    def _seal_without_decision(self, cdir, ctx):
        """decision.json is lost: ask seal_class before the decision is made again, so that no draw is
        sealed twice (attack s776a B2), also when pre_seal.json is lost (read s792a B1). Returns None
        when nothing was sealed (the restart goes on as before), else the reason of the stop."""
        never = real_of(self.ws) is not None and self._step6_never_sent(cdir)
        if never and ctx.get("target_draw") is None:
            return None                 # before the release the draw to seal is not even known here
        bad, bnd = os.path.join(cdir, "pre_seal.json"), None
        try:
            if os.path.lexists(bad):
                bnd, berr = read_json(bad)
                if not bnd:
                    raise ValueError(berr or "is empty")
            sc = seal_class(self.ws, ctx, bnd)
            if sc["class"] == UNSEALED or (never and sc["class"] not in (SEALED, SEALED_ABSTAINED)):
                grown = _ledger_stats(self.ws.receipts)["bytes"] - bnd["receipts"]["bytes"] if bnd else 0
                if grown:
                    bad = self.ws.ledger if grown > 0 else self.ws.receipts
                    raise ValueError("the receipts file changed after Step 6 was started, but the "
                                     "ledger shows no seal")
                self._record_read()
                return None
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise self._record_refused(cdir, getattr(e, "filename", None) or bad, e)
        self._record_read()
        if real_of(self.ws) is not None:
            return "in the ledger"
        reason, what = {
            PARTIAL_SEAL: ("partial_seal", "the ledger does not show one clean seal for this cycle"),
            FOREIGN_SEAL: ("readback_mismatch",
                           "the ledger holds a seal for this draw from another dataset version"),
        }.get(sc["class"], ("grade_without_decision",
                            "the ledger already holds this cycle's finished seal"))
        self._terminal(cdir, ctx, STOPPED, reason, seal=sc,
                       audit_request_ref=self._audit_ref(cdir))
        go_on = (PRACTICE_GRADE_RECOVERY if self.practice_request else
                 "The loop can go on only in a new workspace (scripts/make_loop_workspace.py).")
        self.out(f"decision.json is missing or cannot be read, and {what}.\n"
                 "Step 6 was not run again, and the cycle was not completed on a guess.\n"
                 "This workspace is stopped for good: every later start is refused, and no command "
                 "clears it.\n"
                 "Delete and edit nothing in it. Show the operator this cycle's cycle.json. "
                 + go_on)
        return reason

    def _record_read(self, path=None):
        """Real mode: this record can be read again; without a path: nothing of the cycle is asked any more."""
        if real_of(self.ws) is not None and (path is None or standing_about(self.ws, "record") == "/".join(
                Path(path).parts[-2:])):
            standing_over(self.ws, "record")
            standing_over(self.ws, "refused:record")

    def _step6_never_sent(self, cdir):
        """No boundary and no Step 6 in the cycle's journal: no line of the ledger can be this cycle's."""
        return not os.path.lexists(os.path.join(cdir, "pre_seal.json")) and not any(
            e.get("step") == 6 for e in child_states(os.path.join(cdir, "children.jsonl")).values())

    def _record_refused(self, cdir, path, e, state="nothing was written"):
        """The refusal for a record that must be put right first; names the file. Nothing is written.
        Real mode: as at _context_of, the next look reads it again; the second time in a row he is told."""
        if real_of(self.ws) is not None and self.role == "loop":
            cid, name = os.path.basename(cdir), os.path.basename(path)
            first = standing_about(self.ws, "record") == ""
            standing_since(self.ws, "record", f"{cid}/{name}")
            if first:
                return Waiting(f"{name}, needed for {cid}, could not be read; the next look reads it again")
            return self._refused_by("record", "CYCLE_RECORD_UNREADABLE", (
                f"{name}, needed for {cid}, cannot be read. If it is only shut, make it open. If it is damaged, put "
                "it back as it was (do not delete it). Then start --loop again; it goes on where it was"))
        again, otherwise = "start --loop again", ""
        if self.practice_request:                 # --loop refuses a practice workspace
            again = "run scripts/practice/run_practice_loop.py run again"
            otherwise = f"\nIf the file cannot be put right: {PRACTICE_GRADE_RECOVERY}"
        return LoopRefusal(
            "CYCLE_RECORD_UNREADABLE",
            f"{os.path.basename(cdir)}: {path}: {type(e).__name__}: {e}\n"
            "The loop needs this file to go on with this draw. After this error no step was run and "
            f"{state}.\n"
            "First: if decision.json and pre_seal.json were there before, they must both be whole. A "
            "start that finds a seal but no whole decision.json can stop this workspace for good. "
            "Do not delete either file.\n"
            f"Then: Put {path} back exactly as it was, or make it readable again, and {again} "
            f"with the same options as before. Until then every start is refused.{otherwise}")

    def _cycle_read(self, cdir, name):
        """read_json of a cycle record; [Beta R2 Q1] in practice an error of the READING refuses, nothing written."""
        p = Path(cdir, name)
        if not (self.practice_request and real_of(self.ws) is None and p.is_file()):
            return read_json(p)
        try:
            raw = p.read_bytes()
        except OSError as e:
            raise self._record_refused(cdir, p, e)
        try:
            return json.loads(raw.decode("utf-8")), None
        except ValueError as e:
            return None, f"malformed: {type(e).__name__}: {e}"

    def _unreadable_refused(self, cdir, *records):
        """[Beta R1 Q2] Practice: a record that is there and cannot be read is not "none"; refused, nothing written."""
        for name, err in records:
            if self.practice_request and err not in (None, "missing"):
                raise self._record_refused(cdir, os.path.join(cdir, name), OSError(err))

    def _regime_decision_again(self, cdir, ctx, ap):
        """[Beta R1 Q1] decision.json lost after a yes, the old files back: made again from the cycle's own evidence and
        held against pending.json and the yes, by item 27's binding. Not the same: STOPPED, the evidence left as it is."""
        pend, perr = read_json(os.path.join(cdir, "pending.json"))
        self._unreadable_refused(cdir, ("pending.json", perr))     # [s942a] a passing read error is not "lost"
        (res, digest), dec = self._c13_or_refuse(cdir), None     # [Beta R2] set before it is asked for
        try:
            dec = self._replay_decision(cdir, ctx, res, digest, check_policy=False) if res else None
            bad = (self._pending_unbound(cdir, ctx, dec, pend) if dec else {"decision": "cannot be made again"}) or (
                {"approval": "the yes names another request"} if pend["request_sha256"] != ap.get("request_sha256") else {})
        except LoopRefusal as e:
            if e.code == "CYCLE_RECORD_UNREADABLE":
                raise
            bad = {e.code: e.detail}
        if bad and ((dec or {}).get("regime_search") or {}).get("previous_rejected") == REGIME_PREV_UNKNOWN:
            raise LoopRefusal("CYCLE_RECORD_UNREADABLE", "an earlier cycle's record could not be read while "
                              "decision.json was made again; nothing was written; the same command again")
        if bad:
            self._terminal(cdir, ctx, STOPPED, "decision_lost", detail=bad)
            self.out(f"[LOOP] {ctx['cycle_id']} decision.json is lost and was not made again as it was; the old files "
                     f"are back, nothing was sealed, the records are left as they are: {canonical(bad)[:300]}")
            return None
        write_json_atomic(os.path.join(cdir, "decision.json"), dec)
        return dec

    def _reconcile_approval(self, cdir, ctx, ap, dec):
        dec = dec if isinstance(dec, dict) else None        # [s965a] a decision that is no object is a lost one
        st = ap.get("state")
        bnd = self._read_or_refuse(cdir, "pre_seal.json")
        rerun = self.practice_request and ((dec or {}).get("regime_search") or (       # [Beta R1 Q1] the yes says it
            not dec and ap.get("steps") == list(FULL_REPLAY_STEPS)))     # [Beta R2] {} is a lost decision
        if st == A_RUNNING:
            if pid_alive(ap.get("pid"), ap.get("pid_start")):
                raise LoopRefusal("APPROVAL_STILL_RUNNING", f"pid {ap.get('pid')}")
            # children were checked by reconcile() before we got here
            undone = rerun and seal_class(self.ws, ctx, bnd)["class"] == UNSEALED   # [B236] the old model seals
            cd = "not_due (rerun interrupted before seal)" if undone else self._cooldown_disposition(cdir, ctx, ap)
            ap = dict(ap, state=A_INTERRUPTED, interrupted_from=A_RUNNING,
                      interrupted_seen_utc=utc_now(), cooldown=cd)
            write_json_atomic(os.path.join(cdir, "approval.json"), ap)
            st = A_INTERRUPTED
        sc = seal_class(self.ws, ctx, bnd)
        cls = sc["class"]
        if cls == FOREIGN_SEAL:
            self._terminal(cdir, ctx, STOPPED, "readback_mismatch", seal=sc, approval=st)
            return "stop", "readback_mismatch"
        if cls == PARTIAL_SEAL:
            self._terminal(cdir, ctx, STOPPED, "partial_seal", seal=sc, approval=st)
            return "stop", "partial_seal"
        sealed_state = COMPLETE_ABSTAINED_RECOVERED if cls == SEALED_ABSTAINED else COMPLETE_RECOVERED
        if rerun and st in (A_INTERRUPTED, A_FAILED):
            self._regime_close(cdir, ctx, undo=cls == UNSEALED)     # [B236] unsealed: [6], the old model
            if cls == UNSEALED:
                if not dec and self._regime_decision_again(cdir, ctx, ap) is None:
                    return "stop", "decision_lost"
                self.out(f"[LOOP] {ctx['cycle_id']} the rerun ended before its seal ({ap.get('failed') or st}); "
                         "the old model seals [6] at the next start")
                return "resume", "run6_after_reject"
            if any(row.get("event") == "PUT_BACK" for row in read_jsonl(os.path.join(
                    cdir, f"swap-regime-{ctx['cycle_id']}.jsonl"))):    # [s942a] the old model's [6] sealed after the put-back
                if self._decision_refused(cdir, ctx, dec):
                    return "stop", "binding_mismatch"
                sc, why = self.readback(cdir, ctx, recovering=True)    # steps (6,), as after a rejection
                if why:
                    self._terminal(cdir, ctx, STOPPED, why, seal=sc, approval=st)
                    return "stop", why
                self._complete(cdir, ctx, sealed_state, sc, dec, approval=st)
                return "new", None
        if st == A_INTERRUPTED:
            if cls == UNSEALED:
                self._terminal(cdir, ctx, STOPPED, "interrupted", seal=sc, approval=st)
                return "stop", "interrupted"
            if self.practice_request:
                if self._decision_refused(cdir, ctx, dec):
                    return "stop", "binding_mismatch"
                sc, why = self.readback(cdir, ctx, recovering=True, steps=dec["steps"])
                if why:
                    self._terminal(cdir, ctx, STOPPED, why, seal=sc, approval=st)
                    return "stop", why
            self._complete(cdir, ctx, sealed_state, sc, dec, approval=st)
            return "new", None
        if st == A_REJECTED:
            if cls == UNSEALED:
                return "resume", "run6_after_reject"
            self._complete(cdir, ctx, sealed_state, sc, dec, approval=st)
            return "new", None
        if st == A_APPROVED_COMPLETE:
            if cls == UNSEALED:
                self._terminal(cdir, ctx, STOPPED, "approved_without_seal", seal=sc, approval=st)
                return "stop", "approved_without_seal"
            self._complete(cdir, ctx, COMPLETE_ABSTAINED if cls == SEALED_ABSTAINED else COMPLETE,
                           sc, dec, approval=st)
            return "new", None
        if st == A_FAILED:
            if cls == UNSEALED or self.practice_request:
                self._terminal(cdir, ctx, STOPPED, "step_failed", seal=sc, approval=st,
                               failed=ap.get("failed"))
                return "stop", "step_failed"
            self._complete(cdir, ctx, sealed_state, sc, dec, approval=st)
            return "new", None
        if st == A_STALE:
            self._terminal(cdir, ctx, APPROVAL_STALE, "pointer moved while waiting",
                           hand_on={"kind": "none", "reason": f"approval_stale:{ctx['cycle_id']}"},
                           approval=st)
            return "new", None
        raise LoopRefusal("APPROVAL_RECORD_UNKNOWN", f"state {st!r}")

    def _cooldown_disposition(self, cdir, ctx, ap):
        """INTERRUPTED with a retrain step that ended rc 0 and no cooldown write: write it now."""
        if ap.get("cooldown_recorded"):
            return "already_recorded"
        done = [e for e in child_states(os.path.join(cdir, "children.jsonl")).values()
                if e.get("kind") == "step" and e.get("step") in (3, 5) and e["state"] == "ended"
                and e.get("rc") == 0]
        if not any(e.get("step") == 5 for e in done):
            return "not_due (no Step 5 ended rc 0)"
        record_cooldown(self.ws, ctx["cycle_id"])
        return "recorded_by_recovery"

    # ----------------------------------------------------------- terminal ----
    def _terminal(self, cdir, ctx, state, reason, **kw):
        rec = {"schema": SCHEMA_CYCLE, "cycle_id": os.path.basename(cdir), "state": state,
               "reason": reason, "labels": (ctx or {}).get("labels", [stream_label(self.ws)]),
               "context_sha256": (ctx or {}).get("context_sha256"),
               "graded_draw": (ctx or {}).get("graded_draw"),
               "target_draw": (ctx or {}).get("target_draw"),
               "hand_on": kw.pop("hand_on", None), "time_utc": utc_now(),
               "watched_pointer_sha256": ((ctx or {}).get("watched_pointer") or {}).get("sha256"),
               "dataset": ({k: ctx["dataset"][k] for k in ("version_id", "sha256", "lineage_id")}
                           if ctx else None)}
        gr, _ = self._cycle_read(cdir, "grade_check.json")
        if gr is not None:
            rec["due_grade"] = gr.get("due_grade")
        # [ITEM6 sync] N1 cycle link (plan §3.10, N08): only when --applied-record on built a recorder
        _n1 = getattr(getattr(self, "watcher", None), "_n1_record", None)
        if _n1 is not None:
            rec["applied_record_refs"] = _n1.refs_for_cycle(rec["cycle_id"])
            _n1err = [e for e in _n1.errors if e.get("cycle_id") == rec["cycle_id"]]
            if _n1err:
                rec["applied_record_error"] = _n1err
        rec.update(kw)
        write_json_atomic(os.path.join(cdir, "cycle.json"), rec)
        self._record_read()
        self.out(f"[LOOP] {rec['cycle_id']} {state} {reason}")
        if reason == "sealed":                  # only _complete says so
            self._explain(cdir)
        if self.ws.real is not None and state == STOPPED:
            try:
                since = standing_since(self.ws, "stopped", f"{rec['cycle_id']} {reason}")
            except OSError:
                since = None
            self._tell("LOOP_CYCLE_STOPPED", f"The loop stopped in cycle {rec['cycle_id']}: {reason}. It does "
                       f"not go on by itself: {self._way_back(cdir)}.", ctx, cycle_id=rec["cycle_id"], reason=reason,
                       since=since)
        return rec

    def _reopened(self, cdir):
        """The cycle was stopped and its end record is gone: the person did the written step. A line in the
        cycle's journal says so; the tries count from there, and a next stop is a new event to tell."""
        cid, _, reason = str(standing_about(self.ws, "stopped")).partition(" ")
        if cid == os.path.basename(cdir):
            j = ChildJournal(os.path.join(cdir, "children.jsonl"))
            j.launch_failed(j.intent("reopened", "reopened", [reason]))
            standing_over(self.ws, "stopped")

    def _tries(self, cdir, step=None):
        """The journalled tries of this step since the last written step, and the stop that one was for."""
        tries, stop = [], None
        for e in child_states(os.path.join(cdir, "children.jsonl")).values():
            if e.get("kind") == "reopened":
                tries, stop = [], e["argv"][0]
            elif e.get("step") == step:
                tries.append(e)
        return tries, stop

    def _once_more(self, cdir, step):
        """Real mode: the first failure of Chapter 13 ("grade") or Step 6 leaves the cycle open; the next
        look takes it up as after a kill. A second try in this cycle's journal: it stops as before."""
        if self.ws.real is not None and len(self._tries(cdir, step)[0]) == 1:
            result = os.path.join(cdir, "c13_result.json")
            if step == "grade" and os.path.exists(result):          # it holds the error: read no more
                os.replace(result, os.path.join(cdir, "c13_result_first.json"))
            raise Waiting(f"{'Chapter 13' if step == 'grade' else 'Step 6'} failed once; the next look tries it again")

    def _way_back(self, cdir):
        """Real mode, for the person: how a stopped cycle is opened again. Without its end record the next
        start takes it up as after a kill, so nothing is graded or sealed twice. A result that led to
        no decision goes too, or the same answer would be read again."""
        def there(name):
            return os.path.exists(os.path.join(cdir, name))
        files = "cycle.json" + (" and c13_result.json" if there("c13_result.json") and not there("decision.json")
                                else "")
        cy, _ = read_json(os.path.join(cdir, "cycle.json"))
        if there("approval.json") and (cy or {}).get("reason") in ("interrupted", "step_failed", "approved_without_seal"):
            # nothing was sealed: without its request the cycle decides anew, and Step 6 runs with the live model
            files = ", ".join(["cycle.json", "approval.json"] + ["pending.json"] * there("pending.json")) + " and decision.json"
        return (f"when the cause is gone, move {files} out of {RUNS_NAME}/{os.path.basename(cdir)} (do not "
                "delete); the next --loop takes the cycle up where it stopped")

    def _unsealed(self, cdir, ctx, reason, **kw):
        """Real mode: this cycle ends without a whole seal in time and hands no seal on. Its draw is
        graded for what it is by the grader (item 18, row B133), and the loop carries on."""
        lines = ((kw.get("seal") or {}).get("arms") or {}).get(ctx["primary_arm"]) or ()
        by_rule = "the grader decides by its own rule whether it counts."
        self._tell("LOOP_NO_SEAL", ({
            "seal_too_late": "The pool of this draw was sealed at or after the draw's entry close; " + by_rule,
            "partial_seal": "The seal of this draw was cut short, but the primary arm's pool is whole; " + by_rule,
        } if any(v["receipt"] for v in lines) else {
            "seal_too_late": "The entry close of the next draw has passed, so no pool was sealed for it." + (
                " Step 6 was still running then, and the loop ended it." if kw.get("step6") else ""),
            "partial_seal": "The seal of this draw was cut short; it is graded as damaged, not counted.",
        })[reason], ctx, cycle_id=ctx["cycle_id"], target=ctx["target_draw"], reason=reason)
        return self._terminal(cdir, ctx, COMPLETE_UNSEALED, reason,
                              hand_on={"kind": "none", "reason": reason}, **kw)

    def _tell(self, code, message, ctx=None, **facts):
        """One notice to the owner, and the same words on the terminal, both without a name before its
        release. A notice that cannot be written does not hide the words."""
        ds, released = (ctx or {}).get("dataset"), False
        if ds:
            facts.update(grading_version_id=ds["version_id"], grading_dataset_sha256=ds["sha256"])
            released = note_version(self.ws, ds["version_id"], ds["sha256"])
        key = write_notice(self.ws, code, message, **facts)
        if key is not None and not self.ws.notice_is_new:
            return                                  # told already
        self.out(f"[LOOP] notice {message if key is None else shown_notice(self.ws, key, released)}"
                 + (" (it could not be written)" if key is None else ""))

    def _system_error(self, e):
        """Real mode: a full disk, a file that cannot be read, or any other error. The loop ends; he is told once, by the
        error's fixed name and the line of this file, never by its text (that can hold a path)."""
        name, line, tb = (errno.errorcode.get(e.errno, "unknown") if isinstance(e, OSError)
                          else type(e).__name__), None, e.__traceback__
        while tb is not None:
            line = tb.tb_lineno if tb.tb_frame.f_code.co_filename == __file__ else line
            tb = tb.tb_next
        text = (f"The loop ended on a system error ({name}, line {line} of watcher_loop.py). When the cause is "
                "gone, start --loop again; it goes on where it was")
        try:
            since = standing_since(self.ws, "system_error", name)
        except OSError:
            since = None
        self._tell("LOOP_SYSTEM_ERROR", text + ".", fault=name, since=since)
        return LoopRefusal("SYSTEM_ERROR", text)

    def _complete(self, cdir, ctx, state, sc, dec, **kw):
        if self.ws.real is not None and self._sealed_late(ctx, sc):
            return self._unsealed(cdir, ctx, "seal_too_late", seal=sc)
        refs = seal_refs(sc)
        prim = refs[ctx["primary_arm"]]
        hand = dict(prim, arm=ctx["primary_arm"], target=ctx["target_draw"])
        extra = {}
        if isinstance(dec, dict):
            for k in ("regime_not_proposed", "regime_conflict"):
                if dec.get(k) is not None:
                    extra[k] = dec[k]
        return self._terminal(cdir, ctx, state, "sealed", seal_refs=refs, hand_on=hand,
                              decision_sha256=(dec or {}).get("decision_sha256"),
                              audit_request_ref=(dec or {}).get("audit_request_ref"),
                              **extra, **kw)

    def _explain(self, cdir):
        """Practice only: the finished cycle explains its own model (Chapter 14, LL-8) in a separate
        program. It only watches: whatever goes wrong is one line, never the cycle's end."""
        if not self.practice_request:           # start() refuses one without the practice marker
            return
        try:
            policy, _ = read_owned_json(os.path.join(self.ws.root, "watcher_policies.json"))
            section = (policy or {}).get("loop_attribution") or {}
            if section.get("mode") != "practice":
                return
            limit = section["timeout_seconds"]
            p = subprocess.run([sys.executable, "-B", "scripts/diagnostics/loop_attribution.py", cdir, str(limit)],
                               cwd=self.ws.root, timeout=limit, stdin=subprocess.DEVNULL, capture_output=True,
                               text=True, errors="replace")
            why = (p.stderr.strip().splitlines() or ["no message"])[-1][:200]
            said = "written" if p.returncode == 0 else f"no report (exit {p.returncode}: {why})"
        except Exception as e:  # noqa: BLE001 - see above
            said = f"no report ({type(e).__name__})"
        self.out(f"[LOOP] {os.path.basename(cdir)} attribution: {said}")

    # ----------------------------------------------------------- pin ----
    def _new_cycle_dir(self):
        ds = _cycle_dirs(self.ws)
        seq = int(ds[-1].name.split("_")[1]) + 1 if ds else 1
        name = f"cyc_{seq:05d}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
        d = os.path.join(self.ws.runs_dir, name)
        os.makedirs(d)
        fsync_dir(self.ws.runs_dir)
        return d

    def pin(self, *, candidate=None):
        """Pin one context (plan §3.1, §3.4). Returns (cycle_dir, ctx) or ('wait', reason)."""
        import pool_contract as PC
        from miner import dataset_authority as DA
        prev, blocked = self.last_handing()
        if blocked:
            raise LoopRefusal("NO_HANDING_CYCLE", "the newest terminal cycle hands nothing on")
        raw = Path(candidate or self.ws.watch_pointer).read_bytes()
        wsha = sha256_bytes(raw)
        if prev is not None and prev.get("watched_pointer_sha256") == wsha:
            return "wait", "pointer unchanged"
        manifest = json.loads(raw.decode("utf-8"))
        note_block(self.ws, manifest, wsha)
        if self.ws.real is not None and candidate is None:
            require_released(self.ws, manifest.get("sha256"))
        # real mode: the release program proves the chain, and a gap to the last cycle is an odd day
        if prev is not None and self.ws.real is None:
            exp_pred = prev["dataset"]["sha256"]
            if manifest.get("dataset_lineage_id") != prev["dataset"]["lineage_id"]:
                why = "lineage_correction"
            elif manifest.get("predecessor_sha256") != exp_pred:
                why = "version_gap"
            elif {k: (manifest.get("last_draw") or {}).get(k) for k in ("date", "session")} \
                    != prev["target_draw"]:
                why = "version_gap"
            else:
                why = None
            if why:
                cdir = self._new_cycle_dir()
                self._terminal(cdir, None, STOPPED, why, seen={
                    "previous": prev["dataset"], "pointer_version_id": manifest.get("version_id"),
                    "pointer_lineage_id": manifest.get("dataset_lineage_id"),
                    "pointer_predecessor_sha256": manifest.get("predecessor_sha256")})
                return "stop", why
        if self._pending_in_workspace():
            raise LoopRefusal("ACTIONABLE_REQUEST_PENDING", self._pending_in_workspace())
        gate_out = None
        if self.gate is not None:
            # [ITEM7 U3] before the cycle directory, so a gate refusal leaves no cycle behind;
            # its INTENT (if any) is in the journal and is picked up at the next start
            gate_out = self._gate_hook(load_checkpoint(self.ws))
        cdir = self._new_cycle_dir()
        cid = os.path.basename(cdir)
        if self.ws.real is not None:
            return cdir, self._pin_real(cdir, str(candidate or self.ws.watch_pointer), wsha, prev, gate_out)
        pubdir = os.path.dirname(self.ws.watch_pointer)
        snap = os.path.join(pubdir, f"loop_snapshot_{cid}.json")
        write_bytes_atomic(snap, raw)
        DA.clear_frozen_dataset()
        fr = DA.freeze_run_dataset(DA.resolve_pointer(snap), run_label=cid)
        if not _inside(fr.path, stream_home(self.ws)):
            name = os.path.basename(fr.path)
            shown = shown_version(self.ws, name, fr.sha256)
            raise LoopRefusal("STREAM_OUTSIDE_WORKSPACE",
                              f"resolved version {fr.path if shown == name else shown}")
        try:
            rows = PC.load_rows(fr.path)
        except Exception as e:  # noqa: BLE001 - [item 17] its text holds the version's full path
            if is_replay(self.ws):
                raise
            unread = shown_text(self.ws, f"{type(e).__name__}: {e}")
        else:
            unread = None
        if unread is not None:              # outside the except: the first error is not chained
            raise LoopRefusal("DATASET_UNREADABLE", unread)
        gd = PC.latest_draw_key(rows)
        tg = PC.next_draw_key(gd, practice_sessions(self.ws.marker, rows))
        ck = load_checkpoint(self.ws)
        exp = ({"kind": "none", "reason": "genesis"} if prev is None else dict(prev["hand_on"]))
        if prev is not None and exp.get("kind") in ("record", "abstain") and \
                exp.get("target") != _key(gd):
            raise LoopRefusal("EXPECTED_SEAL_TARGET", f"{exp.get('target')} != graded {_key(gd)}")
        fx = None
        if self.fixture:
            fxb = Path(self.fixture).read_bytes()
            fpin = os.path.join(cdir, "fixture_pinned.json")
            write_bytes_atomic(fpin, fxb)
            fx = {"source": _real(self.fixture), "pinned_path": fpin, "sha256": sha256_bytes(fxb)}
        hist = {"mode": "step1"}
        labels = [stream_label(self.ws)]
        if self.histories == "pinned":
            hist = derive_histories(cdir, rows)
        else:
            labels.append(LABEL_DEMO)
        ctx = self._context(cid, snap, wsha, fr, fr.path, exp, ck, labels)
        ctx.update(graded_draw=_key(gd), target_draw=_key(tg), histories=hist, fixture=fx)
        if gate_out is not None:
            ctx["gate"] = self._gate_ctx(gate_out)
        if self.practice_request:
            ctx["practice_request"] = self.practice_request
            if candidate is None and prev is not None and practice_pregrade(ctx, self.ws) is None:
                raise LoopRefusal("PRACTICE_RELEASE_UNSETTLED", "prior grade or release is unproven")
        regime_policy = replay_regime_policy(self.ws)
        if regime_policy is not None:
            ctx["regime_policy"] = regime_policy
        # [Beta R1 Q5] switch off: the context of 9691f25, without the write-back key
        ctx["c13_interface"] = {k: v for k, v in ctx["c13_interface"].items() if regime_policy or k != "write_back"}
        ctx["params"] = self._params(ctx)
        ctx["context_sha256"] = _ctx_digest(ctx)
        if self._binding_new:        # real mode: _claim_root has written it
            write_json_atomic(os.path.join(self.ws.ledger_dir, BINDING_NAME), self.binding)
            self._binding_new = False
        write_json_atomic(os.path.join(cdir, "context.json"), ctx)
        return cdir, ctx

    def _context(self, cid, pointer, wsha, version, path, exp, ck, labels):
        """What every cycle's context holds; graded_draw, target_draw and histories come from the rows."""
        stream = {k: self.binding[k] for k in ("stream_id", "watch_pointer", "ledger_dir",
                                                 "sealed_ledger", "receipts", "pool_grades",
                                                 "outcome_known_log")}
        return {"schema": SCHEMA_CONTEXT, "cycle_id": cid, "started_utc": utc_now(),
                "repository_commit": _git_head(self.ws.root), "workspace": self.ws.root,
                "stream": stream,
                "watched_pointer": {"path": self.ws.watch_pointer, "sha256": wsha},
                "snapshot_pointer": {"path": pointer, "sha256": wsha},
                "dataset": {"version_id": version.version_id, "sha256": version.sha256,
                            "manifest_sha256": version.manifest_sha256,
                            "lineage_id": version.dataset_lineage_id,
                            "predecessor_sha256": version.predecessor_sha256, "path": path,
                            "record_count": version.record_count},
                "graded_draw": None, "target_draw": None,
                "primary_k": self.primary_k, "primary_arm": f"step6_k{self.primary_k}",
                "seal_k": self.seal_k, "step6_pool_size": self.pool_size,
                "expected_seal": exp, "histories": None,
                "training_checkpoint": ck, "fixture": None,
                "c13_interface": self.c13_iface, "labels": labels}

    # ----------------------------------------------------------- the real stream (item 16) ----
    # The one order is run -> pin -> grade -> judge -> release -> _advance (decide, Step 6), for
    # practice and for real. Real mode differs in four places: item 7's check stands before the grade;
    # this process opens the version after the release only; the loop asks for the release itself (in
    # practice the coordinator does); the graded draw comes from the grader's result.
    def _pin_real(self, cdir, pointer, wsha, prev, gate_out):
        """The first part of the context: what the pointer says. The version file is not opened."""
        from utils.dataset_release import PointerIdentityError, read_pointer_identity
        try:
            v = read_pointer_identity(pointer)
        except PointerIdentityError as e:
            raise LoopRefusal("POINTER_UNREADABLE", str(e)) from None
        if v.manifest_sha256 != wsha:
            raise LoopRefusal("POINTER_UNREADABLE", "the pointer changed while it was read")
        ctx = self._context(os.path.basename(cdir), pointer, wsha, v, os.path.join(stream_home(self.ws), v.filename),
                            {"kind": "none", "reason": "genesis"} if prev is None else dict(prev["hand_on"]),
                            load_checkpoint(self.ws), [stream_label(self.ws)])
        ctx.update({} if gate_out is None else {"gate": self._gate_ctx(gate_out)})
        ctx["context_sha256"] = _ctx_digest(ctx)
        write_json_atomic(os.path.join(cdir, "context_pinned.json"), ctx)      # kept beside it: _context_of
        write_json_atomic(os.path.join(cdir, "context.json"), ctx)
        return ctx

    def _open_released(self, cdir, ctx):
        """The second part, after the release: the draw to seal, the histories, Step 6's parameters,
        from the very bytes whose digest was released."""
        self._freeze(ctx)
        return ctx if ctx["target_draw"] is not None else self._whole_context(cdir, ctx)

    def _whole_context(self, cdir, ctx):
        """context.json from its first part, the released version and the grader's result: the same each time."""
        import pool_contract as PC
        from utils.dataset_release import READER, DatasetNotReleased, check_released
        path = ctx["dataset"]["path"]
        try:
            check_released(path, READER, root=stream_home(self.ws))
        except DatasetNotReleased as e:
            raise LoopRefusal("VERSION_NOT_RELEASED", str(e)) from None
        raw = Path(path).read_bytes()
        if sha256_bytes(raw) != ctx["dataset"]["sha256"]:
            raise LoopRefusal("SNAPSHOT_CHANGED", "the version file changed while it was read")
        rows = json.loads(raw)
        res, _ = read_json(os.path.join(cdir, "c13_result.json"))
        ctx = dict(ctx, pinned_context_sha256=ctx["context_sha256"], graded_draw=res["sealed"]["due_target"],
                   target_draw=_key(PC.next_draw_key(PC.latest_draw_key(rows), practice_sessions(self.ws.marker, rows))),
                   histories=derive_histories(cdir, rows))
        ctx["params"] = self._params(ctx)
        ctx["context_sha256"] = _ctx_digest(ctx)
        write_json_atomic(os.path.join(cdir, "context.json"), ctx)
        return ctx

    def _claim_root(self):
        """Two workspaces on one real root: the stream's own binding file names the one that works on
        it, written here before the first check, grade or release, and never over another."""
        if not self._binding_new:
            return
        from scripts.make_loop_workspace import stage_release
        path = Path(self.ws.ledger_dir) / BINDING_NAME
        try:
            stage_release()._write_new_file(path, (canonical(self.binding) + "\n").encode("ascii"))
        except FileExistsError:
            have, _ = read_json(path)
            if have != self.binding:
                raise LoopRefusal("STREAM_CROSSED", f"{path} binds the stream to another workspace") from None
        self._binding_new = False

    def _scraper_settings(self):
        """The draw times and the repeat of a notice, from the stream's own scraper config."""
        return self._scraper_config().settings

    def _scraper_config(self):
        from scripts.make_loop_workspace import stage_release
        from utils.scraper_config import ConfigError, load_config
        try:
            got = load_config(Path(stream_home(self.ws)) / stage_release().SCRAPER_CONFIG_REL)
        except ConfigError:
            raise self._refused_by("scraper_config", "SCRAPER_CONFIG_INVALID", "the stream's scraper config cannot be read") from None
        standing_over(self.ws, "refused:scraper_config")
        return got

    def _need_files(self, what):
        """The scraper's file trial (utils/scraper_guards.py FileTrial) on the ledger, the receipts file and the
        floor log, with the loop's own marks. While one does not open, or another program holds the ledger
        locked, the loop waits and does not stop; the trial writes the notices, one in each repeat time of the scraper's config."""
        import pool_contract as PC
        from scripts.make_loop_workspace import stage_release
        from utils import scraper_guards as G
        cfg, home, shut = self._scraper_config(), stream_home(self.ws), []
        SR = stage_release()
        now = PC.parse_utc(PC.utc_now_z()).timestamp()
        known, held = self.ws.known_log, standing_about(self.ws, "ledger_held") != ""
        for path, locks in ((self.ws.ledger, [PC.lock_path(self.ws.ledger)]), (self.ws.receipts, []),
                            (known, [PC.lock_path(PC.intake_lock_path(known)), PC.lock_path(known)])):
            got = G.FileTrial(home, os.path.relpath(path, home), locks=locks, floor=path == known,
                              marks=os.path.join(self.ws.runs_dir, MARKS_NAME), notices=SR.stream_paths(home)["notices"],
                              repeat_seconds=cfg.settings.official_late_repeat_seconds, handled=cfg.handled,
                              approvals=Path(home, SR.APPROVALS_REL)).run(
                                  now, busy_is_shut=held and path == self.ws.ledger)
            if path == self.ws.ledger and got["state"] == G.BUSY:       # the notice comes at the second look in a row
                standing_since(self.ws, "ledger_held")
                shut.append(os.path.basename(path))
            elif path == self.ws.ledger and got["state"] != G.NOT_OPEN:
                standing_over(self.ws, "ledger_held")
            if got["state"] in (G.NOT_OPEN, G.ABSENT):
                shut.append(os.path.basename(path))
        if shut:
            raise Waiting(f"{what}: {' and '.join(shut)} cannot be opened")

    def _refused_by(self, step, code, text):
        """The refusal to raise when a step of the real stream says no: he is told once per event (the
        event ends when that step passes)."""
        self._tell("LOOP_REAL_REFUSED", f"The loop does not go on: {text}.", fault=code,
                   since=standing_since(self.ws, f"refused:{step}", code))
        return LoopRefusal(code, text)

    def _release_program(self, step, folder, *more):
        """Item 6's program as a child: its words when it exits 0. Exit 3 is "ask again", not a fault."""
        argv = [sys.executable, RELEASE_SCRIPT, "--real", "--root", stream_home(self.ws),
                "--stream-id", self.ws.stream_id, *more]
        rc, said = self._ask(step, folder, argv)
        m = re.search(r"^REFUSED: ([A-Z0-9_]+)$", said, re.M)
        self._answered(step, rc, rc in (0, 3) or m is not None)
        if rc not in (0, 3):
            code, text = ("RELEASE_PROGRAM_FAILED", f"the release program gave no answer: {self._exit(rc)}") if m is None else \
                REAL_STOPS.get(m.group(1), (m.group(1), "the release program refused with this code"))
            raise self._refused_by(step, code, text)
        standing_over(self.ws, f"refused:{step}")
        if rc == 3:
            self._not_ready(step, said)
        standing_over(self.ws, f"not_ready:{step}")
        return said

    def _ask(self, step, folder, argv):
        log = f"real_{step}.log"
        rc = self._run_child(folder, "real", step, argv, log, "wb")
        return rc, Path(folder, log).read_text("utf-8", "replace")

    def _answered(self, step, rc, answer):
        """A program that died without an answer is asked again at the next look, as after exit 3. The
        second time in a row about the same candidate the caller ends the loop and tells him."""
        from scripts.make_loop_workspace import stage_release
        path = stage_release().stream_paths(self.ws.real.root)["candidate"]
        what, about = f"died:{step}", sha256_file(path) if path.is_file() else None
        if not answer and standing_about(self.ws, what) != about:
            standing_since(self.ws, what, about)
            raise Waiting(f"the {step} program died once ({rc}); the next look asks it again")
        standing_over(self.ws, what)

    def _not_ready(self, step, said):
        """No stop and no number of its own here: the release program holds the delay. When the same
        answer about the same candidate has stood for the scraper's repeat time he gets one notice,
        then one in each such time."""
        import pool_contract as PC
        from scripts.make_loop_workspace import stage_release
        path = stage_release().stream_paths(self.ws.real.root)["candidate"]
        since = standing_since(self.ws, f"not_ready:{step}", sha256_file(path) if path.is_file() else None)
        every = self._scraper_settings().official_late_repeat_seconds
        n = int((PC.parse_utc(PC.utc_now_z()) - PC.parse_utc(since)).total_seconds() // every)
        text = " ".join(x for x in said.splitlines() if x.startswith("NOT READY: "))[:400]
        if n >= 1:
            text = shown_text(self.ws, text)
            self._tell("LOOP_RELEASE_WAITS", f"The staged version is not released since {since}: {text}",
                       since=since, period=n)
        raise Waiting(f"the release program says {text or 'not ready'}")

    def _next_version(self):
        """Real mode: what there is to do now. Pins the staged version (or, before the first seal, the
        released one) and returns (cycle folder, context); raises Waiting when there is nothing."""
        from scripts.make_loop_workspace import stage_release
        SR = stage_release()
        p = SR.stream_paths(self.ws.real.root)
        said = self._release_program("status", self.ws.runs_dir)
        if not any(x.get("phase") == "released" and "kind" not in x for x in SR._release_lines(p["release"])):
            raise Waiting("the first release of the stream is the owner's")
        if re.search(r"^\[dry-run\] staged-[0-9]{8}T[0-9]{12}Z pending$", said, re.M):
            backlog = self._backlog_open()
            self._claim_root()
            raw = p["candidate"].read_bytes()
            note_block(self.ws, json.loads(raw), sha256_bytes(raw))
            self._check_candidate(p["candidate"])
            if not backlog:
                return self.pin(candidate=p["candidate"])
            self._release_program("release", self.ws.runs_dir, "--release", "--backlog")
        self._claim_root()
        return self.pin()

    def _backlog_open(self):
        """Item 18's answer (PC.classify_first_seal): open until the first seal of this stream."""
        import pool_contract as PC
        from utils.draw_source_decide import scheduled_epoch
        real, attempts, targets, sealed = self.ws.real, [], set(), False
        me = PC.FirstSealBinding(real.stream_id, "real", real.root, real.lineage)
        for d in _cycle_dirs(self.ws):
            end = read_json(d / "cycle.json")[0] or {}
            if end.get("seal_refs") or (end.get("seal") or {}).get("class") in (SEALED, SEALED_ABSTAINED):
                sealed = True               # the cycle's own end record says so, whatever else is lost
            path, ctx = d / "children.jsonl", self._context_of(str(d))
            for o in read_jsonl(path) if path.is_file() else ():
                if (o.get("event"), o.get("kind"), o.get("step")) == ("intent", "step", 6):
                    target = PC.draw_key(ctx["target_draw"])
                    targets.add(target)
                    attempts.append(PC.FirstSealAttempt(
                        me, d.name, target, tuple(f"step6_k{k}" for k in ctx["seal_k"]), o["key"],
                        o["argv_sha256"], path.read_bytes()))
        targets |= {PC.draw_key(o["target"]) for _, _, o, bad in PC.read_ledger(self.ws.ledger)
                    if bad is None and isinstance(o.get("target"), dict)
                    and PC.valid_target(o["target"].get("date"), o["target"].get("session"))}
        schedule = self._scraper_settings().schedule
        close = {k: datetime.fromtimestamp(scheduled_epoch(k, schedule), timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ") for k in targets}
        raw = {k: Path(v).read_bytes() if os.path.isfile(v) else None for k, v in (
            ("ledger", self.ws.ledger), ("receipts", self.ws.receipts), ("floor", self.ws.known_log))}
        got = PC.classify_first_seal(PC.FirstSealContext(me, close, enabled=True), **raw,
                                     attempt=tuple(attempts) or None)
        if got.backlog == "unknown" and not targets and not sealed:
            raise self._refused_by("backlog", "STREAM_FILES_NOT_SET_UP", "whether the stream has a first seal cannot be read; "
                                   "repair the file named here: " + ", ".join(got.faults))
        standing_over(self.ws, "refused:backlog")
        return got.backlog == "open" and not sealed

    def _check_candidate(self, pointer):
        """Item 7's two checks on the staged version. The first one never ends with 0 before a release:
        a sound version gives 2 and names R0 (release status) as the only check that failed."""
        from utils.dataset_release import read_pointer_identity
        root, folder, ws = stream_home(self.ws), self.ws.runs_dir, self.ws
        rc, said = self._ask("check", folder, [
            sys.executable, VERIFY_SCRIPT, "--release-safe", "--manifest", str(pointer),
            "--alias", os.path.join(root, read_pointer_identity(pointer).filename)])
        failed = re.findall(r"^    - \[([A-Z0-9]+)\]", said, re.M)
        self._answered("check", rc, rc == 0 or (rc in (1, 2) and bool(failed)))
        if rc not in (0, 2) or failed not in ([], ["R0"]) or (rc == 2 and not failed):
            raise self._refused_by("check", "CHECK_FAILED", "the check of the staged version failed: "
                                   + (", ".join(failed) or self._exit(rc)))
        rc, said = self._ask("preview", folder, [
            sys.executable, PREVIEW_SCRIPT, "--pre-release", "--dry-run", "--pool-source", "sealed",
            "--dataset-pointer", str(pointer), "--sealed-ledger", ws.ledger, "--pool-grades", ws.grades,
            "--sealed-arm", f"step6_k{self.primary_k}", "--outcome-known-log", ws.known_log])
        # its answers are fixed words in capitals on the last line; a Python error is none
        self._answered("preview", rc, rc == 0 or (rc in (1, 2, 99) and re.search(
            r"^[A-Z][A-Z ,_]*\Z", said.strip(), re.M) is not None))
        if rc != 0:
            raise self._refused_by("check", "CHECK_FAILED", "the check before the grade failed: "
                                   + (re.sub(r"[^A-Z ,_]", "", said.strip().splitlines()[-1]) if said.strip()
                                      else self._exit(rc)))
        standing_over(ws, "refused:check")

    def _judge(self, cdir, ctx):
        """Chapter 13's diagnosis and trigger decision on the staged version, checked before its
        release (in practice the coordinator's advance asks the same check_grade)."""
        import pool_contract as PC
        res, err = read_json(os.path.join(cdir, "c13_result.json"))
        bad = ("c13_result_malformed", {"error": err}) if res is None else \
            check_grade(ctx, res, self.ws, workspace_pending=bool(self._pending_in_workspace()))
        if bad:
            if bad[0] == "c13_error":
                self._once_more(cdir, "grade")
            self._terminal(cdir, ctx, STOPPED, bad[0], detail=bad[1])
            return False
        if res["sealed"].get("predecessor_not_found"):      # the grader could not tell which draws are new
            self._once_more(cdir, "grade")
            self._terminal(cdir, ctx, STOPPED, "predecessor_not_found")
            return False
        exp = ctx["expected_seal"]
        g = real_seal_grade(ctx, self.ws, res["sealed"])[0]
        if g is not None and g.get("state") == "PENDING":
            self._tell("LOOP_SEALED_DRAW_ABSENT", "The draw a pool was sealed for is not in the new version; the "
                       "grade stays pending and the loop carries on.", ctx, target=exp["target"], state="PENDING")
        if (g is not None and g.get("state") == PC.ERROR_SEAL_UNPROVEN
                and "the outcome-known log cannot be read" in str(g.get("reason"))
                and PC.OutcomeKnown(self.ws.known_log).error is None):
            self._once_more(cdir, "grade")          # it can be read again: this version is graded again
            self._terminal(cdir, ctx, STOPPED, "outcome_known_log_unreadable")
            return False
        return True

    def _release_version(self, cdir, ctx):
        """After check, grade and judge, before anything reads the version. A second call finds the
        release done and changes nothing."""
        from scripts.make_loop_workspace import stage_release
        SR = stage_release()
        ds, wsha = ctx["dataset"], ctx["watched_pointer"]["sha256"]
        lines = SR._release_lines(SR.stream_paths(self.ws.real.root)["release"])
        asked = not any(x.get("phase") == "released" and x.get("sha256") == ds["sha256"] for x in lines)
        if asked:
            try:
                self._release_program("release", cdir, "--release")
            except Waiting as w:        # it waits for a grade, and not for its delay: the version is graded again, once
                if any(x in str(w) for x in (
                        "no grade line made against", "grade state not settled against",        # item 24 off, then on
                        "grade still waiting for", "seal needs grading first", "checked final grade exists")):
                    self._once_more(cdir, "grade")
                raise
        if sha256_file(self.ws.watch_pointer) != wsha:
            raise self._refused_by("pointer", "RELEASE_NOT_SEEN", "the release pointer does not name the graded version")
        standing_over(self.ws, "refused:pointer")
        if note_version(self.ws, ds["version_id"], ds["sha256"], wsha) and asked:
            self.out(f"[LOOP] {ctx['cycle_id']} released {ds['version_id']}")

    def _too_late(self, ctx):
        """The next draw's time has come (the committed draw times; no earlier entry close is
        written down anywhere): no pool is sealed for it any more."""
        return self._seconds_left(ctx) <= 0

    def _seconds_left(self, ctx, stamp=None):
        """From now (or from this time) to the entry close of the draw to seal."""
        import pool_contract as PC
        from utils.draw_source_decide import scheduled_epoch
        close = scheduled_epoch(PC.draw_key(ctx["target_draw"]), self._scraper_settings().schedule)
        return close - PC.parse_utc(stamp or PC.utc_now_z()).timestamp()

    def _limit_step6(self, ctx, hook):
        """Real mode, right before Step 6: it gets no more time than is left, through WATCHER's own limit
        for a step. False: none is left. (WATCHER looks at the limit when the step prints a line; a
        silent step is ended by the hook a second after the draw time.)"""
        if real_of(self.ws) is None:
            return True
        cfg, left = self.watcher.config, self._seconds_left(ctx) / 60
        if self._step6_minutes is None:
            self._step6_minutes = cfg.get_step_timeout_minutes(6)
        own = self._step6_minutes
        cfg.step_timeout_overrides = {**(cfg.step_timeout_overrides or {}), 6: min(own, left) if own > 0 else left}
        hook.ends_at = time.monotonic() + left * 60 + 1
        return left > 0

    def _sealed_late(self, ctx, sc):
        """The finished seal's own time (its receipt) against the entry close, as item 18 judges it."""
        import pool_contract as PC
        times = PC.read_receipts(self.ws.receipts)
        return any(self._seconds_left(ctx, times[(v["ledger_line"], v["line_sha256"])]) <= 0
                   for lines in sc["arms"].values() for v in lines)

    def _step6_config_path(self):
        man, _ = read_json(os.path.join(self.ws.root, "agent_manifests", "prediction.json"))
        cfg = ((man or {}).get("default_params") or {}).get("config") \
            or "reinforcement_engine_config.json"
        return os.path.join(self.ws.root, cfg)

    def _params(self, ctx):
        ck = ctx["training_checkpoint"]
        p = {"lottery_history": ctx["dataset"]["path"],
             "seal_pool_ledger": ctx["stream"]["sealed_ledger"],
             "target_date": ctx["target_draw"]["date"],
             "target_session": ctx["target_draw"]["session"],
             "seal_k": list(ctx["seal_k"]),
             "survivor_source": "scored", "survivors_scored": ck["scored"]["path"],
             "models_dir": os.path.dirname(ck["sidecar"]["path"]),
             "diagnostics_level": LOOP_DIAGNOSTICS_LEVEL}
        # [ITEM6 sync] Beta R3 Q4: the workspace's explicit local-only execution set (lane D marker,
        # PROBE_OFFLINE_D W-3). WATCHER reads it as a Step 1 declared key when it freezes the set
        # (agents/watcher_agent.py _ensure_execution_set); a step whose manifest does not declare it
        # drops it from argv. Absent from the marker: nothing added.
        esn = (self.ws.marker or {}).get("execution_set_nodes")
        if esn:
            p["execution_set_nodes"] = esn
        h = ctx["histories"]
        if h.get("mode") == "pinned":
            p.update(train_history=h["train"]["path"], holdout_history=h["holdout"]["path"],
                     lottery_data=h["train"]["path"])
        apply = (self.ws.marker or {}).get("practice", {}).get("step2_apply")
        if apply is not None:
            p["step2_apply"] = apply
        return p

    # ----------------------------------------------------------- phases ----
    def grade(self, cdir, ctx):
        argv = grade_argv(ctx, cdir, self.c13_cmd)
        db = os.path.join(self.ws.root, "prng_analysis.db")
        if C13_FLAG_WRITE_BACK in argv and os.path.lexists(db) and (_real(db) != db or os.lstat(db).st_nlink != 1):
            return "c13_database_outside", {"path": db, "detail": "the database of the sealed write-back is a "
                                                                  "link or lies outside this workspace"}
        if self.ws.real is not None and os.path.isfile(os.path.join(cdir, "grade_call.json")):
            argv.append(C13_FLAG_RETRY)         # the grade of this cycle was cut: Chapter 13 finishes it
        write_json_atomic(os.path.join(cdir, "grade_call.json"),
                          {"argv": argv, "argv_sha256": sha256_obj(argv), "no_llm": True,
                           "time_utc": utc_now()})
        rc = self._run_child(cdir, "c13", "grade", argv, "c13_stdout.log", "ab")
        if isinstance(rc, str):
            return "c13_launch_failed", {"error": rc}
        if rc != 0:
            return "c13_rc", {"rc": rc}
        return None

    def _run_child(self, folder, kind, step, argv, log_name, log_mode):
        """One child, journalled and waited for. Its exit code, or the error's name (never started)."""
        if self.ws.real is not None and self._halted():
            raise Waiting("halt")
        self._hung = None
        seconds = self._child_seconds(step)         # it reads the scraper's config: before anything is started
        # the looks outside a cycle (status, check) have no journal: they come at every poll and change nothing
        j = None if folder == self.ws.runs_dir and step != "release" else ChildJournal(os.path.join(folder, "children.jsonl"))
        key = j and j.intent(kind, step, argv)
        log = open(os.path.join(folder, log_name), log_mode)
        p = None
        try:
            try:
                p = subprocess.Popen(argv, cwd=self.ws.root, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True,
                                     close_fds=True)
            except OSError as e:
                if j:
                    j.launch_failed(key, type(e).__name__)
                return type(e).__name__
            if j:
                j.started(key, p.pid)
            try:
                rc = p.wait(seconds)
            except subprocess.TimeoutExpired:
                rc, by_loop = self._end_child(j, p, step)
                if by_loop:
                    self._hung = step
                    self.out(f"[LOOP] the {step} program did not end in its time; the loop ended it")
            if j:
                j.ended(key, rc)
        except Exception:                   # an error of the loop's own after the start leaves no program behind
            if real_of(self.ws) is not None and p is not None and p.returncode is None:
                self._end_child(j, p, step)
            raise
        finally:
            log.close()
        return rc

    def _end_child(self, j, p, step):
        """Ends this very child and its group and takes its exit code: (code, whether the loop ended it)."""
        hook = StepHook(j)
        hook._end(p.pid, proc_start_time(p.pid))
        try:
            return p.wait(CHILD_END_SECONDS), hook.ended_by_loop
        except subprocess.TimeoutExpired:
            raise self._refused_by("child", "CHILD_STILL_RUNNING", (
                f"the {step} program (pid {p.pid}) could not be ended and still runs")) from None

    def _child_seconds(self, step):
        """Real mode: how long one of the short programs may take. WATCHER's own limit for a child
        (agents/watcher_agent.py step_timeout_minutes), and never past the next midday's draw time, as at Step 6."""
        if real_of(self.ws) is None:
            return None
        import pool_contract as PC
        from utils.draw_source_decide import scheduled_epoch
        now, schedule = PC.parse_utc(PC.utc_now_z()), self._scraper_settings().schedule
        left = min(x for x in (scheduled_epoch(((now + timedelta(days=n)).date().isoformat(), "midday"), schedule)
                               - now.timestamp() for n in (-1, 0, 1, 2)) if x > 0) + 1
        own = self.watcher.config.get_step_timeout_minutes(step) * 60
        return min(own, left) if own > 0 else left

    def _exit(self, rc):
        return f"exit {rc}" if self._hung is None else "it did not end in its time and the loop ended it"

    def grade_practice_candidate(self, candidate):
        """Pin and grade the next cycle without dispatching its learner."""
        self.start("practice_grade")
        try:
            self._halted()
            latest = self.latest()
            what, phase = self.reconcile(latest)
            if what == "stop":
                advice = PRACTICE_GRADE_RECOVERY if phase in PRACTICE_RECOVERY_REASONS else "operator decides"
                raise LoopRefusal("PRACTICE_GRADE_INTERRUPTED", f"{latest}: {phase}; {advice}")
            if what == "resume":
                ctx, _ = read_json(Path(latest) / "context.json")
                if ctx.get("practice_request") != self.practice_request or phase not in ("grade", "decide"):
                    raise LoopRefusal("PRACTICE_GRADE_STATE", f"{latest}: {phase}")
                self._freeze(ctx)
                if phase == "decide":
                    return latest, ctx
            else:
                self.pool_size = effective_step6_pool_size(self._step6_config_path())
                self.seal_k = validate_seal_k(self.seal_k_arg, self.primary_k, self.pool_size)
                self.c13_iface = c13_interface(self.ws, self.c13_cmd)
                if not (self.c13_iface["result_json"] and self.c13_iface["audit_only"]):
                    raise LoopRefusal("PRACTICE_AUDIT_REQUIRED",
                                      "Chapter 13 must support results and audit-only requests")
                if self.fixture:
                    load_fixture(self.fixture)
                latest, ctx = self.pin(candidate=candidate)
                if latest in ("wait", "stop"):
                    raise LoopRefusal("PRACTICE_GRADE_STATE", ctx)
                self._freeze(ctx)
            bad = self.grade(latest, ctx)
            if bad:
                what, phase = self.reconcile(latest)
                if (what, phase) == ("stop", "grade_without_decision"):
                    raise LoopRefusal("PRACTICE_GRADE_INTERRUPTED",
                                      f"{latest}: {phase}; {PRACTICE_GRADE_RECOVERY}")
                raise LoopRefusal("PRACTICE_GRADE_FAILED", f"{latest}: {bad}")
            return latest, ctx
        finally:
            self.claim.release()

    def _prior_rejected_regime(self, cdir):
        """The newest earlier regime request, if a person rejected it. A note for a person, worked
        out once, when the proposal is written. REGIME_PREV_UNKNOWN when an older cycle folder that
        could answer is missing or damaged."""
        here = os.path.basename(cdir)
        want = int(here.split("_")[1])
        for d in reversed(_cycle_dirs(self.ws)):
            if d.name >= here:
                continue
            want -= 1
            cy, _ = read_json(d / "cycle.json")
            if not d.name.startswith(f"cyc_{want:05d}_") or not isinstance(cy, dict):
                return REGIME_PREV_UNKNOWN
            if cy.get("state") == ABANDONED_BEFORE_GRADE:
                continue
            dec, _ = read_json(d / "decision.json")
            if not isinstance(dec, dict) or dec.get("decision_sha256") != sha256_obj(
                    {k: v for k, v in dec.items() if k != "decision_sha256"}):
                return REGIME_PREV_UNKNOWN
            if dec.get("regime_search") is None:
                continue
            ap, _ = read_json(d / "approval.json")
            state = ap.get("state") if isinstance(ap, dict) else None
            if state == A_REJECTED:
                return {"cycle_id": d.name, "request_id": dec.get("request_id")}
            return None if state in (A_STALE, A_APPROVED_COMPLETE, A_FAILED, A_INTERRUPTED) else REGIME_PREV_UNKNOWN
        return None if want == 1 else REGIME_PREV_UNKNOWN

    def _regime_result_audit_conflict(self, cdir, res):
        audit_path = os.path.join(cdir, "c13_request_audit_only.json")
        audit, digest = read_owned_json(audit_path)
        if not isinstance(audit, dict):
            return None
        trig = audit.get("evaluation") if isinstance(audit.get("evaluation"), dict) else {}
        audit_regime = (audit.get("action_requested") == "full_pipeline"
                        or audit.get("steps_requested") == list(FULL_REPLAY_STEPS)
                        or trig.get("trigger_type") == "regime_shift")
        if not audit_regime:
            return None
        res_steps = res.get("result", {}).get("steps") if isinstance(res.get("result"), dict) else None
        res_trig = res_steps.get("triggers") if isinstance(res_steps, dict) else None
        return {
            "reason": "REGIME_RESULT_AUDIT_CONFLICT",
            "audit_request_id": audit.get("request_id"),
            "audit_sha256": digest,
            "audit_action": audit.get("action_requested"),
            "audit_trigger_type": trig.get("trigger_type"),
            "result_outcome": res.get("outcome"),
            "result_trigger_type": res_trig.get("trigger_type") if isinstance(res_trig, dict) else None,
            "result_action": res_trig.get("action") if isinstance(res_trig, dict) else None,
        }

    @staticmethod
    def _regime_action_hint(cycle_id, request_id):
        """Two commands, each one whole line that runs as copied in the workspace folder."""
        cmd = f"PYTHONPATH=. {shlex.quote(sys.executable)} agents/watcher_agent.py"
        return ("A rejection can stop the loop for good: if the next draw is out before the seal of "
                "a rejected request is finished, every new start is refused.\n"
                "Do not reject while the loop is stopped by a stop switch, or when the seal cannot be "
                "finished before the next draw is out. Leave the request waiting.\n"
                "To reject the request, run this line in the workspace folder, then start --loop "
                "again with the same options as before:\n"
                f"{cmd} --reject-loop {cycle_id} --request-id {request_id}\n"
                "The loop must print this cycle as COMPLETE before the next draw is out. If it does "
                "not, start nothing and show the cycle to the operator.\n"
                "Once the next draw is out, do not use the reject line. If the request still waits, "
                "use this line. It marks the request stale; that draw is not counted:\n"
                f"{cmd} --approve-loop {cycle_id} --request-id {request_id}\n"
                "Then start --loop again with the same options as before.\n"
                "If this line is refused because watcher_policies.json changed or was switched off, "
                "put the file back exactly as it was and run this line again. Not the reject line.\n"
                "If it is refused because of a stop switch, leave the request waiting. Who may lift "
                "a stop stands in docs/WATCHER_HALT_RUNBOOK.md.")

    @staticmethod
    def _regime_prev_tag(dec):
        reg = dec.get("regime_search") if isinstance(dec, dict) else None
        prev = reg.get("previous_rejected") if isinstance(reg, dict) else None
        if isinstance(prev, dict):
            return f" (replaces rejected {prev.get('cycle_id')} {prev.get('request_id')})"
        if prev is not None:
            return (" (an earlier rejected request: unknown, an older cycle folder is missing "
                    "or damaged)")
        return ""

    def _regime_waiting_msg(self, cycle_id, request_id, dec=None, *, steps=None):
        head = (f"[LOOP] {cycle_id} WAITING_APPROVAL request {request_id} steps {steps}"
                if steps is not None else f"{cycle_id} request {request_id}")
        return f"{head}{self._regime_prev_tag(dec)}\n{self._regime_action_hint(cycle_id, request_id)}"

    def _regime_hold(self, policy):
        """Why no proposal can be made at this moment, or None."""
        if replay_regime_policy(self.ws) != policy:
            return "REGIME_POLICY_CHANGED"
        if self.ws.marker.get("execution_set_nodes") not in ("localhost", ["localhost"]):
            return "REGIME_EXECUTION_SET"
        return None

    def _replay_decision(self, cdir, ctx, res, result_sha, *, saved=None, check_policy=True,
                         emit_notice=False):
        """The enabled replay decision from its cycle-owned evidence. `saved` is the decision being
        checked again: what was true only at the moment of decision (the hold, the link to an
        earlier rejection) is then taken from it and not looked up a second time."""
        bad = check_grade(ctx, res, self.ws, workspace_pending=bool(self._pending_in_workspace()))
        if bad:
            raise LoopRefusal(bad[0], "Chapter 13 evidence does not match the replay cycle")
        trigger = regime_trigger(ctx, res)
        fx = ctx.get("fixture")
        req = fixture_request(fx["pinned_path"] if fx else None, ctx["graded_draw"])
        if fx and sha256_file(fx["pinned_path"]) != fx["sha256"]:
            raise LoopRefusal("fixture_changed")

        rebuild = (ctx.get("gate") or {}).get("rebuild")
        if trigger and (req is not None or rebuild):
            raise LoopRefusal("REGIME_REQUEST_CONFLICT", "a gate or fixture request also matched")
        if req is not None and rebuild:
            raise LoopRefusal("gate_rebuild_fixture_conflict")
        if not trigger:
            conflict = self._regime_result_audit_conflict(cdir, res)
            if conflict is not None and emit_notice:
                self.out(f"[LOOP] {ctx['cycle_id']} {conflict['reason']}: "
                         "result and audit disagree on regime; continuing")
            return decide(ctx, res, req, result_sha, regime_conflict=conflict)

        if not regime_grade_eligible(ctx, res):
            raise LoopRefusal("REGIME_GRADE_REQUIRED", "full replay needs a newly counted primary grade")
        policy = ctx["regime_policy"]
        hold = self._regime_hold(policy) if check_policy else None
        if saved is not None:
            if hold:
                raise LoopRefusal(hold, REGIME_HOLDS[hold])
            old = saved.get("regime_not_proposed")
            old = old.get("reason") if isinstance(old, dict) else None
            hold = old if old in ("REGIME_POLICY_CHANGED", "REGIME_EXECUTION_SET") else None
        source_id = regime_audit(self.ws, cdir, ctx, res, trigger)
        histories = ctx.get("histories") or {}
        if hold is None and histories.get("mode") != "pinned":
            hold = "REGIME_HISTORIES_REQUIRED"
        if hold:
            note = {"reason": hold, "detail": REGIME_HOLDS[hold],
                    "source_request_id": source_id,
                    "trigger_type": trigger.get("trigger_type"),
                    "action": trigger.get("action")}
            if emit_notice:
                self.out(f"[LOOP] {ctx['cycle_id']} REGIME_NOT_PROPOSED {hold}: "
                         f"{REGIME_HOLDS[hold]}; sealing [6]")
            return decide(ctx, res, req, result_sha, regime_not_proposed=note)
        for name in ("train", "holdout"):
            h = histories.get(name) or {}
            path = os.path.join(cdir, f"{name}_history.json")
            try:
                valid = h.get("path") == path and _real(path) == path and \
                    sha256_file(path) == h.get("sha256")
            except OSError:
                valid = False
            if not valid:
                raise LoopRefusal("REGIME_HISTORIES_CHANGED", "a pinned replay history changed")
        request_id = sha256_obj({"cycle_id": ctx["cycle_id"], "audit_request_id": source_id})
        intent = {"origin": REGIME_ORIGIN, "source_request_id": source_id, "request_id": request_id,
                  "opened_by_ref": canonical({"cycle_id": ctx["cycle_id"], "request_id": request_id}),
                  "approver": "person", "policy_sha256": policy["sha256"]}
        old = {"previous_rejected": self._prior_rejected_regime(cdir)} if saved is None \
            else saved.get("regime_search")
        if isinstance(old, dict) and old.get("previous_rejected") is not None:
            intent["previous_rejected"] = old["previous_rejected"]
        return decide(ctx, res, req, result_sha, regime=intent)

    def check_and_decide(self, cdir, ctx):
        rp = os.path.join(cdir, "c13_result.json")
        if ctx.get("regime_policy"):
            res, res_sha = self._c13_or_refuse(cdir)
            try:
                dec = self._replay_decision(cdir, ctx, res, res_sha,
                                            check_policy=True, emit_notice=True)
            except LoopRefusal as e:
                self._write_grade_check(cdir, res, (e.code, e.detail))
                return self._terminal(cdir, ctx, STOPPED, e.code, detail=e.detail)
            self._write_grade_check(cdir, res, None)
            write_json_atomic(os.path.join(cdir, "decision.json"), dec)
            return None
        res, err = read_json(rp)
        if res is None:
            return self._terminal(cdir, ctx, STOPPED, "c13_result_malformed", error=err)
        res_sha = sha256_file(rp)
        bad = check_grade(ctx, res, self.ws, workspace_pending=bool(self._pending_in_workspace()))
        self._write_grade_check(cdir, res, bad)
        if bad:
            return self._terminal(cdir, ctx, STOPPED, bad[0], detail=bad[1])
        fx = ctx.get("fixture")
        try:
            req = fixture_request(fx["pinned_path"] if fx else None, ctx["graded_draw"])
        except LoopRefusal as e:
            # attack s26c B1: a refused list stops the cycle; no decision, no pending.json, no step
            return self._terminal(cdir, ctx, STOPPED, e.code, detail=e.detail)
        if fx and sha256_file(fx["pinned_path"]) != fx["sha256"]:
            return self._terminal(cdir, ctx, STOPPED, "fixture_changed")
        if req is not None and (ctx.get("gate") or {}).get("rebuild"):
            # [ITEM7 U3] a gate rebuild and an approval request in one cycle: neither runs
            return self._terminal(cdir, ctx, STOPPED, "gate_rebuild_fixture_conflict")
        dec = decide(ctx, res, req, res_sha)
        write_json_atomic(os.path.join(cdir, "decision.json"), dec)
        return None

    def _write_grade_check(self, cdir, res, bad):
        res = res if isinstance(res, dict) else {}
        sg = res.get("sealed") if isinstance(res.get("sealed"), dict) else {}
        write_json_atomic(os.path.join(cdir, "grade_check.json"),
                          {"ok": bad is None, "reason": bad[0] if bad else None,
                           "detail": bad[1] if bad else None, "outcome": res.get("outcome"),
                           "due_grade": sg.get("due_grade")})

    def write_pending(self, cdir, ctx):
        dec = self._read_or_refuse(cdir, "decision.json")
        if self._decision_refused(cdir, ctx, dec):         # attack s26e R1 (resume 'pending')
            return None
        body = {"schema": SCHEMA_PENDING, "request_id": dec["request_id"],
                "cycle_id": ctx["cycle_id"], "steps": dec["steps"],
                "context_sha256": ctx["context_sha256"],
                "decision_sha256": dec["decision_sha256"],
                "origin": dec["origin"] if dec.get("regime_search") else "replay_fixture",
                "created_utc": utc_now()}
        reg = dec.get("regime_search")
        if isinstance(reg, dict) and reg.get("previous_rejected") is not None:
            body["previous_rejected"] = reg["previous_rejected"]
        body["request_sha256"] = sha256_obj(body)
        write_json_atomic(os.path.join(cdir, "pending.json"), body)
        if dec.get("regime_search"):
            self.out(self._regime_waiting_msg(ctx["cycle_id"], body["request_id"], dec,
                                              steps=body["steps"]))
        else:
            self.out(f"[LOOP] {ctx['cycle_id']} WAITING_APPROVAL request {body['request_id']} "
                     f"steps {body['steps']}")
        return body

    def run_steps(self, cdir, ctx, steps, approval=False):
        """run_step(step, ctx.params, _loop=hook) for each step; force_steps covers the list (no
        freshness skip, plan §3.3). Returns (ok, failed_step, rc); rc is Step 6's code when the list ran through."""
        regime = tuple(validate_steps(steps, allow_full=True)) == FULL_REPLAY_STEPS
        if regime and not (approval and self.practice_request):
            return False, 1, REGIME_DISPATCH_UNAVAILABLE
        if self.gate is not None and isinstance(ctx.get("gate"), dict):
            return self._run_steps_gate(cdir, ctx, steps, approval)
        hook = StepHook(ChildJournal(os.path.join(cdir, "children.jsonl")), ws=self.ws)
        cfg = self.watcher.config
        _n1 = getattr(self.watcher, "_n1_record", None)   # [ITEM6 sync] N1 hooks, lane N interface
        if _n1 is not None:
            _n1.set_cycle(ctx["cycle_id"])
            _n1.set_param_sources({k: "loop_context" for k in ctx["params"]})
        cfg.force_steps = set(cfg.force_steps or set()) | set(steps)
        self._freeze(ctx)
        params = dict(ctx["params"])
        if self.practice_request and not approval and list(steps) == [6]:
            params.update(self._watcher_retrain(cdir, ctx))
        rc6, clone = None, None
        if regime:                      # [B236] Steps 1 to 5 in a copy beside the workspace, Step 6 here
            try:
                clone, held, cut = self._regime_clone(cdir, ctx, params)
            except Exception as exc:  # noqa: BLE001 - a rerun that cannot start ends as failed
                self.out(f"[LOOP] {ctx['cycle_id']} the rerun did not start: {type(exc).__name__}: {exc}")
                return False, 1, "regime_not_started"
        for step in steps:
            try:
                if self._halted():
                    return False, step, "halt"
            except LoopRefusal as exc:
                if not approval or exc.code != "PRACTICE_STOP":
                    raise
                self.out(f"[LOOP] {exc.code}: {exc.detail}")
                return False, step, "halt"
            if step == 6:
                st = _ledger_stats(self.ws.ledger)
                if not st["ends_newline"] and self.ws.real is None:
                    # R3 Finding 2: an open tail nobody explains is classified before any seal
                    return False, 6, "open_tail_before_seal"
                write_pre_seal_boundary(cdir, self.ws)
                if not self._limit_step6(ctx, hook):
                    return False, 6, "seal_too_late"
            here = clone if clone and step < 6 else Path(self.ws.root)
            if step == 5 and approval and self.practice_request:
                model_dir = here / "models" / "reinforcement"
                before_step5 = {}
                for path in (model_dir / name for name in ("best_model.meta.json", *MODEL_FILES)):
                    if path.exists():
                        st = path.stat()
                        before_step5[path] = (st.st_ino, st.st_ctime_ns)
            try:
                step_params = dict(params)
                if self.practice_request:
                    if step == 5 and step_params.get("step2_apply") == "on":
                        manifest, _ = read_json(Path(self.ws.root) / "agent_manifests" / "full_scoring.json")
                        config = (((manifest or {}).get("default_params") or {}).get("config")
                                  or "optimal_scorer_config.json")
                        step_params["step2_config"] = os.path.join(here, config)
                    elif step not in (3, 5):
                        step_params.pop("step2_apply", None)
                    if step == 5:                       # [B128 c] the whole training history
                        step_params["training_curves"] = True
                    if clone and step in (3, 5):
                        step_params.update(held)
                        if cut and not (check := cut()):    # [Beta R2 Q3] as agents/retrain_check.py does, right before
                            self.out(f"[LOOP] {ctx['cycle_id']} the rerun's histories are not the approved cut: {check.reason}")
                            return False, step, "regime_histories_changed"
                from agents.retrain_check import _working_in
                place = nullcontext() if here == Path(self.ws.root) else _working_in(self.watcher, self.ws.root, here)
                with place:
                    res = self.watcher.run_step(step, step_params, _loop=hook)
            except LoopRefusal:
                if hook.refusal is None:
                    raise
            if hook.refusal is not None:                  # attack s26e N-c (i): no child started
                return False, step, hook.refusal.code
            rc = STEP6_ENDED if hook.ended_by_loop else _result_rc(res)
            if step == 6 and rc in (0, 3):
                rc6 = rc
                continue
            if rc != 0:
                return False, step, rc
            if step == 5 and approval:
                if self.practice_request:
                    side = model_dir / "best_model.meta.json"
                    metadata, _ = read_json(side)
                    if metadata is None:
                        return False, step, "practice_step5_missing_sidecar"
                    declared = metadata.get("checkpoint_path")
                    outputs = [side]
                    if declared is not None:
                        outputs.append(model_dir / os.path.basename(declared))
                    if any(not p.is_file() or p.is_symlink() or p.stat().st_nlink != 1
                           or (p.stat().st_ino, p.stat().st_ctime_ns) == before_step5.get(p)
                           for p in outputs):
                        return False, step, "practice_step5_stale"
                try:
                    ck = self._regime_back(cdir, ctx, clone) if clone else None
                except (OSError, ValueError, KeyError, LoopRefusal) as exc:
                    self.out(f"[LOOP] {ctx['cycle_id']} the rerun's result was not taken over: {exc}")
                    return False, 5, "regime_not_copied"
                ck = ck or checkpoint_from_step5(
                    self.ws, ctx["cycle_id"],
                    os.path.join(self.ws.root, "survivors_with_scores.json"),
                    os.path.join(self.ws.root, "models", "reinforcement"),
                    practice=bool(self.practice_request))
                params.update(survivors_scored=ck["scored"]["path"],
                              models_dir=os.path.dirname(ck["sidecar"]["path"]))
        return True, None, rc6

    def _regime_clone(self, cdir, ctx, params):
        """[B236] The copy for an approved practice rerun: the committed programs, the workspace's step settings, its
        database, no survivors, and one search opened for this approval. Returns (copy, Steps 3 and 5's histories:
        without the last retrain_swap.holdback_draws draws when WATCHER approves the retrains, else the cycle's; their check)."""
        from agents import retrain_check as C, watcher_agent as WG, watcher_trigger_approval as WA
        from chapter_13_triggers import read_retrain_histories_policy
        from database_system import DistributedPRNGDatabase
        from miner import dataset_authority as DA
        from utils import dataset_histories as H
        import pool_contract as PC
        root, aid = Path(self.ws.root), f"regime-{ctx['cycle_id']}"
        clone, held, cut, frozen = C._clone_path(root, aid), {}, None, DA.get_frozen_dataset()
        C._remove_clone(root, cdir, aid)            # what an earlier try left, by its full name
        raw = (root / WA.POLICY).read_bytes()       # [Beta R1 Q3] read once; the bytes the yes was given on, or no rerun
        if sha256_bytes(raw) != ctx["regime_policy"]["sha256"]:
            raise ValueError(f"{WA.POLICY} changed after the yes; a rerun runs only on the approved settings")
        fold_wal(root / "prng_analysis.db")         # rows a killed writer left in -wal go into the copy too
        C._make_clone(root, clone)
        for path in [*root.glob("agent_manifests/*.json"), root / "prng_analysis.db"]:
            if path.is_file():
                C._copy_checked(path, clone / path.relative_to(root))
        write_bytes_atomic(clone / WA.POLICY, raw)
        (clone / "optuna_studies").mkdir(exist_ok=True)
        policies = json.loads(raw)                  # not readable: no rerun, never one on all draws
        if WA.selected(policies) == "watcher" and read_retrain_histories_policy(settings=policies):
            left, hist = C.held_back(PC.load_rows(frozen.path), policies["retrain_swap"]["holdback_draws"])[0], clone / "regime_histories"
            hist.mkdir()                            # [Beta R2 Q3] not the copy's top folder, where Step 1 writes its own split
            H.build_from_frozen(frozen, str(hist), leave_out_last=left)
            held = dict(zip(("train_history", "holdout_history", "lottery_data"),
                            (str(hist / name) for name in (H.TRAIN_NAME, H.HOLDOUT_NAME, H.TRAIN_NAME))))
            cut = lambda: H.verify_histories(str(hist), frozen.sha256, leave_out_last=left)
        reg = read_json(os.path.join(cdir, "decision.json"))[0]["regime_search"]
        with C._working_in(self.watcher, root, clone):
            final = WG._step1_cli_final_params(self.watcher, ctx["params"], None)
            db, cfg = DistributedPRNGDatabase(), WG.step1_presented_configuration(final, None)
            sel = db.select_step1_search(final.get("prng_type", "java_lcg"),
                                         test_both_modes=bool(final.get("test_both_modes", False)))
            start = int(final.get("seed_start") or 0)
            rec, _ = db.step1_search_ledger().open_search(
                configuration=cfg, range_start=start, range_end_exclusive=start + cfg["chunk_seeds"],
                dataset={"dataset_version_id": frozen.version_id or "", "dataset_sha256": frozen.sha256 or "",
                         "input_manifest_sha256": frozen.manifest_sha256 or "",
                         "dataset_lineage_id": frozen.dataset_lineage_id or ""},
                opened_reason="regime_shift", opened_by_ref=reg["opened_by_ref"],
                repository_commit=ctx.get("repository_commit") or "unknown",
                replaces=sel.search.search_id if sel.search else None, replaces_reason=f"regime_shift {aid}")
        append_jsonl(C._journal(cdir, aid), {"event": "CLONE", "clone": str(clone), "search_id": rec.search_id})
        return clone, held, cut

    def _regime_back(self, cdir, ctx, clone):
        """[B236] After the copy's Step 5: its window, Step 2 settings, database, rows and model go live by item 26's
        own copies and renames, the model's record last, then the checkpoint. The old files stay beside them until the
        seal (_regime_close). The copy is removed."""
        from agents import retrain_check as C
        from utils.step2_config import pin_path_for
        root, aid = Path(self.ws.root), f"regime-{ctx['cycle_id']}"
        score = read_json(clone / "agent_manifests" / "full_scoring.json")[0]["default_params"]  # the one that Step 3 ran with
        names, _ = C._names(clone, "models/reinforcement", "survivors_with_scores.json")
        fold_wal(clone / "prng_analysis.db")
        need = [score["survivors"], score["config"], "optimal_window_config.json", "prng_analysis.db", *names.values()]
        gone = [name for name in need if not (clone / name).is_file()]     # [Beta R1 Q1 b] before the first rename
        if gone:
            raise ValueError(f"the rerun did not leave {', '.join(gone)}; nothing went live")
        pin = str(pin_path_for(score["config"]))    # the Step 2 pin is written only with --step2-config-mode pin
        files = [(name, sha256_file(clone / name)) for name in need[:2] + [pin] * (clone / pin).is_file() + need[2:]]
        old = {name: C._sum(root / name) for name, _ in files}
        append_jsonl(C._journal(cdir, aid), {"event": "COPIES", "files": files, "old": old})
        C._copy_beside(root, clone, files, old)
        C._promote(root, files, old)
        shutil.rmtree(clone)
        own = Path(cdir) / "regime"             # the loop seals from its own copy, as after a retrain
        own.mkdir(exist_ok=True)
        for name in names.values():
            data = (root / name).read_bytes()
            if name == names["sidecar"]:
                data = json.dumps(dict(json.loads(data), checkpoint_path=str(own / Path(names["model"]).name)),
                                  indent=2).encode()
            write_bytes_atomic(own / Path(name).name, data)
        return checkpoint_from_step5(self.ws, ctx["cycle_id"], str(own / Path(names["scored"]).name), str(own),
                                     practice=True)

    def _regime_close(self, cdir, ctx, undo):
        """[B236] undo: a rerun that failed, was stopped or killed before its seal leaves the old files and the old
        checkpoint in place, so that [6] seals with the old model. Always: the copy and the old files beside are gone."""
        from agents import retrain_check as C
        root, aid = Path(self.ws.root), f"regime-{ctx['cycle_id']}"
        if undo:
            copies = [row for row in read_jsonl(C._journal(cdir, aid)) if row.get("event") == "COPIES"]
            from agents import watcher_trigger_approval as WA
            beside = [] if copies else [*root.glob(".*.before"), *root.glob("models/*/.*.before")]
            for j in (*(root / WA.DIRECTORY).glob("swap-*.jsonl"), *Path(self.ws.runs_dir).glob(
                    "*/swap-regime-*.jsonl")) if beside else (): # [s965a] an earlier swap's, not this one's
                left = [] # [Beta R3] only until its REMOVED: a later file of the same name is another swap's
                for row in read_jsonl(j):
                    if row.get("event") == "COPIES":
                        left += [C._beside(root, name, "before") for name, _ in row["files"]]
                    elif row.get("event") == "REMOVED":
                        left = []
                beside = [path for path in beside if path not in left]
            if beside: # [Beta R2] old files beside the live ones: never "put back" unproven
                raise self._record_refused(cdir, C._journal(cdir, aid), FileNotFoundError(
                    f"it has no COPIES line, but {', '.join(sorted(p.name for p in beside))} lie beside the live files; "
                    "nothing was put back"), "approval.json already records that the rerun did not finish")
            for row in copies:
                C._put_back(root, row["files"], row["old"])
            wrong = [(name, was) for row in copies for name, was in row["old"].items() if C._sum(root / name) != was]
            if wrong: # [owner 12-29] PUT_BACK only when every file is there again with its recorded sum
                raise self._record_refused(cdir, root / wrong[0][0], OSError(
                    "not the old file again: " + "; ".join(f"{name}, there was none before, remove it" if was is None else
                                                    f"{name}, its old sha256 is {was}" for name, was in wrong)),
                    "restoration is incomplete; the checkpoint has not yet been checked")
            if sha256_file(self.ws.checkpoint_path) != ctx["training_checkpoint"]["checkpoint_sha256"]:
                write_json_atomic(self.ws.checkpoint_path, {k: v for k, v in ctx["training_checkpoint"].items()
                                                            if k != "checkpoint_sha256"})
            append_jsonl(C._journal(cdir, aid), {"event": "PUT_BACK", "time_utc": utc_now()})
        C._remove_clone(root, cdir, aid)

    def _watcher_retrain(self, cdir, ctx):
        """Before a practice cycle's own Step 6: hand Chapter 13's retrain request to WATCHER's
        approver, which checks, trains and puts live (item 26). Returns the params for the model that is
        live now. Refused or failed: the cycle goes on with the old model, the reason in retrain.json.
        Live, but not copied: the cycle stays unsealed, and the next start copies again, without a training."""
        from agents import watcher_dispatch as WD, watcher_trigger_approval as WA
        from miner import dataset_authority as DA
        root = Path(self.ws.root)
        store = root / WA.DIRECTORY
        by_watcher = WA.selected(WA.load_policy(root / WA.POLICY)) == "watcher"
        dec, _ = read_json(os.path.join(cdir, "decision.json"))
        if dec["steps"] != [6] or not (by_watcher or store.exists()):
            return {}
        note = {}
        try:
            # WATCHER keeps the first set it resolves: this machine only, for Steps 3, 5 and 6.
            blocked = self.watcher._ensure_execution_set(ctx["params"])
            if isinstance(blocked, dict):
                raise ValueError(blocked.get("error"))
            path = self._retrain_request(cdir, ctx, dec, store) if by_watcher else None
            DA.clear_frozen_dataset()       # a Step 6 still owed may belong to an earlier version
            # without a request too: it finishes what a kill cut
            WD._trigger_approval(self.watcher, practice=lambda: self._no_live_counterpart(cdir, store))
            if path is not None:
                row = next((d for d in WA._state(store)["decisions"].values()
                            if d.get("request_path") == str(path)), {})
                note = dict(row.get("launch") or {"outcome": row.get("outcome"), "reason": row.get("reason")},
                            request_path=str(path), request_sha256=sha256_file(path))
        except Exception as exc:  # noqa: BLE001 - no fault of a retrain stops the predictions
            note.update(error=f"{type(exc).__name__}: {exc}")
        finally:
            self._freeze(ctx)
        try:
            note.update(self._adopt_live_model(cdir, ctx, store))
        except Exception as exc:  # noqa: BLE001 - never the old model's seal behind a promotion
            raise LoopRefusal("PROMOTED_MODEL_NOT_COPIED",
                              f"a new model went live, but the loop could not take it over ({type(exc).__name__}: "
                              f"{exc}). {ctx['cycle_id']} is not sealed. Repair what is named here and start the same "
                              "command again: it copies again and trains nothing") from exc
        if note:
            write_json_atomic(os.path.join(cdir, "retrain.json"), dict(note, time_utc=utc_now()))
            self.out(f"[LOOP] {ctx['cycle_id']} retrain: the {'new' if 'model' in note else 'old'} model seals "
                     f"({note.get('error') or note.get('reason') or note.get('outcome')})")
        return self._params(dict(ctx, training_checkpoint=load_checkpoint(self.ws)))

    def _retrain_request(self, cdir, ctx, dec, store):
        """This cycle's one bound request, or None when Chapter 13 asked for no retrain."""
        from agents import watcher_trigger_approval as WA
        for old in (store / "requests").glob("*.json"):
            if ((read_json(old)[0] or {}).get("evidence") or {}).get("cycle_id") == ctx["cycle_id"]:
                return old
        if dec["c13_outcome"] != "pending_approval":
            return None
        ref, result = dec["audit_request_ref"], os.path.join(cdir, "c13_result.json")
        if sha256_file(ref["path"]) != ref["sha256"] or sha256_file(result) != dec["c13_result_sha256"]:
            raise ValueError("Chapter 13's record changed after the decision")
        ask, ds = read_json(ref["path"])[0], ctx["dataset"]
        if ask["steps_requested"] != WA.STEPS:
            return None
        request = {"created_at": WA.now(), "status": "pending", "evaluation": ask["evaluation"],
                   "action_required": ask["action_requested"], "steps_to_run": ask["steps_requested"],
                   "retrain_grade": {"snapshot_pointer": ctx["snapshot_pointer"],
                                     "version_id": ds["version_id"], "dataset_sha256": ds["sha256"],
                                     "target": ctx["graded_draw"]}}
        evidence = WA.grade_reference(ctx["cycle_id"], read_json(result)[0]["sealed"])
        return WA.write_bound(store.parent, request, {"provenance": "loop_trigger", "evidence": evidence},
                              WA.load_policy(store.parent / WA.POLICY))[0]

    def _promotion_to_copy(self, cdir, store):
        """(copy folder, files) of a retrain that went live and that the loop does not have yet, or None."""
        had = {Path(load_checkpoint(self.ws)["sidecar"]["path"]).parent.name,
               *(old.name for old in Path(self.ws.runs_dir).glob("*/swap-*") if old.parent != Path(cdir))}
        went = {row["files"][-1][1]: (Path(cdir) / journal.stem, row["files"]) for journal in store.glob("swap-*.jsonl")
                for row in read_jsonl(journal) if row.get("event") == "PROMOTED"}
        owed = [(copy, files) for copy, files in went.values() if copy.name not in had]
        if not owed:
            return None
        now = sha256_file(Path(self.ws.root) / "models" / "reinforcement" / "best_model.meta.json")
        last = went.get(now, owed[0])       # not among them: the copy's own look at the sums says so
        return last if last in owed else None

    def _no_live_counterpart(self, cdir, store):
        """Why a new model could not be compared with the model that seals, or None. An empty live folder
        is no first deployment here: the loop always has a model."""
        root = Path(self.ws.root)
        live = root / "models" / "reinforcement"
        try:
            owed = self._promotion_to_copy(cdir, store)
            if owed and owed[1][-1][1] == sha256_file(live / "best_model.meta.json"):
                return None         # live, and the loop takes it over before this cycle's seal
            ck = load_checkpoint(self.ws)
            seals, record = (json.loads(Path(path).read_bytes()) for path in (
                ck["sidecar"]["path"], live / "best_model.meta.json"))
            model = live / os.path.basename(record["checkpoint_path"])
            if (dict(record, checkpoint_path=None) == dict(seals, checkpoint_path=None)
                    and sha256_file(model) == ck["model"]["sha256"]
                    and sha256_file(root / "survivors_with_scores.json") == ck["scored"]["sha256"]):
                return None
            why = "another model stands there"
        except Exception as exc:  # noqa: BLE001 - what cannot be verified is refused
            why = f"{type(exc).__name__}: {exc}"
        return (f"the model that seals does not stand in the live folder ({why}), so a new model could not be "
                "compared with it. Nothing was trained; the present model goes on sealing")

    def _adopt_live_model(self, cdir, ctx, store):
        """The loop seals from its own copy, which a later going live cannot change under it."""
        root, owed = Path(self.ws.root), self._promotion_to_copy(cdir, store)
        if owed is None:
            return {}
        from agents.retrain_check import JUDGED
        copy, files = owed[0], [entry for entry in owed[1] if not entry[0].startswith(f"{JUDGED}/")]   # of a pair:
        copy.mkdir(exist_ok=True)                   # its operational model only, never the judged reference
        for name, want in files:
            data = (root / name).read_bytes()
            if sha256_bytes(data) != want:
                raise ValueError(f"{name} is not the file that went live")
            if name == files[-1][0]:
                model, side = copy / os.path.basename(files[0][0]), json.loads(data)
                if (side.get("step5_identity") or {}).get("checkpoint_sha256") != files[0][1]:
                    raise ValueError(f"{files[0][0]} is not the model that its record names")
                data = json.dumps(dict(side, checkpoint_path=str(model)), indent=2).encode()
            write_bytes_atomic(copy / os.path.basename(name), data)
        record_cooldown(self.ws, ctx["cycle_id"])       # first: a kill here repeats both
        ck = checkpoint_from_step5(self.ws, ctx["cycle_id"], copy / os.path.basename(files[-2][0]),
                                   str(copy), practice=True)
        return dict(model=ck["model"], sidecar=ck["sidecar"], live_record_sha256=files[-1][1])

    def _run_steps_gate(self, cdir, ctx, steps, approval=False):
        """[ITEM7 U3] run_steps in gate mode (--loop-gate-settings). Differences from run_steps:
          - per-step params overlay from the context's gate block (Step 3 config/step2_apply, Step 5
            step2_config/step2_apply; Step 6 nothing), N1 source gate:<decision_id> for those keys,
            and N1 gate launch mode (intent row before Popen, lock timeout refuses);
          - a gate rebuild cycle (3, 5, 6): STAGING_CLAIM before Step 3, Step 3 and Step 5 outputs
            staged, COMMITTED after Step 5 (agents/walk_forward_gate_apply.loop_after_step), Step 6
            on the committed checkpoint. A failure or STOP before COMMITTED aborts the change (live
            untouched) and the cycle continues with Step 6 on the live checkpoint (q6: the loop
            keeps predicting)."""
        from agents import walk_forward_gate_apply as GA
        from agents import walk_forward_gate_io as GIO
        g = ctx["gate"]
        paths, gcfg = self.gate["paths"], self.gate["cfg"]
        jpath = os.path.join(cdir, "children.jsonl")
        hook = StepHook(ChildJournal(jpath), ws=self.ws)
        cfg = self.watcher.config
        _n1 = getattr(self.watcher, "_n1_record", None)
        base_src = {k: "loop_context" for k in ctx["params"]}
        if _n1 is not None:
            _n1.set_cycle(ctx["cycle_id"])
            _n1.set_param_sources(base_src)
        cfg.force_steps = set(cfg.force_steps or set()) | set(steps)
        self._freeze(ctx)
        params = dict(ctx["params"])
        gate_keys = set()
        rt = None
        self._gate_rt = None
        if g.get("rebuild") and list(steps) == GATE_REBUILD_STEPS:
            rt = {"decision_id": g["decision_id"], "cycle_id": ctx["cycle_id"],
                  "checkpoint": ctx["training_checkpoint"], "workspace": self.ws.root,
                  "children_path": jpath,
                  "n1_path": str(_n1.path) if _n1 is not None else None,
                  "histories": ctx.get("histories"),
                  "cooldown_reset": lambda: record_cooldown(self.ws, ctx["cycle_id"])}
            self._gate_rt = rt
            try:
                GA.loop_after_step(self.ws, paths, gcfg, rt, 0, {"rc": 0})
            except GIO.GateError as e:
                rt["aborted"] = e.code
        rc6 = None
        try:
            if _n1 is not None and g.get("n1_source"):
                _n1.set_gate_launch(g["decision_id"])
            for step in steps:
                if rt is not None and rt.get("aborted") and not rt.get("n1_fallback"):
                    # change aborted before commit: predict on live; N1 names the generation in
                    # force (or none), never the aborted decision
                    rt["n1_fallback"] = True
                    act_d = g.get("active_decision_id")
                    if _n1 is not None:
                        _n1.set_gate_launch(act_d)
                    g = dict(g, n1_source=f"gate:{act_d}" if act_d else None)
                    gate_keys = set()
                if rt is not None and rt.get("aborted") and step in (3, 5):
                    continue
                if self._halted():
                    if rt is not None and step in (3, 5) and not rt.get("aborted"):
                        self._gate_abort(rt, step, "halt")
                    return False, step, "halt"
                sp = dict(params)
                overlay = {}
                if not (rt is not None and rt.get("aborted")):
                    overlay = dict((g.get("step_params") or {}).get(str(step)) or {})
                sp.update(overlay)
                if _n1 is not None:
                    src = dict(base_src)
                    src.update({k: g["n1_source"] for k in set(overlay) | gate_keys
                                if g.get("n1_source")})
                    _n1.set_param_sources(src)
                if step == 6:
                    st = _ledger_stats(self.ws.ledger)
                    if not st["ends_newline"]:
                        return False, 6, "open_tail_before_seal"
                    write_pre_seal_boundary(cdir, self.ws)
                    if not self._limit_step6(ctx, hook):
                        return False, 6, "seal_too_late"
                elif real_of(self.ws) is not None and cfg.get_step_timeout_minutes(step) > 0:
                    hook.ends_at = time.monotonic() + cfg.get_step_timeout_minutes(step) * 60 + 1
                try:
                    res = self.watcher.run_step(step, sp, _loop=hook)
                except LoopRefusal:
                    if hook.refusal is None:
                        raise
                if hook.refusal is not None:
                    code = hook.refusal.code
                    if rt is not None and step in (3, 5) and not rt.get("aborted"):
                        self._gate_abort(rt, step, code)
                        hook.refusal = None
                        continue
                    return False, step, code
                rc = STEP6_ENDED if hook.ended_by_loop else _result_rc(res)
                if step == 6 and rc in (0, 3):
                    rc6 = rc
                    continue
                if rc != 0:
                    if rt is not None and step in (3, 5) and not rt.get("aborted"):
                        self._gate_abort(rt, step, rc)
                        continue
                    return False, step, rc
                if rt is not None and step in (3, 5) and not rt.get("aborted"):
                    try:
                        GA.loop_after_step(self.ws, paths, gcfg, rt, step, {"rc": 0})
                    except GIO.GateError as e:
                        if rt.get("state") in ("FAILED", "ABORTED"):
                            rt["aborted"] = e.code
                            continue
                        return False, step, e.code       # after COMMITTED: reconcile redoes it
                    upd = rt.get("params_update") or {}
                    params.update(upd)
                    gate_keys |= set(upd)
                elif step == 5 and approval:
                    ck = checkpoint_from_step5(
                        self.ws, ctx["cycle_id"],
                        os.path.join(self.ws.root, "survivors_with_scores.json"),
                        os.path.join(self.ws.root, "models", "reinforcement"))
                    params.update(survivors_scored=ck["scored"]["path"],
                                  models_dir=os.path.dirname(ck["sidecar"]["path"]))
        finally:
            if _n1 is not None:
                _n1.set_gate_launch(None)
            if rt is not None:
                self._gate_runtime_record(cdir, rt)
        return True, None, rc6

    def _gate_abort(self, rt, step, why):
        from agents import walk_forward_gate_apply as GA
        from agents import walk_forward_gate_io as GIO
        try:
            GA.loop_after_step(self.ws, self.gate["paths"], self.gate["cfg"], rt, step,
                               {"rc": why})
        except GIO.GateError as e:
            rt["aborted"] = e.code
        rt.setdefault("aborted", f"step{step}:{why}")

    def _gate_runtime_record(self, cdir, rt):
        keep = {k: rt.get(k) for k in ("decision_id", "cycle_id", "state", "aborted",
                                       "staging_dir", "dispatched_argv_sha256",
                                       "restored_after_step3")}
        keep["committed_checkpoint_sha256"] = (rt.get("committed_checkpoint") or {}).get(
            "sidecar", {}).get("sha256")
        try:
            write_json_atomic(os.path.join(cdir, "gate_runtime.json"), keep)
        except OSError:
            pass

    def _gate_readback(self, cdir, ctx, sc, why):
        """[ITEM7 U3] The first eligible seal after COMMITTED decides CONFIRMED or FAILED
        (agents/walk_forward_gate_apply.loop_readback). A FAILED readback stops the cycle (the
        seal is not counted) and sets the gate STOP."""
        from agents import walk_forward_gate_apply as GA
        from agents import walk_forward_gate_io as GIO
        g = ctx.get("gate") or {}
        if g.get("uncounted") and not why:
            # [s99f P-7] a cycle on a generation whose readback FAILED: its seal is not counted
            # (plan v3 B.10), until the owner's rollback or a new commit
            return "gate_generation_readback_failed"
        rt = getattr(self, "_gate_rt", None) or {}
        did = g.get("confirm") or (rt.get("decision_id") if rt.get("state") == "COMMITTED"
                                   else None)
        if not did or sc.get("class") != SEALED:
            return why
        try:
            res = GA.loop_readback(self.ws, self.gate["paths"], self.gate["cfg"],
                                   {"confirm": did, "cycle_id": ctx["cycle_id"]}, sc["arms"])
        except GIO.GateError as e:
            return why or e.code.lower()
        try:
            write_json_atomic(os.path.join(cdir, "gate_readback.json"), res)
        except OSError:
            pass
        if res.get("state") == "FAILED" and not why:
            return "gate_readback_mismatch"
        return why

    def readback(self, cdir, ctx, rc6=0, *, recovering=False, steps=(6,)):
        """After Step 6: the seal class, the w2 input and the logged Step 6 argv (L17)."""
        bnd, _ = self._cycle_read(cdir, "pre_seal.json")
        sc = seal_class(self.ws, ctx, bnd)
        if sc["class"] not in (SEALED, SEALED_ABSTAINED):
            return sc, ("partial_seal" if sc["class"] == PARTIAL_SEAL else
                        "readback_mismatch" if sc["class"] == FOREIGN_SEAL else "step_failed")
        if rc6 == 3 and sc["class"] != SEALED_ABSTAINED:
            return sc, "step_failed"       # exit 3 is an abstention only with abstain records
        events = [e for e in child_states(os.path.join(cdir, "children.jsonl")).values()
                  if e.get("kind") == "step"]
        st6 = [e for e in events if e.get("step") == 6]
        if not st6 or argv_seal_k(st6[-1].get("argv") or []) != [str(k) for k in ctx["seal_k"]]:
            return sc, "seal_k_argv_mismatch"
        if self.practice_request:
            latest = {event["step"]: event for event in events}
            accepted_rc6 = (0, 3) if sc["class"] == SEALED_ABSTAINED else (0,)
            final = latest[6]
            # Reconcile has already excluded live and unknown children. A durable,
            # bound seal can outlive the journal writer after the Step 6 child exits.
            recovered_seal = recovering and final["state"] == "dead"
            if (any(latest.get(step, {}).get("state") != "ended" or latest[step].get("rc") != 0
                    for step in steps[:-1])
                    or not (recovered_seal or
                            (final["state"] == "ended" and final.get("rc") in accepted_rc6))):
                return sc, "practice_step_exit_unproven"
            ck = load_checkpoint(self.ws)
            if 5 in steps and ck.get("cycle_id") != ctx["cycle_id"]:
                return sc, "practice_checkpoint_unbound"
        else:
            ck, _ = read_json(self.ws.checkpoint_path)
        for a, v in sc["arms"].items():
            w2 = v[0].get("w2_input") or {}
            tib = w2.get("training_input_binding") or {}
            if tib.get("scored_file_sha256") != ck["scored"]["sha256"] or \
                    w2.get("sidecar_sha256") != ck["sidecar"]["sha256"]:
                return sc, "w2_input_mismatch"
        return sc, None

    # ----------------------------------------------------------- loop ----
    def run(self, watch_pointer_arg=None, ledger_dir_arg=None, runs_dir_arg=None):
        self.start("loop", watch_pointer_arg, ledger_dir_arg, runs_dir_arg)
        try:
            if self._pending_in_workspace():
                raise LoopRefusal("ACTIONABLE_REQUEST_PENDING", self._pending_in_workspace())
            require_step5_diagnostics_declared(self.ws)    # attack s26c N5, before any child
            # L32: seal_k against Step 6's effective pool_size, before any cycle file or call
            self.pool_size = effective_step6_pool_size(self._step6_config_path())
            self.seal_k = validate_seal_k(self.seal_k_arg or [self.pool_size], self.primary_k,
                                          self.pool_size)
            load_checkpoint(self.ws)
            if self.ws.real is not None:
                if self.ws.real.settings.primary_arm != f"step6_k{self.primary_k}":
                    raise LoopRefusal("PRIMARY_ARM", "--loop-primary-k is not the primary_arm of configs/"
                                                     "real_stream.json, so no grade could ever be released")
                self.histories = "pinned"
                if self.max_cycles < 1:
                    self.out("[LOOP] --loop-max-cycles is below 1: nothing was done")
            # [ITEM6 sync] R3 Q1: refuse on a live child of an unfinished cycle before ANY Chapter 13
            # process (the --help probe below included) starts; reconcile repeats the same check
            if self.ws.real is not None:        # a backlog release belongs to no cycle; it has its own journal
                assert_no_live_children(self.ws, self.ws.runs_dir, scan=False)
            _c0 = self.latest()
            if _c0 is not None and not os.path.exists(os.path.join(_c0, "cycle.json")):
                assert_no_live_children(self.ws, _c0)
            self.c13_iface = c13_interface(self.ws, self.c13_cmd)
            if self.practice_request and not self.c13_iface["audit_only"]:
                raise LoopRefusal("PRACTICE_AUDIT_REQUIRED", "Chapter 13 must support audit-only requests")
            if not self.c13_iface["result_json"]:
                raise LoopRefusal("C13_RESULT_INTERFACE_MISSING",
                                  f"{C13_SCRIPT} has no {C13_FLAG_RESULT}/{C13_FLAG_RESULT_ID} "
                                  "(lane G); the selected grade cannot be read")
            if self.fixture:
                load_fixture(self.fixture)
            if self.gate_settings is not None:
                self._gate_open()                        # [ITEM7 U3] refused before any cycle
                from agents import walk_forward_gate_io as _GIO
                self._gate_claim_note = _GIO.note_workspace_claim()
                self._gate_claim_note.__enter__()
            if replay_regime_policy(self.ws) is not None and self.histories != "pinned":
                self.out(f"[LOOP] {REGIME_POLICY}: --loop-histories pinned is missing; "
                         "regime days seal [6] without a full-rerun proposal")
            done = 0
            while done < self.max_cycles:
                if self._halted():
                    self.out("[LOOP] halt")
                    return 0
                try:
                    try:
                        if self.ws.real is not None:
                            self._need_files("nothing is graded or sealed")
                        cdir = self.latest()
                        what, arg = self.reconcile(cdir)
                        if what == "stop":
                            return 1
                        if what == "resume":
                            rc = self._advance(cdir, self._context_of(cdir), arg)
                        else:
                            pinned = self.pin() if self.ws.real is None else self._next_version()
                            if pinned[0] == "wait":
                                raise Waiting(pinned[1])
                            if pinned[0] == "stop":
                                return 1
                            rc = self._advance(pinned[0], pinned[1], "grade")
                    except OSError:         # a file that shut while the loop worked is waited for, as at the look
                        if self.ws.real is not None:
                            self._need_files("the loop could not go on")
                        raise
                except Waiting as w:
                    if str(w) == "halt":
                        self.out("[LOOP] halt")
                        return 0
                    standing_over(self.ws, "system_error")
                    if self.poll_seconds <= 0:
                        self.out(f"[LOOP] WAIT {w}")
                        return 0
                    time.sleep(self.poll_seconds)
                    continue
                if rc is not None:
                    return rc
                standing_over(self.ws, "system_error")
                done += 1
            return 0
        finally:
            _note = getattr(self, "_gate_claim_note", None)
            if _note is not None:
                self._gate_claim_note = None
                _note.__exit__(None, None, None)
            self.claim.release()

    def _advance(self, cdir, ctx, phase):
        """Drive one cycle from `phase`. None = the cycle completed; an int = stop the loop."""
        real = self.ws.real is not None
        if phase in ("grade", "decide", "run", "run6_after_reject") and not real:
            self._freeze(ctx)
        if self.practice_request and (ctx.get("practice_request") != self.practice_request
                or (ctx["expected_seal"]["kind"] != "none"
                    and (phase == "grade" or practice_pregrade(ctx, self.ws) is None))):
            self._terminal(cdir, ctx, STOPPED, "practice_release_unsettled")
            return 1
        if phase == "grade":
            bad = self.grade(cdir, ctx)
            if bad:
                self._once_more(cdir, "grade")
                self._terminal(cdir, ctx, STOPPED, bad[0], detail=bad[1])
                return 1
            phase = "decide"
        if real and phase == "decide":
            if not self._judge(cdir, ctx):
                return 1
            self._release_version(cdir, ctx)
        if real:
            ctx = self._open_released(cdir, ctx)
        if phase == "decide":
            if self.check_and_decide(cdir, ctx) is not None:
                return 1
            dec = self._read_or_refuse(cdir, "decision.json")
            phase = "pending" if dec["needs_approval"] else "run"
        if phase == "pending":
            return 0 if self.write_pending(cdir, ctx) is not None else 1
        dec = self._read_or_refuse(cdir, "decision.json")
        if self._decision_refused(cdir, ctx, dec):         # attack s26e R1 (resume 'run', reject)
            return 1
        steps = [6] if phase == "run6_after_reject" else dec["steps"]
        if real:
            if self._halted():
                raise Waiting("halt")           # the cycle stays open; Step 6 runs when the stop is gone
            if self._too_late(ctx):
                self._unsealed(cdir, ctx, "seal_too_late")
                return None
            self._need_files("no pool is sealed")
        tried = len(self._tries(cdir, 6)[0])
        ok, fstep, frc = self.run_steps(cdir, ctx, steps)
        # Step 6 failed, or was blocked before its child: not a stop file, no time left or an open tail
        failed = not ok and fstep == 6 and frc not in ("halt", "STOP_PRESENT", "seal_too_late", "open_tail_before_seal")
        if real and not ok and fstep == 6 and (isinstance(frc, int) or (
                (failed or frc == "seal_too_late") and self._too_late(ctx))):
            why = self.readback(cdir, ctx)[1]
            if why == "step_failed" and not isinstance(frc, int):   # stopped at the entry close
                self._unsealed(cdir, ctx, "seal_too_late", **({"step6": frc} if frc == STEP6_ENDED else {}))
                return None
            # Step 6 died while it sealed, or was stopped with its seal made (its time is compared)
            ok = why == "partial_seal" or (why is None and not isinstance(frc, int))
        if not ok:
            if failed:
                if real and len(self._tries(cdir, 6)[0]) == tried:      # no child was journalled: count it
                    j = ChildJournal(os.path.join(cdir, "children.jsonl"))
                    j.launch_failed(j.intent("blocked", 6, []), str(frc))
                self._once_more(cdir, 6)
            self._terminal(cdir, ctx, STOPPED, "halt" if frc == "halt" else
                           frc if frc in STEP_HOOK_REFUSALS else "step_failed",
                           failed={"step": fstep, "rc": frc})
            return 1
        sc, why = self.readback(cdir, ctx, frc)
        if self.gate is not None and isinstance(ctx.get("gate"), dict):
            why = self._gate_readback(cdir, ctx, sc, why)          # [ITEM7 U3]
        if real and why == "partial_seal":
            self._unsealed(cdir, ctx, why, seal=sc)
            return None
        if why:
            self._terminal(cdir, ctx, STOPPED, why, seal=sc)
            return 1
        ap, _ = read_json(os.path.join(cdir, "approval.json"))
        self._complete(cdir, ctx, COMPLETE_ABSTAINED if sc["class"] == SEALED_ABSTAINED
                       else COMPLETE, sc, dec, approval=(ap or {}).get("state"))
        return None

    # ----------------------------------------------------------- approval (test hook) ----
    def _approval_preamble(self, role, cycle_id, request_id, runs_dir_arg):
        self.start(role, None, None, runs_dir_arg)
        cdir = os.path.join(self.ws.runs_dir, cycle_id)
        if not os.path.isdir(cdir) or os.path.basename(cdir) != cycle_id:
            raise LoopRefusal("NO_SUCH_CYCLE", cycle_id)
        if self.latest() != cdir:
            raise LoopRefusal("NOT_LATEST_CYCLE", cycle_id)
        assert_no_live_children(self.ws, cdir)
        ap, aerr = read_json(os.path.join(cdir, "approval.json"))
        cy, cerr = read_json(os.path.join(cdir, "cycle.json"))
        self._unreadable_refused(cdir, ("approval.json", aerr), ("cycle.json", cerr))
        if self.practice_request and ap is None and cy is None and (os.path.lexists(os.path.join(
                cdir, "pre_seal.json")) or os.path.lexists(os.path.join(cdir, f"swap-regime-{cycle_id}.jsonl"))):
            raise self._record_refused(cdir, os.path.join(cdir, "approval.json"), FileNotFoundError(
                "it is missing, but the cycle's journal or seal boundary shows that this yes was used"))
        if ap is not None or cy is not None:
            # reconcile the records first (R3 Q1: reconciliation before any refusal)
            self.reconcile(cdir)
            raise LoopRefusal("NOT_WAITING_APPROVAL", f"{cycle_id} approval "
                                                      f"{(ap or {}).get('state')} cycle "
                                                      f"{(cy or {}).get('state')}")
        ctx, _ = read_json(os.path.join(cdir, "context.json"))
        dec, _ = read_json(os.path.join(cdir, "decision.json"))
        pend, perr = read_json(os.path.join(cdir, "pending.json"))
        if ctx is None or dec is None or pend is None:
            raise LoopRefusal("NOT_WAITING_APPROVAL", f"{cycle_id}: pending.json {perr}")
        if _real(os.getcwd()) != ctx["workspace"]:
            self._approval_refusal(cdir, "WORKSPACE_MISMATCH", {"cwd": _real(os.getcwd())})
        is_approve = role == "approve"
        try:
            bad = self._pending_unbound(
                cdir, ctx, dec, pend,
                check_policy=is_approve and isinstance(dec, dict) and bool(dec.get("regime_search")))
            if is_approve and isinstance(dec, dict) and dec.get("regime_search") and self._halted():
                raise LoopRefusal("STOP_PRESENT", "replay is halted")
        except LoopRefusal as e:
            if e.code == "CYCLE_RECORD_UNREADABLE":
                raise
            self._approval_refusal(cdir, e.code, e.detail)
        if pend.get("request_id") != request_id:
            bad["request_id"] = (pend.get("request_id"), request_id)
        if bad:
            # attack s26e R1: STEPS_NOT_ALLOWED_V1 when only the list is wrong (as v3 approve gave)
            self._approval_refusal(cdir, unbound_code(bad), bad)
        if self.practice_request and (ctx.get("practice_request") != self.practice_request
                or (ctx["expected_seal"]["kind"] != "none" and practice_pregrade(ctx, self.ws) is None)):
            self._approval_refusal(cdir, "PRACTICE_RELEASE_UNSETTLED", {})
        if self.ws.real is not None:
            # the same two questions the loop's own way asks before a step, before anything is written
            note_block(self.ws, ctx.get("dataset"))
            require_released(self.ws, ctx["dataset"]["sha256"])
            if role == "approve" and self._halted():
                raise LoopRefusal("STOP_PRESENT", "the stop is set; nothing was approved")
        return cdir, ctx, dec, pend

    def _note_manual_route(self, role, ctx, request_id):
        """Real mode: the person used --approve-loop or --reject-loop. One notice, written before the
        request is acted on; the record of the use is the cycle's approval.json."""
        ds = ctx["dataset"]
        key = write_notice(self.ws, "LOOP_MANUAL_ROUTE_USED",
                           f"A person used --{role}-loop on a cycle of the real stream.",
                           cycle_id=ctx["cycle_id"], request_id=request_id, action=role,
                           grading_version_id=ds["version_id"], grading_dataset_sha256=ds["sha256"])
        if key is None:
            raise LoopRefusal("NOTICE_NOT_WRITTEN", "the notice of this use could not be written; "
                                                    "nothing was approved or rejected")
        released = note_version(self.ws, ds["version_id"], ds["sha256"])
        self.out(f"[LOOP] notice {shown_notice(self.ws, key, released)}")

    def _approval_refusal(self, cdir, code, detail):
        try:
            append_jsonl(os.path.join(cdir, "approval_refusals.jsonl"),
                         {"code": code, "detail": detail, "time_utc": utc_now()})
        except OSError:
            pass
        raise LoopRefusal(code, canonical(detail)[:400])

    def approve(self, cycle_id, request_id, runs_dir_arg=None):
        try:
            cdir, ctx, dec, pend = self._approval_preamble("approve", cycle_id, request_id,
                                                           runs_dir_arg)
            # attack s26c B1 / s26e R1: the list run_steps will run was checked by the preamble
            # (_pending_unbound -> decision_unbound, validate_steps on this use); a bound pair
            # hand-edited to [1, 6] is refused STEPS_NOT_ALLOWED_V1 there, nothing written but the
            # refusal line
            try:
                require_step5_diagnostics_declared(self.ws)    # attack s26c N5
            except LoopRefusal as e:
                self._approval_refusal(cdir, e.code, e.detail)
            if sha256_file(self.ws.watch_pointer) != ctx["watched_pointer"]["sha256"]:
                write_json_atomic(os.path.join(cdir, "approval.json"),
                                  {"schema": SCHEMA_APPROVAL, "state": A_STALE,
                                   "request_id": request_id, "time_utc": utc_now()})
                self._reconcile_approval(cdir, ctx, {"state": A_STALE}, dec)
                return 0
            if dec.get("regime_search") and not self.practice_request:
                self.out(self._regime_action_hint(cycle_id, request_id))
                self._approval_refusal(cdir, REGIME_DISPATCH_UNAVAILABLE,
                                       "a full rerun cannot be started yet; the request still "
                                       "waits, see the commands printed above")
            if self.ws.real is not None:
                self._note_manual_route("approve", ctx, request_id)
            ap = {"schema": SCHEMA_APPROVAL, "state": A_RUNNING, "request_id": request_id,
                  "request_sha256": pend["request_sha256"], "steps": dec["steps"],
                  "pid": os.getpid(), "pid_start": proc_start_time(os.getpid()),
                  "time_utc": utc_now()}
            write_json_atomic(os.path.join(cdir, "approval.json"), ap)
            ok, fstep, frc = self.run_steps(cdir, ctx, dec["steps"], approval=True)
            if any(s in (3, 5) for s in dec["steps"]) and ok:
                record_cooldown(self.ws, ctx["cycle_id"])
                ap["cooldown_recorded"] = True
            if not ok:
                ap.update(state=A_FAILED, failed={"step": fstep, "rc": frc}, time_utc=utc_now())
                write_json_atomic(os.path.join(cdir, "approval.json"), ap)
                self._reconcile_approval(cdir, ctx, ap, dec)
                return 1
            sc, why = self.readback(cdir, ctx, frc, steps=dec["steps"])
            if dec.get("regime_search") and sc["class"] in (SEALED, SEALED_ABSTAINED):
                self._regime_close(cdir, ctx, undo=False)       # sealed: the old files beside are not needed
            if why:
                ap.update(state=A_FAILED, failed={"step": 6, "readback": why}, time_utc=utc_now())
                write_json_atomic(os.path.join(cdir, "approval.json"), ap)
                self._terminal(cdir, ctx, STOPPED, why, seal=sc, approval=A_FAILED)
                return 1
            ap.update(state=A_APPROVED_COMPLETE, time_utc=utc_now())
            write_json_atomic(os.path.join(cdir, "approval.json"), ap)
            self._reconcile_approval(cdir, ctx, ap, dec)
            return 0
        finally:
            if self.claim:
                self.claim.release()

    def reject(self, cycle_id, request_id, reason, runs_dir_arg=None):
        try:
            cdir, ctx, dec, pend = self._approval_preamble("reject", cycle_id, request_id,
                                                           runs_dir_arg)
            if self.ws.real is not None:
                self._note_manual_route("reject", ctx, request_id)
            write_json_atomic(os.path.join(cdir, "approval.json"),
                              {"schema": SCHEMA_APPROVAL, "state": A_REJECTED,
                               "request_id": request_id, "reason": str(reason or "")[:500],
                               "time_utc": utc_now()})
            self.out(f"[LOOP] {cycle_id} REJECTED; " + (
                "the next --loop start seals [6] once" if not dec.get("regime_search") else
                "start --loop again with the same options as before.\n"
                "The loop must print this cycle as COMPLETE before the next draw is out. If it does "
                "not, start nothing and show the cycle to the operator."))
            return 0
        finally:
            if self.claim:
                self.claim.release()


def _ctx_digest(ctx):
    return sha256_obj({k: v for k, v in ctx.items() if k != "context_sha256"})


def _result_rc(res):
    if not isinstance(res, dict):
        return None
    if res.get("skipped"):
        return "skipped"
    if res.get("success") is False:
        return res.get("return_code", res.get("blocked_by") or "failed")
    return 0


def record_cooldown(ws, cycle_id):
    """The retrain in the workspace cooldown state (c13t:106, :690-692): last_retrain_at now,
    runs_since_retrain 0; the other fields kept."""
    p = os.path.join(ws.root, COOLDOWN_NAME)
    cur, _ = read_json(p)
    cur = dict(cur or {})
    cur.update(last_retrain_at=datetime.now(timezone.utc).isoformat(), runs_since_retrain=0)
    write_json_atomic(p, cur)
    return cur


# --------------------------------------------------------------------------- CLI ----
def add_arguments(parser):
    """The --loop* / --approve-loop / --reject-loop flags, added to WATCHER's parser."""
    g = parser.add_argument_group("[ITEM6] loop (a loop workspace: replay, or the real stream)")
    g.add_argument("--loop", action="store_true",
                   help="[ITEM6] run the loop in the current loop workspace (replay, or real while its "
                        "switch loop_real_mode is on)")
    g.add_argument("--loop-max-cycles", type=int, default=1)
    g.add_argument("--loop-poll-seconds", type=float, default=0.0,
                   help="seconds between pointer reads while waiting; 0 = exit when no new draw")
    g.add_argument("--loop-watch-pointer", default=None)
    g.add_argument("--loop-runs-dir", default=None,
                   help="must be <workspace>/loop_runs when given")
    g.add_argument("--loop-primary-k", type=int, default=None)
    g.add_argument("--loop-seal-k", type=int, nargs="+", default=None)
    g.add_argument("--loop-ledger-dir", default=None)
    g.add_argument("--loop-histories", choices=["step1", "pinned"], default="step1")
    g.add_argument("--loop-replay-approval-fixture", default=None)
    g.add_argument("--loop-gate-settings", default=None, metavar="STATE_ROOT",
                   help="[ITEM7] read the walk-forward gate's active.json from this gate_state "
                        "root at each cycle start (absent = today)")
    g.add_argument("--loop-gate-config", default=None, metavar="PATH",
                   help="[ITEM7] gate config (default <repo>/configs/walk_forward_gate.json); "
                        "used only with --loop-gate-settings")
    g.add_argument("--approve-loop", default=None, metavar="CYCLE_ID",
                   help="[ITEM6] test hook / emergency override: run a bound fixture request")
    g.add_argument("--reject-loop", default=None, metavar="CYCLE_ID")
    g.add_argument("--request-id", default=None)
    g.add_argument("--reason", default=None)


def loop_mode_requested(args):
    return bool(getattr(args, "loop", False) or getattr(args, "approve_loop", None)
                or getattr(args, "reject_loop", None))


def main_entry(watcher, args, *, c13_cmd=None, cwd=None):
    """WATCHER's --loop / --approve-loop / --reject-loop. Exit 0 done or waiting, 1 a cycle
    STOPPED, 2 refused."""
    modes = [m for m in ("loop", "approve_loop", "reject_loop") if getattr(args, m, None)]
    ws = None
    try:
        if len(modes) != 1:
            raise LoopRefusal("LOOP_MODE", f"exactly one of --loop/--approve-loop/--reject-loop: "
                                           f"{modes}")
        if getattr(args, "dry_run", False):
            raise LoopRefusal("DRY_RUN", "--dry-run is not supported for the loop (it would "
                                         "launch for real)")
        ws = load_workspace(cwd)
        if args.loop:
            if args.loop_primary_k is None:
                raise LoopRefusal("PRIMARY_K_REQUIRED", "--loop needs --loop-primary-k")
            if ws.real is not None and args.loop_replay_approval_fixture:
                raise LoopRefusal("FIXTURE_REPLAY_ONLY", "--loop-replay-approval-fixture is for replay")
            r = LoopRunner(watcher, ws, primary_k=args.loop_primary_k, seal_k=args.loop_seal_k,
                           histories=args.loop_histories,
                           fixture=args.loop_replay_approval_fixture, c13_cmd=c13_cmd,
                           max_cycles=args.loop_max_cycles, poll_seconds=args.loop_poll_seconds,
                           gate_settings=getattr(args, "loop_gate_settings", None),
                           gate_config=getattr(args, "loop_gate_config", None))
            try:
                return r.run(args.loop_watch_pointer, args.loop_ledger_dir, args.loop_runs_dir)
            except LoopRefusal:
                raise
            except Exception as e:  # noqa: BLE001 - told by its fixed name and line, never by its text
                if ws.real is None:
                    raise
                raise r._system_error(e) from None
        require_manual_route(ws)
        if getattr(args, "loop_gate_settings", None):
            raise LoopRefusal("GATE_LOOP_ONLY", "--loop-gate-settings is read by --loop only")
        if not args.request_id:
            raise LoopRefusal("REQUEST_ID_REQUIRED", "--request-id")
        practice_request = sha256_file(ws.watch_pointer) if "practice" in ws.marker else None
        r = LoopRunner(watcher, ws, c13_cmd=c13_cmd, practice_request=practice_request)
        old_umask = os.umask(0o077) if practice_request else None
        try:
            if args.approve_loop:
                return r.approve(args.approve_loop, args.request_id, args.loop_runs_dir)
            return r.reject(args.reject_loop, args.request_id, args.reason, args.loop_runs_dir)
        finally:
            if old_umask is not None:
                os.umask(old_umask)
    except LoopRefusal as e:
        print(shown_text(ws, f"[LOOP] REFUSED {e.code}: {e.detail}"), flush=True)
        return 2
