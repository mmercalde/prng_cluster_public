#!/usr/bin/env python3
"""utils/scraper_guards.py - scraper unit U4: the checks made before a request.

1. FileTrial (REV9 section 5.5): does the floor log, the sealed ledger or the receipts file open,
   and does it still begin with the bytes its mark remembers? Notices FLOOR_LOG_NOT_OPEN,
   FLOOR_LOG_CHANGED and SEAL_FILE_NOT_OPEN, repeated every `official_late_repeat_seconds`; a
   changed floor log ends only by the owner's written entry.
2. ImageWait (REV9 section 5.8.2): --stage waits while an image of VM101 runs, and when it cannot
   tell. Notice STAGE_WAITS_IMAGE after `stage_image_wait_notice_seconds`.
3. window_closed (REV9 section 7.1): no request from a full stage until the next draw time.

The state of a trial is one small file in data/dataset_staging/marks/. It holds lengths, line
counts, sha256 values of files of keys and times, and clock times: never a draw value. The
landed notice writer refuses every digest, so the sha256 values the owner needs for his entry are
in the run report, not in the notice.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import pool_contract as PC
from utils import draw_source_decide as D
from utils import owner_notice as ON

IMAGE_MARK = "image_running"
OPENS, NOT_OPEN, BUSY, ABSENT = "OPENS", "NOT_OPEN", "BUSY", "ABSENT"
NOT_COMPARED = "NOT_COMPARED"
HANDLED_ENTRY_NOT_VALID = "HANDLED_ENTRY_NOT_VALID"


class GuardError(Exception):
    """A guard could not keep its own state. Fixed code only."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def utc_text(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def utc_epoch(s: str) -> float:
    return PC.parse_utc(s).timestamp()


def write_durable(path, data: bytes, mode=0o600):
    """temp, fsync, rename, folder fsync: the old bytes or the new ones, never a part."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, mode)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    PC._fsync_dir_strict(path)


def dump(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=True) + "\n").encode("ascii")


# --- file trials --------------------------------------------------------------------------

def _snap(data: bytes, t: float):
    n = data.rfind(b"\n") + 1
    return {"length": n, "lines": data[:n].count(b"\n"),
            "sha256": hashlib.sha256(data[:n]).hexdigest(), "time_utc": utc_text(t)}


def _begins(data, mark):
    """None when `data` begins with the bytes of the mark, else the reason."""
    data = data or b""           # a file that is gone has length 0
    if len(data) < mark["length"]:
        return "SHORTER"
    if hashlib.sha256(data[:mark["length"]]).hexdigest() != mark["sha256"]:
        return "PREFIX_CHANGED"
    return None


def _same(a, b):
    return a["length"] == b["length"] and a["sha256"] == b["sha256"]


_MARK_FIELDS = {"length": int, "lines": int, "sha256": str, "time_utc": str}


def _good_mark(m):
    return isinstance(m, dict) and set(m) == set(_MARK_FIELDS) \
        and all(type(m[k]) is t for k, t in _MARK_FIELDS.items()) \
        and PC.parse_utc(m["time_utc"]) is not None \
        and re.fullmatch(r"[0-9a-f]{64}", m["sha256"]) is not None


class FileTrial:
    """One watched file. `locks` are the lock files an append needs. `floor` True: the floor log
    (its own CHANGED notice, the owner's entry); False: the sealed ledger or the receipts file."""

    def __init__(self, root, rel, *, locks, marks, notices, repeat_seconds, floor,
                 handled=(), approvals=None, report_mark=None, ran_before=False):
        self.root, self.rel, self.path = Path(root), rel, Path(root) / rel
        self.locks = [Path(p) for p in locks]
        self.state_path = Path(marks) / (Path(rel).name + ".mark.json")
        self.notices, self.repeat, self.floor = Path(notices), repeat_seconds, floor
        self.handled_entries, self.approvals = tuple(handled), approvals
        self.report_mark, self.ran_before = report_mark, ran_before
        self.notice_failed, self.failed = False, []
        self.approval_sha = []       # approvals that no step record holds yet

    # .. state ..
    def _load(self):
        try:
            raw = self.state_path.read_bytes()
        except FileNotFoundError:
            return self._fresh(lost=self.ran_before)
        except OSError:
            raise GuardError("MARKS_NOT_USABLE") from None
        try:
            s = json.loads(raw)
            if set(s) != set(self._fresh(False)) or not (s["mark"] is None or _good_mark(s["mark"])):
                raise ValueError
        except (ValueError, TypeError, RecursionError):
            return self._fresh(lost=True)
        return s

    def _fresh(self, lost):
        mark = self.report_mark if lost and _good_mark(self.report_mark) else None
        return {"mark": mark, "uncompared": bool(lost and mark is None), "second": None,
                "not_open": None, "changed": [], "handled": [], "outbox": [],
                "approvals": []}

    def _save(self, s):
        try:
            write_durable(self.state_path, dump(s))
        except OSError:
            raise GuardError("MARKS_NOT_USABLE") from None

    def _flush(self, s):
        """The state is durable first, then the notices, then the emptied outbox. A notice whose
        line is already on disk is not written twice (its identity), so a crash costs nothing."""
        self._save(s)
        self.notice_failed, self.failed = False, []
        if not s["outbox"]:
            return
        left = []
        for code, fields in s["outbox"]:
            try:
                ON.append_owner_notice(self.notices, ON.build_notice(
                    code, written_by="scraper", **fields))
            except (ON.NoticeValidationError, ON.NoticeWriteError, MemoryError, RecursionError):
                left.append([code, fields])
        self.notice_failed = bool(left)
        self.failed = [{"notice": code, "file": self.rel} for code, _f in left]
        if left != s["outbox"]:
            s["outbox"] = left
            try:
                self._save(s)
            except GuardError:       # the notices are out: the run must still say what it found
                pass

    # .. the probe ..
    def _probe(self, have_mark):
        """(OPENS, bytes) | (ABSENT, None) | (BUSY, None) | (NOT_OPEN, kind). Writes nothing and
        does not create the file."""
        folder = self.path.parent
        if not folder.exists():
            return (NOT_OPEN, "missing folder") if have_mark else (ABSENT, None)
        if not self.floor and not self.path.exists() and not have_mark:
            return ABSENT, None
        fds = []
        try:
            for lp in self.locks:
                try:
                    fds.append(os.open(lp, os.O_RDWR | (os.O_CREAT if self.floor else 0), 0o644))
                except FileNotFoundError:
                    if os.access(folder, os.W_OK | os.X_OK):
                        continue       # a sealed file's lock is made by the seal, not here
                    return NOT_OPEN, "lock"
                except OSError:
                    return NOT_OPEN, "lock"
                try:
                    fcntl.flock(fds[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return BUSY, None
                except OSError:
                    return NOT_OPEN, "lock"
            try:
                with open(self.path, "rb") as f:
                    data = f.read()
                os.close(os.open(self.path, os.O_WRONLY | os.O_APPEND))
            except FileNotFoundError:
                if have_mark and not self.floor:
                    return NOT_OPEN, "read error"
                if not os.access(folder, os.W_OK | os.X_OK):
                    return NOT_OPEN, "no permission"
                return ABSENT, None
            except PermissionError:
                return NOT_OPEN, "no permission"
            except OSError:
                return NOT_OPEN, "read error"
            return OPENS, data
        finally:
            for fd in fds:
                os.close(fd)

    # .. notices ..
    def _due(self, case, now):
        """Periods run from the first notice. A changed setting counts from the running period's
        start, so it neither repeats nor silences the notice."""
        k = int((now - case["period_start"]) // self.repeat)
        if k < 1:
            return False
        case["period"] += k
        case["period_start"] += k * self.repeat
        return True

    def _say_not_open(self, s, changed=False):
        c = s["not_open"]
        f = {"file": self.rel, "error_kind": c["kind"], "first_seen_utc": c["first_seen_utc"],
             "period": c["period"]}
        if self.floor:
            f["opens_but_changed"] = changed
        s["outbox"].append(["FLOOR_LOG_NOT_OPEN" if self.floor else "SEAL_FILE_NOT_OPEN", f])

    def _say_changed(self, s, case, data):
        m, found = case["mark"], _snap(data or b"", 0)
        s["outbox"].append(["FLOOR_LOG_CHANGED", {
            "file": self.rel, "reason": case["reason"], "mark_length": m["length"],
            "mark_lines": m["lines"], "found_length": found["length"],
            "found_lines": found["lines"], "mark_utc": m["time_utc"], "period": case["period"],
            "old_bytes_back": _begins(data, m) is None}])

    def _resolve(self, s, code, reason, **ident):
        s["outbox"].append(["RESOLVED", {"resolves": dict(code=code, file=self.rel, **ident),
                                         "reason": reason}])

    def _end_not_open(self, s, reason):
        c, s["not_open"] = s["not_open"], None
        self._resolve(s, "FLOOR_LOG_NOT_OPEN" if self.floor else "SEAL_FILE_NOT_OPEN", reason,
                      first_seen_utc=c["first_seen_utc"])

    def _fail(self, s, kind, now, durable=False):
        c = s["not_open"]
        if c is None:
            s["not_open"] = {"first_seen_utc": utc_text(now), "period_start": now, "period": 0,
                             "kind": kind, "needs_durable": durable}
            self._say_not_open(s)
            return
        c["kind"] = kind
        c["needs_durable"] = c["needs_durable"] or durable
        if self._due(c, now):
            self._say_not_open(s)

    # .. the owner's entry ..
    def _entry_refused(self, e, case, data):
        """(why the entry does not fit, None) or (None, the approval's sha256). REV9 5.5: the
        approval names the same log and the same four numbers; the remembered ones are the
        case's; the log begins with the accepted bytes."""
        m = case["mark"]
        if e["remembered_length"] != m["length"] or e["remembered_sha256"] != m["sha256"]:
            return "NOT_THIS_FINDING", None
        if _begins(data, {"length": e["accepted_length"], "sha256": e["accepted_sha256"]}):
            return "LOG_IS_NOT_THE_ACCEPTED_ONE", None
        try:
            raw = (Path(self.approvals) / e["approval_file"]).read_bytes()
            a = json.loads(raw)
        except (OSError, ValueError, RecursionError):
            return "APPROVAL_NOT_READ", None
        four = ("file", "remembered_length", "remembered_sha256", "accepted_length",
                "accepted_sha256")
        if not isinstance(a, dict) or any(k not in a or type(a[k]) is not type(e[k])
                                          or a[k] != e[k] for k in four) \
                or not (isinstance(a.get("words"), str) and a["words"].strip()):
            return "APPROVAL_DIFFERS", None
        return None, hashlib.sha256(raw).hexdigest()

    def _apply_entries(self, s, data, now):
        """The entries that stand and end nothing (HANDLED_ENTRY_NOT_VALID), each with its reason."""
        bad = []
        for n, e in enumerate(self.handled_entries):
            ident = [e["remembered_sha256"], e["accepted_sha256"], e["approval_file"]]
            if ident in s["handled"]:
                continue                       # one entry ends one finding
            case, why = None, "OTHER_FILE" if e["file"] != self.rel else "NO_OPEN_FINDING"
            for c in s["changed"] if e["file"] == self.rel else ():
                no, sha = self._entry_refused(e, c, data)
                if no is None:
                    case = c
                    break
                why = no if why in ("NO_OPEN_FINDING", "NOT_THIS_FINDING") else why
            if case is None:
                bad.append({"entry": n, "reason": why})
                continue
            # kept until a step record holds it: this run may fail or have nothing to do
            s["approvals"].append(sha)
            s["changed"].remove(case)
            s["handled"].append(ident)
            self._resolve(s, "FLOOR_LOG_CHANGED", "HANDLED_BY_OWNER",
                          mark_utc=case["mark"]["time_utc"])
            if not s["changed"]:
                s["mark"], s["second"] = self._later(s, _snap(data, now)), None
            else:
                s["mark"] = s["changed"][0]["mark"]
        return bad

    @staticmethod
    def _later(s, snap):
        """Two marks never carry one time: the time names a finding in its notices."""
        used = [m["time_utc"] for m in [s["mark"], s["second"]] + [c["mark"] for c in s["changed"]]
                if m]
        if used and utc_epoch(snap["time_utc"]) <= max(map(utc_epoch, used)):
            snap["time_utc"] = utc_text(max(map(utc_epoch, used)) + 1e-5)
        return snap

    # .. one trial ..
    def run(self, now, busy_is_shut=False):
        """One trial, under the state's own lock. Returns the status for the report. busy_is_shut: a lock that
        another program holds counts as a file that does not open."""
        with self._state_lock():
            s = self._load()
            state, x = self._probe(s["mark"] is not None)
            if state == BUSY and busy_is_shut:
                state, x = NOT_OPEN, "lock"
            status = {"file": self.rel, "state": state, "compared": None, "entry": None}
            if state == BUSY:
                return self._status(s, status)
            if state == NOT_OPEN:
                self._fail(s, x, now)
                self._flush(s)
                return self._status(s, status)
            data = x
            if self.floor:
                self._compare_floor(s, data, now, status)
            else:
                self._compare_seal(s, data, now, status)
            c = s["not_open"]
            if c is not None:
                back = not s["uncompared"] and (s["mark"] is None or data is None
                                                or _begins(data, s["mark"]) is None) \
                    and not (data is None and s["mark"] is not None)
                if back and not c["needs_durable"]:
                    self._end_not_open(s, "OPENS_AGAIN")
                elif self._due(c, now):
                    self._say_not_open(s, changed=not back)
            self._flush(s)
            return self._status(s, status)

    def _compare_floor(self, s, data, now, status):
        active = s["second"] if s["changed"] else s["mark"]
        if active is None:
            status["compared"] = NOT_COMPARED if s["uncompared"] else "FIRST_MARK"
            if data is not None:
                s["mark"] = _snap(data, now)
        else:
            why = _begins(data, active)
            if why is None:
                status["compared"] = NOT_COMPARED if s["uncompared"] else "SAME_BEGINNING"
                snap = _snap(data, now)
                if not _same(snap, active):
                    snap = self._later(s, snap)
                    s["second" if s["changed"] else "mark"] = snap
            else:
                status["compared"] = why
                s["second"] = self._later(s, _snap(data or b"", now))
                case = {"mark": active, "reason": why, "period": 0, "period_start": now}
                s["changed"].append(case)
        status["entry_reasons"] = self._apply_entries(s, data if data is not None else b"", now)
        if status["entry_reasons"]:
            status["entry"] = HANDLED_ENTRY_NOT_VALID
        for case in s["changed"]:
            if case["period_start"] == now and case["period"] == 0:
                self._say_changed(s, case, data)
            elif self._due(case, now):
                self._say_changed(s, case, data)

    def _compare_seal(self, s, data, now, status):
        if data is None:
            return
        if s["mark"] is None:
            status["compared"] = NOT_COMPARED if s["uncompared"] else "FIRST_MARK"
            s["mark"] = _snap(data, now)
            return
        why = _begins(data, s["mark"])
        status["compared"] = why or (NOT_COMPARED if s["uncompared"] else "SAME_BEGINNING")
        if why is None:
            snap = _snap(data, now)
            if not _same(snap, s["mark"]):
                s["mark"] = snap

    def write_failed(self, now):
        """The trial passed, and the intent line still could not be made durable."""
        with self._state_lock():
            s = self._load()
            self._fail(s, "WRITE_FAILED", now, durable=True)
            self._flush(s)

    def line_durable(self, now):
        """A line was made durable in this file: ends a WRITE_FAILED case."""
        with self._state_lock():
            s = self._load()
            if s["not_open"] is not None and s["not_open"]["needs_durable"]:
                self._end_not_open(s, "WRITE_DURABLE")
                self._flush(s)

    def approvals_recorded(self, digests):
        """A step record on disk holds these approvals."""
        with self._state_lock():
            s = self._load()
            s["approvals"] = [x for x in s["approvals"] if x not in digests]
            self._save(s)

    def _status(self, s, status):
        self.approval_sha = list(s["approvals"])
        status["mark"] = s["mark"]
        status["found_since"] = s["second"]
        status["not_open_since"] = s["not_open"] and s["not_open"]["first_seen_utc"]
        status["changed_cases"] = [{"mark": c["mark"], "reason": c["reason"]} for c in s["changed"]]
        status["notice_not_written"] = self.notice_failed
        return status

    def _state_lock(self):
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(str(self.state_path) + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
        except OSError:
            raise GuardError("MARKS_NOT_USABLE") from None
        return _Held(fd)


class _Held:
    def __init__(self, fd):
        self.fd = fd

    def __enter__(self):
        fcntl.flock(self.fd, fcntl.LOCK_EX)

    def __exit__(self, *a):
        os.close(self.fd)


# --- the image ------------------------------------------------------------------------------

CLEAR, RUNNING, CANNOT_TELL = "CLEAR", "RUNNING", "CANNOT_TELL"


class ImageWait:
    """REV9 5.8.2: the mark `image_running` is looked for under the stage's own lock, and the lock
    is let go at once. U3 looks again directly before a version file, inside that lock: `look_held`."""

    def __init__(self, root, stage_lock, marks, notices, notice_seconds):
        self.root, self.marks = Path(root), Path(marks)
        self.lock, self.notices = PC.lock_path(stage_lock), Path(notices)
        self.after = notice_seconds
        self.state_path = self.marks / "stage_wait.json"
        self.since, self.told, self.notice_failed, self.failed = None, False, False, []

    def look(self):
        try:
            self.lock.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.lock, os.O_RDWR | os.O_CREAT, 0o644)
        except OSError:
            return CANNOT_TELL
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return self.look_held()
        except OSError:
            return CANNOT_TELL
        finally:
            os.close(fd)

    def look_held(self):
        """The same look for a caller that holds the stage lock already (U3's stage)."""
        try:
            # the folder is listed, not only the name asked for: a folder that cannot be read
            # must not look like one without a mark
            names = os.listdir(self.marks)
        except FileNotFoundError:
            return CLEAR
        except OSError:
            return CANNOT_TELL
        return RUNNING if IMAGE_MARK in names else CLEAR

    def _load(self):
        if self.since is not None:
            return
        try:
            o = json.loads(self.state_path.read_bytes())
            if PC.parse_utc(o["since_utc"]) is not None and type(o["told"]) is bool:
                self.since, self.told = o["since_utc"], o["told"]
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def _save(self):
        try:
            self.marks.mkdir(parents=True, exist_ok=True, mode=0o700)
            write_durable(self.state_path, dump({"since_utc": self.since, "told": self.told}))
        except OSError:
            pass      # the marks folder is what cannot be used: the wait goes on in memory

    def _notice(self, code, **f):
        try:
            ON.append_owner_notice(self.notices, ON.build_notice(code, written_by="scraper", **f))
            self.notice_failed, self.failed = False, []
            return True
        except (ON.NoticeValidationError, ON.NoticeWriteError, MemoryError, RecursionError):
            self.notice_failed, self.failed = True, [{"notice": code}]
            return False

    def waiting(self, now):
        self._load()
        if self.since is None:
            self.since, self.told = utc_text(now), False
            self._save()
        if not self.told and now - utc_epoch(self.since) > self.after:
            if self._notice("STAGE_WAITS_IMAGE", wait_since_utc=self.since):
                self.told = True
                self._save()

    def goes_on(self):
        self._load()
        if self.since is None:
            return
        if self.told and not self._notice("RESOLVED", reason="STAGE_GOES_ON", resolves={
                "code": "STAGE_WAITS_IMAGE", "wait_since_utc": self.since}):
            return                       # kept, so the next run writes the line
        try:
            os.unlink(self.state_path)
        except OSError:
            pass
        self.since, self.told = None, False


# --- the fetch window -------------------------------------------------------------------

def latest_due(now, schedule):
    """The latest scheduled draw at or before `now`."""
    from utils.scraper_sources import local_day
    day = local_day(now, schedule)
    k = (day, D.EVENING)
    while D.scheduled_epoch(k, schedule) > now:
        k = (k[0], D.MIDDAY) if k[1] == D.EVENING else (
            datetime.fromordinal(datetime.fromisoformat(k[0]).toordinal() - 1).date().isoformat(),
            D.EVENING)
    return k


def _holds_lines(path):
    """Any line, or a file that is there and cannot be read."""
    try:
        return bool(Path(path).read_bytes().strip())
    except FileNotFoundError:
        return False
    except OSError:
        return True


def _mark_held_lines(marks, path, header=0):
    """The mark of a seal file remembers lines beyond the setup header, or cannot tell."""
    try:
        s = json.loads((Path(marks) / (Path(path).name + ".mark.json")).read_bytes())
        m = s["mark"]
        if m is None:
            return bool(s["uncompared"])
        return not _good_mark(m) or m["length"] not in (0, header)
    except FileNotFoundError:
        return False
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return True


def backlog_closed(ledger, grades, marks):
    """REV9 5.5: a first real seal closes the backlog, and a missing, empty or damaged receipts
    file counts as "no seal yet" only when nothing else shows one. What is looked at here: any line
    in the receipts file, the sealed ledger or the grade file, and what the marks of the first two
    remember. A ledger that holds its setup header only (row B183) is empty. When it cannot be told
    the window applies; that costs a wait until the next draw."""
    receipts = PC.receipts_path(ledger)
    return _holds_lines(receipts) or _holds_lines(grades) \
        or (_holds_lines(ledger) and not PC.ledger_is_header_only(ledger)) \
        or _mark_held_lines(marks, receipts) \
        or _mark_held_lines(marks, ledger, PC.SETUP_HEADER_LEN + 1)


def window_closed(newest_key, now, schedule, ledger, grades, marks):
    """REV9 7.1: after a full stage no request is made until the next draw time. Judged from the
    newest version itself, so a restart changes nothing; a stage that ends before the latest
    scheduled draw leaves the window open. It applies once the backlog is closed (5.5)."""
    return backlog_closed(ledger, grades, marks) and D.phys(newest_key) >= D.phys(latest_due(now, schedule))
