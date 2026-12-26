#!/usr/bin/env python3
"""daily3_scraper.py - scraper unit U4 (M1 item 6-P2): fetch, decide, hand over for staging.

Rewritten in place (owner 2026-12-10 10:57). The old program overwrote daily3.json; that path is
gone and its --json and --recent options are refused. Built to REV9 with the REV10b changes, which
win where they differ. Rules: the owner's source rules of 2026-12-21, held in
utils/draw_source_decide.py; this program never repeats them.

    (no option)      dry run. While a limit or a page list is not set: prints the plan and the
                     page count and fetches nothing.
    --stage          fetch, decide, notices, then hand the chosen draws to unit U3.
    --compare DIR..  over the stage reports of earlier dry runs, count the draws accepted once and
                     later passed as never drawn (U4_CHECKLIST_LINES, U4-1).

It never releases, never moves a pointer, never changes a stored draw, starts no pipeline run.
main() passes in the fetch transport (utils/scraper_transport_adapter.py). The real stage
(scripts/stage_release.py) is used only while configs/real_stream.json is there. For --stage
without the real stage a run is refused before any request.

Every fetch happens inside pool_contract.outcome_known_intake: the time and the intent line come
first, the pages stay in memory, the known lines are durable before any page byte reaches disk.
No draw value and no name of a staged version is printed or put in a report or notice.

Exit codes: 0 done; 2 refused; 3 wait, try again later; 4 failed run (the intent stays open);
5 done, but a notice or a restricted record could not be written. A notice that could not be
written never holds a draw: the failure is a line with an error code in this program's own log
(scraper_errors.jsonl in the staging area), and the notice is kept and tried again by every run.
"""
import argparse
import fcntl
import hashlib
import json
import os
import re
import secrets
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pool_contract as PC
from utils import draw_source_decide as D
from utils import owner_notice as ON
from utils import scraper_evidence as EV
from utils import scraper_guards as G
from utils import scraper_sources as S
from utils.scraper_config import ConfigError, load_config
from utils.staged_label import StagedLabelError, name_for_output

REPO = Path(__file__).resolve().parent
CONFIG_REL = "configs/scraper_6p2.json"
STAGING_REL = "data/dataset_staging"
KNOWN_REL = "predictions/outcome_known.jsonl"
LEDGER_REL = "predictions/sealed_pools.jsonl"
GRADES_REL = "predictions/pool_grades.jsonl"
ERRORS_NAME = "scraper_errors.jsonl"
STAGE_LOCK_REL = "predictions/stage_release"
NOTICES_REL = "predictions/" + ON.OWNER_NOTICES_NAME
INTAKE_SOURCE = "fetch:scraper_6p2"
EXIT_OK, EXIT_REFUSED, EXIT_WAIT, EXIT_FAILED, EXIT_NOTICE = 0, 2, 3, 4, 5


class Stop(Exception):
    """The run ends here with a fixed code. `names` are fixed names, never content."""

    def __init__(self, code, exit_code=EXIT_REFUSED, names=()):
        self.code, self.exit_code, self.names = code, exit_code, tuple(names)
        super().__init__(code)


class IntakeAborted(Exception):
    """Raised inside the intake, so that its intent line stays open (REV9 7.1)."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


class NothingSeen(Exception):
    """Raised inside the intake when no page showed a draw and an older intent is still open."""


@dataclass(frozen=True)
class StageRequest:
    """What U4 hands to U3 (scripts/stage_release.py, RealStager.stage)."""
    root: str
    rows: tuple = field(repr=False)    # new records in stored order: date, session, draw
    base_version_id: str = field(repr=False)
    base_sha256: str = field(repr=False)
    new_lineage: object
    known_utc: str
    run_id: str
    stage_report_path: str
    stage_report_sha256: str
    image_look: object                 # U3 looks again, under its lock, before a version file


@dataclass(frozen=True)
class StageResult:
    status: str                        # STAGED, NO_CHANGE, WAITS or REFUSED
    version_id: object = field(default=None, repr=False)


@dataclass
class Env:
    """What a run takes from outside. Tests pass their own clock, transport and stager.

    transport.open_run(limits, allowed[, waits]) gives a run with
        fetch(host, path) -> scraper_sources.FetchOutcome   (gap, caps, retries, robots inside)
        records() -> [{"host","path","status","time","bytes"}]
    `waits`: the file that keeps, from run to run, until when each host is left alone.
    A page failure is an outcome. An exception from the transport aborts the intake."""
    now: object = time.time
    sleep: object = time.sleep
    transport: object = None
    stager: object = None
    out: object = None

    def say(self, text):
        print(text, file=self.out or sys.stdout, flush=True)


# --- the stored record -------------------------------------------------------------------

def _keys_checked(rows):
    out = {}
    for r in rows:
        if not isinstance(r, dict) or not PC.valid_target(r.get("date"), r.get("session")) \
                or not D.value_shape_ok(r.get("draw")) or (r["date"], r["session"]) in out:
            raise ValueError
        out[(r["date"], r["session"])] = r["draw"]
    if not out:
        raise ValueError
    return out


def read_authority(root):
    """The released version, and the newest one when a candidate is waiting. No message of the
    resolver is passed on: it can name a staged file."""
    from miner.dataset_authority import resolve_pointer
    from scripts.stage_release import stream_paths
    p = stream_paths(root)

    def load(pointer):
        fd = resolve_pointer(str(pointer))
        raw = Path(fd.path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != fd.sha256:
            raise ValueError
        return fd, _keys_checked(json.loads(raw))

    bad = False
    try:
        cur, stored = load(p["current"])
        cand, newest = (load(p["candidate"]) if os.path.lexists(p["candidate"])
                        else (cur, stored))
        lineage = cur.dataset_lineage_id
        added = PC.parse_utc(cur.published_utc).timestamp()
    except Exception:
        bad = True
    if bad:
        raise Stop("AUTHORITY_REFUSED")
    if not lineage.startswith("daily3-combined-L"):
        raise Stop("NOT_A_REAL_STREAM")
    return {"id": cur, "stored": stored, "records": len(stored), "added": added,
            "frontier": max(stored, key=D.phys), "pending": cand.sha256 != cur.sha256,
            "candidate": cand, "newest": newest}


# --- one run -------------------------------------------------------------------------------

class Run:
    def __init__(self, env, root, cfg, stage, withhold=(), config_name=CONFIG_REL):
        self.env, self.root, self.cfg, self.stage = env, Path(root).resolve(), cfg, stage
        self.withhold, self.config_name = tuple(withhold), config_name
        self.staging = self.root / STAGING_REL
        # a dry run keeps its marks, notices and records in its own folder
        self.area = self.staging if stage else self.staging / "dry_runs"
        self.marks = self.area / "marks"
        self.notices = self.root / NOTICES_REL if stage else self.area / ON.OWNER_NOTICES_NAME
        self.receipts = PC.receipts_path(self.root / LEDGER_REL)
        self.problems = []           # notices and records that could not be written
        self.status = {}
        self.folder = self.run_id = self.link = None
        self.written, self.records = {}, {}
        self.stage_code = {}         # the stage's own word, when it says more than its status

    # .. guards ..
    def _trial(self, rel, floor, locks):
        repeat = self.cfg.settings.official_late_repeat_seconds
        return G.FileTrial(self.root, rel, locks=locks, marks=self.marks, notices=self.notices,
                           repeat_seconds=repeat, floor=floor, handled=self.cfg.handled,
                           approvals=self.staging / "approvals",
                           report_mark=self._report_mark() if floor else None,
                           ran_before=(self.marks / "first_run.json").exists())

    def _report_mark(self):
        """The floor log's mark in the newest run report that can be read."""
        for p in sorted((self.area / "runs").glob("*/run_report.json"), reverse=True):
            try:
                m = json.loads(p.read_bytes())["floor_log"]["mark"]
            except (OSError, ValueError, KeyError, TypeError, RecursionError):
                continue
            if m is not None:
                return m
        return None

    def trials(self):
        known = self.root / KNOWN_REL
        self.floor = self._trial(KNOWN_REL, True, [
            PC.lock_path(PC.intake_lock_path(known)), PC.lock_path(known)])
        st = self.status["floor_log"] = self.floor.run(self.env.now())
        self._note(self.floor)
        if self.stage:
            lock = [PC.lock_path(self.root / LEDGER_REL)]
            for rel in (LEDGER_REL, str(self.receipts.relative_to(self.root))):
                t = self._trial(rel, False, lock if rel == LEDGER_REL else [])
                self.status[Path(rel).name] = t.run(self.env.now())
                self._note(t)
        if st["state"] == G.BUSY:
            raise Stop("FLOOR_LOG_BUSY", EXIT_WAIT)
        if st["state"] == G.NOT_OPEN:
            raise Stop("FLOOR_LOG_NOT_OPEN")

    def _note(self, guard):
        if guard.notice_failed:
            self.problems.append("NOTICE_NOT_WRITTEN")
            for about in guard.failed:
                self.log_error("NOTICE_NOT_WRITTEN", about)

    def log_error(self, code, about):
        """One line in this program's own log: a fixed error code, and what it is about in fixed
        words, dates and file names. Never a value. It stops nothing."""
        try:
            EV.append_durable(EV.private_dir(self.area) / ERRORS_NAME, json.dumps({
                "schema": "tfm.scraper_6p2.error.v1", "time_utc": G.utc_text(self.env.now()),
                "mode": "stage" if self.stage else "dry_run", "run_id": self.run_id,
                "error_code": code, "about": about}, sort_keys=True).encode("ascii") + b"\n")
        except OSError:
            self.problems.append("ERROR_LOG_NOT_WRITTEN")

    def wait_for_image(self):
        """Only --stage waits (the dry run's look is on hold, owner 2026-12-11 12:30). The wait
        holds no lock and has no end by time."""
        logged = False
        while True:
            if self.image.look() == G.CLEAR:
                self.image.goes_on()
                self._note(self.image)
                return
            self.image.waiting(self.env.now())
            if self.image.notice_failed and not logged:      # the wait may be long: say it now
                self.log_error("NOTICE_NOT_WRITTEN", self.image.failed[0])
                logged = True
            self.env.sleep(self.cfg.image_look_seconds)

    def window(self, base):
        if G.window_closed(max(base["newest"], key=D.phys), self.env.now(),
                           self.cfg.settings.schedule, self.root / LEDGER_REL,
                           self.root / GRADES_REL, self.staging / "marks"):
            raise Stop("FETCH_WINDOW_CLOSED")

    def first_run_at(self):
        p = self.marks / "first_run.json"
        try:
            t = PC.parse_utc(json.loads(p.read_bytes())["first_run_utc"])
            if t is not None:
                return min(t.timestamp(), self.env.now())
        except (OSError, ValueError, KeyError, TypeError):
            pass
        now = self.env.now()
        G.write_durable(p, G.dump({"first_run_utc": G.utc_text(now)}))
        return now

    # .. notices ..
    def _write_notice(self, code, fields):
        """True written, False already there, None not written: logged, and the run goes on."""
        try:
            return ON.append_owner_notice(self.notices, ON.build_notice(
                code, written_by="scraper", **fields))
        except (ON.NoticeValidationError, ON.NoticeWriteError, MemoryError, RecursionError):
            self.problems.append("NOTICE_NOT_WRITTEN")
            self.log_error("NOTICE_NOT_WRITTEN", {"notice": code, "target": fields["target"]})
            return None

    def notice(self, code, **fields):
        """As above; a notice that could not be written is kept, and every later run tries it
        again, also when its draw is staged and released by then."""
        got = self._write_notice(code, fields)
        if got is None:
            def ident(e):
                return e[0], e[1].get("target"), e[1].get("period")
            new = [code, fields]
            self._keep_owed([e for e in self._owed() if ident(e) != ident(new)] + [new])
        return got

    def _owed(self):
        p = self.marks / "notices_owed.json"
        try:
            raw = p.read_bytes()
            owed = json.loads(raw)
            if type(owed) is not list:
                raise ValueError
            good = [e for e in owed if self._can_be_written(e)]
            if len(good) != len(owed):
                self._drop_owed(p, raw, owed, good)
            return good
        except FileNotFoundError:
            return []
        except (OSError, ValueError, RecursionError):
            pass
        self.problems.append("OWED_NOTICES_NOT_READ")
        self.log_error("OWED_NOTICES_NOT_READ", {"file": p.name})
        try:                                   # put aside, so that new ones can be kept
            os.replace(p, p.with_name(p.name + ".damaged"))
        except OSError:
            pass
        return []

    @staticmethod
    def _can_be_written(e):
        """An owed entry the notice writer can take: a code and its fields. Writes nothing."""
        try:
            code, fields = e
            ON.build_notice(code, written_by="scraper", **fields)
            return type(fields["target"]) is dict
        except MemoryError:                    # says nothing about the entry
            return True
        except Exception:                      # its text can hold what the entry holds
            return False

    def _drop_owed(self, p, raw, owed, good):
        """An entry that can never be written stops no run: it is logged by its place in the
        list, the whole list is kept beside it, and the list goes on without it."""
        self.problems.append("OWED_NOTICE_NOT_VALID")
        for n, e in enumerate(owed):
            if e not in good:
                self.log_error("OWED_NOTICE_NOT_VALID", {"file": p.name, "entry": n})
        try:
            G.write_durable(p.with_name(p.name + ".damaged"), raw)
        except OSError:
            return                             # not kept beside it: it stays, and is skipped again
        self._keep_owed(good)

    def _keep_owed(self, owed):
        try:
            G.write_durable(self.marks / "notices_owed.json", G.dump(owed))
        except OSError:
            self.problems.append("OWED_NOTICES_NOT_KEPT")
            self.log_error("OWED_NOTICES_NOT_KEPT", {"file": "notices_owed.json"})

    def send_owed(self):
        old = self._owed()
        left = [e for e in old if self._write_notice(*e) is None]
        if left != old:
            self._keep_owed(left)

    def record(self, key, words, dec, fetched):
        """The private record of one draw. None when it cannot be written: the draw goes on."""
        try:
            path, sha = EV.disagreement_record(
                self.staging, self.area / "disagreements", key, words, fetched,
                dec.unit_outcomes, self.run_id)
        except EV.EvidenceError:
            self.problems.append("RECORD_NOT_WRITTEN")
            return None
        rel = str(path.relative_to(self.root))
        self.records[rel] = sha
        return rel

    def source_notices(self, dec, fetched, stored):
        told = set()
        for n in dec.notices:
            if n.code == D.SLOT_NEVER_DRAWN:
                continue                       # after U3 confirms the stage
            target = {"date": n.key[0], "session": n.key[1]}
            if n.code == D.NOTHING_ADDED:
                self.notice(n.code, target=target, sources=dict(n.sources), period=n.period)
                continue
            told.add(n.key)                    # rule 2: the draw goes on without its record
            rec = self.record(n.key, n.sources, dec, fetched) or "NOT_WRITTEN"
            new = self.notice(n.code, target=target, sources=dict(n.sources), record=rec)
            if new is False and rec != "NOT_WRITTEN":
                self.notice("RECORD_WRITTEN", target=target, record=rec)
        # a site that has corrected its row gives no notice; its new row still goes into the record
        for k, d in dec.key_decisions.items():
            if k not in told and os.path.lexists(EV.record_path(self.area / "disagreements", k)):
                self.record(k, d.sources, dec, fetched)
        # REV9 3.3: also a draw that no page shows now. A stored draw is never rechecked (owner's
        # source rule 1, 2026-12-21): its record stays as it is and is not read
        try:
            old = [k for k in EV.recorded_keys(self.area / "disagreements")
                   if k not in dec.key_decisions and k not in stored]
        except OSError:
            self.problems.append("RECORD_NOT_WRITTEN")
            return
        for k in old:
            words = EV.words_now(k, fetched, dec.unit_outcomes)
            if set(words.values()) != {D.NOT_READ}:
                self.record(k, words, dec, fetched)

    def _slots(self):
        """The passed slots whose notice is still owed, one batch per hand-over."""
        try:
            o = json.loads((self.marks / "after_stage.json").read_bytes())
            return [{"last": tuple(b["last"]), "slots": [tuple(k) for k in b["slots"]]} for b in o]
        except FileNotFoundError:
            return []
        except (OSError, ValueError, KeyError, TypeError):
            raise G.GuardError("MARKS_NOT_USABLE") from None

    def _keep_slots(self, batches):
        G.write_durable(self.marks / "after_stage.json", G.dump(batches))

    def after_stage(self, newest):
        """SLOT_NEVER_DRAWN for the slots a staged version passed. The slots are on disk before
        the hand-over, so a stop after the stage loses no notice."""
        old, left = self._slots(), []
        for b in old:
            slots = b["slots"]
            if b["last"] in newest:
                slots = [k for k in slots if k not in newest and self._write_notice(
                    D.SLOT_NEVER_DRAWN, {"target": {"date": k[0], "session": k[1]}}) is None]
            if slots:
                left.append({"last": b["last"], "slots": slots})
        if left != old:
            self._keep_slots(left)

    # .. the fetch ..
    def _reader(self, plan, base):
        def nothing_seen(got):
            """REV9 7.1: an open intent gives its time to every key the next successful read shows.
            A run in which no page showed a draw is no such read: closing here would close an older
            intent for nothing, so it stays open, and this run's own with it."""
            self.got = got
            if len(PC.open_intake_intents(self.root / KNOWN_REL)) > 1:
                raise NothingSeen
            return [], got

        def read_keys():
            self.reader_called = True
            start = self.env.now()
            try:                               # again, directly before the first request
                self.window(read_authority(self.root))
            except Stop as e:
                if e.code != "FETCH_WINDOW_CLOSED":
                    raise IntakeAborted(e.code) from None
                self.closed_late = True
                return nothing_seen([])
            self.link = self.opened            # opened behind the plan, nothing sent yet
            got = []
            for pl in plan:
                sch = self.cfg.settings.schedule
                if pl.withheld:
                    got.append(S.not_fetched(pl, base["frontier"], self.env.now(), sch))
                    continue
                res = self.link.fetch(pl.page.host, pl.page.path)
                if not isinstance(res, S.FetchOutcome) \
                        or not S.good_time(res.request_time, start, self.env.now()):
                    raise IntakeAborted("TRANSPORT_FAULT")
                got.append(S.read_page(pl, res, base["frontier"], sch))
            self.last_fetch = self.env.now()
            seen = S.seen_keys(got, self.cfg.settings.schedule)
            return (seen, got) if seen else nothing_seen(got)
        return read_keys

    def intake(self, plan, base):
        """The one read of the run. On any stop inside it only the intent line, the request log
        and the run report are left (REV9 7.1, G-FAILED-RUN-WRITES)."""
        self.reader_called, self.closed_late, self.link = False, False, None
        code = None
        try:
            info, fetched = PC.outcome_known_intake(
                self.root / KNOWN_REL, self._reader(plan, base), source=INTAKE_SOURCE,
                _now=lambda: G.utc_text(self.env.now()))
        except NothingSeen:                    # a good run (10b) that read no draw
            fetched, info = self.got, {"known_utc": None, "keys_read": [], "keys_written": [],
                                       "adopted": [], "kept_open": True}
        except IntakeAborted as e:
            code = e.code
        except OSError:
            code = "INTAKE_ABORTED" if self.reader_called else "FLOOR_LOG_NOT_OPEN"
        except BaseException:                  # no text of it is kept: it can hold page content
            code = "INTAKE_ABORTED"
        if code == "FLOOR_LOG_NOT_OPEN":
            self.floor.write_failed(self.env.now())
            self._note(self.floor)
            try:
                self.finish(code, failed=True)
            except OSError:
                self.problems.append("REPORT_NOT_WRITTEN")
            raise Stop(code)
        if code is not None:
            self.finish(code, failed=True)
            raise Stop(code, EXIT_FAILED)
        if self.closed_late:
            raise Stop("FETCH_WINDOW_CLOSED")
        self.floor.line_durable(self.env.now())
        self.status["floor_log"] = self.floor.run(self.env.now())
        self._note(self.floor)
        return info, fetched

    # .. files ..
    def open_folder(self):
        now = G.utc_text(self.env.now())
        self.run_id = "scraper-" + now.replace("-", "").replace(":", "").replace(".", "") \
            + "-" + secrets.token_hex(4)
        self.folder = self.area / "runs" / self.run_id

    def put(self, name, data):
        EV.private_dir(self.folder)
        G.write_durable(self.folder / name, data)
        self.written[name] = hashlib.sha256(data).hexdigest()
        return self.folder / name

    def finish(self, code, failed=False, **more):
        """The request log and the run report; a good run also gets its step record."""
        try:
            recs = self.link.records() if self.link is not None else []
            recs = list(recs) if isinstance(recs, (list, tuple)) else []
        except Exception:
            recs = []
        log = EV.request_log(recs, self.cfg.allowed)
        self.put("request_log.jsonl", b"".join(
            json.dumps(r, sort_keys=True).encode("ascii") + b"\n" for r in log))
        rep = {"schema": "tfm.scraper_6p2.run_report.v1", "run_id": self.run_id, "code": code,
               "mode": "stage" if self.stage else "dry_run", "failed": failed,
               "config_sha256": self.cfg.sha256, "requests": len(log),
               "problems": sorted(set(self.problems)), **self.status, **more}
        self.put("run_report.json", G.dump(rep))

    def leave_report(self, code, failed=False):
        """A run that ends before its report makes none, except when the floor log has changed or an
        entry does not fit: the sha256 values the owner needs stand in no other place he reads."""
        st = self.status.get("floor_log")
        if "run_report.json" in self.written or not st \
                or not (st["changed_cases"] or st["entry"]):
            return
        if self.folder is None:
            self.open_folder()
        try:
            self.finish(code, failed=failed)
        except OSError:
            self.problems.append("REPORT_NOT_WRITTEN")

    def store_pages(self, fetched):
        for f in fetched:
            if f.body is not None:
                self.put(f"{f.unit.unit_id}_{EV.UNSEEN}.raw", f.body)

    # .. the whole run ..
    def open_link(self, allowed, **more):
        cfg = self.cfg
        self.opened = self.env.transport.open_run(dict(cfg.limits), allowed, **more)

    def go(self):
        cfg = self.cfg
        if self.stage:
            if cfg.unset:
                raise Stop("SETTINGS_NOT_SET", names=cfg.unset)
            self.image = G.ImageWait(self.root, self.root / STAGE_LOCK_REL, self.marks,
                                     self.notices, cfg.image_wait_notice_seconds)
        elif any(x != "stage_image_look_seconds" for x in cfg.unset):
            return self.plan_only()
        if self.env.transport is None:
            raise Stop("TRANSPORT_NOT_LANDED")
        if self.stage and self.env.stager is None:
            raise Stop("STAGER_NOT_LANDED")
        # before the intake: a setting the transport refuses leaves no intent line and no file
        self.open_link(cfg.allowed)
        EV.private_dir(self.staging)
        EV.private_dir(self.marks)
        while True:
            if self.stage:
                self.wait_for_image()
            # one run at a time: a run queued behind a good --stage sees the closed window
            with open(EV.private_dir(self.staging / "marks") / "run.lock", "ab") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if self.stage and self.image.look() != G.CLEAR:
                    continue
                try:
                    return self.locked()
                except Exception as e:
                    self.leave_report(e.code if isinstance(e, (Stop, G.GuardError))
                                      else "UNEXPECTED_ERROR",
                                      failed=not isinstance(e, (Stop, G.GuardError)))
                    raise

    def plan_only(self):
        base = read_authority(self.root)
        plan = S.make_plan(self.cfg, base["frontier"], self.env.now(), self.withhold)
        self.env.say(f"[dry-run] PLAN_ONLY: {len(plan)} page(s); nothing is fetched. "
                     f"Not set: {', '.join(self.cfg.unset)}")
        for pl in plan:
            self.env.say(f"[dry-run]   {pl.unit_id} {pl.page.host}{pl.page.path}")
        lim = self.cfg.limits
        for k in sorted(lim):                  # the text a site sees is not printed, only that it is set
            v = "NOT SET" if lim[k] is None else "set" if k == "user_agent" else lim[k]
            self.env.say(f"[dry-run]   limits.{k}: {v}")
        waits = [min(lim["backoff_start_seconds"] * 2 ** i, lim["backoff_ceiling_seconds"])
                 for i in range(lim["max_retries"])]
        self.env.say("[dry-run]   waits before a retry, in seconds: "
                     + (", then ".join(map(str, waits)) or "no retry"))
        return EXIT_OK

    def locked(self):
        env, cfg = self.env, self.cfg
        # every check is made after the wait, none before it only
        base = read_authority(self.root)
        self.trials()
        self.send_owed()
        if self.stage:
            self.after_stage(base["newest"])
            if base["pending"]:
                raise Stop("CANDIDATE_NOT_RELEASED", EXIT_WAIT)
        self.window(base)
        first_run = self.first_run_at()
        plan = S.make_plan(cfg, base["frontier"], env.now(), self.withhold)
        if not [p for p in plan if not p.withheld]:
            env.say("[scraper] NOTHING_DUE: no page can hold a new draw; no request")
            self.leave_report("NOTHING_DUE")
            return self._exit()
        # only the pages of this run that are not withheld: no redirect reaches another one. The
        # waits lie beside the run lock, one file for dry runs and stages
        self.open_link(tuple((p.page.host, p.page.path) for p in plan if not p.withheld),
                       waits=self.staging / "marks" / "host_waits.json")
        self.open_folder()
        info, fetched = self.intake(plan, base)
        # only from here on may a byte of a page reach disk
        self.store_pages(fetched)
        # a release can land while the pages are fetched. Stored draws are never rechecked (owner
        # 2026-12-21): from here on the run goes by the version that is released now
        try:
            base = read_authority(self.root)
        except Stop as e:
            self.finish(e.code)
            raise
        try:
            dec = D.decide(D.DecisionInput(
                units=tuple(f.unit for f in fetched), published=base["stored"],
                settings=cfg.settings, now=self.last_fetch, provenance=dict(cfg.provenance),
                last_added_at=min(base["added"], self.last_fetch), first_run_at=first_run))
            rows = EV.bind_rows(dec, fetched)
        except (D.DecisionInputError, EV.EvidenceError) as e:
            code = e.code
        else:
            code = None
        if code is not None:
            self.finish(code)
            raise Stop(code, EXIT_FAILED)
        q = EV.quarantine(dec, fetched)
        if q is not None:
            self.put(f"quarantine_{EV.UNSEEN}.json", q)
        report = G.dump(EV.stage_report(
            mode="stage" if self.stage else "dry_run", run_id=self.run_id,
            config_sha256=cfg.sha256, base=base, plan=plan, fetched=fetched, decision=dec,
            schedule=cfg.settings.schedule, info=info))
        path = self.put("stage_report.json", report)
        self.source_notices(dec, fetched, base["stored"])
        result, label = "DRY_RUN", None
        if self.stage:
            result, label = self.hand_over(dec, rows, base, info, path, report)
        self.finish("OK", stage_result=result, staged=label, append=len(rows), **self.stage_code)
        approvals = self.floor.approval_sha
        self.put("step_record.json", G.dump({
            "schema": "tfm.scraper_6p2.step_record.v1", "run_id": self.run_id,
            "inputs": {self.config_name: cfg.sha256, "base_version": base["id"].sha256,
                       "approvals": approvals},
            "outputs": dict(self.written), "disagreement_records": self.records}))
        if approvals:
            try:
                self.floor.approvals_recorded(approvals)
            except G.GuardError as e:          # the next step record names them again
                self.problems.append(e.code)
        held = len(dec.lists["held_keys"])
        env.say(f"[{'stage' if self.stage else 'dry-run'}] run {self.run_id}: "
                f"{len(fetched)} page(s), {len(dec.key_decisions)} new draw(s) seen, "
                f"{len(rows)} accepted for append, {held} held; result {result}"
                + (f" {label}" if label else ""))
        if result == "REFUSED":
            raise Stop("STAGE_REFUSED")
        if result == "WAITS":
            raise Stop("STAGE_WAITS", EXIT_WAIT)
        return self._exit()

    def hand_over(self, dec, rows, base, info, path, report):
        if not rows:
            return "NOTHING_TO_STAGE", None
        # a batch whose version was never staged is dropped; one still owed its notice is kept
        old = self._slots()
        batches = [b for b in old if b["last"] in base["newest"]]
        slots = [n.key for n in dec.notices if n.code == D.SLOT_NEVER_DRAWN]
        if slots:
            batches.append({"slots": slots, "last": dec.prefix_physical[-1]})
        if batches != old:
            self._keep_slots(batches)
        try:
            res = self.env.stager.stage(StageRequest(
                root=str(self.root), rows=tuple(rows), base_version_id=base["id"].version_id,
                base_sha256=base["id"].sha256, new_lineage=dec.new_lineage,
                known_utc=info["known_utc"], run_id=self.run_id, stage_report_path=str(path),
                stage_report_sha256=hashlib.sha256(report).hexdigest(),
                image_look=self.image.look_held))
            status, name = res.status, res.version_id
        except Exception:                      # its message can name a staged file
            status, name = "REFUSED", None
        else:                                  # a fixed word only: no name, digest or value
            code = getattr(res, "code", None)
            if type(code) is str and code != status and re.fullmatch(r"[A-Z_]{1,40}", code):
                self.stage_code = {"stage_code": code}
        if status not in ("STAGED", "NO_CHANGE", "WAITS"):
            return "REFUSED", None
        if status != "STAGED":
            return status, None
        # the stage counts only when the candidate pointer shows exactly these draws
        try:
            now = read_authority(self.root)
        except Stop:
            return "REFUSED", None
        want = {**base["stored"], **{(r["date"], r["session"]): r["draw"] for r in rows}}
        if not now["pending"] or now["newest"] != want:
            return "REFUSED", None
        self.after_stage(now["newest"])
        try:
            return "STAGED", name_for_output(name, False)
        except StagedLabelError:
            return "STAGED", None

    def _exit(self):
        if self.problems:
            self.env.say("[scraper] " + ", ".join(sorted(set(self.problems))))
            return EXIT_NOTICE
        return EXIT_OK


# --- the command -----------------------------------------------------------------------------

def compare(env, folders):
    reports, bad = [], False
    try:
        for f in folders:
            reports.append(json.loads((Path(f) / "stage_report.json").read_bytes()))
        res = EV.accepted_then_skipped(reports)
    except (OSError, ValueError, KeyError, TypeError):
        bad = True
    if bad:
        raise Stop("REPORT_NOT_READ")
    env.say(f"[compare] {res['runs']} run(s): {res['count']} draw(s) accepted once and later "
            f"passed as never drawn{': ' + ', '.join(res['keys']) if res['keys'] else ''}")
    return EXIT_OK


class _Parser(argparse.ArgumentParser):
    def error(self, message):                  # argparse would echo the rejected text
        raise Stop("BAD_OPTION")


def parse_args(argv):
    ap = _Parser(description="Daily 3 scraper, unit U4 (dry run by default)", allow_abbrev=False)
    ap.add_argument("--stage", action="store_true")
    ap.add_argument("--compare", nargs="+", metavar="DIR")
    ap.add_argument("--withhold", action="append", default=[], choices=D.SOURCES,
                    help="dry run only: leave this source out (REV9 3.6, scenarios 3 and 4)")
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--config", default=None)
    ap.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--recent", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.json or a.recent:
        raise Stop("OLD_OPTION_REFUSED")
    if (a.withhold or a.compare) and a.stage:
        raise Stop("BAD_OPTION")
    return a


def real_stager(root):
    """The real stage, or None while the owner's config of the real stream is absent. The stage asks
    the config again after the fetch; one that is damaged or is for another stream ends the run here,
    before any request."""
    from scripts import stage_release as SR
    if not os.path.lexists(REPO / SR.REAL_CONFIG_REL):
        return None
    try:
        binding = SR.load_real_binding(REPO)
    except SR.Refused as e:                    # a fixed word
        raise Stop(str(e)) from None
    if (binding.root, binding.lineage) != (root, read_authority(root)["id"].dataset_lineage_id):
        raise Stop("REAL_BINDING_MISMATCH")
    return SR.RealStager(REPO)


def main(argv=None, env=None):
    own = env is None
    if own:
        from utils.scraper_transport_adapter import TransportAdapter
        env = Env(transport=TransportAdapter())
    run = None
    try:
        a = parse_args(argv)
        if a.compare:
            return compare(env, a.compare)
        path = a.config or Path(a.root) / CONFIG_REL
        cfg = load_config(path)
        run = Run(env, a.root, cfg, a.stage, a.withhold, EV.input_name(path, a.root))
        if own and a.stage:
            env.stager = real_stager(run.root)
        return run.go()
    except ConfigError as e:
        stop = Stop("CONFIG_REFUSED", names=e.problems)
    except Stop as e:
        stop = e
    except G.GuardError as e:
        stop = Stop(e.code)
    except Exception as e:                     # the type only: a message can hold content
        stop = Stop("UNEXPECTED_ERROR", EXIT_FAILED, (type(e).__name__,))
    more = sorted(set(run.problems)) if run else []
    env.say("[scraper] " + stop.code + (": " + ", ".join(stop.names) if stop.names else "")
            + (" (" + ", ".join(more) + ")" if more else ""))
    return stop.exit_code


if __name__ == "__main__":
    sys.exit(main())
