#!/usr/bin/env python3
"""utils/draw_source_decide.py - scraper unit U2: merge and decide.

Given parsed sightings from the four sources and the stored record, decide which new
draws of the Daily 3 stream may be appended, and say why every other new draw waits.

Governing text (round 3): the owner's eight source rules of 2026-12-21 11:48 AM, his
answers U1-U6 of 12:05 PM and the lead's keep/change/remove table. REV9 of the 6-P2
scraper instructions still governs what those leave untouched: stored order, the walk
and the cut to whole dates (sections 4.3-4.5) and "no draw value in any notice" (5.3).

The rules, as built:
1. Append only. Only draws after the last stored one are decided. A stored draw is never
   checked against any site; a site that differs on one stops nothing.
2. The official site (O) has the draw and it passes rule 6: accepted on O alone. A backup
   site that differs gets a record request and a BACKUP_DIFFERS notice request in every
   run that sees the difference, appended or held (round 3b). U4 keeps one notice and one
   record per draw key, so the owner is told once. Nothing stops.
3. Inside O's reach, O lacks the draw (or O is unread): OFFICIAL_NOT_YET, a quiet wait with
   a log line. Once `official_late_notice_seconds` has passed since the draw's scheduled
   time, the draw is taken if two backup sites agree, with a BACKUPS_AFTER_WAIT log line.
4. Older than O's reach: two backup sites must agree, at once (U5).
5. Two sites agree = lottery.net plus one of lotterycorner and lotteryextreme. A differing
   third site gets a log line only (U3).
6. Before a draw is added: a valid date, midday or evening, a plain int 0-999 as the value,
   not already stored. A row whose value fails is not used: that source counts as unread
   for that draw. Round 3c (owner 2026-12-21 2:28 PM): a draw's place is its date and
   session on the draw calendar, nothing else. Draw numbers never place, block, skip or
   reject anything; a site's number is only carried in the decision. The anchor is the last
   stored draw, from the stored record; no site is asked about it.
7. The walk goes slot by slot on the calendar from the anchor. A missing draw holds back
   every later one, then the cut to whole dates. A slot is passed as never drawn only when
   its skip wait has passed (`never_drawn_wait_seconds`, from its draw time; round 3d,
   owner 2026-12-21 3:37 PM ruling 3, start value 7 days, separate from rule 3's wait), no
   source shows a row for it, a read source shows a later slot, (s509a's guards) at least
   one source was read for its date and every page covering its date was read this run,
   and (round 3d ruling 2) the sources that could have added it were read for its date:
   O, or lottery.net plus one of lotterycorner and lotteryextreme. One site's silence is
   not enough.
8. Notices: BACKUP_DIFFERS (rule 2), SLOT_NEVER_DRAWN (a slot passed as never drawn, asked
   for in the run whose append passes it) and NOTHING_ADDED (nothing appended for
   `stall_notice_seconds` since the later of the last draw added and the first run, both
   passed in by U4; repeated every `official_late_repeat_seconds`). Nothing else here asks
   for a notice.

U1: if the slot after the anchor is the evening of the anchor's own date (today
2026-02-26; found, not hardcoded), it goes in with the later new draws and the decision
marks the version as a new lineage (`new_lineage`). It never stops a run.
U4: lotteryextreme is used only for draws past the wait and draws older than O's reach.
U6: a failed, short or unparseable page, or one with a row outside its own dates, means
that source is unread for its dates. No page stops a run.

What this module is, and is not:
- It is pure. It reads no file, writes no file, prints nothing, opens no socket and has no
  clock of its own. Every input is passed in by the caller (U4 later).
- It never puts a draw value, or a digest made from one, into its report, a notice request
  or an exception. Sighting values are compared in memory only.
- Every config value is a required argument with no code default.
- `now` is the run clock, read by the caller after its last fetch. A fetched page whose
  request time is later than `now` is refused.

Order words: physical order is real time (midday before evening on a date); stored order is
the dataset's order (evening before midday on a date). The walk runs in physical order;
append records come out in stored order (REV9 4.1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date as _date, datetime, timedelta
from zoneinfo import ZoneInfo

# --- keys and the two orders (REV9 4.1) ----------------------------------------------

MIDDAY = "midday"
EVENING = "evening"
SESSIONS = (MIDDAY, EVENING)
_PHYS_RANK = {MIDDAY: 0, EVENING: 1}

# --- sources (REV9 3.1) --------------------------------------------------------------

SRC_O = "official"            # O: the official California Lottery site
SRC_NET = "lottery_net"       # N: lottery.net
SRC_CORNER = "lotterycorner"  # one U member
SRC_EXTREME = "lotteryextreme"  # the other U member
SOURCES = (SRC_O, SRC_NET, SRC_CORNER, SRC_EXTREME)
BACKUPS = (SRC_NET, SRC_CORNER, SRC_EXTREME)
U_MEMBERS = (SRC_CORNER, SRC_EXTREME)

ST_OK = "ok"
ST_FAILED = "failed"
ST_NOT_FETCHED = "not_fetched"
UNIT_STATUSES = (ST_OK, ST_FAILED, ST_NOT_FETCHED)

RUN_OK = "OK"
RUN_STOPPED = "STOPPED"

# --- codes ---------------------------------------------------------------------------

# per draw
ACCEPTED = "ACCEPTED"
SINGLE_SOURCE = "SINGLE_SOURCE"
SOURCE_DISAGREE = "SOURCE_DISAGREE"
OFFICIAL_NOT_YET = "OFFICIAL_NOT_YET"
NOT_SIGHTED = "NOT_SIGHTED"
# notices (rule 8)
BACKUP_DIFFERS = "BACKUP_DIFFERS"
SLOT_NEVER_DRAWN = "SLOT_NEVER_DRAWN"  # a slot passed as never drawn (round 3c); also a log line
NOTHING_ADDED = "NOTHING_ADDED"
# log lines (no notice)
THIRD_SITE_DIFFERS = "THIRD_SITE_DIFFERS"
SOURCE_UNREAD = "SOURCE_UNREAD"
BACKUPS_AFTER_WAIT = "BACKUPS_AFTER_WAIT"  # rule 3: taken from two backups after the wait
# why a source is unread for one draw (rule 6): the reason of a SOURCE_UNREAD log line
BAD_VALUE = "BAD_VALUE"
# run
PLAN_REFUSED = "PLAN_REFUSED"
# walk and cut
DEFERRED = "DEFERRED"
DEFERRED_MIDDAY_TAIL = "DEFERRED_MIDDAY_TAIL"
DEFERRED_NEW_LINEAGE = "DEFERRED_NEW_LINEAGE"
SLOT_NOT_SHOWN = "SLOT_NOT_SHOWN"  # the walk waits at a slot no source shows
END_OF_EVIDENCE = "END_OF_EVIDENCE"
NOT_ACCEPTED = "NOT_ACCEPTED"
# unit outcomes
SOURCE_FETCH_FAILED = "SOURCE_FETCH_FAILED"
SOURCE_LAYOUT_CHANGED = "SOURCE_LAYOUT_CHANGED"
SOURCE_CONFLICT = "SOURCE_CONFLICT"
FUTURE_KEY = "FUTURE_KEY"
MALFORMED_ROW = "MALFORMED_ROW"
PAGE_INCOMPLETE = "PAGE_INCOMPLETE"
ROW_OUTSIDE_DATES = "ROW_OUTSIDE_DATES"  # U6: a row dated outside the page's own dates

# source status words used in reports and notice requests (never a value)
AGREES = "agrees"
DIFFERS = "differs"
NO_ROW = "no row"
NOT_READ = "not read"
ROW_SHOWN = "row"  # a row with nothing to compare it with yet

PROVENANCE_WORDS = ("DOCUMENTED", "INFERENCE", "UNKNOWN")


class DecisionInputError(ValueError):
    """A structurally bad input. Its message holds a code and field, unit or key names
    only: never a value and never a sighting's repr (G-NO-VALUE-ALL-SURFACES)."""

    def __init__(self, code: str, where: str = ""):
        self.code = code
        self.where = where
        super().__init__(f"{code}: {where}" if where else code)


# --- input types ---------------------------------------------------------------------

@dataclass(frozen=True)
class Sighting:
    """One parsed row of one source page. `value` is never shown (repr=False)."""
    source: str
    date: str
    session: str
    value: object = field(repr=False)
    draw_number: object = None    # the site's draw number; carried, never decides
    session_label: object = None  # the label the page showed; carried, never decides

    @property
    def key(self):
        return (self.date, self.session)


@dataclass(frozen=True)
class SourceUnit:
    """One fetched (or not fetched) page of one source. `dates` are the dates the page
    covers; they decide "no row" against "not read" and O's reach."""
    unit_id: str
    source: str
    status: str
    request_time: object  # epoch seconds of this page's request; None when not fetched
    complete: bool
    dates: tuple
    sightings: tuple = ()
    failure_code: object = None


@dataclass(frozen=True)
class Settings:
    """Required config values. No field has a default."""
    schedule: object
    official_late_notice_seconds: object   # rule 3: the wait before the backups
    official_late_repeat_seconds: object   # rule 8b: the stall notice repeat
    stall_notice_seconds: object           # rule 8b: owner's start value 48 h
    never_drawn_wait_seconds: object       # rule 7 skip wait: owner's start value 7 days


@dataclass(frozen=True)
class DecisionInput:
    units: tuple
    published: dict          # every stored key -> its value (the whole stored record)
    settings: Settings
    now: float               # the run clock, read after the last fetch
    provenance: dict = field(default_factory=dict)
    # rule 8b: the stall clock runs from the later of these two (epoch seconds, both
    # required; the None defaults only keep the field order and are refused)
    last_added_at: object = None  # when the last draw was added to the stored record
    first_run_at: object = None   # when the scraper first ran


# --- output types --------------------------------------------------------------------

@dataclass(frozen=True)
class KeyDecision:
    key: tuple
    code: str
    sources: dict          # source -> status word; never a value
    number: object = None
    number_source: object = None
    notes: tuple = ()


@dataclass(frozen=True)
class NoticeRequest:
    code: str
    key: object
    sources: dict
    period: int = 0
    record_required: bool = False


@dataclass(frozen=True)
class Decision:
    run_status: str
    primary_code: object
    key_decisions: dict
    prefix_physical: tuple
    append_stored: tuple
    deferred: tuple
    walk: dict
    reach: dict
    new_lineage: object      # the key that makes this version a new lineage, or None
    notices: tuple
    log: tuple               # (code, key, source or None): log lines, no notice
    lists: dict
    unit_outcomes: dict
    coverage: dict
    sighted_keys: tuple
    raw_page_hold: dict
    provenance: dict
    refusal_reasons: tuple = ()

    def to_report(self) -> dict:
        """A JSON-safe report: keys, codes, counts, source names. No value, no digest."""
        def kt(k):
            return key_text(k) if isinstance(k, tuple) else k

        def conv(x):
            if isinstance(x, tuple) and len(x) == 2 and all(isinstance(p, str) for p in x) \
                    and x[1] in SESSIONS:
                return key_text(x)
            if isinstance(x, dict):
                return {str(kt(k)): conv(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [conv(v) for v in x]
            if isinstance(x, KeyDecision):
                return {"key": kt(x.key), "code": x.code, "sources": conv(x.sources),
                        "number": x.number, "number_source": x.number_source,
                        "notes": list(x.notes)}
            if isinstance(x, NoticeRequest):
                return {"code": x.code, "key": conv(x.key), "sources": conv(x.sources),
                        "period": x.period, "record_required": x.record_required}
            return x

        return {
            "run_status": self.run_status,
            "primary_code": self.primary_code,
            "refusal_reasons": list(self.refusal_reasons),
            "key_decisions": conv(self.key_decisions),
            "prefix_physical": conv(self.prefix_physical),
            "append_stored": conv(self.append_stored),
            "deferred": conv(self.deferred),
            "walk": conv(self.walk),
            "reach": conv(self.reach),
            "new_lineage": conv(self.new_lineage),
            "notices": conv(self.notices),
            "log": conv(self.log),
            "lists": conv(self.lists),
            "unit_outcomes": conv(self.unit_outcomes),
            "coverage": conv(self.coverage),
            "sighted_keys": conv(self.sighted_keys),
            "raw_page_hold": conv(self.raw_page_hold),
            "provenance": conv(self.provenance),
            "independence_note": "Agreement counts do not show that sources are independent.",
        }


# --- key helpers ---------------------------------------------------------------------

def is_valid_key(key) -> bool:
    if not (isinstance(key, tuple) and len(key) == 2):
        return False
    d, s = key
    if not isinstance(d, str) or s not in SESSIONS or len(d) != 10:
        return False
    try:
        return _date.fromisoformat(d).isoformat() == d
    except ValueError:
        return False


def phys(key):
    """Physical (real-time) order: midday before evening (REV9 4.1)."""
    return (key[0], _PHYS_RANK[key[1]])


def stored(key):
    """Stored order: the raw (date, session) tuple, evening before midday
    (REV9 4.1; docs/DAILY3_CONSUMER_CONTRACT_v1.md:444-451)."""
    return (key[0], key[1])


def next_slot(key):
    """The next slot on the draw calendar: midday, then evening, every day."""
    d, s = key
    if s == MIDDAY:
        return (d, EVENING)
    return ((_date.fromisoformat(d) + timedelta(days=1)).isoformat(), MIDDAY)


def key_text(key) -> str:
    return f"{key[0]} {key[1]}"


def scheduled_epoch(key, schedule) -> float:
    """The scheduled draw time of a key (REV9 5.4.6), from the required schedule."""
    tz = ZoneInfo(schedule["timezone"])
    hh, mm, ss = (int(p) for p in schedule[key[1]].split(":"))
    d = _date.fromisoformat(key[0])
    return datetime(d.year, d.month, d.day, hh, mm, ss, tzinfo=tz).timestamp()


_ASCII_DIGITS = frozenset("0123456789")


def _clock_text_ok(t) -> bool:
    """A schedule time is exactly "HH:MM:SS" in ASCII digits, a real time of day."""
    if not isinstance(t, str) or len(t) != 8 or t[2] != ":" or t[5] != ":":
        return False
    parts = (t[0:2], t[3:5], t[6:8])
    if not all(len(p) == 2 and set(p) <= _ASCII_DIGITS for p in parts):
        return False
    hh, mm, ss = (int(p) for p in parts)
    return hh < 24 and mm < 60 and ss < 60


def _finite_number(x) -> bool:
    """A real, finite number: not a bool, not NaN, not +inf or -inf."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:
        # an int too large for a float (10**400) is refused, not a raw crash
        return False


def value_shape_ok(v) -> bool:
    """Rule 6: the dataset's `draw` is a JSON integer, 0 <= draw <= 999
    (docs/DAILY3_CONSUMER_CONTRACT_v1.md section 9, MUST 5). Only a plain int passes:
    not a bool, not a str such as "007", not a float, not a subclass of int."""
    return type(v) is int and 0 <= v <= 999


# --- settings ------------------------------------------------------------------------

_SECONDS_SETTINGS = ("official_late_notice_seconds", "official_late_repeat_seconds",
                     "stall_notice_seconds", "never_drawn_wait_seconds")


def settings_problems(settings) -> list:
    """Reasons a Settings object cannot be used. Empty list = usable. A missing value
    refuses the run before any request."""
    out = []
    sch = getattr(settings, "schedule", None)
    if not isinstance(sch, dict) or not all(k in sch for k in ("timezone", MIDDAY, EVENING)):
        out.append("SCHEDULE_MISSING")
    else:
        try:
            if not isinstance(sch["timezone"], str):
                raise ValueError
            ZoneInfo(sch["timezone"])
            for s in SESSIONS:
                if not _clock_text_ok(sch[s]):
                    raise ValueError
        except Exception:
            out.append("SCHEDULE_INVALID")
    for name in _SECONDS_SETTINGS:
        v = getattr(settings, name, None)
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            out.append(name.upper() + "_MISSING")
    return out


def late_period(sched_time: float, now: float, notice_s: int, repeat_s: int):
    """None before the set time; 0 at it; one more period per further repeat. The clock
    runs from the scheduled draw time."""
    elapsed = now - sched_time
    if elapsed < notice_s:
        return None
    return int((elapsed - notice_s) // repeat_s)


# --- input validation ----------------------------------------------------------------

# The codes a caller may put in a failed unit's `failure_code`: the unit codes U2 itself
# gives a page.
UNIT_FAILURE_CODES = frozenset((SOURCE_FETCH_FAILED, SOURCE_LAYOUT_CHANGED, PAGE_INCOMPLETE,
                                MALFORMED_ROW, FUTURE_KEY, SOURCE_CONFLICT,
                                ROW_OUTSIDE_DATES))


def _validate_input(inp: DecisionInput):
    if not isinstance(inp.published, dict) or not inp.published:
        raise DecisionInputError("PUBLISHED_EMPTY", "published")
    for k, v in inp.published.items():
        if not is_valid_key(k) or v is None:
            raise DecisionInputError("BAD_PUBLISHED_ROW", "published")
    if not _finite_number(inp.now):
        raise DecisionInputError("BAD_CLOCK", "now")
    for name in ("last_added_at", "first_run_at"):
        t = getattr(inp, name)
        if not _finite_number(t) or t > inp.now:
            raise DecisionInputError("BAD_STALL_CLOCK", name)
    if not isinstance(inp.units, tuple):
        raise DecisionInputError("BAD_UNIT", "units")
    ids = set()
    for u in inp.units:
        if not isinstance(u, SourceUnit):
            raise DecisionInputError("BAD_UNIT", "units")
        if not isinstance(u.unit_id, str) or not u.unit_id:
            raise DecisionInputError("BAD_UNIT_ID", "units")
        if u.unit_id in ids:
            raise DecisionInputError("DUPLICATE_UNIT", u.unit_id)
        ids.add(u.unit_id)
        if u.source not in SOURCES:
            raise DecisionInputError("UNKNOWN_SOURCE", u.unit_id)
        if u.status not in UNIT_STATUSES:
            raise DecisionInputError("BAD_STATUS", u.unit_id)
        if u.status == ST_OK and not isinstance(u.request_time, (int, float)):
            raise DecisionInputError("NO_REQUEST_TIME", u.unit_id)
        if u.status == ST_OK and not _finite_number(u.request_time):
            # NaN compares False with every time, so no row would ever be "future"
            raise DecisionInputError("BAD_REQUEST_TIME", u.unit_id)
        if u.status == ST_OK and u.request_time > inp.now:
            # a page fetched after the run clock: FUTURE_KEY would be switched off
            raise DecisionInputError("BAD_REQUEST_TIME", u.unit_id)
        if not (u.failure_code is None
                or (type(u.failure_code) is str and u.failure_code in UNIT_FAILURE_CODES)):
            raise DecisionInputError("BAD_FAILURE_CODE", u.unit_id)
        if type(u.complete) is not bool:  # "no" is truthy
            raise DecisionInputError("BAD_COMPLETE", u.unit_id)
        if not isinstance(u.sightings, tuple):
            raise DecisionInputError("BAD_SIGHTINGS", u.unit_id)
        for s in u.sightings:
            if not isinstance(s, Sighting) or s.source != u.source:
                raise DecisionInputError("SIGHTING_SOURCE_MISMATCH", u.unit_id)
        # a unit's dates decide "no row" against "not read" and O's reach; they must be
        # real and non-empty. A row outside them fails the page (U6), in _read_units.
        if not isinstance(u.dates, tuple) or not u.dates:
            raise DecisionInputError("UNIT_DATES_EMPTY", u.unit_id)
        if any(not (isinstance(d, str) and is_valid_key((d, MIDDAY))) for d in u.dates):
            raise DecisionInputError("UNIT_DATES_INVALID", u.unit_id)
        if len(set(u.dates)) != len(u.dates):
            raise DecisionInputError("UNIT_DATES_INVALID", u.unit_id)
    if not isinstance(inp.provenance, dict):
        raise DecisionInputError("BAD_PROVENANCE", "provenance")
    for p in inp.provenance.values():
        if p not in PROVENANCE_WORDS:
            raise DecisionInputError("BAD_PROVENANCE", "provenance")


def _row_ok(s: Sighting) -> bool:
    # round 3c: a draw number never rejects a row; only the key and a value count here
    return is_valid_key(s.key) and s.value is not None


# --- the decision ----------------------------------------------------------------------

def _read_units(inp, sched):
    """U6: a unit is read only when fetched, whole, and every row is well formed, held at
    its request time (the bad-page rule) and consistent with the source's other pages.
    Returns (outcomes, live ids, valid sightings on live units, self conflicts)."""
    fail = {}
    valid = []
    for u in inp.units:
        if u.status == ST_FAILED:
            fail[u.unit_id] = u.failure_code or SOURCE_FETCH_FAILED
            continue
        if u.status != ST_OK:
            continue
        if not u.complete:
            fail[u.unit_id] = PAGE_INCOMPLETE
        for s in u.sightings:
            if not _row_ok(s):
                fail.setdefault(u.unit_id, MALFORMED_ROW)
            elif s.date not in u.dates:
                fail.setdefault(u.unit_id, ROW_OUTSIDE_DATES)
            elif sched(s.key) > u.request_time:
                fail.setdefault(u.unit_id, FUTURE_KEY)
            else:
                valid.append((u.unit_id, s))
    # one source with two values for one key across its own pages: those pages fail
    per = {}
    for uid, s in valid:
        if uid not in fail:
            per.setdefault((s.source, s.key), []).append((uid, s))
    conflicts = []
    for (src, key), lst in per.items():
        if any(s.value != lst[0][1].value for _, s in lst[1:]):
            conflicts.append((src, key))
            for uid, _ in lst:
                fail[uid] = SOURCE_CONFLICT
    outcomes = {}
    for u in inp.units:
        if u.unit_id in fail:
            outcomes[u.unit_id] = "failed:" + fail[u.unit_id]
        else:
            outcomes[u.unit_id] = "read" if u.status == ST_OK else "not_fetched"
    live = {u.unit_id for u in inp.units if u.status == ST_OK and u.unit_id not in fail}
    return outcomes, live, [(uid, s) for uid, s in valid if uid in live], conflicts


def decide(inp: DecisionInput) -> Decision:
    """Decide one run: read the units (U6), judge every draw after the anchor by rules
    2-6, walk the calendar (rule 7), cut to whole dates, then the notices (rule 8)."""
    _validate_input(inp)
    st = inp.settings
    published = inp.published

    raw_hold = {"applies": any(u.status == ST_OK for u in inp.units),
                "reason": "RAW_PAGES_FETCHED",
                "fetched_units": sum(1 for u in inp.units if u.status == ST_OK),
                "first_request_time": min((u.request_time for u in inp.units
                                           if u.status == ST_OK), default=None)}
    prov = {s: inp.provenance.get(s, "UNKNOWN") for s in SOURCES}

    probs = settings_problems(st)
    if probs:
        return Decision(
            run_status=RUN_STOPPED, primary_code=PLAN_REFUSED, key_decisions={},
            prefix_physical=(), append_stored=(), deferred=(), walk={}, reach={},
            new_lineage=None, notices=(), log=(), lists={}, unit_outcomes={}, coverage={},
            sighted_keys=(), raw_page_hold=raw_hold, provenance=prov,
            refusal_reasons=tuple(probs))

    cache = {}

    def sched(k):
        if k not in cache:
            cache[k] = scheduled_epoch(k, st.schedule)
        return cache[k]

    def past_wait(k):
        return late_period(sched(k), inp.now, st.official_late_notice_seconds,
                           st.official_late_repeat_seconds) is not None

    def past_skip_wait(k):  # round 3d ruling 3: the skip's own wait, from k's draw time
        return late_period(sched(k), inp.now, st.never_drawn_wait_seconds,
                           st.official_late_repeat_seconds) is not None

    outcomes, live, valid, self_conflicts = _read_units(inp, sched)
    sighted = tuple(sorted({s.key for _, s in valid}, key=phys))
    anchor = max(published, key=phys)

    # O's reach (U5): from the earliest date any O page covers, read or not. A draw inside
    # it that O does not show, or whose O page was not read, waits under rule 3. No O page
    # at all: no reach is known, and every draw waits under rule 3.
    o_dates = [d for u in inp.units if u.source == SRC_O for d in u.dates]
    reach_from = min(o_dates) if o_dates else None
    o_read = any(u.unit_id in live and u.source == SRC_O for u in inp.units)

    def before_reach(k):
        return reach_from is not None and k[0] < reach_from

    def ext_usable(k):  # U4
        return before_reach(k) or past_wait(k)

    # every sighting by source and key; then the one row per source a draw may use
    seen = {src: {} for src in SOURCES}
    for _, s in valid:
        seen[s.source].setdefault(s.key, []).append(s)
    log = []

    unread = {}  # (src, key) -> reason: a row this source showed but may not use

    def usable(src, k):
        """The source's row for k, or None. Rule 6: a value of the wrong shape on any of
        its pages means that source is unread for this draw. A number never does."""
        lst = seen[src].get(k)
        if not lst or (src == SRC_EXTREME and not ext_usable(k)):
            return None
        if (src, k) not in unread:
            unread[(src, k)] = BAD_VALUE if any(not value_shape_ok(s.value)
                                                for s in lst) else None
        return None if unread[(src, k)] else lst[0]

    def read_for(src, k):
        if src == SRC_EXTREME and not ext_usable(k):
            return False
        if unread.get((src, k)):
            return False
        return any(u.source == src and u.unit_id in live and k[0] in u.dates
                   for u in inp.units)

    def carried_number(k):
        """Round 3c: a site's number is only carried (O's, else lotteryextreme's, from a
        usable row with one plain non-negative int). It never decides anything."""
        for src in (SRC_O, SRC_EXTREME):
            if usable(src, k) is not None:
                ns = {s.draw_number for s in seen[src][k]
                      if type(s.draw_number) is int and s.draw_number >= 0}
                if len(ns) == 1:
                    return next(iter(ns)), src
        return None, None

    new_keys = sorted({k for src in SOURCES for k in seen[src] if phys(k) > phys(anchor)},
                      key=phys)

    # ----- per-draw decision (rules 2-6)
    def words(k, rows, ref):
        out = {}
        for src in SOURCES:
            r = rows.get(src)
            if r is None:
                out[src] = NO_ROW if read_for(src, k) else NOT_READ
            elif ref is None:
                out[src] = ROW_SHOWN
            else:
                out[src] = AGREES if r.value == ref else DIFFERS
        return out

    dec = {}
    from_backups = set()  # rule 3: inside O's reach, taken from the backups after the wait
    for k in new_keys:
        rows = {src: r for src in SOURCES for r in (usable(src, k),) if r is not None}
        n, nsrc = carried_number(k)
        notes = ()
        o = rows.get(SRC_O)
        if o is not None:  # rule 2
            w = words(k, rows, o.value)
            differ = tuple(s for s in BACKUPS if w[s] == DIFFERS)
            if differ:
                notes += (BACKUP_DIFFERS,)
            dec[k] = KeyDecision(k, ACCEPTED, w, n, nsrc, notes)
            continue
        if not before_reach(k) and not past_wait(k):  # rule 3, U5
            log.append((OFFICIAL_NOT_YET, k, SRC_O, None))
            dec[k] = KeyDecision(k, OFFICIAL_NOT_YET, words(k, rows, None), n, nsrc, notes)
            continue
        # rules 3 (past the wait), 4 and 5: lottery.net plus one U member
        net = rows.get(SRC_NET)
        ref = net.value if net is not None else \
            next((rows[s].value for s in U_MEMBERS if s in rows), None)
        w = words(k, rows, ref)
        if net is not None and any(w[s] == AGREES for s in U_MEMBERS):
            for s in U_MEMBERS:
                if w[s] == DIFFERS:
                    log.append((THIRD_SITE_DIFFERS, k, s, None))
            code = ACCEPTED
            if not before_reach(k):
                from_backups.add(k)
        elif not rows:
            code = NOT_SIGHTED
        elif any(v == DIFFERS for v in w.values()):
            code = SOURCE_DISAGREE
        else:
            code = SINGLE_SOURCE
        dec[k] = KeyDecision(k, code, w, n, nsrc, notes)

    # ----- rule 7: the walk by the calendar (round 3c), then the cut to whole dates
    for (src, k), why in sorted(unread.items(), key=lambda kv: (phys(kv[0][1]), kv[0][0])):
        if why:
            log.append((SOURCE_UNREAD, k, src, why))
    # the latest slot a read source shows (lotteryextreme inside its wait is not read, U4)
    last_shown = max((k for k in new_keys
                      if any(k in seen[src] and (src != SRC_EXTREME or ext_usable(k))
                             for src in SOURCES)), key=phys, default=None)

    def slot_state(k):
        if k in dec:
            return "row"  # some source shows a row: rules 2-5 decide it
        if last_shown is None or phys(k) > phys(last_shown):
            return "end"
        # no source shows k and a read source shows a later slot. s509a adds two guards:
        # some source was read for k's date, and no page covering that date went unread
        # this run (a failed fetch must not pass a draw that page would have shown).
        # Round 3d (owner 3:37 PM): its own wait (ruling 3), and the sources that could
        # have added it were read for its date: O, or N plus one U member (ruling 2).
        if past_skip_wait(k) and any(read_for(src, k) for src in SOURCES) \
                and all(u.unit_id in live for u in inp.units if k[0] in u.dates) \
                and (read_for(SRC_O, k) or (read_for(SRC_NET, k)
                                            and any(read_for(s, k) for s in U_MEMBERS))):
            return "never"
        return "wait"

    walk = _walk(anchor, dec, slot_state)
    prefix, deferred = _cut(walk["reached"])
    # U1: the slot after the anchor is the evening of the anchor's own date. It goes in with
    # the later new draws, and the version is a new lineage (owner 2026-12-10). Alone, it
    # waits for them. If it is passed as never drawn, it is no lineage.
    lineage_key = next_slot(anchor) if anchor[1] == MIDDAY else None
    new_lineage = None
    if lineage_key is not None and lineage_key in prefix:
        if len(prefix) == 1:
            deferred = [(lineage_key, DEFERRED_NEW_LINEAGE)] + deferred
            prefix = []
        else:
            new_lineage = lineage_key
    append = sorted(prefix, key=stored)
    # rule 3: "no notice; a log line is enough" for a draw taken from the backups
    for k in prefix:
        if k in from_backups:
            log.append((BACKUPS_AFTER_WAIT, k, None, None))
    # round 3c: a slot passed as never drawn, in the run whose append passes it
    passed = tuple(k for k in walk["never_drawn"] if prefix and phys(k) < phys(prefix[-1]))
    for k in passed:
        log.append((SLOT_NEVER_DRAWN, k, None, None))

    # ----- rule 8: notices (requests only; U4 writes them)
    # (a) BACKUP_DIFFERS whenever the difference is seen, appended or held. U4 keeps one
    # notice and one record per draw key, so the owner is told once.
    notices = []
    for k in new_keys:
        if BACKUP_DIFFERS in dec[k].notes:
            notices.append(NoticeRequest(BACKUP_DIFFERS, k, dict(dec[k].sources),
                                         record_required=True))
    # (a2) round 3c: a slot passed as never drawn. Key and code only.
    for k in passed:
        notices.append(NoticeRequest(SLOT_NEVER_DRAWN, k, {}))
    # (b) nothing added: the clock runs from the later of the last draw added and the
    # first run (owner 2026-12-21 1:12 PM item 2); repeated every repeat setting.
    first_new = next_slot(anchor)
    if not prefix:
        p = late_period(max(inp.last_added_at, inp.first_run_at), inp.now,
                        st.stall_notice_seconds, st.official_late_repeat_seconds)
        if p is not None:
            w = dec[first_new].sources if first_new in dec else words(first_new, {}, None)
            notices.append(NoticeRequest(NOTHING_ADDED, first_new, dict(w), period=p))

    lists = {
        "held_keys": tuple(k for k in sorted(dec, key=phys) if dec[k].code != ACCEPTED),
        "waiting_keys": tuple(k for k in sorted(dec, key=phys)
                              if dec[k].code == ACCEPTED and k not in prefix),
        # rule 1: a key before the anchor that is not stored is never added
        "ignored_before_anchor": sum(1 for k in {s.key for _, s in valid}
                                     if phys(k) < phys(anchor) and k not in published),
        "never_drawn": passed,
        "self_conflicts": tuple(self_conflicts),
        "number_map": tuple((k, dec[k].number, dec[k].number_source) for k in prefix),
    }
    walk["anchor"] = anchor
    return Decision(
        run_status=RUN_OK,
        primary_code=None,
        key_decisions=dict(sorted(dec.items(), key=lambda kv: phys(kv[0]))),
        prefix_physical=tuple(prefix),
        append_stored=tuple(append),
        deferred=tuple(deferred),
        walk=walk,
        reach={"o_read": o_read, "o_reach_from": reach_from},
        new_lineage=new_lineage,
        notices=tuple(notices),
        log=tuple(log),
        lists=lists,
        unit_outcomes=outcomes,
        coverage={src: len(seen[src]) for src in SOURCES},
        sighted_keys=sighted,
        raw_page_hold=raw_hold,
        provenance=prov,
    )


def _walk(anchor, dec, slot_state) -> dict:
    """REV9 4.3, round 3c: from the anchor, slot by slot on the draw calendar. A slot a
    source shows is taken if ACCEPTED, else the walk stops there. A slot no source shows is
    passed as never drawn only when `slot_state` says so; else the walk waits at it."""
    out = {"reached": [], "never_drawn": [], "stop_reason": END_OF_EVIDENCE,
           "stop_key": None}
    k = next_slot(anchor)
    while True:
        state = slot_state(k)
        if state == "row":
            if dec[k].code != ACCEPTED:
                out["stop_reason"], out["stop_key"] = NOT_ACCEPTED, k
                break
            out["reached"].append(k)
        elif state == "never":
            out["never_drawn"].append(k)
        elif state == "wait":
            out["stop_reason"], out["stop_key"] = SLOT_NOT_SHOWN, k
            break
        else:
            out["stop_key"] = min((q for q in dec if phys(q) > phys(k)), key=phys,
                                  default=None)
            break
        k = next_slot(k)
    out["never_drawn"] = tuple(out["never_drawn"])
    out["stop_code"] = dec[out["stop_key"]].code if out["stop_key"] in dec else None
    return out


def _cut(reached):
    """REV9 4.4: drop a date the walk ends on at its midday; then hold a midday-only
    last date until a later date with an evening is published."""
    prefix = list(reached)
    deferred = []
    if prefix and prefix[-1][1] == MIDDAY:
        d = prefix[-1][0]
        deferred.extend((k, DEFERRED) for k in prefix if k[0] == d)
        prefix = [k for k in prefix if k[0] != d]
    while prefix and prefix[-1][1] == MIDDAY:
        d = prefix[-1][0]
        deferred.extend((k, DEFERRED_MIDDAY_TAIL) for k in prefix if k[0] == d)
        prefix = [k for k in prefix if k[0] != d]
    return prefix, deferred
