#!/usr/bin/env python3
"""utils/scraper_sources.py - scraper unit U4: the page plan, one parser for each site, and the
step from fetched pages to U2's SourceUnit (REV9 sections 7, 7.1 and 9.2 step 2; 10b section 7).

THE PAGE LAYOUTS HERE ARE MADE UP. No page of any site was read for this build. The real layouts
and routes are an open point of the owner (10b OPEN_POINTS, "Exact endpoints and parser input").
Every parser fails closed: a page that is not exactly the layout below is SOURCE_LAYOUT_CHANGED,
nothing of it is kept, and that source counts as unread for the page's dates.

    official        JSON {"count": n, "draws": [{"date","session","number","digits":[d,d,d]}]}
    lottery_net     HTML <table data-rows="n">, rows: ISO date | session | digits "1-2-3"
    lotterycorner   HTML <table data-rows="n">, rows: "March 4, 2030" | digits "1 2 3";
                    a page lists one session, named by its entry in the settings
    lotteryextreme  HTML <table data-rows="n">, rows: "04.03.2030" | midday | evening | number of
                    the midday draw; an empty session cell means no row

A failed page never stops a run (U6). Parser errors carry a fixed code and no page text.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import date as _date, datetime, timedelta
from html.parser import HTMLParser
from zoneinfo import ZoneInfo

from utils import draw_source_decide as D


class LayoutChanged(Exception):
    """The page is not the expected layout. No message, no page text."""


@dataclass(frozen=True)
class Row:
    date: str
    session: str
    value: object = field(repr=False)   # 0-999, or None when the digits do not parse
    number: object = None
    label: object = None


@dataclass(frozen=True)
class FetchOutcome:
    """What the injected transport returns for one page. `body` is never shown."""
    ok: bool
    request_time: object           # epoch seconds of the request that gave this result
    body: object = field(default=None, repr=False)
    code: object = None            # a fixed failure code of the transport


@dataclass(frozen=True)
class FetchedPage:
    page: object
    unit: D.SourceUnit
    detail: object                  # the transport's or the parser's fixed code, or None
    body: object = field(default=None, repr=False)   # kept only when the keys parsed
    sha256: object = None


# --- parsers -------------------------------------------------------------------------------

_MONTHS = {m: i for i, m in enumerate(
    ("January", "February", "March", "April", "May", "June", "July", "August", "September",
     "October", "November", "December"), 1)}
_DIGITS = re.compile(r"([0-9])[ -]([0-9])[ -]([0-9])", re.A)
_US = re.compile(r"([A-Z][a-z]+) ([0-9]{1,2}), ([0-9]{4})", re.A)
_DOT = re.compile(r"([0-9]{2})\.([0-9]{2})\.([0-9]{4})", re.A)


def _iso(y, m, d):
    try:
        return _date(y, m, d).isoformat()
    except ValueError:
        raise LayoutChanged from None


def _iso_text(t):
    if type(t) is not str or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", t, re.A):
        raise LayoutChanged
    return _iso(*(int(p) for p in t.split("-")))


def _value(text):
    m = _DIGITS.fullmatch(text)
    return int("".join(m.groups())) if m else None


class _Table(HTMLParser):
    """The cells of the one table that declares data-rows."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.declared, self.rows, self.tables = None, [], 0
        self.inside, self.cell = False, None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            n = dict(attrs).get("data-rows")
            if n is not None:
                self.tables += 1
                if not re.fullmatch(r"[0-9]{1,6}", n, re.A):
                    raise LayoutChanged
                self.declared, self.inside = int(n), True
        elif self.inside and tag == "tr":
            self.rows.append([])
        elif self.inside and tag == "td":
            if not self.rows:
                raise LayoutChanged
            self.cell = []

    def handle_endtag(self, tag):
        if tag == "table":
            self.inside = False
        elif tag == "td" and self.cell is not None:
            self.rows[-1].append(" ".join("".join(self.cell).split()))
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def _table(body, width):
    p = _Table()
    p.feed(body.decode("utf-8"))
    p.close()
    rows = [r for r in p.rows if r]    # a header row has <th> cells only
    if p.tables != 1 or any(len(r) != width for r in rows):
        raise LayoutChanged
    return p.declared, rows


def parse_official(body, session=None):
    o = json.loads(body.decode("utf-8"))
    if type(o) is not dict or set(o) != {"count", "draws"} or type(o["count"]) is not int \
            or type(o["draws"]) is not list:
        raise LayoutChanged
    out = []
    for r in o["draws"]:
        if type(r) is not dict or set(r) != {"date", "session", "number", "digits"} \
                or r["session"] not in D.SESSIONS:
            raise LayoutChanged
        g = r["digits"]
        ok = type(g) is list and len(g) == 3 and all(type(x) is int and 0 <= x <= 9 for x in g)
        out.append(Row(_iso_text(r["date"]), r["session"],
                       g[0] * 100 + g[1] * 10 + g[2] if ok else None,
                       r["number"] if type(r["number"]) is int else None, r["session"]))
    return o["count"], out


def parse_lottery_net(body, session=None):
    n, rows = _table(body, 3)
    out = []
    for d, s, v in rows:
        if s.lower() not in D.SESSIONS:
            raise LayoutChanged
        out.append(Row(_iso_text(d), s.lower(), _value(v), None, s.lower()))
    return n, out


def parse_lotterycorner(body, session=None):
    if session not in D.SESSIONS:
        raise LayoutChanged
    n, rows = _table(body, 2)
    out = []
    for d, v in rows:
        m = _US.fullmatch(d)
        if not m or m.group(1) not in _MONTHS:
            raise LayoutChanged
        out.append(Row(_iso(int(m.group(3)), _MONTHS[m.group(1)], int(m.group(2))), session,
                       _value(v), None, session))
    return n, out


def parse_lotteryextreme(body, session=None):
    n, rows = _table(body, 4)
    out = []
    for d, mid, eve, num in rows:
        m = _DOT.fullmatch(d)
        if not m:
            raise LayoutChanged
        day = _iso(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        first = int(num) if re.fullmatch(r"[0-9]{1,9}", num, re.A) else None
        for i, (s, v) in enumerate(((D.MIDDAY, mid), (D.EVENING, eve))):
            if v:
                out.append(Row(day, s, _value(v), None if first is None else first + i, s))
    # this site declares table rows, one per date
    return (len(out) if n == len(rows) else -1), out


PARSERS = {D.SRC_O: parse_official, D.SRC_NET: parse_lottery_net,
           D.SRC_CORNER: parse_lotterycorner, D.SRC_EXTREME: parse_lotteryextreme}


# --- the plan ------------------------------------------------------------------------------

def local_day(t, schedule) -> str:
    return datetime.fromtimestamp(t, ZoneInfo(schedule["timezone"])).date().isoformat()


def days(first, last):
    a, b = _date.fromisoformat(first), _date.fromisoformat(last)
    return tuple((a + timedelta(days=i)).isoformat() for i in range(max((b - a).days, 0) + 1))


@dataclass(frozen=True)
class Planned:
    unit_id: str
    page: object
    withheld: bool = False


def make_plan(cfg, anchor, now, withhold=()):
    """The pages this run reads: those that can hold a draw after the anchor, the official site
    first. lotteryextreme is left out while no missing draw is past the wait (owner, RF:3945:
    "read lotteryextreme only past the 24-hour wait, and for the anchor"); U2 would also take it
    for a draw older than the official page reaches, so such a draw can wait up to that long. Only exact entries of the settings; nothing is built from a pattern."""
    sch = cfg.settings.schedule
    today = local_day(now, sch)
    slot = D.next_slot(anchor)
    if D.scheduled_epoch(slot, sch) > now:
        return ()
    waited = now - D.scheduled_epoch(slot, sch) >= cfg.settings.official_late_notice_seconds
    out, seen = [], {}
    for p in cfg.pages:
        if (p.first or slot[0]) > today or (p.last or today) < slot[0]:
            continue
        if p.source == D.SRC_EXTREME and not waited:
            continue
        seen[p.source] = seen.get(p.source, 0) + 1
        out.append(Planned(f"{p.source}-{seen[p.source]}", p, p.source in withhold))
    return tuple(out)


# --- from a fetched page to a unit -------------------------------------------------------

def _planned_days(page, anchor, today):
    first = page.first or anchor[0]
    last = min(page.last or today, today)
    return days(first, max(first, last))


def _whole(declared, rows):
    """REV9 7.1 and 15.1: the page's own evidence that it is whole: its declared count, and no
    empty page."""
    return bool(rows) and declared == len(rows)


def not_fetched(pl, anchor, now, sch):
    return FetchedPage(pl.page, D.SourceUnit(
        pl.unit_id, pl.page.source, D.ST_NOT_FETCHED, None, False,
        _planned_days(pl.page, anchor, local_day(now, sch))), "WITHHELD")


_CODE_RE = re.compile(r"[A-Z][A-Z0-9_]{2,47}", re.A)


def read_page(pl, res: FetchOutcome, anchor, sch):
    """One fetched page as a U2 unit. Nothing of a page whose keys do not parse is kept."""
    p = pl.page
    today = local_day(res.request_time, sch)
    planned = _planned_days(p, anchor, today)

    def failed(code, detail):
        return FetchedPage(p, D.SourceUnit(pl.unit_id, p.source, D.ST_FAILED, res.request_time,
                                           False, planned, (), code), detail)

    if res.ok is not True:
        d = res.code if type(res.code) is str and _CODE_RE.fullmatch(res.code) else "NO_CODE"
        return failed(D.SOURCE_FETCH_FAILED, d)
    if type(res.body) is not bytes:
        return failed(D.SOURCE_FETCH_FAILED, "NO_BODY")
    bad = False
    try:
        declared, rows = PARSERS[p.source](res.body, p.session)
    except Exception:              # any parser error, with no text of it kept (REV9 5.3)
        bad = True
    if bad:
        return failed(D.SOURCE_LAYOUT_CHANGED, "KEYS_NOT_PARSED")
    cover = planned
    if p.first is None and rows:   # the official page shows its own reach
        cover = days(min(r.date for r in rows), today)
    sights = tuple(D.Sighting(p.source, r.date, r.session, r.value, r.number, r.label)
                   for r in rows)
    unit = D.SourceUnit(pl.unit_id, p.source, D.ST_OK, res.request_time,
                        _whole(declared, rows), cover, sights)
    return FetchedPage(p, unit, None, res.body, hashlib.sha256(res.body).hexdigest())


def seen_keys(fetched, sch):
    """Every key any page reported, also on a page that lost its vote (REV9 7.1 step 2; Beta R3
    Q6). A row for a draw not yet held at its own page's request time gets no known line."""
    out = set()
    for f in fetched:
        for s in f.unit.sightings:
            if D.is_valid_key(s.key) and D.scheduled_epoch(s.key, sch) <= f.unit.request_time:
                out.add(s.key)
    return sorted(out, key=D.phys)


def good_time(t, start, now):
    return isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) \
        and start <= t <= now
