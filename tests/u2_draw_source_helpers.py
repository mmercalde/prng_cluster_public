"""Synthetic fixtures for the U2 suites (utils/draw_source_decide.py).

Every value here is made up. Dates are in 2030 so no fixture can be mistaken for a real
draw. Nothing here opens a file or a socket.

Rule 6: U2 uses a value only if it has the dataset's shape (a plain int, 0-999). So
`val(k, tag)` gives a plain int, made from the key and the tag: two different tags never
give the same value for one key. Round 3 (Beta Q11): the value-leak checks run on these
valid ints, on runs that append, with `leak_free()` below.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils import draw_source_decide as D  # noqa: E402

O, NET, CORNER, EXT = D.SRC_O, D.SRC_NET, D.SRC_CORNER, D.SRC_EXTREME
SCHED = {"timezone": "America/Los_Angeles", "midday": "13:00:00", "evening": "18:30:00"}
DAY = 86400


def M(d):
    return (f"2030-03-{d:02d}", "midday")


def E(d):
    return (f"2030-03-{d:02d}", "evening")


_TAGS = {"ok": 0}
_SHIFT = [0]  # paired_outputs() moves every value by this, modulo 1000


def val(k, tag="ok"):
    """A synthetic value in 0-999. 101 is prime to 1000, so tags with different indexes
    give different values for one key."""
    if tag not in _TAGS:
        _TAGS[tag] = len(_TAGS)
    from datetime import date
    base = (date.fromisoformat(k[0]).toordinal() * 2 + (k[1] == "evening")) * 7
    return (base + _TAGS[tag] * 101 + _SHIFT[0]) % 1000


def settings(**kw):
    base = dict(schedule=SCHED, official_late_notice_seconds=DAY,
                official_late_repeat_seconds=DAY, stall_notice_seconds=2 * DAY,
                never_drawn_wait_seconds=7 * DAY)
    base.update(kw)
    return D.Settings(**base)


def sched(k):
    return D.scheduled_epoch(k, SCHED)


SKIP = 7 * DAY  # round 3d (owner 2026-12-21 3:37 PM ruling 3): the skip's own wait


def after_skip(k):
    """Round 3d: a run clock just past slot k's 7-day skip wait."""
    return sched(k) + SKIP + 600


# Published: 2030-03-01 midday .. 2030-03-03 evening, draw numbers 95..100 at the sources.
PUB_KEYS = [M(1), E(1), M(2), E(2), M(3), E(3)]
PUB_NUMS = dict(zip(PUB_KEYS, range(95, 101)))


def published(keys=None):
    return {k: val(k) for k in (keys if keys is not None else PUB_KEYS)}


def rows(spec):
    """spec: {key: number or None or (value, number) or (value, number, label)}."""
    out = {}
    for k, v in spec.items():
        if isinstance(v, tuple):
            out[k] = v if len(v) == 3 else (v[0], v[1], k[1])
        else:
            out[k] = (val(k), v, k[1])
    return out


def unit(uid, src, spec, *, status=D.ST_OK, request_time=None, dates=None, complete=True,
         failure_code=None, extra=()):
    r = rows(spec)
    sights = tuple(D.Sighting(src, k[0], k[1], v, n, lab) for k, (v, n, lab) in r.items())
    sights = sights + tuple(extra)
    if dates is None:
        dates = tuple(sorted({k[0] for k in r} | {s.date for s in extra}))
    return D.SourceUnit(unit_id=uid, source=src, status=status, request_time=request_time,
                        complete=complete, dates=tuple(dates), sightings=sights,
                        failure_code=failure_code)


def all_dates(first, last):
    from datetime import date, timedelta
    a, b = date.fromisoformat(first), date.fromisoformat(last)
    out = []
    while a <= b:
        out.append(a.isoformat())
        a += timedelta(days=1)
    return tuple(out)


def make_input(src_specs, *, pub=None, req=None, now=None, statuses=None, completes=None,
               extra_units=(), dates=None, dates_by=None, cfg=None, extras=None, **kw):
    """One unit per source. Every unit covers every date from the first published date to
    the last date any spec names, so 'not read' and 'no row' are told apart. `dates_by`
    gives one source its own dates (e.g. O's reach)."""
    pub = published() if pub is None else pub
    keys = set(pub)
    for spec in src_specs.values():
        keys |= set(spec)
    for u in extra_units:
        keys |= {s.key for s in u.sightings if D.is_valid_key(s.key)}
    last = max(keys, key=D.phys)
    if req is None:
        req = sched(last) + 600
    if dates is None:
        dates = all_dates(min(keys)[0], last[0])
    units = []
    for src, spec in src_specs.items():
        # a unit's dates must cover its own rows: widen by the unit's own row dates
        own = {k[0] for k in spec} | {x.date for x in (extras or {}).get(src, ())}
        base = (dates_by or {}).get(src, dates)
        units.append(unit(
            "u_" + src, src, spec,
            status=(statuses or {}).get(src, D.ST_OK),
            request_time=req, dates=tuple(sorted(set(base) | own)),
            complete=(completes or {}).get(src, True),
            extra=(extras or {}).get(src, ())))
    units.extend(extra_units)
    now = req if now is None else now
    kw = {**stall_clock(now, pub), **kw}
    return D.DecisionInput(units=tuple(units), published=pub, settings=cfg or settings(),
                           now=now, **kw)


def stall_clock(now, pub=None):
    """Round 3b (rule 8b): the two stall-clock inputs. The default puts the start where
    round 3 had it, the scheduled time of the first slot after the stored record (or `now`
    if that is later), so the earlier rule 8 tests keep their meaning. A test of the new
    clock passes its own `last_added_at` and `first_run_at`."""
    pub = published() if pub is None else pub
    t = sched(D.next_slot(max(pub, key=D.phys)))
    try:
        t = min(t, now)
    except TypeError:
        pass
    return {"last_added_at": t, "first_run_at": t}


def make(src_specs, **kw):
    return D.decide(make_input(src_specs, **kw))


def chain(start, n, first_num):
    """n consecutive slots from `start`, numbered from first_num."""
    out, k = {}, start
    for i in range(n):
        out[k] = first_num + i
        k = D.next_slot(k)
    return out


def std(new, *, srcs=(O, NET, CORNER), anchor_by=(O,), pub_nums=None):
    """Specs where every source in `srcs` agrees on `new` ({key: number}). The anchor
    row with its number is given by the sources in `anchor_by`. A source other than O
    and lotteryextreme gives no number."""
    pub_nums = PUB_NUMS if pub_nums is None else pub_nums
    out = {}
    for s in srcs:
        spec = {}
        for k, n in new.items():
            spec[k] = n if s in (O, EXT) else None
        if s in anchor_by:
            a = max(pub_nums, key=D.phys)
            spec[a] = pub_nums[a]
        out[s] = spec
    return out



def paired_outputs(run):
    """Beta Q11: call `run()` twice, the second time with every synthetic value moved by
    337 modulo 1000 (a bijection, so every equality between values is kept). Returns the
    two (report JSON, decision repr, notice reprs) triples. A run whose outputs show a
    value, or anything made from one, gives two different triples."""
    import json
    out = []
    for shift in (0, 337):
        _SHIFT[0] = shift
        try:
            d = run()
        finally:
            _SHIFT[0] = 0
        out.append((json.dumps(d.to_report(), sort_keys=True), repr(d),
                    tuple(repr(n) for n in d.notices), d))
    return out
