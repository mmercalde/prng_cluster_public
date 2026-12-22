"""U2 round 3c (s509a): owner 2026-12-21 2:28 PM. Draw numbers no longer decide anything.

Item 1: a draw's place is its date and session on the calendar; rule 6 keeps a valid date,
midday or evening, a plain int 0-999 as the value, not already stored. Item 2: numbers never
place, block, skip or reject; they are only carried. Item 3: the anchor is the last stored
draw; no site is asked about it. Item 4: the walk goes slot by slot; a slot is passed as
never drawn only past its wait, with no row from any source, and a later slot shown; it gets
a log line and a SLOT_NEVER_DRAWN notice request. Item 5: the 2026-02-26 evening follows the
same rule. Item 8: the hunt cases, as tests.

Synthetic fixtures only: made-up ints, 2030 keys, or the real anchor's date and session as a
shape. No file, no socket, no real draw.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_draw_source_helpers import (  # noqa: E402
    D, O, NET, CORNER, EXT, M, E, val, make, std, chain, published, sched, DAY, settings,
    unit, all_dates, paired_outputs, SKIP, after_skip)

NEW = chain(M(4), 4, 101)          # M4 E4 M5 E5; anchor E3
LATE = after_skip(E(5))            # every new draw past the wait and the skip wait (round 3d;
#                                    was E5 + 3 days, past the 24 h wait only)


def pre(d):
    return list(d.prefix_physical)


def ncodes(d):
    return [(n.code, n.key) for n in d.notices]


def without(specs, *keys, srcs=None):
    out = {s: dict(v) for s, v in specs.items()}
    for s in (srcs or out):
        for k in keys:
            out[s].pop(k, None)
    return out


# --- item 1: rule 6 keeps four checks; the number is none of them -------------------------

@pytest.mark.parametrize("bad", [-5, "abc", 1.5, True, float("nan"), 10 ** 30, None, 0])
def test_item1_a_number_never_rejects_a_row_or_a_page(bad):
    s = std(NEW)
    s[O][M(5)] = (val(M(5)), bad)
    d = make(s)
    assert d.unit_outcomes["u_" + O] == "read"
    assert pre(d) == list(NEW) and d.log == () and d.notices == ()


def test_item1_rule6_checks_still_hold():
    # a value of the wrong shape: that source is unread for that draw (rule 6)
    s = std(NEW)
    s[O][M(5)] = (1000, 103)
    d = make(s)
    assert (D.SOURCE_UNREAD, M(5), O, D.BAD_VALUE) in d.log
    assert d.key_decisions[M(5)].code == D.OFFICIAL_NOT_YET and pre(d) == [M(4), E(4)]
    # already stored: never judged again
    s = std(NEW)
    s[O][E(3)] = (val(E(3), "other"), 100)
    assert E(3) not in make(s).key_decisions


# --- item 2: numbers are carried only; two sites differing is not even a log line ---------

def test_item2_numbers_carried_never_decide():
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    for k, n in zip(NEW, (7, 7, 3, 900)):       # repeated, backwards, far off
        s[O][k] = (val(k), n)
        s[EXT][k] = (val(k), n + 1)
    d = make(s, req=LATE)
    assert pre(d) == list(NEW) and d.log == () and d.notices == ()
    assert [d.key_decisions[k].number for k in NEW] == [7, 7, 3, 900]
    assert d.lists["number_map"] == tuple((k, n, O) for k, n in zip(NEW, (7, 7, 3, 900)))


def test_item2_no_source_becomes_unread_because_of_a_number():
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    s[EXT][M(5)] = (val(M(5)), 5)
    s[O][M(5)] = (val(M(5)), 6)
    d = make(s, req=LATE)
    assert all(v == D.AGREES for v in d.key_decisions[M(5)].sources.values())


# --- item 3: the anchor is the last stored draw; no site is asked about it ----------------

def test_item3_anchor_from_the_stored_record_only():
    # no site shows the anchor at all; every site shows a wrong number and label for it
    for anchor_row in (None, (val(E(3)), 3, "midday")):
        s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=())
        if anchor_row:
            for src in s:
                s[src][E(3)] = anchor_row
        d = make(s)
        assert d.walk["anchor"] == E(3) and pre(d) == list(NEW)
        assert set(d.walk) == {"reached", "never_drawn", "stop_reason", "stop_key",
                               "stop_code", "anchor"}


def test_item3_anchor_number_and_label_code_is_gone():
    for name in ("NUMBER_NOT_NEXT", "NUMBER_SOURCES_DIFFER", "NUMBER_CONFLICT",
                 "MISSING_NUMBER", "LABEL_DIFFERS", "TWO_NUMBERS", "CALENDAR"):
        assert not hasattr(D, name), name


# --- item 4: the slot after the anchor; when a slot is passed as never drawn --------------

def _gap(**kw):
    """E4 is shown by no source; M5 and E5 are."""
    return without(std(NEW), E(4))


W30 = settings(official_late_notice_seconds=30 * 3600)   # a 30 h wait, so later slots fit


def test_item4_inside_the_wait_the_slot_waits():
    # round 3d: the skip's own 7-day wait (was rule 3's wait, set to 30 h here). While it
    # holds, the owner is told by NOTHING_ADDED once the stall clock passes 48 h
    t = sched(E(4)) + SKIP
    d = make(_gap(), req=sched(E(5)) + 600, now=t - 1)
    assert pre(d) == [] and d.walk["stop_reason"] == D.SLOT_NOT_SHOWN
    assert d.walk["stop_key"] == E(4) and ncodes(d) == [(D.NOTHING_ADDED, M(4))]
    d = make(_gap(), req=sched(E(5)) + 600, now=t)  # exactly the skip wait: passed
    assert pre(d) == [M(4), M(5), E(5)] and ncodes(d) == [(D.SLOT_NEVER_DRAWN, E(4))]


def test_item4_a_row_from_any_one_source_blocks_the_skip():
    for src in (O, NET, CORNER):
        s = _gap()
        s[src][E(4)] = (val(E(4)), None)
        d = make(s, req=LATE)
        assert E(4) in d.key_decisions and E(4) not in d.walk["never_drawn"], src
    # one backup alone, past the wait: held (rule 3 needs two), never passed
    s = _gap()
    s[CORNER][E(4)] = (val(E(4)), None)
    d = make(s, req=LATE)
    assert d.key_decisions[E(4)].code == D.SINGLE_SOURCE and pre(d) == []
    # a row with a value of the wrong shape is still a row: held, not passed
    s = _gap()
    s[NET][E(4)] = (1000, None)
    d = make(s, req=LATE)
    assert d.key_decisions[E(4)].code == D.NOT_SIGHTED and pre(d) == []
    assert d.walk["never_drawn"] == ()


def test_item4_lotteryextreme_row_counts_once_read():
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    s = without(s, E(4), srcs=(O, NET, CORNER))   # only lotteryextreme shows E4
    d = make(s, req=LATE)
    assert d.key_decisions[E(4)].code == D.SINGLE_SOURCE and pre(d) == []


def test_item4_no_later_slot_shown_no_skip():
    s = std({M(4): 101})
    d = make(s, req=sched(M(4)) + 600, now=sched(M(4)) + 8 * DAY)  # round 3d: was 5 days
    assert d.walk["stop_reason"] == D.END_OF_EVIDENCE and d.walk["never_drawn"] == ()
    assert [n.code for n in d.notices] == [D.NOTHING_ADDED]


def test_item4_no_source_read_for_the_date_no_skip():
    # every page that covers E4's date failed; M5, E5 come from a separate O page
    s = _gap()
    d4 = all_dates("2030-03-01", "2030-03-04")
    req = sched(E(5)) + 600
    units = []
    for src in (O, NET, CORNER):
        units.append(unit("old_" + src, src, {k: v for k, v in s[src].items()
                                              if k[0] <= "2030-03-04"},
                          status=D.ST_FAILED, request_time=req, dates=d4,
                          failure_code=D.SOURCE_FETCH_FAILED))
    units.append(unit("new_o", O, {M(5): 103, E(5): 104}, request_time=req,
                      dates=("2030-03-05",)))
    inp = D.DecisionInput(units=tuple(units), published=published(), settings=settings(),
                          now=LATE, last_added_at=LATE - DAY, first_run_at=LATE - DAY)
    d = D.decide(inp)
    assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and pre(d) == []


def test_item4_a_failed_page_covering_the_date_blocks_the_skip():
    # s509a's guard (hunt finding): lottery.net alone shows E4 (O and corner lack it), and
    # lottery.net's page fails in the run where E4's wait ends. E4 must not be passed
    s = without(std(NEW), E(4), srcs=(O, CORNER))
    for status in (D.ST_FAILED, D.ST_NOT_FETCHED):
        d = make(s, req=LATE, statuses={NET: status})
        assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and d.walk["stop_key"] == E(4)
        assert pre(d) == [] and D.SLOT_NEVER_DRAWN not in [n.code for n in d.notices]
    # the next run reads lottery.net again: E4 is a row, held as one site only (rule 3)
    d = make(s, req=LATE)
    assert d.key_decisions[E(4)].code == D.SINGLE_SOURCE and pre(d) == []


def test_item4_no_page_covers_the_date_no_skip():
    # s509a's guard: no source has a page that covers 2030-03-04 at all (none failed, none
    # read). M4 and E4 are not passed; the walk waits at M4
    dates = ("2030-03-01", "2030-03-02", "2030-03-03", "2030-03-05")
    s = std({M(5): 103, E(5): 104})
    d = make(s, req=LATE, dates=dates)
    assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and d.walk["stop_key"] == M(4)
    assert pre(d) == [] and d.walk["never_drawn"] == ()


def test_item4_lotteryextreme_inside_its_wait_is_no_later_slot():
    # M4 is past its wait and shown by nobody; only lotteryextreme shows E4, inside E4's
    # wait, where it is not read (U4). No read source shows a later slot: M4 is not passed
    # round 3d: a 24 h skip wait here, so M4 is past it while E4 is inside rule 3's wait
    s = {O: {}, NET: {}, CORNER: {}, EXT: {E(4): 102}}
    d = make(s, req=sched(M(4)) + DAY + 60, cfg=settings(never_drawn_wait_seconds=DAY))
    assert d.walk["never_drawn"] == () and d.walk["stop_reason"] == D.END_OF_EVIDENCE


def test_item4_notice_key_and_code_only_once_per_key_per_run():
    s = without(std(chain(M(4), 6, 101)), E(4), M(5))   # two slots in a row unshown
    d = make(s, req=after_skip(M(5)))  # round 3d: past both skip waits (was E6 + 3 days)
    assert pre(d) == [M(4), E(5), M(6), E(6)]
    nd = [n for n in d.notices if n.code == D.SLOT_NEVER_DRAWN]
    assert [(n.key, n.sources, n.period, n.record_required) for n in nd] == \
        [(E(4), {}, 0, False), (M(5), {}, 0, False)]
    assert [x for x in d.log if x[0] == D.SLOT_NEVER_DRAWN] == \
        [(D.SLOT_NEVER_DRAWN, E(4), None, None), (D.SLOT_NEVER_DRAWN, M(5), None, None)]


def test_item4_notice_only_in_the_run_whose_append_passes_it():
    # E4 unshown, past its skip wait; M5 shown but held (round 3d: lottery.net alone, so
    # rule 3 holds it past the wait too; was O lacking it inside the 24 h wait):
    # M4 is cut, nothing passes E4 yet: no notice, no line
    s = without(std(NEW), E(4))
    s = without(s, M(5), srcs=(O, CORNER))
    s = without(s, E(5))
    d = make(s, req=sched(M(5)) + 600, now=after_skip(E(4)),
             last_added_at=after_skip(E(4)) - DAY, first_run_at=after_skip(E(4)) - DAY)
    assert d.walk["never_drawn"] == (E(4),) and pre(d) == []
    assert d.lists["never_drawn"] == () and d.notices == ()
    assert not any(x[0] == D.SLOT_NEVER_DRAWN for x in d.log)


def test_item4_no_value_in_the_notice():
    def run():
        return make(_gap(), req=LATE)
    (r0, p0, n0, d0), (r1, p1, n1, d1) = paired_outputs(run)
    assert r0 == r1 and p0 == p1 and n0 == n1 and repr(d0.log) == repr(d1.log)


# --- item 5: the 2026-02-26 evening ----------------------------------------------------------

RA = ("2026-02-26", "midday")
REV = ("2026-02-26", "evening")
RPUB = [("2026-02-25", "midday"), ("2026-02-25", "evening"), RA]
RNEW = chain(("2026-02-27", "midday"), 4, 501)


def _r(specs, now):
    return make(specs, pub=published(RPUB), req=now, last_added_at=sched(RA) + 3600,
                first_run_at=now - DAY)


def test_item5_evening_unshown_past_wait_is_never_drawn():
    specs = {s: dict(RNEW) for s in (O, NET, CORNER)}
    d = _r(specs, after_skip(REV))  # round 3d: past its 7-day skip wait
    assert pre(d) == list(RNEW) and d.new_lineage is None
    assert ncodes(d) == [(D.SLOT_NEVER_DRAWN, REV)]


def test_item5_evening_shown_is_the_new_lineage_as_before():
    specs = {s: {REV: 500, **RNEW} for s in (O, NET, CORNER)}
    d = _r(specs, sched(max(RNEW, key=D.phys)) + 600)
    assert pre(d) == [REV] + list(RNEW) and d.new_lineage == REV
    assert d.notices == ()
    alone = {s: {REV: 500} for s in (O, NET, CORNER)}
    d = _r(alone, sched(REV) + 600)
    assert pre(d) == [] and (REV, D.DEFERRED_NEW_LINEAGE) in d.deferred


def test_item5_evening_shown_by_one_backup_only_holds():
    specs = {s: dict(RNEW) for s in (O, NET, CORNER)}
    specs[CORNER][REV] = 500
    d = _r(specs, sched(max(RNEW, key=D.phys)) + 600)
    assert d.key_decisions[REV].code == D.SINGLE_SOURCE and pre(d) == []


# --- item 8: the hunt cases ------------------------------------------------------------------

def test_hunt_official_lacks_a_draw_the_backups_show_each_position():
    for k in NEW:
        s = without(std(NEW), k, srcs=(O,))
        inside = make(s, req=sched(E(5)) + 600, cfg=W30)
        assert k not in inside.prefix_physical, k        # waits inside the wait (rule 3)
        d = make(s, req=LATE)
        assert pre(d) == list(NEW), k
        assert (D.BACKUPS_AFTER_WAIT, k, None, None) in d.log


def test_hunt_one_backup_lacks_a_slot_the_other_two_show():
    for missing in (NET, CORNER):
        s = without(std(NEW), M(5), srcs=(missing,))
        assert pre(make(s)) == list(NEW)          # O shows it: rule 2
    # O and lotteryextreme show it, lottery.net and corner do not: O alone (rule 2)
    s = without(std(NEW, srcs=(O, NET, CORNER, EXT)), M(5), srcs=(NET, CORNER))
    assert pre(make(s, req=LATE)) == list(NEW)
    # O lacks it; lottery.net and lotteryextreme show it; corner does not: two agree
    s = without(std(NEW, srcs=(O, NET, CORNER, EXT)), M(5), srcs=(O, CORNER))
    assert pre(make(s, req=LATE)) == list(NEW)


def test_hunt_slot_nobody_shows_then_shown_slots_inside_and_past_the_wait():
    s = without(std(chain(M(4), 6, 101)), M(5))
    # round 3d: the skip's own 7-day wait (was rule 3's wait set to 30 h)
    inside = make(s, req=sched(E(6)) + 600, now=sched(M(5)) + SKIP - 1)
    assert pre(inside) == [M(4), E(4)] and inside.walk["stop_key"] == M(5)
    past = make(s, req=sched(E(6)) + 600, now=sched(M(5)) + SKIP)
    assert pre(past) == [M(4), E(4), E(5), M(6), E(6)]
    assert ncodes(past) == [(D.SLOT_NEVER_DRAWN, M(5))]


def test_hunt_no_site_shows_the_slot_after_the_anchor_stall_is_told():
    s = without(std(NEW), M(4))
    t = sched(M(4))
    # round 3d: the skip's own 7-day wait (was rule 3's wait set to 30 h)
    d = make(s, req=sched(E(5)) + 600, now=t + SKIP - 1,
             last_added_at=t - 3 * DAY, first_run_at=t - 3 * DAY)
    assert pre(d) == [] and d.walk["stop_key"] == M(4)
    assert ncodes(d) == [(D.NOTHING_ADDED, M(4))]     # the stall is told (rule 8b)
    d = make(s, req=sched(E(5)) + 600, now=t + SKIP)
    assert pre(d) == [E(4), M(5), E(5)]
    assert ncodes(d) == [(D.SLOT_NEVER_DRAWN, M(4))]


def test_hunt_a_draw_shown_after_its_wait_and_after_a_later_draw_was_added_is_lost():
    # measured limit of item 4 as ruled: E4 is passed once its wait is over and M5 is in
    # (round 3d: the 7-day skip wait, through LATE);
    # a site that shows E4 later is behind the stored record (rule 1)
    s = without(std(NEW), E(4))
    d = make(s, req=LATE)
    assert pre(d) == [M(4), M(5), E(5)]
    pub = published()
    for k in d.prefix_physical:
        pub[k] = val(k)
    d2 = make(std(NEW), pub=pub, req=LATE + DAY)
    assert E(4) not in d2.key_decisions and d2.lists["ignored_before_anchor"] == 1
