"""U2 round 3b (s506a): the fixes for attack s505a, as ruled by the owner 2026-12-21 1:12 PM.

F1, F2 (rule 6): a number that does not fit makes that source unread for that draw; it
never stops the walk on its own. F3 (rule 2): O decides the stored anchor's number and
label. F4 (rules 2, 8a): BACKUP_DIFFERS whenever the difference is seen. F5 (U2): no
anchor number means the next calendar slot. F6 (rule 8b): the stall clock runs from the
later of the last draw added and the first run. F7 (U6): a row outside its page's dates
fails the page. Nit (rule 3): a log line for a draw taken from the backups.

Synthetic fixtures only: made-up ints. The 2026-02-26 test uses the real anchor's date and
session (its shape), never a real value. No file, no socket, no real draw.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_draw_source_helpers import (  # noqa: E402
    D, O, NET, CORNER, EXT, M, E, val, make, std, chain, published, sched, DAY, settings,
    unit, stall_clock, paired_outputs, after_skip)

NEW = chain(M(4), 4, 101)          # M4 E4 M5 E5 = 101..104; anchor E3 = 100
LATE = sched(E(5)) + 3 * DAY


def pre(d):
    return list(d.prefix_physical)


# --- F3 on the real anchor's shape ------------------------------------------------------

RA = ("2026-02-26", "midday")      # the real anchor's date and session (shape only)
RPUB_KEYS = [("2026-02-25", "midday"), ("2026-02-25", "evening"), RA]
RNEW = {("2026-02-27", "midday"): 501, ("2026-02-27", "evening"): 502,
        ("2026-02-28", "midday"): 503, ("2026-02-28", "evening"): 504}


def _real_shape(x_number, x_label, o_label="midday"):
    """Stored record ends on 2026-02-26 midday, a date with one stored session (the
    label check applies). O numbers the anchor 500 (synthetic); lotteryextreme numbers
    and labels it as given. The numbers say 2026-02-26 evening was never drawn."""
    last = max(RNEW, key=D.phys)
    # past the wait: lotteryextreme is read; round 3d: past the 02-26 evening's 7-day skip
    # wait (was last + 2 days)
    now = max(sched(last) + 2 * DAY, after_skip(("2026-02-26", "evening")))
    specs = {
        O: {RA: (val(RA), 500, o_label), **RNEW},
        EXT: {RA: (val(RA), x_number, x_label), **RNEW},
        NET: {k: None for k in RNEW},
        CORNER: {k: None for k in RNEW},
    }
    return make(specs, pub=published(RPUB_KEYS), req=now,
                last_added_at=sched(RA) + 3600, first_run_at=now - 3 * DAY)


@pytest.mark.parametrize("x_number,x_label,o_label", [
    (500, "midday", "midday"),   # both agree with the stored record
    (777, "midday", "midday"),   # lotteryextreme numbers the anchor otherwise
    (500, "evening", "midday"),  # lotteryextreme labels the anchor otherwise
    (777, "evening", "midday"),  # both
    (777, None, "midday"),       # numbers it otherwise and shows no label
    (500, "midday", "evening"),  # O labels the stored midday "evening" (B4)
    (500, "midday", None),       # O shows no label
])
def test_f3_real_anchor_shape_no_site_is_asked_nothing_stalls(x_number, x_label, o_label):
    # round 3c: the anchor is the last stored draw; no site is asked about its number or
    # its label. 2026-02-26 evening is shown by no source, past its wait, with later draws
    # shown: it was never drawn (item 5), the later draws go in, and the owner is told
    d = _real_shape(x_number, x_label, o_label)
    assert d.walk["anchor"] == RA and "anchor_number" not in d.walk
    assert d.run_status == D.RUN_OK and pre(d) == list(RNEW)
    assert [(n.code, n.key) for n in d.notices] == \
        [(D.SLOT_NEVER_DRAWN, ("2026-02-26", "evening"))]
    assert d.new_lineage is None
    assert not any(x[0] == D.SOURCE_UNREAD for x in d.log)


# --- F1 (round 3c: a number decides nothing) -------------------------------------------

def test_f1_unread_number_puts_no_value_in_any_output():
    def run():
        s = std(NEW)
        s[O][M(5)] = (val(M(5)), 105)
        return make(s, req=LATE)
    (r0, p0, n0, _), (r1, p1, n1, _) = paired_outputs(run)
    assert r0 == r1 and p0 == p1 and n0 == n1


# --- F2: lotteryextreme's number differs from O's when the anchor has no number ----------

def test_f2_no_anchor_number_official_decides_first_draw():
    # round 3c: lotteryextreme's differing number is carried nowhere and logged nowhere
    s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=())
    s[EXT][M(4)] = (val(M(4)), 909)
    d = make(s, req=LATE)
    assert not any(x[0] == D.SOURCE_UNREAD for x in d.log)
    assert pre(d) == list(NEW) and d.key_decisions[M(4)].number_source == O


# --- F4: BACKUP_DIFFERS whenever the difference is seen ---------------------------------

def test_f4_difference_behind_a_missing_draw_is_asked_for():
    s = std(NEW)
    for src in (O, NET, CORNER):
        del s[src][E(4)]                 # E4 no source shows
    s[NET][E(5)] = (val(E(5), "other"), None)
    # inside E4's wait (a 2-day wait here): the walk waits at E4; E5's notice is asked
    d = make(s, cfg=settings(official_late_notice_seconds=2 * DAY))
    assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and E(5) not in d.prefix_physical
    assert [(n.code, n.key, n.record_required) for n in d.notices
            if n.code == D.BACKUP_DIFFERS] == [(D.BACKUP_DIFFERS, E(5), True)]
    # round 3c: past E4's wait it is passed as never drawn and E5 goes in (round 3d: past
    # its 7-day skip wait; was LATE)
    d = make(s, req=after_skip(E(4)))
    assert pre(d) == [M(4), M(5), E(5)]
    assert [(n.code, n.key) for n in d.notices] == [(D.BACKUP_DIFFERS, E(5)),
                                                     (D.SLOT_NEVER_DRAWN, E(4))]


# --- F5: no anchor number -> the next calendar slot -------------------------------------

def test_f5_no_number_anywhere_walks_the_calendar():
    s = std(NEW, anchor_by=())
    s[O] = {k: (val(k), None) for k in NEW}
    d = make(s)
    assert pre(d) == list(NEW)
    assert {d.key_decisions[k].number for k in NEW} == {None}
    assert {d.key_decisions[k].number_source for k in NEW} == {None}


# --- F6: the stall clock ------------------------------------------------------------------

@pytest.mark.parametrize("field", ["last_added_at", "first_run_at"])
@pytest.mark.parametrize("bad", [None, float("nan"), True, "1", "later"])
def test_f6_stall_clock_inputs_required(field, bad):
    s = std(NEW)
    now = sched(E(5)) + 600
    kw = stall_clock(now)
    kw[field] = now + 1 if bad == "later" else bad
    with pytest.raises(D.DecisionInputError) as ei:
        make(s, req=now, **kw)
    assert ei.value.code == "BAD_STALL_CLOCK" and ei.value.where == field


def test_f6_stall_clock_runs_from_the_later_of_the_two():
    pub = published([M(1), E(1), M(2), E(2), M(3)])
    s = {O: {}, NET: {}, CORNER: {}}
    now = sched(M(3)) + 10 * DAY
    for last, first, want in ((now - 2 * DAY, now - 9 * DAY, [0]),
                              (now - 9 * DAY, now - 2 * DAY, [0]),
                              (now - 9 * DAY, now - 2 * DAY + 1, []),
                              (now - 2 * DAY + 1, now - 9 * DAY, []),
                              (now - 5 * DAY, now - 9 * DAY, [3])):
        d = make(s, pub=pub, req=now, last_added_at=last, first_run_at=first)
        assert [n.period for n in d.notices] == want, (last, first)


# --- F7: a row outside its page's dates -----------------------------------------------------

def test_f7_official_row_outside_dates_makes_o_unread_rule3():
    s = std(NEW)
    bad = unit("u_o2", O, {M(5): 103}, request_time=sched(E(5)) + 600,
               dates=("2030-03-01",))
    d = make(s, extra_units=(bad,))
    assert d.unit_outcomes["u_o2"] == "failed:" + D.ROW_OUTSIDE_DATES
    # the failed page adds no row; O's good page still covers every draw
    assert d.run_status == D.RUN_OK and pre(d) == list(NEW)


def test_nit_rule4_take_writes_no_rule3_line():
    # the rule 3 line is for rule 3 only: a draw older than O's reach taken from two
    # history sites (rule 4) writes none
    s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=(EXT,))
    s[O] = {}
    d = make(s, dates_by={O: ("2030-03-06",)})   # every new draw is older than O's reach
    assert pre(d) == list(NEW)
    assert [x for x in d.log if x[0] == D.BACKUPS_AFTER_WAIT] == []

def test_f1_official_wrong_numbers_change_nothing():
    # round 3c (replaces the two NUMBER_NOT_NEXT tests): O repeating M5's number on E5,
    # or giving M4 the anchor's own number, changes nothing: O's rows go in at once
    for k, n in ((E(5), 103), (M(4), 100)):
        s = std(NEW)
        s[O][k] = (val(k), n)
        d = make(s)                      # inside the wait for E5
        assert pre(d) == list(NEW) and d.log == () and d.notices == ()
        assert d.key_decisions[k].number == n and d.key_decisions[k].number_source == O
