"""Attack tests for scraper U2 (utils/draw_source_decide.py), by s491a.

Each test that carried xfail(strict=True) reproduces one finding of
docs/drafts/u2_attack_20261220/ATTACK_s491a.md and asserts the fail-closed behaviour.
Round 1 (s494a, owner 2026-12-20 4:55 PM item 3) fixed A1-A8; every marker is removed and
each test is a plain test. A comment above each keeps the finding it pinned. The tests without a marker pin
evidence for READY points 3, 4 and 9 and the boundaries that hold today.

Round 3 (owner rules of 2026-12-21): the tests of owner entries, the coverage plan, the
O/lotteryextreme overlap, the late notices and the halts went with that behaviour
(READY_s504a.md lists them). A failed or future page now makes its source unread (U6).

Synthetic fixtures only (2030 dates, made-up ints). No file, no socket, no real draw.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_draw_source_helpers import stall_clock  # noqa: E402
from u2_draw_source_helpers import (  # noqa: E402
    D, O, NET, CORNER, EXT, M, E, val, make, std, chain, published, settings, sched, DAY,
    after_skip)
from u2_draw_source_helpers import unit as mku  # noqa: E402

NEW = chain(M(4), 2, 101)


def _refused(fn):
    """True when the run is refused: DecisionInputError, or STOPPED, or nothing staged."""
    try:
        d = fn()
    except D.DecisionInputError:
        return True
    return d.run_status == D.RUN_STOPPED


# --- A1 BREAK: a NaN request time switches off the future-key check ---------------------

def test_a1_baseline_future_row_fails_its_unit():
    # round 3 (U6): every page fails FUTURE_KEY, every source is unread, nothing stops
    before = sched(M(4)) - 3600
    d = make(std(NEW), req=before, now=before)
    assert d.run_status == D.RUN_OK and d.append_stored == ()
    assert set(d.unit_outcomes.values()) == {"failed:" + D.FUTURE_KEY}


# Fixed in round 1 (s494a); was strict-xfail: A1: NaN request_time passes
# _validate_input; sched > NaN is False, so a row dated after the run is appended
def test_a1_nan_request_time_refused():
    before = sched(M(4)) - 3600
    assert _refused(lambda: make(std(NEW), req=float("nan"), now=before))


# Fixed in round 1 (s494a); was strict-xfail: A1: inf request_time passes
# _validate_input; no row is ever future and the due-slot loop stops at its 100000 guard
def test_a1_inf_request_time_refused():
    before = sched(M(4)) - 3600
    assert _refused(lambda: make(std(NEW), req=float("inf"), now=before))


# --- A4 GAP: the value's shape is never checked ------------------------------------------

# Fixed in round 1 (s494a); was strict-xfail: A4: _row_ok refuses only value None; an
# empty string agreed by two sources is accepted and appended
def test_a4_empty_value_is_malformed():
    s = {}
    for src in (O, NET, CORNER):
        s[src] = {k: ("", n if src == O else None) for k, n in NEW.items()}
    s[O][E(3)] = 100
    d = make(s)
    assert d.append_stored == ()


# --- A5 GAP: a unit's dates are not checked ----------------------------------------------

# Fixed in round 1 (s494a); was strict-xfail: A5. Round 3: the fallback is gone; a failed
# unit with dates=() is still refused, since its dates say which draws its source missed
def test_a5_empty_dates_refused():
    us = (mku("u_c", CORNER, {}, status=D.ST_FAILED, dates=()),)
    assert _refused(lambda: D.decide(D.DecisionInput(
        units=us, published=published(), settings=settings(), now=sched(E(4)),
        **stall_clock(sched(E(4))))))


# --- A6: no page read at all --------------------------------------------------------------

def test_a6_baseline_not_fetched_publishes_nothing():
    st = {O: D.ST_NOT_FETCHED, NET: D.ST_NOT_FETCHED, CORNER: D.ST_NOT_FETCHED}
    d = make(std(NEW), statuses=st)
    assert d.append_stored == () and d.raw_page_hold["applies"] is False
    assert d.run_status == D.RUN_OK  # round 3 (U6): no page stops a run


# --- A7 NIT: bad clock and schedule crash with ValueError, not a refusal -----------------

@pytest.mark.parametrize("now", [float("nan"), float("inf")])
# Fixed in round 1 (s494a); was strict-xfail: A7: now=NaN/inf passes _validate_input;
# late_period then raises ValueError
def test_a7_bad_clock_is_decision_input_error(now):
    s = std(NEW)
    s[O] = {k: v for k, v in s[O].items() if k not in NEW}
    with pytest.raises(D.DecisionInputError):
        make(s, now=now)


@pytest.mark.parametrize("hhmmss", ["25:00:00", "-1:00:00", "13:60:00"])
# Fixed in round 1 (s494a); was strict-xfail: A7: settings_problems checks three int
# parts only; datetime raises ValueError inside decide
def test_a7_bad_schedule_is_plan_refused(hhmmss):
    sch = {"timezone": "America/Los_Angeles", "midday": hhmmss, "evening": "18:30:00"}
    assert "SCHEDULE_INVALID" in D.settings_problems(settings(schedule=sch))


# --- A8 NIT: shapes that are not checked -------------------------------------------------

# Fixed in round 1 (s494a); was strict-xfail: A8: complete is not checked as a bool;
# 'no' is truthy and the page counts as complete
def test_a8_complete_must_be_bool():
    assert _refused(lambda: make(std(NEW), completes={NET: "no"}))


# --- evidence for READY point 9 (an unplayed slot) ----------------------------------------

def _cancelled(o_numbered):
    s = std({M(4): 101, M(5): 102, E(5): 103})
    if not o_numbered:
        s[O] = {k: (val(k), None) for k in s[O]}
    return make(s, now=after_skip(E(4)))  # round 3d: past E4's 7-day skip wait (was E5 + 5 days)


# --- surfaces: report is JSON without a default, and holds no value ----------------------

def test_report_json_without_default():
    for d in (_cancelled(True), _cancelled(False), make(std(NEW))):
        json.dumps(d.to_report())


# --- clock pins against an independent clock (the suites compute times with the module's
# own scheduled_epoch, so a wrong time zone moves fixture and code together) -------------

def test_scheduled_epoch_against_utc():
    import calendar
    sch = {"timezone": "America/Los_Angeles", "midday": "13:00:00", "evening": "18:30:00"}
    # 2030-03-04 is before the 2030 spring change: PST, UTC-8
    assert D.scheduled_epoch(M(4), sch) == calendar.timegm((2030, 3, 4, 21, 0, 0))
    # 2030-07-01 is in summer time: PDT, UTC-7
    assert D.scheduled_epoch(("2030-07-01", "evening"), sch) == \
        calendar.timegm((2030, 7, 2, 1, 30, 0))


def test_late_period_repeat_differs_from_notice():
    assert D.late_period(0, DAY - 1, DAY, 3600) is None
    assert D.late_period(0, DAY, DAY, 3600) == 0
    assert D.late_period(0, DAY + 2 * 3600 + 1, DAY, 3600) == 2


# --- kills for own survivors A7, A9, A12, A13 ---------------------------------------------

def test_current_key_never_numbered_by_extreme():
    # round 3 (U4): inside the wait lotteryextreme is not read, so its number is not
    # carried. O shows M4 without a number; the calendar places M4 (round 3c)
    s = std(NEW)
    s[O][M(4)] = (val(M(4)), None)
    s[EXT] = {M(4): 101}
    d = make(s)
    assert d.key_decisions[M(4)].code == D.ACCEPTED
    assert (d.key_decisions[M(4)].number, d.key_decisions[M(4)].number_source) == (None, None)
    assert d.key_decisions[M(4)].sources[EXT] == D.NOT_READ
    assert list(d.prefix_physical) == [M(4), E(4)]


def test_point9_unplayed_slot_is_passed_with_one_notice():
    # round 3c: E4 shown by no source, past its wait (round 3d: the skip wait), later slots
    # shown: passed as never drawn, one SLOT_NEVER_DRAWN request. O's numbers make no
    # difference
    for o_numbered in (True, False):
        d = _cancelled(o_numbered)
        assert E(4) not in d.key_decisions
        assert list(d.prefix_physical) == [M(4), M(5), E(5)], o_numbered
        assert [(n.code, n.key) for n in d.notices] == [(D.SLOT_NEVER_DRAWN, E(4))]


def test_negative_draw_number_is_ignored():
    # round 3c: a draw number never rejects a row or a page; a bad one is not carried
    s = std(NEW)
    s[O][M(4)] = -1
    d = make(s)
    assert d.run_status == D.RUN_OK and d.unit_outcomes["u_" + O] == "read"
    assert list(d.prefix_physical) == [M(4), E(4)]
    assert d.key_decisions[M(4)].number is None
