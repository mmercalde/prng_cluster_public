"""Attack tests for scraper U2 round 1 (utils/draw_source_decide.py), by s497a.

Findings: docs/drafts/u2_r1_attack_20261220/ATTACK_s497a.md. A test marked
xfail(strict=True) asserts the fail-closed result for an open finding. It fails today, so
the file is green; when the finding is fixed it passes, strict xfail turns that into a red,
and the marker comes off. Plain tests pin what round 1 holds today.

Round 3 (owner rules of 2026-12-21): entry, set-aside and late-notice tests went with that
behaviour (READY_s504a.md lists them). A value of the wrong shape makes its source unread
for that draw (rule 6); a failed page makes its source unread (U6); nothing stops.

Synthetic fixtures only (2030 dates, made-up ints). No file, no socket, no real draw.
"""
import dataclasses
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_draw_source_helpers import stall_clock  # noqa: E402
from u2_draw_source_helpers import (  # noqa: E402
    D, O, NET, CORNER, EXT, M, E, val, make, std, chain, published, settings, sched, DAY,
    all_dates)
from u2_draw_source_helpers import unit as mku  # noqa: E402

NEW = chain(M(4), 2, 101)


def _refused(fn):
    try:
        d = fn()
    except D.DecisionInputError:
        return True
    return d.run_status == D.RUN_STOPPED and d.append_stored == ()


def _nothing_added(d):
    return d.prefix_physical == () and d.append_stored == () and d.deferred == ()


def _unread(d, k, src):
    return (D.SOURCE_UNREAD, k, src, D.BAD_VALUE) in d.log


# --- R1-A1 BREAK: a finite request time after `now` still switches off FUTURE_KEY -------

BEFORE = sched(M(4)) - 3600  # the run's clock: one hour before 2030-03-04 midday


def test_r1a1_baseline_real_request_time_fails_future_rows():
    d = make(std(NEW), req=BEFORE, now=BEFORE)
    assert d.run_status == D.RUN_OK and d.append_stored == ()
    assert d.unit_outcomes["u_" + O] == "failed:" + D.FUTURE_KEY


# R1-A1 (fixed in round 2, s500a): request_time > now is refused BAD_REQUEST_TIME.
# Before, rows dated after the run clock were appended.
@pytest.mark.parametrize("req", [BEFORE + 365 * DAY, 1e18, 10 ** 15])
def test_r1a1_request_time_after_now_refused(req):
    assert _refused(lambda: make(std(NEW), req=req, now=BEFORE))
    with pytest.raises(D.DecisionInputError) as ei:
        make(std(NEW), req=req, now=BEFORE)
    assert ei.value.code == "BAD_REQUEST_TIME"


def test_r1a1_negative_request_time_fails_closed():
    d = make(std(NEW), req=-1.0, now=BEFORE)
    assert d.append_stored == () and d.unit_outcomes["u_" + O] == "failed:" + D.FUTURE_KEY


# N1 (fixed in round 2, s500a): an int too large for a float raised OverflowError from
# math.isfinite; it is now refused BAD_REQUEST_TIME.
def test_r1a1_huge_int_request_time_is_a_refusal():
    with pytest.raises(D.DecisionInputError) as ei:
        make(std(NEW), req=10 ** 400, now=BEFORE)
    assert ei.value.code == "BAD_REQUEST_TIME"


# N1 (fixed in round 2, s500a): now = 10**400 raised OverflowError (round 0 ran); it is
# now refused BAD_CLOCK.
def test_r1a7_huge_int_now_is_a_refusal():
    with pytest.raises(D.DecisionInputError) as ei:
        make(std(NEW), now=10 ** 400)
    assert ei.value.code == "BAD_CLOCK"


# --- A1 neighbours: NaN inside nested fields fails closed --------------------------------

def test_nan_value_on_every_source_appends_nothing():
    s = std(NEW)
    for src in (O, NET, CORNER):
        s[src][M(4)] = (float("nan"), s[src][M(4)])
    d = make(s)
    assert d.append_stored == ()


# --- A4, now rule 6: a bad value makes its source unread for that draw -------------------

def test_a4_numpy_int_stops():
    np = pytest.importorskip("numpy")
    s = std(NEW)
    for src in (O, NET, CORNER):
        s[src][M(4)] = (np.int64(val(M(4))), s[src][M(4)])
    d = make(s)
    assert all(_unread(d, M(4), src) for src in (O, NET, CORNER))
    assert d.key_decisions[M(4)].code == D.OFFICIAL_NOT_YET and _nothing_added(d)


def test_a4_stop_clears_deferred_tail_too():
    # 03-04 midday is past the wait and every source is unread for it: the walk stops at
    # its first step, so the later dates (and the midday tail) are not added either
    new = chain(M(4), 3, 101)
    s = std(new)
    for src in (O, NET, CORNER):
        s[src][M(4)] = ("", s[src][M(4)])
    good = make(std(new))
    assert good.deferred != ()
    d = make(s)
    assert d.key_decisions[M(4)].code == D.NOT_SIGHTED and _nothing_added(d)
    assert d.run_status == D.RUN_OK


def test_a4_bad_value_on_deferred_tail_is_rechecked_when_appended():
    s1 = std({M(4): 101})
    for src in (O, NET, CORNER):
        s1[src][M(4)] = ("", s1[src][M(4)])
    d1 = make(s1)
    assert d1.run_status == D.RUN_OK and d1.append_stored == ()
    s2 = std(NEW)
    for src in (O, NET, CORNER):
        s2[src][M(4)] = ("", s2[src][M(4)])
    d2 = make(s2)
    assert _unread(d2, M(4), O) and d2.append_stored == ()


def test_a4_current_mode_extreme_row_is_checked_though_not_read():
    # round 3 (U4): inside the wait lotteryextreme is not read at all, so its bad value is
    # neither used nor checked; O's rows go in
    s = std(NEW)
    s[EXT] = {M(4): ("", 101), E(4): (val(E(4)), 102)}
    d = make(s)
    assert d.key_decisions[M(4)].sources[EXT] == D.NOT_READ
    assert not _unread(d, M(4), EXT)
    assert list(d.prefix_physical) == [M(4), E(4)]


def test_a6_partly_read_required_o_current_page_stops():
    # round 3 (U6): O's short page makes O unread; the draws wait; nothing stops
    d = make(std(NEW), completes={O: False})
    assert d.run_status == D.RUN_OK and _nothing_added(d)
    assert d.unit_outcomes["u_" + O] == "failed:" + D.PAGE_INCOMPLETE


# --- validation NITs: raw crashes, not refusals (fail closed) ----------------------------

def _one(**kw):
    req = sched(E(4)) + 600
    us = [mku("u_" + src, src, spec, request_time=req,
              dates=all_dates("2030-03-01", "2030-03-04")) for src, spec in std(NEW).items()]
    us[1] = dataclasses.replace(us[1], **kw)
    return D.decide(D.DecisionInput(units=tuple(us), published=published(),
                                    settings=settings(), now=req, **stall_clock(req)))


# N2, failure_code (fixed in round 2, s500a): an int raised TypeError at 'failed:' + code;
# it is now refused BAD_FAILURE_CODE.
def test_r1a8_failure_code_not_text_is_a_refusal():
    with pytest.raises(D.DecisionInputError) as ei:
        _one(status=D.ST_FAILED, failure_code=5)
    assert ei.value.code == "BAD_FAILURE_CODE"


# R1-A8 NIT (fixed in round 3, Beta R1 "IDs"): a unit_id that is not non-empty text is
# refused. Was strict-xfail (a list raised TypeError, unhashable).
@pytest.mark.parametrize("uid", [["u"], 72, None, ""])
def test_r1a8_unit_id_not_text_is_a_refusal(uid):
    with pytest.raises(D.DecisionInputError) as ei:
        _one(unit_id=uid)
    assert ei.value.code == "BAD_UNIT_ID"


def test_r1a8_failure_code_text_is_free_text_in_reasons():
    # round 1 let any text pass through to refusal_reasons and unit_outcomes (this test
    # pinned that). Round 2 (s500a, owner 2026-12-21 9:58 AM, N2 failure_code) refuses a
    # code that is not one of U2's unit codes; the name is kept for the record.
    with pytest.raises(D.DecisionInputError) as ei:
        _one(status=D.ST_FAILED, failure_code="ANY_TEXT_AT_ALL")
    assert ei.value.code == "BAD_FAILURE_CODE"


# --- R1-A4b BREAK: a second live page of one source escapes the shape check ---------------
# The check reads rows[src][k], the first sighting of (source, key) among live units. A
# second live page of the same source that shows 101.0 (or True for 1, or an int subclass)
# for the same key equals the first under ==, so there is no self-conflict, and its value is
# never shape-checked. The run is OK and appends. READY: "Every value any live source shows
# for a key in the prefix must be a plain int" does not hold.

class _IntSub(int):
    pass


def _second_page(src, twin, first=None):
    s = std(NEW)
    if first is not None:
        for x in (O, NET, CORNER):
            s[x][M(4)] = (first, s[x][M(4)] if isinstance(s[x][M(4)], int) else None)
    v0 = s[src][M(4)][0] if isinstance(s[src][M(4)], tuple) else val(M(4))
    n0 = s[src][M(4)][1] if isinstance(s[src][M(4)], tuple) else s[src][M(4)]
    extra = mku("u2_" + src, src, {M(4): (twin(v0), n0)}, request_time=sched(E(4)) + 600,
                dates=all_dates("2030-03-01", "2030-03-04"))
    return make(s, extra_units=(extra,))


# R1-A4b (fixed in round 2, s500a): only the first sighting per source was shape-checked.
@pytest.mark.parametrize("src", [O, NET, CORNER])
@pytest.mark.parametrize("twin", [float, _IntSub], ids=["float", "intsub"])
def test_r1a4b_second_page_twin_value_is_shape_checked(src, twin):
    d = _second_page(src, twin)
    assert _unread(d, M(4), src)
    if src == O:  # O unread: M4 waits (rule 3)
        assert _nothing_added(d)
    else:  # O's row goes in (rule 2)
        assert list(d.prefix_physical) == [M(4), E(4)]


# R1-A4b (fixed in round 2, s500a): True == 1 on a second page of one source.
def test_r1a4b_second_page_bool_is_shape_checked():
    d = _second_page(NET, bool, first=1)
    assert _unread(d, M(4), NET) and list(d.prefix_physical) == [M(4), E(4)]


def test_r1a4b_baseline_second_page_same_int_appends():
    d = _second_page(NET, int)
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == [M(4), E(4)]


# --- A5: the rows-in-dates check applies to every status (kills mutant K9) ---------------

@pytest.mark.parametrize("status", [D.ST_OK, D.ST_FAILED, D.ST_NOT_FETCHED])
def test_a5_row_outside_dates_never_raises(status):
    # round 3b (F7, U6): a row outside the page's dates makes that page unread; it never
    # raises. A failed or not-fetched page is unread already
    d = _one(status=status, dates=("2030-03-01",))
    assert d.run_status == D.RUN_OK
    assert d.unit_outcomes["u_" + NET] != "read"
    if status == D.ST_OK:
        assert d.unit_outcomes["u_" + NET] == "failed:" + D.ROW_OUTSIDE_DATES


def test_nan_draw_number_is_ignored():
    # round 3c: a draw number never rejects a row or a page
    s = std(NEW)
    s[O][M(4)] = (val(M(4)), float("nan"))
    d = make(s)
    assert d.unit_outcomes["u_" + O] == "read"
    assert list(d.prefix_physical) == [M(4), E(4)] and d.key_decisions[M(4)].number is None
