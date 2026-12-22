"""Round-2 tests for scraper U2 (utils/draw_source_decide.py), by s500a.

Owner ruling 2026-12-21 9:58 AM item 2: R1-A1, R1-A4b, N1 and N2's failure_code. The
reproducers are s497a's (tests/test_u2_attack_s497a.py); this file adds the edges and the
good input next to each check.

Round 3 (owner rules of 2026-12-21): a failed unit no longer stops the run (U6), and a
value of the wrong shape makes that source unread for that draw (rule 6). The tests below
keep their names; their expected results follow the new rules.

Synthetic fixtures only (2030 dates, made-up ints). No file, no socket, no real draw.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_draw_source_helpers import stall_clock  # noqa: E402
from u2_draw_source_helpers import (  # noqa: E402
    D, O, NET, CORNER, M, E, val, make, std, chain, published, settings, sched, DAY,
    all_dates)
from u2_draw_source_helpers import unit as mku  # noqa: E402

NEW = chain(M(4), 2, 101)
REQ = sched(E(4)) + 600


def _code(fn):
    with pytest.raises(D.DecisionInputError) as ei:
        fn()
    return ei.value.code


def _unread(d, k, src):
    return (D.SOURCE_UNREAD, k, src, D.BAD_VALUE) in d.log


# --- R1-A1: request_time later than now ----------------------------------------------

def test_r1a1_request_time_equal_to_now_appends():
    d = make(std(NEW), req=REQ, now=REQ)
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == [M(4), E(4)]


@pytest.mark.parametrize("delta", [1, 0.001])
def test_r1a1_request_time_just_after_now_refused(delta):
    assert _code(lambda: make(std(NEW), req=REQ + delta, now=REQ)) == "BAD_REQUEST_TIME"


def test_r1a1_now_later_than_request_time_appends():
    d = make(std(NEW), req=REQ, now=REQ + 3600)
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == [M(4), E(4)]


def _units(**kw_by_src):
    us = []
    for src, spec in std(NEW).items():
        kw = dict(request_time=REQ, dates=all_dates("2030-03-01", "2030-03-04"))
        kw.update(kw_by_src.get(src, {}))
        us.append(mku("u_" + src, src, spec, **kw))
    return us


def _decide(us, now=REQ):
    return D.decide(D.DecisionInput(units=tuple(us), published=published(),
                                    settings=settings(), now=now, **stall_clock(now)))


def test_r1a1_one_unit_after_now_refuses_whole_input():
    us = _units(**{CORNER: dict(request_time=REQ + 60)})
    assert _code(lambda: _decide(us)) == "BAD_REQUEST_TIME"


@pytest.mark.parametrize("status", [D.ST_FAILED, D.ST_NOT_FETCHED])
def test_r1a1_unfetched_or_failed_unit_request_time_not_compared(status):
    # only a fetched (ok) unit's request time is read; a failed or unfetched page's time
    # does not decide anything, so it is not compared with now
    us = _units(**{CORNER: dict(request_time=REQ + 10 * DAY, status=status)})
    d = _decide(us)
    assert d.run_status == D.RUN_OK


# --- N1: ints too large for a float ----------------------------------------------------

@pytest.mark.parametrize("big", [10 ** 400, -(10 ** 400)])
def test_n1_huge_request_time_refused(big):
    assert _code(lambda: make(std(NEW), req=big, now=REQ)) == "BAD_REQUEST_TIME"


@pytest.mark.parametrize("big", [10 ** 400, -(10 ** 400)])
def test_n1_huge_now_refused(big):
    assert _code(lambda: make(std(NEW), req=REQ, now=big)) == "BAD_CLOCK"


def test_n1_large_int_that_fits_a_float_is_compared_not_crashed():
    # 10**300 is finite as a float; it is a real (if absurd) time after now
    assert _code(lambda: make(std(NEW), req=10 ** 300, now=REQ)) == "BAD_REQUEST_TIME"


def test_n1_int_request_time_still_accepted():
    d = make(std(NEW), req=int(REQ), now=int(REQ))
    assert d.run_status == D.RUN_OK


# --- N2, failure_code only -------------------------------------------------------------

def _failed(code):
    return _units(**{CORNER: dict(status=D.ST_FAILED, failure_code=code)})


@pytest.mark.parametrize("code", sorted(D.UNIT_FAILURE_CODES))
def test_n2_known_failure_code_accepted_and_reported(code):
    d = _decide(_failed(code))
    assert d.run_status == D.RUN_OK
    assert d.unit_outcomes["u_" + CORNER] == "failed:" + code


def test_n2_unit_failure_codes_are_the_known_unit_codes():
    assert D.UNIT_FAILURE_CODES == {D.SOURCE_FETCH_FAILED, D.SOURCE_LAYOUT_CHANGED,
                                    D.PAGE_INCOMPLETE, D.MALFORMED_ROW, D.FUTURE_KEY,
                                    D.SOURCE_CONFLICT,
                                    D.ROW_OUTSIDE_DATES}  # round 3b (F7, U6)


def test_n2_none_failure_code_defaults_to_fetch_failed():
    d = _decide(_failed(None))
    assert d.unit_outcomes["u_" + CORNER] == "failed:" + D.SOURCE_FETCH_FAILED


class _StrSub(str):
    pass


@pytest.mark.parametrize("code", ["", "source_fetch_failed", " SOURCE_FETCH_FAILED",
                                  "NOT_FETCHED", "REQUIRED_UNIT_NOT_FETCHED",
                                  "ANY_TEXT_AT_ALL", 5, 0, True, b"SOURCE_FETCH_FAILED",
                                  ["SOURCE_FETCH_FAILED"],
                                  _StrSub(D.SOURCE_FETCH_FAILED)],
                         ids=lambda c: repr(c)[:30])
def test_n2_unknown_failure_code_refused(code):
    assert _code(lambda: _decide(_failed(code))) == "BAD_FAILURE_CODE"


def test_n2_failure_code_checked_on_any_status():
    # the field must be None or a unit code whatever the status; an ok unit carrying
    # free text is refused too, so no text can ride along unseen
    us = _units(**{CORNER: dict(failure_code="ANY_TEXT_AT_ALL")})
    assert _code(lambda: _decide(us)) == "BAD_FAILURE_CODE"


def test_n2_required_failed_unit_code_reaches_stop():
    # round 3 (U6): the code reaches the unit's outcome; the run is not stopped
    us = _units(**{CORNER: dict(status=D.ST_FAILED, failure_code=D.SOURCE_LAYOUT_CHANGED)})
    d = _decide(us)
    assert d.run_status == D.RUN_OK and d.primary_code is None
    assert d.unit_outcomes["u_" + CORNER] == "failed:" + D.SOURCE_LAYOUT_CHANGED


# --- R1-A4b: every valid sighting on a live unit ---------------------------------------

def _second(src, value, key=M(4), status=D.ST_OK, new=NEW):
    s = std(new)
    n0 = s[src][key][1] if isinstance(s[src][key], tuple) else s[src][key]
    extra = mku("u2_" + src, src, {key: (value, n0)}, request_time=REQ, status=status,
                dates=all_dates("2030-03-01", "2030-03-04"))
    return make(s, extra_units=(extra,), req=REQ)


def test_r1a4b_second_page_bad_value_names_the_key():
    # O's second page shows 101.0: O is unread for M4, which waits (rule 3)
    d = _second(O, float(val(M(4))))
    assert _unread(d, M(4), O) and d.key_decisions[M(4)].code == D.OFFICIAL_NOT_YET
    assert d.append_stored == () and d.run_status == D.RUN_OK


def test_r1a4b_third_page_bad_value_stops():
    s = std(NEW)
    n0 = s[NET][M(4)]
    pages = tuple(mku(f"u{i}_" + NET, NET, {M(4): (v, n0)}, request_time=REQ,
                      dates=all_dates("2030-03-01", "2030-03-04"))
                  for i, v in ((2, val(M(4))), (3, float(val(M(4))))))
    d = make(s, extra_units=pages, req=REQ)
    assert _unread(d, M(4), NET) and d.key_decisions[M(4)].sources[NET] == D.NOT_READ


def test_r1a4b_second_page_bad_value_on_key_not_appended_does_not_stop():
    # 03-05 midday is the deferred midday tail. Round 3: every new draw's rows are checked
    # when it is judged, so lottery.net is unread for it already; nothing stops
    new = chain(M(4), 3, 101)
    s = std(new)
    n0 = s[NET][M(5)]
    extra = mku("u2_" + NET, NET, {M(5): (float(val(M(5))), n0)}, request_time=sched(M(5)) + 600,
                dates=all_dates("2030-03-01", "2030-03-05"))
    d = make(s, extra_units=(extra,))
    assert d.run_status == D.RUN_OK
    assert M(5) not in d.prefix_physical and d.append_stored != ()
    assert _unread(d, M(5), NET)


def test_r1a4b_second_page_on_withdrawn_unit_not_checked():
    # a second page that failed is not live; its rows count for nothing (U6), so its value
    # is not shape-checked
    d = _second(NET, float(val(M(4))), status=D.ST_FAILED)
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == [M(4), E(4)]


def test_r1a4b_second_page_different_value_is_still_a_self_conflict():
    # a different int on a second page is a self-conflict: both lottery.net pages fail,
    # lottery.net is unread, and O's rows go in alone (rule 2)
    d = _second(NET, (val(M(4)) + 1) % 1000)
    assert (NET, M(4)) in d.lists["self_conflicts"] and not _unread(d, M(4), NET)
    assert d.unit_outcomes["u2_" + NET] == "failed:" + D.SOURCE_CONFLICT
    assert list(d.prefix_physical) == [M(4), E(4)]


def test_r1a4b_two_good_pages_per_source_append():
    s = std(NEW)
    extras = tuple(mku("u2_" + src, src, {M(4): (val(M(4)), s[src][M(4)] if not
                                                isinstance(s[src][M(4)], tuple)
                                                else s[src][M(4)][1])},
                       request_time=REQ, dates=all_dates("2030-03-01", "2030-03-04"))
                   for src in (O, NET, CORNER))
    d = make(s, extra_units=extras, req=REQ)
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == [M(4), E(4)]


def test_well_formed_input_unchanged_by_round2():
    # the s494a well-formed case: identical report on round 2
    d = make(std(NEW))
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == [M(4), E(4)]
    assert d.log == ()


def test_r1a4b_second_page_withdrawn_for_incomplete_not_checked():
    # an ok page read only in part fails (PAGE_INCOMPLETE). Its unit is not live, so its
    # value is not shape-checked
    s = std(NEW)
    extra = mku("u2_" + NET, NET, {M(4): (float(val(M(4))), s[NET][M(4)])}, request_time=REQ,
                complete=False, dates=all_dates("2030-03-01", "2030-03-04"))
    d = make(s, extra_units=(extra,), req=REQ)
    assert d.unit_outcomes["u2_" + NET] == "failed:" + D.PAGE_INCOMPLETE
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == [M(4), E(4)]
