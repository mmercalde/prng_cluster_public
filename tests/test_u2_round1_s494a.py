"""Round 1 tests for scraper U2 (utils/draw_source_decide.py), by s494a.

Owner 2026-12-20 4:55 PM item 3: one fix round for A1, A2, A3, A4, A5, A6 and the A7/A8
validation pass of ATTACK_s491a.md. tests/test_u2_attack_s491a.py shows each finding is
closed (refused or stopped). This file pins *how*: the reason code of each refusal, that
nothing is appended, and that well-formed input next to each check still passes.

Round 3 (owner rules of 2026-12-21): A2, A3 and A6's entry and fallback tests went with the
owner entries and the coverage plan. A4 is now rule 6: a value of the wrong shape makes
that source unread for that draw; it no longer stops the run.

Synthetic fixtures only (2030 dates, made-up values). No file, no socket, no real draw.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_draw_source_helpers import stall_clock  # noqa: E402
from u2_draw_source_helpers import (  # noqa: E402
    D, O, NET, CORNER, M, E, val, make, std, chain, published, settings, sched, SCHED)
from u2_draw_source_helpers import unit as mku  # noqa: E402

NEW = chain(M(4), 2, 101)
MARK = "MARKER_R1_9XQ_UNSEEN"


def code_of(fn):
    with pytest.raises(D.DecisionInputError) as ei:
        fn()
    assert MARK not in str(ei.value) and MARK not in repr(ei.value)
    return ei.value.code


def one_unit_input(**unit_kw):
    """A single, otherwise good, lottery.net unit; unit_kw overrides SourceUnit fields."""
    req = sched(E(4)) + 600
    u = mku("u", NET, {M(4): None}, request_time=req)
    fields = dict(unit_id=u.unit_id, source=u.source, status=u.status,
                  request_time=u.request_time, complete=u.complete, dates=u.dates,
                  sightings=u.sightings, failure_code=u.failure_code)
    fields.update(unit_kw)
    return D.DecisionInput(units=(D.SourceUnit(**fields),), published=published(),
                           settings=settings(), now=req, **stall_clock(req))


# --- A1: a request time must be a finite number ---------------------------------------

@pytest.mark.parametrize("t", [float("nan"), float("inf"), float("-inf"), True])
def test_a1_request_time_code(t):
    assert code_of(lambda: D.decide(one_unit_input(request_time=t))) == "BAD_REQUEST_TIME"


@pytest.mark.parametrize("t", [None, "1", MARK])
def test_a1_missing_request_time_keeps_its_code(t):
    # not a number at all keeps the round-0 code; only NaN, inf and bool are new
    assert code_of(lambda: D.decide(one_unit_input(request_time=t))) == "NO_REQUEST_TIME"


def test_a1_not_fetched_unit_needs_no_request_time():
    # the rule binds fetched units only; an unfetched unit carries None
    s = std(NEW)
    d = make(s, statuses={CORNER: D.ST_NOT_FETCHED})
    assert d.run_status == D.RUN_OK and d.unit_outcomes["u_" + CORNER] == "not_fetched"


# --- A7: the clock and the schedule ----------------------------------------------------

@pytest.mark.parametrize("now", [float("nan"), float("inf"), float("-inf"), True, "1"])
def test_a7_clock_code(now):
    inp = one_unit_input()
    inp = D.DecisionInput(units=inp.units, published=inp.published,
                          settings=inp.settings, now=now,
                          last_added_at=inp.last_added_at, first_run_at=inp.first_run_at)
    assert code_of(lambda: D.decide(inp)) == "BAD_CLOCK"


@pytest.mark.parametrize("t", ["25:00:00", "-1:00:00", "13:60:00", "13:00:60", "24:00:00",
                               "1:00:00", "13:00", "13:00:00 ", "١٣:00:00",
                               "1a:00:00", 130000, None])
def test_a7_schedule_refused(t):
    sch = dict(SCHED, midday=t)
    assert "SCHEDULE_INVALID" in D.settings_problems(settings(schedule=sch))
    d = make(std(NEW), cfg=settings(schedule=sch))
    assert d.run_status == D.RUN_STOPPED and d.primary_code == D.PLAN_REFUSED
    assert d.append_stored == ()


@pytest.mark.parametrize("t", ["00:00:00", "23:59:59", "13:00:00"])
def test_a7_schedule_edges_accepted(t):
    assert D.settings_problems(settings(schedule=dict(SCHED, midday=t))) == []


def test_a7_timezone_must_be_text():
    assert "SCHEDULE_INVALID" in D.settings_problems(
        settings(schedule=dict(SCHED, timezone=None)))


# --- A4, now rule 6: a value of the wrong shape makes that source unread for that draw ----

def _shape_run(bad, keys=(M(4),), srcs=(O, NET, CORNER), **kw):
    s = std(NEW)
    for k in keys:
        for src in srcs:
            s[src][k] = (bad, s[src][k] if isinstance(s[src][k], int) else None)
    return make(s, **kw)


class _IntSub(int):
    pass


def _unread(d, k, src):
    return (D.SOURCE_UNREAD, k, src, D.BAD_VALUE) in d.log


@pytest.mark.parametrize("bad", ["", "123", "007", 1000, -1, True, False, 1.0, [1, 2, 3],
                                 (1, 2, 3), _IntSub(5), MARK])
def test_a4_bad_shape_stops_and_appends_nothing(bad):
    # round 3 (rule 6): every source shows a bad value for M4, so every source is unread
    # for M4. Inside O's reach and before the wait: OFFICIAL_NOT_YET. Nothing is appended;
    # the run is OK
    d = _shape_run(bad)
    assert d.run_status == D.RUN_OK and d.primary_code is None
    assert all(_unread(d, M(4), src) for src in (O, NET, CORNER))
    assert d.key_decisions[M(4)].code == D.OFFICIAL_NOT_YET
    assert d.prefix_physical == () and d.append_stored == ()
    assert MARK not in json.dumps(d.to_report(), default=str) and MARK not in repr(d)


def test_a4_one_bad_source_is_enough():
    # one cross-check shows a str of digits: that source is unread for M4; O's row goes in
    s = std(NEW)
    s[NET][M(4)] = ("101", None)
    d = make(s)
    assert _unread(d, M(4), NET) and d.key_decisions[M(4)].sources[NET] == D.NOT_READ
    assert list(d.prefix_physical) == [M(4), E(4)] and d.notices == ()


@pytest.mark.parametrize("src", [NET, CORNER])
@pytest.mark.parametrize("twin", [lambda v: float(v), lambda v: _IntSub(v)])
def test_a4_equal_but_not_int_on_one_source(src, twin):
    # 101.0 == 101: the twin's source is unread for M4; it neither agrees nor differs
    s = std(NEW)
    v = s[src][M(4)]
    s[src][M(4)] = (twin(val(M(4))), v)
    d = make(s)
    assert d.key_decisions[M(4)].code == D.ACCEPTED and _unread(d, M(4), src)
    assert d.key_decisions[M(4)].sources[src] == D.NOT_READ


def test_a4_bool_equal_to_one_on_one_source():
    s = std({M(4): 101, E(4): 102})
    s[O][M(4)] = (1, 101)
    s[NET][M(4)] = (True, None)
    s[CORNER][M(4)] = (1, None)
    d = make(s)
    assert d.key_decisions[M(4)].code == D.ACCEPTED and _unread(d, M(4), NET)
    assert not _unread(d, M(4), O) and not _unread(d, M(4), CORNER)


@pytest.mark.parametrize("good", [0, 999, 7])
def test_a4_edges_accepted(good):
    d = _shape_run(good)
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == [M(4), E(4)]


def test_a4_check_sits_at_the_append_only():
    # a bad value on a draw the walk does not reach changes only that draw
    s = std(NEW)
    s[NET][M(5)] = ("", None)
    d = make(s)
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == [M(4), E(4)]
    assert _unread(d, M(5), NET)
    assert d.key_decisions[M(5)].code == D.OFFICIAL_NOT_YET


def test_a4_marker_run_keeps_full_report():
    d = _shape_run(MARK, keys=tuple(NEW))
    assert d.run_status == D.RUN_OK and d.key_decisions and d.lists
    assert MARK not in json.dumps(d.to_report(), default=str)


# --- A5: a unit's dates ------------------------------------------------------------------

@pytest.mark.parametrize("dates,code", [
    ((), "UNIT_DATES_EMPTY"),
    (["2030-03-04"], "UNIT_DATES_EMPTY"),          # not a tuple
    (("2030-3-4",), "UNIT_DATES_INVALID"),
    (("2030-03-04", "2030-03-04"), "UNIT_DATES_INVALID"),
    ((20300304,), "UNIT_DATES_INVALID"),
    ((MARK,), "UNIT_DATES_INVALID"),
])
def test_a5_dates_code(dates, code):
    assert code_of(lambda: D.decide(one_unit_input(dates=dates))) == code


def test_a5_row_outside_dates_fails_the_page():
    # round 3b (F7, U6): its row is on 03-04, the page declares 03-05. The page is unread
    # for its draws; nothing is raised and the run goes on
    d = D.decide(one_unit_input(dates=("2030-03-05",)))
    assert d.run_status == D.RUN_OK
    assert d.unit_outcomes["u"] == "failed:" + D.ROW_OUTSIDE_DATES


@pytest.mark.parametrize("status", [D.ST_FAILED, D.ST_NOT_FETCHED])
def test_a5_dates_checked_for_every_status(status):
    # a failed unit's dates still say which draws its source is unread for
    assert code_of(lambda: D.decide(one_unit_input(status=status, request_time=None,
                                                   sightings=(), dates=()))) == \
        "UNIT_DATES_EMPTY"


# --- A6, now U6: a unit that was not fetched makes its source unread --------------------

@pytest.mark.parametrize("src", [O, NET, CORNER])
def test_a6_required_not_fetched_code(src):
    d = make(std(NEW), statuses={src: D.ST_NOT_FETCHED})
    assert d.run_status == D.RUN_OK and d.primary_code is None
    assert d.unit_outcomes["u_" + src] == "not_fetched"
    assert d.key_decisions[M(4)].sources[src] == D.NOT_READ
    if src == O:  # O unread: every draw waits (rule 3)
        assert d.append_stored == ()
    else:  # O alone (rule 2)
        assert list(d.prefix_physical) == [M(4), E(4)]


# --- A8: the remaining shapes -----------------------------------------------------------

@pytest.mark.parametrize("c", ["no", "", 1, 0, None])
def test_a8_complete_code(c):
    assert code_of(lambda: D.decide(one_unit_input(complete=c))) == "BAD_COMPLETE"


def test_a8_sightings_must_be_tuple():
    inp = one_unit_input()
    assert code_of(lambda: D.decide(one_unit_input(sightings=list(inp.units[0].sightings)))) \
        == "BAD_SIGHTINGS"


def test_a8_provenance_must_be_dict():
    assert code_of(lambda: make(std(NEW), provenance=[(NET, "UNKNOWN")])) == "BAD_PROVENANCE"


def test_well_formed_input_unchanged():
    # the validation pass changes no decision on well-formed input
    d = make(std(NEW))
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == [M(4), E(4)]
    assert d.notices == () and d.log == ()
