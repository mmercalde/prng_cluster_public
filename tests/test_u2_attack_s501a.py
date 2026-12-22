"""Attack tests for scraper U2 round 2 (utils/draw_source_decide.py), by s501a.

Round 2 (s500a) carries R1-A1, R1-A4b, N1 and N2's failure_code (owner 2026-12-21 9:58 AM
item 2). These tests pin the neighbours of each fix. A test marked xfail(strict=True)
asserts the fail-closed result for an open finding; it fails today, so the file is green.

Round 3 (owner rules of 2026-12-21): page_failed_notice() is gone (B192, "removed by owner
rule 12-21") with its four tests. A value of the wrong shape makes its source unread for
that draw (rule 6); the unit categories and plan modes are gone.

Synthetic fixtures only (2030 dates, made-up ints). No file, no socket, no real draw.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_draw_source_helpers import stall_clock  # noqa: E402
from u2_draw_source_helpers import (  # noqa: E402
    D, O, NET, CORNER, EXT, M, E, val, make, std, chain, published, settings, sched,
    all_dates)
from u2_draw_source_helpers import unit as mku  # noqa: E402

NEW = chain(M(4), 2, 101)
REQ = sched(E(4)) + 600
DATES = all_dates("2030-03-01", "2030-03-04")


class _IntSub(int):
    pass


def _code(fn):
    with pytest.raises(D.DecisionInputError) as ei:
        fn()
    return ei.value.code


def _unread(d, k, src):
    return (D.SOURCE_UNREAD, k, src, D.BAD_VALUE) in d.log


def _o_rule(d, src):
    """O unread -> nothing added (rule 3); another source unread -> O's rows go in."""
    if src == O:
        return d.append_stored == () and d.prefix_physical == ()
    return list(d.prefix_physical) == [M(4), E(4)]


def _units(**kw_by_src):
    us = []
    for src, spec in std(NEW).items():
        kw = dict(request_time=REQ, dates=DATES)
        kw.update(kw_by_src.get(src, {}))
        us.append(mku("u_" + src, src, spec, **kw))
    return us


def _decide(us, now=REQ):
    return D.decide(D.DecisionInput(units=tuple(us), published=published(),
                                    settings=settings(), now=now, **stall_clock(now)))


# --- R1-A1 neighbours: the comparison is exact and only reads fetched units ---------------

@pytest.mark.parametrize("req,now", [(int(REQ), float(REQ)), (float(REQ), int(REQ)),
                                     (10 ** 308, 10 ** 308 + 1)],
                         ids=["int-float", "float-int", "huge-finite"])
def test_r1a1_equal_or_earlier_across_int_and_float_appends(req, now):
    d = make(std(NEW), req=req, now=now)
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == [M(4), E(4)]


@pytest.mark.parametrize("req,now", [(2 ** 53 + 1, float(2 ** 53)),
                                     (10 ** 308 + 1, 10 ** 308)],
                         ids=["2**53+1", "10**308+1"])
def test_r1a1_later_by_one_beyond_float_precision_refused(req, now):
    # Python compares int and float exactly: an int one past a float that cannot hold it is
    # still later. Refused, as the rule says.
    assert _code(lambda: make(std(NEW), req=req, now=now)) == "BAD_REQUEST_TIME"


def test_r1a1_negative_now_with_real_request_time_refused():
    assert _code(lambda: make(std(NEW), req=REQ, now=-5)) == "BAD_REQUEST_TIME"


def test_r1a1_numpy_float_times_compared():
    np = pytest.importorskip("numpy")
    assert _code(lambda: make(std(NEW), req=np.float64(REQ + 1), now=REQ)) == "BAD_REQUEST_TIME"
    assert _code(lambda: make(std(NEW), req=REQ, now=np.float64(REQ - 1))) == "BAD_REQUEST_TIME"


@pytest.mark.parametrize("status", [D.ST_FAILED, D.ST_NOT_FETCHED])
@pytest.mark.parametrize("rt", [float("nan"), 10 ** 400, "text", None],
                         ids=["nan", "10**400", "text", "none"])
def test_r1a1_unfetched_unit_request_time_never_read(status, rt):
    us = _units(**{CORNER: dict(request_time=rt, status=status)})
    assert _decide(us).run_status == D.RUN_OK


def test_n1_int_just_past_float_range_now_refused():
    assert _code(lambda: make(std(NEW), now=2 ** 1024 - 1)) == "BAD_CLOCK"


# --- R1-A4b neighbours: every live page, every prefix key --------------------------------

def _page(uid, src, k, v, n, **kw):
    kw.setdefault("request_time", REQ)
    kw.setdefault("dates", DATES)
    return mku(uid, src, {k: (v, n)}, **kw)


def _n(src, k):
    return NEW[k] if src == O else None


@pytest.mark.parametrize("src", [O, NET, CORNER])
def test_r1a4b_same_unit_twin_row_is_checked(src):
    tw = D.Sighting(src, M(4)[0], M(4)[1], float(val(M(4))), _n(src, M(4)), "midday")
    d = make(std(NEW), extras={src: (tw,)})
    assert _unread(d, M(4), src) and _o_rule(d, src)


@pytest.mark.parametrize("src", [O, NET, CORNER])
def test_r1a4b_third_page_any_category_is_checked(src):
    # round 3: categories are gone; every live page of a source is checked
    p2 = _page("p2", src, M(4), val(M(4)), _n(src, M(4)))
    p3 = _page("p3", src, M(4), float(val(M(4))), _n(src, M(4)))
    d = make(std(NEW), extra_units=(p2, p3))
    assert _unread(d, M(4), src) and _o_rule(d, src)


def test_r1a4b_numpy_int_on_second_page_is_checked():
    np = pytest.importorskip("numpy")
    d = make(std(NEW), extra_units=(_page("p2", NET, M(4), np.int64(val(M(4))), None),))
    assert _unread(d, M(4), NET) and _o_rule(d, NET)


def test_r1a4b_second_prefix_key_named_alone():
    d = make(std(NEW), extra_units=(_page("p2", NET, E(4), float(val(E(4))), None),))
    assert [x[1:3] for x in d.log if x[0] == D.SOURCE_UNREAD] == [(E(4), NET)]


def test_r1a4b_two_bad_keys_on_two_pages_both_named():
    p2 = _page("p2", NET, M(4), float(val(M(4))), None)
    p3 = _page("p3", CORNER, E(4), _IntSub(val(E(4))), None)
    d = make(std(NEW), extra_units=(p2, p3))
    assert [x[1:3] for x in d.log if x[0] == D.SOURCE_UNREAD] == [(M(4), NET), (E(4), CORNER)]


def test_r1a4b_published_key_on_second_page_not_checked():
    # rule 1: a stored draw is never checked against any site
    d = make(std(NEW), extra_units=(_page("p2", NET, M(3), float(val(M(3))), None),))
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == [M(4), E(4)]


def test_r1a4c_footprint_now_every_page_of_a_non_voting_source():
    # round 3 (U4): inside the wait lotteryextreme is not read, so no page of it is
    # checked; a second extreme page with 101.0 changes nothing
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    x2 = lambda v: mku("x2", EXT, {M(4): (v, 101)}, request_time=REQ, dates=DATES)  # noqa: E731
    ok = make(s, extra_units=(x2(val(M(4))),))
    assert ok.run_status == D.RUN_OK and len(ok.append_stored) == 2
    d = make(s, extra_units=(x2(float(val(M(4)))),))
    assert len(d.append_stored) == 2 and not _unread(d, M(4), EXT)
    assert d.key_decisions[M(4)].sources[EXT] == D.NOT_READ


# --- N2 failure_code: the set is checked on every status ---------------------------------

def test_n2_not_fetched_unit_may_not_say_not_fetched():
    # NIT (pins as built): the check uses the failed-unit set on every status, so a
    # not-fetched unit carrying its own status word is refused
    us = _units(**{CORNER: dict(status=D.ST_NOT_FETCHED, failure_code="NOT_FETCHED")})
    assert _code(lambda: _decide(us)) == "BAD_FAILURE_CODE"


@pytest.mark.parametrize("status", [D.ST_OK, D.ST_NOT_FETCHED])
def test_n2_failed_code_on_unit_that_did_not_fail_is_ignored(status):
    # NIT (pins as built): a known failed-unit code on an ok or not-fetched unit is
    # accepted and read nowhere
    us = _units(**{CORNER: dict(status=status, failure_code=D.SOURCE_LAYOUT_CHANGED)})
    d = _decide(us)
    assert d.run_status == D.RUN_OK
    assert not any(D.SOURCE_LAYOUT_CHANGED in str(v) for v in d.unit_outcomes.values())


@pytest.mark.parametrize("status", [D.ST_OK, D.ST_NOT_FETCHED])
def test_n2_bad_code_refused_on_every_status(status):
    us = _units(**{CORNER: dict(status=status, failure_code=5)})
    assert _code(lambda: _decide(us)) == "BAD_FAILURE_CODE"
