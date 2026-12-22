"""U2 page and output gates (owner U6 of 2026-12-21; REV9 9.6): a page that fails, is
short, malformed or contradicts its source's other pages makes that source unread for its
dates and stops nothing; the settings check; the U2 part of G-NO-VALUE-ALL-SURFACES.
Synthetic fixtures only.

Round 3 removed this file's fallback and coverage-plan tests (READY_s504a.md lists them).
Beta R1 F4: each exception case now reaches the code it names, not the clock check.
Beta R1 Q11: the value checks run on valid ints, on runs that append, in pairs."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_draw_source_helpers import stall_clock  # noqa: E402
from u2_draw_source_helpers import (  # noqa: E402
    D, O, NET, CORNER, EXT, M, E, val, make, std, chain, published, settings, sched,
    unit, all_dates, paired_outputs, PUB_KEYS, DAY)


# --- G-SELF-CONFLICT -----------------------------------------------------------------------

def test_g_self_conflict_required_stops():
    # round 3 (U6): both pages of the source fail; the source is unread; the run goes on
    s = std(chain(M(4), 2, 101))
    req = sched(E(4)) + 600
    second = unit("u_net_p2", NET, {M(4): (val(M(4), "x"), None)}, request_time=req,
                  dates=all_dates("2030-03-01", "2030-03-04"))
    d = make(s, extra_units=(second,))
    assert d.run_status == D.RUN_OK
    assert d.unit_outcomes["u_" + NET] == "failed:" + D.SOURCE_CONFLICT
    assert d.unit_outcomes["u_net_p2"] == "failed:" + D.SOURCE_CONFLICT
    assert (NET, M(4)) in d.lists["self_conflicts"]
    assert d.key_decisions[M(4)].sources[NET] == D.NOT_READ
    assert list(d.prefix_physical) == [M(4), E(4)]  # O alone (rule 2)


def test_g_self_conflict_optional_withdrawn_then_recount():
    s = std(chain(M(4), 2, 101))
    del s[NET][M(4)]
    del s[O][M(4)]
    req = sched(E(4)) + 600
    second = unit("u_corner_p2", CORNER, {M(4): (val(M(4), "x"), None)}, request_time=req,
                  dates=all_dates("2030-03-01", "2030-03-04"))
    d = make(s, extra_units=(second,), req=req, now=sched(M(4)) + DAY - 1)
    assert d.run_status == D.RUN_OK
    assert d.unit_outcomes["u_" + CORNER] == "failed:" + D.SOURCE_CONFLICT
    # corner's rows are gone: no read source shows M4. Inside M4's wait the walk waits
    assert M(4) not in d.key_decisions and M(4) not in d.sighted_keys
    assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and d.prefix_physical == ()
    assert (CORNER, M(4)) in d.lists["self_conflicts"]
    # round 3c: past M4's wait, O and lottery.net read its date with no row. Corner's pages
    # covering that date failed this run, so M4 is not passed (s509a's guard): it waits
    d = make(s, extra_units=(second,), req=req, now=sched(M(4)) + DAY)
    assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and d.prefix_physical == ()


# --- step 2: unit validation ---------------------------------------------------------------

def test_future_row_fails_its_unit():
    s = std(chain(M(4), 2, 101))
    s[NET][M(5)] = None  # dated after the page's request time (the bad-page rule)
    d = make(s, req=sched(E(4)) + 600)
    assert d.run_status == D.RUN_OK
    assert d.unit_outcomes["u_" + NET] == "failed:" + D.FUTURE_KEY
    assert M(5) not in d.sighted_keys
    assert d.key_decisions[M(4)].sources[NET] == D.NOT_READ
    assert list(d.prefix_physical) == [M(4), E(4)]


def test_optional_unit_failure_withdraws():
    s = std(chain(M(4), 2, 101))
    d = make(s, statuses={CORNER: D.ST_FAILED})
    assert d.run_status == D.RUN_OK
    assert d.unit_outcomes["u_" + CORNER] == "failed:" + D.SOURCE_FETCH_FAILED
    assert list(d.prefix_physical) == [M(4), E(4)]


def test_incomplete_and_malformed_pages_fail():
    s = std(chain(M(4), 2, 101))
    d = make(s, completes={NET: False})
    assert d.run_status == D.RUN_OK
    assert d.unit_outcomes["u_" + NET] == "failed:" + D.PAGE_INCOMPLETE
    s = std(chain(M(4), 2, 101))
    s[NET][E(4)] = (None, None)
    d = make(s)
    assert d.run_status == D.RUN_OK
    assert d.unit_outcomes["u_" + NET] == "failed:" + D.MALFORMED_ROW
    # O's page short: O unread, every draw waits (rule 3)
    d = make(std(chain(M(4), 2, 101)), completes={O: False})
    assert d.run_status == D.RUN_OK and d.prefix_physical == ()
    assert d.key_decisions[M(4)].code == D.OFFICIAL_NOT_YET


def test_check_plan_refusals():
    # round 3: check_plan() is gone (no plan of required units); the settings check stays
    assert D.settings_problems(settings()) == []
    assert "SCHEDULE_MISSING" in D.settings_problems(settings(schedule=None))
    assert "STALL_NOTICE_SECONDS_MISSING" in D.settings_problems(
        settings(stall_notice_seconds=0))
    assert "STALL_NOTICE_SECONDS_MISSING" in D.settings_problems(
        settings(stall_notice_seconds=True))
    with pytest.raises(TypeError):
        D.Settings(schedule={}, official_late_notice_seconds=1,
                   official_late_repeat_seconds=1)  # no default for the stall setting


def test_raw_page_hold_reported_without_stage():
    s = std(chain(M(4), 2, 101))
    del s[NET][M(4)]
    del s[O][M(4)]
    d = make(s)
    assert d.prefix_physical == ()
    assert d.raw_page_hold["applies"] is True and d.raw_page_hold["fetched_units"] == 3


def test_provenance_unknown_shown():
    d = make(std(chain(M(4), 2, 101)), provenance={NET: "INFERENCE"})
    rep = d.to_report()
    assert rep["provenance"][NET] == "INFERENCE" and rep["provenance"][O] == "UNKNOWN"
    assert "do not show" in rep["independence_note"]


# --- G-NO-VALUE-ALL-SURFACES, U2's part -----------------------------------------------------

MARK = "MARKER_7Q2Z_UNSEEN"


def mval(k, tag="m"):
    return (MARK, k[0], k[1], tag)


def _marker_runs():
    """String markers fail rule 6, so these runs append nothing; they still pass every
    marker through the report, the reprs and the log."""
    runs = []
    new = chain(M(4), 2, 101)

    def specs(over=None):
        s = {}
        for src in (O, NET, CORNER, EXT):
            s[src] = {k: (mval(k), n if src in (O, EXT) else None) for k, n in new.items()}
            s[src][E(3)] = (mval(E(3)), 100 if src in (O, EXT) else None)
        for (src, k), v in (over or {}).items():
            s[src][k] = v
        return s
    pub = {k: mval(k) for k in published()}
    runs.append(make(specs(), pub=pub))
    runs.append(make(specs({(NET, E(4)): (mval(E(4), "d"), None)}), pub=pub))
    runs.append(make(specs({(O, M(3)): (mval(M(3), "c"), 99)}), pub=pub))
    runs.append(make(specs(), pub=pub, statuses={NET: D.ST_FAILED},
                     now=sched(E(4)) + 3 * DAY))
    return runs


def test_no_value_in_report_or_repr():
    # positive control: the marker is in the inputs and a plain dump of them would show it
    assert MARK in json.dumps(mval(M(4)))
    for d in _marker_runs():
        rep = json.dumps(d.to_report(), default=str)
        assert MARK not in rep
        assert MARK not in repr(d)
        for n in d.notices:
            assert MARK not in repr(n)
    s = D.Sighting(NET, "2030-03-04", "midday", mval(M(4)), 1, "midday")
    assert MARK not in repr(s)


# Beta Q11: valid ints, runs that append and notice, checked in pairs. Each case is run
# twice with every value moved by 337 mod 1000; any output that shows a value, or a digest
# made from one, differs between the two.

def _q11_cases():
    new = chain(M(4), 4, 101)
    tnums = {k: n for k, n in zip(PUB_KEYS[:-1], range(95, 100))}
    cases = {}
    cases["append"] = lambda: make(std(new, srcs=(O, NET, CORNER, EXT)))

    def backup_differs():
        s = std(new)
        s[NET][M(5)] = (val(M(5), "other"), None)
        return make(s)
    cases["backup_differs"] = backup_differs

    def third_site():
        s = std(new, srcs=(O, NET, CORNER, EXT), anchor_by=(EXT,))
        s[O] = {k: n for k, n in s[O].items() if k[0] == "2030-03-05"}
        s[EXT][M(4)] = (val(M(4), "other"), 101)
        return make(s, dates_by={O: ("2030-03-05",)})
    cases["third_site_and_rule4"] = third_site

    def stall():
        s = std(new)
        del s[O][M(4)]
        return make(s, now=sched(M(4)) + 3 * DAY)
    cases["wait_then_stall"] = lambda: make(std({M(4): 101}), now=sched(M(4)) + 3 * DAY)
    cases["late_taken"] = stall

    def lineage():
        return make(std({E(3): 100, M(4): 101, E(4): 102}, pub_nums=tnums),
                    pub=published(PUB_KEYS[:-1]))
    cases["new_lineage"] = lineage

    def bad_value():
        s = std(new)
        s[O][M(4)] = (float(val(M(4))), 101)
        return make(s)
    cases["bad_value_unread"] = bad_value
    return cases


@pytest.mark.parametrize("name", sorted(_q11_cases()))
def test_q11_paired_valid_ints_show_no_value(name):
    (rep0, repr0, n0, d0), (rep1, repr1, n1, d1) = paired_outputs(_q11_cases()[name])
    # the intended path is reached (the check is not empty)
    paths = {
        "append": lambda d: len(d.append_stored) == 4,
        "backup_differs": lambda d: [n.code for n in d.notices] == [D.BACKUP_DIFFERS],
        "third_site_and_rule4": lambda d: any(x[0] == D.THIRD_SITE_DIFFERS for x in d.log)
        and len(d.append_stored) == 4,
        "wait_then_stall": lambda d: [n.code for n in d.notices] == [D.NOTHING_ADDED],
        "late_taken": lambda d: len(d.append_stored) == 4,
        "new_lineage": lambda d: d.new_lineage == E(3) and len(d.append_stored) == 3,
        "bad_value_unread": lambda d: any(x[0] == D.SOURCE_UNREAD for x in d.log),
    }
    assert paths[name](d0) and paths[name](d1), name
    assert rep0 == rep1 and repr0 == repr1 and n0 == n1, name


def test_q11_pair_detects_a_value_when_one_is_shown():
    # positive control for the pair: a report that did carry a value would differ
    def leaky():
        d = make(std(chain(M(4), 2, 101)))
        return D.Decision(**{**d.__dict__, "provenance": {"leak": val(M(4))}})
    (rep0, _, _, _), (rep1, _, _, _) = paired_outputs(leaky)
    assert rep0 != rep1


def _bad_inputs():
    """Beta F4: every case runs with a clock after its pages' request time, so it reaches
    the check it names. Each yields (input, expected code)."""
    pub = {k: mval(k) for k in published()}
    req = sched(E(4)) + 600
    good_u = unit("u", NET, {M(4): (mval(M(4)), None)}, request_time=req)
    cfg = settings()
    mk = lambda **kw: D.DecisionInput(**{**dict(units=(good_u,), published=pub,  # noqa: E731
                                                settings=cfg, now=req, **stall_clock(req)), **kw})
    bad_sighting_unit = D.SourceUnit("u2", NET, D.ST_OK, req, True, ("2030-03-04",),
                                     (D.Sighting(O, "2030-03-04", "midday", mval(M(4))),))
    yield mk(published={}), "PUBLISHED_EMPTY"
    yield mk(published={(MARK, "midday"): mval(M(4))}), "BAD_PUBLISHED_ROW"
    yield mk(published={M(1): None}), "BAD_PUBLISHED_ROW"
    yield mk(now=MARK), "BAD_CLOCK"
    yield mk(units=(MARK,)), "BAD_UNIT"
    yield mk(units=(good_u, good_u)), "DUPLICATE_UNIT"
    yield mk(units=(D.SourceUnit("u", MARK, D.ST_OK, req, True, ("2030-03-04",)),)), \
        "UNKNOWN_SOURCE"
    yield mk(units=(D.SourceUnit("u", NET, MARK, req, True, ("2030-03-04",)),)), "BAD_STATUS"
    yield mk(units=(D.SourceUnit("u", NET, D.ST_OK, MARK, True, ("2030-03-04",)),)), \
        "NO_REQUEST_TIME"
    yield mk(units=(D.SourceUnit("u", NET, D.ST_OK, req, True, (MARK,)),)), \
        "UNIT_DATES_INVALID"
    yield mk(units=(D.SourceUnit(7, NET, D.ST_OK, req, True,
                                 ("2030-03-04",)),)), "BAD_UNIT_ID"
    yield mk(units=(bad_sighting_unit,)), "SIGHTING_SOURCE_MISMATCH"
    yield mk(provenance={NET: MARK}), "BAD_PROVENANCE"


def test_no_value_in_any_exception():
    n = 0
    for inp, want in _bad_inputs():
        with pytest.raises(D.DecisionInputError) as ei:
            D.decide(inp)
        n += 1
        assert ei.value.code == want, want  # Beta F4: the exception the case names
        assert MARK not in str(ei.value) and MARK not in repr(ei.value)
        assert MARK not in ei.value.code and MARK not in ei.value.where
    assert n == 13
