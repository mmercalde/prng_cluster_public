"""Attack tests for scraper U2 round 3 (utils/draw_source_decide.py, package s504a), by s505a.

Governing text: the owner's rules 1-8 (2026-12-21 11:48 AM), his answers U1-U6 (12:05 PM),
the lead's table, and the owner's 2026-12-10 item 6. Report:
docs/drafts/u2_r3_attack_20261221/ATTACK_s505a.md.

A strict xfail was a finding: the code did something the named rule does not allow, or
left a case the rules decide undone. Round 3b (s506a) fixed all seven; each is now a plain
test, and the plain tests that pinned the old behaviour now pin the new one. Round 3c
(s509a): numbers no longer decide anything; the tests that pinned number behaviour now pin
that. Synthetic fixtures only (2030 dates, made-up ints). No file, no socket, no real draw.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_draw_source_helpers import stall_clock  # noqa: E402
from u2_draw_source_helpers import (  # noqa: E402
    D, O, NET, CORNER, EXT, M, E, val, make, make_input, std, chain, published, settings,
    sched, DAY, unit, all_dates, paired_outputs, PUB_KEYS, after_skip)

NEW = chain(M(4), 4, 101)          # M4 E4 M5 E5 = 101..104; anchor E3 = 100
LATE = sched(E(5)) + 3 * DAY       # every new draw is past the 24 h wait (the catch-up case)


def pre(d):
    return list(d.prefix_physical)


def ncodes(d):
    return [(n.code, n.key) for n in d.notices]


# --- rule 2 and rule 6: a number problem on a backup must not block O's draw ----------------

def test_rule2_extreme_number_differs_does_not_block_official_draw():
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    s[EXT][M(5)] = (val(M(5)), 777)
    d = make(s, req=LATE)
    assert pre(d) == list(NEW)


def test_rule2_extreme_number_differs_same_outcome_at_any_run_time():
    # round 3b (F2): the same pages give the same appends inside and past the wait.
    # Round 3c: the differing number is not even a log line
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    s[EXT][M(5)] = (val(M(5)), 777)
    assert pre(make(s)) == list(NEW)
    d = make(s, req=LATE)
    assert pre(d) == list(NEW) and not any(x[0] == D.SOURCE_UNREAD for x in d.log)


# --- rule 1: a site that differs on a stored draw stops nothing ----------------------------

def test_rule1_anchor_number_difference_stops_nothing():
    s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=(O, EXT))
    s[EXT][E(3)] = (val(E(3)), 555)
    d = make(s, req=LATE)
    assert pre(d) == list(NEW)


def test_rule1_anchor_number_difference_never_stalls():
    # round 3c: no site is asked about the anchor; nothing stalls on any run
    s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=(O, EXT))
    s[EXT][E(3)] = (val(E(3)), 555)
    for r in range(4):
        d = make(s, req=LATE + r * DAY)
        assert pre(d) == list(NEW) and "anchor_number_source" not in d.walk
        assert not any(x[0] == D.SOURCE_UNREAD for x in d.log)
        assert ncodes(d) == []


# --- rule 6 (round 3c): an out-of-sequence number changes nothing ----------------------------

def test_rule6_official_out_of_sequence_number_changes_nothing_o_stays_read():
    # round 3d (N4, ATTACK_s510a): renamed from ..._makes_o_unread. Round 3c made a number
    # change nothing. Past the wait both readings give the same result (N + C supply M5),
    # so the inside-wait run is the check: O's M5 goes in at once only if O stays read
    s = std(NEW, srcs=(O, NET, CORNER))
    s[O][M(5)] = (val(M(5)), 105)
    d = make(s, req=LATE)
    assert pre(d) == list(NEW)
    inside = make(s)  # now = E5 + 10 min: M5 is inside rule 3's 24 h wait
    assert pre(inside) == list(NEW)
    assert inside.key_decisions[M(5)].code == D.ACCEPTED
    assert inside.key_decisions[M(5)].sources[O] == D.AGREES
    assert (D.BACKUPS_AFTER_WAIT, M(5), None, None) not in inside.log
    assert not any(x[0] == D.SOURCE_UNREAD for x in inside.log)


def test_rule6_official_row_dropped_is_what_rule6_reading_gives():
    # the reading of rule 6: O unread for M5. Measured: all four go in past the wait.
    s = std(NEW, srcs=(O, NET, CORNER))
    del s[O][M(5)]
    assert pre(make(s, req=LATE)) == list(NEW)
    assert pre(make(s)) == [M(4), E(4)]  # inside the wait: quiet hold (rule 3)


def test_rule6_extreme_misnumber_below_reach_is_unread():
    s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=(EXT,))
    s[O] = {E(5): 104}
    s[EXT][M(5)] = (val(M(5)), 333)
    d = make(s, dates_by={O: ("2030-03-05",)}, req=LATE)
    assert pre(d) == list(NEW)


def test_rule6_extreme_repeated_number_below_reach_is_unread():
    s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=(EXT,))
    s[O] = {E(5): 104}
    s[EXT][M(5)] = (val(M(5)), 102)
    d = make(s, dates_by={O: ("2030-03-05",)}, req=LATE)
    assert pre(d) == list(NEW)


# --- rule 2 and rule 8a: one BACKUP_DIFFERS per difference ----------------------------------

def test_rule2_difference_seen_while_held_gets_its_notice():
    s = std(NEW)
    s[NET][E(5)] = (val(E(5), "other"), None)
    del s[O][M(5)]
    a = make(s)
    s[O][M(5)] = 103
    b = make(s, statuses={NET: D.ST_FAILED})
    assert E(5) in b.prefix_physical
    assert ncodes(a) + ncodes(b) == [(D.BACKUP_DIFFERS, E(5))]


def test_rule2_one_notice_over_three_runs_when_backup_still_differs():
    # round 3b (F4): the request is made whenever the difference is seen, so runs a and b
    # both ask for E5; U4 keeps one notice line per draw key, so the owner gets one.
    # Once stored, E5 is never looked at again (rule 1)
    s = std(NEW)
    s[NET][E(5)] = (val(E(5), "other"), None)
    del s[O][M(5)]
    a = make(s)
    s[O][M(5)] = 103
    b = make(s)
    c = make({O: {E(5): 104, M(6): 105, E(6): 106}, NET: {E(5): (val(E(5), "other"), None)}},
             pub=published(PUB_KEYS + list(NEW)))
    assert ncodes(a) == [(D.BACKUP_DIFFERS, E(5))] and ncodes(b) == [(D.BACKUP_DIFFERS, E(5))]
    assert {n.key for n in a.notices + b.notices} == {E(5)}
    assert D.BACKUP_DIFFERS not in [n.code for n in c.notices]


def test_rule2_extreme_difference_inside_wait_is_never_seen():
    # U4 limit (READY limit 2): measured, the notice depends on when the run happens
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    s[EXT][M(5)] = (val(M(5), "other"), 103)
    assert ncodes(make(s)) == []
    assert ncodes(make(s, req=LATE)) == [(D.BACKUP_DIFFERS, M(5))]


# --- rule 5 / U3: C + X never count as two; O never a history vote ---------------------------

@pytest.mark.parametrize("when", ["inside", "late"])
def test_rule5_corner_plus_extreme_never_two(when):
    s = std(NEW, srcs=(CORNER, EXT), anchor_by=(EXT,))
    d = make(s, req=None if when == "inside" else LATE)
    assert pre(d) == [] and all(x.code != D.ACCEPTED for x in d.key_decisions.values())


def test_rule5_official_never_a_history_vote():
    # below O's reach O shows nothing; N alone plus O's unusable row must not be two
    s = std(NEW, srcs=(O, NET), anchor_by=(O,))
    s[O][M(4)] = ("x", 101)  # O's row fails rule 6 -> O unread for M4
    d = make(s, req=LATE)
    assert d.key_decisions[M(4)].code == D.SINGLE_SOURCE
    # O read and covering, rule 3 past the wait, only N: still not two
    s = std(NEW, srcs=(O, NET))
    del s[O][M(4)]
    d = make(s, req=LATE)
    assert d.key_decisions[M(4)].code == D.SINGLE_SOURCE and pre(d) == []


# --- rule 3 / U5: the wait applies only inside O's reach ------------------------------------

def test_rule3_inside_reach_never_taken_before_the_wait_even_if_all_backups_agree():
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    del s[O][M(5)]
    d = make(s)
    assert d.key_decisions[M(5)].code == D.OFFICIAL_NOT_YET and pre(d) == [M(4), E(4)]
    assert ncodes(d) == []


def test_rule3_take_from_backups_writes_a_log_line():
    # round 3b (NIT): rule 3 "a log line is enough"; the take writes one, and no notice
    s = std(NEW)
    del s[O][M(5)]
    d = make(s, req=LATE)
    assert M(5) in d.prefix_physical
    assert [x for x in d.log if x[1] == M(5)] == [(D.BACKUPS_AFTER_WAIT, M(5), None, None)]
    assert ncodes(d) == []
    # held (not taken this run): no take line
    d = make(s, req=sched(E(5)) + 600)
    assert D.BACKUPS_AFTER_WAIT not in [x[0] for x in d.log]


# --- rule 8b: the stall clock ---------------------------------------------------------------

def test_rule8b_first_run_that_adds_nothing_waits_48h():
    # round 3b (F6): the clock runs from the later of the last draw added and the first
    # run. A first run 10 days after the last draw added, every page failed: no notice.
    # 48 h after the first run with still nothing added: period 0, then every 24 h
    pub = published([M(1), E(1), M(2), E(2), M(3)])
    s = {O: {}, NET: {}, CORNER: {}}
    first = sched(M(3)) + 10 * DAY

    def run(now):
        return make(s, pub=pub, req=now, last_added_at=sched(M(3)) + 3600,
                    first_run_at=first,
                    statuses={O: D.ST_FAILED, NET: D.ST_FAILED, CORNER: D.ST_FAILED},
                    dates=all_dates("2030-03-01", "2030-03-16"))
    assert run(first).notices == ()
    assert run(first + 2 * DAY - 1).notices == ()
    assert [(n.code, n.period) for n in run(first + 2 * DAY).notices] == \
        [(D.NOTHING_ADDED, 0)]
    assert [n.period for n in run(first + 3 * DAY).notices] == [1]


def test_rule8b_same_period_on_every_run_of_one_day():
    # the repeat every 24 h depends on U4 sending one notice per period. Round 3b: the
    # clock starts at the later of the last draw added and the first run
    pub = published([M(1), E(1), M(2), E(2), M(3)])
    s = {O: {}, NET: {}, CORNER: {}}
    start = sched(M(3)) + 3 * DAY
    per = []
    for h in (0, 1, 5, 23):
        now = sched(M(3)) + 10 * DAY + h * 3600
        d = make(s, pub=pub, req=now, last_added_at=sched(M(3)) + 3600, first_run_at=start,
                 dates=all_dates("2030-03-01", "2030-03-13"))
        per.append(tuple(n.period for n in d.notices))
    assert per == [(5,), (5,), (5,), (5,)]
    # the later of the two: a draw added after the first run moves the clock
    d = make(s, pub=pub, req=sched(M(3)) + 10 * DAY, last_added_at=sched(M(3)) + 9 * DAY,
             first_run_at=start, dates=all_dates("2030-03-01", "2030-03-13"))
    assert d.notices == ()


# --- U1 -------------------------------------------------------------------------------------

def _u1(keys, req):
    pub = published([M(1), E(1), M(2), E(2), M(3)])
    out = {}
    for s in (O, NET, CORNER):
        sp = {k: (n if s == O else None) for k, n in keys.items()}
        if s == O:
            sp[M(3)] = 99
        out[s] = sp
    return make(out, pub=pub, req=req)


def test_u1_lineage_evening_with_later_draws_one_version_no_stop():
    d = _u1(chain(E(3), 5, 100), LATE)
    assert d.run_status == D.RUN_OK and d.new_lineage == E(3)
    assert pre(d) == [E(3), M(4), E(4), M(5), E(5)]


def test_u1_lineage_evening_alone_waits_no_stop():
    d = _u1({E(3): 100}, LATE)
    assert d.run_status == D.RUN_OK and pre(d) == []
    assert d.deferred == ((E(3), D.DEFERRED_NEW_LINEAGE),)


def test_u1_no_evening_is_a_plain_append():
    # round 3d: E3 (shown by no source) is passed only after its 7-day skip wait (was LATE)
    d = _u1(chain(M(4), 4, 100), after_skip(E(3)))
    assert d.new_lineage is None and pre(d) == list(NEW)


# --- U2: anchor without a number ------------------------------------------------------------

def test_u2_anchor_without_number_walks_by_calendar():
    s = std(NEW, srcs=(O, NET, CORNER), anchor_by=())
    d = make(s, req=LATE)
    assert pre(d) == list(NEW)


# --- U6 -------------------------------------------------------------------------------------

def test_u6_row_outside_declared_dates_fails_the_page():
    # round 3b (F7, U6): a row dated outside the page's declared dates makes that page
    # unread for its draws; nothing is raised and the run goes on
    u = unit("u_net", NET, {M(4): None}, request_time=LATE, dates=("2030-03-05",))
    d = D.decide(D.DecisionInput(units=(u,), published=published(), settings=settings(),
                                 now=LATE, **stall_clock(LATE)))
    assert d.run_status == D.RUN_OK and d.unit_outcomes["u_net"] == "failed:" + D.ROW_OUTSIDE_DATES
    # with O and C read, N's failed page leaves C alone: M4 is not taken, nothing stops
    s = std(NEW)
    bad = unit("u_net2", NET, {M(4): None}, request_time=LATE, dates=("2030-03-05",))
    d = make({O: s[O], CORNER: s[CORNER]}, extra_units=(bad,), req=LATE)
    assert d.run_status == D.RUN_OK and pre(d) == list(NEW)


def test_u6_every_page_failed_never_stops():
    d = make(std(NEW), statuses={O: D.ST_FAILED, NET: D.ST_FAILED, CORNER: D.ST_FAILED})
    assert d.run_status == D.RUN_OK and pre(d) == []


# --- BAD_UNIT_ID ----------------------------------------------------------------------------

@pytest.mark.parametrize("uid", [" ", "a\nb", "x" * 5000])
def test_bad_unit_id_only_refuses_non_text_or_empty(uid):
    u = unit(uid, O, {M(4): 101, E(3): 100}, request_time=sched(M(4)) + 600)
    d = D.decide(D.DecisionInput(units=(u,), published=published(), settings=settings(),
                                 now=sched(M(4)) + 600, **stall_clock(sched(M(4)) + 600)))
    assert d.run_status == D.RUN_OK and uid in d.unit_outcomes


# --- leaks: paired valid ints over the finding paths ----------------------------------------

def _leak_cases():
    def p1():
        s = std(NEW, srcs=(O, NET, CORNER, EXT)); s[EXT][M(5)] = (val(M(5)), 777)
        return make(s, req=LATE)

    def p2():
        s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=(O, EXT))
        s[EXT][E(3)] = (val(E(3)), 555)
        return make(s, req=LATE)

    def p3():
        s = std(NEW, srcs=(O, NET, CORNER)); s[O][M(5)] = (val(M(5)), 105)
        return make(s, req=LATE)

    def p4():
        s = std(NEW); s[NET][E(5)] = (val(E(5), "other"), None)
        s[CORNER][M(5)] = (val(M(5), "third"), None)
        return make(s, req=LATE)

    def p5():
        s = std(NEW, srcs=(O, NET, CORNER, EXT)); del s[O][M(5)]
        s[EXT][M(5)] = (val(M(5), "other"), 103)
        return make(s, req=LATE)

    def p6():
        return _u1(chain(E(3), 5, 100), LATE)
    return {"p1": p1, "p2": p2, "p3": p3, "p4": p4, "p5": p5, "p6": p6}


@pytest.mark.parametrize("name", sorted(_leak_cases()))
def test_leak_pairs_on_finding_paths(name):
    (r0, p0, n0, _), (r1, p1, n1, _) = paired_outputs(_leak_cases()[name])
    assert r0 == r1 and p0 == p1 and n0 == n1


# --- kills for mutants that survive the shipped tests ---------------------------------------

def test_rule8b_repeat_uses_its_own_setting():
    # kills mutant rule8b (repeat taken from the 24 h wait): shipped tests use equal values
    pub = published([M(1), E(1), M(2), E(2), M(3)])
    cfg = settings(official_late_repeat_seconds=3 * DAY)
    d = make({O: {}, NET: {}, CORNER: {}}, pub=pub, cfg=cfg,
             req=sched(E(3)) + 4 * DAY + 60, dates=all_dates("2030-03-01", "2030-03-08"))
    assert [(n.code, n.period) for n in d.notices] == [(D.NOTHING_ADDED, 0)]


def test_u5_no_official_unit_means_rule3_wait():
    # kills mutant U5 (no O page at all treated as "older than the reach")
    s = std(NEW, srcs=(NET, CORNER))
    d = make(s)
    assert d.reach["o_reach_from"] is None
    assert d.key_decisions[E(5)].code == D.OFFICIAL_NOT_YET and pre(d) == [M(4), E(4)]


def test_rule6_official_two_numbers_is_no_reason_to_unread():
    # round 3c (replaces the TWO_NUMBERS kill): two numbers for one draw on O's pages make
    # O unread for nothing; no number is carried for it
    s = std(NEW, srcs=(O, NET, CORNER))
    req = sched(E(5)) + 600
    second = unit("u_official_2", O, {M(5): (val(M(5)), 999)}, request_time=req)
    d = make(s, extra_units=(second,), req=req)
    assert d.key_decisions[M(5)].code == D.ACCEPTED and pre(d) == list(NEW)
    assert d.key_decisions[M(5)].number is None and d.log == ()
