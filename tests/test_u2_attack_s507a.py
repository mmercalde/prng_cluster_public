"""Attack s507a on U2 round 3b (package s506a).

A strict xfail was a finding the code got wrong. Round 3c (s509a, owner 2026-12-21 2:28 PM:
numbers never place anything) fixes all seven; each is a plain test now. The plain tests
that measured the old number behaviour now pin the new behaviour, or were removed (READY_s509a). Synthetic values only (made-up ints, 2030 keys, or the real
anchor's date and session as a shape with synthetic values). No file, no socket.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_draw_source_helpers import (  # noqa: E402
    D, O, NET, CORNER, EXT, M, E, val, make, make_input, std, chain, published, sched,
    DAY, paired_outputs, settings, after_skip)

NEW = chain(M(4), 4, 101)          # M4 E4 M5 E5 = 101..104; anchor E3 = 100
INSIDE = sched(E(5)) + 600         # M5, E5 inside the wait
LATE = sched(E(5)) + 3 * DAY       # every new draw past the wait

RA = ("2026-02-26", "midday")      # the real anchor's date and session (shape only)
RPUB = [("2026-02-25", "midday"), ("2026-02-25", "evening"), RA]
RNEW = chain(("2026-02-27", "midday"), 4, 501)
# round 3d: past the 02-26 evening's 7-day skip wait (was the last new draw + 2 days)
RLATE = max(sched(max(RNEW, key=D.phys)) + 2 * DAY, after_skip(("2026-02-26", "evening")))


def pre(d):
    return list(d.prefix_physical)


def _o_skips_m5():
    """O lacks M5 (late, or a dropped row) and numbers E5 one too low (103)."""
    s = std(NEW)
    del s[O][M(5)]
    s[O][E(5)] = (val(E(5)), 103)
    return s


def _real(o_anchor, x_anchor=(500, "midday")):
    specs = {O: dict(RNEW), EXT: dict(RNEW),
             NET: {RA: (val(RA), None, "midday"), **{k: None for k in RNEW}},
             CORNER: {k: None for k in RNEW}}
    if o_anchor:
        specs[O][RA] = (val(RA), *o_anchor)
    if x_anchor:
        specs[EXT][RA] = (val(RA), *x_anchor)
    return specs


def _real_make(specs, now=RLATE, **kw):
    kw.setdefault("last_added_at", sched(RA) + 3600)
    kw.setdefault("first_run_at", now - DAY)
    return make(specs, pub=published(RPUB), req=now, **kw)


# --- B1: one wrong number skips a draw that sources show, for good ---------------------

def test_rule3_official_missing_draw_not_skipped_by_wrong_later_number_inside_wait():
    d = make(_o_skips_m5(), req=INSIDE)
    assert d.key_decisions[M(5)].code == D.OFFICIAL_NOT_YET
    assert E(5) not in d.prefix_physical


def test_rule3_official_missing_draw_not_skipped_by_wrong_later_number_past_wait():
    d = make(_o_skips_m5(), req=LATE)
    assert pre(d) == list(NEW)


def test_rule4_extreme_wrong_number_does_not_skip_a_draw_two_sites_show():
    s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=(EXT,))
    s[O] = {}
    del s[EXT][M(5)]
    s[EXT][E(5)] = (val(E(5)), 103)
    d = make(s, dates_by={O: ("2030-03-06",)})
    assert pre(d) == list(NEW)


def test_rule2_extreme_wrong_number_does_not_overrule_official():
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    del s[O][M(5)]
    del s[EXT][M(5)]
    s[EXT][E(5)] = (val(E(5), "b"), 103)
    s[NET][E(5)] = (val(E(5), "b"), None)
    s[CORNER][E(5)] = (val(E(5), "b"), None)
    d = make(s, req=LATE)
    assert d.key_decisions[E(5)].sources[O] == D.AGREES
    assert M(5) in d.prefix_physical


# --- B3: a wrong O number on the stored anchor -------------------------------------------

def test_rule1_official_anchor_number_one_high_does_not_drop_first_draw():
    s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=(O, EXT))
    s[O][E(3)] = (val(E(3)), 101)
    d = make(s, req=LATE)
    assert pre(d) == list(NEW)


def test_rule1_real_anchor_official_number_one_low_stops_nothing():
    d = _real_make(_real((499, "midday")))
    assert pre(d) == list(RNEW)


def test_rule1_real_anchor_official_label_wrong_stops_nothing():
    d = _real_make(_real((500, "evening")))
    assert pre(d) == list(RNEW)


# --- F3 cases the brief names, confirmed ---------------------------------------------------

def test_f3_real_anchor_official_without_label_extreme_labels_it():
    d = _real_make(_real((500, None)))
    assert pre(d) == list(RNEW)


def test_f3_real_anchor_official_without_number_extreme_numbers_it():
    d = _real_make(_real((None, None)))
    assert pre(d) == list(RNEW)


# --- F1 cases that hold -----------------------------------------------------------------

def test_f1_one_too_high_then_true_number_repeats_is_placed_right():
    s = std(NEW)
    s[O][M(5)] = (val(M(5)), 104)            # too high, equals E5's number
    d = make(s, req=LATE)
    assert pre(d) == list(NEW)
    assert d.key_decisions[M(5)].number == 104   # carried as shown; decides nothing
    assert d.key_decisions[E(5)].number_source == O


# --- F4 ------------------------------------------------------------------------------------

def test_f4_request_on_key_held_behind_unshown_slot_every_run_no_value():
    # G2 (a limit): E4 no source shows, held inside a 10-day wait; M5 differs at N
    s = std(NEW)
    for src in (O, NET, CORNER):
        del s[src][E(4)]
    s[NET][M(5)] = (val(M(5), "x"), None)
    cfg = settings(official_late_notice_seconds=10 * DAY)
    keys = []
    for n in range(3):
        d = make(s, req=LATE + n * DAY, cfg=cfg)
        assert pre(d) == []
        keys.append([x.key for x in d.notices if x.code == D.BACKUP_DIFFERS])
    assert keys == [[M(5)]] * 3              # asked on every run; one notice is U4's job

    def run():
        return make(s, req=LATE, cfg=cfg)
    (r0, p0, n0, _), (r1, p1, n1, _) = paired_outputs(run)
    assert r0 == r1 and n0 == n1


# --- F6 ------------------------------------------------------------------------------------

def test_f6_boundaries_exact_48h_and_72h_equal_inputs():
    for h, want in ((48 - 1e-4, []), (48, [0]), (72 - 1e-4, [0]), (72, [1]), (96, [2])):
        st = LATE - h * 3600
        d = make({O: {}, NET: {}, CORNER: {}}, req=LATE, last_added_at=st, first_run_at=st)
        assert [n.period for n in d.notices] == want, h


def test_f6_clock_later_than_now_refuses_the_whole_run_names_field_only():
    with pytest.raises(D.DecisionInputError) as ei:
        make(std(NEW), req=LATE, last_added_at=LATE + 1, first_run_at=LATE - DAY)
    assert str(ei.value) == "BAD_STALL_CLOCK: last_added_at"


# --- F7 ------------------------------------------------------------------------------------

def _f7(now):
    s = std(NEW)
    s[NET] = {k: (val(k, "b"), None) for k in NEW}
    s[CORNER] = dict(s[NET])
    inp = make_input(s, now=now)
    u = [x for x in inp.units if x.source == O][0]
    bad = D.Sighting(O, "2030-02-01", "midday", val(("2030-02-01", "midday")), None, "midday")
    u2 = D.SourceUnit(unit_id=u.unit_id, source=O, status=u.status,
                      request_time=u.request_time, complete=True, dates=u.dates,
                      sightings=u.sightings + (bad,), failure_code=None)
    inp = D.DecisionInput(units=tuple(u2 if x is u else x for x in inp.units),
                          published=inp.published, settings=inp.settings, now=now,
                          last_added_at=inp.last_added_at, first_run_at=inp.first_run_at)
    return D.decide(inp)


def test_f7_one_bad_row_unreads_whole_official_page_backup_values_go_in_silently():
    d = _f7(INSIDE)
    assert d.unit_outcomes["u_" + O] == "failed:" + D.ROW_OUTSIDE_DATES
    assert d.key_decisions[M(5)].code == D.OFFICIAL_NOT_YET
    d = _f7(LATE)
    assert pre(d) == list(NEW)
    assert all(d.key_decisions[k].sources[O] == D.NOT_READ for k in NEW)
    assert d.notices == ()                   # O differed from both backups on every draw


# --- leaks on the new paths ------------------------------------------------------------------

@pytest.mark.parametrize("case", ["b1", "b2", "b3", "f7"])
def test_no_value_in_any_output_on_the_break_paths(case):
    def run():
        if case == "b1":
            return make(_o_skips_m5(), req=LATE)
        if case == "b2":
            s = std(NEW, srcs=(O, NET, CORNER, EXT))
            del s[O][M(5)]
            del s[EXT][M(5)]
            s[EXT][E(5)] = (val(E(5), "b"), 103)
            s[NET][E(5)] = (val(E(5), "b"), None)
            return make(s, req=LATE)
        if case == "b3":
            s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=(O, EXT))
            s[O][E(3)] = (val(E(3)), 101)
            return make(s, req=LATE)
        return _f7(LATE)
    (r0, p0, n0, d0), (r1, p1, n1, d1) = paired_outputs(run)
    assert r0 == r1 and p0 == p1 and n0 == n1 and repr(d0.log) == repr(d1.log)


# --- tests that kill mutants the shipped suites let live ------------------------------------

def test_rule3_log_line_only_for_a_draw_actually_appended():
    # M5 taken from N + C after the wait, but cut (a midday-only last date): no line yet
    s = std(NEW)
    del s[O][M(5)]
    for src in s:
        del s[src][E(5)]
    d = make(s, req=LATE)
    assert d.key_decisions[M(5)].code == D.ACCEPTED and M(5) not in d.prefix_physical
    assert [x for x in d.log if x[0] == D.BACKUPS_AFTER_WAIT] == []


# --- round 3c (s509a): the measured tests of the old number behaviour, rewritten --------

def test_b1_draw_waits_then_goes_in_no_hole():
    # round 3c: inside the wait M5 holds E5 (rule 7), no notice
    d = make(_o_skips_m5(), req=INSIDE)
    assert pre(d) == [M(4), E(4)] and d.notices == ()
    # next run past the wait, M4 and E4 stored: M5 from N + C, then O's E5; no hole
    pub = published()
    for k in (M(4), E(4)):
        pub[k] = val(k)
    d2 = make(_o_skips_m5(), pub=pub, req=LATE)
    assert pre(d2) == [M(5), E(5)] and d2.lists["ignored_before_anchor"] == 0
    assert not any(x[0] == D.SOURCE_UNREAD for x in d2.log)


def test_b2_official_value_goes_in_with_its_notice():
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    del s[O][M(5)]
    del s[EXT][M(5)]
    s[EXT][E(5)] = (val(E(5), "b"), 103)
    s[NET][E(5)] = (val(E(5), "b"), None)
    s[CORNER][E(5)] = (val(E(5), "b"), None)
    d = make(s, req=LATE)
    kd = d.key_decisions[E(5)]
    assert kd.code == D.ACCEPTED and kd.sources[O] == D.AGREES
    assert kd.number == 104 and kd.number_source == O
    assert d.key_decisions[M(5)].code == D.ACCEPTED and pre(d) == list(NEW)
    assert [n.key for n in d.notices if n.code == D.BACKUP_DIFFERS] == [E(5)]


def test_b3_anchor_one_high_drops_nothing():
    s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=(O, EXT))
    s[O][E(3)] = (val(E(3)), 101)
    for now in (INSIDE, LATE):
        d = make(s, req=now)
        assert d.key_decisions[M(4)].code == D.ACCEPTED
        assert pre(d) == list(NEW)
        assert d.notices == ()


def test_b3_real_anchor_one_low_no_stall():
    first = RLATE
    for h in (0, 47, 48, 72):
        now = first + h * 3600
        d = _real_make(_real((499, "midday")), now=now, first_run_at=first)
        assert pre(d) == list(RNEW)
        assert [n.code for n in d.notices] == [D.SLOT_NEVER_DRAWN]


def test_limit1_closed_anchor_unnumbered_evening_unshown():
    # round 3c (item 5): neither O nor lotteryextreme shows the anchor; nobody shows
    # 2026-02-26 evening. Inside its wait the walk waits; past it, the later draws go in
    ev = ("2026-02-26", "evening")
    first = ("2026-02-27", "midday")
    early = {src: {k: v for k, v in sp.items() if D.phys(k) <= D.phys(first)}
             for src, sp in _real(None, None).items()}
    d = _real_make(early, now=sched(first) + 600)
    assert pre(d) == [] and d.walk["stop_reason"] == D.SLOT_NOT_SHOWN
    assert d.walk["stop_key"] == ev
    out = []
    for h in (0, 48, 24 * 30):
        d = _real_make(_real(None, None), now=RLATE + h * 3600, first_run_at=RLATE)
        assert pre(d) == list(RNEW) and d.new_lineage is None
        out.append([(n.code, n.key) for n in d.notices])
    assert out == [[(D.SLOT_NEVER_DRAWN, ev)]] * 3


def test_f1_official_and_extreme_wrong_together_change_nothing():
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    s[O][M(5)] = (val(M(5)), 107)
    s[EXT][M(5)] = (val(M(5)), 107)
    d = make(s, req=LATE)
    assert pre(d) == list(NEW)
    w = d.key_decisions[M(5)].sources
    assert w[O] == D.AGREES and w[EXT] == D.AGREES and w[CORNER] == D.AGREES
    s2 = {k: dict(v) for k, v in s.items()}
    del s2[CORNER][M(5)]
    assert pre(make(s2, req=LATE)) == list(NEW)  # O alone (rule 2)


def test_u2_numbers_only_carried_official_first():
    # round 3c (replaces the placement-order kill): O's number is carried first;
    # lotteryextreme's wrong number on E5 is carried nowhere and logged nowhere
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    s[EXT][M(5)] = (val(M(5)), None)
    s[EXT][E(5)] = (val(E(5)), 103)
    d = make(s, req=LATE)
    assert pre(d) == list(NEW)
    assert (d.key_decisions[E(5)].number, d.key_decisions[E(5)].number_source) == (104, O)
    assert not any(x[0] == D.SOURCE_UNREAD for x in d.log)
