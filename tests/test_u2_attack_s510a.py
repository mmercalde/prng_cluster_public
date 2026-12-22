"""Attack s510a on scraper U2 round 3c (package s509a). Synthetic inputs only.

Governing text: the owner's 2026-12-21 2:28 PM block (rule 6 changed: a draw's place is its
date and session; numbers decide nothing; the anchor is the last stored draw; a slot is
passed as never drawn only when its wait has passed, no read source shows a row for it, and
a read source shows a later slot), with rules 1-8 of 11:48 AM and the 1:12 PM block.

A plain test pins a confirmed behaviour. A strict xfail is a finding the code gets wrong;
its reason names the rule. Every value is made up; dates are in 2030 except the real
anchor shape (2026-02-26 midday), which uses made-up values.
"""
import os
import random
import sys
from datetime import date, timedelta

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils import draw_source_decide as D  # noqa: E402

O, N, C, X = D.SRC_O, D.SRC_NET, D.SRC_CORNER, D.SRC_EXTREME
SCHED = {"timezone": "America/Los_Angeles", "midday": "13:00:00", "evening": "18:30:00"}
H = 3600
DAY = 24 * H


SKIP = 7 * DAY  # round 3d (owner 2026-12-21 3:37 PM ruling 3): the skip's own wait


def settings(wait=DAY, skip=SKIP):
    return D.Settings(schedule=SCHED, official_late_notice_seconds=wait,
                      official_late_repeat_seconds=DAY, stall_notice_seconds=2 * DAY,
                      never_drawn_wait_seconds=skip)


def K(day, s, month=4, year=2030):
    return (date(year, month, day).isoformat(), "midday" if s == "m" else "evening")


def t(k):
    return D.scheduled_epoch(k, SCHED)


def nxt(k):
    return D.next_slot(k)


def slots(first, n):
    out = [first]
    while len(out) < n:
        out.append(nxt(out[-1]))
    return out


SHIFT = [0]


def v(k, tag=0):
    """Made-up value 0-999 from the key; tag gives a different value; SHIFT pairs runs."""
    o = date.fromisoformat(k[0]).toordinal() * 2 + (k[1] == "evening")
    return (o * 37 + tag * 211 + SHIFT[0]) % 1000


def dates_between(a, b):
    d0, d1 = date.fromisoformat(a), date.fromisoformat(b)
    return tuple((d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1))


def page(uid, src, rows, dates, *, req, status=D.ST_OK, complete=True):
    """rows: {key: value or (value, number) or (value, number, label)}"""
    sg = []
    for k, r in rows.items():
        if not isinstance(r, tuple):
            r = (r,)
        val = r[0]
        num = r[1] if len(r) > 1 else None
        lab = r[2] if len(r) > 2 else None
        sg.append(D.Sighting(src, k[0], k[1], val, num, lab))
    return D.SourceUnit(uid, src, status, req if status == D.ST_OK else None, complete,
                        tuple(dates), tuple(sg),
                        D.SOURCE_FETCH_FAILED if status == D.ST_FAILED else None)


def run(units, pub, now, *, wait=DAY, skip=SKIP, last_added=None):
    if last_added is None:
        last_added = min(now, t(max(pub, key=D.phys)))
    inp = D.DecisionInput(units=tuple(units), published=dict(pub), settings=settings(wait, skip),
                          now=now, last_added_at=last_added, first_run_at=last_added)
    return D.decide(inp)


# anchor 2030-04-03 evening; new slots M4 E4 M5 E5 M6 E6
PUB = {k: v(k) for k in slots(K(1, "m"), 6)}
A = K(3, "e")
M4, E4, M5, E5, M6, E6 = slots(K(4, "m"), 6)
DATES = dates_between("2030-04-01", "2030-04-07")


def codes(d):
    return [n.code for n in d.notices]


# ---------------------------------------------------------------- B1-B4, limit 1

@pytest.mark.parametrize("late", [False, True])
def test_b1_official_lacks_m5_and_misnumbers_e5_nothing_dropped(late):
    now = t(E5) + (3 * DAY if late else 600)
    o = {M4: (v(M4), 101), E4: (v(E4), 102), E5: (v(E5), 103)}  # E5 should be 104
    bk = {k: v(k) for k in (M4, E4, M5, E5)}
    d = run([page("o", O, o, DATES, req=now), page("n", N, bk, DATES, req=now),
             page("c", C, bk, DATES, req=now)], PUB, now)
    if late:
        assert set(d.append_stored) == {M4, E4, M5, E5}
        assert (D.BACKUPS_AFTER_WAIT, M5, None, None) in d.log
    else:
        assert set(d.append_stored) == {M4, E4}
        assert d.key_decisions[M5].code == D.OFFICIAL_NOT_YET
        assert d.walk["stop_key"] == M5
    assert d.lists["never_drawn"] == () and d.walk["never_drawn"] == ()
    assert D.SLOT_NEVER_DRAWN not in codes(d)


def test_b1_below_reach_extreme_lacks_m5_misnumbers_e5():
    now = t(E5) + 600
    odates = dates_between("2030-04-10", "2030-04-12")  # O's reach starts after every key
    bk = {k: v(k) for k in (M4, E4, M5, E5)}
    x = {M4: (v(M4), 101), E4: (v(E4), 102), E5: (v(E5), 103)}
    d = run([page("o", O, {}, odates, req=now), page("n", N, bk, DATES, req=now),
             page("c", C, bk, DATES, req=now), page("x", X, x, DATES, req=now)], PUB, now)
    assert set(d.append_stored) == {M4, E4, M5, E5}
    assert d.walk["never_drawn"] == ()


def test_b2_extreme_wrong_number_never_overrules_official():
    now = t(E5) + 3 * DAY
    o = {M4: (v(M4), 101), E4: (v(E4), 102), E5: (v(E5), 104)}
    x = {M4: (v(M4), 101), E4: (v(E4), 102), E5: (v(E5, 1), 103)}
    nn = {M4: v(M4), E4: v(E4), M5: v(M5), E5: v(E5, 1)}
    d = run([page("o", O, o, DATES, req=now), page("n", N, nn, DATES, req=now),
             page("c", C, dict(nn), DATES, req=now), page("x", X, x, DATES, req=now)], PUB, now)
    assert set(d.append_stored) == {M4, E4, M5, E5}
    kd = d.key_decisions[E5]
    assert kd.code == D.ACCEPTED and kd.sources[O] == D.AGREES
    assert kd.sources[N] == D.DIFFERS and kd.sources[X] == D.DIFFERS
    assert kd.number == 104 and kd.number_source == O
    assert [n.key for n in d.notices if n.code == D.BACKUP_DIFFERS] == [E5]


@pytest.mark.parametrize("off", [+1, -1, +500])
def test_b3_official_anchor_number_off_changes_nothing(off):
    now = t(E5) + 600
    allk = {k: v(k) for k in (M4, E4, M5, E5)}
    base = None
    for o_anchor_num in (100, 100 + off):
        o = {A: (PUB[A], o_anchor_num), **{k: (allk[k], 101 + i) for i, k in enumerate(allk)}}
        d = run([page("o", O, o, DATES, req=now), page("n", N, allk, DATES, req=now)], PUB, now)
        r = d.to_report()
        if base is None:
            base = r
        assert r == base
    assert set(d.append_stored) == {M4, E4, M5, E5}


REAL = {k: v(k) for k in slots(("2026-02-24", "midday"), 5)}  # ends 2026-02-26 midday
REAL_A = ("2026-02-26", "midday")
EV26 = ("2026-02-26", "evening")
R27M, R27E, R28M, R28E = slots(("2026-02-27", "midday"), 4)
RDATES = dates_between("2026-02-24", "2026-03-01")
ODATES = dates_between("2026-11-20", "2026-12-20")  # O's reach starts long after Feb
# round 3d: a run past the 7-day skip wait of the 02-26 evening (was t(R28E) + 3 days)
RNOW = t(EV26) + SKIP + 3 * H


@pytest.mark.parametrize("label", [None, "evening", "midday", "garbage", 7])
@pytest.mark.parametrize("anum", [None, 499, 500, 501])
def test_b3_b4_real_anchor_shape_number_and_label_change_nothing(label, anum):
    now = RNOW
    later = {k: v(k) for k in (R27M, R27E, R28M, R28E)}
    o_rows = {REAL_A: (REAL[REAL_A], anum, label)}
    x_rows = {REAL_A: (REAL[REAL_A], 500, "midday"), **later}
    d = run([page("o", O, o_rows, ("2026-02-26",) + ODATES, req=now),
             page("n", N, later, RDATES, req=now), page("c", C, later, RDATES, req=now),
             page("x", X, x_rows, RDATES, req=now)], REAL, now)
    assert d.walk["anchor"] == REAL_A
    assert set(d.append_stored) == {R27M, R27E, R28M, R28E}
    assert d.lists["never_drawn"] == (EV26,)
    assert codes(d).count(D.SLOT_NEVER_DRAWN) == 1
    assert d.new_lineage is None


def _real_world(ev_src, now, *, rdates=RDATES):
    later = {k: v(k) for k in (R27M, R27E, R28M, R28E)}
    us = []
    for uid, src in (("n", N), ("c", C), ("x", X)):
        rows = dict(later)
        if src in ev_src:
            rows[EV26] = v(EV26)
        us.append(page(uid, src, rows, rdates, req=now))
    us.append(page("o", O, {}, ODATES, req=now))
    return us


def test_limit1_evening_not_shown_passed_with_one_notice():
    now = RNOW
    d = run(_real_world((), now), REAL, now)
    assert set(d.append_stored) == {R27M, R27E, R28M, R28E}
    assert d.lists["never_drawn"] == (EV26,)
    assert [(n.code, n.key, n.sources) for n in d.notices] == [(D.SLOT_NEVER_DRAWN, EV26, {})]
    assert (D.SLOT_NEVER_DRAWN, EV26, None, None) in d.log


def test_limit1_evening_shown_by_all_is_the_new_lineage():
    now = RNOW
    d = run(_real_world((N, C, X), now), REAL, now)
    assert set(d.append_stored) == {EV26, R27M, R27E, R28M, R28E}
    assert d.new_lineage == EV26 and d.walk["never_drawn"] == ()


@pytest.mark.parametrize("only", [N, C, X])
def test_limit1_evening_shown_by_one_backup_only_holds_and_is_told(only):
    now = RNOW
    d = run(_real_world((only,), now), REAL, now, last_added=now - 2 * DAY)
    assert d.append_stored == () and d.walk["never_drawn"] == ()
    assert d.key_decisions[EV26].code == D.SINGLE_SOURCE
    assert codes(d) == [D.NOTHING_ADDED]


def test_limit1_evening_shown_late_after_pass_is_lost_with_no_notice():
    """Measured: the ruled cost (READY limit 1). Run 1 passes the evening; run 2 sees it
    shown by every site. It is behind the anchor: counted in ignored_before_anchor only."""
    now = RNOW
    d1 = run(_real_world((), now), REAL, now)
    pub2 = dict(REAL)
    pub2.update({k: v(k) for k in d1.append_stored})
    now2 = now + 4 * H
    d2 = run(_real_world((N, C, X), now2), pub2, now2, last_added=now)
    assert EV26 not in d2.key_decisions and EV26 not in d2.append_stored
    assert d2.lists["ignored_before_anchor"] == 1
    assert d2.notices == ()


def test_limit1_pages_start_after_anchor_date_guard1_holds_until_told():
    """Measured: if U4's history pages do not cover 2026-02-26, guard 1 holds the evening
    for good; NOTHING_ADDED tells the owner after 48 h."""
    rd = dates_between("2026-02-27", "2026-03-01")
    now = RNOW
    for hours, want in ((47, []), (48, [D.NOTHING_ADDED]), (24 * 30, [D.NOTHING_ADDED])):
        last = now - hours * H
        d = run(_real_world((), now, rdates=rd), REAL, now, last_added=last)
        assert d.append_stored == ()
        assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and d.walk["stop_key"] == EV26
        assert codes(d) == want


# ---------------------------------------------------------------- skip rule (r3c)

# round 3d: a run past the 7-day skip wait of M4 and E4 (was t(E5) + 2 days)
SNOW = t(E4) + SKIP + 600


def _skip_world(now, *, extra=(), n_rows_m4=False):
    """Nobody shows M4; E4.. shown by O, N, C."""
    later = {k: v(k) for k in (E4, M5, E5) if t(k) <= now}
    nrows = dict(later)
    if n_rows_m4:
        nrows[M4] = n_rows_m4
    return [page("o", O, later, DATES, req=now), page("n", N, nrows, DATES, req=now),
            page("c", C, dict(later), DATES, req=now), *extra]


def test_skip_needs_the_wait_one_second_short_holds():
    now = t(M4) + SKIP - 1  # round 3d: the skip's own 7-day wait (was DAY - 1)
    d = run(_skip_world(now), PUB, now)
    assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and d.append_stored == ()
    now = t(M4) + SKIP  # round 3d (was DAY)
    d = run(_skip_world(now), PUB, now)
    assert d.walk["never_drawn"] == (M4,)


def test_skip_row_with_bad_value_on_read_source_blocks_the_pass():
    now = SNOW
    for bad in (1000, -1, "123", 1.0, True):
        d = run(_skip_world(now, n_rows_m4=bad), PUB, now)
        assert d.walk["never_drawn"] == ()
        assert d.walk["stop_key"] == M4 and d.append_stored == ()


def test_skip_row_on_second_page_of_same_source_blocks():
    now = SNOW
    p2 = page("n2", N, {M4: v(M4)}, ("2030-04-04",), req=now)
    d = run(_skip_world(now, extra=(p2,)), PUB, now)
    assert d.walk["never_drawn"] == ()
    assert d.key_decisions[M4].code == D.SINGLE_SOURCE


@pytest.mark.parametrize("status", [D.ST_FAILED, D.ST_NOT_FETCHED])
def test_guard2_page_covering_date_not_read_blocks_pass(status):
    now = SNOW
    p2 = page("x", X, {}, ("2030-04-04",), req=now, status=status)
    d = run(_skip_world(now, extra=(p2,)), PUB, now)
    assert d.walk["never_drawn"] == () and d.walk["stop_key"] == M4


def test_guard2_page_failed_by_row_outside_dates_does_not_cover_that_row():
    """A row dated outside its page's dates fails the page (U6), but guard 2 looks only at
    pages whose dates include the slot's date. The misfiled row is not seen. Measured: the
    slot is passed. Only O shows it, on a broken page."""
    now = SNOW
    bad = page("o2", O, {M4: v(M4)}, ("2030-04-02",), req=now)  # M4 dated outside
    d = run(_skip_world(now, extra=(bad,)), PUB, now)
    assert d.unit_outcomes["o2"] == "failed:" + D.ROW_OUTSIDE_DATES
    assert d.walk["never_drawn"] == (M4,)


def test_guard1_no_page_covers_date_holds():
    now = SNOW
    later = {k: v(k) for k in (E4, M5, E5)}
    dd = dates_between("2030-04-05", "2030-04-07")  # nobody covers 04-04
    us = [page("n", N, {k: later[k] for k in (M5, E5)}, dd, req=now),
          page("c", C, {k: later[k] for k in (M5, E5)}, dd, req=now)]
    d = run(us, PUB, now)
    assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and d.walk["stop_key"] == M4


def test_skip_on_one_source_absence_only():
    """Round 3d, ruling 2 (owner 2026-12-21 3:37 PM; was GAP G3 in ATTACK_s510a, which
    pinned a pass at 2 days). A slot is passed only when O was read for its date, or
    lottery.net plus one of lotterycorner and lotteryextreme were.
    (a) G3's world, O read and silent, N and C not listed for 04-04: at the old time it now
        waits (the 7-day skip wait, ruling 3). Past the skip wait it is passed, because O
        was read for the date, which ruling 2's words allow.
    (b) the same world with lottery.net alone read and silent for 04-04 (no O page for the
        date): it waits, past the skip wait too. One backup's silence is not enough."""
    later = {k: v(k) for k in (E4, M5, E5)}
    d0405 = dates_between("2030-04-05", "2030-04-07")

    def world(now, o=True):
        us = [page("n", N, later, DATES, req=now) if not o else
              page("n", N, {k: later[k] for k in (M5, E5)}, d0405, req=now),
              page("c", C, {k: later[k] for k in (M5, E5)}, d0405, req=now)]
        if o:
            us.append(page("o", O, later, DATES, req=now))
        return us
    old_now = t(E5) + 2 * DAY
    d = run(world(old_now), PUB, old_now)
    assert d.walk["never_drawn"] == () and d.walk["stop_key"] == M4
    assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and d.append_stored == ()
    d = run(world(SNOW), PUB, SNOW)
    assert d.walk["never_drawn"] == (M4,)
    assert set(d.append_stored) == {E4, M5, E5}
    for now in (old_now, SNOW, SNOW + 30 * DAY):
        d = run(world(now, o=False), PUB, now)
        assert d.walk["never_drawn"] == () and d.walk["stop_key"] == M4
        assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and d.append_stored == ()


def test_two_slots_passed_each_one_notice():
    now = SNOW
    later = {k: v(k) for k in (M5, E5)}
    us = [page(s, s, dict(later), DATES, req=now) for s in (O, N, C)]
    d = run(us, PUB, now)
    assert d.lists["never_drawn"] == (M4, E4)
    assert [(n.code, n.key) for n in d.notices] == [(D.SLOT_NEVER_DRAWN, M4),
                                                   (D.SLOT_NEVER_DRAWN, E4)]


def test_skip_not_asked_when_append_does_not_pass():
    """M4 unshown and passable; E4 shown, M5 held (single source): the cut leaves E4's date
    ... nothing appended past M4 -> no notice."""
    now = SNOW
    us = [page("o", O, {E4: v(E4)}, DATES, req=now), page("n", N, {M5: v(M5)}, DATES, req=now)]
    d = run(us, PUB, now)
    # E4 is accepted on O alone; the walk stops at M5 (O lacks it, N alone). Cut: E4 is an
    # evening, so the prefix is [E4] and M4 is passed: one notice.
    assert d.append_stored == (E4,)
    assert codes(d) == [D.SLOT_NEVER_DRAWN]
    us = [page("o", O, {}, DATES, req=now), page("n", N, {E4: v(E4)}, DATES, req=now)]
    d = run(us, PUB, now, last_added=now - DAY)
    assert d.append_stored == () and D.SLOT_NEVER_DRAWN not in codes(d)


# ---------------------------------------------------------------- phantoms

@pytest.mark.parametrize("src", [N, C, X])
def test_phantom_on_one_backup_holds_and_is_told(src):
    """M5 was not drawn; one backup shows a row for it. Rows are never passed: hold, then
    NOTHING_ADDED after 48 h. The real draws after it wait; none is lost."""
    first = t(M4)
    real = {k: v(k) for k in (M4, E4, E5, M6, E6)}
    for hours, appended, told in ((3 * 24, {M4, E4}, False),):
        now = first + hours * H
        us = [page(s, s, dict(real), DATES, req=now) for s in (O, N, C) if s != src]
        prow = dict(real)
        prow[M5] = 555
        us.append(page("p", src, prow, DATES, req=now))
        d = run(us, PUB, now)
        assert set(d.append_stored) == appended
        assert d.walk["stop_key"] == M5 and d.walk["never_drawn"] == ()
    pub2 = dict(PUB)
    pub2.update({k: v(k) for k in (M4, E4)})
    for hours, want in ((24, []), (47, []), (48, [D.NOTHING_ADDED]), (96, [D.NOTHING_ADDED])):
        now2 = now + hours * H
        us = [page(s, s, dict(real), DATES, req=now2) for s in (O, N, C) if s != src]
        prow = dict(real)
        prow[M5] = 555
        us.append(page("p", src, prow, DATES, req=now2))
        d = run(us, pub2, now2, last_added=now)
        assert d.append_stored == () and codes(d) == want


def test_phantom_on_official_is_stored_rule2():
    """Measured: a row O shows for a slot that was not drawn goes in on O alone (rule 2)."""
    now = t(E5) + 600
    real = {k: v(k) for k in (M4, E4, E5)}
    o = dict(real)
    o[M5] = 555
    d = run([page("o", O, o, DATES, req=now), page("n", N, real, DATES, req=now),
             page("c", C, dict(real), DATES, req=now)], PUB, now)
    assert M5 in d.append_stored


# ---------------------------------------------------------------- numbers decide nothing

def _strip(r):
    if isinstance(r, dict):
        return {k: _strip(x) for k, x in r.items()
                if k not in ("number", "number_source", "number_map")}
    if isinstance(r, list):
        return [_strip(x) for x in r]
    return r


def _random_world(rng, now, nums):
    ks = slots(M4, 8)
    us = []
    for i, src in enumerate((O, N, C, X)):
        rows = {}
        for k in ks:
            if rng.random() < 0.8 and D.scheduled_epoch(k, SCHED) < now:
                val = v(k) if rng.random() < 0.9 else v(k, 1 + i)
                num = rng.choice([None, -1, 0, 101, 102, 103, 104, 10 ** 9, "x", 1.5, True])
                lab = rng.choice([None, "midday", "evening", 3])
                if nums:
                    rows[k] = (val, num, lab)
                else:
                    rows[k] = val
        anum = rng.choice([99, 100, 101, None])
        alab = rng.choice(["midday", "evening"])
        if src in (O, X) and rng.random() < 0.5:
            rows[A] = (PUB[A], anum, alab) if nums else PUB[A]
        st = D.ST_OK if rng.random() < 0.9 else D.ST_FAILED
        us.append(page(src, src, rows, DATES, req=now, status=st))
    return us


def test_numbers_and_labels_change_no_output_except_carried_number():
    for seed in range(300):
        now = t(M4) + random.Random(seed).choice([600, 13 * H, 2 * DAY, 4 * DAY, 8 * DAY])
        a = run(_random_world(random.Random(seed), now, False), PUB, now)
        b = run(_random_world(random.Random(seed), now, True), PUB, now)
        assert _strip(a.to_report()) == _strip(b.to_report()), seed


# ---------------------------------------------------------------- no value anywhere

def test_paired_runs_shifted_values_give_identical_reports_and_text():
    for seed in range(120):
        outs = []
        for shift in (0, 337):
            SHIFT[0] = shift
            try:
                now = t(M4) + random.Random(seed).choice([600, 2 * DAY, 4 * DAY, 8 * DAY])
                d = run(_random_world(random.Random(seed), now, True), PUB, now)
                outs.append((repr(d.to_report()), repr(d.notices), repr(d.log),
                             repr(d.key_decisions)))
            finally:
                SHIFT[0] = 0
        assert outs[0] == outs[1], seed


def test_paired_limit1_and_phantom_reports_identical():
    outs = []
    for shift in (0, 411):
        SHIFT[0] = shift
        try:
            now = RNOW
            d1 = run(_real_world((), now), {k: v(k) for k in REAL}, now)
            d2 = run(_real_world((N,), now), {k: v(k) for k in REAL}, now, last_added=now - 3 * DAY)
            outs.append(repr(d1.to_report()) + repr(d2.to_report()))
        finally:
            SHIFT[0] = 0
    assert outs[0] == outs[1]


def test_notice_only_for_slots_the_cut_prefix_passes():
    """E4 passed as never drawn; M4 and M5 accepted; E5 held. The cut holds M4 and M5
    (a date ending at midday), so nothing is appended and no SLOT_NEVER_DRAWN is asked.
    Kills mutant I4_notice_after_cut_ignored (notice from the walk, before the cut)."""
    now = SNOW
    rows = {k: v(k) for k in (M4, M5)}
    us = [page(s, s, dict(rows), DATES, req=now) for s in (O, N, C)]
    us.append(page("n2", N, {E5: v(E5)}, ("2030-04-05",), req=now))  # N alone on E5: held
    d = run(us, PUB, now, last_added=now - DAY)
    assert d.walk["never_drawn"] == (E4,)
    assert d.append_stored == () and d.notices == ()
    us = [page(s, s, {**rows, E5: v(E5)}, DATES, req=now) for s in (O, N, C)]
    d = run(us, PUB, now)
    assert set(d.append_stored) == {M4, M5, E5}
    assert [(n.code, n.key) for n in d.notices] == [(D.SLOT_NEVER_DRAWN, E4)]


def test_slot_never_drawn_asked_once_across_runs():
    now = SNOW
    later = {k: v(k) for k in (E4, M5, E5)}
    us = [page(s, s, dict(later), DATES, req=now) for s in (O, N, C)]
    d1 = run(us, PUB, now)
    assert codes(d1) == [D.SLOT_NEVER_DRAWN]
    pub2 = dict(PUB)
    pub2.update({k: v(k) for k in d1.append_stored})
    for h in (4, 30, 80):
        d2 = run(us, pub2, now + h * H, last_added=now)
        assert D.SLOT_NEVER_DRAWN not in codes(d2)
