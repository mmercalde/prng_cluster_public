"""U2 round 3d (s515a): owner 2026-12-21 3:37 PM block, rulings 2 and 3.

Ruling 2 (G3): a slot is passed as never drawn only when the sources that could have added
it were read for its date: the official site (O), or lottery.net plus one of lotterycorner
and lotteryextreme. "Read for the date" means a page of that source covering the date was
fetched and passed the page checks in this run; lotteryextreme inside its own wait is not
read (U4). One backup site's silence is not enough. Otherwise the slot waits
(SLOT_NOT_SHOWN), and NOTHING_ADDED tells the owner at 48 h.

Ruling 3: the skip has its own wait setting, `never_drawn_wait_seconds` (owner's start
value 7 days), counted from the slot's draw time. It is separate from rule 3's 24-hour wait
before the backups are used, which is unchanged.

s509a's two guards stay as they were. Synthetic fixtures only: made-up ints, 2030 keys. No
file, no socket, no real draw.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_draw_source_helpers import (  # noqa: E402
    D, O, NET, CORNER, EXT, M, E, make, std, chain, published, sched, DAY, settings,
    unit, SKIP, after_skip)

H = 3600
GAP = "2030-03-04"                  # M4 and E4: no source shows a row for either
LATER = {M(5): 103, E(5): 104}      # shown by every source on its 2030-03-05 page


def world(cover, now, *, cfg=None, last_added_at=None, srcs=(O, NET, CORNER, EXT)):
    """One page per source. Every source shows M5 and E5 (2030-03-05). A source in
    `cover` has its page also cover 2030-03-04, with no row there (read and silent)."""
    units = []
    for src in srcs:
        dates = (GAP, "2030-03-05") if src in cover else ("2030-03-05",)
        units.append(unit("u_" + src, src, dict(LATER), request_time=now, dates=dates))
    t0 = sched(M(4)) if last_added_at is None else last_added_at
    inp = D.DecisionInput(units=tuple(units), published=published(), settings=cfg or settings(),
                          now=now, last_added_at=t0, first_run_at=t0)
    return D.decide(inp)


def waits(d):
    return (d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and d.walk["stop_key"] == M(4)
            and d.walk["never_drawn"] == () and d.append_stored == ()
            and D.SLOT_NEVER_DRAWN not in [n.code for n in d.notices])


def passed(d):
    return (d.walk["never_drawn"] == (M(4), E(4)) and list(d.prefix_physical) == [M(5), E(5)]
            and [(n.code, n.key) for n in d.notices] == [(D.SLOT_NEVER_DRAWN, M(4)),
                                                         (D.SLOT_NEVER_DRAWN, E(4))])


PAST = after_skip(E(4))             # past both slots' 7-day skip wait


# --- ruling 2 ---------------------------------------------------------------------------------

@pytest.mark.parametrize("cover", [(NET,), (CORNER,), (EXT,), (CORNER, EXT)],
                         ids=["net_alone", "corner_alone", "extreme_alone", "corner_extreme"])
def test_r2_backups_short_of_net_plus_one_u_read_for_the_date_wait(cover):
    """One backup's silence is not enough, and corner + lotteryextreme without lottery.net
    is not "two sites" (rule 5). Past the skip wait, and 30 days on, the slot waits."""
    for now in (PAST, PAST + 30 * DAY):
        d = world(cover, now)
        assert waits(d), (cover, now)
        assert d.walk["anchor"] == E(3)


def test_r2_official_alone_read_and_silent_others_not_listed():
    """G3's world: O read and silent for 2030-03-04, lottery.net, corner and lotteryextreme
    not listed for it. Inside the skip wait it waits (ruling 3). Past it, O was read for the
    date, which ruling 2's words accept: passed. (The brief's wording for this case asks
    for a wait; READY "For the owner" item 1.)"""
    assert waits(world((O,), sched(M(4)) + 2 * DAY))
    assert waits(world((O,), sched(M(4)) + SKIP - 1))
    assert passed(world((O,), PAST))


@pytest.mark.parametrize("cover", [(NET, CORNER), (NET, EXT), (NET, CORNER, EXT),
                                   (O, NET), (O, NET, CORNER, EXT)],
                         ids=["net_corner", "net_extreme", "net_corner_extreme", "o_net", "all"])
def test_r2_official_or_net_plus_one_u_read_and_silent_may_pass(cover):
    """O not read for the date (no O page covers it), lottery.net plus one U member read and
    silent: passed past the skip wait. Also with O."""
    assert waits(world(cover, sched(M(4)) + SKIP - 1))
    assert passed(world(cover, PAST))


def test_r2_net_plus_extreme_inside_extreme_s_wait_waits():
    """lotteryextreme inside its own wait is not read (U4). Here rule 3's wait is 8 days and
    the skip wait 7, and no O page is listed (so no date is older than O's reach): between
    the two waits, lottery.net + lotteryextreme is not enough. Once lotteryextreme's wait
    is over, M4 and E4 are passed (M5 then waits under rule 3, as O lists nothing)."""
    cfg = settings(official_late_notice_seconds=8 * DAY)
    nx = (NET, CORNER, EXT)
    d = world((NET, EXT), PAST, cfg=cfg, srcs=nx)
    assert waits(d)
    d = world((NET, EXT), sched(M(4)) + 8 * DAY - 1, cfg=cfg, srcs=nx)
    assert waits(d)
    d = world((NET, EXT), sched(E(4)) + 8 * DAY, cfg=cfg, srcs=nx)
    assert d.walk["never_drawn"] == (M(4), E(4))
    assert d.walk["stop_key"] == M(5) and d.walk["stop_reason"] == D.NOT_ACCEPTED
    assert d.key_decisions[M(5)].code == D.OFFICIAL_NOT_YET
    # with lotteryextreme past its wait from the start (the 24 h start value), it counts
    d = world((NET, EXT), PAST, srcs=nx)
    assert d.walk["never_drawn"] == (M(4), E(4)) and list(d.prefix_physical) == [M(5), E(5)]


def test_r2_held_slot_tells_the_owner_at_48h():
    """While ruling 2 holds a slot, NOTHING_ADDED is asked once the stall clock passes 48 h,
    and every 24 h after, as before."""
    last = PAST - 47 * H
    assert [n.code for n in world((NET,), PAST, last_added_at=last).notices] == []
    for h, period in ((48, 0), (72, 1), (24 * 30, 28)):
        d = world((NET,), PAST, last_added_at=PAST - h * H)
        assert waits(d)
        assert [(n.code, n.key, n.period) for n in d.notices] == [(D.NOTHING_ADDED, M(4), period)]


def test_r2_a_failed_page_does_not_count_as_read():
    """lottery.net covers 2030-03-04 and is read; corner's page for that date failed, so
    corner is not read for it ("read for the date" is guard 2's meaning). Waits. (Guard 2
    also holds this slot; the ruling 2 tests above isolate ruling 2.)"""
    units = [unit("u_" + src, src, dict(LATER), request_time=PAST,
                  dates=(GAP, "2030-03-05") if src == NET else ("2030-03-05",))
             for src in (O, NET, CORNER, EXT)]
    units.append(unit("u_c_gap", CORNER, {}, request_time=PAST, dates=(GAP,),
                      status=D.ST_FAILED, failure_code=D.SOURCE_FETCH_FAILED))
    t0 = sched(M(4))
    d = D.decide(D.DecisionInput(units=tuple(units), published=published(),
                                 settings=settings(), now=PAST, last_added_at=t0,
                                 first_run_at=t0))
    assert waits(d)


# --- ruling 3 ---------------------------------------------------------------------------------

def test_r3_one_second_before_seven_days_waits_at_seven_days_passes():
    allc = (O, NET, CORNER, EXT)
    d = world(allc, sched(M(4)) + SKIP - 1)
    assert waits(d)
    d = world(allc, sched(M(4)) + SKIP)            # M4's skip wait is over, E4's is not
    assert d.walk["never_drawn"] == (M(4),) and d.walk["stop_key"] == E(4)
    assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and d.append_stored == ()
    d = world(allc, sched(E(4)) + SKIP - 1)
    assert d.walk["stop_key"] == E(4) and d.append_stored == ()
    d = world(allc, sched(E(4)) + SKIP)
    assert passed(d)
    # 24 h, the old skip time, and 6 days: it waits
    for wait in (DAY, 2 * DAY, 6 * DAY):
        assert waits(world(allc, sched(E(4)) + wait))


@pytest.mark.parametrize("skip", [3 * DAY, 10 * DAY, 2 * H])
def test_r3_a_changed_setting_is_honoured(skip):
    allc = (O, NET, CORNER, EXT)
    cfg = settings(never_drawn_wait_seconds=skip)
    t = sched(E(4)) + max(skip, 10 * H)    # M5 and E5 are shown by then (E5 is E4 + 24 h)
    if skip < 10 * H:
        t = sched(E(5)) + H
        d = world(allc, t, cfg=cfg)
        assert passed(d)
        return
    d = world(allc, sched(E(4)) + skip - 1, cfg=cfg)
    assert d.walk["stop_key"] == E(4) and d.append_stored == ()
    d = world(allc, t, cfg=cfg)
    assert passed(d)
    # the same run clock with the start value gives a wait when the setting is longer
    if skip > SKIP:
        assert passed(world(allc, PAST))
        assert waits(world(allc, PAST, cfg=cfg))


def test_r3_backup_wait_unchanged_at_24h_whatever_the_skip_setting():
    """Rule 3: O lacks M5, lottery.net and corner show it. Inside 24 h: OFFICIAL_NOT_YET.
    At 24 h: taken from the backups with the BACKUPS_AFTER_WAIT line. The skip setting
    does not move this."""
    s = std(chain(M(4), 4, 101))
    del s[O][M(5)]
    for skip in (H, 3 * DAY, SKIP, 30 * DAY):
        cfg = settings(never_drawn_wait_seconds=skip)
        d = make(s, req=sched(E(5)) + 600, now=sched(M(5)) + DAY - 1, cfg=cfg)
        assert d.key_decisions[M(5)].code == D.OFFICIAL_NOT_YET, skip
        d = make(s, req=sched(E(5)) + 600, now=sched(M(5)) + DAY, cfg=cfg)
        assert d.key_decisions[M(5)].code == D.ACCEPTED, skip
        assert list(d.prefix_physical) == list(chain(M(4), 4, 101)), skip
        assert (D.BACKUPS_AFTER_WAIT, M(5), None, None) in d.log, skip


def test_r3_lotteryextreme_still_read_from_rule_3_s_24h():
    """U4 is unchanged: lotteryextreme is read past rule 3's 24 h wait, not the skip wait.
    O lacks M5; lottery.net and lotteryextreme show it: taken at 24 h."""
    s = std(chain(M(4), 4, 101), srcs=(O, NET, CORNER, EXT))
    del s[O][M(5)]
    del s[CORNER][M(5)]
    d = make(s, req=sched(E(5)) + 600, now=sched(M(5)) + DAY)
    assert d.key_decisions[M(5)].code == D.ACCEPTED
    d = make(s, req=sched(E(5)) + 600, now=sched(M(5)) + DAY - 1)
    assert d.key_decisions[M(5)].code == D.OFFICIAL_NOT_YET


@pytest.mark.parametrize("bad", [None, 0, -1, True, False, 1.5, "604800", 7 * DAY + 0.0])
def test_r3_setting_validated_like_the_other_waits(bad):
    """Declared on Settings with no code default; refused with <NAME>_MISSING, the same as
    the other seconds settings; the refusal reason is echoed in the report."""
    assert "NEVER_DRAWN_WAIT_SECONDS_MISSING" in D.settings_problems(
        settings(never_drawn_wait_seconds=bad))
    d = make(std(chain(M(4), 2, 101)), cfg=settings(never_drawn_wait_seconds=bad))
    assert d.run_status == D.RUN_STOPPED and d.primary_code == D.PLAN_REFUSED
    assert d.refusal_reasons == ("NEVER_DRAWN_WAIT_SECONDS_MISSING",)
    rep = d.to_report()
    assert rep["refusal_reasons"] == ["NEVER_DRAWN_WAIT_SECONDS_MISSING"]
    json.dumps(rep)


def test_r3_setting_required_no_code_default():
    assert "never_drawn_wait_seconds" in D._SECONDS_SETTINGS
    assert D.settings_problems(settings()) == []
    with pytest.raises(TypeError):
        D.Settings(schedule={}, official_late_notice_seconds=1,
                   official_late_repeat_seconds=1, stall_notice_seconds=1)
