"""U2 round 3: one test per owner rule (2026-12-21 11:48 AM, rules 1-8), one per answer
U1-U6 (12:05 PM), and one each for Beta R1 F2 and F3 showing the new behaviour.

The case table these tests follow is in docs/drafts/u2_r3_20261221/READY_s504a.md.
Synthetic fixtures only (2030 dates, made-up ints). No file, no socket, no real draw.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_draw_source_helpers import (  # noqa: E402
    D, O, NET, CORNER, EXT, M, E, val, make, std, chain, published, settings, sched, DAY,
    unit, all_dates, PUB_KEYS, PUB_NUMS, after_skip)

NEW = chain(M(4), 4, 101)  # M4 E4 M5 E5 = 101..104; anchor E3 = 100


def codes(d):
    return {k: x.code for k, x in d.key_decisions.items()}


def notice_codes(d):
    return [(n.code, n.key) for n in d.notices]


# --- rule 1: append only; a stored draw is never checked ------------------------------------

def test_rule1_stored_draw_never_rechecked():
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    for src in (O, NET, CORNER, EXT):  # every site differs on two stored draws
        s[src][M(3)] = (val(M(3), "other"), 99 if src in (O, EXT) else None)
        s[src][E(2)] = (val(E(2), "other"), None)
    d = make(s)
    assert d.run_status == D.RUN_OK and d.primary_code is None
    assert list(d.prefix_physical) == list(NEW) and d.notices == ()
    assert M(3) not in d.key_decisions and E(2) not in d.key_decisions
    assert not set(d.append_stored) & set(published())


def test_rule1_key_before_anchor_never_added():
    pub = published([k for k in PUB_KEYS if k != M(2)])  # a hole inside the stored record
    s = std({M(4): 101, E(4): 102})
    s[NET][M(2)] = None
    s[CORNER][M(2)] = None
    s[O][M(2)] = 96
    d = make(s, pub=pub)
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == [M(4), E(4)]
    assert M(2) not in d.key_decisions and d.lists["ignored_before_anchor"] == 1


# --- rule 2: the official site rules ---------------------------------------------------------

def test_rule2_official_alone_and_backup_differs():
    d = make(std(NEW, srcs=(O,)))
    assert list(d.prefix_physical) == list(NEW) and d.notices == ()
    s = std(NEW, srcs=(O, NET, CORNER))
    s[NET][M(5)] = (val(M(5), "other"), None)
    s[CORNER][M(5)] = (val(M(5), "third"), None)
    d = make(s)
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == list(NEW)
    assert d.key_decisions[M(5)].code == D.ACCEPTED
    assert notice_codes(d) == [(D.BACKUP_DIFFERS, M(5))]  # one notice for the draw
    n = d.notices[0]
    assert n.record_required  # the difference is recorded (U4 writes the record)
    assert n.sources == {O: D.AGREES, NET: D.DIFFERS, CORNER: D.DIFFERS, EXT: D.NOT_READ}


def test_rule2_notice_whenever_the_difference_is_seen():
    # round 3b (F4): held behind a missing draw, the difference is asked for at once; the
    # run that appends it asks again for the same key (U4 keeps one notice per key); after
    # that the draw is stored and never looked at again (rule 1)
    s = std(NEW)
    s[NET][E(5)] = (val(E(5), "other"), None)
    del s[O][M(5)]  # M5 waits for O
    d = make(s)
    assert d.key_decisions[E(5)].code == D.ACCEPTED and E(5) not in d.prefix_physical
    assert notice_codes(d) == [(D.BACKUP_DIFFERS, E(5))] and d.notices[0].record_required
    s[O][M(5)] = 103
    d = make(s)
    assert notice_codes(d) == [(D.BACKUP_DIFFERS, E(5))]
    later = make({O: {E(5): 104, M(6): 105, E(6): 106}, NET: {E(5): (val(E(5), "other"), None)}},
                 pub=published(PUB_KEYS + list(NEW)))
    assert later.notices == () and list(later.prefix_physical) == [M(6), E(6)]


def test_beta_f2_backup_difference_is_kept_and_stops_nothing():
    # Beta R1 F2: a second evaluation erased an official disagreement. Round 3: there is no
    # second evaluation, and a backup that differs from O stops nothing (rule 2). Both
    # sessions, both cross-checks, with and without an earlier gap
    for k in (M(5), E(5)):
        for src in (NET, CORNER):
            for gap in (False, True):
                s = std(NEW)
                s[src][k] = (val(k, "other"), None)
                if gap:
                    del s[O][M(4)]
                    del s[NET][M(4)]
                d = make(s)
                assert d.run_status == D.RUN_OK, (k, src, gap)
                assert d.key_decisions[k].code == D.ACCEPTED
                assert d.key_decisions[k].sources[src] == D.DIFFERS
                assert D.BACKUP_DIFFERS in d.key_decisions[k].notes
                if gap:  # M4 waits; nothing is added, the difference is asked for (3b F4)
                    assert d.prefix_physical == ()
                    assert notice_codes(d) == [(D.BACKUP_DIFFERS, k)]
                else:
                    assert list(d.prefix_physical) == list(NEW)
                    assert notice_codes(d) == [(D.BACKUP_DIFFERS, k)]


# --- rule 3: O lacks the draw or is unread: wait quietly, then two backups ---------------------

def _o_lacks_m4(now=None, **kw):
    s = std(chain(M(4), 2, 101), srcs=(O, NET, CORNER, EXT))
    del s[O][M(4)]
    return make(s, now=now, **kw)


def test_rule3_quiet_wait_then_backups():
    t = sched(M(4))
    d = _o_lacks_m4(now=t + DAY - 1)
    assert d.key_decisions[M(4)].code == D.OFFICIAL_NOT_YET and d.prefix_physical == ()
    assert (D.OFFICIAL_NOT_YET, M(4), O, None) in d.log and d.notices == ()
    d = _o_lacks_m4(now=t + DAY)  # the wait setting has passed: two backups agree
    assert d.key_decisions[M(4)].code == D.ACCEPTED
    assert list(d.prefix_physical) == [M(4), E(4)] and d.notices == ()
    # one backup only after the wait: held quietly
    s = std(chain(M(4), 2, 101))
    del s[O][M(4)]
    del s[NET][M(4)]
    d = make(s, now=t + DAY)
    assert d.key_decisions[M(4)].code == D.SINGLE_SOURCE and d.notices == ()
    # the wait is the setting, not a constant
    d = _o_lacks_m4(now=t + DAY, cfg=settings(official_late_notice_seconds=2 * DAY))
    assert d.key_decisions[M(4)].code == D.OFFICIAL_NOT_YET


def test_rule3_official_unread():
    for kw in (dict(statuses={O: D.ST_FAILED}), dict(statuses={O: D.ST_NOT_FETCHED}),
               dict(completes={O: False})):
        d = make(std(NEW), **kw)
        assert d.run_status == D.RUN_OK and d.reach["o_read"] is False
        # M5 and E5 are inside the wait; M4 and E4 are past it: two backups agree
        assert codes(d) == {M(4): D.ACCEPTED, E(4): D.ACCEPTED,
                            M(5): D.OFFICIAL_NOT_YET, E(5): D.OFFICIAL_NOT_YET}
        assert d.notices == ()
        d = make(std(NEW), now=sched(E(5)) + DAY, **kw)
        assert list(d.prefix_physical) == list(NEW)  # backups: lottery.net + lotterycorner


# --- rule 4: older than O's reach: two history sites, at once ---------------------------------

def test_rule4_older_than_reach_at_once():
    s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=(EXT,))
    s[O] = {k: n for k, n in s[O].items() if k[0] == "2030-03-05"}
    # a 3-day wait: M4 and E4 are inside it, so only rule 4 can take them, and at once
    d = make(s, dates_by={O: ("2030-03-05",)}, now=sched(E(5)) + 600,
             cfg=settings(official_late_notice_seconds=3 * DAY))
    assert d.reach["o_reach_from"] == "2030-03-05"
    assert codes(d) == {k: D.ACCEPTED for k in NEW}
    assert list(d.prefix_physical) == list(NEW)
    # where O covers a draw, rule 2 applies, also if the history sites lack it
    del s[NET][E(5)]
    del s[CORNER][E(5)]
    d = make(s, dates_by={O: ("2030-03-05",)})
    assert d.key_decisions[E(5)].code == D.ACCEPTED and list(d.prefix_physical) == list(NEW)
    # older than the reach and one history site: held
    s = std(NEW, srcs=(O, NET, CORNER), anchor_by=(O,))
    s[O] = {k: n for k, n in s[O].items() if k[0] != "2030-03-04"}
    del s[NET][M(4)]
    d = make(s, dates_by={O: ("2030-03-03", "2030-03-05")})
    assert d.key_decisions[M(4)].code == D.SINGLE_SOURCE


# --- rule 5: lottery.net plus one of lotterycorner and lotteryextreme --------------------------

def _hist(**rows_m4):
    """M4 older than O's reach; each of n, c, x is 'ok', 'other' or absent."""
    s = {O: {M(5): 103, E(5): 104}, EXT: {E(3): 100, **NEW},
         NET: {k: None for k in NEW}, CORNER: {k: None for k in NEW}}
    for src, name in ((NET, "n"), (CORNER, "c"), (EXT, "x")):
        v = rows_m4.get(name)
        if v is None:
            del s[src][M(4)]
        else:
            s[src][M(4)] = (val(M(4), v), 101 if src == EXT else None)
    return make(s, dates_by={O: ("2030-03-05",)})


def test_rule5_two_sites_means_net_plus_one_u():
    want = {
        ("ok", "ok", None): D.ACCEPTED,       # N + C
        ("ok", None, "ok"): D.ACCEPTED,       # N + X
        (None, "ok", "ok"): D.SINGLE_SOURCE,  # C + X count as one site
        ("ok", None, None): D.SINGLE_SOURCE,
        (None, "ok", None): D.SINGLE_SOURCE,
        ("ok", "other", None): D.SOURCE_DISAGREE,
        ("ok", "other", "other"): D.SOURCE_DISAGREE,
        (None, "ok", "other"): D.SOURCE_DISAGREE,
    }
    for (n, c, x), code in want.items():
        d = _hist(n=n, c=c, x=x)
        assert d.key_decisions[M(4)].code == code, (n, c, x)
        assert d.notices == (), (n, c, x)  # held quietly
        assert (M(4) in d.prefix_physical) == (code == D.ACCEPTED), (n, c, x)


# --- rule 6: the checks before a draw is added --------------------------------------------------

def test_rule6_checks_before_add():
    # a row with a bad date or session fails its page: that source is unread
    s = std({M(4): 101, E(4): 102})
    for bad in (D.Sighting(NET, "2030-02-30", "midday", 5, None, "midday"),
                D.Sighting(NET, "2030-03-04", "night", 5, None, "night")):
        p2 = unit("n2", NET, {}, extra=(bad,), request_time=sched(E(4)) + 600,
                  dates=all_dates("2030-03-01", "2030-03-04"))
        d = make(s, extra_units=(p2,))
        assert d.unit_outcomes["n2"] == "failed:" + D.MALFORMED_ROW
    assert list(d.prefix_physical) == [M(4), E(4)]
    # a value that is not a plain int 0-999: that source is unread for that draw
    for v in (1000, -1, "7", 7.0, True):
        s = std({M(4): 101, E(4): 102})
        s[O][E(4)] = (v, 102)
        d = make(s, now=sched(E(4)) + DAY)
        assert (D.SOURCE_UNREAD, E(4), O, D.BAD_VALUE) in d.log, v
        assert d.key_decisions[E(4)].sources[O] == D.NOT_READ
        assert list(d.prefix_physical) == [M(4), E(4)], v  # backups after the wait
    # round 3c: the number is no check. Numbers that say E4 was skipped, or that do not
    # step by one, change nothing: a row a source shows is a draw on its date and session
    s = std({M(4): 101, M(5): 102, E(5): 103})
    s[NET][E(4)] = None
    s[CORNER][E(4)] = None
    d = make(s)
    assert list(d.prefix_physical) == [M(4), E(4), M(5), E(5)]
    s = std({M(4): 101, E(4): 103})
    d = make(s)
    assert list(d.prefix_physical) == [M(4), E(4)] and d.log == ()
    assert (d.key_decisions[E(4)].number, d.key_decisions[E(4)].number_source) == (103, O)
    # already stored: never added
    s = std({M(4): 101, E(4): 102})
    s[O][E(3)] = 100
    d = make(s)
    assert E(3) not in d.append_stored


# --- rule 7: a missing draw holds back the later ones; rule 3 clears it ---------------------------

def test_rule7_missing_draw_holds_later_then_rule3_clears():
    s = std(NEW, srcs=(O, NET, CORNER))
    del s[O][E(4)]
    d = make(s, cfg=settings(official_late_notice_seconds=2 * DAY))
    assert d.key_decisions[E(4)].code == D.OFFICIAL_NOT_YET
    assert d.key_decisions[M(5)].code == D.ACCEPTED and d.prefix_physical == ()
    assert (M(4), D.DEFERRED) in d.deferred and M(5) in d.lists["waiting_keys"]
    d = make(s)  # a later run with the 24 h wait: E4 is past it, two backups agree
    assert list(d.prefix_physical) == list(NEW)
    assert list(d.append_stored) == [E(4), M(4), E(5), M(5)]


# --- rule 8: when the owner is told --------------------------------------------------------------

def _stalled(now, **kw):
    s = std(NEW)
    del s[O][M(4)]
    del s[NET][M(4)]  # M4: one site after the wait -> nothing can be added
    return make(s, now=now, **kw)


def test_rule8_only_two_notices_and_the_stall_repeat():
    t = sched(M(4))  # the first draw after the stored record
    assert _stalled(t + 2 * DAY - 1).notices == ()
    d = _stalled(t + 2 * DAY)
    assert notice_codes(d) == [(D.NOTHING_ADDED, M(4))] and d.notices[0].period == 0
    assert _stalled(t + 3 * DAY - 1).notices[0].period == 0
    assert _stalled(t + 3 * DAY).notices[0].period == 1  # repeated every 24 h
    assert _stalled(t + 5 * DAY).notices[0].period == 3
    d = _stalled(t + 2 * DAY, cfg=settings(stall_notice_seconds=3 * DAY))
    assert d.notices == ()  # the stall time is the setting
    # anything appended: no stall notice, however old the first draw
    d = make(std(NEW), now=t + 9 * DAY)
    assert d.notices == () and d.prefix_physical
    # nothing else asks for a notice: a wait, a lone site, a dispute, a number conflict,
    # a failed page, a bad value
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    del s[O][E(5)]
    s[O][M(5)] = (7.5, 103)
    s[NET][M(6)] = None
    d = make(s, statuses={CORNER: D.ST_FAILED})
    assert d.notices == () and d.log


# --- U1: the 2026-02-26 evening -------------------------------------------------------------------

TPUB = PUB_KEYS[:-1]  # the stored record ends on 2030-03-03 midday (number 99)
TNUMS = {k: n for k, n in zip(TPUB, range(95, 100))}


def test_u1_anchor_date_evening_is_a_new_lineage():
    d = make(std({E(3): 100, M(4): 101, E(4): 102}, pub_nums=TNUMS), pub=published(TPUB))
    assert d.run_status == D.RUN_OK and d.new_lineage == E(3)
    assert list(d.prefix_physical) == [E(3), M(4), E(4)]
    assert d.to_report()["new_lineage"] == "2030-03-03 evening"
    # U4 sees it also by order: the first append key sorts before the last stored key
    assert D.stored(d.append_stored[0]) < D.stored(max(published(TPUB), key=D.stored))
    # alone, it waits for the later new draws (one version with them)
    d = make(std({E(3): 100}, pub_nums=TNUMS), pub=published(TPUB))
    assert d.prefix_physical == () and (E(3), D.DEFERRED_NEW_LINEAGE) in d.deferred
    assert d.run_status == D.RUN_OK and d.new_lineage is None
    # case 1 (no evening was drawn): a plain append, no mark (round 3d: once E3's 7-day
    # skip wait is over)
    d = make(std({M(4): 100, E(4): 101}, pub_nums=TNUMS), pub=published(TPUB),
             now=after_skip(E(3)))
    assert d.new_lineage is None and list(d.prefix_physical) == [M(4), E(4)]
    # an ordinary anchor (an evening) never marks a lineage
    assert make(std(NEW)).new_lineage is None


# --- U2 (round 3c): the calendar places; a number is only carried ------------------------------

def test_u2_number_sources():
    # round 3c: a number is only carried: O's, else lotteryextreme's, else none
    d = make(std(NEW, srcs=(O, NET, CORNER, EXT)))
    assert {d.key_decisions[k].number_source for k in NEW} == {O}
    s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=(EXT,))
    s[O] = {k: (val(k), None) for k in NEW}
    d = make(s, now=sched(E(5)) + DAY)
    assert {d.key_decisions[k].number_source for k in NEW} == {EXT}
    assert list(d.prefix_physical) == list(NEW)
    # no number anywhere: the calendar places every draw; none is carried
    s = std(NEW, anchor_by=())
    s[O] = {k: (val(k), None) for k in NEW}
    d = make(s)
    assert {d.key_decisions[k].number_source for k in NEW} == {None}
    assert list(d.prefix_physical) == list(NEW)
    # O and lotteryextreme number one draw differently: O's is carried; lotteryextreme
    # still votes; nothing is logged or stopped
    s = std(NEW, srcs=(O, NET, CORNER, EXT))
    s[EXT][M(5)] = 777
    d = make(s, now=sched(E(5)) + DAY)
    assert list(d.prefix_physical) == list(NEW)
    assert d.key_decisions[M(5)].number_source == O
    assert d.key_decisions[M(5)].sources[EXT] == D.AGREES
    assert d.log == ()
    # the anchor: no site is asked about it, whatever number it shows
    s = std(NEW, srcs=(O, NET, CORNER, EXT), anchor_by=(O, EXT))
    s[EXT][E(3)] = 55
    s[O][E(3)] = 3
    d = make(s)
    assert list(d.prefix_physical) == list(NEW) and d.walk["anchor"] == E(3)


# --- U3: a differing third site gets a log line -------------------------------------------------

def test_u3_third_site_log_line_only():
    for c, x, odd in (("ok", "other", EXT), ("other", "ok", CORNER)):
        d = _hist(n="ok", c=c, x=x)
        assert d.key_decisions[M(4)].code == D.ACCEPTED
        assert (D.THIRD_SITE_DIFFERS, M(4), odd, None) in d.log
        assert d.notices == () and M(4) in d.prefix_physical


# --- U4: lotteryextreme only past the wait and before O's reach ------------------------------------

def test_u4_extreme_read_only_past_wait_and_for_anchor():
    # round 3c: lotteryextreme is read past the wait and before O's reach. The anchor is
    # no longer asked about
    s = std(NEW, srcs=(NET, EXT), anchor_by=(EXT,))
    s[O] = {}
    t = sched(E(5))
    d = make(s, now=t + 600)
    assert d.key_decisions[E(5)].sources[EXT] == D.NOT_READ  # inside the wait
    assert d.key_decisions[E(5)].code == D.OFFICIAL_NOT_YET
    assert d.key_decisions[M(4)].sources[EXT] == D.AGREES  # past the wait
    d = make(s, now=t + DAY)
    assert d.key_decisions[E(5)].sources[EXT] == D.AGREES
    assert list(d.prefix_physical) == list(NEW)


# --- U5: older than O's reach -> rule 4 at once; inside -> rule 3 -------------------------------

def test_u5_reach_decides_the_rule():
    s = std(NEW, srcs=(O, NET, CORNER))
    s[O] = {M(5): 103, E(5): 104}
    s[EXT] = {E(3): 100}  # the anchor's number (U4)
    near = make(s, dates_by={O: ("2030-03-05",)})  # M4, E4 older than O's reach
    assert near.key_decisions[M(4)].code == D.ACCEPTED
    assert list(near.prefix_physical) == list(NEW)
    far = make(s, dates_by={O: ("2030-03-04", "2030-03-05")})  # inside O's reach
    assert far.key_decisions[E(4)].code == D.ACCEPTED  # E4 is past the 24 h wait
    s2 = dict(s)
    s2[O] = {M(4): 101, M(5): 103, E(5): 104}
    late = make(s2, dates_by={O: ("2030-03-04", "2030-03-05")}, now=sched(E(5)) + 600,
                cfg=settings(official_late_notice_seconds=3 * DAY))
    assert late.key_decisions[E(4)].code == D.OFFICIAL_NOT_YET  # inside, before the wait
    # an O page that failed still marks its dates as O's reach: O is unread there, so those
    # draws wait (rule 3) and are not taken at once (rule 4)
    o_old = unit("o_old", O, {}, status=D.ST_FAILED, dates=("2030-03-04",))
    wait3 = settings(official_late_notice_seconds=3 * DAY)
    d = make(s, dates_by={O: ("2030-03-05",)}, extra_units=(o_old,), cfg=wait3)
    assert d.reach == {"o_read": True, "o_reach_from": "2030-03-04"}
    assert d.key_decisions[M(4)].code == D.OFFICIAL_NOT_YET and d.prefix_physical == ()
    d = make(s, dates_by={O: ("2030-03-05",)}, cfg=wait3)  # control: no such page
    assert d.key_decisions[M(4)].code == D.ACCEPTED


# --- U6: a failed, short or unparseable page: that source is unread; no page stops a run ----------

def test_u6_failed_page_is_unread_and_never_stops():
    hist = all_dates("2030-03-01", "2030-03-05")
    for src in (NET, CORNER, EXT, O):
        for kw in (dict(statuses={src: D.ST_FAILED}), dict(statuses={src: D.ST_NOT_FETCHED}),
                   dict(completes={src: False})):
            d = make(std(NEW, srcs=(O, NET, CORNER, EXT)), dates=hist, **kw)
            assert d.run_status == D.RUN_OK and d.primary_code is None, (src, kw)
            assert d.key_decisions[M(4)].sources[src] == D.NOT_READ, (src, kw)
    # the bad-page rule: a row for a draw not yet held at the page's request time
    s = std(NEW)
    late = unit("n2", NET, {M(6): None}, request_time=sched(E(5)) + 600,
                dates=all_dates("2030-03-01", "2030-03-06"))
    d = make(s, extra_units=(late,))
    assert d.unit_outcomes["n2"] == "failed:" + D.FUTURE_KEY and d.run_status == D.RUN_OK


# --- Beta R1 F3: history needs lottery.net plus one U member; no fallback ------------------------

def test_beta_f3_history_needs_net_plus_one_u():
    # Beta's case: O covers 03-05 only; lotterycorner's page failed; lotteryextreme is read
    # (older than O's reach). Round 3 has no fallback and no coverage pass: each draw is
    # judged by its own rule
    def run(drop_net):
        s = {O: {M(5): 103, E(5): 104}, EXT: {E(3): 100, **NEW},
             NET: {k: None for k in NEW}, CORNER: {k: None for k in NEW}}
        if drop_net:
            del s[NET][drop_net]
        return make(s, statuses={CORNER: D.ST_FAILED}, dates_by={O: ("2030-03-05",)})
    d = run(None)
    assert list(d.prefix_physical) == list(NEW)
    assert d.key_decisions[M(4)].sources == {O: D.NOT_READ, NET: D.AGREES,
                                              CORNER: D.NOT_READ, EXT: D.AGREES}
    d = run(E(4))  # E4 older than O's reach, lotteryextreme alone: held, run OK
    assert d.run_status == D.RUN_OK and d.key_decisions[E(4)].code == D.SINGLE_SOURCE
    assert d.prefix_physical == () and (M(4), D.DEFERRED) in d.deferred
    d = run(E(5))  # O covers E5: O alone is enough (rule 2)
    assert d.key_decisions[E(5)].code == D.ACCEPTED
    assert list(d.prefix_physical) == list(NEW)
    assert PUB_NUMS[E(3)] == 100
