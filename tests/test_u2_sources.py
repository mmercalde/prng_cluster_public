"""U2 source gates (owner rules 2-5 of 2026-12-21, U3-U5): O alone, the wait for O, the
history quorum (lottery.net plus one U member), the U split. Synthetic fixtures only.

Round 3 removed this file's tests of the join date and switch key S, owner entries,
OFFICIAL_DISAGREE, OFFICIAL_OVERDUE, CROSS_CHECK_OVERDUE, PAGE_FAILED and the fallback
plan (READY_s504a.md lists them by name)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_draw_source_helpers import (  # noqa: E402
    D, O, NET, CORNER, EXT, M, E, val, make, std, chain, settings, sched, DAY, SKIP)


def code(d, k):
    return d.key_decisions[k].code


# --- G-TWO-SOURCE-ACCEPT ---------------------------------------------------------------

def test_g_two_source_accept_current():
    new = chain(M(4), 2, 101)
    s = std(new)
    s[CORNER] = {}
    d = make(s)
    assert code(d, M(4)) == D.ACCEPTED and list(d.prefix_physical) == [M(4), E(4)]
    s = std(new)
    s[NET] = {}
    d = make(s)
    assert code(d, M(4)) == D.ACCEPTED and list(d.prefix_physical) == [M(4), E(4)]
    # round 3 (rule 2): O alone is enough
    s = std(new)
    s[NET], s[CORNER] = {}, {}
    d = make(s)
    assert code(d, M(4)) == D.ACCEPTED and list(d.prefix_physical) == [M(4), E(4)]
    assert d.notices == ()


def _catchup_codes(c=None, n=None, x=None):
    """One key M4 older than O's reach; O's page covers 03-05 only (rule 4)."""
    base = chain(M(4), 4, 101)
    specs = {O: {M(5): 103, E(5): 104}, EXT: {E(3): 100, **base},
             CORNER: {k: None for k in base}, NET: {k: None for k in base}}
    for src, v in ((CORNER, c), (NET, n), (EXT, x)):
        if v == "absent":
            del specs[src][M(4)]
        elif v is not None:
            specs[src][M(4)] = (val(M(4), v), base[M(4)] if src == EXT else None)
    return make(specs, dates_by={O: ("2030-03-05",)})


def test_g_two_source_accept_catchup():
    d = _catchup_codes()
    assert code(d, M(4)) == D.ACCEPTED
    assert list(d.prefix_physical) == list(chain(M(4), 4, 101))
    d = _catchup_codes(c="absent")
    assert code(d, M(4)) == D.ACCEPTED
    assert d.key_decisions[M(4)].sources[EXT] == D.AGREES
    d = _catchup_codes(n="other")
    assert code(d, M(4)) == D.SOURCE_DISAGREE
    d = _catchup_codes(n="absent")
    assert code(d, M(4)) == D.SINGLE_SOURCE


# --- G-CATCHUP-TWO-SITES -----------------------------------------------------------------

def test_g_catchup_two_sites():
    d = _catchup_codes(c="absent", x="absent")  # lottery.net alone
    assert code(d, M(4)) == D.SINGLE_SOURCE and d.prefix_physical == ()
    d = _catchup_codes(n="absent", x="absent")  # lotterycorner alone
    assert code(d, M(4)) == D.SINGLE_SOURCE and d.prefix_physical == ()
    d = _catchup_codes(n="absent")  # lotterycorner + lotteryextreme: one site (rule 5)
    assert code(d, M(4)) == D.SINGLE_SOURCE and d.prefix_physical == ()
    # round 3 (U3): extreme differs, corner and net agree -> accepted, a log line only
    d = _catchup_codes(x="other")
    assert code(d, M(4)) == D.ACCEPTED
    assert (D.THIRD_SITE_DIFFERS, M(4), EXT, None) in d.log
    assert list(d.prefix_physical) == list(chain(M(4), 4, 101)) and d.notices == ()


# --- G-O-REQUIRED (rule 3: inside O's reach, O is waited for) -----------------------------

def test_g_o_required():
    s = std(chain(M(4), 2, 101))
    del s[O][M(4)]
    d = make(s)
    assert code(d, M(4)) == D.OFFICIAL_NOT_YET and d.prefix_physical == ()
    assert M(4) in d.sighted_keys
    s = std(chain(M(4), 2, 101), srcs=(O, NET, CORNER, EXT))
    del s[O][M(4)]
    d = make(s)
    assert code(d, M(4)) == D.OFFICIAL_NOT_YET and d.prefix_physical == ()
    assert d.key_decisions[M(4)].sources[EXT] == D.NOT_READ  # U4: not before the wait


def test_g_o_required_page_fails():
    # round 3 (U6): O's page failed -> O is unread; no reach is known, so every draw waits
    # under rule 3. The run is OK; nothing stops
    d = make(std(chain(M(4), 2, 101)), statuses={O: D.ST_FAILED})
    assert d.run_status == D.RUN_OK and d.primary_code is None
    assert d.reach == {"o_read": False, "o_reach_from": "2030-03-01"}
    assert {code(d, k) for k in (M(4), E(4))} == {D.OFFICIAL_NOT_YET}
    assert d.prefix_physical == ()


# --- G-O-LATE-WAITS ------------------------------------------------------------------------

def _late(now=None, **kw):
    s = std({M(4): 101, E(4): 102})
    del s[O][M(4)]
    return make(s, now=now, **kw)


def test_g_o_late_waits():
    d = _late()
    assert code(d, M(4)) == D.OFFICIAL_NOT_YET
    assert code(d, E(4)) == D.ACCEPTED and d.prefix_physical == ()
    assert (D.OFFICIAL_NOT_YET, M(4), O, None) in d.log
    t = sched(M(4))
    # round 3: a quiet wait; no notice at any time
    assert _late(now=t + DAY - 1).notices == ()
    assert code(_late(now=t + DAY - 1), M(4)) == D.OFFICIAL_NOT_YET
    d = _late(now=t + DAY)
    assert code(d, M(4)) == D.ACCEPTED and list(d.prefix_physical) == [M(4), E(4)]
    assert d.notices == ()


def test_g_o_late_settings_required():
    for kw in (dict(official_late_notice_seconds=None),
               dict(official_late_repeat_seconds=None),
               dict(stall_notice_seconds=None)):
        d = _late(cfg=settings(**kw))
        assert d.run_status == D.RUN_STOPPED and d.primary_code == D.PLAN_REFUSED


def test_g_unshown_slot_waits_then_is_passed():
    # round 3c (replaces "proved absent by numbers"): M4 is shown by no source. Inside its
    # wait the walk waits at it; past the wait, with E4 shown, M4 was never drawn
    s = std({E(4): 101})
    d = make(s)
    assert d.prefix_physical == () and d.walk["stop_key"] == M(4)
    d = make(s, now=sched(M(4)) + SKIP - 1)  # round 3d: the skip's own 7-day wait
    assert d.prefix_physical == () and d.walk["stop_key"] == M(4)
    d = make(s, now=sched(M(4)) + SKIP)  # round 3d: was sched(M4) + DAY
    assert list(d.prefix_physical) == [E(4)]
    assert [(n.code, n.key) for n in d.notices] == [(D.SLOT_NEVER_DRAWN, M(4))]
