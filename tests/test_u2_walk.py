"""U2 walk gates (REV9 4.1-4.5 as kept by the owner's rule 7; round 3c: the calendar
places every draw, numbers are only carried): order, anchor, walk, whole-date cut,
single-session dates, the transition cases, slots never drawn, keys before the anchor.
Synthetic fixtures only."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u2_draw_source_helpers import (  # noqa: E402
    D, O, NET, CORNER, EXT, M, E, val, make, std, chain, published, PUB_KEYS, after_skip)
from u2_draw_source_helpers import SCHED as D_SCHED  # noqa: E402


def test_g_physical_order_walk():
    new = {M(4): 10, E(4): 11, M(5): 12, E(5): 13}
    d = make(std(new, pub_nums={E(3): 9}))
    assert d.run_status == D.RUN_OK
    assert list(d.prefix_physical) == [M(4), E(4), M(5), E(5)]
    assert list(d.append_stored) == [E(4), M(4), E(5), M(5)]
    assert [new[k] for k in d.append_stored] == [11, 10, 13, 12]


def test_order_helpers_match_pool_contract():
    import pool_contract as pc
    keys = [M(4), E(4), M(5), E(3)]
    assert sorted(keys, key=D.phys) == sorted(keys, key=pc.time_order_key)
    for k in keys:
        assert D.next_slot(k) == pc.next_draw_key(k)


def test_g_anchor_physical():
    # last stored row is 2030-03-03 midday; the anchor is the physically latest, the evening
    d = make(std(chain(M(4), 2, 101)))
    assert max(published(), key=D.stored) == M(3)
    assert d.walk["anchor"] == E(3)
    assert list(d.prefix_physical) == [M(4), E(4)]


def test_g_absent_everywhere():
    # round 3c: E(4) is shown by no source. Inside its wait the walk waits at it
    new = {M(4): 101, M(5): 103}
    d = make(std(new))
    assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and d.walk["stop_key"] == E(4)
    assert d.prefix_physical == ()
    assert (M(4), D.DEFERRED) in d.deferred
    assert not any(n.code == D.SLOT_NEVER_DRAWN for n in d.notices)
    # past its skip wait (round 3d: 7 days), with later slots shown: passed as never
    # drawn, with a notice
    d1 = make(std({M(4): 101, M(5): 103, E(5): 104}), now=after_skip(E(4)))
    assert list(d1.prefix_physical) == [M(4), M(5), E(5)]
    assert d1.walk["never_drawn"] == (E(4),) and d1.lists["never_drawn"] == (E(4),)
    assert [(n.code, n.key, n.sources) for n in d1.notices] == [(D.SLOT_NEVER_DRAWN, E(4), {})]
    assert (D.SLOT_NEVER_DRAWN, E(4), None, None) in d1.log
    # if the evening appears before then, it is an append, not an insertion
    d2 = make(std({M(4): 101, E(4): 102, M(5): 103, E(5): 104}))
    assert d2.run_status == D.RUN_OK and d2.new_lineage is None
    assert list(d2.prefix_physical) == [M(4), E(4), M(5), E(5)]


def test_g_same_date_quarantine():
    for held in (M(4), E(4)):
        specs = std(chain(M(4), 4, 101))
        # round 3: O alone would accept it (rule 2). O and lottery.net lack it, it is past
        # the wait, one history site is left -> SINGLE_SOURCE
        del specs[NET][held]
        del specs[O][held]
        d = make(specs)
        assert d.key_decisions[held].code == D.SINGLE_SOURCE
        assert all(k[0] != "2030-03-04" for k in d.prefix_physical)
        assert d.prefix_physical == ()


def test_g_number_unavailable():
    # round 3c: no source gives the anchor a number; nothing asks for one. The walk goes by
    # the calendar and a draw's number is only carried
    specs = std(chain(M(4), 2, 101), anchor_by=())
    d = make(specs)
    assert "anchor_number" not in d.walk and "anchor_why" not in d.walk
    assert list(d.prefix_physical) == [M(4), E(4)]
    assert (d.key_decisions[M(4)].number, d.key_decisions[M(4)].number_source) == (101, O)


def _below_o(x_shift=None, o_dates=(5, 6)):
    """Anchor below O's reach. lotteryextreme numbers 03-03 evening .. 03-06; O covers the
    dates in o_dates (its page covers exactly those dates). Corner and net give values for
    every new key."""
    new = chain(M(4), 6, 101)  # M4..E6 = 101..106
    xs = {E(3): 100, **new}
    if x_shift:
        xs.update(x_shift)
    specs = {
        O: {k: n for k, n in new.items() if int(k[0][-2:]) in o_dates},
        EXT: xs,
        CORNER: {k: None for k in new},
        NET: {k: None for k in new},
    }
    o_dates_t = tuple(f"2030-03-{x:02d}" for x in o_dates) or ("2030-03-06",)
    return make(specs, dates_by={O: o_dates_t})


def test_g_o_x_overlap():
    # round 3c: numbers are only carried. lotteryextreme's number is carried where O gives
    # none; a difference between them changes nothing and is not even a log line
    good = _below_o()
    assert list(good.prefix_physical) == list(chain(M(4), 6, 101))
    assert good.key_decisions[M(4)].number_source == EXT
    assert good.key_decisions[M(5)].number_source == O
    none = _below_o(o_dates=())
    assert list(none.prefix_physical) == list(chain(M(4), 4, 101))
    assert none.key_decisions[M(6)].code == D.OFFICIAL_NOT_YET
    bad = _below_o({E(5): 999})
    assert "number_disagreements" not in bad.lists
    assert not any(line[0] == D.SOURCE_UNREAD for line in bad.log)
    assert list(bad.prefix_physical) == list(chain(M(4), 6, 101))
    assert bad.key_decisions[E(5)].number == 104


def test_g_terminal_sessions():
    # walk ends on a midday -> that date is dropped
    d = make(std(chain(M(4), 3, 101)))
    assert list(d.prefix_physical) == [M(4), E(4)] and (M(5), D.DEFERRED) in d.deferred
    # ends on an evening -> kept
    d = make(std(chain(M(4), 2, 101)))
    assert list(d.prefix_physical) == [M(4), E(4)]
    # round 3c: E4 shown by no source. Inside its wait: the walk waits at E4, M4 is cut
    d = make(std({M(4): 101, M(5): 102}))
    assert d.prefix_physical == () and (M(4), D.DEFERRED) in d.deferred
    assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN
    # past E4's skip wait (round 3d: 7 days, was 24 h): E4 never drawn; M4 is a
    # midday-only date held as the tail
    d = make(std({M(4): 101, M(5): 102}), now=after_skip(E(4)))
    assert d.prefix_physical == ()
    assert (M(4), D.DEFERRED_MIDDAY_TAIL) in d.deferred and (M(5), D.DEFERRED) in d.deferred
    d = make(std({M(4): 101, M(5): 102, E(5): 103}), now=after_skip(E(4)))
    assert list(d.prefix_physical) == [M(4), M(5), E(5)]
    # a reported but unaccepted later draw proves nothing (O lacks M5: it waits, rule 3)
    specs = std({M(4): 101, M(5): 102, E(5): 103})
    del specs[O][M(5)]
    d = make(specs)
    assert d.prefix_physical == () and (M(4), D.DEFERRED) in d.deferred
    # an unobserved tail: nothing said, nothing published past it
    d = make(std({}))
    assert d.walk["stop_reason"] == D.END_OF_EVIDENCE and d.prefix_physical == ()
    # round 3c: O's numbers say E4 was never drawn, but two backups show it. Numbers decide
    # nothing: E4 is a draw O lacks, taken from the backups past its wait (rule 3)
    specs = std({M(4): 101, M(5): 102, E(5): 103})
    specs[NET][E(4)] = None
    specs[CORNER][E(4)] = None
    d = make(specs)
    assert d.key_decisions[E(4)].code == D.ACCEPTED
    assert list(d.prefix_physical) == [M(4), E(4), M(5), E(5)]
    assert (D.BACKUPS_AFTER_WAIT, E(4), None, None) in d.log
    # evening-only date; M4 past its skip wait, M5 shown by nobody, inside its skip wait
    # (round 3d): the walk waits at M5
    d = make(std({E(4): 101, E(5): 103}), now=after_skip(M(4)))
    assert list(d.prefix_physical) == [E(4)]
    assert d.walk["never_drawn"] == (M(4),) and d.walk["stop_key"] == M(5)
    # a whole date with neither session, past its skip wait: passed, go on
    d = make(std({M(5): 101, E(5): 102}), now=after_skip(E(4)))
    assert list(d.prefix_physical) == [M(5), E(5)]
    assert d.lists["never_drawn"] == (M(4), E(4))


def test_g_single_session_proved():
    # round 3d: past the 7-day skip wait of M4 and E5
    d = make(std({E(4): 101, M(5): 102, M(6): 103, E(6): 104}), now=after_skip(E(5)))
    assert list(d.prefix_physical) == [E(4), M(5), M(6), E(6)]
    assert list(d.append_stored) == [E(4), M(5), E(6), M(6)]


def test_g_single_session_held():
    # round 3c: E5 shown by no source, inside its wait: the draws after it are held
    # (round 3d: M4 past its 7-day skip wait, E5 inside it)
    d = make(std({E(4): 101, M(5): 103, M(6): 104}), now=after_skip(M(4)))
    assert list(d.prefix_physical) == [E(4)]
    assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and d.walk["stop_key"] == E(5)
    # numbers that do not step by one change nothing
    d = make(std({E(4): 102, M(5): 103, M(6): 104, E(6): 105}), now=after_skip(E(5)))
    assert list(d.prefix_physical) == [E(4), M(5), M(6), E(6)]
    assert d.lists["never_drawn"] == (M(4), E(5))


# --- the transition: anchor is a midday whose evening is not released (REV9 4.5) -------

TPUB = PUB_KEYS[:-1]  # 2030-03-03 midday is the anchor (number 99); its evening unreleased
TNUMS = {k: n for k, n in zip(TPUB, range(95, 100))}


def _t(new, *, extra=None, **kw):
    specs = std(new, pub_nums=TNUMS)
    for src, sp in (extra or {}).items():
        specs.setdefault(src, {}).update(sp)
    return make(specs, pub=published(TPUB), **kw)


def test_g_transition_case1_append():
    # round 3d: E3 (shown by nobody) is passed once its 7-day skip wait is over
    d = _t({M(4): 100, E(4): 101}, now=after_skip(E(3)))
    assert d.run_status == D.RUN_OK and list(d.prefix_physical) == [M(4), E(4)]


def test_g_transition_case2_insertion():
    # round 3 (U1): n+1 is the anchor date's evening. No halt: it goes in with the later
    # new draws and the version is marked a new lineage
    d = _t({E(3): 100, M(4): 101, E(4): 102})
    assert d.run_status == D.RUN_OK and d.new_lineage == E(3)
    assert list(d.prefix_physical) == [E(3), M(4), E(4)]
    assert list(d.append_stored) == [E(3), E(4), M(4)]


def test_g_transition_case3_nothing():
    # round 3c (item 5): the anchor date's evening is shown by no source. Inside its wait,
    # nothing is added
    d = _t({M(4): 101}, now=D.scheduled_epoch(M(4), D_SCHED) + 600)
    assert d.run_status == D.RUN_OK and d.prefix_physical == ()
    assert d.walk["stop_reason"] == D.SLOT_NOT_SHOWN and d.walk["stop_key"] == E(3)
    # past its skip wait (round 3d: 7 days) with later draws shown: never drawn, the later
    # draws go in, no lineage
    d = _t({M(4): 101, E(4): 102}, now=after_skip(E(3)))
    assert list(d.prefix_physical) == [M(4), E(4)] and d.new_lineage is None
    assert [(n.code, n.key) for n in d.notices] == [(D.SLOT_NEVER_DRAWN, E(3))]


def test_g_transition_case4_five_forms():
    # n+1 is reported but not accepted. Round 3c: numbers decide nothing, so only the
    # form where O lacks M4 still holds; the others append
    s = std({M(4): 100, E(4): 101}, pub_nums=TNUMS)
    del s[NET][M(4)]
    del s[O][M(4)]  # O lacks it inside its reach, before the wait: OFFICIAL_NOT_YET
    d = make(s, pub=published(TPUB), now=D.scheduled_epoch(E(4), D_SCHED) + 600)
    assert d.prefix_physical == () and d.run_status == D.RUN_OK
    forms = {}
    s = std({M(4): 100, E(4): 101}, pub_nums=TNUMS)
    s[O][M(4)] = None  # O has no number
    forms["no_number"] = s
    s = std({M(4): 100, E(4): 100}, pub_nums=TNUMS)
    forms["doubled"] = s
    for name, specs in forms.items():  # round 3d: past E3's 7-day skip wait
        d = make(specs, pub=published(TPUB), now=after_skip(E(3)))
        assert list(d.prefix_physical) == [M(4), E(4)], name
    s = std({M(4): 100, E(4): 101}, pub_nums=TNUMS, srcs=(O, NET, CORNER, EXT))
    s[EXT][E(4)] = 100
    s[EXT][TPUB[-1]] = 99
    d = make(s, pub=published(TPUB), now=after_skip(E(3)))  # round 3d (was E4 + 2 days)
    assert list(d.prefix_physical) == [M(4), E(4)] and d.run_status == D.RUN_OK
    assert not any(line[0] == D.SOURCE_UNREAD for line in d.log)
    s = std({M(4): 100, E(4): 101}, pub_nums=TNUMS)
    s[NET][M(4)] = (val(M(4), "other"), None)
    d = make(s, pub=published(TPUB), now=after_skip(E(3)))
    assert list(d.prefix_physical) == [M(4), E(4)]
    # E3 (no row anywhere) is past its skip wait here, so it is passed with its own notice
    assert [(n.code, n.key) for n in d.notices] == [(D.BACKUP_DIFFERS, M(4)),
                                                     (D.SLOT_NEVER_DRAWN, E(3))]


def test_g_transition_evening_halts_with_conflicting_number():
    # round 3c: lotteryextreme alone shows the anchor date's evening (number 555). A source
    # shows a row, so the slot is never passed: it needs two agreeing backups (rule 3) and
    # holds the draws after it. The owner hears of it through NOTHING_ADDED (rule 8b)
    d = _t({M(4): 100, E(4): 101}, extra={EXT: {E(3): 555}})
    assert d.run_status == D.RUN_OK and d.prefix_physical == ()
    assert d.key_decisions[E(3)].code == D.SINGLE_SOURCE
    assert d.walk["stop_reason"] == D.NOT_ACCEPTED and d.walk["stop_key"] == E(3)


def test_g_pre_lineage():
    specs = std(chain(M(4), 2, 101))
    specs[NET][("2030-02-27", "evening")] = None
    d = make(specs)
    assert d.run_status == D.RUN_OK
    assert d.lists["ignored_before_anchor"] == 1
    assert ("2030-02-27", "evening") not in d.append_stored
    assert list(d.prefix_physical) == [M(4), E(4)]


def test_anchor_unlabelled_one_row_boundary():
    # round 3c: no site is asked about the anchor. O showing it without a session label,
    # or with the wrong one, changes nothing
    specs = std({M(4): 100, E(4): 101}, pub_nums=TNUMS)
    specs[O][M(3)] = (val(M(3)), 99, None)
    specs[NET][M(3)] = (val(M(3)), None, None)
    d = make(specs, pub=published(TPUB), now=after_skip(E(3)))  # round 3d: E3 passed
    assert list(d.prefix_physical) == [M(4), E(4)]
    specs[O][M(3)] = (val(M(3)), 99, "evening")
    d = make(specs, pub=published(TPUB), now=after_skip(E(3)))  # round 3d: E3 passed
    assert list(d.prefix_physical) == [M(4), E(4)]
