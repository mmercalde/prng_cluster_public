"""s220a: checks of other tests, and of the extra halt that round 5 removed.
Run from the repo root: python3 -m pytest -q -s -p no:cacheprovider <this file>"""
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests"), str(Path(__file__).resolve().parent)]
import attack2_s187c as A2
import attack3_replacement_s216a as R3
import attack6_s220a as A6
import test_watcher_b109_loopback as T
from attack5_s211a import again, rig
from test_watcher_b109_loopback import Rig, complete, killed_in, lines, on, resync, switch

ONE_WINNER = [m for m in T.LEDGER_MUTANTS if m[0] == "g_one_winner"]


# ------------------------------------------------ is the replacement of the attack-3 test a fair one?
@pytest.mark.parametrize("n", range(3))
@pytest.mark.parametrize("where", ["read", "start"])
def test_replacement_sees_a_ledger_with_two_winners(where, n, tmp_path, monkeypatch):
    """The hazard: two starts open two searches. With the ledger's one-winner rule removed the replacement
    should go red, or it does not test that hazard. Prints what it does."""
    _, a, b = ONE_WINNER[0]
    import utils.step1_search_ledger as L
    src = (REPO / "utils/step1_search_ledger.py").read_text()
    assert src.count(a) == 1
    ns = dict(L.__dict__)
    exec(compile(src.replace(a, b), "ledger_mutant", "exec"), ns)
    for k in ("open_search", "close_search"):
        monkeypatch.setattr(L.Step1SearchLedger, k, ns["Step1SearchLedger"].__dict__[k])
    try:
        R3.test_two_starts_on_one_unfinished_window(where, tmp_path, monkeypatch)
        res = "GREEN"
    except AssertionError as e:
        res = "RED " + str(e).splitlines()[0][:120]
    print(f"\nREPL {where} one-winner rule removed: {res}")


# ------------------------------------------------ the timing-dependent test of attack 2
@pytest.mark.parametrize("slow", [False, True], ids=["git_normal", "git_slow_to_exit"])
def test_where_the_unstable_test_gets_its_timing(slow, tmp_path, monkeypatch):
    """It stops at the FIRST time.sleep of the process, meant to be run_pipeline's. subprocess.run(git,
    timeout=30) also calls time.sleep if git has closed its output but not yet exited. Then the stop comes
    before WATCHER's last check, and WATCHER rightly opens nothing."""
    if slow:
        b = tmp_path / "bin"
        b.mkdir()
        (b / "git").write_text("#!/bin/bash\necho abc\nexec >&- 2>&-\n/bin/sleep 0.2\n")
        (b / "git").chmod(0o755)
        monkeypatch.setenv("PATH", f"{b}:{os.environ['PATH']}")
    d = tmp_path / "r"
    d.mkdir()
    r = Rig(T.WA, d, monkeypatch, own=[0, 60], policy=on())
    done = A2.at(r, monkeypatch, "sleep", A2.make_stop(r, monkeypatch, "halt_file"))
    r.run()
    acts = [x["action"] for x in r.log if "loopback" in x["action"]]
    print("\nUNSTABLE slow git" if slow else "\nUNSTABLE normal git", acts, r.ledger.search_state(r.first.search_id))
    assert done and r.steps == [1], "no child after the stop, in either case"
    if slow:
        assert acts == ["loopback_skipped_stop"] and r.ledger.search_state(r.first.search_id) == "open"
        assert not r.chain()


# ------------------------------------------------ the extra halt is gone
@pytest.mark.parametrize("stop_end", [5, 6])
@pytest.mark.parametrize("at,pieces", [(2, [(2, 5)]), (3, [(3, 6)]), (4, [(4, 4), (5, 5)]), (5, [(5, 5)]),
                                       (3, [(3, 5), (5, 5)])])
def test_no_extra_halt_after_a_finish_with_the_switch_off(at, pieces, stop_end, tmp_path, monkeypatch):
    """WATCHER killed before step `at`; finished by hand with the switch off; then two starts with it on."""
    r = rig(tmp_path, monkeypatch, [60] * 4, step5=[0] * 6)
    killed_in(r, at, stop_end, when="before")
    switch(tmp_path, "off")
    for a, b in pieces:
        r.restart().run(start=a, end=b)
    halted = r.halted
    switch(tmp_path, "on")
    resync(r, [60] * 3)
    f, g = again(r), again(r)
    print(halted, f["children"], f["halted"], lines(r).count("window_settled"))
    assert not f["halted"] and not g["halted"] and f["children"] == g["children"] == [1, 2, 3, 4, 5]
    assert not f["texts"] and lines(r).count("window_settled") == 1


def test_good_window_thrown_away_without_an_orphan(tmp_path, monkeypatch):
    """As test_window_finished_before_its_step1_published, but nothing outlives anything: with the switch
    off a person runs Steps 2 to 5 and then Step 1 alone. Step 1 keeps 60 own survivors."""
    r = rig(tmp_path, monkeypatch, [60, 60, 60], step5=[0, 0])
    r.publish(60, 100)
    killed_in(r, 1, 5, when="before")
    switch(tmp_path, "off")
    r.restart().run(start=2, end=5)
    r.restart().run(start=1, end=1)
    complete(r)
    switch(tmp_path, "on")
    f = again(r)
    print(f)
    assert not f["new"], "a good window was replaced"


# ------------------------------------------------ surviving mutants that matter: the code is right, no gate says so
def test_start_at_step4_of_an_unscored_window_is_not_read_as_too_few(tmp_path, monkeypatch):
    """Mutant 9. Step 3 never ran for this window; a hand run starts at Step 4. Later: a halt, no loop-back."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0, 0])
    T.earlier_files(r)
    killed_in(r, 2, 5, when="after", done=True)
    r.restart().run(start=4, end=5)
    f = again(r)
    assert f["halted"] and not f["new"], f


def test_the_persons_word_holds_for_one_window_only(tmp_path, monkeypatch):
    """Mutant 3. Started with the option, A loops back; C has the new search first. A must not take C's window."""
    r = rig(tmp_path, monkeypatch, [60, 60, 60], step5=[0, 0])
    idle = T.left_in_step3(r, "idle")
    resync(r, [70, 70])
    (tmp_path / "watcher_policies.json").write_text(A6.json.dumps({"step1_loopback": on(min_own_survivors=61)}))
    ps, real = [], A6.W.notify_telegram

    def notify(t):
        real(t)
        if "LOOP-BACK" in t and not ps:
            def c(ready):
                r.child = lambda cmd, step: (ready.set(), [A6.SLEEP(1) for _ in range(120)])
                r.restart().run(end=5)
            ps.append(A6.other(c))
    monkeypatch.setattr(A6.W, "notify_telegram", notify)
    try:
        f = A6.take(r)
        assert ps and f["children"] == [] and "START REFUSED" in f["texts"][-1], f
    finally:
        [T.end(p) for p in ps + [idle]]


def test_two_refused_requests_are_told_once_each(tmp_path, monkeypatch):
    """Mutant 12."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0])
    idle = T.left_in_step3(r, "idle")
    try:
        resync(r, [60])
        (tmp_path / "watcher_policies.json").write_text(A6.json.dumps(
            {"step1_loopback": on(), "test_mode": True, "auto_approve_in_test_mode": True}))
        r.restart().agent.config.pending_approval_file = str(tmp_path / "pending_approval.json")
        n = len(r.texts)
        for rid in ("r1", "r2", "r1", "r2"):
            A6.request(tmp_path, [1, 2, 3], rid)
            r.agent._poll_pending_approval()
        assert len([t for t in r.texts[n:] if "is NOT done" in t]) == 2
    finally:
        T.end(idle)


def test_complete_search_without_a_generation_is_told(tmp_path, monkeypatch):
    """Mutant 14. Steps 2 to 5 passed on older survivors, the search is complete, nothing was published."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0])
    r.publish(60, 100)
    killed_in(r, 1, 5, when="before")
    complete(r)
    switch(tmp_path, "off")
    r.restart().run(start=2, end=5)
    switch(tmp_path, "on")
    f = again(r)
    assert f["halted"] and f["texts"], f
