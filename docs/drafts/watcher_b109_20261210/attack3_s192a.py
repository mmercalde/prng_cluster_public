"""s192a third attack on B109 (round 2, s189a). Each test states the REQUIRED behaviour; red = BREAK,
except names starting test_fact_, which pin what happens today. No real /tmp/agent_halt is touched.
Run from the repo root: python3 -m pytest -q -p no:cacheprovider <this file>"""
import json
import multiprocessing as mpx
import os
import signal
import sqlite3
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests"), str(Path(__file__).resolve().parent)]
import test_watcher_b109_loopback as T
from test_watcher_b109_loopback import Rig, on, WA, PARAMS, RANGE, EXIT, Die
from agents.safety.kill_switch import KillSwitch
from utils import step1_search_ledger as L
import attack2_s187c as A2

LED = L.Step1SearchLedger
CTX = mpx.get_context("fork")
LOG = "watcher_decisions.jsonl"
REAL_CONNECT = LED._connect
SLEEP = time.sleep          # Rig stubs time.sleep for the whole process


@pytest.fixture(autouse=True)
def restore():
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    yield
    for s, h in old.items():
        signal.signal(s, h)
    LED._connect = REAL_CONNECT


# ------------------------------------------------ Fix A: hit every statement of the transaction
class Conn(sqlite3.Connection):
    """Calls `hook(n, sql, when)` before and after statement n of the open_search transaction."""
    hook, armed, n = None, False, 0

    def execute(self, sql, *a):
        if Conn.hook and Conn.armed and sql == "BEGIN IMMEDIATE":
            self.mine, Conn.n = True, 0
        if not getattr(self, "mine", False):
            return super().execute(sql, *a)
        Conn.n += 1
        k = Conn.n
        Conn.hook(k, sql, "before")
        out = super().execute(sql, *a)
        Conn.hook(k, sql, "after")
        if sql in ("COMMIT", "ROLLBACK"):
            self.mine = False
        return out


def arm(hook):
    def connect(self):
        c = sqlite3.connect(self.db_path, timeout=30, isolation_level=None, factory=Conn)
        c.execute("PRAGMA recursive_triggers = ON")
        c.row_factory = sqlite3.Row
        return c
    LED._connect = connect
    Conn.hook, Conn.armed = staticmethod(hook), False
    real = LED.open_search

    def open_(self, **kw):
        Conn.armed = True
        try:
            return real(self, **kw)
        finally:
            Conn.armed = False
    return open_


def statements(tmp, mp):
    """The transaction's statements, in order."""
    d = tmp / "probe"
    d.mkdir()
    r, seen = Rig(WA, d, mp, own=[0, 60], policy=on(), pins=None), []
    with mp.context() as m:
        m.setattr(LED, "open_search", arm(lambda k, sql, when: when == "before" and seen.append(" ".join(sql.split())[:60])))
        r.run()
    LED._connect = REAL_CONNECT
    assert len(r.chain()) == 1
    return seen


def state(r):
    with sqlite3.connect(r.ledger.db_path) as c:
        assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    old, new = r.ledger.search_state(r.first.search_id), [r.ledger.search_state(x) for x in r.chain()]
    return old, new


def child_killed(r, k, when_, act):
    def hook(n, sql, when):
        if (n, when) == (k, when_):
            act()
    LED.open_search = arm(hook)
    try:
        r.run()
    finally:
        os._exit(7)


@pytest.mark.parametrize("sig", ["SIGKILL", "SIGTERM"])
def test_killed_at_every_statement(sig, tmp_path, monkeypatch):
    """A real second process, no signal handler (as --run-pipeline). Never neither, never both."""
    sqls = statements(tmp_path, monkeypatch)
    print(len(sqls), sqls)
    seen = {}
    for k in range(1, len(sqls) + 1):
        for when in ("before", "after"):
            d = tmp_path / f"{k}{when}"
            d.mkdir()
            r = Rig(WA, d, monkeypatch, own=[0, 0, 0, 0], policy=on(), pins=None)

            def act():
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                os.kill(os.getpid(), getattr(signal, sig))
                SLEEP(5)
            p = CTX.Process(target=child_killed, args=(r, k, when, act))
            p.start(); p.join(120)
            assert p.exitcode == -getattr(signal, sig), (k, when, p.exitcode)
            s = state(r)
            done = sqls[k - 1] == "COMMIT" and when == "after"
            assert s == (("closed", ["open"]) if done else ("open", [])), (k, when, sqls[k - 1], s)
            seen[str(s)] = seen.get(str(s), 0) + 1
            r.own, r.n, r.gen = [0, 0], 1, "gen-1"
            r.restart().run()
            assert r.steps == [1, 1] and len(r.chain()) == 2 and r.halted, (k, when, r.steps)
    print(seen)


def test_watchers_own_sigterm_handler_at_every_statement(tmp_path, monkeypatch):
    sqls = statements(tmp_path, monkeypatch)
    for k in range(1, len(sqls) + 1):
        d = tmp_path / str(k)
        d.mkdir()
        r = Rig(WA, d, monkeypatch, own=[0, 60], policy=on(), pins=None)
        r.agent.config.daemon_state_file = str(d / "ds.json")
        r.agent._setup_signal_handlers()
        with monkeypatch.context() as m:
            m.setattr(LED, "open_search", arm(lambda n, sql, when: (n, when) == (k, "before")
                                              and os.kill(os.getpid(), signal.SIGTERM)))
            r.run()
        LED._connect = REAL_CONNECT
        assert r.steps == [1] and not r.halted and state(r) == ("closed", ["open"]), (k, r.steps, state(r))
        r.restart().run()
        assert r.steps == [1, 1, 2, 3] and len(r.chain()) == 1


def test_disk_full_at_every_statement(tmp_path, monkeypatch):
    """SQLITE_FULL raised at statement k: all or nothing, WATCHER says so and halts."""
    sqls = statements(tmp_path, monkeypatch)
    for k in range(1, len(sqls) + 1):
        d = tmp_path / str(k)
        d.mkdir()
        r = Rig(WA, d, monkeypatch, own=[0, 60], policy=on(), pins=None)

        def full(n, sql, when):
            if (n, when) == (k, "before"):
                raise sqlite3.OperationalError("database or disk is full")
        with monkeypatch.context() as m:
            m.setattr(LED, "open_search", arm(full))
            r.run()
        LED._connect = REAL_CONNECT
        assert state(r) == ("open", []) and r.halted and r.steps == [1], (k, sqls[k - 1], state(r))
        assert "nothing was closed or opened" in r.log[-1]["reasoning"]


def test_real_sqlite_full(tmp_path, monkeypatch):
    """SQLite's own SQLITE_FULL (max_page_count), from no free page up to enough pages."""
    outcomes = []
    for extra in range(0, 12):
        d = tmp_path / str(extra)
        d.mkdir()
        r = Rig(WA, d, monkeypatch, own=[0, 60], policy=on(), pins=None)

        def lim(self, real=REAL_CONNECT):
            c = real(self)
            if Conn.armed:
                n = c.execute("PRAGMA page_count").fetchone()[0]
                c.execute(f"PRAGMA max_page_count = {n + extra}")
            return c
        real_open = LED.open_search

        def open_(self, **kw):
            Conn.armed = True
            try:
                return real_open(self, **kw)
            finally:
                Conn.armed = False
        with monkeypatch.context() as m:
            m.setattr(LED, "_connect", lim)
            m.setattr(LED, "open_search", open_)
            r.run()
        s = state(r)
        outcomes.append((extra, s[0], r.halted, (r.log[-1].get("reasoning") or "")[-60:]))
        assert s in (("open", []), ("closed", ["open"])) and r.halted == (s[0] == "open"), outcomes
    print(outcomes)


def test_failure_after_commit_is_reported_truthfully(tmp_path, monkeypatch):
    """The read-back after COMMIT fails (I/O error, lock): the escalation must not say that nothing
    was closed or opened, because both happened."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on(), pins=None)
    real, get, flag = LED.open_search, LED.get_search, []

    def open_(self, **kw):
        flag.append(1)
        try:
            return real(self, **kw)
        finally:
            flag.clear()

    def get_(self, sid):
        if flag and r.ledger is not self and get(r.ledger, sid) is not None and sid != r.first.search_id:
            raise sqlite3.OperationalError("disk I/O error")
        return get(self, sid)
    monkeypatch.setattr(LED, "open_search", open_)
    monkeypatch.setattr(LED, "get_search", get_)
    r.run()
    monkeypatch.setattr(LED, "get_search", get)
    print(state(r), r.halted, r.log[-1]["reasoning"])
    assert state(r) == ("open", []) or "nothing was closed or opened" not in r.log[-1]["reasoning"]


def test_ledger_held_by_a_reader(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on(), pins=None)
    c = sqlite3.connect(r.ledger.db_path, isolation_level=None)
    c.execute("BEGIN")
    c.execute(f"SELECT count(*) FROM {L.T_EVENT}").fetchall()
    t = time.time()
    r.run()
    assert r.steps == [1, 1, 2, 3] and len(r.chain()) == 1 and time.time() - t < 20
    c.execute("ROLLBACK")


def _hold(path, secs, ready):
    c = sqlite3.connect(path, isolation_level=None)
    c.execute("BEGIN IMMEDIATE")
    ready.set()
    SLEEP(secs)
    os._exit(0)


def held_during_open(r, mp, secs):
    ready, real = CTX.Event(), LED.open_search

    def open_(self, **kw):
        p = CTX.Process(target=_hold, args=(r.ledger.db_path, secs, ready))
        p.start(); ready.wait(20)
        try:
            return real(self, **kw)
        finally:
            p.join()
    mp.setattr(LED, "open_search", open_)


def test_ledger_held_by_a_writer_briefly(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on(), pins=None)
    held_during_open(r, monkeypatch, 3)
    t = time.time()
    r.run()
    assert time.time() - t > 2.5
    assert r.steps == [1, 1, 2, 3] and len(r.chain()) == 1


def test_fact_ledger_held_by_a_writer_past_the_timeout(tmp_path, monkeypatch):
    """Longer than the 30 s busy timeout: nothing changes, WATCHER halts."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on(), pins=None)
    held_during_open(r, monkeypatch, 33)
    r.run()
    assert state(r) == ("open", []) and r.halted and "locked" in r.log[-1]["reasoning"]


def test_winner_killed_inside_the_transaction_loser_takes_over(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[], policy=on(), pins=None)
    inside = CTX.Event()

    def a():
        def hook(n, sql, when):
            if when == "after" and "INSERT INTO" in sql and L.T_SEARCH in sql:
                inside.set(); SLEEP(2); os.kill(os.getpid(), signal.SIGKILL)
        LED.open_search = arm(hook)
        r.agent._pipeline_running = True
        WA.open_loopback_search(r.agent, dict(PARAMS), r.first.search_id, RANGE[0], "a")
    p = CTX.Process(target=a)
    p.start(); assert inside.wait(30)
    r.agent._pipeline_running = True
    t = time.time()
    got = WA.open_loopback_search(r.agent, dict(PARAMS), r.first.search_id, RANGE[0], "b")
    waited = time.time() - t
    p.join()
    assert waited > 1, "b did not wait for a's transaction"
    assert p.exitcode == -9 and r.chain() == [got["new_search_id"]] and state(r) == ("closed", ["open"])


def test_replaces_refuses_a_search_that_is_not_current(tmp_path, monkeypatch):
    """open_search docstring: 'It refuses if that search is no longer the selector's current one'."""
    r = Rig(WA, tmp_path, monkeypatch, own=[], policy=on(), pins=None)
    f = r.first
    ds = {k: getattr(f, k) for k in ("dataset_version_id", "dataset_sha256", "input_manifest_sha256", "dataset_lineage_id")}

    def complete(s):
        r.ledger._append_event(s.search_id, L.selector_key(s.prng_base, s.required_modes), "completed", "t", deterministic=True)

    def replace(trials):
        return r.ledger.open_search(configuration={**f.configuration(), "trials_per_chunk": trials},
                                    range_start=5000, range_end_exclusive=9000, dataset=ds,
                                    opened_reason="watcher_loopback", opened_by_ref="t", repository_commit="t",
                                    repeat_of=f.search_id, replaces=f.search_id, replaces_reason="t")[0]
    complete(f)
    complete(replace(2))            # f was replaced; its successor is now the current, complete search
    with pytest.raises(L.Step1SearchRefused):
        replace(3)


# ------------------------------------------------ Fix A: dies before it judges the window
def complete_search(r):
    r.ledger._append_event(r.first.search_id, L.selector_key(
        r.first.prng_base, r.first.required_modes), "completed", "test", deterministic=True)


@pytest.mark.parametrize("at,kw", [(1, dict(own=[0, 60])), (3, dict(own=[60, 60], drop_scored=20)),
                                   (5, dict(own=[60, 60], step5=[EXIT, 0]))])
def test_killed_before_judging_a_complete_search(at, kw, tmp_path, monkeypatch, capsys):
    """Real SIGKILL right after the failing step's child ended; the search is complete by then. The
    next start must do something: loop back, halt or send a text."""
    r = Rig(WA, tmp_path, monkeypatch, policy=on(), pins=None, **kw)
    real = r.child

    def child(cmd, step):
        out = real(cmd, step)
        if step == 1:
            complete_search(r)
        if step == at:
            os.kill(os.getpid(), signal.SIGKILL)
        return out

    def go():
        r.child = child
        r.run(end=5)
    p = CTX.Process(target=go)
    p.start(); p.join(120)
    assert p.exitcode == -9
    log = Path(LOG)
    acts = [x["action"] for x in r.log] if log.exists() else []
    before = log.read_bytes() if log.exists() else b""
    r.own, r.n, r.gen = r.own[1:], 1, "gen-1"
    capsys.readouterr()
    r.restart().run(end=5)
    out = capsys.readouterr().out
    after = log.read_bytes() if log.exists() else b""
    facts = dict(old=r.ledger.search_state(r.first.search_id), new=r.chain(), log_before=acts,
                 log_grew=after != before, steps=r.steps, halted=r.halted, texts=len(r.texts),
                 generation=os.readlink(".s172_accumulator/current")[:20],
                 out=[x for x in out.splitlines() if "CLEAN_STOP" in x or "COMPLETE" in x])
    print(json.dumps(facts, indent=1))
    assert r.chain() or r.halted or r.texts, facts


def test_resume_survives_one_failed_lookup(tmp_path, monkeypatch):
    """An unfinished window, the search complete; the first lookup of the next start fails once (a
    lock). The window must not be dropped without a word."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on(), pins=None)
    T.stop_in_step(r, 1, "halt_file")
    r.run()
    complete_search(r)
    from database_system import DistributedPRNGDatabase as DB
    real, n = DB.select_step1_search, []

    def once(self, *a, **k):
        n.append(1)
        if len(n) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(self, *a, **k)
    monkeypatch.setattr(DB, "select_step1_search", once)
    r.child = types.MethodType(Rig.child, r)
    r.restart().run()
    print(r.steps, r.halted, r.texts)
    assert r.chain() or r.halted or r.texts


def test_window_note_after_a_torn_line(tmp_path, monkeypatch):
    """A full disk cut an earlier log line short (no newline). The next window_failed note is glued
    to it. The failing window must still be taken up at the next start."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on(), pins=None)
    Path(LOG).write_text('{"step": 2, "action": "proc')
    T.stop_in_step(r, 1, "halt_file")
    r.run()
    complete_search(r)
    r.child = types.MethodType(Rig.child, r)
    r.restart().run()
    assert r.chain() or r.halted or r.texts, (r.steps, r.halted)


def test_window_note_survives_an_unrelated_escalation(tmp_path, monkeypatch):
    """After the stop another step is started by hand and escalates. That says nothing about the window."""
    r = Rig(WA, tmp_path, monkeypatch, own=[60, 60], policy=on(), pins=None, step5=[EXIT, 0])
    T.stop_in_step(r, 5, "halt_file")
    r.run(end=5)
    complete_search(r)
    r.child = lambda cmd, step: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="x")
    r.restart().run(start=2, end=2)
    assert r.halted
    r.child = types.MethodType(Rig.child, r)
    n = len(r.texts)
    r.restart().run(end=5)
    assert r.chain() or r.halted or len(r.texts) > n


# ------------------------------------------------ Fix B: stops
def test_low_disk_at_a_failing_window_is_not_silent(tmp_path, monkeypatch):
    """No person stopped it: free disk is under the limit when every family fails at Step 5. Main
    halts with a CRITICAL text here. Unattended, the end of the run must reach somebody."""
    r = Rig(WA, tmp_path, monkeypatch, own=[60, 60], policy=on(), step5=[EXIT, 0])
    low = []

    def safety():
        ks = KillSwitch(halt_file_path=str(tmp_path / "halt"))
        ks.min_disk_free_gb = 10 ** 9 if low else 0
        return ks.check_all()
    monkeypatch.setattr(WA, "check_safety", safety)
    A2.at(r, monkeypatch, "evaluated", lambda: None)
    real = r.child

    def child(cmd, step):
        out = real(cmd, step)
        if step == 5:
            low.append(1)
        return out
    r.child = child
    r.run(end=5)
    print(r.steps, r.halted, r.texts, [x["action"] for x in r.log][-2:])
    assert r.halted or r.texts


def test_control_low_disk_switch_off(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[60], policy=on(mode="off"), step5=[EXIT])
    low = []
    monkeypatch.setattr(WA, "check_safety", lambda: not low)
    real = r.child
    r.child = lambda cmd, step: (real(cmd, step), step == 5 and low.append(1))[0]
    r.run(end=5)
    assert r.halted and any("CRITICAL" in t for t in r.texts)


@pytest.mark.parametrize("clear", ["next_point", "sleep"])
@pytest.mark.parametrize("point", A2.BEFORE + A2.AFTER[:-1])
def test_halt_set_then_cleared(point, clear, tmp_path, monkeypatch):
    """Halt set at `point`, cleared later in the same loop-back: one new search, count 1, the run goes
    on, and no child starts while the file is there."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on())
    halt = tmp_path / "halt"
    order = A2.BEFORE + A2.AFTER
    real = r.child

    def child(cmd, step):
        assert not halt.exists(), "a child started while the halt file was there"
        return real(cmd, step)
    r.child = child
    set_, cleared = [], []
    A2.at(r, monkeypatch, point, lambda: (set_.append(1), halt.write_text("x")))
    nxt = order[order.index(point) + 1] if clear == "next_point" else "sleep"
    sleep = WA.time.sleep

    def unset():
        if set_ and halt.exists():
            cleared.append(1); halt.unlink()
    if nxt == "sleep":
        monkeypatch.setattr(WA.time, "sleep", lambda s: unset())
    else:
        A2.at(r, monkeypatch, nxt, unset)
        monkeypatch.setattr(WA.time, "sleep", lambda s: unset())
    r.run()
    assert set_ and cleared
    assert r.steps == [1, 1, 2, 3] and not r.halted and len(r.chain()) == len(r.loops()) == 1


def test_hand_pass_after_a_stop_ends_the_window(tmp_path, monkeypatch):
    """Stop during a failing Step 5; a person repairs it, runs Step 5 by hand and it passes. The next
    start must not throw that search away for the old failure (READY Open 8, now run)."""
    r = Rig(WA, tmp_path, monkeypatch, own=[60, 60], policy=on(), step5=[EXIT, 0, 0], pins=None)
    T.stop_in_step(r, 5, "halt_file")
    r.run(end=5)
    r.child = types.MethodType(Rig.child, r)
    r.restart().run(start=5, end=5)
    assert not r.halted and r.log[-1]["action"] == "proceed"
    r.restart().run(end=5)
    assert not r.chain(), r.loops()[0]["why"]


def test_passing_runs_with_the_switch_off_end_the_window(tmp_path, monkeypatch):
    """Stop during a failing window, switch turned off, the same search then passes Steps 1 to 5, switch
    on again (any time later): the old note must not replace the search."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60, 60], policy=on(), step5=[0, 0], pins=None)
    T.stop_in_step(r, 1, "halt_file")
    r.run(end=5)
    r.child = types.MethodType(Rig.child, r)
    pol = tmp_path / "watcher_policies.json"
    text = pol.read_text()
    pol.write_text(json.dumps({"step1_loopback": on(mode="off")}))
    r.restart().run(end=5)
    assert r.steps == [1, 1, 2, 3, 4, 5] and not r.halted
    pol.write_text(text)
    r.restart().run(end=5)
    assert not r.chain(), r.loops()[0]["why"]


# ------------------------------------------------ Fix C: the count
def passes(r):
    return [x for x in r.log if x["action"] == "loopback_run_passed"]


def test_stale_step5_output_does_not_reset(tmp_path, monkeypatch):
    """N used. Step 5 then exits 0 without writing anything; the model file is from an earlier run."""
    r = Rig(WA, tmp_path, monkeypatch, own=[60] * 12, policy=on(), pins=None, step5=[EXIT] * 12).run(end=5)
    assert len(r.chain()) == 2 and r.halted
    meta = Path("models/reinforcement/best_model.meta.json")
    os.utime(meta, (1, 1))
    real = r.child

    def child(cmd, step):
        if step == 5:
            r.argv.append((5, list(cmd)))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return real(cmd, step)
    r.child = child
    r.restart().run(end=5)
    assert meta.stat().st_mtime == 1
    assert not passes(r), passes(r)


def test_all_families_failed_with_todays_exit_0_does_not_reset(tmp_path, monkeypatch):
    """Row B94 Q4: the REAL Step 5 compare runner of this tree, every family's child stubbed to exit 1,
    with an earlier model file present. It returns 0 and leaves the earlier file in place, so WATCHER
    reads a pass. Two failing Step 1 windows come before each such Step 5. N = 2: at most 2 loop-backs."""
    import meta_prediction_optimizer_anti_overfit as MPO
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 0, 60] * 3, policy=on(), pins=None)
    meta = Path("models/reinforcement/best_model.meta.json")
    meta.parent.mkdir(parents=True)
    meta.write_text(json.dumps({"model_type": "previous pass", "feature_schema": {}, "pad": "x" * 60}))
    old, real, rcs = meta.read_bytes(), r.child, []

    def child(cmd, step):
        if step != 5:
            return real(cmd, step)
        r.argv.append((5, list(cmd)))
        with monkeypatch.context() as m:
            m.setattr(MPO.subprocess, "run", lambda c, **k: subprocess.CompletedProcess(c, 1))
            m.setattr(MPO, "_s88_now_utc", lambda: f"run{len(rcs)}")
            rcs.append(MPO._s88_run_compare_models({"survivors": "s.json", "lottery_data": "l.json", "trials": 1}))
        return subprocess.CompletedProcess(cmd, rcs[-1], stdout="", stderr="")
    r.child = child
    for _ in range(3):
        r.restart().run(end=5)
    print("real Step 5 return codes", rcs, "attempts", [x["attempt"] for x in r.loops()], "passes", len(passes(r)))
    assert rcs == [0, 0, 0] and meta.read_bytes() == old     # the premise, checked
    assert len(r.chain()) == 2, (len(r.chain()), [x["attempt"] for x in r.loops()], len(passes(r)))


def _start(r, barrier, q):
    real = LED.open_search

    def together(self, **kw):
        barrier.wait(30)
        return real(self, **kw)
    LED.open_search = together
    r.child = lambda cmd, step: (q.put(("child", os.getpid())), subprocess.CompletedProcess(cmd, 1, "", ""))[1]
    r.agent.run_pipeline(1, 1, dict(PARAMS))
    q.put(("end", r.halted))


def test_fact_two_starts_on_one_unfinished_window(tmp_path, monkeypatch):
    """Two WATCHERs started together on the same unfinished window: one new search, at most one child."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on(), pins=None)
    T.stop_in_step(r, 1, "halt_file")
    r.run()
    r.restart()
    b, q = CTX.Barrier(2), CTX.Queue()
    ps = [CTX.Process(target=_start, args=(r, b, q)) for _ in "ab"]
    [p.start() for p in ps]
    [p.join(60) for p in ps]
    SLEEP(0.2)
    got = [q.get(timeout=5) for _ in range(q.qsize())]
    print(got, r.halted, [x["action"] for x in r.log])
    assert len(r.chain()) == 1 and [g[0] for g in got].count("child") <= 1


def health(mp, actions):
    """Real retry loop of run_pipeline; only the health verdicts are scripted."""
    mp.setattr(WA, "TRAINING_HEALTH_CHECK_AVAILABLE", True)
    mp.setattr(WA, "check_training_health", lambda **k: {"action": "x"}, raising=False)
    mp.setattr(WA.WatcherAgent, "_handle_training_health", lambda self, h: actions.pop(0) if actions else "proceed")
    mp.setattr(WA.WatcherAgent, "_health_why", lambda self, *a, **k: ["x"])
    mp.setattr(WA.WatcherAgent, "_build_retry_params", lambda self, h, p: dict(p or {}))
    mp.setattr(WA.WatcherAgent, "_get_max_training_retries", lambda self: 1)


def test_health_retry_does_not_lift_the_limit(tmp_path, monkeypatch):
    """Health retries on (shipped: 0). Step 5 exits 0, the health check rejects it, the retry exits 3.
    No window ever got through Step 5, so at most N loop-backs."""
    r = Rig(WA, tmp_path, monkeypatch, own=[60] * 6, policy=on(), pins=None, step5=[0, EXIT] * 6)
    health(monkeypatch, ["retry"] * 6)
    try:
        r.run(end=5)
    except IndexError:          # the synthetic own-survivor list ran out: it would have gone on
        pass
    assert len(r.chain()) <= 2, (len(r.chain()), [x["attempt"] for x in r.loops()])


def test_pass_record_once_and_hashed(tmp_path, monkeypatch):
    """A full Steps 1 to 6 run: one pass record, its hash is right, and it survives a restart."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on(), pins=None)
    real = WA.WatcherAgent.evaluate_results

    def ev(self, step, results, run_number=1):
        d, c = real(self, step, results, run_number)
        if step == 6:
            d = WA.AgentDecision(success_condition_met=True, confidence=1.0, reasoning="stub",
                                 recommended_action="proceed", parse_method="stub")
        return d, c
    monkeypatch.setattr(WA.WatcherAgent, "evaluate_results", ev)
    r.run(end=6)
    p = passes(r)
    assert len(p) == 1 and p[0]["record_sha256"] == WA._loopback_record_sha256(p[0])
    assert p[0]["new_search_id"] == r.chain()[0]
    assert WA.loopbacks_used(LOG, r.ledger, r.chain()[0])[0] == 0
    print(p[0])


def test_pass_record_says_what_passed(tmp_path, monkeypatch):
    """Rule 9: the record that resets the count names the step, the run and the file it relied on."""
    r = Rig(WA, tmp_path, monkeypatch, own=[60], policy=on(), pins=None).run(end=5)
    p = passes(r)[0]
    assert {"step", "run_number", "evidence"} <= set(p), sorted(p)


def test_pass_record_once_with_a_health_retry(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[60], policy=on(), pins=None, step5=[0, 0])
    health(monkeypatch, ["retry"])
    r.run(end=5)
    assert r.steps == [1, 2, 3, 4, 5, 5] and len(passes(r)) == 1, len(passes(r))


def test_passing_step5_not_halted_by_one_failed_log_write(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[60], policy=on(), pins=None)
    real, n = WA.WatcherAgent._log_decision, []

    def log(self, rec):
        if rec["action"] == "loopback_run_passed" and not n:
            n.append(1)
            raise OSError(28, "No space left on device")
        return real(self, rec)
    monkeypatch.setattr(WA.WatcherAgent, "_log_decision", log)
    r.run(end=5)
    assert n and not r.halted, r.log[-1]["reasoning"]


def test_operator_search_opened_mid_chain(tmp_path, monkeypatch):
    """Loop-back 1's run is in Step 5 when the operator replaces the search. If Step 5 fails, the
    operator's search is left alone; its own count starts at 0; the old chain's count is not changed."""
    for code in (EXIT, 0):
        d = tmp_path / str(code)
        d.mkdir()
        r = Rig(WA, d, monkeypatch, own=[0, 60, 0, 0, 0], policy=on(), pins=None, step5=[code])
        real, op = r.child, []

        def child(cmd, step):
            if step == 5:
                top = r.ledger.get_search(r.chain()[0])
                r.ledger.close_search(top.search_id, "operator")
                op.append(r.ledger.open_search(
                    configuration=top.configuration(), range_start=RANGE[0], range_end_exclusive=RANGE[1],
                    dataset={k: getattr(top, k) for k in ("dataset_version_id", "dataset_sha256",
                                                          "input_manifest_sha256", "dataset_lineage_id")},
                    opened_reason="operator", opened_by_ref="t", repository_commit="t",
                    repeat_of=top.search_id)[0])
            return real(cmd, step)
        r.child = child
        r.run(end=5)
        assert r.ledger.search_state(op[0].search_id) == "open" and len(r.chain()) == 1
        assert r.halted == (code == EXIT)
        assert WA.loopbacks_used(LOG, r.ledger, op[0].search_id)[0] == 0
        assert WA.loopbacks_used(LOG, r.ledger, r.chain()[0])[0] == (1 if code else 0)
        r.child = real
        r.restart().run(end=5)
        assert len(r.chain()) == 3 and r.halted


def test_restart_at_a_later_step_records_the_pass(tmp_path, monkeypatch):
    """Both loop-backs used; the third window passes 1 to 3, WATCHER is killed, restarted at Step 4 and
    passes Step 5. That window passed, so the next failing one has its own N."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 0, 60, 0, 60], policy=on(), pins=None, step5=[0, 0])
    real = r.child

    def die(cmd, step):
        if step == 4:
            raise Die
        return real(cmd, step)
    r.child = die
    with pytest.raises(Die):
        r.run(end=5)
    r.child = real
    assert r.steps == [1, 1, 1, 2, 3]
    r.restart().run(start=4, end=5)
    assert not r.halted and r.steps[-2:] == [4, 5]
    r.restart().run(end=5)
    assert len(r.chain()) == 3 and not r.halted, r.log[-1]["reasoning"]


def test_shipped_health_retries():
    td = json.loads((REPO / "watcher_policies.json").read_text())["training_diagnostics"]
    assert td["severity_thresholds"]["critical"]["max_retries"] == 0
