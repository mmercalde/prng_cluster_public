"""s187c attack on B109 round 1 (s184b). Each test states the REQUIRED behaviour; red = BREAK,
except names starting test_fact_, which pin what happens today. No real /tmp/agent_halt is touched.
Run from the repo root: python3 -m pytest -q -p no:cacheprovider <this file>"""
import json
import multiprocessing as mpx
import os
import signal
import sqlite3
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import test_watcher_b109_loopback as T
from test_watcher_b109_loopback import Rig, on, WA, PARAMS, RANGE, Die
from agents.safety.kill_switch import KillSwitch
from utils import step1_search_ledger as L


@pytest.fixture(autouse=True)
def signals_back():
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    yield
    for s, h in old.items():
        signal.signal(s, h)


# ------------------------------------------------------------------ 3a. stop
BEFORE = ["child_end", "evaluated", "count_read", "freeze", "git"]     # before the last check
AFTER = ["close_before", "close_after", "open_after", "record", "telegram", "sleep"]
HOW = ["halt_file", "safety_check", "SIGTERM", "SIGINT"]


def make_stop(r, mp, how):
    """Real KillSwitch on the test's halt file; real signals through WATCHER's own handler."""
    limits = {"min_disk_free_gb": 0}

    def safety():
        ks = KillSwitch(halt_file_path=str(r.tmp / "halt"))
        ks.min_disk_free_gb = limits["min_disk_free_gb"]
        return ks.check_all()
    mp.setattr(r.W, "check_safety", safety)
    assert safety() is True
    r.agent.config.daemon_state_file = str(r.tmp / "daemon_state.json")

    def stop():
        if how == "halt_file":
            (r.tmp / "halt").write_text("operator stop")
        elif how == "safety_check":
            limits["min_disk_free_gb"] = 10 ** 9
            assert safety() is False
        else:
            r.agent._setup_signal_handlers()
            os.kill(os.getpid(), getattr(signal, how))
            assert r.agent._pipeline_running is False
    return stop


def at(r, mp, point, act):
    """Run `act` once when the first loop-back reaches `point`."""
    W, A, done = r.W, r.W.WatcherAgent, []

    def once():
        if not done:
            done.append(1)
            act()

    def wrap(obj, name, before=False, after=False, when=lambda *a, **k: True):
        real = getattr(obj, name)

        def f(*a, **k):
            hit = when(*a, **k)
            if hit and before:
                once()
            out = real(*a, **k)
            if hit and after:
                once()
            return out
        mp.setattr(obj, name, f)

    if point == "child_end":
        c = r.child

        def child(cmd, step):
            out = c(cmd, step)
            once()
            return out
        r.child = child
    elif point == "evaluated":
        wrap(A, "evaluate_results", after=True)
    elif point == "count_read":
        wrap(W, "loopbacks_used", after=True)
    elif point == "freeze":
        wrap(W, "p05_freeze_dataset", after=True,
             when=lambda run_label="x": run_label == "watcher_loopback")
    elif point == "git":
        wrap(W.subprocess, "run", after=True, when=lambda *a, **k: "rev-parse" in a[0])
    elif point == "close_before":
        wrap(L.Step1SearchLedger, "close_search", before=True)
    elif point == "close_after":
        wrap(L.Step1SearchLedger, "close_search", after=True)
    elif point == "open_after":
        wrap(L.Step1SearchLedger, "open_search", after=True)
    elif point == "record":
        wrap(A, "_log_decision", before=True, when=lambda s, x: x.get("action") == "loopback_to_step1")
    elif point == "telegram":
        wrap(W, "notify_telegram", before=True, when=lambda t: "LOOP-BACK" in t)
    elif point == "sleep":
        wrap(W.time, "sleep", before=True)
    return done


@pytest.mark.parametrize("how", HOW)
@pytest.mark.parametrize("point", BEFORE)
def test_stop_before_last_check(point, how, tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on())
    done = at(r, monkeypatch, point, make_stop(r, monkeypatch, how))
    r.run()
    assert done and r.steps == [1]
    assert r.ledger.search_state(r.first.search_id) == "open" and not r.chain()
    assert [x["action"] for x in r.log if "loopback" in x["action"]] == ["loopback_skipped_stop"]


@pytest.mark.parametrize("how", HOW)
@pytest.mark.parametrize("point", AFTER)
def test_fact_stop_after_last_check(point, how, tmp_path, monkeypatch):
    """The admitted gap and everything after it: one new open search, its record, no launch."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on())
    done = at(r, monkeypatch, point, make_stop(r, monkeypatch, how))
    r.run()
    assert done and r.steps == [1], "a child was launched after the stop"
    assert r.ledger.search_state(r.first.search_id) == "closed"
    assert len(r.chain()) == 1 and r.ledger.search_state(r.chain()[0]) == "open"
    assert [x["action"] for x in r.log if "loopback" in x["action"]] == ["loopback_to_step1"]
    assert WA.loopbacks_used(r.agent.config.log_file, r.ledger, r.chain()[0])[0] == 1


def gap_state(tmp, mp, own):
    r = Rig(WA, tmp, mp, own=own, policy=on())
    at(r, mp, "close_after", lambda: (tmp / "halt").write_text("operator stop"))
    r.run()
    assert r.steps == [1] and len(r.chain()) == 1
    return r


def test_stop_in_gap_text_says_stopped(tmp_path, monkeypatch):
    """What the operator reads after a stop in the gap must not announce a search that is not run."""
    r = gap_state(tmp_path, monkeypatch, [0, 60])
    sent = [t for t in r.texts if "LOOP-BACK" in t]
    nexts = [x for t in sent for x in t.splitlines() if x.startswith("Next:")]   # not the run name
    assert all("stop" in x.lower() for x in nexts), nexts


def test_next_start_after_gap_same_command(tmp_path, monkeypatch):
    """The operator clears the halt and repeats the same pinned command."""
    r = gap_state(tmp_path, monkeypatch, [0, 60])
    r.restart().run()
    assert not r.halted and r.steps == [1, 1, 2, 3], (r.steps, (tmp_path / "halt").read_text())


def test_next_start_after_gap_unpinned(tmp_path, monkeypatch):
    r = gap_state(tmp_path, monkeypatch, [0, 60])
    r.pins = None
    r.restart().run()
    assert r.steps == [1, 1, 2, 3] and not r.halted and len(r.chain()) == 1
    a = r.argv[1][1]
    assert a[a.index("--step1-search-id") + 1] == r.chain()[0]


def test_next_start_after_gap_daemon_route(tmp_path, monkeypatch):
    """The daemon's approval route calls run_pipeline(start, end), no params (watcher_agent.py:4526)."""
    r = gap_state(tmp_path, monkeypatch, [0, 60])
    r.restart()
    r.agent.run_pipeline(1, 3)
    assert not r.halted and r.steps == [1, 1, 2, 3], (r.steps, (tmp_path / "halt").read_text())


@pytest.mark.parametrize("how", ["SIGKILL_like", "SIGINT_no_handler"])
def test_process_dies_in_gap_next_start_recovers(how, tmp_path, monkeypatch):
    """--run-pipeline installs no handler: Ctrl-C or a kill between close and open."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on(), pins=None)

    def die():
        if how == "SIGKILL_like":
            raise Die
        signal.signal(signal.SIGINT, signal.default_int_handler)
        os.kill(os.getpid(), signal.SIGINT)
    at(r, monkeypatch, "close_after", die)
    with pytest.raises((Die, KeyboardInterrupt)):
        r.run()
    assert r.ledger.search_state(r.first.search_id) == "closed" and not r.chain()
    n = len(r.log) if Path(LOG).exists() else 0, len(r.texts)
    r.restart().run()
    print("steps", r.steps, "halt", r.halted, "texts", r.texts[n[1]:])
    assert r.steps != [1] or r.halted or len(r.texts) > n[1], \
        "no open search, nothing runs, no halt and no text"


def test_restart_with_policy_window_trials(tmp_path, monkeypatch):
    """Policy window_trials set. WATCHER dies in the loop-back's Step 1; the same unpinned start."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on(window_trials=7), pins=None)
    T.killed_at(r, 1)
    r.restart().run()
    assert not r.halted and r.steps == [1, 1, 2, 3], (r.steps, r.log[-1]["reasoning"][-400:])


def test_open_refusal_is_found_before_close(tmp_path, monkeypatch):
    """Docstring: 'Everything that can refuse is checked before the close.'"""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on())
    frozen = WA.p05_freeze_dataset()
    at(r, monkeypatch, "child_end", lambda: setattr(frozen, "dataset_lineage_id", None))
    r.run()
    assert r.ledger.search_state(r.first.search_id) == "open", r.log[-1]["reasoning"]


def test_cleared_stop_does_not_disarm_escalation(tmp_path, monkeypatch):
    """Halt file set during a failing Step 1 and cleared before the loop top: the run goes on.
    Later, with every loop-back used, the failing window must still escalate."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 0, 0, 0], policy=on(max_loopbacks=1))
    at(r, monkeypatch, "evaluated", lambda: (tmp_path / "halt").write_text("x"))
    monkeypatch.setattr(WA.time, "sleep", lambda s: (tmp_path / "halt").unlink(missing_ok=True)
                        if len(r.argv) == 1 else None)
    r.run()
    print(r.steps, [(x["step"], x["action"], x["reasoning"][-70:]) for x in r.log if "step" in x])
    assert len(r.loops()) == 1 and r.halted, "N used, own survivors 0, and the run ended as a pass"


def test_control_escalates_without_the_cleared_stop(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 0, 0, 0], policy=on(max_loopbacks=1)).run()
    assert r.steps == [1, 1] and len(r.loops()) == 1 and r.halted


# ------------------------------------------------------------------ 3b. durable N
LOG = "watcher_decisions.jsonl"


def lines():
    return Path(LOG).read_text().splitlines(keepends=True)


def ended(r, n=2):
    return len(r.chain()) == n and r.halted and f"{n} of {n} loop-backs used" in [
        x for x in r.log if "reasoning" in x][-1]["reasoning"]


def mid_chain(tmp, mp, done=2):
    r = Rig(WA, tmp, mp, own=[0] * 12, policy=on(), pins=None)
    T.killed_at(r, done)
    return r


def drop(p, text):
    keep = [x for x in p.read_text().splitlines(True) if text not in x]
    assert len(keep) < len(p.read_text().splitlines())
    p.write_text("".join(keep))


DAMAGE = {
    "deleted": lambda p: p.unlink(),
    "empty": lambda p: p.write_text(""),
    "cut_mid_last_line": lambda p: p.write_bytes(p.read_bytes()[:-200]),
    "cut_to_half": lambda p: p.write_bytes(p.read_bytes()[:p.stat().st_size // 2]),
    "doubled": lambda p: p.write_text(p.read_text() * 2),
    "each_line_twice": lambda p: p.write_text("".join(x * 2 for x in p.read_text().splitlines(True))),
    "reversed": lambda p: p.write_text("".join(p.read_text().splitlines(True)[::-1])),
    "junk_lines": lambda p: p.write_bytes(b'"loopback_\xff\n["loopback_"]\n"loopback_"\n' + p.read_bytes()),
    "first_record_lost": lambda p: drop(p, '"attempt": 1'),
    "last_record_lost": lambda p: drop(p, '"attempt": 2') if '"attempt": 2' in p.read_text() else drop(p, '"attempt": 1'),
    "timestamps_backwards": lambda p: p.write_text("".join(
        json.dumps({**json.loads(x), "timestamp": f"20{40 - i}-01-01T00:00:00"}) + "\n"
        for i, x in enumerate(p.read_text().splitlines()))),
}


def r_log_tolerant(r):
    out = []
    for x in Path(LOG).read_bytes().splitlines():
        try:
            rec = json.loads(x)
            if isinstance(rec, dict):
                out.append(rec)
        except ValueError:
            pass
    return out


@pytest.mark.parametrize("done", [1, 2])
@pytest.mark.parametrize("kind", DAMAGE)
def test_damaged_log_never_exceeds_n(kind, done, tmp_path, monkeypatch):
    r = mid_chain(tmp_path, monkeypatch, done)
    DAMAGE[kind](Path(LOG))
    r.restart().run()
    last = [x for x in r_log_tolerant(r) if "reasoning" in x][-1]["reasoning"]
    assert len(r.chain()) == 2 and r.halted and "2 of 2 loop-backs used" in last, (len(r.chain()), last)


def test_records_of_another_run_ignored(tmp_path, monkeypatch):
    r = mid_chain(tmp_path, monkeypatch)
    for i, a in enumerate(("loopback_run_passed", "loopback_to_step1")):
        x = {"action": a, "new_search_id": f"s1s-other{i}", "loopbacks_used": 0}
        x["record_sha256"] = WA._loopback_record_sha256(x)
        with open(LOG, "a") as f:
            f.write(json.dumps(x) + "\n")
    r.restart().run()
    assert ended(r)


def test_clock_backwards_ledger(tmp_path, monkeypatch):
    t = iter(range(99999, 0, -1))
    monkeypatch.setattr(L, "_utc_now", lambda: f"2026-01-01T00:00:00.{next(t):06d}Z")
    r = mid_chain(tmp_path, monkeypatch)
    Path(LOG).unlink()
    r.restart().run()
    assert ended(r)


def test_log_lost_after_a_passed_run(tmp_path, monkeypatch):
    """Run 1 used 2 loop-backs and passed. The log is then moved away. Run 2 has its own N."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 0, 60, 0, 60], policy=on(), pins=None).run()
    assert r.steps == [1, 1, 1, 2, 3] and not r.halted
    Path(LOG).rename(LOG + ".1")
    r.restart().run()
    assert not r.halted and len(r.chain()) == 3, r.log[-1]["reasoning"]


def test_control_log_kept_after_a_passed_run(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 0, 60, 0, 60], policy=on(), pins=None).run()
    r.restart().run()
    assert not r.halted and len(r.chain()) == 3


def test_old_record_duplicated_after_a_pass(tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 0, 60, 0, 60], policy=on(), pins=None).run()
    dup = [x for x in lines() if '"attempt": 2' in x]
    assert len(dup) == 1
    with open(LOG, "a") as f:
        f.writelines(dup)
    r.restart().run()
    assert not r.halted and len(r.chain()) == 3, r.log[-1]["reasoning"]


def test_partial_run_does_not_reset_n(tmp_path, monkeypatch):
    """Every Step 5 fails. N is used up. A Step-1-only run passes. The failing chain is unbroken."""
    r = Rig(WA, tmp_path, monkeypatch, own=[60] * 12, policy=on(), pins=None,
            step5=[T.EXIT] * 12).run(end=5)
    assert ended(r)
    r.restart().run(end=1)
    r.restart().run(end=5)
    assert len(r.chain()) == 2, f"{len(r.chain())} loop-backs with max_loopbacks 2, no Step 5 ever passed"


def test_fact_hash_is_not_a_signature(tmp_path, monkeypatch):
    """Ledger says 2, a record says 0 with a recomputed hash: the record wins, N is exceeded."""
    r = mid_chain(tmp_path, monkeypatch)
    x = json.loads(next(x for x in lines() if '"attempt": 2' in x))
    x["loopbacks_used"] = 0
    x["record_sha256"] = WA._loopback_record_sha256(x)
    with open(LOG, "a") as f:
        f.write(json.dumps(x) + "\n")
    r.restart().run()
    assert len(r.chain()) == 4


def test_ledger_restored_from_backup(tmp_path, monkeypatch):
    """The database goes back to before loop-back 2; the log still knows of 2 for the same id."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0] * 12, policy=on(), pins=None)
    T.killed_at(r, 1)
    with sqlite3.connect(r.ledger.db_path) as live, sqlite3.connect(tmp_path / "bak.db") as bak:
        live.backup(bak)
    T.killed_at(r.restart(), 2)
    assert len(r.chain()) == 2
    with sqlite3.connect(r.ledger.db_path) as live, sqlite3.connect(tmp_path / "bak.db") as bak:
        bak.backup(live)
    assert len(r.chain()) == 1
    r.restart().run()
    assert ended(r)


# -- two WATCHERs
def test_two_watchers_loser_does_not_halt_winner(tmp_path, monkeypatch):
    """A and B both judge the same search. A replaces it first; B then finds it gone."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 0, 60], policy=on(), pins=None)
    a, b = r.agent, WA.WatcherAgent(r.agent.config)
    real = WA.open_loopback_search
    state = {}

    def racing(w, *args):
        if w is a:
            r.agent = b
            b.run_pipeline(1, 1, dict(PARAMS))     # B judges the same search meanwhile
            return state["a"]                      # what A got just before B asked
        state["a"] = real(a, *args)
        return real(b, *args)
    monkeypatch.setattr(WA, "open_loopback_search", racing)
    a.run_pipeline(1, 3, dict(PARAMS))
    assert len(r.chain()) == 1, "one new search only"
    assert r.steps == [1, 1, 1, 2, 3] and not r.halted, (r.steps, (tmp_path / "halt").read_text())


def _racer(agent, failed, gate, q):
    real = L.Step1SearchLedger._append_event

    def slow(self, sid, sel, ev, reason, **k):     # both have read "open"; release together
        if ev == "closed":
            gate.wait(30)
        return real(self, sid, sel, ev, reason, **k)
    L.Step1SearchLedger._append_event = slow
    agent._loopback_refuse_if_stopped = lambda: None
    try:
        q.put(("ok", WA.open_loopback_search(agent, dict(PARAMS), failed, RANGE[0], "race")["new_search_id"]))
    except Exception as e:
        q.put(("refused", f"{type(e).__name__}: {e}"[:200]))


def race(tmp_path, monkeypatch, rounds=10):
    ctx, both = mpx.get_context("fork"), 0
    for i in range(rounds):
        d = tmp_path / str(i)
        d.mkdir()
        r = Rig(WA, d, monkeypatch, own=[], policy=on(), pins=None)
        gate, q = ctx.Barrier(2), ctx.Queue()
        ps = [ctx.Process(target=_racer, args=(r.agent, r.first.search_id, gate, q)) for _ in "ab"]
        for p in ps:
            p.start()
        got = [q.get(timeout=60) for _ in ps]
        for p in ps:
            p.join()
        print(i, got)
        assert len(r.chain()) == 1, "more than one new search"
        both += [g[0] for g in got].count("ok") == 2
    return both


def test_two_processes_one_new_search(tmp_path, monkeypatch):
    race(tmp_path, monkeypatch)


def test_two_processes_one_winner(tmp_path, monkeypatch):
    both = race(tmp_path, monkeypatch)
    assert not both, f"in {both} of 10 races both processes were told they opened the search"


# ------------------------------------------------------------------ 3c. the new reason
def old_ledger():
    src = subprocess.run(["git", "-C", str(REPO), "show", "2ca1340:utils/step1_search_ledger.py"],
                         capture_output=True, text=True, check=True).stdout
    assert "watcher_loopback" not in src
    m = types.ModuleType("old_step1_ledger")
    sys.modules[m.__name__] = m
    exec(compile(src, m.__name__, "exec"), m.__dict__)
    return m


def test_main_ledger_reads_the_new_record(tmp_path, monkeypatch):
    """Code from main (a rollback, an old clone) on a database holding a WATCHER-opened search."""
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on()).run()
    led = old_ledger().Step1SearchLedger(r.ledger.db_path)
    led.init_schema()
    rec = led.get_search(r.chain()[0])
    assert rec.opened_reason == "watcher_loopback" and led.search_state(rec.search_id) == "open"
    assert led.select(rec.prng_base, rec.required_modes).search.search_id == rec.search_id
    led.close_search(rec.search_id, "x")


def test_operator_cli_cannot_write_the_new_reason():
    body = T.SOURCE[T.SOURCE.index("def step1_search_cli("):T.SOURCE.index("# [B109] Loop-back")]
    assert 'opened_reason="operator"' in body and "LOOPBACK_OPEN_REASON" not in body


def test_operator_repeat_of_watcher_search_starts_new_count(tmp_path, monkeypatch):
    r = mid_chain(tmp_path, monkeypatch)
    top = r.ledger.get_search(r.chain()[0])
    r.ledger.close_search(top.search_id, "operator")
    rec, _ = r.ledger.open_search(
        configuration=top.configuration(), range_start=top.range_start,
        range_end_exclusive=top.range_end_exclusive,
        dataset={k: getattr(top, k) for k in ("dataset_version_id", "dataset_sha256",
                                              "input_manifest_sha256", "dataset_lineage_id")},
        opened_reason="operator", opened_by_ref="t", repository_commit="t", repeat_of=top.search_id)
    assert WA.loopbacks_used(LOG, r.ledger, rec.search_id)[0] == 0
