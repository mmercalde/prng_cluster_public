"""s220a sixth attack on B109 (round 5, s216a). Each test states the REQUIRED behaviour; red = BREAK, except
names starting test_fact_, which pin what happens today. Synthetic counts: nothing here measures hit rate.
Run from the repo root: python3 -m pytest -q -p no:cacheprovider <this file>
ATTACK5_SRC=<another watcher_agent.py> runs the same tests on that source."""
import difflib
import io
import json
import logging
import os
import re
import subprocess
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests"), str(Path(__file__).resolve().parent)]
import attack5_s211a as A5
import test_watcher_b109_loopback as T
from attack5_s211a import CTX, W, again, request, rig, scrub
from test_watcher_b109_loopback import (PARAMS, SLEEP, Rig, complete, die, earlier_files, end, in_process,
                                        killed_in, left_in_step3, lines, on, resync, switch)


def owner(r):
    """The name (`pid:start time`) of the process that has the window now, as a refusal prints it."""
    w = W.unfinished_loopback("watcher_decisions.jsonl", r.first.search_id) or {}
    return (w.get("watcher") if "end_step" in w else w.get("handler")) or ""


def take(r, start=1, stop=5, name=None):
    """A person's hand run with --take-over-window; what it did. Item 7 (s719a): the option names the process;
    `name` None: the present owner's."""
    n, c, t = len(r.argv), len(r.chain()), len(r.texts)
    name = owner(r) if name is None else name
    r.restart().agent.run_pipeline(start, stop, dict(PARAMS), _operator_take_over=name)
    return dict(children=r.steps[n:], new=len(r.chain()) - c, halted=r.halted, texts=r.texts[t:])


def other(fn):
    """fn(ready) in another process, which then lives on. Returned once `ready` is set."""
    ready = CTX.Event()

    def go():
        fn(ready)
        ready.set()
        [SLEEP(1) for _ in range(120)]
    p = CTX.Process(target=go)
    p.start()
    assert ready.wait(60)
    return p


# ============================================================ 1: the six fixes, reopened
def test_window_finished_before_its_step1_published(tmp_path, monkeypatch):
    """Step 1 runs in its own session, so it publishes after WATCHER was killed. Meanwhile a run with the
    switch OFF passed Steps 2 to 5 on the OLDER survivors. The window kept 60 own survivors and was never
    scored: it must not be thrown away as 'Step 3: 0 own survivors' (one of N loop-backs, search closed)."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0, 0])
    r.publish(60, 100)
    killed_in(r, 1, 5, when="before")
    switch(tmp_path, "off")
    r.restart().run(start=2, end=5)
    assert r.steps == [2, 3, 4, 5] and not r.halted
    r.publish(60, 5000)                         # the orphaned Step 1 ends now
    complete(r)
    switch(tmp_path, "on")
    f = again(r)
    print(f, r.log[-1].get("reasoning"), lines(r))
    assert not f["new"], "a good window was replaced"


def test_control_the_same_with_the_hand_run_switched_on(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0, 0])
    r.publish(60, 100)
    killed_in(r, 1, 5, when="before")

    def hand():
        r.restart().run(start=2, end=5)
    in_process(hand)
    resync(r, [60])
    r.publish(60, 5000)
    complete(r)
    f = again(r)
    assert f["halted"] and not f["new"], f


@pytest.mark.parametrize("start", [2, 3, 4, 5])
@pytest.mark.parametrize("route", ["hand", "approve", "take"])
def test_short_window_never_settled_by_a_late_run(start, route, tmp_path, monkeypatch):
    """Break 1 again, by each route, also with too few only at Step 3."""
    for where in (1, 3):
        d = tmp_path / str(where)
        r = rig(d, monkeypatch, [0 if where == 1 else 60, 60, 60], step5=[0] * 4)
        earlier_files(r)
        killed_in(r, 1 if where == 1 else 2, 5, done=True)
        r.drop_scored = 20 if where == 3 else 0
        if start > 3 and where == 3:            # Step 3 of this window was run by hand first
            r.restart().run(start=3, end=3)
        if route == "take":
            take(r, start)
        elif route == "hand":
            r.restart().run(start=start, end=5)
        else:
            request(d, list(range(start, 6)))
            pol = json.loads((d / "watcher_policies.json").read_text())
            (d / "watcher_policies.json").write_text(json.dumps(
                {**pol, "test_mode": True, "auto_approve_in_test_mode": True}))
            r.restart().agent.config.pending_approval_file = str(d / "pending_approval.json")
            r.agent._poll_pending_approval()
        assert 5 in r.steps and not r.halted
        r.drop_scored = 0
        f = again(r)
        assert f["new"] == 1 or f["halted"], (where, f, lines(r))


def test_halt_of_another_run_after_every_kind_of_first_end(tmp_path, monkeypatch):
    """Break 2 again: run 1 ends by a halt file, a low disk, an exception or a loop-back stop; run 2 in the
    same process starts at 6 and halts for its own reason. Run 1's window is still dealt with."""
    for how in ("halt", "raise", "sigterm"):
        d = tmp_path / how
        r = rig(d, monkeypatch, [60, 60, 60], step5=[0] * 3)

        def child(cmd, step, how=how, r=r, d=d):
            out = Rig.child(r, cmd, step)
            if step == 3:
                if how == "halt":
                    (d / "halt").write_text("x")
                elif how == "sigterm":
                    r.agent._pipeline_running = False
                else:
                    raise_in.append(1)
            return out
        raise_in = []
        r.child = child
        real = W.WatcherAgent.evaluate_results

        def ev(self, step, results, n=1):
            if raise_in and step == 3:
                raise_in.clear()
                raise ValueError("x")
            return real(self, step, results, n)
        with monkeypatch.context() as m:
            m.setattr(W.WatcherAgent, "evaluate_results", ev)
            try:
                r.run(end=5)
            except ValueError:
                pass
        (d / "halt").unlink(missing_ok=True)
        r.child = lambda cmd, step: subprocess.CompletedProcess(cmd, 1, "", "x")
        r.run(start=6, end=6)
        assert r.halted
        resync(r, [60])
        f = again(r)
        assert not f["silent"], (how, f, lines(r))


def test_full_disk_in_a_living_process_does_not_block(tmp_path, monkeypatch):
    """READY 3a: 'Once a WATCHER has stopped or halted, it blocks nobody this way.' The disk is full right
    after the failed window was noted, in a process that lives on (a daemon). Its CRITICAL text says: start
    again, the window is then taken up."""
    r = rig(tmp_path, monkeypatch, [0, 60], step5=[0])

    def go(ready):
        real = W.WatcherAgent._log_decision

        def log(self, rec):
            if rec["action"] == "loopback_refused":
                raise OSError(28, "No space left on device")
            return real(self, rec)
        W.WatcherAgent._log_decision = log

        def full(*a, **k):
            raise OSError(28, "No space left on device")
        W.open_loopback_search = full
        try:
            r.run(end=5)
        except OSError:
            (tmp_path / "t").write_text(r.texts[-1])
    p = other(go)
    try:
        assert "is then taken up" in (tmp_path / "t").read_text() and r.halted
        resync(r, [60])
        f = again(r)
        print((tmp_path / "t").read_text(), "\n", f)
        assert f["new"] == 1, f
    finally:
        end(p)


def test_refusal_text_is_true_when_steps_already_ran(tmp_path, monkeypatch):
    """After its loop-back A sleeps 1 s before it notes the new search. C starts in that second and has it.
    A is refused, though it ran Step 1 and opened a search: the text must not say that nothing happened."""
    r = rig(tmp_path, monkeypatch, [0, 60, 60], step5=[0, 0])
    ps, real = [], W.notify_telegram

    def notify(t):
        real(t)
        if "LOOP-BACK" in t and not ps:          # sent right before run_pipeline's sleep

            def c(ready):
                def child(cmd, step):
                    ready.set(); [SLEEP(1) for _ in range(120)]
                r.child = child
                r.restart().run(end=5)
            ps.append(other(c))
    monkeypatch.setattr(W, "notify_telegram", notify)
    try:
        out = r.agent.run_pipeline(1, 5, dict(PARAMS))
        print(r.steps, r.texts[-1])
        assert r.steps == [1] and len(r.chain()) == 1 and "START REFUSED" in r.texts[-1]
        assert not r.halted and out["loopback_start_refused"]
        assert "no step was started, no search closed or opened" not in r.texts[-1]
    finally:
        [end(p) for p in ps]


def test_fact_start_beside_a_hand_run_that_left_the_window_open(tmp_path, monkeypatch):
    """H goes on with a short window (left open). While H works in Step 4 a start from Step 1 is not refused:
    both run on the same files. In round 4 H's take-over refused it."""
    r = rig(tmp_path, monkeypatch, [0, 60], step5=[0, 0])
    earlier_files(r)
    killed_in(r, 1, 5, done=True)

    def h(ready):
        def child(cmd, step):
            if step == 4:
                ready.set(); [SLEEP(1) for _ in range(120)]
            return Rig.child(r, cmd, step)
        r.child = child
        r.restart().run(start=3, end=5)
    p = other(h)
    try:
        resync(r, [60])
        f = again(r)
        print(f)
        assert f["new"] == 1 and f["children"] == [1, 2, 3, 4, 5]
    finally:
        end(p)


# ============================================================ 2: --take-over-window
def test_only_the_command_line_can_cause_it(tmp_path, monkeypatch):
    """Request files with the word in every place, --approve and --daemon with the option, and params: none
    lifts the block of a hung WATCHER (corrected after round A: an idle one blocks nobody)."""
    r = rig(tmp_path, monkeypatch, [60] * 4, step5=[0] * 4)
    p = left_in_step3(r, "hung", done=False)
    words = {"take_over_window": True, "_operator_take_over": True, "take-over-window": True}
    try:
        resync(r, [60] * 3)
        (tmp_path / "watcher_policies.json").write_text(json.dumps(
            {"step1_loopback": {**on(), **words}, "test_mode": True, "auto_approve_in_test_mode": True, **words}))
        req = tmp_path / "pending_approval.json"
        req.write_text(json.dumps({"status": "pending", "request_id": "r", "steps_to_run": [1, 2, 3],
                                   "params": words, **words}))
        r.restart()
        r.agent.config.pending_approval_file = str(req)
        r.agent._poll_pending_approval()
        assert r.steps == [] and "START REFUSED" in "".join(r.texts)
        r.agent.run_pipeline(1, 5, {**PARAMS, **words})
        assert r.steps == []
        monkeypatch.setattr(W, "WatcherAgent", lambda config: r.agent)
        for argv in (["--approve", "--take-over-window"],
                     ["--run-pipeline", "--params", json.dumps({**PARAMS, **words})]):
            with monkeypatch.context() as m:
                m.setattr(sys, "argv", ["watcher_agent.py", *argv])
                with pytest.raises(SystemExit) as e:
                    W.main()
            assert e.value.code == 3 and r.steps == [], argv
        seen = []
        with monkeypatch.context() as m:
            m.setattr(sys, "argv", ["watcher_agent.py", "--daemon", "--take-over-window"])
            r.agent.run_daemon = lambda *a, **k: seen.append((a, k))
            W.main()
        assert seen == [((), {})]
    finally:
        end(p)


def test_no_code_in_the_repo_starts_watcher_with_the_option():
    """Outside watcher_agent.py, tests and drafts nobody names the option or the argument."""
    files = subprocess.run(["git", "-C", str(REPO), "ls-files"], capture_output=True, text=True).stdout.split("\n")
    hits = [f for f in files if f and not f.startswith(("docs/", "tests/")) and f != "agents/watcher_agent.py"
            and (REPO / f).is_file() and (REPO / f).stat().st_size < 5e6
            and re.search(rb"take[-_]over", (REPO / f).read_bytes())]
    assert hits == []


def test_take_over_only_takes_the_named_process(tmp_path, monkeypatch):
    """The refusal names hung process P (an idle one blocks nobody since round A, P1). Before the person
    acts P ends, and D starts by itself and works on the window. The person's command was about P: it must not take the window from D, which is working."""
    r = rig(tmp_path, monkeypatch, [60] * 4, step5=[0] * 4)
    p = left_in_step3(r, "hung", done=False)
    resync(r, [60] * 3)
    f = again(r)
    assert f"process {p.pid}" in f["texts"][0]
    name = W._loopback_process(p.pid)
    end(p)

    def d(ready):
        def child(cmd, step):
            if step == 4:
                ready.set(); [SLEEP(1) for _ in range(120)]
            return Rig.child(r, cmd, step)
        r.child = child
        r.restart().run(start=3, end=5)
    q = other(d)
    try:
        f = take(r, name=name)
        print(f)
        assert not f["halted"], "D, at work in Step 4, is stopped by the halt file"
        assert f["children"] == [] and W._loopback_process(q.pid) in f["texts"][0]
    finally:
        end(q)


@pytest.mark.parametrize("start", [2, 5])
def test_the_text_holds_for_a_window_with_a_shorter_range(start, tmp_path, monkeypatch):
    """Window of a run from 1 to 3, its WATCHER hung in Step 2. The text offers --start-step 2 to 3. Such a start
    lifts the block; one from 5 is refused and says so. (Corrected after round A: the text said "2 to 5", item
    10; an idle WATCHER blocks nobody any more, owner 2026-12-22 on P1.)"""
    r = rig(tmp_path, monkeypatch, [60] * 4, step5=[0] * 4)
    earlier_files(r)

    def a(ready):
        def child(cmd, step):
            if step == 2:
                ready.set(); [SLEEP(1) for _ in range(120)]
            return Rig.child(r, cmd, step)
        r.child = child
        r.run(end=3)
    p = other(a)
    try:
        resync(r, [60] * 3)
        t = again(r)["texts"][0]
        assert "--start-step 2 to 3 " in t and "2 to 5" not in t
        f = take(r, start)
        print(f)
        lifted = start <= 3
        assert lifted or (f["children"] == [] and "does not lift this block" in f["texts"][0]), f
        f = again(r)
        assert any("START REFUSED" in x for x in f["texts"]) != lifted, f
    finally:
        end(p)


@pytest.mark.parametrize("own", [60, 0])
def test_fact_taken_while_the_daemon_is_mid_step(own, tmp_path, monkeypatch):
    """The warned-against use: A is at work in Step 3. From Step 1 with the option. Whatever happens, the
    window is told or replaced, and never more than one new search."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0, 0])
    inside, go_on = CTX.Event(), CTX.Event()

    def a():
        def child(cmd, step):
            out = Rig.child(r, cmd, step)
            if step == 3:
                inside.set(); go_on.wait(60)
            return out
        r.child = child
        r.run(end=5)
        (tmp_path / "a").write_text(json.dumps([r.steps, r.halted, r.texts]))
        os._exit(0)
    p = CTX.Process(target=a)
    p.start(); assert inside.wait(60)
    resync(r, [60])
    if not own:                                 # now too few at Step 1 by the person's own minimum
        (tmp_path / "watcher_policies.json").write_text(json.dumps({"step1_loopback": on(min_own_survivors=61)}))
        r.own = [70]
    f = take(r)
    go_on.set(); p.join(60)
    print("B", f, "\nA", (tmp_path / "a").read_text()[:900], "\n", lines(r), "halt at end", r.halted)
    assert len(r.chain()) <= 1 and (f["halted"] or f["new"])


def test_fact_two_hand_runs_with_the_option(tmp_path, monkeypatch):
    """H1 takes the window from a hung process P and is in Step 4. H2, with P's name too, is refused and is told
    H1's name (item 7; before, it took the window from H1 without a word). With H1's name it takes it, and only
    H2's lines settle it."""
    r = rig(tmp_path, monkeypatch, [60] * 3, step5=[0] * 3)
    p = left_in_step3(r, "hung")
    name = W._loopback_process(p.pid)
    resync(r, [60])

    def h1(ready):
        def child(cmd, step):
            if step == 4:
                ready.set(); [SLEEP(1) for _ in range(120)]
            return Rig.child(r, cmd, step)
        r.child = child
        r.restart().agent.run_pipeline(3, 5, dict(PARAMS), _operator_take_over=name)
    q = other(h1)
    try:
        f = take(r, 3, name=name)
        assert f["children"] == [] and W._loopback_process(q.pid) in f["texts"][0], f
        f = take(r, 3, name=W._loopback_process(q.pid))
        notes = [x for x in r.log if x["action"] == "window_started"]
        print(f, [x["watcher"] for x in notes])
        assert f["children"] == [3, 4, 5] and not f["texts"] and len({x["watcher"] for x in notes}) == 3
        f = again(r)
        assert f["silent"], f                   # H2 passed it
    finally:
        end(q); end(p)


def test_two_hand_runs_with_the_option_at_the_same_moment(tmp_path, monkeypatch):
    """Both from Step 1, on a short window of a hung process, by its name: one new search, and it ends in a text or a run."""
    r = rig(tmp_path, monkeypatch, [60, 60, 60], step5=[0] * 3)
    p = left_in_step3(r, "hung")
    name = W._loopback_process(p.pid)
    resync(r, [70])
    (tmp_path / "watcher_policies.json").write_text(json.dumps({"step1_loopback": on(min_own_survivors=61)}))
    bar = CTX.Barrier(2)

    def h():
        real, done = W.unfinished_loopback, []

        def both(*a):
            got = real(*a)
            if not done:
                done.append(1); bar.wait(60)
            return got
        W.unfinished_loopback = both
        r.agent.run_pipeline(1, 5, dict(PARAMS), _operator_take_over=name)
        os._exit(0)
    (tmp_path / "halt").unlink(missing_ok=True)
    r.restart()
    ps = [CTX.Process(target=h) for _ in "ab"]
    [x.start() for x in ps]; [x.join(60) for x in ps]
    end(p)
    print(lines(r), r.halted)
    assert [x.exitcode for x in ps] == [0, 0] and len(r.chain()) == 1


@pytest.mark.parametrize("option", [False, True])
def test_limit_three_holds_also_with_the_option(option, tmp_path, monkeypatch):
    """Shipped section, only mode on. Every window fails, every WATCHER is killed, each start is by hand."""
    pol = dict(json.loads((REPO / "watcher_policies.json").read_text())["step1_loopback"])
    assert pol["max_loopbacks"] == 3 and pol["mode"] == "off" and not [k for k in pol if "cool" in k.lower()]
    r = rig(tmp_path, monkeypatch, [0] * 30, step5=[0] * 9, policy={**pol, "mode": "on"})
    for _ in range(7):
        resync(r, [0] * 20)

        def go():
            n = len(r.argv)
            r.child = lambda cmd, step: (Rig.child(r, cmd, step), len(r.argv) - n >= 1 and die())[0]
            r.restart()
            r.agent.run_pipeline(1, 5, dict(PARAMS), **({"_operator_take_over": owner(r)} if option else {}))
            os._exit(0)
        p = CTX.Process(target=go); p.start(); p.join(60)
    print(lines(r), p.exitcode)
    assert len(r.chain()) == 3
    loops = r.loops()
    assert [x["attempt"] for x in loops] == [1, 2, 3]


def test_no_cooldown_between_loop_backs(tmp_path, monkeypatch):
    """Three failing windows in one run are followed by the fourth at once, without a wait of any kind."""
    pol = dict(json.loads((REPO / "watcher_policies.json").read_text())["step1_loopback"], mode="on")
    r = rig(tmp_path, monkeypatch, [0, 0, 0, 60], step5=[0], policy=pol)
    slept = []
    monkeypatch.setattr(W.time, "sleep", slept.append)
    r.run(end=5)
    assert r.steps == [1, 1, 1, 1, 2, 3, 4, 5] and not r.halted and max(slept) <= 1


def test_fact_option_at_step_6_or_switch_off_says_nothing(tmp_path, monkeypatch, caplog):
    r = rig(tmp_path, monkeypatch, [60] * 3, step5=[0] * 3)
    caplog.set_level(logging.DEBUG)
    r.child = lambda cmd, step: subprocess.CompletedProcess(cmd, 1, "", "x")
    caplog.clear()
    take(r, 6, 6)
    assert not [x for x in caplog.records if "take" in x.getMessage().lower()]


# ============================================================ 3: switch off equals main, 20 cases of mine
NAMES = ["cli_run", "cli_option", "cli_option_late", "cli_bad_params", "cli_approve", "cli_approve_option",
         "cli_approve_halted", "cli_explain", "poll_auto", "poll_manual_twice", "poll_word_in_file",
         "poll_fails", "r5_lines_in_log", "r5_lines_start3", "value_error", "approve_start6", "params_none",
         "drop_at_step3", "step5_rc3_twice", "halted_at_start"]
assert len(NAMES) == 20


def act(name, M, m, r, d):
    ag, P = r.agent, dict(PARAMS)
    req = d / "pending_approval.json"
    ag.config.pending_approval_file = str(req)
    m.setattr(M, "WatcherAgent", lambda config: ag)
    m.setattr(M, "datetime", types.SimpleNamespace(
        utcnow=lambda: __import__("datetime").datetime(2026, 1, 1), now=__import__("datetime").datetime.now))

    def cli(*argv):
        m.setattr(sys, "argv", ["watcher_agent.py", *argv])
        M.main()

    def pend(steps, **k):
        req.write_text(json.dumps({"status": "pending", "request_id": "r", "steps_to_run": steps, **k}))

    def mode(**k):
        f = d / "watcher_policies.json"
        f.write_text(json.dumps({**json.loads(f.read_text()), **k}))
    auto = dict(test_mode=True, auto_approve_in_test_mode=True)
    option = [] if M is BASE else ["--take-over-window"]        # main does not know it
    js = json.dumps(P)
    if name == "cli_run":
        cli("--run-pipeline", "--params", js, "--end-step", "5")
    elif name == "cli_option":
        cli("--run-pipeline", "--params", js, "--end-step", "5", *option)
    elif name == "cli_option_late":
        r5_lines(r, d); r.publish(60, 100); Rig.child(r, [], 2)
        cli("--run-pipeline", "--params", js, "--start-step", "3", "--end-step", "5", *option)
    elif name == "cli_bad_params":
        cli("--run-pipeline", "--params", "{", *option)
    elif name.startswith("cli_approve"):
        pend([1, 2, 3])
        if name.endswith("halted"):
            (d / "halt").write_text("operator")
        cli("--approve", *(option if name.endswith("option") else []))
    elif name == "cli_explain":
        r.run(); cli("--explain", "3", *option)
    elif name == "poll_auto":
        mode(**auto); pend([1, 2, 3]); ag._poll_pending_approval(); ag._poll_pending_approval()
    elif name == "poll_manual_twice":
        pend([1, 2, 3]); ag._poll_pending_approval(); ag._poll_pending_approval()
    elif name == "poll_word_in_file":
        mode(**auto); pend([1, 2, 3], take_over_window=True, _operator_take_over=True); ag._poll_pending_approval()
    elif name == "poll_fails":
        mode(**auto); pend([1, 2, 3])
        m.setattr(type(ag), "evaluate_results", lambda *a, **k: 1 / 0); ag._poll_pending_approval()
    elif name == "r5_lines_in_log":
        r5_lines(r, d); r.run(end=5)
    elif name == "r5_lines_start3":
        r5_lines(r, d); r.publish(60, 100); Rig.child(r, [], 2); r.run(start=3, end=5)
    elif name == "value_error":
        m.setattr(type(ag), "execute_decision", lambda *a, **k: (_ for _ in ()).throw(ValueError("x"))); r.run()
    elif name == "approve_start6":
        pend([6]); r.publish(60, 100); cli("--approve")
    elif name == "params_none":
        ag.run_pipeline(1, 2)
    elif name == "drop_at_step3":
        r.own, r.drop_scored = [5], 200; r.run(end=5)
    elif name == "step5_rc3_twice":
        r.step5 = [3, 3]; r.run(end=5); (d / "halt").unlink(); r.run(start=5, end=5)
    elif name == "halted_at_start":
        (d / "halt").write_text("operator"); cli("--run-pipeline", "--params", js, *option)
    else:
        raise RuntimeError(name)


def r5_lines(r, d):
    """Round 5's own kinds of line, as a run with the switch on leaves them, by a living process."""
    w = T.WA._loopback_process(os.getppid())
    recs = [{"action": a, "search_id": r.first.search_id, "watcher": x, "step": 5, "window_kept": False,
             "window": {"end_step": 5, "watcher": x, "root": "q", "step3_counted": True}}
            for a, x in (("window_started", w), ("window_started", w + ":left open"), ("window_failed", w),
                         ("start_refused", w), ("window_settled", w), ("halt_written", w))]
    (d / "watcher_decisions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))


BASE = None


def seen(M, d, mp, caplog, name, pol):
    import sqlite3
    d = d / "run"
    d.mkdir(parents=True)
    r = Rig(M, d, mp, own=[60, 60], policy=None, step5=[0, 0], pins=None)
    (d / "watcher_policies.json").write_text(A5.POL[pol])
    caplog.clear(); caplog.set_level(logging.DEBUG)
    err, out = None, io.StringIO()
    with mp.context() as m, redirect_stdout(out):
        try:
            act(name, M, m, r, d)
        except SystemExit as e:
            err = f"exit {e.code}"
        except Exception as e:
            err = repr(e)
    with sqlite3.connect(f"file:{r.ledger.db_path}?mode=ro", uri=True) as c:
        tabs = [x[0] for x in c.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY 1")]
        db = {t: len(c.execute(f"SELECT * FROM {t}").fetchall()) for t in tabs}
    text = {str(p.relative_to(d)): scrub(re.sub(r'"(timestamp|approved_at)": "[^"]*"', "", p.read_text()), d)
            for p in sorted(d.rglob("*")) if p.is_file() and p.suffix in (".json", ".jsonl") and ".s172" not in str(p)}
    return dict(err=err, argv=scrub(r.argv, d), files=text, texts=scrub(r.texts, d), db=db,
                halt=scrub((d / "halt").read_text(), d) if r.halted else None,
                state=(r.agent.retry_counts, r.agent.current_step, r.agent._pipeline_running),
                logs=[scrub(x.getMessage(), d) for x in caplog.records if "watcher" in x.name.lower()],
                out=scrub(out.getvalue(), d))


@pytest.mark.parametrize("pol", ["off", "shipped"])
@pytest.mark.parametrize("name", NAMES)
def test_off_equals_main(name, pol, tmp_path, monkeypatch, caplog):
    global BASE
    BASE = A5.base()
    a = seen(BASE, tmp_path / "x", monkeypatch, caplog, name, pol)
    b = seen(T.WA, tmp_path / "y", monkeypatch, caplog, name, pol)
    a = json.loads(json.dumps(a, default=str).replace("watcher_agent_base5", "watcher_agent"))
    b = json.loads(json.dumps(b, default=str))
    print(name, pol, "err", a["err"], "children", len(re.findall(r"\(\d, \[", a["argv"])), "log lines", len(a["logs"]))
    for k in a:
        assert a[k] == b[k], (k, [x for x in difflib.ndiff(str(a[k]).split("\\n"), str(b[k]).split("\\n"))
                                  if x[0] in "+-"][:6])


def test_control_the_comparison_sees_the_switch(tmp_path, monkeypatch, caplog):
    """The same comparison with the switch on for the new code must differ."""
    global BASE
    BASE = A5.base()
    a = seen(BASE, tmp_path / "x", monkeypatch, caplog, "cli_run", "off")
    monkeypatch.setitem(A5.POL, "on", json.dumps({"step1_loopback": on()}))
    b = seen(T.WA, tmp_path / "y", monkeypatch, caplog, "cli_run", "on")
    assert a["files"]["watcher_decisions.jsonl"] != b["files"]["watcher_decisions.jsonl"]
