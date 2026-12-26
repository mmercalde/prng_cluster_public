"""B109 round A (row B129 items 3, 5, 6, 8, 9, 10): what a refused start says and does, and which window is
taken up. s704a. The rig is tests/test_watcher_b109_loopback.py's; ported attack tests name their source.

Real run_pipeline, main, decision log and search ledger in a temporary directory; the child process, the
dataset checks and Telegram are stand-ins. Counts are synthetic: nothing here measures hit rate.

ROUND_A_SRC=<another watcher_agent.py> runs the same tests on that source (the base, for the red result).
Completed by s716a after the owner's ruling on P1 to P11: P7 (no look-up before Step 0) and P1, P9 (an idle
WATCHER lets its window go). Item 7 by s719a, in the form of P2 (a): --take-over-window names the process,
`pid:start time`, not the search (advisor 2026-12-23 5:57 PM on conflict C1). Fix round 1 by s727a: B1, G1 and
the six WATCHER faults of G2 in ATTACK_s721a.md. Fix round 2 by s749a: Q1 and Q2 of Beta's review
X-B129-ROUND-A R1 (an approval survives a safety halt before any work; the seven faults of ATTACK_s731a.md)."""
import json
import multiprocessing
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import test_watcher_b109_loopback as T  # noqa: E402
from test_watcher_b109_loopback import (PARAMS, SLEEP, Rig, complete, earlier_files, end, killed_in,  # noqa: E402
                                        left_in_step3, lines, on, resync, sub, switch)

CTX = multiprocessing.get_context("fork")
WATCHER = REPO / "agents" / "watcher_agent.py"
SOURCE = Path(os.environ.get("ROUND_A_SRC", WATCHER)).read_text()
NOTHING = "no step was started, no search closed or opened"


def module(source, name):
    mod = types.ModuleType(name)
    mod.__file__, mod.__package__ = str(WATCHER), "agents"
    sys.modules[name] = mod
    exec(compile(source, name, "exec"), mod.__dict__)
    return mod


LIVE = module(SOURCE, "agents.watcher_agent_round_a") if os.environ.get("ROUND_A_SRC") else T.WA


def rig(W, tmp, mp, own, **kw):
    return Rig(W, tmp, mp, own=own, policy=kw.pop("policy", on()), pins=None, **kw)


def again(r, start=1, end=5, **kw):
    """What one more start (a new WATCHER object, the halt file removed) did."""
    n, c, t = len(r.argv), len(r.chain()), len(r.texts)
    out = r.restart().agent.run_pipeline(start, end, dict(PARAMS), **kw)
    return types.SimpleNamespace(children=r.steps[n:], new=len(r.chain()) - c, halted=r.halted,
                                 texts=r.texts[t:], out=out)


def other(fn):
    """fn(ready) in another process, which then lives on. Returned once `ready` is set."""
    ready = CTX.Event()

    def go():
        try:
            fn(ready)
        finally:
            ready.set()
            [SLEEP(1) for _ in range(120)]
    p = CTX.Process(target=go)
    p.start()
    assert ready.wait(60)
    return p


def hung_in(r, at, last, own):
    """Another WATCHER, at work or hung in Step `at` of a run from 1 to `last`: it has the window."""
    def fn(ready):
        def child(cmd, step):
            if step == at:
                ready.set()
                [SLEEP(1) for _ in range(120)]
            return Rig.child(r, cmd, step)
        r.child = child
        r.run(end=last)
    p = other(fn)
    resync(r, own)
    return p


def log_lines(r, action):
    return [x for x in r.log if x["action"] == action]


def cli(W, r, mp, *argv):
    """The real main(); its exit code."""
    with mp.context() as m:
        m.setattr(W, "WatcherAgent", lambda config: r.agent)
        m.setattr(sys, "argv", ["watcher_agent.py", *argv])
        try:
            W.main()
        except SystemExit as e:
            return e.code
    return 0


def auto_approve(r):
    """The switch on, and test mode, so that the approval poll dispatches."""
    (r.tmp / "watcher_policies.json").write_text(json.dumps(
        {"step1_loopback": on(), "test_mode": True, "auto_approve_in_test_mode": True}))


def ask(r, steps):
    path = r.tmp / "pending_approval.json"
    path.write_text(json.dumps({"status": "pending", "request_id": "r1", "steps_to_run": steps}))
    r.agent.config.pending_approval_file = str(path)
    return path


def search_without_params(W, r):
    """The approval routes give no params: the open search is the one such a run would use."""
    r.ledger.close_search(r.first.search_id, "x")
    final = W._step1_cli_final_params(r.agent, None, None)
    r.first, _ = r.ledger.open_search(
        configuration=W.step1_presented_configuration(final, None), range_start=T.RANGE[0],
        range_end_exclusive=T.RANGE[1], opened_reason="operator", opened_by_ref="t",
        repository_commit="t", dataset={"dataset_version_id": "v1", "dataset_sha256": "d" * 64,
                                        "input_manifest_sha256": "m" * 64, "dataset_lineage_id": "lin"})


def archived(r):
    return [json.loads(p.read_text()) for p in sorted(r.tmp.glob("watcher_requests/archive/*.json"))]


def refused_after_a_loop_back(W, r, mp, start, params=PARAMS, at=1):
    """`start()` begins a run whose Step 1 keeps too few and is looped back. In the second before it notes the
    new search, C starts and has it (attack 6, test_refusal_text_is_true_when_steps_already_ran). `at`: at which
    loop-back."""
    ps, real, agent_class, seen = [], W.notify_telegram, W.WatcherAgent, []

    def notify(t):
        sent = real(t)
        seen.extend(["x"] if "[LOOP-BACK]" in t else [])
        if "[LOOP-BACK]" in t and len(seen) == at:
            def c(ready):
                W.WatcherAgent = agent_class          # cli() has a stand-in there
                W.notify_telegram = real               # this start has its own sender

                def child(cmd, step):
                    ready.set()
                    [SLEEP(1) for _ in range(120)]
                r.child = child
                r.restart().agent.run_pipeline(1, 5, params and dict(params))
            ps.append(other(c))
        return sent
    with mp.context() as m:
        m.setattr(W, "notify_telegram", notify)
        try:
            return start()
        finally:
            [end(p) for p in ps]


# ------------------------------------------------------------------ item 9: the refusal says what was done
def g_text_after_a_loop_back(W, tmp, mp):
    """Attack 6 :186. The run ran Step 1 and replaced a search: the text, the answer and the log line say so."""
    r = rig(W, tmp, mp, [0, 60, 60], step5=[0, 0])
    out = refused_after_a_loop_back(W, r, mp, lambda: r.agent.run_pipeline(1, 5, dict(PARAMS)))
    new = r.chain()[0]
    assert r.steps == [1] and len(r.chain()) == 1 and "START REFUSED" in r.texts[-1] and not r.halted
    line = log_lines(r, "start_refused")[-1]
    for text in (r.texts[-1], out["error"], line["reasoning"]):
        assert NOTHING not in text
        assert "Step 1 ran" in text and r.first.search_id in text and new in text, text
    assert out["loopback_start_refused"] is True and out["success"] is False
    assert out["failed_step"] == 1 and out["return_code"] is None
    assert out["work_done"] == line["work_done"] == {
        "steps": [1], "searches_replaced": [[r.first.search_id, new]]}


def g_step0_is_named(W, tmp, mp):
    """Item 3. The window's owner appears only while Step 0 runs. The refusal at Step 1 names
    Step 0 as done."""
    r = rig(W, tmp, mp, [60, 60], step5=[0])
    (tmp / "data.json").write_text("synthetic")     # Step 0's input
    ps = []

    def child(cmd, step):
        if step == 0:
            r.argv.append((0, list(cmd)))
            ps.append(hung_in(r, 3, 5, [60]))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return Rig.child(r, cmd, step)
    r.child = child
    try:
        out = r.agent.run_pipeline(0, 5, dict(PARAMS))
        assert ps and r.steps == [0] and "START REFUSED" in r.texts[-1], (r.steps, r.texts)
        assert NOTHING not in r.texts[-1] and "Step 0 ran" in r.texts[-1]
        assert out["work_done"] == {"steps": [0], "searches_replaced": []} and out["failed_step"] == 1
    finally:
        [end(p) for p in ps]


def g_no_ownership_check_before_step0(W, tmp, mp):
    """P7: a window that another WATCHER has from the start is not looked up before Step 0. Step 0 runs, the
    refusal comes at Step 1, names Step 0 and is a failed run: exit code 1."""
    r = rig(W, tmp, mp, [60, 60], step5=[0])
    (tmp / "data.json").write_text("synthetic")
    p = hung_in(r, 3, 5, [60])

    def child(cmd, step):
        if step:
            return Rig.child(r, cmd, step)
        assert not log_lines(r, "start_refused") and not r.texts, "looked up before Step 0"
        r.argv.append((0, list(cmd)))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    r.child = child
    try:
        code = cli(W, r.restart(), mp, "--run-pipeline", "--start-step", "0", "--end-step", "5", "--params",
                   json.dumps(PARAMS))
        assert r.steps == [0] and code == 1 and not r.halted, (r.steps, code)
        assert "START REFUSED" in r.texts[-1] and "Step 0 ran" in r.texts[-1] and NOTHING not in r.texts[-1]
    finally:
        end(p)


def g_skipped_step_is_no_work(W, tmp, mp):
    """A step that was skipped as fresh, or blocked before its child was started, is not work."""
    for name, answer in (("skipped", {"success": True, "skipped": True}),
                         ("blocked", {"success": True, "blocked_by": "stub"})):
        r = rig(W, sub(tmp, name), mp, [60, 60], step5=[0])
        p = hung_in(r, 3, 5, [60])
        real = W.WatcherAgent.run_step
        try:
            with mp.context() as m:
                m.setattr(W.WatcherAgent, "run_step", lambda self, step, *a, **k:
                          dict(answer) if step == 0 else real(self, step, *a, **k))
                f = again(r, start=0)
            assert f.children == [] and NOTHING in f.texts[-1] and "work_done" not in f.out, (name, f)
        finally:
            end(p)


# ------------------------------------------------------------------ item 5a: exit code 3 = nothing was done
def g_partial_refusal_exit_and_request(W, tmp, mp):
    """A refusal after work is a failed run on all three routes: exit code 1, the request archived as failed
    with the work in it, and it is not run again."""
    for route in ("--run-pipeline", "--approve", "poll"):
        r = rig(W, sub(tmp, route.strip("-")), mp, [0, 60, 60], step5=[0, 0])
        auto_approve(r)
        req = ask(r, [1, 2, 3])
        argv = [route, "--params", json.dumps(PARAMS)] if route == "--run-pipeline" else [route]
        if route != "--run-pipeline":
            search_without_params(W, r)
        start = r.agent._poll_pending_approval if route == "poll" else lambda: cli(W, r, mp, *argv)
        code = refused_after_a_loop_back(W, r, mp, start, PARAMS if route == "--run-pipeline" else None)
        assert r.steps == [1] and any("START REFUSED" in t for t in r.texts), (route, r.steps, r.texts)
        if route != "poll":
            assert code == 1, (route, code)
        if route == "--run-pipeline":
            assert req.exists()
            continue
        assert not req.exists(), f"{route}: the request would run again"
        done, = archived(r)
        assert done["status"] == ("failed_by_watcher" if route == "poll" else "failed_by_cli")
        assert done["work_done"]["steps"] == [1] and len(done["work_done"]["searches_replaced"]) == 1
        if route == "poll":
            assert "new request is needed" in r.texts[-1] and r.first.search_id in r.texts[-1]
        r.agent._poll_pending_approval()
        assert r.steps == [1], f"{route}: dispatched again"


def g_refusal_before_work_as_before(W, tmp, mp):
    """Control, green on the base as well: nothing done is exit code 3, and the request stays pending."""
    r = rig(W, tmp, mp, [60, 60], step5=[0])
    p = hung_in(r, 3, 5, [60])
    try:
        auto_approve(r)
        r.restart()
        req = ask(r, [1, 2, 3])
        texts = len(r.texts)
        r.agent._poll_pending_approval()
        r.agent._poll_pending_approval()
        assert len(r.texts) == texts + 2 or len(r.texts) == texts + 3     # auto-approved, refused, not done
        assert cli(W, r, mp, "--approve") == 3
        assert cli(W, r, mp, "--run-pipeline", "--params", json.dumps(PARAMS)) == 3
        assert r.steps == [] and json.loads(req.read_text()) == {
            "status": "pending", "request_id": "r1", "steps_to_run": [1, 2, 3]} and not archived(r)
        assert NOTHING in r.texts[-1]
        out = again(r).out
        assert set(out) == {"success", "error", "loopback_start_refused"}
    finally:
        end(p)


# ------------------------------------------------------------------ item 6: never scored is not failed
def unscored(W, d, mp, orphan):
    r = rig(W, d, mp, [60, 60, 60], step5=[0, 0])
    r.publish(60, 100)
    killed_in(r, 1, 5, when="before")
    switch(d, "off")
    r.restart().run(start=2, end=5)
    assert r.steps == [2, 3, 4, 5] and not r.halted
    if orphan:
        r.publish(60, 5000)                     # the Step 1 that outlived its WATCHER ends now
    else:
        r.restart().run(start=1, end=1)         # attack6_aux :88: a person runs Step 1 alone
    complete(r)
    switch(d, "on")
    return r


def g_unscored_window_is_not_replaced(W, tmp, mp):
    """Attack 6 :50 and attack6_aux :88. Steps 2 to 5 passed on older survivors, then Step 1 published 60 own
    ones. None of them is scored: a halt with a text, no new search, no loop-back used."""
    for orphan in (True, False):
        r = unscored(W, sub(tmp, str(orphan)), mp, orphan)
        f = again(r)
        assert not f.new, "a good window was replaced"
        assert f.halted and f.children == [] and not r.loops() and "window_settled" not in lines(r)
        assert "the later steps have no recorded result" in r.log[-1]["reasoning"], r.log[-1]
        assert r.ledger.search_state(r.first.search_id) == "completed"


def g_scored_or_short_window_still_loops(W, tmp, mp):
    """Controls. All own seeds scored: settled. Too few at Step 1 already: a loop-back as before. [B129 round B,
    limit L1] Only one own seed has a scored row: the real Step 3 scores all or fails, so that is an older
    file. A halt, no loop-back (it was one before round B)."""
    for drop in (0, 59):
        r = rig(W, sub(tmp, f"dropped{drop}"), mp, [60, 60], step5=[0] * 3)
        earlier_files(r)
        T.stop_in_step(r, 3, "halt_file")
        r.run(end=5)
        r.child = types.MethodType(Rig.child, r)
        switch(r.tmp, "off")
        r.drop_scored = drop
        r.restart().run(start=3, end=5)
        switch(r.tmp, "on")
        r.drop_scored = 0
        f = again(r)
        assert not f.new and not r.loops() and f.halted == bool(drop), (drop, f)
        assert lines(r).count("window_settled") == (not drop)
        assert not drop or "the later steps have no recorded result" in r.log[-1]["reasoning"]
    r = rig(W, sub(tmp, "short"), mp, [60], step5=[0, 0])
    r.publish(60, 100)
    killed_in(r, 1, 5, when="before")
    switch(r.tmp, "off")
    r.restart().run(start=2, end=5)
    r.publish(0, 5000)
    complete(r)
    switch(r.tmp, "on")
    f = again(r)
    assert f.new == 1 and r.loops()[0]["reasoning"].startswith("Step 1:")


# ------------------------------------------------------------------ item 8: a full disk
def disk_full_at_the_refusal(W, r, ready_file):
    """The disk is full right after window_failed was noted (attack 6 :153)."""
    real = W.WatcherAgent._log_decision

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    def log(self, rec):
        return full() if rec["action"] == "loopback_refused" else real(self, rec)
    W.WatcherAgent._log_decision, W.open_loopback_search = log, full
    try:
        r.run(end=5)
    except OSError:
        ready_file.write_text(r.texts[-1])


def g_full_disk_does_not_block(W, tmp, mp):
    """Attack 6 :153. The process lives on after a full disk. Its text says that the window is then taken up,
    and the next start does so."""
    r = rig(W, tmp, mp, [0, 60], step5=[0])
    p = other(lambda ready: disk_full_at_the_refusal(W, r, tmp / "t"))
    try:
        assert "is then taken up" in (tmp / "t").read_text() and r.halted
        assert lines(r)[-1] == "window_failed"
        resync(r, [60])
        f = again(r)
        assert f.new == 1 and f.children == [1, 2, 3, 4, 5] and not f.halted, f
    finally:
        end(p)


def g_any_doubt_still_refuses(W, tmp, mp):
    """As above, but the lock file is not there, or cannot be read, or its run could not make one: refused,
    as before. A process that hangs while it handles the failed window has the lock: refused too."""
    for how in ("no_file", "unreadable", "never_made", "hung"):
        d = sub(tmp, how)
        r = rig(W, d, mp, [0, 60], step5=[0])
        if how == "never_made":
            (d / "logs").write_text("not a folder")

        def hang(ready):
            def freeze(*a):
                ready.set()
                [SLEEP(1) for _ in range(120)]
            W.open_loopback_search = freeze
            r.run(end=5)
        p = other(hang if how == "hung" else lambda ready: disk_full_at_the_refusal(W, r, d / "t"))
        try:
            locks = list(d.glob("logs/watcher_runs/*.lock"))
            if not hasattr(W, "_loopback_run_lock_path"):
                locks = [d / "none"]                # the base has no such file: a control there
                locks[0].write_text("")
            else:
                assert len(locks) == (how != "never_made"), how
            if how == "no_file":
                locks[0].unlink()
            elif how == "unreadable":
                locks[0].unlink()
                locks[0].mkdir()
            resync(r, [60])
            f = again(r)
            assert f.children == [] and not f.new and "START REFUSED" in f.texts[-1], (how, f)
        finally:
            end(p)


def g_idle_watcher_lets_its_window_go(W, tmp, mp):
    """P1 and P9 (owner 2026-12-22). Attack 6 tests 2 and 5 rest on an idle owner that blocks; that premise is
    gone. A WATCHER whose run was stopped in Step 3 lives on, idle. The next start from Step 1 judges the
    window: too few own survivors is a new search, enough is the halt for a person. A start from Step 3 goes on
    with it, without a person's word. Nothing is refused, and the idle process itself writes nothing more."""
    for own, start in ((60, 1), (60, 3), (0, 1)):
        r = rig(W, sub(tmp, f"{own}{start}"), mp, [60] * 3, step5=[0] * 3)
        earlier_files(r)
        if own:
            p = left_in_step3(r, "idle", done=start == 1)
        else:           # Step 1 kept too few, and the run stopped before it could judge that
            def stopped(ready):
                r.own = [0]

                def child(cmd, step):
                    out = Rig.child(r, cmd, step)
                    complete(r)
                    r.agent.evaluate_results = lambda *a, **k: 1 / 0
                    return out
                r.child = child
                try:
                    r.run(end=5)
                except ZeroDivisionError:
                    pass
            p = other(stopped)
        try:
            idle = W._loopback_process(p.pid)
            before = [x for x in r.log if x.get("watcher") == idle]
            assert before, "harness: the idle process never had the window"
            resync(r, [60] * 2)
            f = again(r, start=start)
            assert not any("START REFUSED" in t for t in f.texts), (own, start, f.texts)
            if start == 3:
                assert f.children == [3, 4, 5] and not f.halted
                assert again(r).children == [1, 2, 3, 4, 5]          # settled: a new window
            elif own:
                assert f.children == [] and f.halted and not f.new
                assert "before it judged" in r.log[-1]["reasoning"]
            else:
                assert f.new == 1 and f.children == [1, 2, 3, 4, 5] and not f.halted, f
            assert [x for x in r.log if x.get("watcher") == idle] == before
        finally:
            end(p)


def g_idle_owner_in_a_new_run_blocks(W, tmp, mp):
    """The same process at work again: its lock is held, so the window it noted now is refused to others."""
    r = rig(W, tmp, mp, [60] * 3, step5=[0] * 2)

    def two_runs(ready):
        n = []

        def child(cmd, step):
            out = Rig.child(r, cmd, step)
            n.append(step)
            if n.count(3) == 1 and step == 3:
                (r.tmp / "halt").write_text("operator stop")
            elif step == 3:
                ready.set()
                [SLEEP(1) for _ in range(120)]
            return out
        r.child = child
        r.run(end=5)
        r.restart()
        r.run(end=5)            # judges its own open window: goes on to a halt or runs again
        r.restart()
        r.run(end=5)
    p = other(two_runs)
    try:
        resync(r, [60])
        if not lines(r).count("window_started") >= 1 or not Path(f"/proc/{p.pid}").exists():
            raise RuntimeError("harness: no window")
        f = again(r)
        assert f.children == [] and "START REFUSED" in f.texts[-1] and str(p.pid) in f.texts[-1], f
    finally:
        end(p)


def g_lock_is_let_go_at_every_end(W, tmp, mp):
    """The lock is held during the run, not by its children, and is free after a normal end, a halt, an
    exception and a take-over that was refused. Files of processes that are gone are removed."""
    if not hasattr(W, "_loopback_run_lock_path"):
        pytest.skip("the base has no lock file")
    me = W._loopback_process(os.getpid())
    probe = ("import fcntl,sys\nf=open(sys.argv[1],'rb')\n"
             "try: fcntl.lockf(f,fcntl.LOCK_SH|fcntl.LOCK_NB); print('free')\nexcept OSError: print('held')")

    def state(d):
        path = W._loopback_run_lock_path(d / "watcher_decisions.jsonl", me)
        return subprocess.run([sys.executable, "-c", probe, str(path)], capture_output=True, text=True).stdout.strip()
    for how in ("end", "halt", "raise"):
        d = sub(tmp, how)
        r = rig(W, d, mp, [60], step5=[0])
        gone = d / "logs" / "watcher_runs" / "1-1.lock"
        gone.parent.mkdir(parents=True)
        gone.write_text("")
        seen, kids = [], []

        def child(cmd, step, r=r, d=d, how=how):
            seen.append(state(d))
            kids.append(subprocess.Popen(["sleep", "30"], start_new_session=True))
            if how == "raise":
                r.agent.evaluate_results = lambda *a, **k: 1 / 0
            return T.crash(cmd, step) if how == "halt" else Rig.child(r, cmd, step)
        r.child = child
        try:
            r.run()
        except ZeroDivisionError:
            assert how == "raise" and state(d) == "free", "held as long as somebody keeps the error"
        try:
            assert set(seen) == {"held"} and state(d) == "free", (how, seen, state(d))
            assert not gone.exists()
        finally:
            for k in kids:
                k.kill()
                k.wait()
    r = rig(W, sub(tmp, "refused"), mp, [60], step5=[0])
    p = hung_in(r, 3, 3, [60])
    try:
        again(r, start=5, _operator_take_over=W._loopback_process(p.pid))
        assert state(r.tmp) == "free"
    finally:
        end(p)


# ------------------------------------------------------------------ item 10: the offer fits the range
def warned(W, mp):
    seen, real = [], W.logger.warning
    mp.setattr(W.logger, "warning", lambda m, *a, **k: (seen.append(m % a if a else m), real(m, *a, **k)))
    return seen


def g_the_offer_fits_a_shorter_window(W, tmp, mp):
    """Attack 6 :311, with a hung owner. The window of a run from 1 to 3: the text offers 2 to 3, and those
    lift the block. A take-over from 4 or 5 is refused before any step. A plain start from 5 runs, with one
    warning. No halt file, no note and no text from it."""
    for start in (2, 3, 4, 5):
        r = rig(W, sub(tmp, str(start)), mp, [60] * 4, step5=[0] * 4)
        earlier_files(r)
        p = hung_in(r, 3, 3, [60] * 3)
        try:
            text = again(r).texts[0]
            assert "--start-step 2 to 3 " in text and "2 to 5" not in text, text
            if start == 5:
                with mp.context() as m:
                    seen, notes = warned(W, m), len(lines(r))
                    f = again(r, start=5)
                assert f.children == [5] and not f.halted and not f.texts and len(lines(r)) == notes + 1
                mine = [x for x in seen if "[B109]" in x]
                assert len(mine) == 1, seen
                mine = mine[0]
                assert r.first.search_id in mine and "does not lift its block" in mine and "2 to 3" in mine
            name = W._loopback_process(p.pid)
            f = again(r, start=start, _operator_take_over=name)
            if start > 3:
                assert f.children == [] and not f.halted and "START REFUSED" in f.texts[0], f
                assert "--start-step 2 to 3" in f.texts[0] and f"process {p.pid}" in f.texts[0]
                assert f.out["loopback_start_refused"] and "work_done" not in f.out
                assert cli(W, r.restart(), mp, "--run-pipeline", "--start-step", str(start), "--end-step", "5",
                           "--params", json.dumps(PARAMS), "--take-over-window", name) == 3
                assert "START REFUSED" in again(r).texts[0]         # nothing was taken
            else:
                assert f.children == list(range(start, 6)), f
                assert not any("START REFUSED" in t for t in again(r).texts)
        finally:
            end(p)


def g_the_offer_for_other_ranges(W, tmp, mp):
    """Windows that end at Step 1, 2 or 6, and a failed window (any start from 2 to 5, as before)."""
    for last, want in ((1, None), (2, "--start-step 2 "), (6, "--start-step 2 to 5 ")):
        r = rig(W, sub(tmp, str(last)), mp, [60] * 2, step5=[0])
        p = hung_in(r, 1, last, [60])
        try:
            text = again(r).texts[0]
            assert "--take-over-window" in text
            assert want in text if want else "--start-step" not in text, text
        finally:
            end(p)
    r = rig(W, sub(tmp, "failed"), mp, [0, 60], step5=[0])
    earlier_files(r)

    def hang(ready):
        def freeze(*a):
            ready.set()
            [SLEEP(1) for _ in range(120)]
        W.open_loopback_search = freeze
        r.run(end=3)
    real = W.open_loopback_search
    p = other(hang)
    try:
        assert W.open_loopback_search is real
        resync(r, [60])
        assert "--start-step 2 to 5 " in again(r).texts[0]
        assert again(r, start=5, _operator_take_over=W._loopback_process(p.pid)).children == [5]
        assert again(r).new == 1
    finally:
        end(p)


# ------------------------------------------------------------------ item 7: a take-over names the process
def notes(r):
    return [x for x in lines(r) if x in ("window_started", "window_failed", "window_settled")]


def frozen_with_a_failed_window(W, r):
    """Another WATCHER hangs while it deals with a failed window."""
    earlier_files(r)

    def hang(ready):
        def freeze(*a):
            ready.set()
            [SLEEP(1) for _ in range(120)]
        W.open_loopback_search = freeze     # in the other process only
        r.run(end=5)
    p = other(hang)
    resync(r, [60])
    return p


def refused_naming(f, name, before, r):
    """Refused before any step; the text gives the present owner's command; nothing was noted or taken."""
    assert f.children == [] and not f.halted and f.new == 0, f
    assert f.out["loopback_start_refused"] and "work_done" not in f.out and name in f.out["error"], f.out
    assert "START REFUSED" in f.texts[0] and f"--run-pipeline --take-over-window {name} (the" in f.texts[0], f.texts
    assert notes(r) == before, lines(r)


def g_only_the_named_process(W, tmp, mp):
    """Faults: a wrong pid, a right pid with another start time, the pid alone, no name, yes/no as before.
    Each from Step 1 and from Step 3, on a started and on a failed window. Then the right name takes it."""
    for kind in ("started", "failed"):
        for start in (1, 3):
            r = rig(W, sub(tmp, f"{kind}{start}"), mp, [60 if kind == "started" else 0, 60, 60], step5=[0] * 3)
            p = hung_in(r, 3, 5, [60] * 2) if kind == "started" else frozen_with_a_failed_window(W, r)
            try:
                name, before = W._loopback_process(p.pid), notes(r)
                pid, _, born = name.partition(":")
                for wrong in (f"{os.getppid()}:{born}", W._loopback_process(os.getppid()), f"{pid}:{int(born) + 1}",
                              pid, "", True):
                    refused_naming(again(r, start=start, _operator_take_over=wrong), name, before, r)
                assert cli(W, r.restart(), mp, "--run-pipeline", "--start-step", str(start), "--end-step", "5",
                           "--params", json.dumps(PARAMS), "--take-over-window", f"{pid}:1") == 3
                assert notes(r) == before and r.steps == [], r.steps
                f = again(r, start=start, _operator_take_over=name)
                assert not any("START REFUSED" in t for t in f.texts) and len(notes(r)) > len(before), f
                assert not any("START REFUSED" in t for t in again(r).texts), "the block is lifted"
            finally:
                end(p)


def g_dead_process_then_another_owner(W, tmp, mp):
    """Attack 6 :284. The refusal names P. P ends and D, at work, takes the window: P's name does not take it
    from D. Before D came, nobody had it: P's name changes nothing, the run is an ordinary start."""
    for start in (1, 3):
        r = rig(W, sub(tmp, str(start)), mp, [60] * 4, step5=[0] * 4)
        p = hung_in(r, 3, 5, [60] * 3)
        name = W._loopback_process(p.pid)
        assert f"process {p.pid} " in again(r).texts[0]
        end(p)

        def d(ready, r=r):
            def child(cmd, step):
                if step == 4:
                    ready.set()
                    [SLEEP(1) for _ in range(120)]
                return Rig.child(r, cmd, step)
            r.child = child
            r.restart().run(start=3, end=5)
        q = other(d)
        try:
            resync(r, [60] * 2)
            refused_naming(again(r, start=start, _operator_take_over=name), W._loopback_process(q.pid), notes(r), r)
        finally:
            end(q)


def g_nobody_has_the_window(W, tmp, mp):
    """The owner is dead, or its pid was used again by a process that runs, or there is no window at all: with
    any name the start does what it does without one."""
    for how in ("dead", "reused", "none"):
        for start in (1, 3):
            seen = []
            for k in range(4):
                r = rig(W, sub(tmp, f"{how}{start}{k}"), mp, [60] * 3, step5=[0] * 3)
                live = subprocess.Popen(["sleep", "60"])
                try:
                    owner = "1:1"
                    if how == "none":
                        earlier_files(r)
                    if how != "none":
                        p = hung_in(r, 3, 5, [60] * 2)
                        owner = W._loopback_process(p.pid)
                        end(p)
                    if how == "reused":         # the note names an earlier process that had this pid
                        owner = f"{live.pid}:1"
                        w = r.restart().agent
                        w._lb_writer, w._step1_search_id = owner, r.first.search_id
                        w._loopback_take_over(W.unfinished_loopback("watcher_decisions.jsonl", r.first.search_id))
                    name = (None, owner, W._loopback_process(live.pid), "")[k]
                    f = again(r, start=start, **({} if name is None else {"_operator_take_over": name}))
                    seen.append((f.children, f.halted, f.new, len(f.texts), notes(r)))
                    assert not any("START REFUSED" in t for t in f.texts), (how, start, k, f.texts)
                finally:
                    live.kill()
                    live.wait()
            assert seen[1:] == seen[:1] * 3, (how, start, seen)
            assert (how != "none" and start == 1) or seen[0][0] == list(range(start, 6)), seen


def g_without_the_option(W, tmp, mp):
    """A WATCHER at work has the window and no option is given. From Step 1: refused, exit 3. From Step 3: the
    run goes on, as before, and does not take the window."""
    r = rig(W, tmp, mp, [60] * 3, step5=[0] * 3)
    p = hung_in(r, 3, 5, [60] * 2)
    try:
        name, before = W._loopback_process(p.pid), notes(r)
        refused_naming(again(r), name, before, r)
        assert cli(W, r.restart(), mp, "--run-pipeline", "--end-step", "5", "--params", json.dumps(PARAMS)) == 3
        f = again(r, start=3)
        assert f.children == [3, 4, 5] and not f.halted and notes(r) == before, f
        refused_naming(again(r), name, before, r)
    finally:
        end(p)


def g_two_with_the_same_name_at_once(W, tmp, mp):
    """Two persons give the same, right name at the same moment. Both have read that P has the window; one gets
    it, the other is refused and is told the new owner."""
    r = rig(W, tmp, mp, [60] * 3, step5=[0] * 3)
    p = hung_in(r, 3, 5, [60] * 2)
    name, bar, real = W._loopback_process(p.pid), CTX.Barrier(2), W.unfinished_loopback
    r.restart()
    before = len(notes(r))

    def go(ready):
        calls = []

        def slow(*a):
            got = real(*a)
            calls.append(1)
            bar.wait(60) if len(calls) == 1 else SLEEP(0.5)
            return got
        W.unfinished_loopback, W.time.sleep = slow, SLEEP       # the waiting for the turn is real here

        def child(cmd, step):
            ready.set()
            [SLEEP(1) for _ in range(120)]
        r.child = child
        out = r.agent.run_pipeline(3, 5, dict(PARAMS), _operator_take_over=name)
        (r.tmp / f"refused_{os.getpid()}").write_text(json.dumps(out))
    ready = [CTX.Event(), CTX.Event()]

    def body(k):
        try:
            go(ready[k])
        finally:
            ready[k].set()
            [SLEEP(1) for _ in range(120)]
    ps = [CTX.Process(target=body, args=(k,)) for k in (0, 1)]
    try:
        [x.start() for x in ps]
        assert all(e.wait(60) for e in ready)
        refused = {x.name.rpartition("_")[2]: json.loads(x.read_text()) for x in r.tmp.glob("refused_*")}
        assert len(refused) == 1 and len(notes(r)) == before + 1, (refused, notes(r))
        winner, = [x for x in ps if str(x.pid) not in refused]
        out, = refused.values()
        assert out["loopback_start_refused"] and W._loopback_process(winner.pid) in out["error"], out
    finally:
        [end(x) for x in (*ps, p)]


def g_take_over_that_cannot_be_noted(W, tmp, mp):
    """The note cannot be written, or another take-over does not end: refused, no step, no halt file."""
    for how in ("disk", "lock"):
        r = rig(W, sub(tmp, how), mp, [60] * 3, step5=[0] * 3)
        p = hung_in(r, 3, 5, [60] * 2)
        try:
            name, before = W._loopback_process(p.pid), notes(r)
            for start in (1, 3):
                with mp.context() as m:
                    def fail(*a, how=how, **k):
                        raise OSError(28, "No space left") if how == "disk" else W.LoopbackError("not free")
                    m.setattr(W.WatcherAgent, "_loopback_take_over", fail) if how == "disk" else m.setattr(
                        W, "_loopback_one_take_over", fail)
                    f = again(r, start=start, _operator_take_over=name)
                refused_naming(f, name, before, r)
                assert "could not be noted" in f.out["error"] and "not the process" not in f.out["error"]
        finally:
            end(p)


def g_the_name_is_the_process_not_the_search(W, tmp, mp):
    """The ruling on C1 (P2 (a)): the same living process now has the window of another search. Its name still
    takes that window."""
    r = rig(W, tmp, mp, [60] * 3, step5=[0] * 3)
    p = hung_in(r, 3, 5, [60] * 2)
    try:
        name, old = W._loopback_process(p.pid), r.first
        window = W.unfinished_loopback("watcher_decisions.jsonl", old.search_id)
        r.ledger.close_search(old.search_id, "x")
        r.first, _ = r.ledger.open_search(
            configuration=old.configuration(), range_start=T.RANGE[0], range_end_exclusive=T.RANGE[1],
            opened_reason="operator", opened_by_ref="t2", repository_commit="t", repeat_of=old.search_id,
            dataset={k: getattr(old, k) for k in ("dataset_version_id", "dataset_sha256", "input_manifest_sha256",
                                                  "dataset_lineage_id")})
        assert r.first.search_id != old.search_id
        w = r.restart().agent
        w._lb_writer, w._step1_search_id = name, r.first.search_id
        w._log_window("window_started", 1, None, {
            "why": "Step 1 is about to run", "end_step": 5, "watcher": name,
            "before_generation_id": window["before_generation_id"]})
        assert "START REFUSED" in again(r).texts[0]
        f = again(r, start=3, _operator_take_over=name)
        assert f.children == [3, 4, 5] and not f.texts and not f.halted, f
        assert log_lines(r, "window_started")[-1]["search_id"] == r.first.search_id
    finally:
        end(p)


# ------------------------------------------------------------------ fix round 1 (s727a): ATTACK_s721a.md
def at_first_look(W, m, action):
    """`action` once, right after the first read of the window: before the claim reads it again."""
    real, n = W.unfinished_loopback, []

    def look(*a):
        got = real(*a)
        n.append(1)
        if len(n) == 1:
            action()
        return got
    m.setattr(W, "unfinished_loopback", look)


def g_owner_halts_before_the_claim(W, tmp, mp):
    """B1, one start (s721a's probe_fourth.py). The named owner halts for a person between the first look and the
    claim: no step runs, the halt file keeps its text, the closed window gets no new note, exit 1 as on the base."""
    for start in (1, 3):
        r = rig(W, sub(tmp, str(start)), mp, [60] * 3, step5=[0] * 3)
        p = hung_in(r, 3, 5, [60] * 2)
        name = W._loopback_process(p.pid)

        def halts(r=r, name=name):
            (r.tmp / "halt").write_text("the owner stopped at Step 3")
            with open(r.tmp / "watcher_decisions.jsonl", "a") as f:
                f.write(json.dumps({"step": 3, "action": "halt_written", "search_id": r.first.search_id,
                                    "watcher": name, "window_kept": False}) + "\n")
        try:
            r.restart()
            before = notes(r)
            with mp.context() as m:
                at_first_look(W, m, halts)
                code = cli(W, r, m, "--run-pipeline", "--start-step", str(start), "--end-step", "5", "--params",
                           json.dumps(PARAMS), "--take-over-window", name)
            assert r.steps == [] and code == 1, (start, r.steps, code)
            assert (r.tmp / "halt").read_text() == "the owner stopped at Step 3" and notes(r) == before, notes(r)
        finally:
            end(p)


def g_first_of_two_halts_before_the_second_claims(W, tmp, mp):
    """B1, two starts (s721a's probe_third.py). Both have read that P has the window. The first takes it and halts
    for a person; then the second claims it: it runs no step beside that halt file."""
    r = rig(W, tmp, mp, [60] * 3, step5=[0] * 3)
    p = hung_in(r, 3, 5, [60] * 2)
    name, bar, real, first_done = W._loopback_process(p.pid), CTX.Barrier(2), W.unfinished_loopback, CTX.Event()
    r.restart()

    def go(k):
        calls = []

        def look(*a):
            got = real(*a)
            calls.append(1)
            if len(calls) == 1:
                bar.wait(60)
                assert k == 0 or first_done.wait(60)
            return got
        W.unfinished_loopback = look
        out = r.agent.run_pipeline(1, 5, dict(PARAMS), _operator_take_over=name)
        (r.tmp / f"out_{k}").write_text(json.dumps([r.steps, r.halted, out]))
        first_done.set()
        os._exit(0)
    ps = [CTX.Process(target=go, args=(k,)) for k in (0, 1)]
    try:
        [x.start() for x in ps]
        [x.join(60) for x in ps]
        one, two = (json.loads((r.tmp / f"out_{k}").read_text()) for k in (0, 1))
        assert one[:2] == two[:2] == [[], True], (one, two)
        assert two[2] == {"success": False, "blocked_by": "safety_halt", "safety_start_blocked": True,
                          "error": "Step 1 was not started: stopped by the halt file"}, two
    finally:
        [end(x) for x in (*ps, p)]


def g_look_up_that_fails_with_the_option(W, tmp, mp):
    """G1. From Steps 2 to 5 the window cannot be looked up. With the option, in any form: refused, exit 3, no
    step, no halt file, the reason named. Without it the run goes on as on the base. A failure after the look-up,
    when nobody running has the window, stops no run either."""
    def broken(*a, **k):
        raise OSError(5, "I/O error")
    r = rig(W, tmp, mp, [60], step5=[0] * 9)
    earlier_files(r)
    p = hung_in(r, 3, 5, [60])
    try:
        name, before = W._loopback_process(p.pid), notes(r)
        for where, what in ((W, "unfinished_loopback"), (W.WatcherAgent, "_loopback_selected")):
            for start in (2, 3, 4, 5):
                with mp.context() as m:
                    m.setattr(where, what, broken)
                    for given in (name, "", None):
                        n, t = len(r.steps), len(r.texts)
                        option = ["--take-over-window", *([given] if given else [])] if given is not None else []
                        code = cli(W, r.restart(), m, "--run-pipeline", "--start-step", str(start), "--end-step",
                                   "5", "--params", json.dumps(PARAMS), *option)
                        if given is None:
                            assert code == 0 and r.steps[n:] == list(range(start, 6)) and not r.halted, (code, r.steps)
                            continue
                        assert code == 3 and r.steps[n:] == [] and not r.halted, (what, start, given, code)
                        text, = r.texts[t:]
                        line = log_lines(r, "start_refused")[-1]["reasoning"]
                        for x in (text, line):
                            assert "could not be looked up" in x and "I/O error" in x, x
                        assert "START REFUSED" in text and NOTHING in text and "None" not in text, text
        assert notes(r) == before
    finally:
        end(p)
    with mp.context() as m:
        m.setattr(W, "read_current_generation", broken)
        f = again(r, start=3, _operator_take_over=name)
        assert f.children == [3, 4, 5] and not f.halted and not f.texts, f


HOLDER = ("import fcntl,sys,time\nf=open(sys.argv[1],'ab')\nfcntl.lockf(f,fcntl.LOCK_EX)\nprint('up',flush=True)\n"
          "time.sleep(60)")


def lock_held_by_another(W, d):
    """A process that has this process's lock file, as one that looks at it."""
    path = W._loopback_run_lock_path(d / "watcher_decisions.jsonl", W._loopback_process(os.getpid()))
    path.parent.mkdir(parents=True, exist_ok=True)
    h = subprocess.Popen([sys.executable, "-c", HOLDER, str(path)], stdout=subprocess.PIPE, text=True)
    assert h.stdout.readline() == "up\n"
    return h, path


def let_go(h):
    h.kill()
    h.wait()
    h.stdout.close()


def g_run_without_its_lock_still_blocks(W, tmp, mp):
    """W2. A run that could not get its lock leaves no lock file: a free one would say that it has ended. It is at
    work in Step 3, so another start is refused."""
    r = rig(W, tmp, mp, [60] * 3, step5=[0] * 3)

    def no_lock(ready):
        h, path = lock_held_by_another(W, r.tmp)

        def child(cmd, step):
            if step == 1:
                let_go(h)
            if step == 3:
                (r.tmp / "lock_file_there").write_text(str(path.exists()))
                ready.set()
                [SLEEP(1) for _ in range(120)]
            return Rig.child(r, cmd, step)
        r.child = child
        r.run(end=5)
    p = other(no_lock)
    try:
        assert (r.tmp / "lock_file_there").exists(), "harness: Step 3 was not reached"
        resync(r, [60] * 2)
        f = again(r)
        assert f.children == [] and "START REFUSED" in f.texts[0] and str(p.pid) in f.texts[0], f
        assert (r.tmp / "lock_file_there").read_text() == "False"
    finally:
        end(p)


def g_lock_is_tried_again(W, tmp, mp):
    """W3. Another start looks at the lock in the instant this run begins: the run waits, then has it, and lets it
    go at its end."""
    r = rig(W, tmp, mp, [60], step5=[0])
    h, path = lock_held_by_another(W, r.tmp)
    probe = ("import fcntl,sys\nf=open(sys.argv[1],'rb')\n"
             "try: fcntl.lockf(f,fcntl.LOCK_SH|fcntl.LOCK_NB); print('free')\nexcept OSError: print('held')")
    seen = []

    def state():
        return subprocess.run([sys.executable, "-c", probe, str(path)], capture_output=True, text=True).stdout.strip()

    def child(cmd, step):
        seen.append(state())
        return Rig.child(r, cmd, step)
    r.child = child
    try:
        with mp.context() as m:
            m.setattr(W.time, "sleep", lambda s: h.poll() is None and let_go(h))
            r.run(end=5)
        assert r.steps == [1, 2, 3, 4, 5] and set(seen) == {"held"} and state() == "free", (seen, state())
    finally:
        if h.poll() is None:
            let_go(h)


def g_survivor_file_is_checked_by_hash(W, tmp, mp):
    """W6. The survivor file is replaced after it was counted: whether the window was scored is not read from a
    file that is not the sidecar's. A halt whose reason names the hash, no new search."""
    import numpy as np
    r = unscored(W, tmp, mp, True)
    npz, real = Path(".s172_accumulator/current/bidirectional_survivors_binary.npz"), W.count_own_survivors

    def count(*a):
        got = real(*a)
        np.savez(npz, seeds=np.arange(5000, 5060, dtype="uint32"))
        return got
    with mp.context() as m:
        m.setattr(W, "count_own_survivors", count)
        f = again(r)
    assert f.halted and f.children == [] and not f.new, f
    why = r.log[-1]["reasoning"]
    assert "could not be counted" in why and "is not the sidecar's" in why, why


def g_step_run_twice_is_named_once(W, tmp, mp):
    """W7. Two loop-backs, so Step 1 ran twice before the refusal: the text says that Step 1 ran."""
    r = rig(W, tmp, mp, [0, 0, 60, 60], step5=[0, 0])
    out = refused_after_a_loop_back(W, r, mp, lambda: r.agent.run_pipeline(1, 5, dict(PARAMS)), at=2)
    assert r.steps == [1, 1] and "START REFUSED" in r.texts[-1] and out["work_done"]["steps"] == [1, 1], r.steps
    assert "this run did work: Step 1 ran; Step 1 search " in out["error"], out["error"]


def g_name_is_for_the_first_window_only(W, tmp, mp):
    """W11. The run takes P's failed window by name and loops back. P then has the window of the new search: a
    person gave the name for the window found at the start, so this one is refused."""
    r = rig(W, tmp, mp, [0, 60, 60], step5=[0] * 3)
    p = frozen_with_a_failed_window(W, r)
    name, real = W._loopback_process(p.pid), W.notify_telegram

    def notify(t):
        sent = real(t)
        if "[LOOP-BACK]" in t:
            w = W.WatcherAgent(r.agent.config)
            w._lb_writer, w._step1_search_id = name, r.chain()[0]
            gen = W.read_current_generation()
            w._log_window("window_started", 1, None, {
                "why": "Step 1 is about to run", "end_step": 5, "watcher": name,
                "before_generation_id": gen and gen["sidecar"]["generation_id"]})
        return sent
    try:
        with mp.context() as m:
            m.setattr(W, "notify_telegram", notify)
            f = again(r, _operator_take_over=name)
        assert f.new == 1 and f.children == [], f
        assert f.out.get("loopback_start_refused") and name in f.out["error"], f.out
        assert log_lines(r, "window_started")[-1]["watcher"] == name, "taken"
    finally:
        end(p)


def g_a_wrong_name_is_told(W, tmp, mp):
    """W13. A name that is not the owner's, or none: the text says so, and does not say that the note failed."""
    r = rig(W, tmp, mp, [60] * 3, step5=[0] * 3)
    p = hung_in(r, 3, 5, [60] * 2)
    try:
        for start in (1, 3):
            for wrong, told in ((f"{p.pid}:1", f"{p.pid}:1"), ("", "no name")):
                f = again(r, start=start, _operator_take_over=wrong)
                for x in (f.texts[0], f.out["error"]):
                    assert f"This run was given {told}: that is not the process that has the window" in x, x
                    assert "could not be noted" not in x, x
    finally:
        end(p)


# ------------------------------------------------------------------ fix round 2 (s749a): Beta X-B129-ROUND-A R1
def when(W, m, ready, action):
    """`action` once, right after the first read of the window for which ready() holds."""
    real, done = W.unfinished_loopback, []

    def look(*a):
        got = real(*a)
        if not done and ready():
            done.append(1)
            action()
        return got
    m.setattr(W, "unfinished_loopback", look)


def halt_by_a_person(r):
    (r.tmp / "halt").write_text("a person stopped it")


def stopped_request(W, d, mp, route, stop, steps=(1, 2, 3), own=(60,), step0=None, prepare=None,
                    ready=lambda r: True):
    """An approved request, dispatched on `route` and stopped by `stop`: "top" (the safety check is false at the
    top of the loop), "file" (halt file) or "check" (safety check false, no file), the last two right after the
    read of the window. `step0`: "ran" or "skipped". Returns the rig, the request and what the caller saw."""
    r = rig(W, d, mp, list(own), step5=[0])
    auto_approve(r)
    search_without_params(W, r)
    (d / "data.json").write_text("synthetic")                # Step 0's input
    if prepare:
        prepare(r)
    r.restart()
    child = r.child

    def with_step0(cmd, step):
        if step:
            return child(cmd, step)
        r.argv.append((0, list(cmd)))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    r.child, r.skip0, r.told = with_step0, step0 == "skipped", len(r.texts)
    req, printed = ask(r, list(steps)), []
    with mp.context() as m:
        skip_step0(W, m, r)
        m.setattr(W, "print", lambda *a, **k: printed.append(" ".join(map(str, a))), raising=False)
        if stop == "top":
            safe = iter([True])
            m.setattr(W, "check_safety", lambda: next(safe, False))
        else:
            when(W, m, lambda: ready(r), (lambda: halt_by_a_person(r)) if stop == "file" else
                 (lambda: m.setattr(W, "check_safety", lambda: False)))
        code = r.agent._poll_pending_approval() if route == "poll" else cli(W, r, m, "--approve")
    return r, req, code, "\n".join(printed)


def skip_step0(W, m, r):
    real = W.WatcherAgent.run_step
    m.setattr(W.WatcherAgent, "run_step", lambda self, step, *a, **k: {"success": True, "skipped": True}
              if step == 0 and r.skip0 else real(self, step, *a, **k))


def dispatch(W, r, mp, route):
    """The block is lifted; the same request once more, by a new WATCHER."""
    r.restart()
    with mp.context() as m:
        skip_step0(W, m, r)
        return r.agent._poll_pending_approval() if route == "poll" else cli(W, r, m, "--approve")


def g_a_stop_before_any_work_keeps_the_approval(W, tmp, mp):
    """Beta Q1, the table's stops without work, on both approval routes: no child, --approve exits 4 and says why,
    the request is byte for byte what it was, nothing is archived and no failure notice goes out. After the block
    is lifted one retry does the work once. A Step 0 that was skipped as fresh is no work (P8)."""
    done = [1, 2, 3]
    for name, stop, kw, after in (
            ("top", "top", {}, done), ("file", "file", {}, done), ("check", "check", {}, done),
            ("complete", "file", {"prepare": complete}, []),      # nothing to search: the retry runs no step
            ("skipped_step_0", "file", {"steps": (0, 1, 2, 3), "step0": "skipped"}, done)):
        for route in ("approve", "poll"):
            at = (name, route)
            r, req, code, out = stopped_request(W, sub(tmp, f"{name}_{route}"), mp, route, stop, **kw)
            assert r.steps == [] and code == (True if route == "poll" else 4), (at, r.steps, code)
            assert json.loads(req.read_text()) == {"status": "pending", "request_id": "r1",
                                                   "steps_to_run": list(kw.get("steps", done))}, at
            assert not archived(r) and not any("Pipeline failed" in t for t in r.texts[r.told:]), (at, r.texts)
            if route == "approve":
                why = {"top": "Pipeline blocked by safety halt", "check": "safety check"}.get(stop, "stopped by the halt file")
                assert "NOT RUN: " in out and why in out and "The request stays pending." in out, (at, out)
            dispatch(W, r, mp, route)
            assert r.steps == after and not req.exists() and len(archived(r)) == 1, (at, r.steps)
            if after:
                assert archived(r)[0]["status"] == ("completed_by_watcher" if route == "poll" else "completed_by_cli")
            r.agent._poll_pending_approval()
            assert r.steps == after, (at, "ran twice")


def g_a_stop_after_work_archives_the_request(W, tmp, mp):
    """Beta Q1, the other half, unchanged: a halt after an executed Step 0, after an executed Step 1 whose search was
    replaced, or after a replaced search alone is a failed run: exit 1, archived as failed, and not run again."""
    def short_window_of_a_dead_watcher(r):
        def dies():
            def child(cmd, step):
                Rig.child(r, cmd, step)
                os._exit(0)                                  # Step 1 published too few, nobody judged it
            r.child = child
            r.agent.run_pipeline(1, 3)
        p = CTX.Process(target=dies)
        p.start()
        p.join(60)
        assert not p.is_alive() and notes(r) == ["window_started"], "harness"
        resync(r, [60])
    for name, ran, replaced, kw in (
            ("step_0", [0], 0, {"steps": (0, 1, 2, 3), "step0": "ran"}),
            ("step_1", [1], 1, {"own": (0, 60), "ready": lambda r: bool(r.chain())}),
            ("search", [], 1, {"own": (0,), "prepare": short_window_of_a_dead_watcher,
                               "ready": lambda r: bool(r.chain())})):
        for route in ("approve", "poll"):
            at = (name, route)
            r, req, code, out = stopped_request(W, sub(tmp, f"{name}_{route}"), mp, route, "file", **kw)
            assert r.steps == ran and len(r.chain()) == replaced and r.halted, (at, r.steps, r.chain())
            assert code == (True if route == "poll" else 1) and not req.exists(), (at, code)
            assert [x["status"] for x in archived(r)] == [
                "failed_by_watcher" if route == "poll" else "failed_by_cli"], at
            assert "stays pending" not in out, (at, out)
            if route == "poll":
                assert "Pipeline failed for approved request r1" in r.texts[-1], (at, r.texts)
            r.restart().agent._poll_pending_approval()
            assert r.steps == ran, (at, "ran again")


def direct(W, r, mp, action):
    """The direct command, Steps 1 to 3, no take-over option; `action` right after the first read of the window."""
    n, t = len(r.steps), len(r.texts)
    with mp.context() as m:
        at_first_look(W, m, lambda: action(m))
        code = cli(W, r, m, "--run-pipeline", "--end-step", "3", "--params", json.dumps(PARAMS))
    return code, r.steps[n:], r.texts[t:]


def g_shutdown_before_step1(W, tmp, mp):
    """Beta Q2, F2 and F4: a shutdown request after the first look. No child, exit 0, no note, no text."""
    r = rig(W, tmp, mp, [60])
    code, ran, texts = direct(W, r, mp, lambda m: setattr(r.agent, "_pipeline_running", False))
    assert ran == [] and code == 0 and not r.halted and not texts, (code, ran, texts)
    assert not (tmp / "watcher_decisions.jsonl").exists() or notes(r) == []


def g_failed_safety_check_before_step1(W, tmp, mp):
    """Beta Q2, F3: too little disk or memory after the first look, no halt file. No child, exit 1."""
    r = rig(W, tmp, mp, [60])
    code, ran, _ = direct(W, r, mp, lambda m: m.setattr(W, "check_safety", lambda: False))
    assert ran == [] and code == 1 and not r.halted, (code, ran)


def g_halt_before_an_ordinary_start(W, tmp, mp):
    """Beta Q2, F5: no other WATCHER, no option; a person's halt after the first look. No child, exit 1."""
    r = rig(W, tmp, mp, [60])
    code, ran, _ = direct(W, r, mp, lambda m: halt_by_a_person(r))
    assert ran == [] and code == 1 and (tmp / "halt").read_text() == "a person stopped it", (code, ran)


def g_a_running_owner_is_named_beside_a_halt(W, tmp, mp):
    """Beta Q2, F6: another WATCHER is at work in the window and a halt file appears: still the refusal, exit 3,
    with its log line and its one text."""
    r = rig(W, tmp, mp, [60] * 2, step5=[0])
    p = hung_in(r, 3, 5, [60])
    try:
        code, ran, texts = direct(W, r.restart(), mp, lambda m: halt_by_a_person(r))
        assert ran == [] and code == 3, (code, ran)
        assert len(log_lines(r, "start_refused")) == 1 and len(texts) == 1 and "START REFUSED" in texts[0], texts
    finally:
        end(p)


def g_halt_with_a_complete_search(W, tmp, mp):
    """Beta Q2, F9: the search is complete and a halt file appears. No child, exit 1."""
    r = rig(W, tmp, mp, [60])
    complete(r)
    code, ran, _ = direct(W, r, mp, lambda m: halt_by_a_person(r))
    assert ran == [] and code == 1, (code, ran)


def g_a_dead_owners_window_is_judged_beside_a_halt(W, tmp, mp):
    """Beta Q2, F10: the window's WATCHER died right after its Step 1. A halt file appears: exit 1, no child, and the
    window's two records are written."""
    r = rig(W, tmp, mp, [60] * 2)
    killed_in(r, 1, 3)
    resync(r, [60])
    before = lines(r)
    code, ran, _ = direct(W, r.restart(), mp, lambda m: halt_by_a_person(r))
    assert ran == [] and code == 1, (code, ran)
    new = lines(r)[len(before):]
    assert new.count("window_failed") == 1 and new.count("loopback_skipped_stop") == 1, new


# ------------------------------------------------------------------ switch off
def facts(W, d, mp, policy, route, capsys):
    """Everything one invocation did with this policy text, in a form that two sources can be compared by."""
    import re
    r = rig(W, d, mp, [0], policy=None)
    if route in ("approve", "poll", "halted"):
        search_without_params(W, r)
    if policy is not None:
        (d / "watcher_policies.json").write_text(policy)
    notes = [json.dumps({"step": 1, "action": "window_started", "search_id": r.first.search_id})]
    (d / "watcher_decisions.jsonl").write_text(notes[0] + "\n")
    seen = []
    with mp.context() as m:
        for level in ("info", "warning", "error"):
            m.setattr(W.logger, level, lambda x, *a, level=level, **k: seen.append((level, x % a if a else x)))
        capsys.readouterr()
        req = ask(r, [1, 2, 3])
        if route == "poll":
            code = r.agent._poll_pending_approval()
        elif route == "halted":
            (d / "halt").write_text("x")
            code = cli(W, r, m, "--approve")
        else:
            if route == "failing":
                r.child = T.crash
            argv = ["--approve"] if route == "approve" else [
                "--run-pipeline", "--end-step", "3", "--params", json.dumps(PARAMS)]
            code = cli(W, r, m, *argv, *(["--take-over-window"] if route.startswith("take") else []),
                       *(["12:34"] if route == "take_named" and W is T.WA else []))   # the base knows no name
    files = {str(p.relative_to(d)): p.read_bytes().decode("utf-8", "replace") for p in sorted(d.rglob("*"))
             if p.is_file() and ".db" not in p.name and p.suffix not in (".npz",)}

    def plain(x):
        x = json.dumps(x, default=str, sort_keys=True).replace(str(d), "<D>")
        for a, b in ((r.first.search_id, "<S>"), (r.first.search_id[:16], "<S>")):
            x = x.replace(a, b)
        x = re.sub(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(\.\d+)?", "<T>", x)
        x = re.sub(r"\d{8}_\d{6}", "<T>", x)
        x = re.sub(r"rig_\d+|\d+\.\d{4,}|\b[0-9a-f]{40,64}\b|--[0-9a-f]{40,64}", "<N>", x)
        return x
    return [plain(x) for x in (r.argv, files, r.texts, seen, code, capsys.readouterr().out,
                               r.ledger.search_state(r.first.search_id), req.exists())]


OFF = {"off": json.dumps({"step1_loopback": on(mode="off"), "test_mode": True, "auto_approve_in_test_mode": True}),
       "absent": json.dumps({"test_mode": True, "auto_approve_in_test_mode": True}), "no_file": None,
       "unusable": json.dumps({"step1_loopback": on(mode="On"), "test_mode": True,
                               "auto_approve_in_test_mode": True})}


def round_a_undone():
    """The WATCHER this round started from: the recorded lines taken out (tests/test_why_report_flags.py)."""
    import test_why_report_flags as F
    source = F._b175_undo(F._b109_round_b_undo(F._lp54_undo(WATCHER.read_text())))
    return module(F._b109_round_a_undo(source), "agents.watcher_agent_before_round_a")


@pytest.mark.skipif("ROUND_A_SRC" in os.environ, reason="compares the live file with the one before it")
@pytest.mark.parametrize("route", ["run", "take", "take_named", "approve", "poll", "failing", "halted"])
@pytest.mark.parametrize("policy", sorted(OFF))
def test_switch_off_is_as_before_round_a(policy, route, tmp_path, monkeypatch, capsys):
    """Off, no section, no file, unusable: same child commands, files, texts, log lines, output, request state
    and exit code as the WATCHER before this round."""
    got = [facts(W, sub(sub(tmp_path, n), "run"), monkeypatch, OFF[policy], route, capsys)
           for W, n in ((round_a_undone(), "a"), (T.WA, "b"))]
    for name, a, b in zip(("argv", "files", "texts", "log", "code", "out", "search", "request"), *got):
        assert a == b, name
    assert "watcher_runs" not in got[1][1]
    ran = {"halted": 0, "failing": 0, "poll": 0 if policy == "no_file" else 3}.get(route, 3)
    assert len(json.loads(got[1][0].replace("<N>", "0"))) == ran, got[1][0]


# ------------------------------------------------------------------ gates and mutants
GATES = {k: v for k, v in list(globals().items()) if k.startswith("g_")}
WORK = '_lb["work"]["steps"].append(step)'
NO_WORK = 'if not any(_lb["work"].values()):'
STOP = "stop = None if running or window else self._loopback_stop()"
MUTANTS = [
    ("g_text_after_a_loop_back", WORK, "pass"),
    ("g_text_after_a_loop_back", 'lb["work"]["searches_replaced"].append(', "len("),
    ("g_text_after_a_loop_back", 'changed=(f"{done}. No halt file written" if done else', 'changed=("" if False else'),
    ("g_step0_is_named", WORK, 'step and _lb["work"]["steps"].append(step)'),
    ("g_skipped_step_is_no_work", 'results.get("skipped") or results.get("blocked_by")', 'results.get("blocked_by")'),
    ("g_skipped_step_is_no_work", 'results.get("skipped") or results.get("blocked_by")', 'results.get("skipped")'),
    ("g_partial_refusal_exit_and_request", "and not refused_after_work):", "):"),
    ("g_partial_refusal_exit_and_request", "        if refused_after_work:\n            request", "        if False:\n            request"),
    ("g_partial_refusal_exit_and_request", 'if isinstance(result, dict) and result.get("work_done"):  # [B109] exits', "if False:  # [B109] exits"),
    ("g_refusal_before_work_as_before", '"return_code": None} if done else {})}', '"return_code": None})}'),
    ("g_unscored_window_is_not_replaced", 'if window.get("step3_counted") else own_seeds_scored()', "if True else None"),
    ("g_scored_or_short_window_still_loops", "return (own <= {int(row[\"seed\"]) for row in json.loads(raw)}", "return (bool(own & {int(row[\"seed\"]) for row in json.loads(raw)})"),
    ("g_scored_or_short_window_still_loops", 'trigger = self._loopback_short(window, steps[:1], lb["policy"])', "trigger = None"),
    ("g_no_ownership_check_before_step0", "                # Run the step ([B109] or first settle",
     "                if _lb and step == 0 and self._loopback_resume(_lb): return {}\n                # Run the step ([B109] or first settle"),
    ("g_full_disk_does_not_block", "if pid and _loopback_run_ended(", "if False and _loopback_run_ended("),
    ("g_idle_watcher_lets_its_window_go", "if pid and _loopback_run_ended(",
     "if pid and 'end_step' not in window and len(window) == 1 and _loopback_run_ended("),
    ("g_idle_owner_in_a_new_run_blocks", "if pid and _loopback_run_ended(self.config.log_file, window[\"watcher\"]):", "if pid:"),
    ("g_lock_is_let_go_at_every_end", "            if _lb_lock:  # [B109] this run has ended", "            if False:  # [B109] this run has ended"),
    ("g_any_doubt_still_refuses", "    except OSError:\n        return False\n\n\ndef _step5", "    except OSError:\n        return True\n\n\ndef _step5"),
    ("g_any_doubt_still_refuses", "if pid and _loopback_run_ended(self.config.log_file, window[\"watcher\"]):", "if pid:"),
    ("g_lock_is_let_go_at_every_end", "fcntl.lockf(held, fcntl.LOCK_EX | fcntl.LOCK_NB)", "pass"),
    ("g_lock_is_let_go_at_every_end", "old.unlink(missing_ok=True)", "pass"),
    ("g_the_offer_fits_a_shorter_window", 'last = min(window.get("end_step", 5), 5)', "last = 5"),
    ("g_the_offer_fits_a_shorter_window", "if pid:  # a take-over that", "if False:  # a take-over that"),
    ("g_the_offer_fits_a_shorter_window", 'logger.warning("[B109] this run starts at', 'logger.debug("[B109] this run starts at'),
    ("g_the_offer_for_other_ranges", 'return "" if last < 2 else', 'return "2 to 1" if last < 2 else'),
    ("g_the_offer_for_other_ranges", 'window.get("end_step", 5), 5)', 'window.get("end_step", 1), 5)'),
    # item 7
    ("g_only_the_named_process", "if owner and owner == name:", "if owner:"),
    ("g_only_the_named_process", "if owner and owner == name:", "if owner and owner.partition(':')[0] == str(name).partition(':')[0]:"),
    ("g_only_the_named_process", "if not owner or name is None:", "if True:"),
    ("g_only_the_named_process", 'return pid and window["watcher"]', "return pid"),
    ("g_only_the_named_process", "elif window and take_over is not None:", "elif window and take_over:"),
    ("g_only_the_named_process", "owner, window = self._loopback_claim(window, take_over)\n                if owner:", "owner, window = self._loopback_claim(window, take_over)\n                if False:"),
    ("g_dead_process_then_another_owner", "if owner and owner == name:", "if owner:"),
    ("g_nobody_has_the_window", 'pid if pid != str(os.getpid()) and window["watcher"] == _loopback_process(pid) else None', "pid if pid != str(os.getpid()) and not _loopback_process(pid).endswith('gone') else None"),
    ("g_nobody_has_the_window", "        if not owner or name is None:\n            return owner, window", "        if not owner or name is None:\n            return owner or name, window"),
    ("g_without_the_option", "        if not owner or name is None:\n            return owner, window", "        if not owner or name is None:\n            return None, window"),
    ("g_without_the_option", "running, window = self._loopback_claim(window, asked)", "running, window = self._loopback_claim(window, asked) if asked else (None, window)"),
    ("g_two_with_the_same_name_at_once", "fcntl.lockf(turn, fcntl.LOCK_EX | fcntl.LOCK_NB)", "pass"),
    ("g_two_with_the_same_name_at_once", "                if owner and owner == name:", "                if owner or 1:"),
    ("g_take_over_that_cannot_be_noted", "        except (OSError, LoopbackError) as e:\n            logger.error(\"[B109] the window was not taken", "        except LoopbackError as e:\n            logger.error(\"[B109] the window was not taken"),
    ("g_take_over_that_cannot_be_noted", "        except (OSError, LoopbackError) as e:\n            logger.error(\"[B109] the window was not taken", "        except OSError as e:\n            logger.error(\"[B109] the window was not taken"),
    ("g_take_over_that_cannot_be_noted", "elif asked is not None and not start_step:", "elif False:"),
    ("g_the_name_is_the_process_not_the_search", "if owner and owner == name:", "if owner and f'{owner}:{self._step1_search_id}' == name:"),
    # fix round 1
    ("g_owner_halts_before_the_claim", "stop = None if running or window else self._loopback_stop()", "stop = None"),
    ("g_owner_halts_before_the_claim", 'outcome["blocked_by"] = "safety_halt"\n                        if not any(', "pass\n                        if not any("),
    ("g_first_of_two_halts_before_the_second_claims", "stop = None if running or window else self._loopback_stop()", "stop = None"),
    ("g_look_up_that_fails_with_the_option", "if take_over is not None and not looked:", "if False:"),
    ("g_look_up_that_fails_with_the_option", "if take_over is not None and not looked:", "if take_over and not looked:"),
    ("g_look_up_that_fails_with_the_option", "if take_over is not None and not looked:", "if not looked:"),
    ("g_look_up_that_fails_with_the_option", "if take_over is not None and not looked:", "if take_over is not None:"),
    ("g_run_without_its_lock_still_blocks", "            path.unlink(missing_ok=True)  # a free lock file", "            pass  # a free lock file"),
    ("g_lock_is_tried_again", "for attempt in range(40):", "for attempt in range(1):"),
    ("g_survivor_file_is_checked_by_hash", """raise LoopbackError(f"{gen['npz']} sha256 {ref['sha256']} is not the sidecar's")\n    with np.load(io.BytesIO(raw)) as npz:\n        own = {int(x) for x in npz["seeds"] if side["seed_start"] <= x < side["seed_end_exclusive"]}\n    raw, scored""",
     """pass\n    with np.load(io.BytesIO(raw)) as npz:\n        own = {int(x) for x in npz["seeds"] if side["seed_start"] <= x < side["seed_end_exclusive"]}\n    raw, scored"""),
    ("g_step_run_twice_is_named_once", 'steps = list(dict.fromkeys(work["steps"]))', 'steps = list(work["steps"])'),
    ("g_name_is_for_the_first_window_only", 'asked, lb["take_over"] = lb["take_over"], None', 'asked = lb["take_over"]'),
    ("g_a_wrong_name_is_told", "if asked is not None and asked != owner:", "if False:"),
    # fix round 2: the fix's own lines, then s731a's seven faults (F2 to F6, F9, F10) word for word
    ("g_a_stop_before_any_work_keeps_the_approval", NO_WORK, "if False:"),
    ("g_a_stop_before_any_work_keeps_the_approval", NO_WORK, 'if not _lb["work"]["steps"] and step_started is False:'),
    ("g_a_stop_before_any_work_keeps_the_approval", 'safety_start_blocked=True, error=results["error"]', 'safety_start_blocked=True, error="?"'),
    ("g_a_stop_before_any_work_keeps_the_approval", 'results.get("skipped") or results.get("blocked_by")', 'results.get("blocked_by")'),
    ("g_a_stop_after_work_archives_the_request", NO_WORK, "if True:"),
    ("g_a_stop_after_work_archives_the_request", NO_WORK, 'if not _lb["work"]["steps"]:'),
    ("g_a_stop_after_work_archives_the_request", NO_WORK, 'if not _lb["work"]["searches_replaced"]:'),
    ("g_shutdown_before_step1", STOP, "stop = None if running or window or not self._pipeline_running else self._loopback_stop()"),
    ("g_failed_safety_check_before_step1", STOP, STOP + "\n            stop = None if stop == LOOPBACK_SAFETY_STOP else stop"),
    ("g_shutdown_before_step1", "                    if self._pipeline_running:  # [B109] as at the top", "                    if True:  # [B109] as at the top"),
    ("g_halt_before_an_ordinary_start", STOP, "stop = None if running or window or asked is None else self._loopback_stop()"),
    ("g_a_running_owner_is_named_beside_a_halt", STOP, "stop = None if window and not running else self._loopback_stop()"),
    ("g_halt_with_a_complete_search", STOP, "stop = None if running or window or complete else self._loopback_stop()"),
    ("g_a_dead_owners_window_is_judged_beside_a_halt", STOP, "stop = None if running else self._loopback_stop()"),
]


@pytest.mark.parametrize("gate", sorted(GATES))
def test_gate(gate, tmp_path, monkeypatch):
    GATES[gate](LIVE, tmp_path, monkeypatch)


@pytest.mark.skipif("ROUND_A_SRC" in os.environ, reason="mutants are made from the live file")
@pytest.mark.parametrize("gate,anchor,replacement", MUTANTS, ids=[f"{i:02d}-{m[0]}" for i, m in enumerate(MUTANTS)])
def test_mutant_is_red(gate, anchor, replacement, tmp_path, monkeypatch):
    assert SOURCE.count(anchor) == 1, f"{SOURCE.count(anchor)} matches: {anchor!r}"
    mod = module(SOURCE.replace(anchor, replacement), "agents.watcher_agent_round_a_mutant")
    with pytest.raises((AssertionError, IndexError, pytest.fail.Exception)):
        GATES[gate](mod, tmp_path, monkeypatch)


def test_every_gate_has_a_mutant():
    assert {m[0] for m in MUTANTS} == set(GATES)
