"""s211a fifth attack on B109 (round 4, s204a). Each test states the REQUIRED behaviour; red = BREAK,
except names starting test_fact_, which pin what happens today. No real /tmp/agent_halt is touched.
Run from the repo root: python3 -m pytest -q -p no:cacheprovider <this file>
ATTACK5_SRC=<another watcher_agent.py> runs the same tests on that source (round 3, for the comparison)."""
import difflib
import json
import logging
import multiprocessing as mpx
import os
import re
import signal
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import test_watcher_b109_loopback as T
from test_watcher_b109_loopback import (Rig, on, PARAMS, SIDECAR, SLEEP, complete, die, end, in_process,
                                        killed_in, left_in_step3, lines, resync)

CTX = mpx.get_context("fork")
REAL_POPEN = subprocess.Popen


def module(src, name):
    m = types.ModuleType(name)
    m.__file__, m.__package__ = str(REPO / "agents/watcher_agent.py"), "agents"
    sys.modules[name] = m
    exec(compile(src, name, "exec"), m.__dict__)
    return m


W = (module(Path(os.environ["ATTACK5_SRC"]).read_text(), "agents.watcher_agent_attack5")
     if os.environ.get("ATTACK5_SRC") else T.WA)


@pytest.fixture(autouse=True)
def restore():
    keep = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    yield
    [signal.signal(s, h) for s, h in keep.items()]


def rig(tmp, mp, own, **kw):
    kw.setdefault("policy", on())
    tmp.mkdir(exist_ok=True)
    return Rig(W, tmp, mp, own=own, pins=None, **kw)


def again(r, start=1, end=5):
    """What one more start (a new WATCHER object, the halt cleared) did."""
    n, c, t = len(r.argv), len(r.chain()), len(r.texts)
    r.restart().run(start=start, end=end)
    f = dict(children=r.steps[n:], new=len(r.chain()) - c, halted=r.halted, texts=r.texts[t:])
    f["silent"] = not (f["new"] or f["halted"] or f["texts"])
    return f


# ===================================================== 1 and 2: a window that ends without a word
@pytest.mark.parametrize("start", [2, 3, 5])
@pytest.mark.parametrize("done", [False, True], ids=["open", "complete"])
def test_hand_run_does_not_settle_a_window_with_too_few_survivors(start, done, tmp_path, monkeypatch):
    """Step 1 kept 0 own survivors and WATCHER was killed before it judged that. A person (or the approval
    route, which runs steps 3, 5, 6) starts at a later step and it passes on the cumulative file. The
    0-survivor window must still be looped back or told at some point."""
    r = rig(tmp_path, monkeypatch, [0, 60, 60], step5=[0, 0, 0])
    for s in (2, 3, 4):                        # files of an earlier run, for a start at 5
        r.seeds = list(range(200))
        Rig.child(r, [], s)
    r.argv.clear()
    killed_in(r, 1, 5, done=done)
    r.restart().run(start=start, end=5)
    assert not r.halted and not r.chain() and not r.texts
    f = again(r)
    assert not f["silent"], (f, lines(r))


def test_control_without_the_hand_run_it_loops_back(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch, [0, 60], step5=[0])
    killed_in(r, 1, 5, done=True)
    assert again(r)["new"] == 1


@pytest.mark.parametrize("done", [False, True], ids=["open", "complete"])
def test_halt_for_another_reason_in_the_same_process(done, tmp_path, monkeypatch):
    """One process runs twice (a daemon does): run 1 is stopped in Step 3 of a window, run 2 starts at Step 6
    and halts for Step 6's own reason. Nobody was told about the window; the next start must deal with it."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0])
    T.stop_in_step(r, 3, "halt_file")
    r.run(end=5)
    if done:
        complete(r)
    (tmp_path / "halt").unlink()
    r.child = lambda cmd, step: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="x")
    r.run(start=6, end=6)
    assert r.halted and len([t for t in r.texts if "window" in t.lower() and "judged" in t]) == 0
    resync(r, [60])
    f = again(r)
    assert not f["silent"], (f, lines(r))


@pytest.mark.parametrize("exc", [ValueError, MemoryError])
def test_other_error_than_oserror_is_told(exc, tmp_path, monkeypatch):
    """Fix 5 speaks only for OSError. Another error out of the loop body: told now, or by the next start."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0])
    with monkeypatch.context() as m:
        m.setattr(W.WatcherAgent, "evaluate_results", lambda *a, **k: (_ for _ in ()).throw(exc("x")))
        with pytest.raises(exc):
            r.run(end=5)
    told_now = bool(r.texts)
    r.child = types.MethodType(Rig.child, r)
    f = again(r)
    print("told now:", told_now)
    assert told_now or not f["silent"], f


def test_second_start_while_the_first_is_handling_a_failed_window(tmp_path, monkeypatch):
    """A has noted window_failed and is opening the new search (dataset freeze, git, ledger lock) when B
    starts from Step 1. Only one may go on, and the other must not stop it with a halt file."""
    r = rig(tmp_path, monkeypatch, [0, 60, 60, 60], step5=[0, 0])
    inside, go_on = CTX.Event(), CTX.Event()
    real = W.p05_freeze_dataset

    def a():
        def freeze(run_label="x"):
            if run_label == "watcher_loopback":
                inside.set(); go_on.wait(60)
            return real(run_label)
        W.p05_freeze_dataset = freeze
        r.run(end=5)
        (tmp_path / "a").write_text(json.dumps([r.steps, r.texts, r.halted]))
        os._exit(0)
    pa = CTX.Process(target=a)
    pa.start(); assert inside.wait(60)
    resync(r, [60, 60])
    r.restart().run(end=5)
    b = (list(r.steps), r.halted, list(r.texts))
    go_on.set(); pa.join(60)
    a_ = json.loads((tmp_path / "a").read_text())
    print("B", b, "\nA", a_)
    assert len(r.chain()) == 1
    assert not r.halted, ("the loser wrote the halt file", a_[1][-1][:300])


def test_hand_run_taking_over_while_a_new_start_begins(tmp_path, monkeypatch):
    """A dead WATCHER left an open search with nothing published. Hand run H (Step 2) reads the dead note;
    before H writes its own, C starts from Step 1 and notes the window. H's note must not cover C's."""
    r = rig(tmp_path, monkeypatch, [0, 60], step5=[0, 0])
    r.publish(60, 100)                          # an older generation that H works on
    killed_in(r, 1, 5, when="before")
    read, go_on, passed = CTX.Event(), CTX.Event(), CTX.Event()

    def h():
        take = W.WatcherAgent._loopback_take_over

        def slow(self, window):
            read.set(); go_on.wait(60)
            take(self, window)
        W.WatcherAgent._loopback_take_over = slow
        r.restart().run(start=2, end=5)
        os._exit(0)
    ph = CTX.Process(target=h)
    ph.start(); assert read.wait(60)

    def c():
        def child(cmd, step):
            Rig.child(r, cmd, step)
            complete(r)
            go_on.set()
            passed.wait(60)
            die()
        r.child = child
        r.restart().run(end=5)
    pc = CTX.Process(target=c)
    pc.start()
    ph.join(60); passed.set(); pc.join(60)
    assert pc.exitcode == -9 and ph.exitcode == 0
    resync(r, [60])
    f = again(r)
    assert not f["silent"], (f, lines(r))


def test_two_hand_runs_take_the_same_dead_window(tmp_path, monkeypatch):
    """Both may take it. Whatever happens to them, the window must end in a pass or a text."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0, 0, 0])
    killed_in(r, 3, 5, when="before", done=True)
    gate, res = CTX.Barrier(2), []

    def hand(k):
        take = W.WatcherAgent._loopback_take_over

        def both(self, window):
            gate.wait(60)
            take(self, window)
        W.WatcherAgent._loopback_take_over = both
        r.restart()
        if k:
            r.child = lambda cmd, step: die() if step == 5 else Rig.child(r, cmd, step)
        r.run(start=3, end=5)
        os._exit(0)
    ps = [CTX.Process(target=hand, args=(k,)) for k in (0, 1)]
    [p.start() for p in ps]; [p.join(60) for p in ps]
    assert sorted(p.exitcode for p in ps) == [-9, 0]
    log = r.log
    taken = [x["watcher"] for x in log if x["action"] == "window_started"][1:]
    assert len(set(taken)) == 2, "both took it"
    passed = {x["watcher"] for x in log if x["action"] == "proceed" and x["step"] == 5}
    resync(r, [60])
    f = again(r)
    print("taken by", taken, "passed", passed, f)
    assert (taken[-1] in passed) == f["silent"] or f["halted"]


def test_live_watcher_is_never_taken_over(tmp_path, monkeypatch):
    """Hung, suspended, idle: a hand run at every later step leaves the note alone."""
    for how in ("hung", "suspended", "idle"):
        r = rig(tmp_path / how, monkeypatch, [60] * 9, step5=[0] * 9)
        p = left_in_step3(r, how)
        try:
            resync(r, [60])
            for s in (2, 3, 4, 5):
                r.restart().run(start=s, end=5)
            assert lines(r).count("window_started") == 1
            assert again(r)["texts"] and not r.halted
        finally:
            end(p)
        assert again(r)["halted"], "once it is gone, the window is judged"


def test_hand_run_that_crashes_after_the_take_over_is_not_silent(tmp_path, monkeypatch):
    for at in (3, 4, 5):
        r = rig(tmp_path / str(at), monkeypatch, [60] * 3, step5=[0] * 3)
        killed_in(r, 3, 5, when="before", done=True)

        def go():
            r.child = lambda cmd, step: die() if step == at else Rig.child(r, cmd, step)
            r.restart().run(start=3, end=5)
        in_process(go, -9)
        resync(r, [60])
        assert again(r)["halted"], at


# ===================================================== 2: the full disk
def test_full_disk_halt_file_kept_though_empty(tmp_path, monkeypatch):
    """Halt file created but its text does not fit (0 bytes, as a full disk leaves it): still a halt."""
    r = rig(tmp_path, monkeypatch, [0, 60])

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    def empty(reason=""):
        open(tmp_path / "halt", "w").close()
        full()
    with monkeypatch.context() as m:
        m.setattr(W.WatcherAgent, "_log_decision", full)
        object.__setattr__(r.agent.kill_switch, "create_halt_file", empty)
        with pytest.raises(OSError):
            r.run()
    assert r.halted and "HALTED (halt file written)" in r.texts[-1]
    n = len(r.argv)
    r.agent.run_pipeline(1, 3)                 # not cleared: nothing starts
    assert len(r.argv) == n


@pytest.mark.parametrize("where", ["window_failed", "loopback_to_step1", "window_started", "proceed", "escalate",
                                   "halt_written", "loopback_run_passed", "loopback_refused"])
def test_full_disk_at_each_line_then_next_start(where, tmp_path, monkeypatch):
    """The disk is full from one given line on. Halt + text then; after freeing, the window is not lost and no
    more than N loop-backs are spent."""
    own = {"proceed": [60, 60], "loopback_run_passed": [60, 60]}.get(where, [0] * 6)
    pol = on(max_loopbacks=1)
    r = rig(tmp_path, monkeypatch, own, step5=[0] * 4, policy=pol)
    real, hit = W.WatcherAgent._log_decision, []
    with monkeypatch.context() as m:
        def log(self, rec):
            if rec["action"] == where or hit:
                hit.append(1)
                with open(self.config.log_file, "a") as f:
                    f.write(json.dumps(rec, default=str)[:80])
                raise OSError(28, "No space left on device")
            return real(self, rec)
        m.setattr(W.WatcherAgent, "_log_decision", log)
        with pytest.raises(OSError):
            r.run(end=5)
    assert hit and r.halted and any("CRITICAL" in t for t in r.texts), r.texts
    r.child = types.MethodType(Rig.child, r)
    f = again(r)
    print(where, f["children"], f["new"], f["halted"], lines(r))
    assert len(r.chain()) <= 1
    assert f["halted"] or f["new"] or f["children"], f


def test_fact_full_disk_truncates_the_history(tmp_path, monkeypatch):
    """What is left on disk: _save_history opens the file with 'w', so the earlier runs are gone. Same on main."""
    r = rig(tmp_path, monkeypatch, [60, 60])
    r.run()
    h = tmp_path / "watcher_history.json"
    assert "runs" in json.loads(h.read_text())
    import agents.history.analysis_history as H

    def dump(data, f, **k):
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        m.setattr(H, "json", types.SimpleNamespace(dump=dump, load=json.load, dumps=json.dumps))
        with pytest.raises(OSError):
            r.run()
    assert h.read_text() == ""
    assert r.halted
    r.own = [60]
    r.restart()
    r.agent.history                             # an unreadable history is replaced by an empty one


def test_error_text_of_a_run_whose_files_are_fine(tmp_path, monkeypatch):
    """An error of a run that has NOTHING to do with files WATCHER writes (a dead terminal): the halt file
    stops every other WATCHER. The text must not say that WATCHER's files cannot be written."""
    r = rig(tmp_path, monkeypatch, [60, 60])
    with monkeypatch.context() as m:
        m.setattr(W.WatcherAgent, "execute_decision",
                  lambda *a, **k: (_ for _ in ()).throw(BrokenPipeError(32, "Broken pipe")))
        with pytest.raises(BrokenPipeError):
            r.run()
    assert r.halted
    assert "cannot write its files" not in r.texts[-1], r.texts[-1]


# ===================================================== 3: the idle daemon
def daemon(r, tmp, steps, stop_at, rounds):
    """A REAL run_daemon in its own process: test mode with auto-approve, one request from Step 1, its run
    stopped in step `stop_at` by a halt file that is cleared at once after. It then polls on."""
    pol = json.loads((tmp / "watcher_policies.json").read_text())
    (tmp / "watcher_policies.json").write_text(json.dumps(
        {**pol, "test_mode": True, "auto_approve_in_test_mode": True}))
    r.ledger.close_search(r.first.search_id, "x")     # the approval route gives no params: a search to match
    f = W._step1_cli_final_params(r.agent, None, None)
    r.first, _ = r.ledger.open_search(
        configuration=W.step1_presented_configuration(f, None), range_start=5000, range_end_exclusive=9000,
        opened_reason="operator", opened_by_ref="t", repository_commit="t", dataset={
            "dataset_version_id": "v1", "dataset_sha256": "d" * 64, "input_manifest_sha256": "m" * 64,
            "dataset_lineage_id": "lin"})
    request(tmp, steps)
    idle = CTX.Event()

    def go():
        W.time.sleep = lambda s: SLEEP(0.02)
        cfg = r.agent.config
        cfg.pid_file, cfg.daemon_state_file, cfg.pending_approval_file, cfg.poll_interval_seconds = (
            str(tmp / "d.pid"), str(tmp / "ds.json"), str(tmp / "pending_approval.json"), 1)
        cfg.results_dir = str(tmp / "none")

        def child(cmd, step):
            out = Rig.child(r, cmd, step)
            if step == 1:
                complete(r)
            if step == stop_at and not rounds:
                rounds.append(1)
                (tmp / "halt").write_text("operator stop")
            return out
        r.child = child
        r.agent._scan_watcher_requests = lambda: 0
        arch = r.agent._archive_pending_approval

        def archived(*a, **k):
            arch(*a, **k)
            if (tmp / "halt").exists() and (tmp / "halt").read_text() == "operator stop":
                (tmp / "halt").unlink()
            idle.set()
        r.agent._archive_pending_approval = archived
        r.agent.run_daemon()
        os._exit(0)
    p = CTX.Process(target=go)
    p.start()
    assert idle.wait(60)
    return p


def request(tmp, steps, rid="r1"):
    (tmp / "pending_approval.json").write_text(json.dumps(
        {"status": "pending", "request_id": rid, "steps_to_run": steps, "action_required": "x"}))


def test_fact_idle_daemon_blocks_step1_until_it_ends(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch, [60] * 9, step5=[0] * 9)
    p = daemon(r, tmp_path, [1, 2, 3, 4, 5], 3, [])
    try:
        resync(r, [60] * 5)
        t0, starts = T.time.monotonic(), 0
        while T.time.monotonic() - t0 < 20:    # ~1000 daemon polls
            f = again(r)
            starts += 1
            assert f["children"] == [] and not f["halted"] and len(f["texts"]) == 1, (starts, f, lines(r), p.is_alive())
            SLEEP(0.4)
        assert "START REFUSED" in f["texts"][0] and str(p.pid) in f["texts"][0]
        print(f"\nrefused {starts} of {starts} starts in 20 s, one text each\n" + f["texts"][0])
        print("a hand run at Step 2:", again(r, start=2)["children"])
        print("Step 1 after it:", again(r)["texts"][0][:60])
        os.kill(p.pid, signal.SIGTERM)          # what --stop sends
        p.join(30)
        assert p.exitcode == 0
        assert again(r)["halted"], "judged once the daemon has ended"
        assert again(r)["texts"] == []
    finally:
        end(p)


def test_fact_idle_daemon_next_request_judges_it(tmp_path, monkeypatch):
    """The daemon's own next run from Step 1 ends the block; a run of steps 3-5-6 does too, by its proceed."""
    for steps in ([1, 2, 3, 4, 5], [3, 5]):
        d = tmp_path / str(len(steps))
        r = rig(d, monkeypatch, [60] * 9, step5=[0] * 9)
        p = daemon(r, d, [1, 2, 3, 4, 5], 3, [])
        try:
            request(d, steps, "r2")
            for _ in range(600):
                if not (d / "pending_approval.json").exists():
                    break
                SLEEP(0.05)
            SLEEP(0.3)
            resync(r, [60] * 3)
            print(steps, lines(r)[-3:], "halt", r.halted)
            f = again(r)
            assert not any("START REFUSED" in t for t in f["texts"]), f
        finally:
            end(p)


def test_idle_daemon_whose_halt_kept_the_window_then_text_route_works(tmp_path, monkeypatch):
    """Low disk at a failing window in a daemon: the CRITICAL text says --clear-halt --run-pipeline. A person
    who does that from Step 1 must get the window dealt with, not be refused because the daemon still lives."""
    r = rig(tmp_path, monkeypatch, [0, 60, 60], step5=[0, 0])
    ready = CTX.Event()

    def go():
        low = []

        def child(cmd, step):
            out = Rig.child(r, cmd, step)
            complete(r); low.append(1)
            return out
        r.child = child
        W.check_safety = lambda: not low and not (tmp_path / "halt").exists()
        r.run(end=5)
        (tmp_path / "texts").write_text("\n".join(r.texts))
        ready.set()
        [SLEEP(1) for _ in range(60)]
    p = CTX.Process(target=go)
    p.start(); assert ready.wait(60)
    try:
        resync(r, [60, 60])
        assert r.halted
        f = again(r)
        print((tmp_path / "texts").read_text()[-400:], f)
        assert f["new"] == 1, f
    finally:
        end(p)


def test_refused_start_does_not_use_up_the_approved_request(tmp_path, monkeypatch):
    """An approval for Steps 1-5 is run by another process while the idle one lives. Nothing ran: the request
    must not be archived as completed."""
    r = rig(tmp_path, monkeypatch, [60] * 3, step5=[0] * 3)
    p = left_in_step3(r, "idle")
    try:
        resync(r, [60])
        pol = json.loads((tmp_path / "watcher_policies.json").read_text())
        (tmp_path / "watcher_policies.json").write_text(json.dumps(
            {**pol, "test_mode": True, "auto_approve_in_test_mode": True}))
        request(tmp_path, [1, 2, 3, 4, 5])
        r.restart()
        r.agent.config.pending_approval_file = str(tmp_path / "pending_approval.json")
        r.agent._poll_pending_approval()
        assert r.steps == [] and "START REFUSED" in r.texts[-1]
        arch = list((tmp_path / "watcher_requests/archive").glob("*.json"))
        assert not arch, json.loads(arch[0].read_text())["status"]
    finally:
        end(p)


def test_fact_new_operator_search_goes_around_the_block(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch, [60] * 3, step5=[0] * 3)
    p = left_in_step3(r, "idle", done=False)
    try:
        resync(r, [60])
        assert "START REFUSED" in again(r)["texts"][0]
        s = r.ledger.get_search(r.first.search_id)
        r.ledger.close_search(s.search_id, "operator")
        final = W._step1_cli_final_params(r.agent, PARAMS, None)
        r.ledger.open_search(configuration=W.step1_presented_configuration(final, None), range_start=5000,
                             range_end_exclusive=9000, opened_reason="operator", opened_by_ref="t",
                             repository_commit="t", repeat_of=s.search_id, dataset={
                                 "dataset_version_id": "v1", "dataset_sha256": "d" * 64,
                                 "input_manifest_sha256": "m" * 64, "dataset_lineage_id": "lin"})
        assert again(r)["children"] == [1, 2, 3, 4, 5]
    finally:
        end(p)


def test_daemon_that_finished_normally_blocks_nobody(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch, [60] * 5, step5=[0] * 5)
    done = CTX.Event()

    def go():
        r.run(end=5); done.set(); [SLEEP(1) for _ in range(60)]
    p = CTX.Process(target=go)
    p.start(); assert done.wait(60)
    try:
        resync(r, [60])
        assert again(r)["children"] == [1, 2, 3, 4, 5] and not r.texts
    finally:
        end(p)


# ===================================================== 4: switch off equals main 3f1d274, my own cases
BASE = None


def base():
    global BASE
    if BASE is None:
        src = subprocess.run(["git", "-C", str(REPO), "show", "3f1d274:agents/watcher_agent.py"],
                             capture_output=True, text=True, check=True).stdout
        assert "B109" not in src
        BASE = module(src, "agents.watcher_agent_base5")
    return BASE


def full(*a, **k):
    raise OSError(28, "No space left on device")


def patch_log(M, m, r, d):
    m.setattr(M.WatcherAgent, "_log_decision", full)


def patch_history(M, m, r, d):
    m.setattr(M.WatcherAgent, "_save_history", full)


def patch_halt(M, m, r, d):
    object.__setattr__(r.agent.kill_switch, "create_halt_file", full)


def patch_low_disk(M, m, r, d):
    m.setattr(M, "check_safety", lambda: len(r.argv) < 2)


def patch_sigterm(M, m, r, d):
    c = r.child
    r.child = lambda cmd, step: (setattr(r.agent, "_pipeline_running", step < 3), c(cmd, step))[1]


def patch_crash2(M, m, r, d):
    c = r.child
    r.child = lambda cmd, step: subprocess.CompletedProcess(cmd, 1, "", "ERROR x") if step == 2 else c(cmd, step)


def patch_raise(M, m, r, d):
    m.setattr(M.WatcherAgent, "execute_decision", lambda *a, **k: (_ for _ in ()).throw(BrokenPipeError(32, "x")))


def patch_cut(M, m, r, d):
    (d / "watcher_decisions.jsonl").write_text('{"action": "cut", "timestamp": 1}')


def patch_notes(M, m, r, d):
    """B109's own lines, left by a run with the switch on, by a live and by a dead process."""
    (d / "watcher_decisions.jsonl").write_text("".join(json.dumps(
        {"action": a, "search_id": r.first.search_id, "watcher": w, "window": {"end_step": 5, "watcher": w}}) + "\n"
        for a, w in (("window_started", T.WA._loopback_process(os.getppid())), ("window_failed", "1:1"))))


def patch_retry(M, m, r, d):
    real, n = r.agent.evaluate_results, []

    def ev(step, results, k=1):
        dec, ctx = real(step, results, k)
        if step == 2 and len(n) < 2:
            n.append(1)
            dec = M.AgentDecision(success_condition_met=False, confidence=0.5, reasoning="stub",
                                  recommended_action="retry", parse_method="stub")
        return dec, ctx
    r.agent.evaluate_results = ev


def patch_complete(M, m, r, d):
    complete(r)


def patch_policy_unreadable(M, m, r, d):
    (d / "watcher_policies.json").chmod(0)


def none(*a):
    pass


CASES = {"log_full": (patch_log, {}), "history_full": (patch_history, {}),
         "halt_full": (patch_halt, dict(own=[5], drop_scored=200)), "low_disk": (patch_low_disk, {}),
         "sigterm3": (patch_sigterm, {}), "crash2": (patch_crash2, {}), "broken_pipe": (patch_raise, {}),
         "cut_line": (patch_cut, {}), "notes_in_log": (patch_notes, {}), "retry2": (patch_retry, {}),
         "complete": (patch_complete, {}), "start3": (none, dict(start=3)), "start5_notes": (patch_notes, dict(start=5)),
         "end6": (none, dict(end=6)), "start0": (none, dict(start=0)), "twice": (none, dict(twice=True)),
         "open_unpinned": (none, dict(pins=None))}
POL = {"off": json.dumps({"step1_loopback": on(mode="off")}), "shipped": (REPO / "watcher_policies.json").read_text(),
       "absent": "{}"}


def scrub(t, d):
    t = re.sub(r"\d{4}-\d\d-\d\d[T ][\d:.]+", "TS", str(t).replace(str(d), "TMP"))
    return re.sub(r"s5-\d{8}T\d{6}Z-[0-9a-f]{8}", "S5ID", re.sub(r"0x[0-9a-f]+", "0x", t))


def observe(M, d, mp, caplog, capsys, how, kw, pol):
    d = d / "run"
    d.mkdir(parents=True)
    kw = dict(kw)
    start, stop, twice = kw.pop("start", 1), kw.pop("end", 5), kw.pop("twice", False)
    r = Rig(M, d, mp, own=kw.pop("own", [60, 60, 60]), policy=None, step5=[0, 0, 0, 0], **kw)
    (d / "watcher_policies.json").write_text(pol)
    caplog.clear(); capsys.readouterr(); caplog.set_level(logging.DEBUG)
    if start > 1:
        r.publish(60, 100)
        for s in range(2, start):
            Rig.child(r, [], s)
    err = None
    with mp.context() as m:
        how(M, m, r, d)
        try:
            r.run(start=start, end=stop)
            if twice:
                r.run(start=start, end=stop)
        except Exception as e:
            err = repr(e)
    log = d / "watcher_decisions.jsonl"
    import sqlite3
    with sqlite3.connect(f"file:{r.ledger.db_path}?mode=ro", uri=True) as c:
        tables = [x[0] for x in c.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY 1")]
        db = {t: len(c.execute(f"SELECT * FROM {t}").fetchall()) for t in tables}
    return dict(err=err, argv=scrub(r.argv, d), log=scrub(re.sub(r'"timestamp": "[^"]*"', "", log.read_text())
                                                          if log.exists() else "", d),
                texts=scrub(r.texts, d), halt=scrub((d / "halt").read_text(), d) if r.halted else None, db=db,
                state=(r.agent.retry_counts, r.agent.current_step, r.agent._pipeline_running),
                logs=[scrub(x.getMessage(), d) for x in caplog.records if "watcher" in x.name.lower()],
                out=scrub(capsys.readouterr().out, d),
                files=sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and ".s172" not in str(p)))


@pytest.mark.parametrize("pol", POL)
@pytest.mark.parametrize("name", CASES)
def test_off_equals_main(name, pol, tmp_path, monkeypatch, caplog, capsys):
    how, kw = CASES[name]
    a = observe(base(), tmp_path / "x", monkeypatch, caplog, capsys, how, kw, POL[pol])
    b = observe(T.WA, tmp_path / "y", monkeypatch, caplog, capsys, how, kw, POL[pol])
    a["logs"] = [re.sub("agents.watcher_agent_base5", "agents.watcher_agent", x) for x in a["logs"]]
    assert a["logs"]
    for k in a:
        assert a[k] == b[k], (k, [x for x in difflib.ndiff(str(a[k]).split("\\n"), str(b[k]).split("\\n"))
                                  if x[0] in "+-"][:6])


@pytest.mark.parametrize("pol", ['{"step1_loopback": null}', "[]", "{bad", '{"step1_loopback": {"mode": null}}'])
def test_fact_broken_policy_only_adds_error_lines(pol, tmp_path, monkeypatch, caplog, capsys):
    """Off with an unusable policy file: everything equal to main except extra [B109] ERROR lines in the log."""
    a = observe(base(), tmp_path / "x", monkeypatch, caplog, capsys, none, {}, pol)
    b = observe(T.WA, tmp_path / "y", monkeypatch, caplog, capsys, none, {}, pol)
    assert [k for k in a if a[k] != b[k] and k not in ("logs", "out")] == []
    extra = [x for x in difflib.ndiff(a["logs"], b["logs"]) if x[0] in "+-"]
    print(pol, extra)
    assert all("[B109]" in x and x[0] == "+" for x in extra)


def test_ledger_without_replaces_equals_main(tmp_path, monkeypatch):
    """The ledger change with no WATCHER at all: the same calls give the same rows and refusals."""
    from utils import step1_search_ledger as L
    src = subprocess.run(["git", "-C", str(REPO), "show", "3f1d274:utils/step1_search_ledger.py"],
                         capture_output=True, text=True, check=True).stdout
    m = types.ModuleType("ledger_base5")
    sys.modules[m.__name__] = m
    exec(compile(src, m.__name__, "exec"), m.__dict__)
    out = []
    for k, mod in enumerate((m, L)):
        r = rig(tmp_path / str(k), monkeypatch, [60])
        led, s = mod.Step1SearchLedger(r.ledger.db_path), r.first
        res = []

        def call(fn, *a, **kw):
            try:
                x = fn(*a, **kw)
                res.append(x if x is None or isinstance(x, str) else x[1])
            except Exception as e:
                res.append(f"{type(e).__name__}: {e}")
        final = W._step1_cli_final_params(r.agent, PARAMS, None)
        kw = dict(configuration=W.step1_presented_configuration(final, None), range_start=5000,
                  range_end_exclusive=9000, opened_by_ref="t", repository_commit="t", dataset={
                      "dataset_version_id": "v1", "dataset_sha256": "d" * 64, "input_manifest_sha256": "m" * 64,
                      "dataset_lineage_id": "lin"})
        call(led.open_search, opened_reason="operator", **kw)
        call(led.open_search, opened_reason="nonsense", **kw)
        call(led.close_search, "nothing", "x")
        call(led.close_search, s.search_id, "")
        call(led.close_search, s.search_id, "done")
        call(led.close_search, s.search_id, "done")
        call(led.open_search, opened_reason="operator", **kw)
        call(led.open_search, opened_reason="operator", repeat_of=s.search_id, **kw)
        call(led.search_state, s.search_id)
        out.append(res)
    a, b = out
    assert a[1].startswith("Step1SearchRefused") and len(a) == 9
    assert a[:1] + a[2:] == b[:1] + b[2:], (a, b)      # [1] quotes the longer OPEN_REASONS list
    assert b[1].replace(", 'watcher_loopback'", "") == a[1]


def test_control_the_comparison_can_go_red(tmp_path, monkeypatch, caplog, capsys):
    """The same harness with the switch ON sees a difference, and main against main sees none."""
    pol = json.dumps({"step1_loopback": on()})
    a, a2 = (observe(base(), tmp_path / x, monkeypatch, caplog, capsys, none, {}, pol) for x in "xw")
    b = observe(T.WA, tmp_path / "y", monkeypatch, caplog, capsys, none, {}, pol)
    assert a == a2 and a["log"] != b["log"]


def test_fact_hand_run_with_switch_off_does_not_lose_the_window(tmp_path, monkeypatch):
    """The same state as the first test of this file, but the hand run has the switch off: its lines name no
    writer, so the 0-survivor window is still looped back at the next start with the switch on."""
    r = rig(tmp_path, monkeypatch, [0, 60], step5=[0, 0])
    killed_in(r, 1, 5, done=True)
    pol = tmp_path / "watcher_policies.json"
    text = pol.read_text()
    pol.write_text(json.dumps({"step1_loopback": on(mode="off")}))
    r.restart().run(start=2, end=5)
    pol.write_text(text)
    assert again(r)["new"] == 1


def test_full_disk_in_a_run_that_starts_after_step1_is_told(tmp_path, monkeypatch):
    """No gate of the build covers this (mutant 8 of mutcheck5_s211a.py survives)."""
    r = rig(tmp_path, monkeypatch, [60], step5=[0])
    r.seeds = list(range(200))
    with monkeypatch.context() as m:
        m.setattr(W.WatcherAgent, "_log_decision", full)
        with pytest.raises(OSError):
            r.run(start=2, end=5)
    assert r.halted and "CRITICAL" in r.texts[-1]
