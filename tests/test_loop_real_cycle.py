"""M1 item 16, part 2: the loop's cycle on a made-up real stream.

Real here: item 6's stage, status and release, item 7's two checks, Chapter 13 (each its own process in
the workspace), the loop, the seal writer and the grader. Stand-ins: WATCHER's run_step for Step 6 (lane
A's FakeWatcher; it seals through pool_contract), the scraper (it stages through item 6's own functions)
and the clock, which this process and the children read from one file. Everything lies in the test's
temporary folder. Nothing here measures hit rate.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_watcher_loop_lane_a as lane                              # noqa: E402
from test_loop_real_mode import HEADER, REPO, SET_UP, WL, Real, SETTING, dump, sr    # noqa: E402
from test_stage_release_u3 import World, day, epoch, no_network             # noqa: E402,F401
from utils.staged_label import staged_label                          # noqa: E402

PC = sr.PC
CLOCK = '''

def utc_now_z():                 # the made-up clock of tests/test_loop_real_cycle.py
    p = Path(os.environ["MADE_UP_CLOCK"])
    start, n = p.read_text().split()
    p.write_text(f"{start} {int(n) + 1}")
    return f"{start}:{int(n) // 10**6:02d}.{int(n) % 10**6:06d}Z"
'''


class Watcher(lane.FakeWatcher):
    step_dies_alone = False             # True: Step 6 dies while it seals, the loop lives on

    def __init__(self, stream):
        super().__init__(stream.ws)
        self.stream, self.config.halt_file = stream, str(stream.halt)
        self.config.step_timeout_overrides = None               # as in WATCHER's own config
        self.config.get_step_timeout_minutes = lambda step: 120

    def run_step(self, step, params, _loop=None):
        cur = self.stream.world.pointer()
        assert Path(params["lottery_history"]).name == cur["filename"]      # only what is released
        try:
            return super().run_step(step, params, _loop)
        except lane.SimKill:
            if not self.step_dies_alone:
                raise
            _loop.ended(json.loads(Path(_loop.journal.path).read_text().splitlines()[-1])["key"], 137)
            return {"success": False, "return_code": 137}


class Stream(Real):
    """A real workspace with the programs in it, on a stream whose first version the owner released."""

    def __init__(self, tmp, mp):
        self.clock = tmp / "clock"
        super().__init__(tmp, mp, release=False)
        mp.setenv("MADE_UP_CLOCK", str(self.clock))
        now = {}
        exec("import os\nfrom pathlib import Path\n" + CLOCK, now)
        mp.setattr(PC, "utc_now_z", now["utc_now_z"])
        self.world.now = now["utc_now_z"]
        mp.setattr(WL, "utc_now", now["utc_now_z"])
        self.at("2026-01-03T03:00")
        for path in [*REPO.glob("*.py"), *(REPO / "scripts").glob("*.py")]:
            to = self.source / path.relative_to(REPO)
            to.parent.mkdir(exist_ok=True)
            shutil.copy2(path, to)
        with open(self.source / "pool_contract.py", "a") as f:
            f.write(CLOCK)
        for name in ("utils", "miner", "agents", "modules"):
            (self.source / name).symlink_to(REPO / name)
        self.first = self.stage("2026-01-02")
        assert self.world.release(*self.world.approve()) == 0
        assert self.create("--real") == 0
        self.watcher = Watcher(self)

    def git(self, args, cwd=None):
        if args[0] == "clone":
            shutil.copytree(args[-2], args[-1], symlinks=True)
        return "made-up"

    def at(self, start):
        """The clock stands at this minute, after everything that was written before."""
        self.world.start = start
        self.clock.write_text(f"{start} 1")

    def stage(self, *dates, sessions=("evening", "midday"), never=(), **change):
        """What the scraper does after the evening of the last date: one stage of all its draws."""
        after = date.fromisoformat(dates[-1]) + timedelta(days=1)
        self.at(f"{after}T03:00")
        rows = [r for d in dates for r in day(d) if d == dates[-1] or r["session"] in sessions]
        page = {"source": "official", "outcome": "read", "request_time": epoch(self.world.start),
                "first_date": "2026-01-01", "last_date": "2026-02-01"}
        got = self.world.stage(rows, never=never, written={"pages": [page]}, **change)
        assert got.status == "STAGED", got
        return self.world.pointer(True)

    def go(self, *argv, expect=0, cycles=1):
        args = ["--loop", "--loop-primary-k", "20", "--loop-seal-k", "20", "--loop-max-cycles", str(cycles), *argv]
        self.mp.chdir(self.ws)
        import argparse
        ap = argparse.ArgumentParser()
        WL.add_arguments(ap)
        rc = WL.main_entry(self.watcher, ap.parse_args(args), cwd=str(self.ws))
        assert rc == expect, (rc, self.state())
        return rc

    def cycles(self):
        return WL._cycle_dirs(self.load())

    def state(self):
        return [((json.loads((d / "cycle.json").read_text()) if (d / "cycle.json").exists() else {}).get(k))
                for d in self.cycles() for k in ("state", "reason", "detail")]

    def last(self, name="cycle"):
        return json.loads((self.cycles()[-1] / f"{name}.json").read_text())

    def notices(self):
        path = self.root / sr.OWNER_NOTICES_REL
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    def codes(self):
        return [n["code"] for n in self.notices()]

    def grades(self):
        return [((g["target"]["date"], g["target"]["session"]), g["state"], g["grading_dataset_sha256"])
                for g in PC._read_grades(str(self.root / sr.POOL_GRADES_REL))]

    def seals(self):
        return [PC.draw_key(o["target"]) for _, _, o, bad in PC.read_ledger(
            self.root / "predictions/sealed_pools.jsonl") if bad is None]

    def released(self):
        return self.world.pointer()["sha256"]


@pytest.fixture
def stream(request, tmp_path, monkeypatch, capsys):
    """With the parameter "item 24 on" its repository holds the committed configs/release_wait.json."""
    if getattr(request, "param", None) == "item 24 on":
        made = World.write

        def write(self, name, obj):
            made(self, name, obj)
            shutil.copyfile(REPO / "configs/release_wait.json", self.repo / "configs/release_wait.json")
        monkeypatch.setattr(World, "write", write)
    s = Stream(tmp_path, monkeypatch)
    capsys.readouterr()
    return s


def hides(cand, text):
    return not any(w in text for w in (cand["version_id"], cand["sha256"], cand["sha256"][:12]))


# ------------------------------------------------------------------------------ 11, 12, 14: order ----
def test_two_ordinary_days(stream, monkeypatch, capsys):
    """Owner's release -> seal the next midday; each day: status, check, grade, judge, release, Step 6."""
    order, real_child = [], WL.LoopRunner._run_child

    def child(self, folder, kind, step, *a):
        order.append(step)
        if step == "release":
            assert (Path(folder) / "c13_result.json").is_file()
        return real_child(self, folder, kind, step, *a)
    monkeypatch.setattr(WL.LoopRunner, "_run_child", child)
    judge = WL.LoopRunner._judge
    monkeypatch.setattr(WL.LoopRunner, "_judge", lambda *a: (order.append("judge"), judge(*a))[1])
    step6 = stream.watcher.run_step
    stream.watcher.run_step = lambda *a, **k: (order.append("step 6"), step6(*a, **k))[1]

    stream.go()
    assert order == ["status", "grade", "judge", "step 6"]            # the owner's version: nothing to release
    assert stream.seals() == [("2026-01-03", "midday")]
    for n, d in enumerate(("2026-01-03", "2026-01-04"), 4):
        cand = stream.stage(d)
        order.clear()
        capsys.readouterr()
        stream.go()
        assert order == ["status", "check", "preview", "grade", "judge", "release", "step 6"]
        assert stream.released() == cand["sha256"] and stream.last()["state"] == WL.COMPLETE
        assert WL.C13_FLAG_RETRY not in stream.last("grade_call")["argv"]
        got = {k: st for k, st, sha in stream.grades() if sha == cand["sha256"]}
        assert got[(d, "midday")] in ("GRADED_HIT", "GRADED_MISS") and got[(d, "evening")] == "ERROR_MISSING"
        assert stream.seals()[-1] == (f"2026-01-0{n}", "midday")
        ctx, pinned = stream.last("context"), stream.last("context_pinned")
        assert ctx["labels"] == ["REAL_STREAM"] and ctx["dataset"] == pinned["dataset"]
        assert ctx["pinned_context_sha256"] == pinned["context_sha256"] == WL._ctx_digest(pinned)
        assert pinned["target_draw"] is pinned["histories"] is None
        assert ctx["params"]["train_history"].startswith(str(stream.cycles()[-1]))
    order.clear()
    before = stream.world.files()
    stream.go()                                                       # the same version starts nothing
    assert order == ["status"] and stream.world.files() == before
    assert "WAIT pointer unchanged" in capsys.readouterr().out
    assert stream.codes() == []
    assert [x["route"] for x in stream.world.lines() if x.get("phase") == "released"] == [
        "backlog", "graded", "graded"]


def test_the_first_release_is_the_owners(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Stream, "stage", lambda self, *d, _real=Stream.stage: _real(self, *d))
    with monkeypatch.context() as mp:
        mp.setattr("test_stage_release_u3.World.release", lambda *a: 0)     # he has not released yet
        s = Stream(tmp_path, monkeypatch)
    before = s.world.files()
    s.go()
    assert "WAIT the first release of the stream is the owner's" in capsys.readouterr().out
    assert s.world.files() == before and not s.cycles()


def test_a_backlog_is_released_before_the_first_seal(stream, monkeypatch, capsys):
    """Versions staged before the loop ever sealed: no grade, and no seal for a draw already drawn. The
    root is this workspace's before the first check."""
    cand, check = stream.stage("2026-01-03"), WL.LoopRunner._check_candidate
    claim = stream.root / "predictions" / WL.BINDING_NAME
    monkeypatch.setattr(WL.LoopRunner, "_check_candidate", lambda self, p: (claim.stat(), check(self, p)))
    assert not claim.exists()
    stream.go()
    assert stream.released() == cand["sha256"] and stream.world.lines()[-1]["route"] == "backlog"
    assert stream.seals() == [("2026-01-04", "midday")]


# ------------------------------------------------------------------------------ 10, 11: refusals ----
@pytest.mark.parametrize("how,code", [("lineage", "lineage_correction"), ("chain", "lineage_unproven")])
def test_a_changed_lineage_stops_with_a_notice(stream, capsys, how, code):
    stream.go()
    good = stream.stage("2026-01-03")
    path = stream.root / sr.CANDIDATE_POINTER_NAME
    raw = path.read_bytes()
    dump(path, {**good, **({"dataset_lineage_id": "daily3-combined-L002"} if how == "lineage" else
                           {"predecessor_sha256": "f" * 64})})
    capsys.readouterr()
    before = [stream.released(), stream.grades(), len(stream.cycles())]
    stream.go(expect=2)
    stream.go(expect=2)
    out = capsys.readouterr().out
    assert f"REFUSED {code}" in out and hides(good, out)
    assert stream.codes() == ["LOOP_REAL_REFUSED"] and stream.notices()[0]["fault"] == code
    assert [stream.released(), stream.grades(), len(stream.cycles())] == before
    path.write_bytes(raw)                                             # repaired: it goes on by itself
    stream.go()
    assert stream.released() == good["sha256"]


def test_a_failing_check_stops_before_the_grade(stream, monkeypatch, capsys):
    stream.go()
    good = stream.stage("2026-01-03")
    grades = stream.grades()
    ask = WL.LoopRunner._ask
    for step, answer, died in (("check", (2, "    - [R0] x\n    - [V7] x\n"), 0), ("check", (2, "no line"), 1),
                               ("check", (1, ""), 1), ("preview", (99, "DATASET POINTER OR VERSION INVALID\n"), 0),
                               ("preview", (1, "ImportError: made up\n"), 1)):
        with monkeypatch.context() as mp:
            mp.setattr(WL.LoopRunner, "_ask", lambda self, s, *a: answer if s == step else ask(self, s, *a))
            for _ in range(died):
                stream.go()
                assert "died once" in capsys.readouterr().out
            stream.go(expect=2)
        assert "REFUSED CHECK_FAILED" in capsys.readouterr().out
    assert stream.grades() == grades and stream.released() != good["sha256"] and len(stream.cycles()) == 1
    assert set(stream.codes()) == {"LOOP_REAL_REFUSED"}


def test_the_check_reads_the_staged_version(stream, capsys):
    """Item 7's own program finds it: a version file with other bytes than the pointer says. (The status
    before it finds that too; here it is asked alone.)"""
    stream.go()
    cand = stream.stage("2026-01-03")
    r = WL.LoopRunner(stream.watcher, stream.load(), primary_k=20, seal_k=[20])
    r._check_candidate(stream.root / sr.CANDIDATE_POINTER_NAME)
    path = stream.root / cand["filename"]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(WL.LoopRefusal, match="CHECK_FAILED.*V2"):
        r._check_candidate(stream.root / sr.CANDIDATE_POINTER_NAME)


def test_files_that_were_never_set_up_stop_the_first_backlog(stream, capsys):
    (stream.root / "predictions/sealed_pools.jsonl").write_bytes(b"")
    cand = stream.stage("2026-01-03")
    stream.go(expect=2)
    assert "REFUSED STREAM_FILES_NOT_SET_UP" in capsys.readouterr().out and "B176" in stream.notices()[0]["message"]
    assert stream.released() != cand["sha256"]


# ------------------------------------------------------------------------------ 13: exit 3 ----
def test_exit_3_waits_and_tells_once_in_each_period(stream, capsys):
    stream.go()
    cand = stream.stage("2026-01-03")
    delay = stream.ws / "configs/delay.json"
    dump(delay, {"schema": sr.SCHEMA_DELAY, "release_delay_seconds": 2 * 86400})     # item 24 allows no more
    seals = stream.seals()
    for when, told in (("2026-01-04T03:01", 0), ("2026-01-04T15:00", 0), ("2026-01-05T03:02", 1),
                       ("2026-01-05T04:00", 1), ("2026-01-06T02:59", 1)):
        stream.at(when)
        stream.go()
        assert stream.codes().count("LOOP_RELEASE_WAITS") == told, when
        assert stream.released() != cand["sha256"] and stream.seals() == seals
    out = capsys.readouterr().out
    assert hides(cand, out) and staged_label(cand["version_id"]) in out
    assert len([g for g in stream.grades() if g[2] == cand["sha256"]]) == 2     # graded once
    assert len(stream.cycles()) == 2
    stream.at("2026-01-06T03:30")
    stream.go()
    assert stream.released() == cand["sha256"]
    # the midday it would seal for was drawn long ago
    assert stream.last()["reason"] == "seal_too_late" and stream.seals() == seals
    assert stream.codes().count("LOOP_NO_SEAL") == 1


def test_a_version_with_two_new_dates(stream, capsys):
    """After a missed day: every new draw gets its line, so the version is released and the loop goes on."""
    stream.go()
    cand = stream.stage("2026-01-03", "2026-01-04")
    stream.go()
    assert stream.released() == cand["sha256"] and stream.last()["state"] == WL.COMPLETE
    assert sorted(k for k, _, sha in stream.grades() if sha == cand["sha256"]) == [
        (d, s) for d in ("2026-01-03", "2026-01-04") for s in ("evening", "midday")]


@pytest.mark.parametrize("arm,due", [("step6_k20", "2026-01-04"), ("step6_k10", "2026-01-03")])
def test_the_result_is_about_the_newest_draw_sealed_for_the_arm(stream, arm, due):
    stream.go()
    first = stream.root / stream.first["filename"]
    PC.append_sealed(stream.root / "predictions/sealed_pools.jsonl", [PC.build_pool_record(
        arm_id=arm, settings={"made": "up"}, dataset_sha256=stream.first["sha256"], history_rows=PC.load_rows(first),
        target_date="2026-01-04", target_session="midday", pool=list(range(20)), k_requested=20,
        dataset_version_id=stream.first["version_id"])])
    stream.stage("2026-01-03", "2026-01-04")
    stream.go()
    result = json.loads((stream.cycles()[1] / "c13_result.json").read_text())
    assert result["sealed"]["due_target"] == {"date": due, "session": "midday"}


def test_a_lost_stage_report_stops_and_names_the_step_by_hand(stream, capsys):
    stream.go()
    cand = stream.stage("2026-01-03")
    path = stream.root / cand["notes"]["stage_report_path"]
    raw = path.read_bytes()
    path.unlink()
    stream.go(expect=2)
    stream.go(expect=2)
    out = capsys.readouterr().out
    assert "REFUSED STAGE_REPORT_MISMATCH" in out and hides(cand, out)
    n, = stream.notices()
    assert n["fault"] == "STAGE_REPORT_MISMATCH" and "by hand" in n["message"]
    path.write_bytes(raw)
    stream.go()
    assert stream.released() == cand["sha256"] and stream.last()["state"] == WL.COMPLETE


# ------------------------------------------------------------------------------ 16, 18: cuts ----
def test_nothing_reads_a_version_before_its_release(stream, monkeypatch, capsys):
    """An audit hook on this process: V's file is not opened, and no history of it is written, until the
    pointer names V."""
    stream.go()
    cand = stream.stage("2026-01-03")
    seen = []

    def hook(event, args):
        if stream is not None and event == "open" and cand["filename"] in str(args[0]):
            seen.append(stream_released())
    stream_released = stream.released
    sys.addaudithook(hook)
    release = WL.LoopRunner._release_program

    def before(self, step, *a):
        if step == "release":
            assert not seen and not list(self.ws.runs_dir and Path(self.ws.runs_dir).glob("cyc_00002*/*history.json"))
            assert [s for s, _ in stream.watcher.calls] == [6]
        return release(self, step, *a)
    monkeypatch.setattr(WL.LoopRunner, "_release_program", before)
    stream.go()
    seen_now, seen = list(seen), []
    assert seen_now and set(seen_now) == {cand["sha256"]}                 # opened, and only once released


def ended(pid):
    """This process is gone, or only its exit code is left."""
    for _ in range(3000):
        try:
            if Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] == "Z":
                return
        except OSError:
            return
        time.sleep(0.01)
    raise AssertionError("it still runs")


def killed(stream, cut):
    """One look of the loop in a process of its own that `cut` prepares and that ends by SIGKILL."""
    pid = os.fork()
    if pid == 0:
        try:
            signal.alarm(100)
            cut(lambda: os.kill(os.getpid(), signal.SIGKILL))
            stream.go()
        finally:
            os._exit(1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL


ALL = ["status", "check", "preview", "grade", "release"]


@pytest.mark.parametrize("at,later", [
    # the child runs, and the loop dies: before its second journal line or after it; the child dies too, or works on
    ("status", ALL), ("check", ALL), ("preview", ALL), ("grade, one line", ALL[3:]), ("grade", ALL[3:]),
    ("grade works on, one line", ALL[4:]), ("grade works on", ALL[4:]), ("release, one line", ALL[4:]),
    ("release", ALL[4:]), ("release works on", []), ("step 6, one line", []), ("step 6", []), ("step 6 sealed", ["status"]),
    # right after a function of the loop
    ("_need_files", ALL), ("_new_cycle_dir", ALL), ("pin", ALL[3:]), ("grade()", ALL[4:]), ("_judge", ALL[4:]),
    ("_release_version", []), ("_open_released", []), ("check_and_decide", []), ("_limit_step6", []),
    ("run_steps", ["status"]), ("readback", ["status"]), ("_complete", ["status"])])
def test_a_kill_at_each_step(stream, monkeypatch, at, later, capsys):
    """SIGKILL at each step of one ordinary day; the next start goes on at the first step not done: one grade
    for each draw, one release, one seal, and he is not troubled. (A check that was answered before the version
    was pinned is written down nowhere, and it is asked again; it changes nothing.)"""
    stream.go()
    cand, pid_file = stream.stage("2026-01-03"), stream.tmp / "child_pid"
    step, one_line = at.split(",")[0].replace(" works on", ""), at.endswith("one line")

    def cut(die):
        real, now = WL.subprocess.Popen, []
        child, started, step6 = WL.LoopRunner._run_child, WL.ChildJournal.started, stream.watcher._step6

        def popen(argv, **k):
            p = real(argv, **k)
            if now and now[-1] == step:
                pid_file.write_text(str(p.pid))
                if "works on" not in at:
                    os.killpg(p.pid, signal.SIGKILL)
                if one_line or step in ALL[:3]:
                    die()
            return p

        def second_line(self, key, pid):
            if step == "step 6" and one_line:
                die()
            started(self, key, pid)
            die()
        if step in ALL and at != "grade()":
            WL.subprocess.Popen = popen
            WL.LoopRunner._run_child = lambda self, f, kind, s, *a: (now.append(s), child(self, f, kind, s, *a))[1]
            WL.ChildJournal.started = lambda self, *a: second_line(self, *a) if now[-1] == step else started(self, *a)
        elif step == "step 6":
            WL.StepHook.started = lambda hook, *a: second_line(hook.journal, *a)
        elif at == "step 6 sealed":        # (its last journal line is not written)
            stream.watcher._step6 = lambda *a: (step6(*a), die())
        else:
            name = at.rstrip("()")
            whole = getattr(WL.LoopRunner, name)
            setattr(WL.LoopRunner, name, lambda *a, **k: (whole(*a, **k), die()))
    killed(stream, cut)
    if pid_file.exists():
        ended(int(pid_file.read_text()))
    assert (stream.released() == cand["sha256"]) == ("release" not in later)
    order, child = [], WL.LoopRunner._run_child
    monkeypatch.setattr(WL.LoopRunner, "_run_child", lambda self, f, kind, s, *a: (
        order.append(s), child(self, f, kind, s, *a))[1])
    stream.go()
    assert order == later
    assert stream.released() == cand["sha256"] and stream.last()["state"] == (
        WL.COMPLETE_RECOVERED if at in ("step 6 sealed", "run_steps", "readback") else WL.COMPLETE)
    assert sorted(k for k, _, sha in stream.grades() if sha == cand["sha256"]) == [
        ("2026-01-03", "evening"), ("2026-01-03", "midday")]
    assert len([x for x in stream.world.lines() if x.get("phase") == "released" and x["sha256"] == cand["sha256"]]) == 1
    assert stream.seals() == [("2026-01-03", "midday"), ("2026-01-04", "midday")] and stream.codes() == []


def test_a_child_that_still_runs_is_waited_for(stream, capsys):
    """Killed between the two journal lines while the child lives: refused as before, and nothing is killed.
    When the child has ended the next start goes on. A line of an older loop, without the mark, stays refused."""
    stream.go()
    cand, pid_file = stream.stage("2026-01-03"), stream.tmp / "child_pid"

    def cut(die):
        def one_line(self, key, pid):
            os.kill(pid, signal.SIGSTOP)
            pid_file.write_text(str(pid))
            die()
        WL.ChildJournal.started = one_line
    killed(stream, cut)
    pid = int(pid_file.read_text())
    try:
        for _ in range(2):
            stream.go(expect=2)
            assert "REFUSED CHILD_UNKNOWN" in capsys.readouterr().out
        assert WL.pid_alive(pid, None) and stream.released() != cand["sha256"]
    finally:
        os.kill(pid, signal.SIGCONT)
    ended(pid)
    journal = stream.cycles()[-1] / "children.jsonl"
    raw = journal.read_bytes()
    assert raw.count(b"\n") == 1 and json.loads(raw)["mark"]
    line = json.loads(raw)
    line.pop("mark")
    journal.write_text(json.dumps(line) + "\n")
    stream.go(expect=2)
    journal.write_bytes(raw)
    stream.go()
    assert stream.released() == cand["sha256"] and stream.last()["state"] == WL.COMPLETE
    assert len([g for g in stream.grades() if g[2] == cand["sha256"]]) == 2


@pytest.mark.parametrize("who,gone", [("the child", False), ("a copy of the loop", False), ("another program", True),
                                      ("a step that hides", False), ("another that hides", True)])
def test_who_is_taken_for_the_child(stream, monkeypatch, who, gone):
    ws, mark = stream.load(), "1:1"
    words = {"a copy of the loop": ["--loop"], "a step that hides": ["prediction_generator.py"]}.get(who, ["other"])
    p = subprocess.Popen([sys.executable, "-c", "import time; print(1, flush=True); time.sleep(60)", *words], cwd=ws.root,
                         stdout=subprocess.PIPE, env={**os.environ, **({WL.CHILD_MARK: mark} if who == "the child" else {})})
    read = Path.read_bytes

    def hidden(path):
        if str(path) == f"/proc/{p.pid}/environ":
            raise PermissionError(13, "made up")
        return read(path)
    try:
        p.stdout.readline()
        if "hides" in who:
            monkeypatch.setattr(Path, "read_bytes", hidden)
        assert WL.marked_child_gone(ws, mark) is gone
    finally:
        p.kill()
        p.wait()
    assert WL.marked_child_gone(ws, mark) is True


@pytest.mark.parametrize("before", ["check", "grade", "release", "step 6"])
def test_a_stop_ends_the_look_and_the_cycle_goes_on_later(stream, monkeypatch, before, capsys):
    stream.go()
    cand = stream.stage("2026-01-03")
    child = WL.LoopRunner._run_child
    if before == "step 6":
        opened = WL.LoopRunner.check_and_decide
        monkeypatch.setattr(WL.LoopRunner, "check_and_decide",
                            lambda *a: (opened(*a), stream.halt.write_text("made-up stop"))[0])
    else:
        def stop(self, folder, kind, step, *a):
            if step == before:
                stream.halt.write_text("made-up stop")
            return child(self, folder, kind, step, *a)
        monkeypatch.setattr(WL.LoopRunner, "_run_child", stop)
    stream.go()
    assert "[LOOP] halt" in capsys.readouterr().out and len(stream.seals()) == 1
    assert (stream.released() == cand["sha256"]) == (before == "step 6")
    stream.halt.unlink()
    monkeypatch.setattr(WL.LoopRunner, "_run_child", child)
    if before == "step 6":
        monkeypatch.setattr(WL.LoopRunner, "check_and_decide", opened)
    stream.go()
    assert stream.released() == cand["sha256"] and len(stream.seals()) == 2 and stream.codes() == []


def test_a_run_in_flight_keeps_its_version(stream, capsys):
    """While Step 6 works, the next version is staged; Step 6's input does not change and nothing starts."""
    step6 = stream.watcher.run_step

    def busy(step, params, _loop=None):
        rc = step6(step, params, _loop)
        if len(stream.watcher.calls) == 2:
            stream.stage("2026-01-04")
        return rc
    stream.watcher.run_step = busy
    stream.go()
    cand = stream.stage("2026-01-03")
    stream.go()
    assert stream.last()["dataset"]["sha256"] == cand["sha256"] == stream.released()
    assert stream.last()["state"] == WL.COMPLETE and [s for s, _ in stream.watcher.calls] == [6, 6]
    stream.go()
    assert [s for s, _ in stream.watcher.calls] == [6, 6, 6] and stream.seals()[-1] == ("2026-01-05", "midday")


# ------------------------------------------------------------------------------ 14, 15: seals ----
@pytest.mark.parametrize("mode,alone", [("cut_inside_first_row", False), ("cut_before_newline", True),
                                        ("ledger_no_receipts", False), ("ledger_no_receipts", True)])
def test_a_partial_seal_does_not_stop_the_loop(stream, mode, alone, capsys):
    """The seal of 01-04 is cut short: the cycle ends without a seal, the draw is graded as damaged by the
    grader and released as not counted, and the next seals are whole."""
    stream.go()
    stream.stage("2026-01-03")
    stream.watcher.modes[6] = mode
    stream.watcher.step_dies_alone = alone
    if alone:                           # Step 6 alone dies: the same look ends the cycle
        stream.go()
        assert (stream.last()["state"], stream.last()["reason"]) == (WL.COMPLETE_UNSEALED, "partial_seal")
    else:                               # both die: the next look finds the cut seal
        with pytest.raises(lane.SimKill):
            stream.go()
    stream.watcher.modes[6] = "ok"
    cand = stream.stage("2026-01-04")
    stream.go()
    first = json.loads((stream.cycles()[1] / "cycle.json").read_text())
    assert (first["state"], first["reason"]) == (WL.COMPLETE_UNSEALED, "partial_seal")
    assert stream.released() == cand["sha256"] and stream.last()["state"] == WL.COMPLETE, stream.state()
    states = [st for k, st, sha in stream.grades() if sha == cand["sha256"] and k == ("2026-01-04", "midday")]
    assert states and not {"GRADED_HIT", "GRADED_MISS"} & set(states), states
    assert "LOOP_NO_SEAL" in stream.codes()
    cand = stream.stage("2026-01-05")
    stream.go()
    assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"]
    assert ("2026-01-05", "midday") in [k for k, st, _ in stream.grades() if st in ("GRADED_HIT", "GRADED_MISS")]


def test_a_step_6_that_fails_without_a_seal_stops_and_he_is_told(stream):
    stream.go()
    cand, seals = stream.stage("2026-01-03"), stream.seals()
    stream.watcher.modes[6] = "fail"
    stream.go()                                                       # the first failure: tried again
    assert stream.codes() == [] and not (stream.cycles()[-1] / "cycle.json").exists()
    stream.go(expect=1)
    assert (stream.last()["state"], stream.last()["reason"]) == (WL.STOPPED, "step_failed")
    assert stream.codes() == ["LOOP_CYCLE_STOPPED"] and stream.seals() == seals and stream.released() == cand["sha256"]


# ------------------------------------------------------------------------------ after the attack l163a ----
@pytest.mark.parametrize("how", ["finished late", "stopped, nothing sealed", "stopped, sealed in time",
                                 "late, and the loop died"])
def test_a_seal_at_or_after_the_draw_time(stream, how):
    """Step 6 gets the time that is left; a pool sealed at or after the draw time is not handed on, and he
    is told once. (WATCHER's answer to a step it stopped has no return code.)"""
    step6, limits = stream.watcher.run_step, []

    def slow(step, params, _loop=None):
        limits.append(stream.watcher.config.step_timeout_overrides[6])
        if len(stream.watcher.calls) != 1:
            return step6(step, params, _loop)
        if how == "stopped, nothing sealed":
            stream.watcher.modes[6] = "fail"
        if how == "stopped, sealed in time":
            step6(step, params, _loop)
        stream.at("2026-01-04T21:00")                       # 13:00 in Los Angeles: the midday's own time
        if how == "stopped, sealed in time":
            return {"success": False, "error": "Timeout"}
        got = step6(step, params, _loop)
        if how == "late, and the loop died":
            raise lane.SimKill("dead")
        return got if how == "finished late" else {"success": False, "error": "Timeout"}
    stream.watcher.run_step = slow
    stream.go()
    stream.stage("2026-01-03")
    if how == "late, and the loop died":
        with pytest.raises(lane.SimKill):
            stream.go()
    stream.go()
    stream.watcher.modes[6] = "ok"
    assert limits[:2] == [120, 120]                         # WATCHER's own limit is the shorter one here
    cycle = json.loads((stream.cycles()[1] / "cycle.json").read_text())
    if how == "stopped, sealed in time":
        assert cycle["state"] == WL.COMPLETE and stream.codes() == []
    else:
        assert (cycle["state"], cycle["reason"]) == (WL.COMPLETE_UNSEALED, "seal_too_late")
        assert cycle["hand_on"]["kind"] == "none" and stream.codes() == ["LOOP_NO_SEAL"]
        assert ("at or after" in stream.notices()[0]["message"]) == (how != "stopped, nothing sealed")
    cand = stream.stage("2026-01-04")
    stream.go()
    assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"]
    assert stream.codes().count("LOOP_NO_SEAL") == (how != "stopped, sealed in time")


def draw_time_switch(stream, mode):
    """The owner's switch, in the folder of the stream itself."""
    (stream.root / "watcher_policies.json").write_text(json.dumps({"grade_draw_time": {"mode": mode}}))


@pytest.mark.parametrize("switch", ["off", "on", "as created"])
@pytest.mark.parametrize("by", ["loop", "chapter_13_diagnostics.py", "chapter_13_orchestrator.py"])
def test_items_52_53_a_pool_sealed_at_the_draw_time_is_not_counted_with_the_switch_on(stream, by, switch):
    """Items 52/53: Step 6 finishes at 13:00 in Los Angeles, the midday's own time; its outcome becomes
    known only later. The same answer whether the loop grades or a person starts Chapter 13 by hand, with
    no option for it. Off: the grader's other rules count it, as before. On: ERROR_NOT_FROZEN naming the
    draw time; the draw sealed in time carries its draw time; the loop's release goes on. As created (s950a):
    nothing is written by hand; create --real put main's own switch and draw times in the stream's folder."""
    if switch == "as created":
        for rel in ("watcher_policies.json", sr.SCRAPER_CONFIG_REL):
            assert (stream.root / rel).read_bytes() == (REPO / rel).read_bytes(), rel
        switch = "on"
    else:
        draw_time_switch(stream, switch)
    step6 = stream.watcher.run_step

    def late(step, params, _loop=None):
        if len(stream.watcher.calls) == 1:
            stream.at("2026-01-04T21:00")                   # 13:00 in Los Angeles: the midday's own time
        return step6(step, params, _loop)
    stream.watcher.run_step = late
    stream.go()
    stream.stage("2026-01-03")
    stream.go()
    cycle = json.loads((stream.cycles()[1] / "cycle.json").read_text())
    assert (cycle["state"], cycle["reason"]) == (WL.COMPLETE_UNSEALED, "seal_too_late")
    cand = stream.stage("2026-01-04")
    if by == "loop":
        stream.go()
        assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"]
        block = stream.last("c13_result")["sealed"]
        assert (block.get("draw_times_config") or {}).get("path") == (
            str(stream.root / sr.SCRAPER_CONFIG_REL) if switch == "on" else None)
        assert stream.codes().count("LOOP_NO_SEAL") == 1
    else:
        def by_hand():
            return subprocess.run([sys.executable, str(stream.ws / by), "--pool-source", "sealed",
                                  "--dataset-pointer", str(stream.root / sr.CANDIDATE_POINTER_NAME),
                                  "--sealed-ledger", str(stream.root / "predictions/sealed_pools.jsonl"),
                                  "--pool-grades", str(stream.root / sr.POOL_GRADES_REL),
                                  "--outcome-known-log", str(stream.root / sr.OUTCOME_KNOWN_REL), "--sealed-arm", "step6_k20",
                                  *(["--once", "--json", "--no-llm"] if "orchestrator" in by else [])],
                                 cwd=stream.ws, capture_output=True, text=True, timeout=300)

        if switch == "on":                  # Beta R1 Q1: its file damaged for a moment: no grade, a plain reason
            policy, ledger = stream.root / "watcher_policies.json", stream.root / sr.POOL_GRADES_REL
            good, before = policy.read_bytes(), ledger.read_bytes()
            policy.write_bytes(good[:-3])
            got = by_hand()
            # the orchestrator answers 0 and, on a version not released yet, says "error" without the reason, as on main
            want = '"outcome": "error"' if "orchestrator" in by else str(policy)
            assert want in got.stdout + got.stderr, (got.returncode, got.stdout[-1500:], got.stderr[-1500:])
            assert got.returncode != 0 or "orchestrator" in by
            assert ledger.read_bytes() == before
            policy.write_bytes(good)
        got = by_hand()
        assert got.returncode in (0, 1), (got.returncode, got.stdout[-1500:], got.stderr[-1500:])
    grades = [g for g in PC._read_grades(str(stream.root / sr.POOL_GRADES_REL)) if g.get("ledger_line") is not None]
    late_g = [g for g in grades if PC.draw_key(g["target"]) == ("2026-01-04", "midday")
              and g["grading_dataset_sha256"] == cand["sha256"]]
    in_time = [g for g in grades if PC.draw_key(g["target"]) == ("2026-01-03", "midday")
               and g["state"] in PC.IN_HIT_RATE]
    assert len(late_g) == 1 and in_time
    if switch == "on":
        assert late_g[0]["state"] == PC.ERROR_NOT_FROZEN and not late_g[0]["in_hit_rate"]
        assert "draw time 2026-01-04T21:00:00Z" in late_g[0]["reason"]
        assert in_time[0]["draw_time_utc"] == "2026-01-03T21:00:00.000000Z"
    else:
        assert late_g[0]["state"] in PC.IN_HIT_RATE and "draw_time_utc" not in in_time[0]


def test_step_6_gets_the_time_that_is_left(stream, monkeypatch):
    """Half an hour before the draw time: WATCHER's limit for Step 6 is that half hour, and the next cycle
    has the usual one again. No time left at the last moment: Step 6 does not start."""
    limits, step6 = [], stream.watcher.run_step
    stream.watcher.run_step = lambda *a, **k: (
        limits.append(stream.watcher.config.step_timeout_overrides[6]), step6(*a, **k))[1]
    stream.at("2026-01-03T20:30")
    stream.go()
    stream.stage("2026-01-03")
    stream.go()
    assert 29.9 < limits[0] <= 30 and limits[1] == 120
    stream.stage("2026-01-04")
    boundary = WL.write_pre_seal_boundary
    monkeypatch.setattr(WL, "write_pre_seal_boundary", lambda *a: (boundary(*a), stream.at("2026-01-05T21:00"))[0])
    stream.go()
    assert len(limits) == 2 and stream.last()["reason"] == "seal_too_late" and stream.codes() == ["LOOP_NO_SEAL"]


@pytest.mark.parametrize("target", [{"date": "2026-01-03"}, {"date": ["x"], "session": "midday"}, "text"])
def test_a_ledger_line_without_a_whole_target_does_not_stop_the_loop(stream, target):
    stream.go()
    with open(stream.root / "predictions/sealed_pools.jsonl", "ab") as f:
        f.write(json.dumps({"arm_id": "step6_k20", "schema": "tfm.e2e.pool.v1", "target": target}).encode() + b"\n")
    for d in ("2026-01-03", "2026-01-04"):
        cand = stream.stage(d)
        stream.go()
        assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"]
        assert (d, "midday") in [k for k, st, _ in stream.grades() if st in ("GRADED_HIT", "GRADED_MISS")]
    states = [json.loads(x)["state"] for x in (stream.root / sr.POOL_GRADES_REL).read_text().splitlines()]
    assert "ERROR_MALFORMED" in states
    assert set(stream.codes()) <= {"SEAL_DAMAGED"}      # the grader's own, when the line names no draw at all


@pytest.mark.parametrize("lost", ["result", "result and request"])
def test_a_grade_that_was_cut_is_finished(stream, monkeypatch, lost):
    """The grader dies after its grade lines: the next look brings the trigger decision, one grade per draw
    and one request."""
    stream.go()
    cand, child, kept = stream.stage("2026-01-03"), WL.LoopRunner._run_child, []

    def cut(self, folder, kind, step, argv, *a):
        rc = child(self, folder, kind, step, argv, *a)
        if step == "grade":
            Path(argv[argv.index("--result-json") + 1]).unlink()
            request = Path(argv[argv.index("--audit-request-path") + 1])
            kept.append(request.read_bytes())
            if lost != "result":
                request.unlink()
            raise lane.SimKill("dead")
        return rc
    monkeypatch.setattr(WL.LoopRunner, "_run_child", cut)
    with pytest.raises(lane.SimKill):
        stream.go()
    before = stream.grades()
    monkeypatch.setattr(WL.LoopRunner, "_run_child", child)
    stream.go()
    assert stream.grades() == before and stream.last()["state"] == WL.COMPLETE and stream.codes() == []
    result, request = stream.last("c13_result"), stream.cycles()[-1] / "c13_request_audit_only.json"
    assert result["outcome"] == "pending_approval" and result["result"]["steps"]["triggers"]["should_trigger"] is True
    assert result["approval_request"]["sha256"] == WL.sha256_file(request) and stream.released() == cand["sha256"]
    assert (request.read_bytes() == kept[0]) == (lost == "result")


def test_a_request_of_another_cycle_is_not_taken(stream, monkeypatch):
    stream.go()
    stream.stage("2026-01-03")
    child = WL.LoopRunner._run_child

    def cut(self, folder, kind, step, argv, *a):
        if step == "grade":
            dump(Path(argv[argv.index("--audit-request-path") + 1]), {
                "schema": "tfm.c13.audit_only_request.v1", "status": "audit_only", "request_id": "x",
                "audit_context": {"loop_cycle_id": "cyc_other"}, "evaluation": {}})
            argv.append("--loop-cycle-retry")
        return child(self, folder, kind, step, argv, *a)
    monkeypatch.setattr(WL.LoopRunner, "_run_child", cut)
    stream.go()
    stream.go(expect=1)
    assert stream.last()["reason"] == "c13_error"


def test_the_notice_says_not_counted_only_when_it_is_so(stream):
    """Two arms, both lines written, the receipt of the primary one only: the grader counts it."""
    step6, two = stream.watcher._step6, ("--loop-seal-k", "20", "10")

    def half(params, mode):
        step6(params, "ok")
        if mode == "half":
            path = Path(PC.receipts_path(params["seal_pool_ledger"]))
            path.write_bytes(b"".join(path.read_bytes().splitlines(True)[:-1]))
            raise lane.SimKill("half")
        return 0
    stream.watcher._step6, stream.watcher.step_dies_alone = half, True
    stream.go(*two)
    stream.stage("2026-01-03")
    stream.watcher.modes[6] = "half"
    stream.go(*two)
    stream.watcher.modes[6] = "ok"
    (n,), cand = stream.notices(), stream.stage("2026-01-04")
    assert n["reason"] == "partial_seal" and "not counted" not in n["message"] and "decides" in n["message"]
    stream.go(*two)
    assert stream.last("c13_result")["sealed"]["counted_due"] is True and stream.released() == cand["sha256"]


def test_a_system_error_is_told_once_without_its_text(stream, capsys):
    """A file cannot be read for two looks: one notice, no path and no name; then it goes on, and the
    same error on another day is told again."""
    stream.go()
    ledger, backlog = stream.root / "predictions/sealed_pools.jsonl", WL.LoopRunner._backlog_open

    def shut(self):
        raise PermissionError(13, "Permission denied", str(ledger))
    for n, d in enumerate(("2026-01-03", "2026-01-04"), 1):
        cand = stream.stage(d)
        capsys.readouterr()
        WL.LoopRunner._backlog_open = shut
        try:
            stream.go(expect=2)
            stream.go(expect=2)
        finally:
            WL.LoopRunner._backlog_open = backlog
        out = capsys.readouterr().out
        assert "REFUSED SYSTEM_ERROR" in out and "EACCES" in out and "Traceback" not in out
        assert stream.codes() == ["LOOP_SYSTEM_ERROR"] * n
        for text in (out, stream.notices()[-1]["message"]):
            assert hides(cand, text) and str(stream.root) not in text and "Permission" not in text
        stream.go()
        assert stream.released() == cand["sha256"] and stream.last()["state"] == WL.COMPLETE


@pytest.mark.parametrize("kind", ["step 6", "chapter 13 dies", "chapter 13 says error"])
def test_one_failure_is_tried_again_at_the_next_look(stream, monkeypatch, capsys, kind):
    """No stop, no notice, nothing graded, asked for or sealed twice."""
    stream.go()
    cand, child, block = stream.stage("2026-01-03"), WL.LoopRunner._run_child, stream.ws / "diagnostics_history"
    if kind == "step 6":
        stream.watcher.modes[6] = "fail"
    elif kind == "chapter 13 dies":
        monkeypatch.setattr(WL.LoopRunner, "_run_child", lambda self, f, k, step, *a: 137 if step == "grade" and (
            child(self, f, k, step, *a), (Path(f) / "c13_result.json").unlink()) else child(self, f, k, step, *a))
    else:
        shutil.rmtree(block)
        block.write_text("in the way")
    stream.go()
    assert "failed once; the next look tries it again" in capsys.readouterr().out
    monkeypatch.setattr(WL.LoopRunner, "_run_child", child)
    stream.watcher.modes[6] = "ok"
    if kind == "chapter 13 says error":
        block.unlink()
    stream.go()
    assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"] and stream.codes() == []
    assert len(stream.cycles()) == len(stream.seals()) == 2
    keys = [(k, sha) for k, _, sha in stream.grades()]
    assert len(keys) == len(set(keys)) and stream.last("c13_result")["outcome"] == "pending_approval"


def of_another_model(stream):
    """Step 6 seals its next pools with another model's sidecar; gives back the way it sealed before."""
    records = stream.watcher._records
    stream.watcher._records = (lambda *a, **k: [
        PC.build_pool_record(arm_id=r["arm_id"], settings={"made": "up"}, dataset_sha256=r["dataset_sha256"],
                             history_rows=PC.load_rows(a[0]["lottery_history"]), target_date=r["target"]["date"],
                             target_session=r["target"]["session"], pool=r["pool"], k_requested=20,
                             dataset_version_id=r["dataset_version_id"],
                             extra={"w2_input": {"sidecar_sha256": "0" * 64}}) for r in records(*a, **k)])
    return records


def put_aside(stream, text):
    """What the notice tells him to do, read from its words."""
    m = re.search(r"move (cycle\.json)( and c13_result\.json)? out of loop_runs/(\S+) ", text)
    aside = stream.tmp / f"aside_{len(list(stream.tmp.glob('aside_*')))}"
    aside.mkdir()
    for name in ("cycle.json", "c13_result.json") if m[2] else ("cycle.json",):
        shutil.move(stream.ws / "loop_runs" / m[3] / name, aside / name)


@pytest.mark.parametrize("kind", ["step 6 fails", "step 6 fails on the first day", "chapter 13 dies",
                                  "chapter 13 says error", "no grade of the seal", "other model", "foreign"])
def test_the_written_step_brings_a_stopped_cycle_back(stream, monkeypatch, capsys, kind):
    """After each kind of stop he does what the notice says; nothing is graded, asked for or sealed twice."""
    first, child, judge = kind.endswith("first day"), WL.LoopRunner._run_child, WL.LoopRunner._judge
    if not first:
        stream.go()
        stream.stage("2026-01-03")
    if kind.startswith("step 6"):
        stream.watcher.modes[6] = "fail"
    elif kind == "foreign":
        stream.watcher.modes[6] = "foreign"
    elif kind == "chapter 13 dies":
        monkeypatch.setattr(WL.LoopRunner, "_run_child", lambda self, f, k, step, *a: (
            child(self, f, k, step, *a), (Path(f) / "c13_result.json").unlink(), 137)[2] if step == "grade" else
            child(self, f, k, step, *a))
    elif kind == "chapter 13 says error":           # its history folder cannot be made
        block = stream.ws / "diagnostics_history"
        shutil.rmtree(block)
        block.write_text("in the way")
    elif kind == "no grade of the seal":
        path = stream.root / sr.POOL_GRADES_REL
        saved = path.read_bytes()
        monkeypatch.setattr(WL.LoopRunner, "_judge", lambda *a: (path.write_bytes(saved), judge(*a))[1])
    elif kind == "other model":
        records = of_another_model(stream)
    if kind.startswith(("step 6", "chapter 13")):
        stream.go()                                                   # tried again once before the stop
    stream.go(expect=1)
    why = stream.last()["reason"]
    assert stream.last()["state"] == WL.STOPPED and stream.codes() == ["LOOP_CYCLE_STOPPED"]
    capsys.readouterr()
    stream.go(expect=2)
    text = stream.notices()[0]["message"]
    assert "move cycle.json" in capsys.readouterr().out
    monkeypatch.setattr(WL.LoopRunner, "_run_child", child)
    monkeypatch.setattr(WL.LoopRunner, "_judge", judge)
    stream.watcher.modes[6] = "ok"
    if kind == "other model":
        stream.watcher._records = records
    if kind == "chapter 13 says error":
        block.unlink()
    put_aside(stream, text)
    stream.go(expect=1 if kind == "foreign" else 0)
    assert len(stream.seals()) == len(set(stream.seals())) == (1 if first else 2)
    if kind == "foreign":                           # it stays stopped: a seal of other data needs a look
        assert stream.last()["reason"] == why == "readback_mismatch"
        return
    assert stream.last()["state"] in (WL.COMPLETE, WL.COMPLETE_RECOVERED)
    graded = [(k, sha) for k, _, sha in stream.grades()]
    assert len(graded) == len(set(graded))
    if kind.startswith(("chapter", "no grade")):    # the decision for the graded draw is made
        assert stream.last("c13_result")["outcome"] == "pending_approval"
    d = "2026-01-03" if first else "2026-01-04"
    cand = stream.stage(d)
    stream.go()
    assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"]
    assert (d, "midday") in [k for k, st, _ in stream.grades() if st in ("GRADED_HIT", "GRADED_MISS")]


# ------------------------------------------------------------------------------ after the read l170a ----
def poll(stream, expect=0, cycles=1):
    return stream.go("--loop-poll-seconds", "0.01", expect=expect, cycles=cycles)


@pytest.mark.parametrize("step", ["status", "check", "preview", "release"])
def test_a_program_that_dies_once_does_not_end_the_loop(stream, monkeypatch, step):
    """A polling loop asks it again and goes on, without a notice. Dead twice in a row: it ends, he is told."""
    stream.go()
    cand, child, dead = stream.stage("2026-01-03"), WL.LoopRunner._run_child, []

    def dies(self, folder, kind, s, argv, *a):
        if s == step and dead and dead.pop():
            argv = [sys.executable, "-c", "raise SystemExit(137)"]
        return child(self, folder, kind, s, argv, *a)
    monkeypatch.setattr(WL.LoopRunner, "_run_child", dies)
    dead[:] = [True, True]
    poll(stream, expect=2)
    assert not dead and stream.codes() == ["LOOP_REAL_REFUSED"] and stream.released() != cand["sha256"]
    dead[:] = [True]
    poll(stream)
    assert stream.released() == cand["sha256"] and stream.last()["state"] == WL.COMPLETE
    cand, dead[:] = stream.stage("2026-01-04"), [True]              # one death for each version is no row
    poll(stream)
    assert stream.released() == cand["sha256"] and stream.codes() == ["LOOP_REAL_REFUSED"]
    assert len(stream.grades()) == len({(k, sha) for k, _, sha in stream.grades()})


@pytest.mark.parametrize("answer", [{"error": "no memory"}, {"error": "x", "blocked_by": "preflight_hard_failure"}])
def test_step_6_blocked_before_its_child_is_tried_again(stream, answer):
    """Nothing was journalled by WATCHER: one more try all the same, and the second time in a row it stops."""
    real, blocked = stream.watcher.run_step, [1]
    stream.watcher.run_step = lambda *a, **k: (
        {"success": False, **answer} if blocked and blocked.pop() else real(*a, **k))
    poll(stream)                                    # also before the first seal of the stream
    stream.stage("2026-01-03")
    blocked[:] = [1]
    poll(stream)
    assert stream.last()["state"] == WL.COMPLETE and len(stream.seals()) == 2 and stream.codes() == []
    stream.stage("2026-01-04")
    blocked[:] = [1, 1]
    poll(stream, expect=1)
    assert not blocked and stream.last()["reason"] == "step_failed" and stream.codes() == ["LOOP_CYCLE_STOPPED"]


@pytest.mark.parametrize("again", [False, True])
def test_a_grade_without_the_outcome_known_log_is_made_again(stream, monkeypatch, again):
    """The log could not be read during one grade: while that lasts the loop waits, then the version is
    graded again. The same fault in that grade too: it stops, he is told, and the written step helps."""
    stream.go()
    cand, child = stream.stage("2026-01-03"), WL.LoopRunner._run_child
    log, faults = stream.root / "predictions/outcome_known.jsonl", [1, 1] if again else [1]

    def lock(self, folder, kind, step, *a):
        if step == "grade" and faults and faults.pop():
            log.chmod(0)
        try:
            return child(self, folder, kind, step, *a)
        finally:
            if step == "grade" and again:
                log.chmod(0o644)
    monkeypatch.setattr(WL.LoopRunner, "_run_child", lock)
    if again:
        poll(stream, expect=1)
        assert stream.last()["reason"] == "outcome_known_log_unreadable" and stream.codes() == ["LOOP_CYCLE_STOPPED"]
        put_aside(stream, stream.notices()[0]["message"])
    else:
        stream.go()
        assert stream.released() != cand["sha256"] and (stream.cycles()[-1] / "c13_result.json").exists()
        log.chmod(0o644)
        stream.go()
    stream.go()
    assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"]
    assert dict((k, st) for k, st, _ in stream.grades())[("2026-01-03", "midday")] in ("GRADED_HIT", "GRADED_MISS")
    assert stream.last("c13_result")["outcome"] == "pending_approval" and len(stream.seals()) == 2
    assert len(stream.codes()) == again


@pytest.mark.parametrize("how", ["exit 1", "the loop died"])
def test_a_second_look_asks_which_model_sealed(stream, how):
    """The seal is whole, but another model's, and Step 6 or the loop dies after it: it stops and he is told.
    The written step hands it on, because this stop was the word."""
    stream.go()
    stream.stage("2026-01-03")
    records, step6 = of_another_model(stream), stream.watcher.run_step

    def run_step(*a, **k):
        step6(*a, **k)
        if how == "the loop died":
            raise lane.SimKill("dead")
        return {"success": False, "return_code": 1}
    stream.watcher.run_step = run_step
    if how == "the loop died":
        with pytest.raises(lane.SimKill):
            stream.go()
    else:
        stream.go()
    assert stream.codes() == []
    stream.go(expect=1)
    assert (stream.last()["state"], stream.last()["reason"]) == (WL.STOPPED, "w2_input_mismatch")
    assert stream.codes() == ["LOOP_CYCLE_STOPPED"] and len(stream.seals()) == 2
    stream.watcher._records, stream.watcher.run_step = records, step6
    put_aside(stream, stream.notices()[0]["message"])
    stream.go()
    assert stream.last()["state"] == WL.COMPLETE_RECOVERED and len(stream.seals()) == 2


def test_after_the_written_step_the_count_begins_anew(stream):
    """Two failures stop the cycle, he does the step, two more stop it again: two tries each time, and told
    each time. The step after a stop for another cause hands no pool of another model on."""
    stream.go()
    stream.stage("2026-01-03")
    stream.watcher.modes[6] = "fail"
    for n in (1, 2):
        before = len(stream.watcher.calls)
        poll(stream, expect=1)
        assert len(stream.watcher.calls) - before == 2 and stream.codes() == ["LOOP_CYCLE_STOPPED"] * n
        stream.go(expect=2)                                         # without the step: refused, not told again
        assert len(stream.codes()) == n
        put_aside(stream, stream.notices()[-1]["message"])
    stream.watcher.modes[6], step6 = "ok", stream.watcher.run_step
    of_another_model(stream)
    stream.watcher.run_step = lambda *a, **k: (step6(*a, **k), {"success": False, "return_code": 1})[1]
    stream.go()
    stream.go(expect=1)
    assert stream.last()["reason"] == "w2_input_mismatch" and len(stream.codes()) == 3


def test_an_error_that_is_no_system_error_is_told_once(stream, capsys):
    stream.go()
    with open(stream.root / "predictions/sealed_pools.jsonl", "ab") as f:
        f.write(json.dumps({"arm_id": "step6_k20", "target": {"date": "9999-12-31", "session": "evening"}}).encode() + b"\n")
    cand = stream.stage("2026-01-03")
    capsys.readouterr()
    stream.go(expect=2)
    stream.go(expect=2)
    out = capsys.readouterr().out
    assert stream.codes() == ["LOOP_SYSTEM_ERROR"] and "ValueError" in stream.notices()[0]["message"]
    assert "Traceback" not in out and "out of range" not in out and hides(cand, out)


def test_a_waiting_look_ends_a_system_error(stream, monkeypatch):
    def full(self):
        raise OSError(28, "no space")
    stream.go()
    for n in (1, 2):
        with monkeypatch.context() as mp:
            mp.setattr(WL.LoopRunner, "_next_version", full)
            stream.go(expect=2)
        assert stream.codes() == ["LOOP_SYSTEM_ERROR"] * n
        stream.go()                                                 # nothing to do: a look that waits


def test_one_short_day_does_not_shorten_the_next(stream):
    """In one run of the loop, with WATCHER's own rule: a limit that was set is the limit it answers."""
    config, limits, step6 = stream.watcher.config, [], stream.watcher.run_step
    config.get_step_timeout_minutes = lambda step: (config.step_timeout_overrides or {}).get(step, 120)

    def run_step(*a, **k):
        limits.append(config.step_timeout_overrides[6])
        got = step6(*a, **k)
        if len(limits) == 1:
            stream.stage("2026-01-03")
        return got
    stream.watcher.run_step = run_step
    stream.at("2026-01-03T20:30")
    stream.go(cycles=2)
    assert 29.9 < limits[0] <= 30 and limits[1:] == [120]


def test_the_very_moment_of_the_draw_is_too_late(stream, monkeypatch):
    """At the draw time itself, before Step 6 and for a finished seal; one late arm of two is enough."""
    r = WL.LoopRunner(stream.watcher, stream.load(), primary_k=20, seal_k=[20])
    ctx = {"target_draw": {"date": "2026-01-04", "session": "midday"}}
    at, before = "2026-01-04T21:00:00.000000Z", "2026-01-04T20:59:59.999999Z"
    sc = {"arms": {f"step6_k{n}": [{"ledger_line": n, "line_sha256": "x"}] for n in (10, 20)}}
    for now, late in ((at, True), (before, False)):
        monkeypatch.setattr(PC, "utc_now_z", lambda: now)
        assert r._too_late(ctx) is late
        monkeypatch.setattr(PC, "read_receipts", lambda path: {(10, "x"): before, (20, "x"): now})
        assert r._sealed_late(ctx, sc) is late


def test_what_is_opened_is_what_was_released(stream, monkeypatch, capsys):
    """Three cuts between the release and the first read: the pointer does not name the graded version;
    the version is not released; its bytes change after that question. No Step 6."""
    from utils import dataset_release as DR
    stream.go()
    cand = stream.stage("2026-01-03")
    path, calls = stream.root / cand["filename"], len(stream.watcher.calls)
    program = WL.LoopRunner._release_program
    with monkeypatch.context() as mp:
        mp.setattr(WL.LoopRunner, "_release_program",
                   lambda self, step, *a: "" if step == "release" else program(self, step, *a))
        stream.go(expect=2)
    assert "REFUSED RELEASE_NOT_SEEN" in capsys.readouterr().out
    with monkeypatch.context() as mp:
        mp.setattr(WL.LoopRunner, "_release_version", lambda *a: None)
        mp.setattr(WL.LoopRunner, "_freeze", lambda *a: type("F", (), {"path": str(path)}))
        stream.go(expect=2)
    assert "REFUSED VERSION_NOT_RELEASED" in capsys.readouterr().out
    raw, asked = path.read_bytes(), DR.check_released
    with monkeypatch.context() as mp:
        mp.setattr(DR, "check_released", lambda *a, **k: (asked(*a, **k), path.write_bytes(raw + b" "))[0])
        stream.go(expect=2)
    assert "REFUSED SNAPSHOT_CHANGED" in capsys.readouterr().out and len(stream.watcher.calls) == calls
    path.write_bytes(raw)
    stream.go()
    assert stream.last()["state"] == WL.COMPLETE


@pytest.mark.parametrize("fault,reason", [("other line", "identity_mismatch"), ("no grade", "grade_not_counted")])
def test_the_grade_must_be_the_one_of_this_seal(stream, monkeypatch, fault, reason):
    stream.go()
    before = stream.released()
    stream.stage("2026-01-03")
    if fault == "other line":
        path = stream.cycles()[0] / "cycle.json"
        doc = json.loads(path.read_text())
        doc["hand_on"]["line_sha256"] = "0" * 64
        dump(path, doc)
    else:
        path, judge = stream.root / sr.POOL_GRADES_REL, WL.LoopRunner._judge
        saved = path.read_bytes()
        monkeypatch.setattr(WL.LoopRunner, "_judge", lambda *a: (path.write_bytes(saved), judge(*a))[1])
    stream.go(expect=1)
    assert stream.last()["reason"] == reason and stream.released() == before


# ------------------------------------------------------------------------------ 17: the day table ----
def test_the_walk(stream, capsys):
    """One row per day; the table goes into READY (run with -s)."""
    table = []

    def row(what, expect=0):
        files, told, cyc = stream.world.files(), len(stream.notices()), len(stream.cycles())
        stream.go(expect=expect)
        now = stream.world.files()
        wrote = sorted({re.sub(r"daily3-2.*", "version", Path(n).name) for n in now if now[n] != files.get(n)
                        and not n.endswith(".lock")})
        last = stream.last() if stream.cycles() and (stream.cycles()[-1] / "cycle.json").exists() else {}
        table.append((what, last.get("state"), last.get("reason"), len(stream.cycles()) - cyc, wrote,
                      [n["code"] for n in stream.notices()[told:]]))
        return last

    row("01-02 released by the owner")
    for d in ("2026-01-03", "2026-01-04"):
        stream.stage(d)
        assert row(f"{d[5:]} ordinary")["state"] == WL.COMPLETE
    # 01-05 has a midday only; its version comes with 01-06, because a version ends on an evening
    cand = stream.stage("2026-01-05", "2026-01-06", sessions=("midday",), never=("2026-01-05 evening",))
    assert row("01-05 midday only, with 01-06")["state"] == WL.COMPLETE
    got = {k: st for k, st, sha in stream.grades() if sha == cand["sha256"]}
    assert got.pop(("2026-01-05", "midday")) in ("GRADED_HIT", "GRADED_MISS")
    assert got == {("2026-01-06", "midday"): "ERROR_MISSING", ("2026-01-06", "evening"): "ERROR_MISSING"}
    assert stream.last("context")["graded_draw"] == {"date": "2026-01-05", "session": "midday"}
    # 01-07 was never drawn; the pool sealed for its midday stays PENDING
    cand = stream.stage("2026-01-08", never=("2026-01-07 midday", "2026-01-07 evening"))
    assert row("01-07 absent, 01-08 ordinary")["state"] == WL.COMPLETE
    assert dict((k, st) for k, st, sha in stream.grades() if sha == cand["sha256"])[("2026-01-07", "midday")] == "PENDING"
    assert stream.codes()[-1] == "LOOP_SEALED_DRAW_ABSENT"
    assert stream.seals()[-1] == ("2026-01-09", "midday")
    # the loop was away: 01-09 is staged in time, and the loop looks after the midday of 01-10
    stream.stage("2026-01-09")
    stream.at("2026-01-10T22:00")
    assert row("01-09, looked at a day late")["reason"] == "seal_too_late"
    # nobody sealed 01-10
    stream.stage("2026-01-10")
    assert row("01-10, nothing was sealed for it")["state"] == WL.COMPLETE
    # a changed lineage
    good = stream.stage("2026-01-11")
    path = stream.root / sr.CANDIDATE_POINTER_NAME
    raw = path.read_bytes()
    dump(path, {**good, "dataset_lineage_id": "daily3-combined-L002"})
    row("01-11 changed lineage", expect=2)
    path.write_bytes(raw)
    assert row("01-11 repaired")["state"] == WL.COMPLETE
    # nothing of a staged version was ever released before its grade, and Step 6 ran once per seal
    lines = [x for x in stream.world.lines() if x.get("phase") == "released"]
    assert [x["route"] for x in lines] == ["backlog"] + ["graded"] * (len(lines) - 1)
    assert [s for s, _ in stream.watcher.calls] == [6] * len(stream.seals())
    assert len(set(stream.seals())) == len(stream.seals())
    capsys.readouterr()
    with capsys.disabled():
        if os.environ.get("SHOW_WALK"):
            for r in table:
                print("DAY", r)


def test_the_stop_in_both_places(stream, monkeypatch, capsys):
    from agents.safety import kill_switch as KS
    path = stream.tmp / "state/halt"
    path.parent.mkdir()
    monkeypatch.setattr(KS, "VOLATILE_ROOTS", ("/nowhere",))
    monkeypatch.setattr(KS, "LEGACY_HALT_PATH", str(stream.tmp / "legacy_halt"))
    monkeypatch.setattr(KS, "_last_lookup_issue", {})
    monkeypatch.setattr(KS, "_alert", lambda m: None)
    monkeypatch.setenv(SETTING, str(path))
    stream.halt = path
    stream.watcher.config.halt_file = str(path)
    for stop in (path, stream.tmp / "legacy_halt"):
        stop.write_text("made-up stop")
        stream.go()
        assert not stream.cycles()
        stop.unlink()
    stream.go()
    assert len(stream.cycles()) == 1


# ------------------------------------------------------------------------------ part 3: files, context, silence ----
@pytest.mark.parametrize("in_time", [True, False])
@pytest.mark.parametrize("name", SET_UP)
def test_a_file_that_does_not_open(stream, name, in_time):
    """One notice in each repeat time, no stop, no seal; when it opens again the loop goes on by itself."""
    stream.go()
    cand, path = stream.stage("2026-01-03"), stream.root / "predictions" / name
    code = "FLOOR_LOG_NOT_OPEN" if name == WL.KNOWN_NAME else "SEAL_FILE_NOT_OPEN"
    path.chmod(0)
    for when, told in (("2026-01-04T04:00", 1), ("2026-01-04T15:00", 1), ("2026-01-05T04:01", 2))[:2 if in_time else 3]:
        stream.at(when)
        stream.go()
        assert [c for c in stream.codes() if c.endswith("NOT_OPEN")] == [code] * told, when
        assert len(stream.watcher.calls) == 1
    path.chmod(0o644)
    assert len(stream.seals()) == 1
    if in_time:
        stream.go()
        assert stream.seals()[-1] == ("2026-01-04", "midday") and stream.last()["state"] == WL.COMPLETE
    else:
        stream.go()
        assert len(stream.seals()) == 1 and stream.last()["reason"] == "seal_too_late"
    assert stream.released() == cand["sha256"] and stream.codes().count("RESOLVED") == 1
    assert not {"LOOP_CYCLE_STOPPED", "LOOP_SYSTEM_ERROR"} & set(stream.codes())
    assert {p.name for p in (stream.ws / "loop_runs/marks").glob("*.json")} == {n + ".mark.json" for n in SET_UP}
    cand = stream.stage("2026-01-04", "2026-01-05")
    stream.go()
    assert stream.released() == cand["sha256"] and stream.last()["state"] == WL.COMPLETE


@pytest.mark.parametrize("name", SET_UP)
def test_the_files_are_looked_at_right_before_the_seal(stream, monkeypatch, name):
    stream.go()
    stream.stage("2026-01-03")
    path, decide = stream.root / "predictions" / name, WL.LoopRunner.check_and_decide
    with monkeypatch.context() as mp:
        mp.setattr(WL.LoopRunner, "check_and_decide", lambda *a: (decide(*a), path.chmod(0))[0])
        stream.go()
    assert len(stream.watcher.calls) == 1 and stream.codes()[0].endswith("NOT_OPEN")
    path.chmod(0o644)
    stream.go()
    assert len(stream.seals()) == 2 and stream.last()["state"] == WL.COMPLETE


@pytest.mark.parametrize("which", ["open cycle", "finished cycle"])
@pytest.mark.parametrize("looks", [1, 2])
def test_a_context_that_cannot_be_read(stream, capsys, which, looks):
    stream.go()
    cand = stream.stage("2026-01-03")
    if which == "open cycle":
        stream.watcher.modes[6] = "fail"
        stream.go()
        stream.watcher.modes[6] = "ok"
    path = stream.cycles()[-1] / "context.json"
    path.chmod(0)
    stream.go()
    assert "the next look reads it again" in capsys.readouterr().out and stream.codes() == []
    if looks == 2:
        for _ in range(2):
            stream.go(expect=2)
        assert stream.codes() == ["LOOP_REAL_REFUSED"] and stream.notices()[0]["fault"] == "CONTEXT_UNREADABLE"
        assert "Permission" not in capsys.readouterr().out
    path.chmod(0o644)
    stream.go()
    assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"]
    assert len(stream.cycles()) == len(stream.seals()) == 2 and len(stream.codes()) == looks - 1
    path.chmod(0)                                                     # another day: one passing fault again
    stream.stage("2026-01-04")
    stream.go()
    assert len(stream.codes()) == looks - 1
    path.chmod(0o644)


@pytest.mark.parametrize("sealed", [False, True])
def test_a_silent_step_6_is_ended_at_the_draw_time(stream, sealed):
    """WATCHER's own code waits for a line that a hanging Step 6 never prints. At the draw time the loop ends
    this child and its group; a pool it had sealed in time is handed on, else he is told why there is none."""
    from agents.watcher_agent import WatcherAgent, WatcherConfig
    stream.go()
    stream.stage("2026-01-03")
    step6, pids = stream.watcher.run_step, stream.tmp / "pids"
    hang = ("import os, subprocess, sys, time\np = subprocess.Popen(['sleep', '90'])\n"
            "open(sys.argv[1], 'w').write(f'{os.getpid()} {p.pid} ' + os.environ['TFM_LOOP_CHILD'])\nopen(sys.argv[2], 'w').write('2026-01-04T21:00 1')\n"
            "time.sleep(90)\n")

    def silent(step, params, _loop=None):
        if sealed:
            PC.append_sealed(params["seal_pool_ledger"], stream.watcher._records(params))
        w = WatcherAgent.__new__(WatcherAgent)
        w.config, w._loop_ctx = WatcherConfig(progress_file=str(stream.tmp / "progress")), _loop
        got = w._run_step_streaming([sys.executable, "-c", hang, str(pids), str(stream.clock), "--seal-k", "20"], 6, 1)
        return {"success": False, "return_code": got.returncode}
    stream.watcher.run_step = silent
    stream.clock.write_text("2026-01-04T20:59 59000000")               # one second is left
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(AssertionError("Step 6 still holds the loop")))
    signal.alarm(45)
    try:
        stream.go()
    finally:
        signal.alarm(0)
    *found, mark = pids.read_text().split()
    for pid in found:
        ended(int(pid))
    line, = [o for o in WL.read_jsonl(stream.cycles()[-1] / "children.jsonl") if (o["event"], o.get("step")) == ("intent", 6)]
    assert line["mark"] == mark                     # WATCHER's child carries what the journal says
    if sealed:
        assert stream.last()["state"] == WL.COMPLETE and stream.codes() == []
    else:
        assert (stream.last()["reason"], stream.last()["step6"]) == ("seal_too_late", WL.STEP6_ENDED)
        assert stream.codes() == ["LOOP_NO_SEAL"] and "the loop ended it" in stream.notices()[0]["message"]
    stream.watcher.run_step = step6
    cand = stream.stage("2026-01-04")
    stream.go()
    assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"]


# ------------------------------------------------------------------------------ after the read l173a ----
SLEEP = [sys.executable, "-c", "import time; time.sleep(90)"]


class Held(BaseException):
    """No error of the loop's own: the loop does not catch it."""


@pytest.fixture
def in_time():
    """A test that can hang fails after a minute and a half; it ends nothing but itself."""
    old = signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(Held()))
    signal.alarm(90)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, old)


@pytest.mark.parametrize("step", ALL)
def test_a_short_program_that_hangs_is_ended(stream, monkeypatch, in_time, step, capsys):
    """Status, check, preview, grade, release: at the draw time, or after WATCHER's own limit for a child, the
    loop ends it. Once: asked again. Twice in a row: the loop ends and he is told."""
    stream.go()
    cand, child, hang = stream.stage("2026-01-03"), WL.LoopRunner._run_child, [1]
    monkeypatch.setattr(WL.LoopRunner, "_run_child", lambda self, f, k, s, argv, *a: child(
        self, f, k, s, SLEEP if s == step and hang and hang.pop() else argv, *a))
    stream.watcher.config.get_step_timeout_minutes = lambda s: 120 if s == 6 else 0.05
    stream.go()
    assert f"the {step} program did not end in its time" in capsys.readouterr().out and stream.codes() == []
    assert len(stream.seals()) == 1
    stream.watcher.config.get_step_timeout_minutes = lambda s: 120
    stream.go()
    assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"] and stream.codes() == []
    assert len(stream.grades()) == len({(k, sha) for k, _, sha in stream.grades()}) and len(stream.seals()) == 2
    stream.stage("2026-01-04")
    stream.watcher.config.get_step_timeout_minutes = lambda s: 120 if s == 6 else 0.05
    hang[:] = [1, 1]
    stream.go()
    stream.go(expect=1 if step == "grade" else 2)
    n, = stream.notices()
    assert not hang and n["code"] == ("LOOP_CYCLE_STOPPED" if step == "grade" else "LOOP_REAL_REFUSED")
    assert step == "grade" or "did not end in its time and the loop ended it" in n["message"]


def test_a_short_program_gets_no_time_past_the_draw_time(stream, monkeypatch, in_time):
    stream.go()
    stream.stage("2026-01-03")
    child = WL.LoopRunner._run_child
    monkeypatch.setattr(WL.LoopRunner, "_run_child", lambda self, f, k, s, argv, *a: child(
        self, f, k, s, SLEEP if s == "check" else argv, *a))
    stream.clock.write_text("2026-01-04T20:59 59000000")
    began = time.monotonic()
    stream.go()
    assert time.monotonic() - began < 30
    monkeypatch.setattr(WL.LoopRunner, "_run_child", child)
    stream.at("2026-01-04T21:00")
    stream.go()
    assert stream.last()["reason"] == "seal_too_late" and stream.codes() == ["LOOP_NO_SEAL"]


@pytest.mark.parametrize("step", [3, 5])
def test_a_silent_step_of_a_rebuild_is_ended(stream, monkeypatch, in_time, step):
    from agents.watcher_agent import WatcherAgent, WatcherConfig
    stream.go()
    stream.stage("2026-01-03")

    def through_gate(self, cdir, ctx, steps, approval=False):
        self.gate = {"paths": None, "cfg": None}
        try:
            return self._run_steps_gate(cdir, dict(ctx, gate={}), [step, 6], approval)
        finally:
            self.gate = None
    monkeypatch.setattr(WL.LoopRunner, "run_steps", through_gate)
    monkeypatch.setattr(WL, "require_step5_diagnostics_declared", lambda ws: None)
    monkeypatch.setattr(WL, "step5_argv_problem", lambda argv: None)
    stream.watcher.config.get_step_timeout_minutes = lambda s: 0.02 if s == step else 120

    def silent(n, params, _loop=None):
        w = WatcherAgent.__new__(WatcherAgent)
        w.config, w._loop_ctx = WatcherConfig(progress_file=str(stream.tmp / "progress")), _loop
        return {"success": False, "return_code": w._run_step_streaming(SLEEP, n, 1).returncode}
    stream.watcher.run_step = silent
    stream.go(expect=1)
    assert stream.last()["failed"] == {"step": step, "rc": WL.STEP6_ENDED} and stream.codes() == ["LOOP_CYCLE_STOPPED"]


@pytest.mark.parametrize("where", ["first look", "before the seal"])
def test_a_ledger_that_another_program_holds_is_waited_for(stream, monkeypatch, in_time, where):
    """No grade and no seal waits inside for the lock. One look: nothing is said (a scraper look holds it for a
    moment). Longer: the notice of a shut file, once in each repeat time, and one when it is free again."""
    import fcntl
    stream.go()
    cand = stream.stage("2026-01-03")
    decide = WL.LoopRunner.check_and_decide
    with open(PC.lock_path(stream.root / "predictions/sealed_pools.jsonl"), "a") as f, monkeypatch.context() as mp:
        def hold():
            fcntl.flock(f, fcntl.LOCK_EX)
        if where == "first look":
            hold()
        else:
            mp.setattr(WL.LoopRunner, "check_and_decide", lambda *a: (decide(*a), hold())[0])
        for told in (0, 1, 1):
            stream.go()
            assert stream.codes() == ["SEAL_FILE_NOT_OPEN"] * told
        stream.at("2026-01-04T05:00")
    stream.go()
    assert stream.codes() == ["SEAL_FILE_NOT_OPEN", "RESOLVED"]
    assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"] and len(stream.seals()) == 2


@pytest.mark.parametrize("sealed", [False, True])
@pytest.mark.parametrize("name", SET_UP[:2])
def test_a_file_that_shuts_while_step_6_runs(stream, name, sealed):
    """The loop does not end: it waits, and when the file opens in time that midday is sealed, once."""
    stream.go()
    cand, path, step6 = stream.stage("2026-01-03"), stream.root / "predictions" / name, stream.watcher.run_step

    def run(*a, **k):
        got = step6(*a, **k) if sealed else {"success": False, "return_code": 1}
        path.chmod(0)
        return got
    stream.watcher.run_step = run
    for _ in range(3):
        stream.go()
    stream.watcher.run_step = step6
    path.chmod(0o644)
    stream.go()
    assert stream.last()["state"] == (WL.COMPLETE_RECOVERED if sealed else WL.COMPLETE)
    assert stream.seals() == [("2026-01-03", "midday"), ("2026-01-04", "midday")] and stream.released() == cand["sha256"]
    assert stream.codes() == ["SEAL_FILE_NOT_OPEN", "RESOLVED"]


@pytest.mark.parametrize("who", ["another program", "without a mark", "a child of the child"])
def test_a_number_used_again_is_not_the_child(stream, capsys, who):
    """After a restart of the machine another program leads a group with the dead child's number."""
    stream.go()
    cand = stream.stage("2026-01-03")

    def cut(die):
        started = WL.ChildJournal.started
        WL.ChildJournal.started = lambda *a: (started(*a), die())
    killed(stream, cut)
    path = stream.cycles()[-1] / "children.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    ended(lines[-1]["pid"])
    env = dict(os.environ, **({WL.CHILD_MARK: lines[0]["mark"]} if who == "a child of the child" else {}))
    other = subprocess.Popen(["sleep", "90"], start_new_session=True, env=env)
    try:
        lines[-1].update(pid=other.pid, pgid=other.pid, start="1")
        if who == "without a mark":
            lines[0].pop("mark")
        path.write_text("".join(json.dumps(x) + "\n" for x in lines))
        if who == "a child of the child":
            stream.go(expect=2)
            assert "REFUSED CHILD_STILL_RUNNING" in capsys.readouterr().out
        else:
            stream.go()
            assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"]
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()
    if who == "a child of the child":
        stream.go()
        assert stream.last()["state"] == WL.COMPLETE


def test_a_group_without_its_leader(tmp_path):
    """The child is dead and a program that it started works on in its group: with the mark or without one it
    counts; a program that lost the mark does not."""
    code = "import subprocess; print(subprocess.Popen(['sleep', '90'], stdout=subprocess.DEVNULL).pid, flush=True)"
    for mark, asked, state in (("1:1", "1:1", "alive"), ("1:1", None, "alive"), ("1:1", "2:2", "dead")):
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, start_new_session=True,
                             env={**os.environ, WL.CHILD_MARK: mark})
        kid = int(p.stdout.readline())
        start = WL.proc_start_time(kid)
        p.wait()
        try:
            j = tmp_path / f"{asked}.jsonl"
            j.write_text("".join(json.dumps({"schema": WL.SCHEMA_CHILD, "key": "k", **x}) + "\n" for x in (
                {"event": "intent", **({"mark": asked} if asked else {})},
                {"event": "started", "pid": p.pid, "pgid": p.pid, "start": "1"})))
            assert WL.child_states(j)["k"]["state"] == state
        finally:
            assert WL.pid_alive(kid, start)
            os.kill(kid, signal.SIGKILL)


def test_a_number_used_again_is_never_ended():
    """The timer comes after the child's end, and its number is another program's: that one lives on."""
    own = subprocess.Popen(["sleep", "90"], start_new_session=True)
    same = subprocess.Popen(["sleep", "90"])                         # leads no group: killpg fails
    try:
        for p, start, over in ((own, "1", False), (own, None, False), (same, WL.proc_start_time(same.pid), False),
                               (own, WL.proc_start_time(own.pid), True)):
            hook = WL.StepHook(None)
            hook._end(p.pid, start)
            assert hook.ended_by_loop is over and (over or p.poll() is None)
        assert own.wait(timeout=30) == -signal.SIGKILL
    finally:
        for p in (own, same):
            p.kill()
            p.wait()


def test_a_pinned_version_whose_pointer_changed_is_not_graded(stream, monkeypatch):
    """Killed after the pin; the staged pointer is another one now: that cycle is given up, and check and
    preview are asked again before a grade."""
    stream.go()
    cand = stream.stage("2026-01-03")

    def cut(die):
        pin = WL.LoopRunner.pin
        WL.LoopRunner.pin = lambda *a, **k: (pin(*a, **k), die())
    killed(stream, cut)
    pointer = stream.root / sr.CANDIDATE_POINTER_NAME
    pointer.write_bytes(pointer.read_bytes() + b"\n")
    order, child = [], WL.LoopRunner._run_child
    monkeypatch.setattr(WL.LoopRunner, "_run_child", lambda self, f, kind, s, *a: (
        order.append(s), child(self, f, kind, s, *a))[1])
    stream.go()
    assert order == ALL and stream.state()[3] == WL.ABANDONED_BEFORE_GRADE
    assert stream.released() == cand["sha256"] and stream.last()["state"] == WL.COMPLETE and len(stream.seals()) == 2


@pytest.mark.parametrize("at", ["pin", "_judge", "_release_version", "_open_released", "check_and_decide", "readback",
                                "the day before"])
def test_the_written_step_for_a_damaged_context(stream, capsys, at):
    """He does what the notice says, word for word; the day goes on with one grade, one release and one seal."""
    stream.go()
    if at == "the day before":
        whole = (stream.cycles()[-1] / "context.json").read_bytes()
    cand = stream.stage("2026-01-03")
    if at != "the day before":
        def cut(die):
            real = getattr(WL.LoopRunner, at)
            setattr(WL.LoopRunner, at, lambda *a, **k: (real(*a, **k), die()))
        killed(stream, cut)
        whole = (stream.cycles()[-1] / "context.json").read_bytes()
    n, damaged = len(stream.cycles()), stream.cycles()[-1] / "context.json"
    damaged.write_text("{")
    stream.go()
    stream.go(expect=2)
    notice, = stream.notices()
    m = re.search(r"move (context\.json) out of loop_runs/(\S+) \(do not delete\)\. Then start --loop again", notice["message"])
    shutil.move(stream.ws / "loop_runs" / m[2] / m[1], stream.tmp / "aside.json")
    stream.go()
    if at in ("_open_released", "check_and_decide", "readback", "the day before"):
        assert damaged.read_bytes() == whole                            # the very same context again
        assert len(stream.cycles()) == (n + 1 if at == "the day before" else n)
    assert stream.last()["state"] in (WL.COMPLETE, WL.COMPLETE_RECOVERED) and stream.released() == cand["sha256"]
    assert stream.seals() == [("2026-01-03", "midday"), ("2026-01-04", "midday")] and len(stream.codes()) == 1
    assert len(stream.grades()) == len({(k, sha) for k, _, sha in stream.grades()})
    cand = stream.stage("2026-01-04")
    stream.go()
    assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"]


# --------------------------------------------------------- item 18's question: a backlog release after a seal ----
@pytest.mark.parametrize("how", ["sealed", "sealed, and the loop died", "sealed late"])
def test_no_backlog_release_after_a_first_seal(stream, monkeypatch, how):
    """Even when the ledger, its receipts and the floor log are put back to their header line: the cycle's own
    journal still names the Step 6 that sealed."""
    step6 = stream.watcher._step6
    if how == "sealed, and the loop died":
        killed(stream, lambda die: setattr(stream.watcher, "_step6", lambda *a: (step6(*a), die())))
    else:
        if how == "sealed late":
            stream.watcher._step6 = lambda *a: (stream.at("2026-01-03T21:00"), step6(*a))[1]
        stream.go()
    stream.watcher._step6 = step6
    r = WL.LoopRunner(stream.watcher, stream.load(), primary_k=20, seal_k=[20])
    assert len(stream.seals()) == 1 and r._backlog_open() is False
    for name in SET_UP:
        (stream.root / "predictions" / name).write_bytes(HEADER)
    assert r._backlog_open() is False


def test_an_unknown_first_seal_holds_nothing(stream):
    """The first Step 6 of the stream died with the loop and that midday passed: whether there is a first seal
    stays unknown, and the next versions go the ordinary way, grade and release, and are sealed."""
    killed(stream, lambda die: setattr(stream.watcher, "_step6", lambda *a: die()))
    for d in ("2026-01-03", "2026-01-04"):
        cand = stream.stage(d)
        stream.go(cycles=2)
        assert stream.released() == cand["sha256"] and stream.world.lines()[-1]["route"] == "graded"
    assert stream.seals() == [("2026-01-04", "midday"), ("2026-01-05", "midday")]


# --------------------------------------------------------- a power cut in an approved retrain ----
def test_a_retrain_that_a_power_cut_stopped(stream, capsys):
    """The shape of 2026-12-25: approval RUNNING, Step 3 ended, Step 5 started and not ended, all dead. The next
    start stops the cycle and tells him; the written step works; the live model is the one of the last seal."""
    stream.go()
    cand = stream.stage("2026-01-03")

    def cut(die):
        decide = WL.LoopRunner.check_and_decide
        WL.LoopRunner.check_and_decide = lambda *a: (decide(*a), die())
    killed(stream, cut)
    c, live = stream.cycles()[-1], stream.ws / "loop_runs/training_checkpoint.json"
    before = live.read_bytes()
    dec = dict(stream.last("decision"), steps=[3, 5, 6], needs_approval=True, origin="replay_fixture", request_id="r1")
    dec["decision_sha256"] = WL.sha256_obj({k: v for k, v in dec.items() if k != "decision_sha256"})
    dump(c / "decision.json", dec)
    pend = {"schema": WL.SCHEMA_PENDING, "request_id": "r1", "cycle_id": c.name, "steps": [3, 5, 6],
            "context_sha256": dec["context_sha256"], "decision_sha256": dec["decision_sha256"], "origin": "replay_fixture"}
    dump(c / "pending.json", dict(pend, request_sha256=WL.sha256_obj(pend)))
    gone = subprocess.Popen(["true"], start_new_session=True)
    gone.wait()
    dump(c / "approval.json", {"schema": WL.SCHEMA_APPROVAL, "state": "RUNNING", "request_id": "r1", "steps": [3, 5, 6],
                               "pid": gone.pid, "pid_start": "1"})
    j = WL.ChildJournal(c / "children.jsonl")
    for step in (3, 5):
        key = j.intent("step", step, ["made", "up"])
        WL.append_jsonl(j.path, {"schema": WL.SCHEMA_CHILD, "event": "started", "key": key, "pid": gone.pid,
                                 "pgid": gone.pid, "start": "1", "time_utc": WL.utc_now()})
        if step == 3:
            j.ended(key, 0)
    grades, seals = stream.grades(), stream.seals()
    stream.go(expect=1)
    assert (stream.last()["state"], stream.last()["reason"]) == (WL.STOPPED, "interrupted")
    stream.go(expect=2)
    notice, = stream.notices()
    assert notice["code"] == "LOOP_CYCLE_STOPPED" and stream.last("approval")["state"] == "INTERRUPTED"
    assert (stream.grades(), stream.seals(), live.read_bytes()) == (grades, seals, before)
    m = re.search(r"move (.+) out of loop_runs/(\S+) \(do not delete\)", notice["message"])
    names = re.split(r", | and ", m[1])
    assert m[2] == c.name and names == ["cycle.json", "approval.json", "pending.json", "decision.json"]
    for name in names:
        shutil.move(c / name, stream.tmp / f"aside_{name}")
    stream.go()
    assert stream.last()["state"] == WL.COMPLETE and stream.last("decision")["steps"] == [6]
    assert stream.grades() == grades and stream.seals() == seals + [("2026-01-04", "midday")]
    assert live.read_bytes() == before and stream.released() == cand["sha256"] and len(stream.codes()) == 1
    cand = stream.stage("2026-01-04")
    stream.go()
    assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"]


# --------------------------------------------------------- Beta's review X-M1-ITEM16 R1: one test for each fault ----
@pytest.mark.parametrize("name,how", [("pre_seal.json", "one failed read"), ("decision.json", "one failed read"),
                                      ("pre_seal.json", "lost"), ("decision.json", "damaged"),
                                      ("pre_seal.json", "shut"), ("context.json", "damaged")])
def test_q1_nothing_is_sealed_twice_and_no_decision_is_lost(stream, monkeypatch, capsys, name, how):
    stream.go()
    stream.stage("2026-01-03")
    if name == "context.json":              # damaged right after the judgement, and then the written step
        def cut(die):
            judge = WL.LoopRunner._judge
            WL.LoopRunner._judge = lambda *a: (judge(*a), die())
        killed(stream, cut)
    else:
        stream.watcher.modes[6] = "ok_then_kill"
        with pytest.raises(lane.SimKill):
            stream.go()
        stream.watcher.modes[6] = "ok"
    c = stream.cycles()[-1]
    seals, path, read = stream.seals(), c / name, Path.read_bytes
    request = (c / "c13_request_audit_only.json").read_bytes()
    result = json.loads((c / "c13_result.json").read_text())
    left = [1] if how == "one failed read" else []

    def once(self):
        if self == path and left:
            left.pop()
            raise OSError(5, "made up")
        return read(self)
    monkeypatch.setattr(Path, "read_bytes", once)
    if how == "damaged":
        path.write_text("{")
    elif how == "lost":
        path.unlink()
    elif how == "shut":
        path.chmod(0)
    if left or how == "shut" or name == "context.json":
        capsys.readouterr()
        stream.go()
        assert "the next look reads it again" in capsys.readouterr().out and stream.seals() == seals
        assert stream.codes() == [] and stream.state()[-3] is None
    if name == "context.json" or how == "shut":         # the second look in a row: he is told, once
        stream.go(expect=2)
        stream.go(expect=2)
        assert stream.codes() == ["LOOP_REAL_REFUSED"] and name in stream.notices()[0]["message"]
    if name == "context.json":
        path.rename(stream.tmp / "aside.json")
    elif how == "shut":
        path.chmod(0o644)
    stream.go()
    assert stream.seals() == [("2026-01-03", "midday"), ("2026-01-04", "midday")] and len(stream.cycles()) == 2
    end = stream.last()
    assert end["state"] == (WL.COMPLETE if name == "context.json" else WL.COMPLETE_RECOVERED)
    assert end["hand_on"]["kind"] == "record"
    assert result["outcome"] == "pending_approval" and (c / "c13_request_audit_only.json").read_bytes() == request
    assert end["audit_request_ref"]["sha256"] == result["approval_request"]["sha256"] == WL.sha256_bytes(request)
    if name == "context.json":
        assert stream.last("decision")["c13_outcome"] == "pending_approval"


@pytest.mark.parametrize("fault", ["ledger, one read", "search, one", "search, the whole first grade", "producer, the whole first grade"])
def test_q3_one_failed_look_of_the_grader_changes_nothing(stream, monkeypatch, fault):
    """Two staged days, the first midday is sealed. The decision is about that draw, each new draw has its grade
    and the version is released, as without the fault; a fault of the whole program costs one more grade."""
    stream.go()
    cand = stream.stage("2026-01-03", "2026-01-04")
    with open(stream.ws / "pool_contract.py", "a") as f:        # the workspace's own copy
        f.write(f"""

FAULT, RUN = {fault!r}, Path({str(stream.tmp / "fault_was_there")!r})
_grades = sys.argv[0].endswith("chapter_13_orchestrator.py") and not RUN.exists()
_read, _find, _calls, _reads = read_ledger, find_dataset_by_sha256, [], []
if _grades:
    RUN.touch()


def read_ledger(path):
    if _grades and FAULT.startswith("ledger") and not _reads:
        _reads.append(path)
        raise OSError(5, "made up")
    return _read(path)


def find_dataset_by_sha256(sha, dirs):
    _calls.append(sha)
    if _grades and (len(_calls) == 1 or "whole" in FAULT) and (
            FAULT.startswith("search") or (FAULT.startswith("producer") and len(_calls) > 1)):
        return None
    return _find(sha, dirs)
""")
    order, child = [], WL.LoopRunner._run_child
    monkeypatch.setattr(WL.LoopRunner, "_run_child", lambda self, f, kind, s, *a: (
        order.append(s), child(self, f, kind, s, *a))[1])
    for _ in range(2):
        stream.go()
    grades = 2 if "whole" in fault else 1
    assert order.count("grade") == grades and order.count("release") == (2 if fault.startswith("producer") else 1)
    assert stream.released() == cand["sha256"] and stream.last()["state"] == WL.COMPLETE and stream.codes() == []
    assert len(stream.cycles()) == 2 and stream.last("decision")["c13_outcome"] == "pending_approval"
    assert stream.last("context")["graded_draw"] == {"date": "2026-01-03", "session": "midday"}
    got = {k: st for k, st, sha in stream.grades() if sha == cand["sha256"]}        # the newest line of each draw
    assert got.pop(("2026-01-03", "midday")) in ("GRADED_HIT", "GRADED_MISS")
    assert got == {("2026-01-03", "evening"): "ERROR_MISSING", ("2026-01-04", "midday"): "ERROR_MISSING",
                   ("2026-01-04", "evening"): "ERROR_MISSING"}


@pytest.mark.parametrize("fails", [False, True])
def test_q4_the_log_of_the_grade_holds_no_draw_and_no_grade_before_the_release(stream, monkeypatch, fails):
    stream.go()
    before, cand = stream.released(), stream.stage("2026-01-03")
    rows = json.loads((stream.root / cand["filename"]).read_text())
    draws = [f'{r["draw"]:03d}' for r in rows if r["date"] == "2026-01-03"]
    if fails:                               # an error after the grade, with a trace that names a row
        with open(stream.ws / "chapter_13_diagnostics.py", "a") as f:
            f.write("\n\ndef load_confidence_map(path, sha_sink=None):\n    raise ValueError('row [1, 3, 7] 137 GRADED_MISS')\n")

    def stop(self, *a):
        raise WL.Waiting("made up")
    monkeypatch.setattr(WL.LoopRunner, "_release_version", stop)
    stream.go()
    assert stream.released() == before and len(draws) == 2
    log = (stream.cycles()[-1] / "c13_stdout.log").read_text()
    assert json.loads(log.splitlines()[-1])["outcome"] == ("error" if fails else "finished") and hides(cand, log)
    bare = re.sub(r'^[-\d]+ [:\d]+ |Chapter13|"cycle_id": "[^"]*"', "", log, flags=re.M)      # no clock, no name
    assert not re.search(r"GRADED|HIT|MISS|hit|miss|\d", bare), bare
    result = json.loads((stream.cycles()[-1] / ("c13_result_first" if fails else "c13_result")).with_suffix(".json").read_text())
    if fails:
        assert "137" in result["error"]     # the cause is kept where the loop reads it
    else:
        assert result["outcome"] == "pending_approval" and result["sealed"]["due_grade"]["state"].startswith("GRADED_")


@pytest.mark.parametrize("how", ["the release outlives its loop", "the journal is lost"])
def test_q6_no_version_is_released_without_its_grade_after_the_first_seal(stream, how):
    if how == "the journal is lost":        # and the three files are back at their header line
        stream.go()
        (stream.cycles()[0] / "children.jsonl").rename(stream.tmp / "aside.jsonl")
        for name in SET_UP:
            (stream.root / "predictions" / name).write_bytes(HEADER)
        assert WL.LoopRunner(stream.watcher, stream.load(), primary_k=20, seal_k=[20])._backlog_open() is False
        return
    first, pid_file = stream.stage("2026-01-03"), stream.tmp / "pid"

    def cut(die):                           # the child stands still right before the release program begins
        popen = WL.subprocess.Popen
        wait = "import os, signal, sys; os.kill(os.getpid(), signal.SIGSTOP); os.execv(sys.argv[1], sys.argv[1:])"

        def start(argv, **k):
            if "--backlog" not in argv:
                return popen(argv, **k)
            p = popen([sys.executable, "-c", wait, *argv], **k)
            os.waitpid(p.pid, os.WUNTRACED)
            pid_file.write_text(str(p.pid))
            return p
        started = WL.ChildJournal.started
        WL.subprocess.Popen = start
        WL.ChildJournal.started = lambda self, *a: (started(self, *a), pid_file.exists() and die())
    killed(stream, cut)
    pid = int(pid_file.read_text())
    try:
        for _ in range(2):
            stream.go(expect=2)             # refused while it lives: no seal, no cycle, no release beside it
        assert stream.seals() == [] and not stream.cycles() and stream.released() != first["sha256"]
    finally:
        os.kill(pid, signal.SIGCONT)
    ended(pid)
    assert stream.released() == first["sha256"]
    stream.go()
    assert stream.seals() == [("2026-01-04", "midday")]
    second = stream.stage("2026-01-04")
    stream.go()
    line = stream.world.lines()[-1]
    assert (line["sha256"], line["route"]) == (second["sha256"], "graded") and line["grade_refs"]


@pytest.mark.parametrize("fault", ["the config", "the journal", "it does not go"])
def test_q9_an_error_after_a_start_leaves_no_program_behind(stream, monkeypatch, fault):
    stream.go()
    cand, popen, mine = stream.stage("2026-01-03"), WL.subprocess.Popen, []

    def start(argv, **k):                   # the release program of this day sleeps
        if "--release" not in argv:
            return popen(argv, **k)
        mine.append(popen([sys.executable, "-c", "import time; time.sleep(100)"], **k))
        return mine[-1]
    with monkeypatch.context() as mp:
        mp.setattr(WL.subprocess, "Popen", start)
        run, started, load = WL.LoopRunner._run_child, WL.ChildJournal.started, WL.LoopRunner._scraper_config
        now = []
        mp.setattr(WL.LoopRunner, "_run_child", lambda self, f, kind, s, *a: (now.append(s), run(self, f, kind, s, *a))[1])
        if fault == "the config":
            def broken(self):
                if now[-1:] == ["release"]:
                    raise self._refused_by("scraper_config", "SCRAPER_CONFIG_INVALID", "made up")
                return load(self)
            mp.setattr(WL.LoopRunner, "_scraper_config", broken)
        elif fault == "the journal":
            def full(self, key, pid):
                if now[-1] == "release":
                    raise OSError(28, "made up")
                started(self, key, pid)
            mp.setattr(WL.ChildJournal, "started", full)
        else:                               # its time is over, and the signal does not reach it
            mp.setattr(WL.LoopRunner, "_child_seconds", lambda self, step: 0.2 if step == "release" else 100)
            mp.setattr(WL.StepHook, "_end", lambda *a: None)
            mp.setattr(WL, "CHILD_END_SECONDS", 0.2)
        try:
            began = time.monotonic()
            stream.go(expect=2)
            assert time.monotonic() - began < 60 and len(mine) == (0 if fault == "the config" else 1)
            assert [p.poll() for p in mine] == {"the config": [], "the journal": [-signal.SIGKILL], "it does not go": [None]}[fault]
        finally:
            for p in mine:
                p.kill()
                p.wait()
    n, = stream.notices()
    assert stream.released() != cand["sha256"] and n["code"] == ("LOOP_SYSTEM_ERROR" if fault == "the journal" else "LOOP_REAL_REFUSED")
    other = popen([sys.executable, "-c", "import time; time.sleep(100)", "notes-about-prediction_generator.py.txt"], cwd=stream.ws,
                  env={k: v for k, v in os.environ.items() if k != WL.CHILD_MARK})
    try:                                    # a program that only names a step's script is no child of the loop
        stream.go()
    finally:
        other.kill()
        other.wait()
    assert stream.released() == cand["sha256"] and stream.last()["state"] == WL.COMPLETE and len(stream.seals()) == 2


# ------------------------------------- a whole seal wins; a missing grade with item 24 on (two fixes, l215a) ----
@pytest.mark.parametrize("stream", ["item 24 on"], indirect=True)
@pytest.mark.parametrize("lost", [("children.jsonl",), ("pre_seal.json", "children.jsonl"),
                                  ("decision.json", "pre_seal.json", "children.jsonl")])
def test_a_whole_seal_wins_when_its_records_are_lost_together(stream, lost):
    """The loop dies right behind the seal and these records of the cycle are lost: the draw is not sealed again.
    The cycle ends as it does when the journal alone is lost: it stops, he is told, the written step hands it on."""
    stream.go()
    stream.stage("2026-01-03")
    stream.watcher.modes[6] = "ok_then_kill"
    with pytest.raises(lane.SimKill):
        stream.go()
    stream.watcher.modes[6] = "ok"
    seals, steps = stream.seals(), len(stream.watcher.calls)
    assert seals == [("2026-01-03", "midday"), ("2026-01-04", "midday")]
    for name in lost:
        (stream.cycles()[-1] / name).unlink()
    stream.go(expect=1)
    assert (stream.last()["state"], stream.last()["reason"]) == (WL.STOPPED, "seal_k_argv_mismatch")
    assert stream.codes() == ["LOOP_CYCLE_STOPPED"]
    put_aside(stream, stream.notices()[0]["message"])
    stream.go()
    assert stream.last()["state"] == WL.COMPLETE_RECOVERED and len(stream.cycles()) == 2
    assert stream.seals() == seals and len(stream.watcher.calls) == steps and len(stream.codes()) == 1


@pytest.mark.parametrize("stream", ["item 24 on"], indirect=True)
@pytest.mark.parametrize("words", ["grade still waiting for", "seal needs grading first", "checked final grade exists"])
def test_a_missing_grade_is_made_at_the_next_look_with_item_24_on(stream, monkeypatch, words):
    """The first grade could not find the version the pool was made from. The release program says so in one of
    item 24's three sentences; the next look grades once more. Then the draw counts and the next pool is sealed,
    except where another version already has the final grade (the third sentence)."""
    stream.go()
    cand = stream.stage("2026-01-03")
    assert cand["notes"]["release_wait"] is True
    with open(stream.ws / "pool_contract.py", "a") as f:        # the workspace's own copy
        f.write(f"""

RUN = Path({str(stream.tmp / "fault_was_there")!r})
_grades = sys.argv[0].endswith("chapter_13_orchestrator.py") and not RUN.exists()
_find, _calls = find_dataset_by_sha256, []
if _grades:
    RUN.touch()


def find_dataset_by_sha256(sha, dirs):
    _calls.append(sha)
    return None if _grades and len(_calls) > 1 else _find(sha, dirs)
""")
    ledger, receipts = (stream.root / "predictions" / n for n in SET_UP[:2])
    def another_version_is_graded():
        rows = [r for r in json.loads((stream.root / cand["filename"]).read_text())
                if (r["date"], r["session"]) != ("2026-01-03", "evening")]
        raw = json.dumps(rows).encode()
        other = {"sha256": PC.sha256_bytes(raw), "published_utc": "2026-01-04T03:01:00Z"}
        other["version_id"] = f"daily3-20260104T030100000000Z-{other['sha256'][:12]}"
        folders = [str(stream.root), str(stream.tmp / "other")]
        dump(stream.tmp / "other" / f"{other['version_id']}.json", rows)
        got = PC.grade_sealed_ledger(ledger, stream.root / sr.POOL_GRADES_REL, other, rows, search_dirs=folders,
                                     publications=PC.Publications(folders),
                                     outcome_known=stream.root / "predictions/outcome_known.jsonl")
        assert [PC.grade_shows_checked_seal(g) for g in got["new"]] == [True], got["new"]

    order, said, child = [], [], WL.LoopRunner._run_child

    def run(self, folder, kind, step, *a):
        order.append(step)
        raw, cut = receipts.read_bytes(), step == "release" and words.startswith("seal") and not said
        if step == "release" and words.startswith("checked") and not said:
            another_version_is_graded()     # between this version's first grade and its release
        if cut:                             # the seal's receipt is not there during this one look
            receipts.write_bytes(HEADER)
        try:
            return child(self, folder, kind, step, *a)
        finally:
            if cut:
                receipts.write_bytes(raw)
            if step == "release":
                said.append((Path(folder) / "real_release.log").read_text())
    monkeypatch.setattr(WL.LoopRunner, "_run_child", run)
    stream.at("2026-01-04T03:02")
    stream.go()
    assert len(said) == 1 and f"NOT READY: {words}" in said[0] and stream.released() != cand["sha256"]
    stream.at("2026-01-04T03:10")
    stream.go()
    assert order.count("grade") == order.count("release") == 2
    if words.startswith("checked"):
        # the grader never grades a finally graded pool line again, also not for another version: the final grade
        # stands, this version stays unreleased, he is told once a day, and no third grade is made
        for when in ("2026-01-05T03:30", "2026-01-06T03:30"):
            stream.at(when)
            stream.go()
        assert order.count("grade") == 2 and stream.released() != cand["sha256"] and len(stream.seals()) == 1
        assert stream.codes() == ["RELEASE_WAITING", "LOOP_RELEASE_WAITS", "LOOP_RELEASE_WAITS"]
        assert stream.grades()[-1][:2] == (("2026-01-03", "midday"), "GRADED_MISS")
        return
    assert stream.released() == cand["sha256"] and stream.last()["state"] == WL.COMPLETE and stream.codes() == []
    assert [st for k, st, sha in stream.grades() if sha == cand["sha256"] and k == ("2026-01-03", "midday")][-1] in (
        "GRADED_HIT", "GRADED_MISS")
    assert [(x["date"], x["session"]) for x in stream.world.lines()[-1]["not_counted"]] == [("2026-01-03", "evening")]
    assert stream.seals() == [("2026-01-03", "midday"), ("2026-01-04", "midday")]


def test_s926a_cut_grade_with_the_switch_on(stream, monkeypatch):
    """s926a probe: the late pool's grade is cut after the grader wrote it; the next look finishes the
    cycle. Both grades follow the stream's switch, and the late pool is ERROR_NOT_FROZEN once."""
    draw_time_switch(stream, "on")
    step6 = stream.watcher.run_step

    def late(step, params, _loop=None):
        if len(stream.watcher.calls) == 1:
            stream.at("2026-01-04T21:00")
        return step6(step, params, _loop)
    stream.watcher.run_step = late
    stream.go()
    stream.stage("2026-01-03")
    stream.go()
    cand = stream.stage("2026-01-04")
    child, argvs = WL.LoopRunner._run_child, []

    def cut(self, folder, kind, step, argv, *a):
        rc = child(self, folder, kind, step, argv, *a)
        if step == "grade":
            argvs.append(list(argv))
            if len(argvs) == 1:
                Path(argv[argv.index("--result-json") + 1]).unlink()
                raise lane.SimKill("dead")
        return rc
    monkeypatch.setattr(WL.LoopRunner, "_run_child", cut)
    with pytest.raises(lane.SimKill):
        stream.go()
    stream.go()
    assert len(argvs) == 2, argvs
    assert WL.C13_FLAG_RETRY in argvs[1]
    grades = [g for g in PC._read_grades(str(stream.root / sr.POOL_GRADES_REL)) if g.get("ledger_line") is not None
              and PC.draw_key(g["target"]) == ("2026-01-04", "midday") and g["grading_dataset_sha256"] == cand["sha256"]]
    assert [g["state"] for g in grades] == [PC.ERROR_NOT_FROZEN], grades
    assert stream.last()["state"] == WL.COMPLETE and stream.released() == cand["sha256"]
