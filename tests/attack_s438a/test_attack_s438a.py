#!/usr/bin/env python3
"""tests/attack_s438a -- attack s438a on B137 (s420a build + s432a fix round 1). CPU only.

Run with ssh/scp/rsync shims first on PATH (they log and exit 255). No GPU, rig, network or real draw.
REAL: ScriptsCoordinator.rescore / _run_local / _kill_group / _stop_rescore_jobs / main, WATCHER's own
WatcherAgent._run_step_streaming (its timeout kill), run_step3_full_scoring.sh end to end (through the
shipped harness of tests/test_b137_dead_rig.py). FAKE: the job command (a shell), ssh/scp (the shipped stubs).
Each break is a strict xfail: it passes when the package is fixed. Nothing here measures hit rate.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO))
import test_b137_dead_rig as B                     # noqa: E402
SC = B.SC
DRIVER = str(HERE / "_driver.py")
PLAIN = '[{"seed": 9}]'
CMDJ = '[{{"seed": 9}}]'           # str.format in the driver


def alive(pid):
    return B._alive(int(pid))


def reap(pids):
    for p in pids:
        try:
            os.kill(int(p), signal.SIGKILL)
        except (ProcessLookupError, ValueError):
            pass


def watcher_run(cmd, timeout_s):
    """WATCHER's own step runner (agents/watcher_agent.py _run_step_streaming): new session, readline loop,
    killpg SIGTERM then SIGKILL of the step's group at its limit. Step 99: no rig-profile hand-down."""
    from agents.watcher_agent import WatcherAgent
    stub = SimpleNamespace(_write_progress_atomic=lambda *a, **k: None)
    t0 = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        WatcherAgent._run_step_streaming(stub, cmd, 99, timeout_s)
    return time.monotonic() - t0


def manifest(tmp):
    return json.loads(Path((tmp / "mpath").read_text()).read_text())


# ------------------------------------------------------------------------------------------------ BREAK 1
JOB_SLOW = "echo $$ >> {tmp}/jobpids; sleep 6; echo '" + CMDJ + "' > {out}"
JOB_DEAF = "trap '' TERM; echo $$ >> {tmp}/jobpids; sleep 6; echo '" + CMDJ + "' > {out}"


def test_a1_control_first_pass_job_dies_with_watchers_group_kill(tmp_path):
    """CONTROL (f7546c4's path): a localhost job started outside the re-score (subprocess.run, WATCHER's
    process group) dies when WATCHER kills the step at its limit, and writes nothing."""
    watcher_run([sys.executable, "-u", DRIVER, str(tmp_path), "firstpass+beat", "100", "5", JOB_SLOW], 1.5)
    time.sleep(1.0)
    pids = (tmp_path / "jobpids").read_text().split()
    assert pids and not any(alive(p) for p in pids), pids
    time.sleep(6.5)
    assert not Path((tmp_path / "outpath").read_text()).exists()


# [s444a; owner 2026-12-19 19:28, point 1] fixed: the re-score's jobs stay in Step 3's process group (xfail removed)
def test_a1_watchers_group_kill_stops_rescore_job(tmp_path):
    """WATCHER kills Step 3 at its limit while the re-score runs (its limit falls before the coordinator's
    stop, see the time-gap measurement). The re-score's job, started with start_new_session=True, is not in
    WATCHER's group: it outlives the kill, the coordinator dies before writing any rescored entry, and the
    job writes its result file into the run's results folder after the run has ended."""
    took = watcher_run([sys.executable, "-u", DRIVER, str(tmp_path), "rescore+beat", "100", "5", JOB_SLOW], 1.5)
    pids = (tmp_path / "jobpids").read_text().split()
    try:
        time.sleep(1.0)
        survivors = [p for p in pids if alive(p)]
        time.sleep(6.5)
        out = Path((tmp_path / "outpath").read_text())
        late_file = out.exists()
        rescored = manifest(tmp_path).get("rescored")
        print(f"A1: WATCHER killed after {took:.2f} s; job pids alive 1 s later: {survivors}; "
              f"result file written after the run ended: {late_file} ({out}); manifest rescored: {rescored}")
        assert survivors == [], f"re-score job outlived WATCHER's kill: {survivors}"
        assert not late_file, f"an orphaned re-score job wrote {out} after the run ended"
    finally:
        reap(pids)


def test_a1b_watcher_limit_wins_over_the_coordinators_stop(tmp_path):
    """[s444a; owner 2026-12-19 19:28, point 1: the stop comes a margin before the time left is used up] was a
    strict xfail (BREAK 1b). Retargeted numbers: s438a had WATCHER's limit 1.0 s and the coordinator's 1.5 s
    with no margin, which no margin can serve with a 2 s grace. Now both clocks count the same limit, 8 s, as in
    production (the driver takes WATCHER's start time and passes 8 s less the seconds since, as the shell passes
    the limit less $SECONDS); the margin is 4 s, the grace 1 s, the job ignores SIGTERM. The coordinator's stop,
    its SIGKILL, its record and the shell's one ERROR line all come before WATCHER's limit: WATCHER's runner
    returns normally (no kill), the record says overran, nothing is left alive."""
    from agents.watcher_agent import WatcherAgent
    stub = SimpleNamespace(_write_progress_atomic=lambda *a, **k: None)
    pids = []
    try:
        t0 = time.time()
        cmd = [sys.executable, "-u", DRIVER, str(tmp_path), "rescore+error", f"8@{t0}", "1", JOB_DEAF, "4"]
        res = WatcherAgent._run_step_streaming(stub, cmd, 99, 8.0)          # raises TimeoutExpired if WATCHER kills
        took = time.time() - t0
        pids = (tmp_path / "jobpids").read_text().split()
        rescored = manifest(tmp_path).get("rescored")
        err = [x for x in res.stdout.splitlines() if x.startswith("ERROR")]
        print(f"A1b: WATCHER's runner returned rc {res.returncode} after {took:.2f} s (limit 8 s); ERROR lines {err}")
        assert rescored and rescored[-1].get("overran") is True, "no overran record: the stop never said so"
        assert len(err) == 1 and err[0].startswith("ERROR: [B137]") and " What to do: " in err[0], err
        assert not any(alive(p) for p in pids), [p for p in pids if alive(p)]
        assert took < 8.0
    finally:
        reap(pids or ((tmp_path / "jobpids").read_text().split() if (tmp_path / "jobpids").exists() else []))


# ------------------------------------------------------------------------------------------------ GAP: escapers
def run_rescore(tmp, cmd, left, grace=0.5, extra="rescore"):
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, "-u", DRIVER, str(tmp), extra, str(left), str(grace), cmd],
                       capture_output=True, text=True, timeout=120)
    took = time.monotonic() - t0
    (tmp / "driver.log").write_text(p.stdout + "\n--- stderr\n" + p.stderr)
    res = [json.loads(x.split(" ", 1)[1]) for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    return took, (res[0] if res else None), p


# [s444a; owner 2026-12-19 19:28, point 3] the stated limit, scripts_coordinator.py _kill_trees: the stop ends a job's
# process and every process found below it (by parent pid, at the stop and while it waits). s438a's GAP 2 and GAP 3
# commands start the setsid child below the job, so the stop now reaches them (s444a: they passed as strict xfails);
# they are kept below as passing tests. The strict xfails now hold the case the limit names: a process that has left
# the job's tree before the stop (a double fork: its parent ended, it was re-parented away) and its own session.
LIMIT_REASON = ("stated limit (owner 2026-12-19 19:28, point 3; READY_s444a Limits): a job process that has left the "
                "job's process tree before the stop (its parent ended) and started its own session escapes the stop; "
                "the real Step 3 worker does not call setsid")


def test_a2_setsid_child_below_the_job_is_stopped(tmp_path):
    """s438a's GAP 2 command: `setsid sleep 12 &` below the job, holding its stdout pipe. The stop finds it below
    the job and ends it, so the coordinator does not wait for it."""
    cmd = "setsid sleep 12 & echo $! >> {tmp}/escpids; sleep 30"
    try:
        took, res, p = run_rescore(tmp_path, cmd, 1.0)
        print(f"A2: overran={res and res.get('overran')} took {took:.1f} s (stop due at ~1 s); "
              f"processes_left={res and res.get('processes_left')}")
        assert res and res["overran"] is True
        assert took < 8, f"the stop came at ~1 s but the coordinator returned after {took:.1f} s"
        assert not any(alive(x) for x in (tmp_path / "escpids").read_text().split())
    finally:
        reap((tmp_path / "escpids").read_text().split() if (tmp_path / "escpids").exists() else [])


def test_a3_setsid_child_below_the_job_writes_nothing(tmp_path):
    """s438a's GAP 3 command: a setsid child below the job that would write the result file after 2 s."""
    cmd = ("setsid sh -c \"sleep 2; echo '" + CMDJ + "' > {out}\" "
           ">/dev/null 2>&1 </dev/null & sleep 30")
    took, res, p = run_rescore(tmp_path, cmd, 1.0)
    assert res and res["overran"] is True and res["processes_left"] == [], (res, p.stdout[-2000:])
    time.sleep(3)
    out = Path((tmp_path / "outpath").read_text())
    print(f"A3: overran, processes_left=[], took {took:.1f} s; file at the result path 3 s later: {out.exists()}")
    assert not out.exists(), f"{out} appeared after the overrun set-aside, with no record"


@pytest.mark.xfail(strict=True, reason="GAP 2: " + LIMIT_REASON)
def test_a2_detached_setsid_process_holding_pipe_holds_the_stop(tmp_path):
    """A double fork: the subshell starts `setsid sleep 12` and ends at once, so the sleep is re-parented out of
    the job's tree before the stop, in its own session, and still holds the job's stdout pipe."""
    cmd = "(setsid sh -c 'echo $$ >> {tmp}/escpids; exec sleep 12' &); sleep 30"
    try:
        took, res, p = run_rescore(tmp_path, cmd, 1.0)
        print(f"A2 (limit): overran={res and res.get('overran')} took {took:.1f} s (stop due at ~1 s)")
        assert res and res["overran"] is True
        assert took < 8, f"the stop came at ~1 s but the coordinator returned after {took:.1f} s"
    finally:
        reap((tmp_path / "escpids").read_text().split() if (tmp_path / "escpids").exists() else [])


@pytest.mark.xfail(strict=True, reason="GAP 3: " + LIMIT_REASON)
def test_a3_detached_child_writes_result_after_set_aside(tmp_path):
    """A double fork, detached from the pipe: it writes the result file after the overrun's set-aside."""
    cmd = ("(setsid sh -c \"echo \\$\\$ >> {tmp}/escpids; sleep 2; echo '" + CMDJ + "' > {out}\" "
           ">/dev/null 2>&1 </dev/null &); sleep 30")
    try:
        took, res, p = run_rescore(tmp_path, cmd, 1.0)
        assert res and res["overran"] is True and res["processes_left"] == [], (res, p.stdout[-2000:])
        time.sleep(3)
        out = Path((tmp_path / "outpath").read_text())
        print(f"A3 (limit): overran, took {took:.1f} s; file at the result path 3 s later: {out.exists()}")
        assert not out.exists(), f"{out} appeared after the overrun set-aside, with no record"
    finally:
        reap((tmp_path / "escpids").read_text().split() if (tmp_path / "escpids").exists() else [])


# ------------------------------------------------------------------------------------------------ holds (pass)
def test_a4_sigterm_deaf_job_is_killed_after_grace(tmp_path):
    cmd = "trap '' TERM; echo $$ >> {tmp}/jobpids; sleep 30"
    took, res, p = run_rescore(tmp_path, cmd, 1.0, grace=1.0)
    pids = (tmp_path / "jobpids").read_text().split()
    print(f"A4: took {took:.1f} s, ran {res['ran_seconds']} s, alive {[x for x in pids if alive(x)]}")
    assert res["overran"] is True and res["processes_left"] == [] and not any(alive(x) for x in pids)
    assert res["ran_seconds"] < 1.0 + 1.0 + 3.0


def test_a5_job_that_finishes_whole_inside_the_grace_is_not_taken(tmp_path):
    cmd = ("trap \"echo '" + CMDJ + "' > {out}; exit 0\" TERM; sleep 30 & wait")
    took, res, p = run_rescore(tmp_path, cmd, 1.0, grace=2.0)
    man = manifest(tmp_path)
    r = man["rescored"][-1]
    out = Path((tmp_path / "outpath").read_text())
    assert res["overran"] is True and not out.exists(), res
    assert man["jobs"]["chunk_0000"]["accepted_node"] is None
    aside, = r["set_aside_after_stop"]
    assert Path(aside["file"]).read_text().strip().startswith("[{")      # the whole file the trap wrote
    assert B.sha(Path(aside["file"]).read_bytes()) == aside["sha256"]


def test_a7_two_discarded_rigs_overrun(tmp_path, monkeypatch):
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch, n_jobs=6, nodes=("rigX", "rigY", "localhost"))

    def slow(self, node, job, gpu_id):
        self._run_local("sleep 30", timeout=60, cwd=str(tmp_path))
        return SC.JobResult(job.job_id, False, node.hostname, gpu_id, 0.5, error="x",
                            failure_mode=SC.FailureMode.TIMEOUT)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_execute_job", slow)
    monkeypatch.setattr(SC, "RESCORE_KILL_GRACE_S", 0.5)
    k = new()
    out = k.rescore(str(mpath), ["rigX", "rigY"], 2.0, margin_s=0.0)       # [s444a] the stop at the time left
    man = json.loads(mpath.read_text())
    r = man["rescored"][-1]
    assert out["overran"] and sorted(r["nodes"]) == ["rigX", "rigY"] and len(r["jobs"]) == 4
    assert all(man["jobs"][j]["accepted_node"] is None for j in r["jobs"])


# ------------------------------------------------------------------------------------------------ GAP: record order
# [s444a; owner 2026-12-19 19:28, point 4] fixed: "moving"/"moved" lines in job_nodes.jsonl (xfail removed)
def test_a6_set_aside_recorded_before_the_move(tmp_path):
    p = subprocess.Popen([sys.executable, "-u", DRIVER, str(tmp_path), "rescore+preexist", "100", "1",
                          "echo $$ >> {tmp}/jobpids; sleep 20"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    try:
        for _ in range(200):
            if (tmp_path / "jobpids").exists():
                break
            time.sleep(0.1)
        p.kill()                                  # the coordinator dies (OOM, kill -9) while the re-score runs
        p.wait()
        man = manifest(tmp_path)                  # still valid JSON (atomic write)
        moved = list((Path((tmp_path / "mpath").read_text()).parent / "set_aside_before_rescore").iterdir())
        log = (Path((tmp_path / "mpath").read_text()).parent / "job_nodes.jsonl").read_text()
        print(f"A6: moved {moved}; manifest rescored={man.get('rescored')}; 'set_aside' in job log: "
              f"{'set_aside' in log}")
        assert moved, "precondition: the old file was moved"
        assert man.get("rescored") or "set_aside" in log, "a moved file with no record in the manifest or job log"
    finally:
        reap((tmp_path / "jobpids").read_text().split() if (tmp_path / "jobpids").exists() else [])


def test_a6b_manifest_valid_json_after_kill_mid_rescore(tmp_path):
    p = subprocess.Popen([sys.executable, "-u", DRIVER, str(tmp_path), "rescore", "1.0", "3",
                          "trap '' TERM; echo $$ >> {tmp}/jobpids; sleep 20"], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(100):                      # wait for the stop, then kill inside the grace
            if (tmp_path / "jobpids").exists():
                break
            time.sleep(0.1)
        time.sleep(1.8)
        p.kill()
        p.wait()
        man = manifest(tmp_path)
        pids = (tmp_path / "jobpids").read_text().split()
        print(f"A6b: coordinator killed in the grace: rescored={man.get('rescored')}, job alive: "
              f"{[x for x in pids if alive(x)]}")
        assert isinstance(man, dict) and "jobs" in man
    finally:
        reap((tmp_path / "jobpids").read_text().split() if (tmp_path / "jobpids").exists() else [])


# ------------------------------------------------------------------------------------------------ NITs (documented)
# [s444a; owner 2026-12-19 19:28, point 6] turned round: a non-finite time left is refused before anything runs
def test_n1_time_left_nan_is_refused(tmp_path):
    took, res, p = run_rescore(tmp_path, "echo $$ >> {tmp}/jobpids; sleep 5", float("nan"))
    print(f"N1: --time-left-s nan: result {res}; {p.stderr.strip().splitlines()[-1:]}")
    assert res is None and "RescoreError: --time-left-s is nan, not a finite number" in p.stderr, p.stderr[-800:]
    assert not (tmp_path / "jobpids").exists()


def test_n2_time_left_inf_is_refused(tmp_path):
    took, res, p = run_rescore(tmp_path, "echo $$ >> {tmp}/jobpids; sleep 3; echo '" + CMDJ + "' > {out}", float("inf"))
    print(f"N2: --time-left-s inf: result {res}; {p.stderr.strip().splitlines()[-1:]}")
    assert res is None and "RescoreError: --time-left-s is inf, not a finite number" in p.stderr, p.stderr[-800:]
    assert not (tmp_path / "jobpids").exists() and "OverflowError" not in p.stderr


def test_n3_bash_seconds_is_whole_wall_clock_seconds():
    """bash's $SECONDS counts whole wall-clock seconds since the shell's start second: the same 0.95 s
    reads 0 or 1, so the shell's time-left is off by up to 1 s either way."""
    seen = {subprocess.run(["bash", "-c", "sleep 0.95; echo $SECONDS"], capture_output=True,
                           text=True).stdout.strip() for _ in range(8)}
    print(f"N3: $SECONDS after sleep 0.95 over 8 shells: {sorted(seen)}")
    assert seen <= {"0", "1"} and seen


# ------------------------------------------------------------------------------------------------ end to end
def test_e1_overrun_removes_an_earlier_merged_file_and_next_run_is_clean(tmp_path):
    """An overrun exits 3 and removes a survivors_with_scores.json left by an earlier run; a second start in
    the same run folder (no dead rig) merges only its own folder's rows, equal to a clean run."""
    run, env = B.tree(tmp_path, deaths={"rigA": "after", "localhost": "slow_rescore"})
    (run / B.MERGED).write_text('[{"seed": 424242, "earlier": true}]')
    p = B.go(run, env)
    B.stopped(run, p, "overran WATCHER's Step 3 limit")
    err = [x for x in p.stdout.splitlines() if x.startswith("ERROR: [B137]")]
    assert len(err) == 1 and " What to do: " in err[0], err
    (run / "deaths.json").unlink()
    for f in run.glob("dead_*"):
        f.unlink()
    for x in (run / "remote").glob("*/**/dead_*"):
        x.unlink()
    p2 = B.go(run, env)
    assert p2.returncode == 0, B.text(p2)[-3000:]
    merged = B.rows(run)
    assert len(merged) == len(B.SEEDS) and 424242 not in [r.get("seed") for r in merged]
    assert merged == B.clean_rows(tmp_path / "clean")


# [s444a; owner 2026-12-19 19:28, point 6] fixed: one ERROR line per stop (xfail removed)
def test_e2_overrun_prints_one_error_line(tmp_path):
    run, env = B.tree(tmp_path, deaths={"rigA": "after", "localhost": "slow_rescore"})
    p = B.go(run, env)
    B.stopped(run, p, "overran WATCHER's Step 3 limit")
    err = [x for x in p.stdout.splitlines() if x.startswith("ERROR")]
    print(f"E2: rc {p.returncode}; ERROR lines: {[x[:90] for x in err]}")
    assert len(err) == 1, err


# [s444a; owner 2026-12-19 19:28, point 5] fixed: after-rescore records it (xfail removed)
def test_e3_rescored_files_have_their_sha256_recorded(tmp_path):
    run, env = B.tree(tmp_path, deaths={"rigA": "after"})
    p = B.go(run, env)
    man = B.passed(run, p)
    rd = B.run_dir(run)
    redone = [j for r in man["rescored"] for j in r["jobs"]]
    missing = [j for j in redone if man["jobs"][j].get("accepted_sha256") != B.sha((rd / man["jobs"][j]["output_file"]).read_bytes())]
    first = [j for j in man["jobs"] if j not in redone]
    print(f"E3: re-scored {redone}, without a matching accepted_sha256: {missing}; first-pass jobs with it: "
          f"{[j for j in first if man['jobs'][j].get('accepted_sha256')]}")
    assert redone and not missing, missing


def test_a8_zero_jobs_to_rescore_starts_no_timer(tmp_path, monkeypatch):
    """rigX's jobs were all retried on localhost in the first pass: nothing to re-score, no stop, rc 0 path."""
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch, rig_ok=False)
    out = new().rescore(str(mpath), ["rigX"], 0.0)
    r = json.loads(mpath.read_text())["rescored"][-1]
    assert out == {"rescored": 0, "successful": 0, "failed": 0} and r["overran"] is False and r["jobs"] == []


@pytest.mark.parametrize("left", [0.0, -5.0])
def test_a9_no_time_left_is_refused_before_anything_moves(tmp_path, monkeypatch, left):
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch)
    before = mpath.read_bytes()
    with pytest.raises(SC.RescoreTooLongError):
        new().rescore(str(mpath), ["rigX"], left)
    assert mpath.read_bytes() == before and not (mpath.parent / "set_aside_before_rescore").exists()
