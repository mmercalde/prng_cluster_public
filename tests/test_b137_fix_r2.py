#!/usr/bin/env python3
"""tests/test_b137_fix_r2.py -- [s444a] B137 fix round 2 (owner rulings 2026-12-19 19:28, points 1-7). CPU only.

Run with ssh/scp/rsync shims first on PATH (they log and exit 255). No GPU, rig, network or real draw; every
fixture is synthetic. REAL: ScriptsCoordinator.rescore / _run_local / _kill_trees / main, the parameter registry,
utils/step3_results.py, run_step3_full_scoring.sh end to end through the shipped harness of
tests/test_b137_dead_rig.py, and WATCHER's own WatcherAgent._run_step_streaming (its timeout kill). FAKE: the job
command (a shell), ssh/scp (the shipped stubs). Nothing here measures hit rate.

  point 1  the re-score's jobs stay in Step 3's process group; the coordinator stops them by pid and children;
           its stop comes the margin before the time left is used up (end to end under WATCHER's runner)
  point 2  the margin is the registered setting rescore_margin_s (registry, manifest, shell, coordinator)
  point 4  "moving"/"moved" lines around every move; the reader (utils/step3_results.py moves) after a kill
  point 5  accepted_sha256 of re-scored jobs
  point 6  non-finite --time-left-s refused; one ERROR line per stop; a Step 3 limit of 0 is no limit
  point 7  the attacker's surviving mutants and this round's (test_mutant_r2)
"""
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import test_b137_dead_rig as B                 # noqa: E402
import utils.step3_results as S3R              # noqa: E402
SC = B.SC
DRIVER = str(HERE / "_b137_r2_driver.py")
REG_REL = "agents/registry/parameter_registry.py"
S3R_FILE = REPO / "utils" / "step3_results.py"   # test_mutant_r2 points it at a mutated copy
DRIVER_MUTANT = None                              # test_mutant_r2: the driver runs a mutated coordinator


def sha(b):
    return hashlib.sha256(b).hexdigest()


def registered():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_reg_r2", REPO / REG_REL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_registry("scripts_coordinator.py").get_param("rescore_margin_s")


def alive(pid):
    return B._alive(int(pid))


def reap(pids):
    for p in pids:
        try:
            os.kill(int(p), signal.SIGKILL)
        except (ProcessLookupError, ValueError):
            pass


def pids_in(f):
    return [int(x) for x in Path(f).read_text().split()] if Path(f).exists() else []


def stub_value(run, key):
    vals = re.findall(rf"{key} FROM SHELL (\S+)", (run / "stub_calls.txt").read_text())
    assert len(vals) == 1, vals
    return vals[0]


def error_lines(p):
    return [x for x in p.stdout.splitlines() if x.startswith("ERROR")]


# =============================================================================================== point 2: registry
def test_margin_is_registered():
    """The margin is registered the way full_scoring_worker.py's settings are: a ParameterSpec in
    PARAMETER_REGISTRIES with type, bounds and default; WATCHER reaches it through the Step 3 manifest's
    default_params (null: not on argv unless set, as step2_apply); the shell takes it and passes it on."""
    spec = registered()
    assert spec is not None and spec.cli_flag == "--rescore-margin-s" and spec.param_type.value == "float"
    assert spec.min_value == 0.0 and spec.max_value == 1800.0 and isinstance(spec.default, float), spec
    man = json.loads((REPO / "agent_manifests" / "full_scoring.json").read_text())
    assert "rescore_margin_s" in man["default_params"] and man["default_params"]["rescore_margin_s"] is None
    sh = (REPO / B.SCRIPT).read_text()
    assert ";; --rescore-margin-s) B137_MARGIN_ARG=\"$2\"; shift 2 ;;" in sh
    assert SC.rescore_margin_s() == spec.default
    import importlib.util as u                     # WATCHER's applied-values record allowlists it, same bounds
    ts = u.spec_from_file_location("s444a_types", str(REPO / "agents" / "watcher_applied_types.py"))
    t = u.module_from_spec(ts)
    ts.loader.exec_module(t)
    assert t.spec_for(3, "rescore_margin_s") == {"t": "float", "min": spec.min_value, "max": spec.max_value}


def test_margin_read_from_the_registry_not_a_constant(tmp_path, monkeypatch):
    """The coordinator reads the registry file (here a copy with another default); the record names the file
    and its sha256. No registry: refused, no fall-back number."""
    reg = tmp_path / REG_REL
    reg.parent.mkdir(parents=True)
    src = (REPO / REG_REL).read_text()
    d = registered().default
    old = f"                default={d!r},\n                affects_runtime=True,\n                # registered by s444a"
    assert src.count(old) == 1
    reg.write_text(src.replace(old, old.replace(f"default={d!r}", "default=42.5")))
    monkeypatch.setattr(SC, "_registry_file", lambda: reg)
    got = {}
    assert SC.rescore_margin_s(None, got) == 42.5
    assert got["registry_file"] == str(reg) and got["registry_sha256"] == sha(reg.read_bytes())
    monkeypatch.setattr(SC, "_registry_file", lambda: None)
    with pytest.raises(SC.RescoreError, match="cannot be read"):
        SC.rescore_margin_s(None)


@pytest.mark.parametrize("bad", [-1.0, 1800.5, float("nan"), float("inf"), "x", True])
def test_margin_outside_its_bounds_is_refused_before_anything_moves(tmp_path, monkeypatch, bad):
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch)
    calls.clear()
    before = sorted((str(q), q.stat().st_mtime_ns) for q in tmp_path.rglob("*") if q.is_file())
    with pytest.raises(SC.RescoreError, match="rescore_margin_s"):
        new().rescore(str(mpath), ["rigX"], 3600.0, margin_s=bad)
    after = sorted((str(q), q.stat().st_mtime_ns) for q in tmp_path.rglob("*") if q.is_file())
    assert calls == [] and after == before


# =============================================================================================== point 1: the stop
def test_fit_check_takes_the_margin_off(tmp_path, monkeypatch):
    """3 jobs x 0.5 s = 1.5 s estimate: 3 s left less a 2 s margin is refused (and says so); less 1 s fits."""
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch, n_jobs=6)
    with pytest.raises(SC.RescoreTooLongError, match="less the 2 s margin"):
        new().rescore(str(mpath), ["rigX"], 3.0, margin_s=2.0)
    out = new().rescore(str(mpath), ["rigX"], 3.0, margin_s=1.0)
    r, = json.loads(mpath.read_text())["rescored"]
    assert out == {"rescored": 3, "successful": 3, "failed": 0} and r["margin_seconds"] == 1.0, (out, r)


def test_stop_comes_the_margin_before_the_time_left(tmp_path, monkeypatch):
    k, mpath, calls, pids = B.overrun_case(tmp_path, monkeypatch)
    t0 = time.monotonic()
    out = k.rescore(str(mpath), ["rigX"], 5.0, margin_s=3.0)      # estimate 1.5 s fits in 5 - 3
    took = time.monotonic() - t0
    r, = json.loads(mpath.read_text())["rescored"]
    assert out["overran"] and r["stop_after_seconds"] <= 2.0 and r["margin_seconds"] == 3.0, \
        f"stop_after_seconds {r.get('stop_after_seconds')}, margin_seconds {r.get('margin_seconds')}"
    assert took < 2.0 + 1.0 + 1.5, f"stopped after {took:.1f} s: not 3 s before the 5 s left"
    assert not any(alive(x) for x in pids_in(pids))


def test_stop_counts_from_the_coordinators_start(tmp_path, monkeypatch):
    """The coordinator was built 3 s before the re-score: 5 s left at its start is 2 s at the re-score's."""
    k, mpath, calls, pids = B.overrun_case(tmp_path, monkeypatch)
    k._started_mono -= 3.0
    t0 = time.monotonic()
    out = k.rescore(str(mpath), ["rigX"], 5.0, margin_s=0.0)
    took = time.monotonic() - t0
    assert out["overran"] and out["time_left_at_start_seconds"] <= 2.05, \
        f"time_left_at_start_seconds {out['time_left_at_start_seconds']}: the start-up was not counted"
    assert took < 2.0 + 1.0 + 1.5, f"stopped after {took:.1f} s: the 3 s since the coordinator's start were not counted"


def test_rescore_job_in_step3_group_and_stop_ends_only_its_own(tmp_path, monkeypatch):
    """Point 1: the job is in Step 3's (here pytest's) process group, so killpg would hit the coordinator too;
    the stop ends the job's shell and its child by pid, and leaves alone a process of the same group that the
    job did not start, and the coordinator itself."""
    k, mpath, calls, pids = B.overrun_case(tmp_path, monkeypatch)
    sib = subprocess.Popen(["sleep", "120"])              # same process group, not the job's
    try:
        t0 = time.monotonic()
        out = k.rescore(str(mpath), ["rigX"], 2.0, margin_s=0.0)
        took = time.monotonic() - t0
        assert took < 2.0 + 1.0 + 4.0, f"took {took:.1f} s: the stop did not end the job's child"
        job = pids_in(pids)
        assert out["overran"] and len(job) == 2 and not any(alive(x) for x in job), job
        assert all(os.getpgid(sib.pid) == os.getpgrp() for _ in [0]) and sib.poll() is None, "sibling was killed"
    finally:
        sib.kill()
        sib.wait()


def test_stop_uses_the_real_grace(tmp_path, monkeypatch):
    """A SIGTERM-deaf job: SIGKILL comes after the real RESCORE_KILL_GRACE_S (5 s), not much later."""
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch, n_jobs=2)
    jp = tmp_path / "jobpids"

    def deaf(self, node, job, gpu_id):
        self._run_local(f"trap '' TERM; echo $$ >> {jp}; sleep 60", timeout=120, cwd=str(tmp_path))
        return SC.JobResult(job.job_id, False, node.hostname, gpu_id, 0.5, error="x",
                            failure_mode=SC.FailureMode.TIMEOUT)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_execute_job", deaf)
    k = new()
    box = {}
    th = threading.Thread(target=lambda: box.update(out=k.rescore(str(mpath), ["rigX"], 1.0, margin_s=0.0)),
                          daemon=True)
    t0 = time.monotonic()
    th.start()
    th.join(timeout=1.0 + 5.0 + 2.0 + 4.0)
    took = time.monotonic() - t0
    try:
        assert not th.is_alive(), f"the stop has not ended after {took:.1f} s (grace 5 s + SIGKILL wait 2 s)"
        assert box["out"]["overran"] and took >= 1.0 + 5.0 - 0.5, (took, box)
        assert not any(alive(x) for x in pids_in(jp))
    finally:
        reap(pids_in(jp))


def test_job_timeout_in_the_rescore_ends_its_children(tmp_path, monkeypatch):
    """A re-score job past its own timeout: its shell and its child both end (not the shell alone). The child
    starts 1 s after the job (so it is not in the tree as first read at the start: the kill must find it)."""
    c, new, mpath, _ = B.coord_case(tmp_path, monkeypatch)
    k = new()
    k._rescore_stop = threading.Event()
    pf = tmp_path / "pids"
    with pytest.raises(subprocess.TimeoutExpired):
        k._run_local(f"echo $$ >> {pf}; sleep 1; sleep 30 >/dev/null 2>&1 & echo $! >> {pf}; sleep 20",
                     timeout=3.0, cwd=str(tmp_path))
    ps = pids_in(pf)
    try:
        assert len(ps) == 2 and not any(alive(x) for x in ps), [x for x in ps if alive(x)]
    finally:
        reap(ps)


def test_after_the_stop_its_processes_are_checked_again(tmp_path, monkeypatch):
    """The stop's kill failed for a child (here: the first _kill_trees only finds the processes); the job's
    shell ends by itself, its child lives on: the check after the jobs ends the child and reports none left."""
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch, n_jobs=2)
    pf = tmp_path / "pids"

    def job(self, node, job, gpu_id):
        self._run_local(f"sleep 30 >/dev/null 2>&1 & echo $! >> {pf}; sleep 2", timeout=60, cwd=str(tmp_path))
        return SC.JobResult(job.job_id, False, node.hostname, gpu_id, 0.5, error="x",
                            failure_mode=SC.FailureMode.TIMEOUT)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_execute_job", job)
    real = SC.ScriptsCoordinator._kill_trees
    n = {"calls": 0}

    def first_fails(self, leaders):
        n["calls"] += 1
        if n["calls"] == 1:
            for x in leaders:
                self._track_tree(x)
            return False
        return real(self, leaders)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_kill_trees", first_fails)
    try:
        out = new().rescore(str(mpath), ["rigX"], 1.0, margin_s=0.0)
        child = pids_in(pf)
        assert out["overran"] and child and not any(alive(x) for x in child), f"child left alive: {child}"
        assert out["processes_left"] == [], out
    finally:
        reap(pids_in(pf))


# =============================================================================================== estimate (m05-m09)
def test_estimate_ignores_infinite_and_failed_runtimes(tmp_path, monkeypatch):
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch)
    man = json.loads(mpath.read_text())
    a = man["jobs"]["chunk_0001"]["attempts"]
    a.append(dict(a[0], runtime=float("inf")))
    a.append(dict(a[0], runtime=99.0, success=False))
    mpath.write_text(json.dumps(man))
    new().rescore(str(mpath), ["rigX"], 3600.0)
    r, = json.loads(mpath.read_text())["rescored"]
    assert r["estimate_slowest_job"]["seconds"] == 0.5 and r["estimate_seconds"] == 2 * 0.5, r


def test_estimate_with_two_workers(tmp_path, monkeypatch):
    """localhost with 2 GPUs, stagger 0.2 s, 3 jobs: ceil(3/2) x (0.5 + 0.2) + (2 - 1) x 0.2 = 1.6 s."""
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch, n_jobs=6)
    cfg = json.loads((tmp_path / "cfg.json").read_text())
    for n in cfg["nodes"]:
        if n["hostname"] == "localhost":
            n["gpu_count"] = 2
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    man = json.loads(mpath.read_text())
    man["config_file_sha256"] = sha((tmp_path / "cfg.json").read_bytes())
    mpath.write_text(json.dumps(man))
    monkeypatch.setattr(SC, "STAGGER_LOCALHOST", 0.2)
    new().rescore(str(mpath), ["rigX"], 3600.0)
    r, = json.loads(mpath.read_text())["rescored"]
    assert r["estimate_seconds"] == 1.6, r


# =============================================================================================== point 6: NITs
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_time_left_is_refused(tmp_path, monkeypatch, bad):
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch)
    calls.clear()
    with pytest.raises(SC.RescoreError, match="not a finite number"):
        new().rescore(str(mpath), ["rigX"], bad)
    assert calls == [] and "rescored" not in json.loads(mpath.read_text())


@pytest.mark.parametrize("text", ["nan", "inf", "-inf", "Infinity"])
def test_non_finite_time_left_is_refused_on_the_command_line(tmp_path, monkeypatch, capsys, text):
    c, _, mpath, _ = B.coord_case(tmp_path, monkeypatch)
    monkeypatch.setenv("TFM_RIG_PROFILE", "config")
    monkeypatch.setattr(sys, "argv", ["scripts_coordinator.py", "--jobs-file", "jobs.json", "--config", "cfg.json",
                                      "--local-tree", "launch", "--continue-manifest", str(mpath),
                                      "--redo-nodes", "rigX", f"--time-left-s={text}"])
    with pytest.raises(SystemExit) as e:
        SC.main()
    assert e.value.code == 2 and "not a finite number of seconds" in capsys.readouterr().err


def test_no_limit_runs_without_a_stop(tmp_path, monkeypatch, capsys):
    """--time-left-s none (WATCHER's Step 3 limit 0): no fit check, no stop, the record says no_limit."""
    c, _, mpath, _ = B.coord_case(tmp_path, monkeypatch)
    monkeypatch.setenv("TFM_RIG_PROFILE", "config")
    monkeypatch.setattr(sys, "argv", ["scripts_coordinator.py", "--jobs-file", "jobs.json", "--config", "cfg.json",
                                      "--local-tree", "launch", "--continue-manifest", str(mpath),
                                      "--redo-nodes", "rigX", "--time-left-s", "none"])
    assert SC.main() == 0
    r, = json.loads(mpath.read_text())["rescored"]
    assert r["no_limit"] is True and r["time_left_seconds"] is None and r["overran"] is False, r


def _limit_tree(tmp, minutes):
    (tmp / "agents").mkdir(parents=True)
    (tmp / "agents" / "__init__.py").write_text("")
    (tmp / "agents" / "watcher_agent.py").write_text(
        f"class WatcherConfig:\n    def get_step_timeout_minutes(self, step):\n        return {minutes!r}\n")
    return subprocess.run([sys.executable, "-B", str(S3R_FILE), "limit-s"], cwd=tmp, capture_output=True, text=True)


@pytest.mark.parametrize("minutes,want", [(0, "0"), (-5, "0"), (0.001, "1"), (120, "7200"), (0.01, "1")])
def test_limit_s_zero_is_no_limit(tmp_path, minutes, want):
    p = _limit_tree(tmp_path, minutes)
    assert p.returncode == 0 and p.stdout.strip() == want, p


@pytest.mark.parametrize("bad", ["'x'", "True", "float('nan')", "None"])
def test_limit_s_refuses_a_non_number(tmp_path, bad):
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "__init__.py").write_text("")
    (tmp_path / "agents" / "watcher_agent.py").write_text(
        f"class WatcherConfig:\n    def get_step_timeout_minutes(self, step):\n        return {bad}\n")
    p = subprocess.run([sys.executable, "-B", str(S3R_FILE), "limit-s"], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 3 and "not a number of minutes" in p.stdout, p


def test_overran_needs_the_record(tmp_path, capsys):
    m = tmp_path / "scripts_run_manifest.json"
    m.write_text(json.dumps({"jobs": {}, "rescored": [{"overran": False}]}))
    assert S3R.main(["overran", "--manifest", str(m), "--rigs", "rigX", "--limit-s", "60"]) == 3
    out = capsys.readouterr().out
    assert "does not record it" in out and "overran WATCHER" not in out, out


# =============================================================================================== point 5: sha256
def test_after_rescore_records_accepted_sha256(tmp_path, capsys):
    run = tmp_path
    (run / "chunk_0000.json").write_text('[{"seed": 1}]')
    m = run / "scripts_run_manifest.json"
    man = {"jobs": {"chunk_0000": {"output_file": "chunk_0000.json", "accepted_node": "localhost", "attempts": []},
                    "chunk_0001": {"output_file": "chunk_0001.json", "accepted_node": "rigB", "attempts": [],
                                   "accepted_sha256": "kept"}},
           "rescored": [{"nodes": ["rigA"], "machine": "localhost", "jobs": ["chunk_0000"], "failed": [],
                         "overran": False}],
           "discarded": [{"node": "rigA", "reason": "no_answer", "jobs": ["chunk_0000"]}]}
    m.write_text(json.dumps(man))
    assert S3R.main(["after-rescore", "--manifest", str(m)]) == 0
    got = json.loads(m.read_text())["jobs"]
    assert got["chunk_0000"].get("accepted_sha256") == sha(b'[{"seed": 1}]'), got
    assert got["chunk_0001"]["accepted_sha256"] == "kept"
    (run / "chunk_0000.json").unlink()
    assert S3R.main(["after-rescore", "--manifest", str(m)]) == 3
    assert "re-scored result of job chunk_0000 is not in this run's results folder" in capsys.readouterr().out


# =============================================================================================== point 4: moves
def drive(tmp, kind, point, mutant=None):
    env = dict(os.environ)
    mutant = mutant or DRIVER_MUTANT
    if mutant:
        env["B137_R2_MUTANT"] = json.dumps(mutant)
    p = subprocess.run([sys.executable, "-u", DRIVER, str(tmp), kind, point], capture_output=True, text=True,
                       timeout=120, env=env)
    (tmp / "driver.log").write_text(p.stdout + "\n--- stderr\n" + p.stderr)
    reap(pids_in(tmp / "jobpids"))
    return p


def reader(mpath):
    p = subprocess.run([sys.executable, "-B", str(S3R_FILE), "moves", "--manifest",
                        str(mpath)], capture_output=True, text=True)
    assert p.returncode == 0, p
    return S3R.moves(mpath, show=False), p.stdout


@pytest.mark.parametrize("kind,point", [("aside", "before_move"), ("aside", "after_move"),
                                        ("stopped", "before_move"), ("stopped", "after_move")])
def test_kill_between_record_and_move(tmp_path, kind, point):
    """Point 4 (owner 19:28: "the round's tests kill it at both points"): the coordinator is SIGKILLed after the
    "moving" line and before the move, or after the move and before the "moved" line, for both folders. The
    run's next reader (utils/step3_results.py moves) says where the file really is."""
    p = drive(tmp_path, kind, point)
    assert p.returncode == -signal.SIGKILL and (tmp_path / "killed_at").read_text() == point, p.stderr[-1500:]
    mpath = Path((tmp_path / "mpath").read_text())
    lines = [json.loads(x) for x in (mpath.parent / "job_nodes.jsonl").read_text().splitlines()]
    moving = [x for x in lines if x["event"] == "moving"]
    assert len(moving) == 1 and not [x for x in lines if x["event"] == "moved"], lines
    src, dst = Path(moving[0]["from"]), Path(moving[0]["file"])
    folder = {"aside": "set_aside_before_rescore", "stopped": "stopped_rescore"}[kind]
    assert dst.parent.name == folder and moving[0]["kind"] == folder
    real = src if point == "before_move" else dst
    assert real.is_file() and not (dst if point == "before_move" else src).exists()
    assert moving[0]["sha256"] == sha(real.read_bytes())
    got, text = reader(mpath)
    assert len(got) == 1 and got[0]["is_at"] == str(real) and got[0]["recorded_moved"] is False, got
    assert "checked on disk" in got[0]["status"] and str(real) in text, text


def test_moves_recorded_twice_when_not_killed(tmp_path):
    p = drive(tmp_path, "none", "-")
    assert p.returncode == 0, p.stderr[-1500:]
    mpath = Path((tmp_path / "mpath").read_text())
    lines = [json.loads(x) for x in (mpath.parent / "job_nodes.jsonl").read_text().splitlines()]
    ev = [x["event"] for x in lines if x["event"] in ("moving", "moved")]
    assert ev == ["moving", "moved"], ev
    got, _ = reader(mpath)
    man = json.loads(mpath.read_text())
    assert got[0]["recorded_moved"] is True and got[0]["is_at"] == man["rescored"][0]["set_aside"][0]["file"]


# =============================================================================================== end to end
def test_e2e_time_left_and_registered_margin_from_the_shell(tmp_path):
    """The shell passes WATCHER's limit less the seconds it has run (not the whole limit: the attacker's m15) and
    no margin, so the coordinator takes the registered default and records the registry file's sha256."""
    run, env = B.tree(tmp_path, deaths={"rigA": "after"})
    p = B.go(run, env)
    man = B.passed(run, p)
    m = re.search(r"\[B137\] re-scoring the jobs of rigA on localhost \((\d+)s of (\d+)s used; time left passed: "
                  r"(\S+)\)", p.stdout)
    assert m, p.stdout[-3000:]
    used, limit, shown = int(m.group(1)), int(m.group(2)), m.group(3)
    left = int(stub_value(run, "TIME LEFT"))
    assert used >= 1 and limit == 7200 and str(left) == shown, (used, limit, left)
    assert limit - used <= left <= limit - used + 1, f"time left {left}, limit {limit}, used {used}"
    assert stub_value(run, "MARGIN") == "None"
    r, = man["rescored"]
    assert r["margin_seconds"] == registered().default and r["margin_from"]["given"] is None, \
        f"margin_seconds {r['margin_seconds']}, registered default {registered().default}"
    assert r["margin_from"]["registry_sha256"] == sha((run / REG_REL).read_bytes())


def test_e2e_margin_given_to_the_shell(tmp_path):
    run, env = B.tree(tmp_path, deaths={"rigA": "after"})
    p = B.go(run, env, "--rescore-margin-s", "7")
    man = B.passed(run, p)
    assert stub_value(run, "MARGIN") == "7" and "Ignoring unknown option: --rescore-margin-s" not in p.stdout
    r, = man["rescored"]
    assert r["margin_seconds"] == 7.0 and r["margin_from"]["given"] == 7.0, r


def test_e2e_margin_out_of_bounds_stops_with_one_error_line(tmp_path):
    run, env = B.tree(tmp_path, deaths={"rigA": "after"})
    p = B.go(run, env, "--rescore-margin-s", "5000")
    B.stopped(run, p, "did not finish (coordinator exit 2)")
    assert "[B137] re-score refused: rescore_margin_s: rescore_margin_s=5000.0 above maximum 1800.0" in p.stdout
    assert len(error_lines(p)) == 1, error_lines(p)
    assert "rescored" not in B.manifest(run)


def test_e2e_too_long_stops_with_one_error_line(tmp_path):
    """The rc 4 stop (s420a's check_time_limit_stops scenario): one ERROR line, the shell's."""
    wa = (REPO / "agents" / "watcher_agent.py").read_text()
    old = "    step_timeout_minutes: int = 120\n"
    run, env = B.tree(tmp_path, deaths={"rigA": "after"},
                      overrides={"agents/watcher_agent.py": wa.replace(old, "    step_timeout_minutes: float = 0.01\n")})
    p = B.go(run, env)
    B.stopped(run, p, "would not fit in WATCHER's Step 3 limit")
    assert "[B137] re-score refused: " in p.stdout and len(error_lines(p)) == 1, error_lines(p)


def test_e2e_limit_zero_is_no_limit(tmp_path):
    """WATCHER's Step 3 limit 0 is no limit (agents/watcher_agent.py:3768); Step 3 does the same: the dead rig's
    jobs are re-scored, no stop, rows equal a clean run."""
    wa = (REPO / "agents" / "watcher_agent.py").read_text()
    old = "    step_timeout_minutes: int = 120\n"
    run, env = B.tree(tmp_path, deaths={"rigA": "after"},
                      overrides={"agents/watcher_agent.py": wa.replace(old, "    step_timeout_minutes: int = 0\n")})
    p = B.go(run, env)
    man = B.passed(run, p)
    assert stub_value(run, "TIME LEFT") == "none"
    r, = man["rescored"]
    assert r["no_limit"] is True and r["overran"] is False and r["failed"] == [], r
    assert B.rows(run) == B.clean_rows(tmp_path / "clean")


def test_e2e_second_check_sees_a_rewritten_copy(tmp_path):
    """The attacker's m16: localhost's holdout copy written again after the re-score, same bytes: rewritten."""
    run, env = B.tree(tmp_path, deaths={"rigA": "after", "localhost": "rewrite_same_on_rescore"})
    p = B.go(run, env)
    B.stopped(run, p, "localhost's history copies are rewritten after the re-score")


def _watcher_cmd(run, env, *extra):
    return ["env", "-i", *[f"{k}={v}" for k, v in env.items()], "env", "-C", str(run),
            "bash", B.SCRIPT, "--chunk-size", "3", "--survivors", "survivors_input.json", *extra]


def test_e2e_watcher_runner_sees_the_stop_and_its_error_line(tmp_path):
    """Point 1, end to end: WATCHER's own runner starts Step 3 with the same limit Step 3 reads (120 s here). The
    re-score overruns; with a 30 s margin the coordinator's stop, its record and the shell's one ERROR line come
    before WATCHER's limit: the runner returns (no kill), exit 3, the job's processes are gone."""
    from agents.watcher_agent import WatcherAgent
    limit = 120
    wa = (REPO / "agents" / "watcher_agent.py").read_text()
    old = "    step_timeout_minutes: int = 120\n"
    run, env = B.tree(tmp_path, deaths={"rigA": "after", "localhost": "slow_rescore_real"},
                      overrides={"agents/watcher_agent.py": wa.replace(old, f"    step_timeout_minutes: float = {limit / 60!r}\n")})
    stub = SimpleNamespace(_write_progress_atomic=lambda *a, **k: None)
    t0 = time.time()
    try:
        res = WatcherAgent._run_step_streaming(stub, _watcher_cmd(run, env, "--rescore-margin-s", "30"), 99, limit)
    except subprocess.TimeoutExpired:
        pytest.fail(f"WATCHER killed Step 3 at its {limit} s limit: the stop did not come first")
    finally:
        reap(pids_in(run / "slow_pids"))
    took = time.time() - t0
    err = error_lines(SimpleNamespace(stdout=res.stdout))
    man = B.manifest(run)
    print(f"E2E-W: rc {res.returncode} after {took:.1f} s (limit {limit} s); rescored {man.get('rescored')}")
    assert res.returncode == 3 and took < limit, (res.returncode, took)
    assert len(err) == 1 and "overran WATCHER's Step 3 limit" in err[0] and " What to do: " in err[0], err
    r, = man["rescored"]
    assert r["overran"] is True and r["margin_seconds"] == 30.0 and r["processes_left"] == [], r
    assert not (run / B.MERGED).exists()


# =============================================================================================== point 7: mutants
_shipped_same_group = B.test_run_local_own_group      # s432a's test, turned round by point 1 (not collected here)
_gate_rig_times = B.check_estimate_from_rig_times     # shipped end-to-end gates, as targets of test_mutant_r2
_gate_dies_after_the_pull = B.check_dies_after_the_pull


def _attack_a1(tmp_path):
    """The attacker's BREAK 1 test (tests/attack_s438a), run on the mutated coordinator through its driver."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_att_s438a", HERE / "attack_s438a" / "test_attack_s438a.py")
    att = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(att)
    env_before = os.environ.get("B137_R2_MUTANT")
    os.environ["B137_R2_MUTANT"] = json.dumps(DRIVER_MUTANT)
    try:
        att.test_a1_watchers_group_kill_stops_rescore_job(tmp_path)
    finally:
        if env_before is None:
            os.environ.pop("B137_R2_MUTANT", None)
        else:
            os.environ["B137_R2_MUTANT"] = env_before
# (name, file, old, new, test, words): `test` is a function of this file run on the mutated tree (unit: a
# compiled module in place of SC; e2e: B.MUTANT in the run tree; driver: B137_R2_MUTANT), and `words` must be
# in its failure. A kill by an import error, a fixture break or a timeout is not counted.
MUTANTS_R2 = [
    # point 1: the process group and the stop by pid
    ("r2_own_session", "scripts_coordinator.py", "text=True, cwd=cwd)",
     "text=True, cwd=cwd, start_new_session=True)", "u:_shipped_same_group", "not Step 3's group"),
    ("r2_own_session_watcher", "scripts_coordinator.py", "text=True, cwd=cwd)",   # BREAK 1 under WATCHER's runner
     "text=True, cwd=cwd, start_new_session=True)", "u:_attack_a1", "re-score job outlived WATCHER's kill"),
    ("r2_kill_leader_only", "scripts_coordinator.py",
     "                for leader in leaders:\n                    self._track_tree(leader, table)\n", "",
     "u:test_job_timeout_in_the_rescore_ends_its_children", None),
    ("r2_kill_not_tracked", "scripts_coordinator.py", "                    tracked[c] = table[c][1]\n",
     "                    pass\n", "u:test_rescore_job_in_step3_group_and_stop_ends_only_its_own",
     "the stop did not end the job's child"),
    ("r2_no_recheck", "scripts_coordinator.py", "        left = self._kill_rescore_procs() if overran else []",
     "        left = []", "u:test_after_the_stop_its_processes_are_checked_again", "child left alive"),
    ("r2_grace_500", "scripts_coordinator.py", "RESCORE_KILL_GRACE_S = 5.0", "RESCORE_KILL_GRACE_S = 500.0",
     "u:test_stop_uses_the_real_grace", "has not ended after"),
    ("r2_start_not_counted", "scripts_coordinator.py",
     "        left_now = None if no_limit else float(time_left_s) - (t_run - self._started_mono)",
     "        left_now = None if no_limit else float(time_left_s)", "u:test_stop_counts_from_the_coordinators_start",
     "time_left_at_start_seconds"),
    # the margin
    ("r2_margin_not_in_stop", "scripts_coordinator.py",
     "        stop_in = None if no_limit else max(0.0, left_now - margin)",
     "        stop_in = None if no_limit else max(0.0, left_now)", "u:test_stop_comes_the_margin_before_the_time_left",
     "stop_after_seconds"),
    ("r2_margin_not_in_fit", "scripts_coordinator.py",
     "        budget = None if no_limit else time_left_s - margin", "        budget = None if no_limit else time_left_s",
     "u:test_fit_check_takes_the_margin_off", "DID NOT RAISE"),
    ("r2_margin_constant", "scripts_coordinator.py", "    raw = spec.default if value is None else value",
     "    raw = 120.0 if value is None else value", "u:test_margin_read_from_the_registry_not_a_constant",
     "42.5"),
    ("r2_margin_bounds", "scripts_coordinator.py", "    ok, why = spec.validate_value(v)", "    ok, why = True, None",
     "u:test_margin_outside_its_bounds_is_refused_before_anything_moves[-1.0]", "DID NOT RAISE"),
    ("r2_margin_finite", "scripts_coordinator.py",
     "    if isinstance(raw, bool) or not math.isfinite(v):", "    if False:",
     "u:test_margin_outside_its_bounds_is_refused_before_anything_moves[nan]", "DID NOT RAISE"),
    ("r2_shell_margin_dropped", "run_step3_full_scoring.sh",
     ';; --rescore-margin-s) B137_MARGIN_ARG="$2"; shift 2 ;;', ";;", "e:test_e2e_margin_given_to_the_shell",
     "'None' == '7'"),
    ("r2_shell_whole_limit", "run_step3_full_scoring.sh",   # the attacker's m15
     '    B137_LEFT="$((B137_LIMIT_S - SECONDS))"', '    B137_LEFT="$B137_LIMIT_S"',
     "e:test_e2e_time_left_and_registered_margin_from_the_shell", "time left 7200"),
    ("r2_registry_default", REG_REL, "                default=180.0,\n                affects_runtime=True,",
     "                default=60.0,\n                affects_runtime=True,",
     "e:test_e2e_time_left_and_registered_margin_from_the_shell", "margin_seconds"),
    # [B137 r4, F6; owner 2026-12-23 8:54 AM] r2_watcher_margin (the margin dropped from stop_in, end to end under WATCHER's
    # runner) is retired: since round 3 it is a race; s567a measured it surviving 2 of 6 runs. The same line is guarded by
    # r3_q3a_margin_in_deadline (tests/test_b137_fix_r3.py) and by r2_margin_not_in_stop above, neither a race.
    # point 4: the moving/moved record
    ("r2_no_moving_line", "scripts_coordinator.py",
     '        self._job_log(dict(line, event="moving", time=datetime.now().isoformat()))\n', "",
     "d:aside:before_move", "assert 0 == 1"),
    ("r2_no_moved_line", "scripts_coordinator.py",
     '        self._job_log(dict(line, event="moved", time=datetime.now().isoformat()))\n', "",
     "u:test_moves_recorded_twice_when_not_killed", "['moving']"),
    ("r2_reader_trusts_record", "utils/step3_results.py",
     "        if dst.exists() and not src.exists():", "        if not done:\n            where, how = str(dst), 'x'\n"
     "        elif dst.exists() and not src.exists():", "d:stopped:before_move", "is_at"),
    # point 5
    ("r2_no_rescore_sha", "utils/step3_results.py", '            rec[jid]["accepted_sha256"] = sha256(f)\n            hashed += 1\n',
     "            hashed += 1\n", "u:test_after_rescore_records_accepted_sha256", "accepted_sha256"),
    # point 6
    ("r2_nan_time_left", "scripts_coordinator.py", "            if not ok_num:", "            if False:",
     "u:test_non_finite_time_left_is_refused[nan]", "DID NOT RAISE"),
    ("r2_nan_cli", "scripts_coordinator.py", "    if not math.isfinite(v):\n        raise argparse.ArgumentTypeError",
     "    if False:\n        raise argparse.ArgumentTypeError",
     "u:test_non_finite_time_left_is_refused_on_the_command_line[nan]", "SystemExit"),
    ("r2_two_error_lines", "scripts_coordinator.py",
     '        print(f"[B137] re-score refused: {e}" if args.continue_manifest else f"ERROR: {e}")',
     '        print(f"ERROR: {e}")', "e:test_e2e_too_long_stops_with_one_error_line", "re-score refused"),
    ("r2_limit_zero_stops", "utils/step3_results.py", "    print(max(1, int(minutes * 60)) if minutes > 0 else 0)",
     "    print(int(minutes * 60))", "u:test_limit_s_zero_is_no_limit[-5-0]", "stdout='-300"),
    ("r2_shell_zero_is_limit", "run_step3_full_scoring.sh",
     '    if [[ "$B137_LIMIT_S" == "0" ]]; then B137_LEFT=none; fi', "", "e:test_e2e_limit_zero_is_no_limit",
     "would not fit in WATCHER's Step 3 limit"),
    ("r2_tiny_limit_is_none", "utils/step3_results.py", "    print(max(1, int(minutes * 60)) if minutes > 0 else 0)",
     "    print(int(minutes * 60) if minutes > 0 else 0)", "u:test_limit_s_zero_is_no_limit[0.001-1]", "stdout='0"),
    # the attacker's survivors (and its m02, m07, m14, rerun here on the new code)
    ("m02_no_sigkill", "scripts_coordinator.py",
     "        for sig, wait in ((signal.SIGTERM, RESCORE_KILL_GRACE_S), (signal.SIGKILL, RESCORE_SIGKILL_WAIT_S)):",
     "        for sig, wait in ((signal.SIGTERM, RESCORE_KILL_GRACE_S),):", "u:test_stop_uses_the_real_grace", None),
    ("m07_fastest", "scripts_coordinator.py", "        slowest = max(measured[source]) if source else None",
     "        slowest = min(measured[source]) if source else None", "e:_gate_rig_times", None),
    ("m14_pulled_left", "utils/step3_results.py", "        if folder.is_dir():", "        if False:",
     "e:_gate_dies_after_the_pull", None),
    ("m05_inf_runtime", "scripts_coordinator.py", "if a.get(\"success\") and math.isfinite(secs) and secs > 0:",
     "if a.get(\"success\") and secs > 0:", "u:test_estimate_ignores_infinite_and_failed_runtimes", None),
    ("m06_failed_runtime", "scripts_coordinator.py", "if a.get(\"success\") and math.isfinite(secs) and secs > 0:",
     "if math.isfinite(secs) and secs > 0:", "u:test_estimate_ignores_infinite_and_failed_runtimes", "99.0"),
    ("m08_rounds", "scripts_coordinator.py", "            rounds = math.ceil(len(redo_jobs) / workers)",
     "            rounds = max(1, len(redo_jobs) // workers)", "u:test_estimate_with_two_workers", "0.9"),
    ("m09_stagger_term", "scripts_coordinator.py",
     "rounds * (slowest[0] + loc.stagger_delay) + (workers - 1) * loc.stagger_delay",
     "rounds * (slowest[0] + loc.stagger_delay)", "u:test_estimate_with_two_workers", "1.4"),
    ("m12_overran_no_record", "utils/step3_results.py", "    if last.get(\"overran\") is not True:", "    if False:",
     "u:test_overran_needs_the_record", "does not record it"),
    ("m16_rewritten_off", "run_step3_full_scoring.sh",
     '        elif [[ "$(_r3_mark)" != "$R3_MARK" ]]; then\n            B137_VALUE=rewritten',
     '        elif false; then\n            B137_VALUE=rewritten', "e:test_e2e_second_check_sees_a_rewritten_copy",
     "rc 0"),
]


def _unit(name):
    fn = name.split("[")[0]
    param = name[len(fn) + 1:-1] if "[" in name else None
    return fn, param


def _run_unit(fn, param, tmp_path, monkeypatch, capsys):
    f = globals()[fn]
    import inspect
    sig = inspect.signature(f).parameters
    kw = {}
    if "tmp_path" in sig:
        kw["tmp_path"] = tmp_path
    if "monkeypatch" in sig:
        kw["monkeypatch"] = monkeypatch
    if "capsys" in sig:
        kw["capsys"] = capsys
    if param is not None:
        marks = [m for m in getattr(f, "pytestmark", []) if m.name == "parametrize"]
        names = [n.strip() for n in marks[0].args[0].split(",")]
        for vals in marks[0].args[1]:
            vals = vals if isinstance(vals, tuple) else (vals,)
            pid = "-".join(str(v) for v in vals)
            if pid == param:
                kw.update(dict(zip(names, vals)))
                break
        else:
            raise LookupError(f"no case {param} of {fn}")
    f(**kw)


@pytest.mark.parametrize("name,rel,old,new,check,words", MUTANTS_R2, ids=[m[0] for m in MUTANTS_R2])
def test_mutant_r2(name, rel, old, new, check, words, tmp_path, monkeypatch, capsys):
    """Each guard of this round, broken alone, turns its own test red with its own words (not an import error,
    a fixture break or a timeout: the text must be there, and the failure must carry `words` when given)."""
    global SC, S3R_FILE, DRIVER_MUTANT
    src = (REPO / rel).read_text()
    assert src.count(old) == 1, (name, old)
    kind, target = check.split(":", 1)
    err = None
    if kind == "u":
        fn, param = _unit(target)
        real = (SC, B.SC, S3R.__dict__.copy())
        mod = None
        if rel == "scripts_coordinator.py":
            mod = type(sys)(f"r2_mutant_{name}")
            mod.__file__ = str(REPO / rel)
            sys.modules[mod.__name__] = mod
            exec(compile(src.replace(old, new), mod.__file__, "exec"), mod.__dict__)
            SC = B.SC = mod
        elif rel == "utils/step3_results.py":
            exec(compile(src.replace(old, new), str(REPO / rel), "exec"), S3R.__dict__)
            mf = tmp_path / "mutant_utils" / "utils" / "step3_results.py"
            mf.parent.mkdir(parents=True)
            mf.write_text(src.replace(old, new))
            S3R_FILE = mf
        if rel == "scripts_coordinator.py":
            DRIVER_MUTANT = {"old": old, "new": new}
        try:
            try:
                _run_unit(fn, param, tmp_path, monkeypatch, capsys)
            except (Exception, pytest.fail.Exception, SystemExit) as e:
                if isinstance(e, (ImportError, SyntaxError)) or "no case" in str(e):
                    raise AssertionError(f"mutant {name}: not a kill ({type(e).__name__}: {e})")
                err = e
        finally:
            SC, B.SC = real[0], real[1]
            S3R.__dict__.clear()
            S3R.__dict__.update(real[2])
            S3R_FILE, DRIVER_MUTANT = REPO / "utils" / "step3_results.py", None
    elif kind == "e":
        B.MUTANT[rel] = (old, new)
        try:
            globals()[target](tmp_path)
        except (Exception, pytest.fail.Exception) as e:
            err = e
        finally:
            B.MUTANT.clear()
    else:                                              # d:KIND:POINT, the kill-point driver on the mutated coordinator
        dkind, point = target.split(":")
        if rel == "scripts_coordinator.py":
            try:
                p = drive(tmp_path, dkind, point, mutant={"old": old, "new": new})
                assert p.returncode == -signal.SIGKILL, p.stderr[-800:]
                mpath = Path((tmp_path / "mpath").read_text())
                lines = [json.loads(x) for x in (mpath.parent / "job_nodes.jsonl").read_text().splitlines()]
                assert len([x for x in lines if x["event"] == "moving"]) == 1
            except (Exception, pytest.fail.Exception) as e:
                err = e
        else:                                          # the reader mutated: run it on a real kill
            p = drive(tmp_path, dkind, point)
            assert p.returncode == -signal.SIGKILL
            mpath = Path((tmp_path / "mpath").read_text())
            saved = S3R.__dict__.copy()
            exec(compile(src.replace(old, new), str(REPO / rel), "exec"), S3R.__dict__)
            try:
                got = S3R.moves(mpath, show=False)
                lines = [json.loads(x) for x in (mpath.parent / "job_nodes.jsonl").read_text().splitlines()]
                mv, = [x for x in lines if x["event"] == "moving"]
                real = mv["from"] if point == "before_move" else mv["file"]
                assert got[0]["is_at"] == real, f"is_at {got[0]['is_at']} != {real}"
            except (Exception, pytest.fail.Exception) as e:
                err = e
            finally:
                S3R.__dict__.clear()
                S3R.__dict__.update(saved)
    assert err is not None, f"mutant {name} SURVIVED {check}"
    if isinstance(err, (subprocess.TimeoutExpired, ImportError, SyntaxError)):
        raise AssertionError(f"mutant {name}: not a kill ({type(err).__name__})")
    if words:
        assert words in f"{type(err).__name__}: {err}", f"mutant {name} killed by another reason: {err!s:.600}"
    print(f"KILLED {name} by {check}: {type(err).__name__}: {str(err).splitlines()[0][:200] if str(err) else ''}")
