#!/usr/bin/env python3
"""tests/test_b137_fix_r3.py -- [s562a] B137 fix round 3 (owner 2026-12-22 3:56 PM: Beta R1's four LIVE points,
Q1, Q3, Q6, Q9, and nothing else). CPU only. No GPU, rig, network or real draw; every fixture is synthetic.

REAL: run_step3_full_scoring.sh end to end through the shipped harness of tests/test_b137_dead_rig.py (fake
ssh/scp, CPU worker), ScriptsCoordinator.rescore / _node_executor, utils/step3_results.after_rescore. FAKE: ssh,
scp, and ScriptsCoordinator._execute_job in the unit cases. Nothing here measures hit rate.

  Q1  a missing or option-like value of --rescore-margin-s is refused before any side effect (exit 2)
  Q3  (a) the re-score's deadline is fixed before its plan is written: the stop comes at it, no job starts after
      it, and no job that ends after it is taken; (b) after the stop, queued jobs do not sleep their stagger.
      The first pass (no re-score) still sleeps its staggers with time.sleep.
  Q6  a rig's after-jobs reply that shows other history bytes stops the run (exit 3) even when (i) the reply
      was cut off and later tries were silent, (ii) ssh exited non-zero; and (iii) [a change to the one-dataset
      guard as it was on main before B137] a later clean reply does not clear it
  Q9  each discarded rig's WARNING line lists that rig's own re-scored jobs only
  test_mutant_r3: each guard of this round, broken alone, turns its own test red with its own words.

    python3 -B -m pytest -q tests/test_b137_fix_r3.py
"""
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import test_b137_dead_rig as B                 # noqa: E402
import utils.step3_results as S3R              # noqa: E402
SC = B.SC
RECORD = "survivors_with_scores.history_inputs.json"
SCRIPT = B.SCRIPT
COORD = "scripts_coordinator.py"
S3R_REL = "utils/step3_results.py"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------------- Q1
BAD_MARGINS = {
    "option_after": ["--rescore-margin-s", "--dry-run"],               # Beta's case: --dry-run eaten as the value
    "empty": ["--rescore-margin-s", "", "--dry-run"],
    "last_word": ["--dry-run", "--rescore-margin-s"],                   # no value at all
    "negative": ["--rescore-margin-s", "-5", "--dry-run"],
}


def check_q1(tmp, which=tuple(BAD_MARGINS)):
    """A fresh pair from a clean run; then each bad argv, with rigA set to die after its jobs: exit 2, one
    ERROR line naming the value, no ssh or scp, no job, the pair's bytes unchanged. Controls: --dry-run alone and
    --rescore-margin-s 60 --dry-run are dry runs (exit 0, no job)."""
    run, env = B.tree(tmp)
    B.passed(run, B.go(run, env))
    agg, rec = _sha(run / B.MERGED), _sha(run / RECORD)
    for d in run.glob("dead_*"):
        d.unlink()
    shutil.rmtree(run / "done", ignore_errors=True)
    (run / "deaths.json").write_text(json.dumps({"rigA": "after"}))
    log = Path(env["STUB_LOG"])

    def second(extra):
        n0 = len(log.read_text().splitlines()) if log.exists() else 0
        p = subprocess.run(["bash", SCRIPT, "--chunk-size", "3", "--survivors", "survivors_input.json", *extra],
                           cwd=run, capture_output=True, text=True, timeout=900, env=env)
        new = log.read_text().splitlines()[n0:] if log.exists() else []
        return p, new
    for name in which:
        extra = BAD_MARGINS[name]
        p, new = second(extra)
        out = p.stdout + p.stderr
        assert p.returncode == 2, f"{name}: rc {p.returncode} for {extra}\n{out[-2000:]}"
        err = [x for x in p.stdout.splitlines() if x.startswith("ERROR: [B137] Step 3 refused: --rescore-margin-s")]
        assert len(err) == 1, f"{name}: no refusal line\n{out[-2000:]}"
        val = extra[extra.index("--rescore-margin-s") + 1] if extra[-1] != "--rescore-margin-s" else ""
        assert f"'{val}'" in err[0], (name, err[0])
        assert not [x for x in new if x.startswith(("ssh ", "scp "))], f"{name}: ssh/scp after the refusal: {new}"
        assert "JOBS DONE" not in new, f"{name}: jobs were sent"
        assert _sha(run / B.MERGED) == agg and _sha(run / RECORD) == rec, f"{name}: the pair changed"
    for extra in (["--dry-run"], ["--rescore-margin-s", "60", "--dry-run"]):
        p, new = second(extra)
        assert p.returncode == 0 and "DRY RUN - Stopping" in p.stdout, (extra, p.returncode)
        assert "JOBS DONE" not in new
        assert _sha(run / B.MERGED) == agg and _sha(run / RECORD) == rec


def test_q1_bad_margin_refused_before_anything(tmp_path):
    check_q1(tmp_path)


# ----------------------------------------------------------------------------------------------------- Q3
class _NoTimer:
    """threading.Timer that never fires: only the workers' own deadline checks act."""
    def __init__(self, *a, **k):
        self.daemon = True

    def start(self):
        pass

    def cancel(self):
        pass


def _slow_plan(monkeypatch, secs, marks):
    real_log = SC.ScriptsCoordinator._job_log

    def slow_log(self, line):
        if line.get("event") == "plan" and line.get("phase") == "rescore":
            time.sleep(secs)                                    # a slow fsync of the plan line
            marks["plan_done"] = time.monotonic()
        return real_log(self, line)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_job_log", slow_log)


def test_q3a_stop_comes_at_the_deadline(tmp_path, monkeypatch):
    """The plan takes 0.8 s to write; the deadline is 2.0 s after the coordinator's start. The job (a real
    process) starts before it; the stop must come at the deadline, not 0.8 s late."""
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch, n_jobs=2)    # chunk_0000 rigX, chunk_0001 localhost
    monkeypatch.setattr(SC, "RESCORE_KILL_GRACE_S", 1.0)
    marks = {}
    _slow_plan(monkeypatch, 0.8, marks)
    real_stop = SC.ScriptsCoordinator._stop_rescore_jobs

    def stop(self):
        marks.setdefault("stop", time.monotonic())
        return real_stop(self)

    def job(self, node, job, gpu_id):
        marks["job_start"] = time.monotonic()
        r = self._run_local("sleep 30", timeout=60, cwd=str(tmp_path))
        return SC.JobResult(job.job_id, r.returncode == 0, node.hostname, gpu_id, 0.5,
                            error=None if r.returncode == 0 else "stopped", failure_mode=SC.FailureMode.TIMEOUT)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_stop_rescore_jobs", stop)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_execute_job", job)
    k = new()
    deadline = k._started_mono + 182.0 - 180.0
    k.rescore(str(mpath), ["rigX"], 182.0, margin_s=180.0)
    r = json.loads(mpath.read_text())["rescored"][-1]
    assert marks.get("job_start", deadline) < deadline, "fixture: the job was to start before the deadline"
    assert "stop" in marks, "the stop never came"
    assert r["overran"] is True, "not overran: the stop did not come at the deadline"
    late = marks["stop"] - deadline
    assert late < 0.4, f"the stop came {late:.2f} s after the deadline (the plan's writing time was not counted)"


def test_q3a_no_job_starts_after_the_deadline(tmp_path, monkeypatch):
    """No timer at all: the plan's writing ends past the deadline; the job must not start, and the re-score is
    recorded as overran."""
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch, n_jobs=2)
    marks = {}
    _slow_plan(monkeypatch, 0.8, marks)
    monkeypatch.setattr(SC.threading, "Timer", _NoTimer)

    def job(self, node, job, gpu_id):
        marks["job_start"] = time.monotonic()
        out = tmp_path / job.expected_output
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text('[{"seed": 1}]')
        return SC.JobResult(job.job_id, True, node.hostname, gpu_id, 0.1, output_file=job.expected_output)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_execute_job", job)
    k = new()
    deadline = k._started_mono + 180.65 - 180.0
    k.rescore(str(mpath), ["rigX"], 180.65, margin_s=180.0)
    man = json.loads(mpath.read_text())
    r = man["rescored"][-1]
    assert marks["plan_done"] > deadline, "fixture: the plan was to end past the deadline"
    assert "job_start" not in marks, f"started: a job started {marks['job_start'] - deadline:.2f} s after the deadline"
    assert r["overran"] is True and man["jobs"]["chunk_0000"]["accepted_node"] is None, r


def test_q3a_a_job_ending_after_the_deadline_is_not_taken(tmp_path, monkeypatch):
    """No timer at all: the job starts before the deadline and ends after it; it is not taken."""
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch, n_jobs=2)
    monkeypatch.setattr(SC.threading, "Timer", _NoTimer)
    marks = {}

    def job(self, node, job, gpu_id):
        marks["job_start"] = time.monotonic()
        time.sleep(1.2)
        out = tmp_path / job.expected_output
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text('[{"seed": 1}]')
        marks["job_end"] = time.monotonic()
        return SC.JobResult(job.job_id, True, node.hostname, gpu_id, 1.2, output_file=job.expected_output)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_execute_job", job)
    k = new()
    deadline = k._started_mono + 180.6 - 180.0
    k.rescore(str(mpath), ["rigX"], 180.6, margin_s=180.0)
    man = json.loads(mpath.read_text())
    r = man["rescored"][-1]
    assert marks["job_start"] < deadline < marks["job_end"], "fixture: the job was to straddle the deadline"
    acc = man["jobs"]["chunk_0000"]["accepted_node"]
    assert acc is None and r["overran"] is True, f"taken after the deadline: accepted_node {acc}, overran {r['overran']}"


def test_q3b_no_stagger_sleep_after_the_stop(tmp_path, monkeypatch):
    """Three jobs on one localhost worker with the real 3 s stagger; the first runs past the stop (11 s). The
    two queued jobs are recorded as not started without sleeping 3 s each."""
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch, n_jobs=6)     # rigX: chunk_0000, 0002, 0004
    monkeypatch.setattr(SC, "STAGGER_LOCALHOST", 3.0)                       # the real value
    monkeypatch.setattr(SC, "RESCORE_KILL_GRACE_S", 1.0)
    starts = []

    def slow(self, node, job, gpu_id):
        starts.append(job.job_id)
        out = tmp_path / job.expected_output
        out.parent.mkdir(parents=True, exist_ok=True)
        self._run_local(f"printf '[1, 2' > {out}; sleep 60", timeout=120, cwd=str(tmp_path))
        return SC.JobResult(job.job_id, False, node.hostname, gpu_id, 0.5, error="slow",
                            failure_mode=SC.FailureMode.TIMEOUT)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_execute_job", slow)
    k = new()
    t0 = k._started_mono
    k.rescore(str(mpath), ["rigX"], 12.0, margin_s=1.0)        # estimate 3 x (0.5 + 3) = 10.5 s: fits 11 s
    took = time.monotonic() - t0
    r = json.loads(mpath.read_text())["rescored"][-1]
    assert starts == ["chunk_0000"] and r["overran"] is True, (starts, r)
    assert took < 13.5, f"rescore() returned {took:.2f} s after start; queued jobs slept their staggers"


def test_q3_first_pass_staggers_unchanged(tmp_path, monkeypatch):
    """The first pass (no re-score) waits its staggers with time.sleep, as before: one per job after the first
    on a worker, and one between worker starts; Event.wait is never used for them."""
    sleeps, waits = [], []
    real_sleep = time.sleep

    def rec_sleep(s):
        sleeps.append(s)
        real_sleep(min(s, 0.01))
    real_wait = SC.threading.Event.wait

    def rec_wait(self, timeout=None):
        waits.append(timeout)
        return real_wait(self, timeout)
    monkeypatch.setattr(SC.time, "sleep", rec_sleep)
    monkeypatch.setattr(SC.threading.Event, "wait", rec_wait)
    monkeypatch.setattr(SC.NodeConfig, "stagger_delay", property(lambda self: 0.25))
    c, new, mpath, calls = B.coord_case(tmp_path, monkeypatch, n_jobs=6)     # 3 jobs each on rigX and localhost
    assert c._rescore_stop is None and getattr(c, "_rescore_deadline", None) is None   # green on the reviewed tree too
    assert sleeps.count(0.25) == 2 * 2, sleeps        # 2 nodes x (3 jobs - 1); one GPU each: no worker stagger
    assert 0.25 not in waits, waits


# ----------------------------------------------------------------------------------------------------- Q6
BAD = hashlib.sha256(b"[99]").hexdigest()          # a train history other than the run's (synthetic)

SSH_Q6 = r'''#!/bin/bash
echo "ssh $*" >> "$STUB_LOG"
host="${1#*@}"
[ -e "$STUB_RUN/dead_$host" ] && { echo "ssh: connect to host $host port 22: No route to host" >&2; exit 255; }
case "$2" in *scoring_chunks*|*full_scoring_results*) exit 0;; "df "*) echo 1; exit 0;; esac
mkdir -p "$STUB_ROOT/$host$STUB_RUN"
cmd="${2//"$STUB_RUN/_ramdisk"/"$STUB_ROOT/$host$STUB_RUN/_ramdisk"}"
if [[ "$2" == *S109F_END* ]] && /bin/grep -q '^JOBS DONE' "$STUB_LOG" && [ -f "$STUB_RUN/q6_$host" ]; then
  n=$(cat "$STUB_RUN/q6_n_$host" 2>/dev/null || echo 0); n=$((n+1)); echo $n > "$STUB_RUN/q6_n_$host"
  mode=$(sed -n "${n}p" "$STUB_RUN/q6_$host"); [ -z "$mode" ] && mode=$(tail -n 1 "$STUB_RUN/q6_$host")
  echo "Q6 $host try $n: $mode" >> "$STUB_LOG"
  real=$(bash -c "$cmd")
  bad=$(printf '%s\n' "$real" | sed -E "s/^S109F_SHA [0-9a-f]+ (.*train_history\.json)$/S109F_SHA $Q6_BAD \1/")
  case "$mode" in
    conflict_end_0)   printf '%s\n' "$bad"; exit 0 ;;
    conflict_end_255) printf '%s\n' "$bad"; exit 255 ;;
    conflict_cut)     printf '%s\n' "$bad" | /bin/grep -v '^S109F_END'; exit 255 ;;
    silence)          exit 255 ;;
    real)             printf '%s\n' "$real"; exit 0 ;;
  esac
fi
exec bash -c "$cmd"
'''

Q6_CASES = {
    "A_conflict_end_exit0": ["conflict_end_0"],                  # control: a mismatch, as on BASE
    "B_conflict_cut_then_silence": ["conflict_cut", "silence"],    # (i)
    "C_conflict_end_exit255": ["conflict_end_255"],             # (ii)
    "D_conflict_cut_then_clean": ["conflict_cut", "real"],       # (iii): a change to main's one-dataset guard
    "E_silence": ["silence"],                                    # control: B137 discards and re-scores
}
MISMATCH_WORDS = "are not the ones the jobs were sent to"


def q6_run(tmp, case):
    run, env = B.tree(tmp)
    (run / "stubbin" / "ssh").write_text(SSH_Q6)
    (run / "q6_rigA").write_text("\n".join(Q6_CASES[case]) + "\n")
    env["Q6_BAD"] = BAD
    p = B.go(run, env)
    return run, env, p


def check_q6(tmp, case):
    run, env, p = q6_run(tmp, case)
    tries = [x for x in Path(env["STUB_LOG"]).read_text().splitlines() if x.startswith("Q6 rigA")]
    assert tries, "fixture: rigA's after-jobs reply was not scripted"
    if case == "E_silence":
        man = B.passed(run, p)
        assert [d["node"] for d in man["discarded"]] == ["rigA"]
        assert man["history_inputs"]["copies_after_jobs"]["rigA"] == "no_answer"
        return
    B.stopped(run, p, MISMATCH_WORDS)
    assert not (run / RECORD).exists(), "a history record after a mismatch stop"
    assert not [x for x in p.stdout.splitlines() if x.startswith("[B137] re-scoring")], "a re-score after a mismatch"
    man = B.manifest(run)
    assert man.get("history_inputs", {}).get("matched") is not True, man.get("history_inputs")
    assert not man.get("rescored"), man.get("rescored")
    if case == "D_conflict_cut_then_clean":
        assert "a later reply did not show them" in p.stdout, p.stdout[-3000:]


@pytest.mark.parametrize("case", [c for c in Q6_CASES if not c.startswith("D_")])
def test_q6_other_bytes_in_a_reply_that_did_not_end(case, tmp_path):
    check_q6(tmp_path, case)


def test_q6_iii_a_clean_reply_after_a_conflict_does_not_clear_it(tmp_path):
    """[Q6 (iii); changes the one-dataset guard as it was on main before B137] conflict in a cut reply, then a
    clean one: on ffdec6d and on the reviewed package the rig's own results are accepted (exit 0); now a stop."""
    check_q6(tmp_path, "D_conflict_cut_then_clean")


# ----------------------------------------------------------------------------------------------------- Q9
def check_q9_two_rigs(tmp):
    """check_two_rigs_dead's setup: each rig's WARNING names its own discarded jobs, with their count, and no
    job of the other rig."""
    run, env = B.tree(tmp, rigs=("rigA", "rigB"), deaths={"rigA": "after"})
    (run / "die_at_pull_rigB").write_text("")
    p = B.go(run, env)
    man = B.passed(run, p)
    assert len(man["discarded"]) == 2
    for d in man["discarded"]:
        w = B.warning(p, d["node"])
        own = sorted(d["jobs"])
        other = sorted(j for x in man["discarded"] if x["node"] != d["node"] for j in x["jobs"])
        assert own and f"; {len(own)} job(s) were re-scored on localhost ({', '.join(own)})." in w, (d, w)
        assert not any(j in w for j in other), f"{d['node']}'s WARNING names another rig's job: {w}"


def test_q9_two_rigs_each_warning_its_own_jobs(tmp_path):
    check_q9_two_rigs(tmp_path)


def check_q9_unit(tmp, capsys):
    """after_rescore on a record: one re-score entry for three rigs; rigC had no job outstanding."""
    rd = Path(tmp) / "rd"
    rd.mkdir()
    jobs = {"j0": "rigA", "j1": "rigB", "j2": "rigA", "j3": "localhost"}
    rec = {}
    for j, n in jobs.items():
        (rd / f"{j}.json").write_text("[1]")
        rec[j] = {"output_file": f"{j}.json", "planned_node": n, "accepted_node": "localhost", "attempts": []}
    man = {"jobs": rec,
           "rescored": [{"nodes": ["rigA", "rigB", "rigC"], "machine": "localhost", "jobs": ["j0", "j1", "j2"],
                         "failed": [], "overran": False}],
           "discarded": [{"node": "rigA", "reason": "no_answer", "jobs": ["j0", "j2"]},
                         {"node": "rigB", "reason": "no_answer", "jobs": ["j1"]},
                         {"node": "rigC", "reason": "copies_gone", "jobs": []}]}
    mp = rd / "scripts_run_manifest.json"
    mp.write_text(json.dumps(man))
    capsys.readouterr()
    S3R.after_rescore(str(mp), None)
    out = capsys.readouterr().out
    w = {n: [x for x in out.splitlines() if x.startswith(f"WARNING: {S3R.TAG} Step 3 finishes without {n}:")]
         for n in ("rigA", "rigB", "rigC")}
    assert all(len(v) == 1 for v in w.values()), out
    assert "; 2 job(s) were re-scored on localhost (j0, j2)." in w["rigA"][0], w["rigA"]
    assert "; 1 job(s) were re-scored on localhost (j1)." in w["rigB"][0], w["rigB"]
    assert "; 0 job(s) were re-scored on localhost." in w["rigC"][0], w["rigC"]


def test_q9_unit_own_jobs_and_zero_jobs(tmp_path, capsys):
    check_q9_unit(tmp_path, capsys)


# ------------------------------------------------------------------------------------------------- mutants
# (name, file, old, new, check, words): `old` must be in the file exactly once; the check, run on the mutated
# file, must fail, and its failure text must carry `words`.
MUTANTS_R3 = [
    ("r3_q1_dash_value", SCRIPT, '-z "$_I4C_V" || "$_I4C_V" == -* ]]', '-z "$_I4C_V" ]]',
     "e2e:q1", "option_after: rc"),
    ("r3_q1_scan_case", SCRIPT, "            ;; --rescore-margin-s) _I4C_V=", "            ;; --no-such-option-r3) _I4C_V=",
     "e2e:q1", "option_after: rc"),
    ("r3_q3a_timer_to_deadline", COORD,
     "threading.Timer(max(0.0, deadline - time.monotonic()), self._stop_rescore_jobs)",
     "threading.Timer(stop_in, self._stop_rescore_jobs)", "u:test_q3a_stop_comes_at_the_deadline",
     "the plan's writing time was not counted"),
    ("r3_q3a_margin_in_deadline", COORD,      # r2_watcher_margin's anchor, as a unit case (its e2e kill is a race)
     "        stop_in = None if no_limit else max(0.0, left_now - margin)",
     "        stop_in = None if no_limit else max(0.0, left_now)", "u:test_q3a_stop_comes_at_the_deadline",
     "the stop never came"),
    ("r3_q3a_no_start_check", COORD,
     "                    self._past_rescore_deadline()        # [B137 r3, Beta R1 Q3a] past the deadline: the stop\n",
     "                    pass\n", "u:test_q3a_no_job_starts_after_the_deadline", "started: a job started"),
    ("r3_q3a_not_taken_check", COORD,
     "if self._rescore_stop is not None and result.success and self._past_rescore_deadline():",
     "if False:", "u:test_q3a_a_job_ending_after_the_deadline_is_not_taken", "taken after the deadline"),
    ("r3_q3b_wait_not_sleep", COORD,
     "                    if self._rescore_stop is not None:       # [B137 r3, Beta R1 Q3b] the stop ends the wait\n"
     "                        self._rescore_stop.wait(node.stagger_delay)\n                    else:\n"
     "                        time.sleep(node.stagger_delay)\n",
     "                    time.sleep(node.stagger_delay)\n", "u:test_q3b_no_stagger_sleep_after_the_stop",
     "queued jobs slept their staggers"),
    ("r3_q6_function_conflict", SCRIPT,
     'if [[ "$got" =~ ^[0-9a-f]{64}$ && "$got" != "${_RC_WANT[$n]}" ]]; then',
     'if false; then', "e2e:q6:B_conflict_cut_then_silence", "rc 0"),
    ("r3_q6_i_ii_keep", SCRIPT,
     'done; [[ "$R3_BAD" != "UNAVAILABLE:"* || -z "$R3_CONFLICT" ]] || R3_BAD="$R3_CONFLICT"', "done; true",
     "e2e:q6:C_conflict_end_exit255", "rc 0"),
    ("r3_q6_iii_clean_after_conflict", SCRIPT,
     'fi; if [[ -n "$R3_CONFLICT" && " mismatch no_answer " != *" $R3_VALUE "* ]]; then',
     'fi; if false; then', "e2e:q6:D_conflict_cut_then_clean", "rc 0"),
    ("r3_q9_own_jobs", S3R_REL, 'jobs = [j for j in redone.get(d["node"], []) if j in own]',
     'jobs = redone.get(d["node"], [])', "q9unit", "(j0, j2)"),
]


@pytest.mark.parametrize("name,rel,old,new,check,words", MUTANTS_R3, ids=[m[0] for m in MUTANTS_R3])
def test_mutant_r3(name, rel, old, new, check, words, tmp_path, monkeypatch, capsys):
    """Each guard of this round, broken alone, turns its own test red with its own words."""
    global SC, S3R
    src = (REPO / rel).read_text()
    assert src.count(old) == 1, f"{name}: anchor not found once in {rel}"
    try:
        if check.startswith("e2e:"):
            B.MUTANT.clear()
            B.MUTANT[rel] = (old, new)
            try:
                if check == "e2e:q1":
                    check_q1(tmp_path, ("option_after",))
                else:
                    check_q6(tmp_path, check.split(":", 2)[2])
            finally:
                B.MUTANT.clear()
        else:
            mod = type(sys)(f"b137_r3_mutant_{name}")
            mod.__file__ = str(REPO / rel)
            sys.modules[mod.__name__] = mod
            exec(compile(src.replace(old, new), str(REPO / rel), "exec"), mod.__dict__)
            if check == "q9unit":
                real = S3R
                S3R = mod
                try:
                    check_q9_unit(tmp_path, capsys)
                finally:
                    S3R = real
            else:
                real = SC, B.SC
                SC = B.SC = mod
                try:
                    globals()[check[2:]](tmp_path, monkeypatch)
                finally:
                    SC, B.SC = real
    except (AssertionError, pytest.fail.Exception) as e:
        assert words in str(e), f"{name}: red, but not for its own words ({words!r}): {str(e)[:600]}"
        return
    raise AssertionError(f"mutant {name} survived {check}")
