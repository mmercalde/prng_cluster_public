#!/usr/bin/env python3
"""tests/test_b137_dead_rig.py -- B137 (s420a): a dead or unproven rig no longer stops Step 3.

Owner 2026-12-11 08:57: "the manifest records which job went to which machine, a dead rig's results for the
run are discarded, all of its jobs are re-scored on a checked machine, and the after-jobs check runs again."
Owner 2026-12-11 12:11: "B137: yes to all five recommendations. On 3, if the jobs to re-score would not fit
in the 120-minute limit, the run stops."

REAL here: run_step3_full_scoring.sh end to end, ramdisk_preload.sh (only RAMDISK_BASE is pointed at the run
tree), generate_step3_scoring_jobs.py, scripts_coordinator.py (planning, threads, retry, job record,
manifest, --continue-manifest), utils/step3_results.py, full_scoring_worker.py main() on CPU, the merge.
FAKE: ssh and scp (a rig is a folder under remote/<rig>/; a file dead_<rig> makes every ssh to it exit 255
and every scp fail), and ScriptsCoordinator._execute_job (it runs the real worker on CPU in the node's
folder instead of ssh; a rig can be told to die at a chosen point). No GPU, no network, no /dev/shm.

    python3 -B -m pytest -q tests/test_b137_dead_rig.py
Nothing here measures hit rate.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO))
import test_step3_stale_chunk_repro as R                     # noqa: E402  (tree builder, CPU worker child)

SCRIPT = "run_step3_full_scoring.sh"
BASE_REV = "f7546c4"
SEEDS = [1001, 2002, 3003, 4004, 5005, 6006, 7007, 8008, 9009, 1111, 2222, 3333]   # 4 jobs of 3
NPZ_NAME, CFG_NAME = "bidirectional_survivors_binary.npz", "optimal_scorer_config.json"
MERGED = "survivors_with_scores.json"
MUTANT = {}                                       # relative path -> (old, new), set only by test_mutant
TAG = "[B137]"

# The coordinator in the run tree: the REAL scripts_coordinator.py (REAL_COORD), main() included, with only
# _execute_job replaced. deaths.json says how each rig dies:
#   before        dead at its first job (all its jobs fail; the coordinator retries them on localhost)
#   during:N      dead after N of its jobs ended well (those files stay on the rig)
#   after         dead after all jobs ended, before the pull
#   at_pull       answers the pull, dead after it (so before the after-jobs check)
#   copies_gone   answers, but its history copies are gone after the jobs (cannot be proven)
#   mismatch      answers, but other draws are in its holdout copy after the jobs
#   cut:<job_id>  answers and matches, but that job's file is cut off after the coordinator's check
#   lostcheck:<job>  writes that job's file (with other scores), but the check of it is lost: the job is
#                 retried on localhost and the rig's file stays there (B135's shape)
# [s432a; owner 2026-12-19 12:55]
#   ready_gone    answers, both copies right, only the ready mark gone after the jobs (rig or localhost)
#   slow_rescore  (localhost) the re-score is slow: its job starts a process group (a shell, a sleep 600
#                 child) that half-writes the result file and waits; --time-left-s is set so the estimate
#                 fits (n_jobs x (slowest localhost job + 3 s) + 20 s; the shell's value goes to STUB_LOG)
#   "zero_runtime": true   every job ends with runtime 0.0 (no machine has a measured time)
# [s444a; owner 2026-12-19 19:28]
#   slow_rescore        as above; with no --rescore-margin-s given to the shell the wrapper passes 0, and the
#                       time left it sets is that much larger (so the stop stays at the estimate + 20 s)
#   slow_rescore_real   the same slow job, but the shell's own --time-left-s and margin are kept
#   rewrite_same_on_rescore  (localhost) after the re-score its holdout copy is written again, same bytes
# Every re-score logs the shell's --time-left-s and --rescore-margin-s (TIME LEFT / MARGIN FROM SHELL).
WRAPPER = r'''
import importlib.util, json, os, shutil, subprocess, sys, time
from pathlib import Path
spec = importlib.util.spec_from_file_location('scripts_coordinator', os.environ['REAL_COORD'])
rc = importlib.util.module_from_spec(spec)
sys.modules['scripts_coordinator'] = rc
spec.loader.exec_module(rc)
RUN, ROOT = Path.cwd(), Path(os.environ['STUB_ROOT'])
SHM, BASE = '/dev/shm/prng/step3/', '/home/michael/distributed_prng_analysis/'
CTL = json.loads((RUN / 'deaths.json').read_text()) if (RUN / 'deaths.json').exists() else {}
CONT = '--continue-manifest' in sys.argv
if CONT:     # [s444a] what the shell passed, for every re-score
    i = sys.argv.index('--time-left-s') + 1
    MG = sys.argv[sys.argv.index('--rescore-margin-s') + 1] if '--rescore-margin-s' in sys.argv else None
    open(os.environ['STUB_LOG'], 'a').write(f'TIME LEFT FROM SHELL {sys.argv[i]}\nMARGIN FROM SHELL {MG}\n')
if CONT and CTL.get('localhost') == 'slow_rescore':
    m = json.loads(Path(sys.argv[sys.argv.index('--continue-manifest') + 1]).read_text())
    redo = sys.argv[sys.argv.index('--redo-nodes') + 1].split()
    slow = max(a['runtime'] for r in m['jobs'].values() for a in r['attempts'] if a['success'] and a['node'] == 'localhost')
    n = sum(1 for r in m['jobs'].values() if r['accepted_node'] in redo)
    if MG is None:          # [s444a] no margin given to the shell: this case keeps its stop at +20 s
        sys.argv += ['--rescore-margin-s', '0']
    sys.argv[i] = str(round(n * (slow + rc.STAGGER_LOCALHOST) + 20 + float(MG or 0), 1))
def kill(h):
    (RUN / f'dead_{h}').write_text('dead')
def tree_of(h):
    return RUN if h == 'localhost' else ROOT / h
def ended(h):
    d = RUN / 'done'
    return len(list(d.glob(h + '__*'))) if d.is_dir() else 0
def parses(p):
    try:
        d = json.loads(p.read_text())
        return isinstance(d, (list, dict)) and d != []
    except Exception:
        return False
def fake(self, node, job, gpu_id):
    h, t0, how = node.hostname, time.time(), CTL.get(node.hostname, '')
    if how == 'before' or (how.startswith('during:') and ended(h) >= int(how.split(':')[1])):
        kill(h)
    if h != 'localhost' and (RUN / f'dead_{h}').exists():
        return rc.JobResult(job_id=job.job_id, success=False, node=h, gpu_id=gpu_id, runtime=0.0,
                            error='ssh: connect to host: No route to host (fake)', failure_mode=rc.FailureMode.SSH_ERROR)
    ram = f'{RUN}/_ramdisk/step3/' if h == 'localhost' else f'{ROOT}/{h}{RUN}/_ramdisk/step3/'
    args = [a.replace(SHM, ram).replace(BASE, str(tree_of(h)) + '/') for a in job.args]
    out = tree_of(h) / self.output_dir / Path(job.expected_output).name
    out.parent.mkdir(parents=True, exist_ok=True)
    args[args.index('--output-file') + 1] = str(out)
    sp = RUN / f'w_{h}_{job.job_id}_{len(list(RUN.glob("w_*.spec.json")))}.spec.json'
    res = sp.with_name(sp.name + '.res')
    sp.write_text(json.dumps({'tree': str(RUN), 'argv': args, 'result': str(res)}))
    if CONT and h == 'localhost' and CTL.get('localhost') in ('slow_rescore', 'slow_rescore_real'):
        out.parent.mkdir(parents=True, exist_ok=True)
        self._run_local(f"sleep 600 & echo $! >> {RUN}/slow_pids; echo $$ >> {RUN}/slow_pids; "
                        f"printf '[1, 2' > {out}; wait", timeout=job.timeout, cwd=str(RUN))
        ok = out.is_file() and parses(out)
        return rc.JobResult(job_id=job.job_id, success=ok, node=h, gpu_id=gpu_id, runtime=time.time() - t0,
                            output_file=job.expected_output if ok else None,
                            error=None if ok else 'stopped (fake)', failure_mode=None if ok else rc.FailureMode.TIMEOUT)
    p = subprocess.run([sys.executable, '-B', os.environ['T4B_TEST'], '--_runner', str(sp)],
                       capture_output=True, text=True)
    sp.with_name(sp.name + '.log').write_text(p.stdout[-4000:] + p.stderr[-4000:])
    (RUN / 'done').mkdir(exist_ok=True)
    (RUN / 'done' / f'{h}__{job.job_id}__{t0}').write_text('')
    if how == 'lostcheck:' + job.job_id and out.is_file():
        rows = json.loads(out.read_text())
        for r in rows:
            r['score'] = -1.0                  # other scores than localhost will give
        out.write_text(json.dumps(rows))
        return rc.JobResult(job_id=job.job_id, success=False, node=h, gpu_id=gpu_id, runtime=time.time() - t0,
                            error='Timeout checking file (fake)', failure_mode=rc.FailureMode.TIMEOUT)
    ok = out.is_file() and parses(out)
    if ok and how == 'cut:' + job.job_id:
        out.write_bytes(out.read_bytes()[:40])
    return rc.JobResult(job_id=job.job_id, success=ok, node=h, gpu_id=gpu_id,
                        runtime=0.0 if CTL.get('zero_runtime') else time.time() - t0,
                        output_file=job.expected_output if ok else None,
                        error=None if ok else 'File missing (fake)', failure_mode=None if ok else rc.FailureMode.MISSING)
rc.ScriptsCoordinator._execute_job = fake
code = rc.main()
if not CONT:
    for h, how in CTL.items():
        if how == 'after':
            kill(h)
        elif how == 'copies_gone':
            shutil.rmtree(f'{ROOT}/{h}{RUN}/_ramdisk', ignore_errors=True)
        elif how == 'mismatch':
            Path(f'{ROOT}/{h}{RUN}/_ramdisk/step3/holdout_history.json').write_text(json.dumps(list(range(60))))
        elif how == 'ready_gone':
            Path(f'{RUN}/_ramdisk/step3/.ready' if h == 'localhost' else f'{ROOT}/{h}{RUN}/_ramdisk/step3/.ready').unlink()
    open(os.environ['STUB_LOG'], 'a').write('JOBS DONE\n')
    if CTL.get('localhost') == 'copies_gone':
        shutil.rmtree(f'{RUN}/_ramdisk/step3', ignore_errors=True)
else:
    if CTL.get('localhost') == 'rewrite_on_rescore':
        Path(f'{RUN}/_ramdisk/step3/holdout_history.json').write_text(json.dumps(list(range(60))))
    elif CTL.get('localhost') == 'rewrite_same_on_rescore':     # [s444a] same bytes, a new file (mark changes)
        _h = Path(f'{RUN}/_ramdisk/step3/holdout_history.json')
        _b = _h.read_bytes()
        _h.unlink()
        _h.write_bytes(_b)
    open(os.environ['STUB_LOG'], 'a').write('RESCORE DONE\n')
sys.exit(code)
'''

SSH = r'''#!/bin/bash
echo "ssh $*" >> "$STUB_LOG"
host="${1#*@}"
[ -e "$STUB_RUN/dead_$host" ] && { echo "ssh: connect to host $host port 22: No route to host" >&2; exit 255; }
case "$2" in *scoring_chunks*|*full_scoring_results*) exit 0;; "df "*) echo 1; exit 0;; esac
mkdir -p "$STUB_ROOT/$host$STUB_RUN"
exec bash -c "${2//"$STUB_RUN/_ramdisk"/"$STUB_ROOT/$host$STUB_RUN/_ramdisk"}"
'''

SCP = r'''#!/bin/bash
echo "scp $*" >> "$STUB_LOG"
args=("$@"); n=${#args[@]}; dest="${args[$((n-1))]}"
if [[ "$dest" == *:* ]]; then
  host="${dest%%:*}"; path="${dest#*:}"; host="${host#*@}"
  [ -e "$STUB_RUN/dead_$host" ] && { echo "scp: ssh: connect to host $host: No route to host" >&2; exit 1; }
  rel="${path#/home/michael/distributed_prng_analysis/}"
  mkdir -p "$STUB_ROOT/$host/$rel"
  for s in "${args[@]:0:$((n-1))}"; do [[ "$s" == -* ]] && continue; cp "$s" "$STUB_ROOT/$host/$rel/"; done
  exit 0
fi
src=""; for a in "${args[@]:0:$((n-1))}"; do [[ "$a" == -* ]] && continue; src="$a"; done
host="${src%%:*}"; host="${host#*@}"; path="${src#*:}"
[ -e "$STUB_RUN/dead_$host" ] && { echo "scp: ssh: connect to host $host: No route to host" >&2; exit 1; }
mapped="$STUB_ROOT/$host/${path#/home/michael/distributed_prng_analysis/}"
shopt -s nullglob; files=( $mapped )
if [[ ${#files[@]} -eq 0 ]]; then echo "scp: no results from $host (stub)" >&2; exit 1; fi
mkdir -p "$dest" && cp "${files[@]}" "$dest/" || exit 1
[ -e "$STUB_RUN/die_at_pull_$host" ] && echo dead > "$STUB_RUN/dead_$host"
exit 0
'''


def sha(b):
    return hashlib.sha256(b).hexdigest()


def git_show(rev, path):
    return subprocess.run(["git", "show", f"{rev}:{path}"], cwd=REPO, check=True,
                          capture_output=True, text=True).stdout


def tree(tmp, rigs=("rigA",), deaths=None, base=False, overrides=None):
    """A run tree with `rigs` and localhost (rigs first, so they get jobs first). base=True: the shell and
    the coordinator of f7546c4."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    run = tmp / "run"
    pre = (REPO / "ramdisk_preload.sh").read_text()
    line = 'RAMDISK_BASE="/dev/shm/prng"'
    assert pre.count(line) == 1
    coord = tmp / "real_coord.py"
    coord.write_text(git_show(BASE_REV, "scripts_coordinator.py") if base
                     else (REPO / "scripts_coordinator.py").read_text())
    ov = {SCRIPT: git_show(BASE_REV, SCRIPT) if base else (REPO / SCRIPT).read_text(),
          "scripts_coordinator.py": WRAPPER,
          "ramdisk_preload.sh": pre.replace(line, f'RAMDISK_BASE="{run}/_ramdisk"')}
    ov.update(overrides or {})
    if not base:                                   # a mutant (test_mutant) changes one guard in this tree
        for rel, (old, new) in MUTANT.items():
            if rel == "scripts_coordinator.py":
                t = coord.read_text()
                assert t.count(old) == 1, (rel, old)
                coord.write_text(t.replace(old, new))
            else:
                t = ov.get(rel) or (REPO / rel).read_text()
                assert t.count(old) == 1, (rel, old)
                ov[rel] = t.replace(old, new)
    R.build_tree(run, ov)
    R.place_inputs(run)
    (run / "survivors_input.json").write_text(json.dumps(R.synth_rows(SEEDS)))
    nodes = [{"hostname": h, "username": "michael", "gpu_count": 1, "gpu_type": "cpu",
              "script_path": "/home/michael/distributed_prng_analysis", "python_env": sys.executable}
             for h in rigs]
    nodes.append({"hostname": "localhost", "username": "michael", "gpu_count": 1, "gpu_type": "cpu",
                  "script_path": str(run), "python_env": sys.executable})
    (run / "distributed_config.json").write_text(json.dumps({"nodes": nodes}))
    (run / CFG_NAME).write_text("{}")
    (run / NPZ_NAME).write_bytes(b"synthetic, only copied by the preload")
    if deaths:
        (run / "deaths.json").write_text(json.dumps(deaths))
    env = R.shell_env(run, 0)
    sb = run / "stubbin"
    for name, text in (("ssh", SSH), ("scp", SCP)):
        (sb / name).write_text(text)
        os.chmod(sb / name, 0o755)
    (run / "bash_env").write_text('sleep() { echo "sleep $*" >> "$STUB_LOG"; }\n')
    env.update(STUB_RUN=str(run), BASH_ENV=str(run / "bash_env"), REAL_COORD=str(coord),
               STUB_ROOT=str(run / "remote"))
    return run, env


def go(run, env, *extra):
    argv = ["bash", SCRIPT, "--chunk-size", "3", "--survivors", "survivors_input.json", *extra]
    p = subprocess.run(argv, cwd=run, capture_output=True, text=True, timeout=900, env=env)
    (run / "shell.log").write_text(f"rc {p.returncode}\n{p.stdout}\n--- stderr\n{p.stderr}")
    return p


def run_dir(run):
    d = [x for x in (run / "full_scoring_results").glob("full_scoring_results_*") if x.is_dir()]
    assert len(d) == 1, d
    return d[0]


def manifest(run):
    return json.loads((run_dir(run) / "scripts_run_manifest.json").read_text())


def text(p):
    return p.stdout + p.stderr


def rows(run):
    """The merged rows without the per-run worker stamps (as check_normal_run_as_base does)."""
    out = json.loads((run / MERGED).read_text())
    for r in out:
        for k in ("timestamp", "scored_at", "hostname"):
            r.get("metadata", {}).pop(k, None)
    return out


def passed(run, p):
    assert p.returncode == 0 and "VALIDATION PASSED" in p.stdout, text(p)[-3000:]
    assert len(rows(run)) == len(SEEDS)
    return manifest(run)


def stopped(run, p, words):
    assert p.returncode == 3, f"rc {p.returncode}\n{text(p)[-3000:]}"
    assert words in p.stdout, text(p)[-3000:]
    err = [x for x in p.stdout.splitlines() if x.startswith(("ERROR: [B137]", "ERROR: [one-dataset guard]"))]
    assert err and all(" What to do: " in x for x in err), err      # the coordinator's own line comes before
    assert not (run / MERGED).exists() and "VALIDATION PASSED" not in p.stdout


def warning(p, rig):
    w = [x for x in p.stdout.splitlines() if x.startswith(f"WARNING: {TAG} Step 3 finishes without {rig}:")]
    assert len(w) == 1, p.stdout[-3000:]
    return w[0]


_CLEAN = {}


def clean_rows(tmp):
    """The merged rows of a run with no dead rig (one per session)."""
    if "rows" not in _CLEAN:
        run, env = tree(Path(tmp) / "clean")
        p = go(run, env)
        passed(run, p)
        _CLEAN["rows"] = rows(run)
    return _CLEAN["rows"]


def jobs_of(man, node, key="accepted_node"):
    return sorted(j for j, r in man["jobs"].items() if r[key] == node)


# ----------------------------------------------------------------------------------------- end to end
def check_no_dead_rig_as_base(tmp):
    """No dead rig: the merged rows, the result files, the printed text and every ssh/scp call equal f7546c4's,
    except the pull's destination (the holding folder pulled/<rig>/, emptied and removed before the merge).
    The manifest only gains the B137 fields, and the folder only job_nodes.jsonl."""
    got = []
    for tag in ("new", "base"):
        run, env = tree(Path(tmp) / tag, base=(tag == "base"))
        p = go(run, env)
        passed(run, p)
        rd = run_dir(run)
        man = manifest(run)
        new = {"jobs", "jobs_file_sha256", "config_file_sha256", "job_log"}
        assert (set(man) & new == new) == (tag == "new"), sorted(man)
        for k in new | {"timestamp", "runtime_seconds", "run_id", "output_dir"}:
            man.pop(k, None)
        man["outputs"] = sorted(man["outputs"])      # rigA's and localhost's threads end in either order

        def norm(s):
            s = s.replace(rd.name, "<RD>").replace(str(run), "<RUN>")
            s = re.sub(r"\d+\.\d+s\)", "<S>)", s)
            s = re.sub(r"(Runtime: |\"runtime(_seconds)?\": )[\d.]+s?", r"\1<T>", s)
            return re.sub(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(\.\d+)?", "<TIME>", s)
        chunks = {}
        for f in sorted(rd.glob("chunk_*.json")):           # the worker's own stamps taken out, as in rows()
            c = json.loads(f.read_text())
            for r in c:
                for k in ("timestamp", "worker_hostname"):
                    r.get("metadata", {}).pop(k, None)
            chunks[f.name] = json.dumps(c)
        listing = sorted(str(q.relative_to(rd)) for q in rd.rglob("*") if q.is_file())
        calls = norm((run / "stub_calls.txt").read_text())
        if tag == "new":                     # the one intended difference: the pull lands in the holding folder
            pull = "full_scoring_results/<RD>/pulled/rigA/\n"
            assert calls.count(pull) == 1, calls
            calls = calls.replace(pull, "full_scoring_results/<RD>/\n")
        got.append({"rows": json.dumps(rows(run)), "chunks": chunks,
                    # the lines as a sorted list: the two machines' threads print and finish in either order
                    "stdout": sorted(norm(p.stdout).splitlines()), "calls": calls,
                    "manifest": norm(json.dumps(man, sort_keys=True)),
                    "listing": [x for x in listing if x != "job_nodes.jsonl"]})
        if tag == "new":
            assert "job_nodes.jsonl" in listing and not (rd / "pulled").exists(), listing
            assert jobs_of(manifest(run), "rigA") == jobs_of(manifest(run), "rigA", "planned_node") != []
    for k in got[0]:
        assert got[0][k] == got[1][k], f"{k} differs from {BASE_REV}:\n{got[0][k]}\n---\n{got[1][k]}"


def check_dies_before_its_jobs(tmp):
    """(a) dead at its first job: its jobs fail and are retried on localhost by the coordinator. Nothing of
    the rig is merged; the run finishes with a WARNING; the failed attempts stay in the record (to-do :153)."""
    run, env = tree(tmp, deaths={"rigA": "before"})
    p = go(run, env)
    man = passed(run, p)
    w = warning(p, "rigA")
    assert "no_answer" in w and "0 job(s) were re-scored" in w, w
    assert "rescored" not in man and man["discarded"][0]["jobs"] == []
    for j in jobs_of(man, "rigA", "planned_node"):
        att = man["jobs"][j]["attempts"]
        assert [a["node"] for a in att] == ["rigA", "localhost"] and not att[0]["success"], att
    assert rows(run) == clean_rows(tmp)
    assert man["history_inputs"]["matched"] is True and man["history_inputs"]["copies_after_jobs"]["rigA"] == "no_answer"


def check_dies_during_its_jobs(tmp):
    """(b) dead after one of its two jobs: that job's file is only on the rig. Main at f7546c4 stops here
    (exit 3). Now the rig is discarded, the finished job is re-scored on localhost, the run passes."""
    run, env = tree(tmp, deaths={"rigA": "during:1"})
    p = go(run, env)
    man = passed(run, p)
    planned = jobs_of(man, "rigA", "planned_node")
    assert len(planned) == 2
    redone = man["rescored"][0]
    assert redone["nodes"] == ["rigA"] and redone["machine"] == "localhost" and len(redone["jobs"]) == 1
    assert redone["failed"] == [] and man["copies_after_rescore"] == {"localhost": "matched"}
    assert all(man["jobs"][j]["accepted_node"] == "localhost" for j in planned)
    assert "1 job(s) were re-scored" in warning(p, "rigA")
    assert rows(run) == clean_rows(tmp)


def check_dies_after_its_jobs(tmp):
    """(c) dead after all its jobs, before the pull: all its jobs are re-scored on localhost."""
    run, env = tree(tmp, deaths={"rigA": "after"})
    p = go(run, env)
    man = passed(run, p)
    assert sorted(man["rescored"][0]["jobs"]) == jobs_of(man, "rigA", "planned_node")
    assert man["discarded"] == [{"node": "rigA", "reason": "no_answer", "jobs": man["rescored"][0]["jobs"],
                                 "files_set_aside": {}}], man["discarded"]
    assert rows(run) == clean_rows(tmp)
    log = [json.loads(x) for x in (run_dir(run) / "job_nodes.jsonl").read_text().splitlines()]
    assert {x["phase"] for x in log} == {"first", "rescore"} and all(x["event"] in ("plan", "end") for x in log)


def check_dies_after_the_pull(tmp):
    """(d) its files were pulled, then it is silent at the check: discarded anyway (not proven), its files are
    set aside with their sha256, and its jobs are re-scored."""
    run, env = tree(tmp)
    (run / "die_at_pull_rigA").write_text("")
    p = go(run, env)
    man = passed(run, p)
    d, = man["discarded"]
    assert d["reason"] == "no_answer" and len(d["files_set_aside"]) == 2, d
    aside = run_dir(run) / "discarded" / "rigA"
    assert {f.name: sha(f.read_bytes()) for f in aside.iterdir()} == d["files_set_aside"]
    assert rows(run) == clean_rows(tmp)


def check_two_rigs_dead(tmp):
    """Two rigs dead, at different moments: both discarded, all their jobs re-scored on localhost in one round."""
    run, env = tree(tmp, rigs=("rigA", "rigB"), deaths={"rigA": "after"})
    (run / "die_at_pull_rigB").write_text("")
    p = go(run, env)
    man = passed(run, p)
    assert len(man["rescored"]) == 1 and man["rescored"][0]["nodes"] == ["rigA", "rigB"]
    assert sorted(man["rescored"][0]["jobs"]) == sorted(jobs_of(man, "rigA", "planned_node")
                                                        + jobs_of(man, "rigB", "planned_node"))
    warning(p, "rigA")
    warning(p, "rigB")
    assert rows(run) == clean_rows(tmp)


def check_answers_but_cannot_be_proven(tmp):
    """The rig answers but its history copies are gone (copies_gone): discarded and re-scored, not a stop."""
    run, env = tree(tmp, deaths={"rigA": "copies_gone"})
    p = go(run, env)
    man = passed(run, p)
    assert man["discarded"][0]["reason"] == "copies_gone" and len(man["rescored"][0]["jobs"]) == 2
    assert rows(run) == clean_rows(tmp)


def check_cut_file_is_discarded(tmp):
    """The rig matches, but one of its files is cut off: the rig is discarded and all its jobs re-scored."""
    run, env = tree(tmp, deaths={"rigA": "cut:full_scoring_0002"})
    p = go(run, env)
    man = passed(run, p)
    d, = man["discarded"]
    assert d["reason"].startswith("files_missing_or_unreadable") and len(man["rescored"][0]["jobs"]) == 2, d
    assert rows(run) == clean_rows(tmp)


def check_other_draws_stop(tmp):
    """Answer 1: other draws seen on the rig (mismatch) stop the run, exit 3; nothing is re-scored."""
    run, env = tree(tmp, deaths={"rigA": "mismatch"})
    p = go(run, env)
    stopped(run, p, "are not the ones the jobs were sent to")
    assert "RESCORE DONE" not in (run / "stub_calls.txt").read_text() and "rescored" not in manifest(run)


def check_leftover_file_not_taken(tmp):
    """B135: the rig wrote a job's file (other scores), the check of it was lost, localhost scored the job again.
    At f7546c4 the pull copies the rig's file over localhost's and it is merged. Now it is not taken."""
    out = {}
    for tag in ("new", "base"):
        run, env = tree(Path(tmp) / tag, deaths={"rigA": "lostcheck:full_scoring_0000"}, base=(tag == "base"))
        p = go(run, env)
        assert p.returncode == 0, text(p)[-3000:]
        out[tag] = rows(run)
        if tag == "new":
            man = manifest(run)
            assert man["pulled_not_taken"][0]["node"] == "rigA" and \
                man["pulled_not_taken"][0]["file"] == "chunk_0000.json", man.get("pulled_not_taken")
            assert man["jobs"]["full_scoring_0000"]["accepted_node"] == "localhost"
    assert out["new"] == clean_rows(tmp)
    assert out["base"] != clean_rows(tmp) and any(r.get("score") == -1.0 for r in out["base"])


def check_time_limit_stops(tmp):
    """Answer 3: the jobs to re-score would not fit in what is left of WATCHER's Step 3 limit: the run stops
    (exit 3, named cause), nothing re-scored. The limit is read from WatcherConfig, set tiny in this tree."""
    wa = (REPO / "agents" / "watcher_agent.py").read_text()
    old = "    step_timeout_minutes: int = 120\n"
    assert wa.count(old) == 1
    run, env = tree(tmp, deaths={"rigA": "after"},
                    overrides={"agents/watcher_agent.py": wa.replace(old, "    step_timeout_minutes: float = 0.01\n")})
    p = go(run, env)
    stopped(run, p, "would not fit in WATCHER's Step 3 limit")
    man = manifest(run)
    assert "rescored" not in man and man["discarded"][0]["node"] == "rigA"
    assert all(a["phase"] != "rescore" for r in man["jobs"].values() for a in r["attempts"])


def check_limit_is_watchers(tmp):
    """The limit is WATCHER's own setting, not a copy: utils/step3_results.py limit-s prints it in seconds."""
    from agents.watcher_agent import WatcherConfig
    p = subprocess.run([sys.executable, "-B", "utils/step3_results.py", "limit-s"], cwd=REPO,
                       capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.strip() == str(WatcherConfig().get_step_timeout_minutes(3) * 60), p


def check_localhost_not_proven_stops(tmp):
    """Localhost is the checked machine: its copies gone after the jobs stop the run (exit 3), even with a rig
    dead too; nothing is re-scored."""
    run, env = tree(tmp, deaths={"rigA": "after", "localhost": "copies_gone"})
    p = go(run, env)
    stopped(run, p, "the history copies on localhost are gone or incomplete")
    assert "RESCORE DONE" not in (run / "stub_calls.txt").read_text()


def check_second_check_after_rescore(tmp):
    """Answer 4: after the re-score localhost's copies are read again; other draws there now stop the run."""
    run, env = tree(tmp, deaths={"rigA": "after", "localhost": "rewrite_on_rescore"})
    p = go(run, env)
    stopped(run, p, "run again after the re-score, did not match")
    man = manifest(run)
    assert man["copies_after_rescore"] == {"localhost": "mismatch"} and man["rescored"][0]["failed"] == []


# ----------------------------------------------------------------------------- s432a: owner 2026-12-19 12:55
def check_rig_ready_gone_is_discarded(tmp):
    """Point 1 (turned round from s420a's stop): a rig whose two history copies are right but whose ready mark
    is gone is discarded and its jobs re-scored, like copies_gone; the rows equal a clean run."""
    run, env = tree(tmp, deaths={"rigA": "ready_gone"})
    p = go(run, env)
    man = passed(run, p)
    d, = man["discarded"]
    assert d["node"] == "rigA" and d["reason"] == "ready_gone", d
    assert sorted(man["rescored"][0]["jobs"]) == jobs_of(man, "rigA", "planned_node") and len(d["jobs"]) == 2
    assert man["history_inputs"]["copies_after_jobs"]["rigA"] == "ready_gone"
    assert man["copies_after_rescore"] == {"localhost": "matched"} and "ready_gone" in warning(p, "rigA")
    assert rows(run) == clean_rows(tmp)
    return p


def check_localhost_ready_gone_stops(tmp):
    """Point 1: on localhost (the checked machine) ready_gone still stops (exit 3), even when a rig's ready_gone
    alone would be re-scored; nothing is re-scored."""
    run, env = tree(tmp, deaths={"rigA": "ready_gone", "localhost": "ready_gone"})
    p = go(run, env)
    stopped(run, p, "the ready mark of the history copies on localhost is gone after the jobs")
    assert "rigA" not in p.stdout.split("the ready mark of the history copies on ")[1].split(" is gone")[0]
    assert "RESCORE DONE" not in (run / "stub_calls.txt").read_text() and "rescored" not in manifest(run)
    return p


FOUR_RIGS = ("rigA", "rigB", "rigC", "rigD")      # 4 jobs, round robin: localhost is planned no job


def check_estimate_from_rig_times(tmp):
    """Point 3 (turned round from s420a's stop): localhost ran no job in this run, so the estimate uses the rigs'
    own measured times (the slowest successful rig job of this run, localhost's staggers); the run finishes and
    the manifest says which source the estimate used."""
    run, env = tree(tmp, rigs=FOUR_RIGS, deaths={"rigA": "after"})
    p = go(run, env)
    man = passed(run, p)
    first = [a for r in man["jobs"].values() for a in r["attempts"] if a["phase"] != "rescore"]
    assert first and all(a["node"] != "localhost" for a in first), first      # localhost had no measurement
    r, = man["rescored"]
    assert r["estimate_source"] == "rigs" and r["overran"] is False, r
    slow = max((a["runtime"], j) for j, x in man["jobs"].items() for a in x["attempts"]
               if a["success"] and a["phase"] == "first")
    assert r["estimate_slowest_job"]["job_id"] == slow[1] and r["estimate_slowest_job"]["node"] != "localhost", r
    assert r["estimate_seconds"] == round(slow[0] + 3.0, 1), r      # one job, one worker: + the 3 s stagger
    assert rows(run) == clean_rows(tmp)
    return p


def check_no_measurement_stops(tmp):
    """Point 3: no machine at all has a measured job (every runtime 0): the re-score is refused, exit 3, as
    s420a built it for localhost; nothing re-scored."""
    run, env = tree(tmp, rigs=FOUR_RIGS, deaths={"rigA": "after", "zero_runtime": True})
    p = go(run, env)
    stopped(run, p, "would not fit in WATCHER's Step 3 limit")
    assert "no machine scored a job with a measured time" in p.stdout, p.stdout[-3000:]
    man = manifest(run)
    assert "rescored" not in man and all(a["phase"] != "rescore" for r in man["jobs"].values() for a in r["attempts"])
    return p


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    st = Path(f"/proc/{pid}/stat")
    return not (st.exists() and st.read_text().split(") ")[1].startswith("Z"))


def check_rescore_overrun_stops(tmp):
    """Point 3, the owner's addition: the estimate fits, but the re-score is slow (its job half-writes its file
    and waits on a sleep 600 child). When the time left is used up the job's process group is stopped, nothing
    of the re-score is merged, no half-written file is left as a result, the run exits 3 through the EXIT trap
    with its own ERROR line, and the manifest says overran with the numbers."""
    run, env = tree(tmp, deaths={"rigA": "after", "localhost": "slow_rescore"})
    p = go(run, env)
    stopped(run, p, "overran WATCHER's Step 3 limit")
    line, = [x for x in p.stdout.splitlines() if x.startswith("ERROR: [B137]")]
    man = manifest(run)
    r, = man["rescored"]
    assert r["overran"] is True and r["estimate_seconds"] <= r["time_left_seconds"], r
    for k in ("estimate_seconds", "time_left_at_start_seconds", "ran_seconds"):
        assert f"{r[k]}s" in line, (k, line)
    assert "owner 2026-12-19 12:55" in line and "rigA" in line and "none of its 2 result(s) is merged" in line, line
    assert r["ran_seconds"] >= r["time_left_at_start_seconds"] - 1 and r["processes_left"] == [], r
    assert r["ran_seconds"] < r["time_left_at_start_seconds"] + 30, r                 # stopped, not waited out
    stub = (run / "stub_calls.txt").read_text()
    shell_left = re.search(r"TIME LEFT FROM SHELL (\S+)", stub).group(1)
    assert shell_left.lstrip("-").isdigit() and 0 < int(shell_left) <= 7200, shell_left
    # the processes the re-score started are gone (the shell and its sleep child)
    pids = [int(x) for x in (run / "slow_pids").read_text().split()]
    assert len(pids) >= 2 and not any(_alive(x) for x in pids), pids
    # nothing of it merged; the stopped job's half file is not at its result path
    rd = run_dir(run)
    for j in r["jobs"]:
        assert not (rd / man["jobs"][j]["output_file"]).exists(), j
        assert man["jobs"][j]["accepted_node"] is None
    aside = r["set_aside_after_stop"]
    assert aside and all(a["file"].endswith(".stopped") and Path(a["file"]).parent.name == "stopped_rescore"
                         for a in aside), aside
    assert all(Path(a["file"]).is_file() and sha(Path(a["file"]).read_bytes()) == a["sha256"] for a in aside)
    assert "rescore" in [a["phase"] for j in r["jobs"] for a in man["jobs"][j]["attempts"]]
    assert not (run / MERGED).exists() and "copies_after_rescore" not in man
    return p


CHECKS = {f.__name__: f for f in (
    check_no_dead_rig_as_base, check_dies_before_its_jobs, check_dies_during_its_jobs, check_dies_after_its_jobs,
    check_dies_after_the_pull, check_two_rigs_dead, check_answers_but_cannot_be_proven, check_cut_file_is_discarded,
    check_other_draws_stop, check_leftover_file_not_taken, check_time_limit_stops, check_limit_is_watchers,
    check_localhost_not_proven_stops, check_second_check_after_rescore,
    check_rig_ready_gone_is_discarded, check_localhost_ready_gone_stops, check_estimate_from_rig_times,
    check_no_measurement_stops, check_rescore_overrun_stops)}


@pytest.mark.parametrize("name", list(CHECKS))
def test_gate(name, tmp_path):
    CHECKS[name](tmp_path)


# ----------------------------------------------------------------------------------------- the coordinator alone
import scripts_coordinator as SC                               # noqa: E402


def coord_case(tmp, monkeypatch, n_jobs=4, rig_ok=True, nodes=("rigX", "localhost")):
    """The real ScriptsCoordinator.run() in a folder of its own; _execute_job writes the result file where the
    node would (localhost: its folder; rigX: remote/rigX), or fails for rigX when rig_ok is False."""
    tmp = Path(tmp)
    monkeypatch.chdir(tmp)
    monkeypatch.setattr(SC, "STAGGER_LOCALHOST", 0.0)
    monkeypatch.setattr(SC, "STAGGER_REMOTE", 0.0)
    monkeypatch.delenv(SC.VERIFIED_NODES_ENV, raising=False)
    (tmp / "distributed_worker.py").write_text("")
    cfg = {"nodes": [{"hostname": h, "username": "m", "gpu_count": 1, "gpu_type": "cpu",
                      "script_path": str(tmp) if h == "localhost" else "/nowhere", "python_env": "py"}
                     for h in nodes]}
    (tmp / "cfg.json").write_text(json.dumps(cfg))
    (tmp / "jobs.json").write_text(json.dumps([
        {"job_id": f"chunk_{i:04d}", "script": "w.py", "args": ["--output-file", f"o/chunk_{i:04d}.json"],
         "expected_output": f"o/chunk_{i:04d}.json", "timeout": 5} for i in range(n_jobs)]))
    calls = []

    def fake(self, node, job, gpu_id):
        calls.append((node.hostname, job.job_id))
        root = tmp if node.is_localhost else tmp / "remote" / node.hostname
        out = root / job.expected_output
        if node.is_localhost and getattr(self, "_fail_local", False):
            return SC.JobResult(job.job_id, False, node.hostname, gpu_id, 0.01, error="x",
                                failure_mode=SC.FailureMode.MISSING)
        if not node.is_localhost and not rig_ok:
            return SC.JobResult(job.job_id, False, node.hostname, gpu_id, 0.01, error="ssh",
                                failure_mode=SC.FailureMode.SSH_ERROR)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([{"seed": 1, "by": node.hostname}]))
        return SC.JobResult(job.job_id, True, node.hostname, gpu_id, 0.5, output_file=job.expected_output)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_execute_job", fake)

    def new():
        return SC.ScriptsCoordinator(config_file="cfg.json", jobs_file="jobs.json", local_tree="launch")
    c = new()
    c.run()
    mpath = c._manifest_dir() / "scripts_run_manifest.json"
    return c, new, mpath, calls


def test_record_keeps_failed_attempt(tmp_path, monkeypatch):
    """The job record keeps a retried failure with its machine (to-do "_retry_on_localhost" row); the old
    fields keep their meaning; the line file holds the plan and every end."""
    c, _, mpath, _ = coord_case(tmp_path, monkeypatch, rig_ok=False)
    man = json.loads(mpath.read_text())
    assert man["nodes"]["rigX"]["jobs"] == 2 and man["nodes"]["rigX"]["successful"] == 0
    assert man["jobs_failed"] == 0 and len(man["jobs"]) == 4
    for j in ("chunk_0000", "chunk_0002"):
        r = man["jobs"][j]
        assert r["planned_node"] == "rigX" and r["accepted_node"] == "localhost"
        assert [(a["node"], a["success"], a["phase"]) for a in r["attempts"]] == \
            [("rigX", False, "first"), ("localhost", True, "retry")], r
    assert man["jobs_file_sha256"] == sha((tmp_path / "jobs.json").read_bytes())
    assert man["config_file_sha256"] == sha((tmp_path / "cfg.json").read_bytes())
    log = [json.loads(x) for x in (mpath.parent / "job_nodes.jsonl").read_text().splitlines()]
    assert [x["event"] for x in log].count("plan") == 4 and [x["event"] for x in log].count("end") == 6
    assert not mpath.with_name(mpath.name + ".tmp").exists()


def test_step2_records_nothing_new(tmp_path, monkeypatch):
    """--preserve-paths (Step 2): no job record and no line file, as before."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "distributed_worker.py").write_text("")
    (tmp_path / "cfg.json").write_text(json.dumps({"nodes": [{"hostname": "localhost", "username": "m",
                                                              "gpu_count": 1, "script_path": str(tmp_path),
                                                              "python_env": "py"}]}))
    (tmp_path / "jobs.json").write_text(json.dumps([{"job_id": "t0", "script": "w.py", "args": [],
                                                      "expected_output": "trials/t0.json"}]))
    monkeypatch.setattr(SC, "STAGGER_LOCALHOST", 0.0)
    monkeypatch.delenv(SC.VERIFIED_NODES_ENV, raising=False)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_execute_job", lambda self, n, j, g: SC.JobResult(
        j.job_id, True, n.hostname, g, 0.1, output_file=j.expected_output))
    c = SC.ScriptsCoordinator(config_file="cfg.json", jobs_file="jobs.json", preserve_paths=True,
                              output_dir="trials")
    c.run()
    assert c.job_record == {} and not list(tmp_path.rglob("job_nodes.jsonl"))


def test_rescore_redoes_only_the_rigs_jobs(tmp_path, monkeypatch):
    c, new, mpath, calls = coord_case(tmp_path, monkeypatch)
    calls.clear()
    out = new().rescore(str(mpath), ["rigX"], 3600)
    assert out == {"rescored": 2, "successful": 2, "failed": 0}
    assert sorted(calls) == [("localhost", "chunk_0000"), ("localhost", "chunk_0002")]
    man = json.loads(mpath.read_text())
    assert man["rescored"][0]["jobs"] == ["chunk_0000", "chunk_0002"]
    assert man["jobs"]["chunk_0000"]["planned_node"] == "rigX"
    assert man["jobs"]["chunk_0000"]["accepted_node"] == "localhost"
    assert man["nodes"]["rigX"]["jobs"] == 2                  # the counts the guard adds up stay


def test_rescore_sets_an_old_file_aside(tmp_path, monkeypatch):
    """A file already at a re-scored job's path is moved aside first: a failed re-score never passes on it."""
    c, new, mpath, _ = coord_case(tmp_path, monkeypatch)
    old = mpath.parent / "chunk_0000.json"
    old.write_text('[{"seed": 99}]')
    k = new()
    k._fail_local = True
    out = k.rescore(str(mpath), ["rigX"], 3600)
    assert out["failed"] == 2 and not old.exists()
    man = json.loads(mpath.read_text())
    aside, = man["rescored"][0]["set_aside"]
    assert aside["job_id"] == "chunk_0000" and aside["sha256"] == sha(b'[{"seed": 99}]')
    assert man["jobs"]["chunk_0000"]["accepted_node"] is None


@pytest.mark.parametrize("how", ["no_record", "job_file", "config", "localhost", "other_manifest",
                                 "record_jobs", "no_localhost", "too_long", "no_measure"])
def test_rescore_refusals(tmp_path, monkeypatch, how):
    """Each refusal comes before any file is moved or job is run."""
    n = 1 if how == "no_measure" else 4                       # one job: the rig gets it, localhost none
    c, new, mpath, calls = coord_case(tmp_path, monkeypatch, n_jobs=n)
    calls.clear()
    man = json.loads(mpath.read_text())
    if how == "no_measure":   # [s432a; owner 2026-12-19 12:55, point 3] turned round: localhost having no job
        for r in man["jobs"].values():                        # is no longer a refusal; no machine with a
            for a in r["attempts"]:                           # measured time (runtime 0) is
                a["runtime"] = 0.0
        mpath.write_text(json.dumps(man))
    redo, left, path = ["rigX"], 3600.0, mpath
    if how == "no_record":
        man.pop("jobs")
        mpath.write_text(json.dumps(man))
    elif how == "job_file":
        (tmp_path / "jobs.json").write_text((tmp_path / "jobs.json").read_text() + " ")
    elif how == "config":
        (tmp_path / "cfg.json").write_text((tmp_path / "cfg.json").read_text() + " ")
    elif how == "localhost":
        redo = ["localhost"]
    elif how == "other_manifest":
        path = tmp_path / "copy.json"
        path.write_text(mpath.read_text())
    elif how == "record_jobs":
        man["jobs"].pop("chunk_0003")
        mpath.write_text(json.dumps(man))
    elif how == "no_localhost":                               # the config the record names, without localhost
        cfg = json.loads((tmp_path / "cfg.json").read_text())
        cfg["nodes"] = [n for n in cfg["nodes"] if n["hostname"] != "localhost"]
        cfg["nodes"][0]["script_path"] = str(tmp_path)        # so the manifest is still found as this run's
        (tmp_path / "cfg.json").write_text(json.dumps(cfg))
        man["config_file_sha256"] = sha((tmp_path / "cfg.json").read_bytes())
        mpath.write_text(json.dumps(man))
    elif how == "too_long":
        left = 0.1
    before = sorted((str(q), q.stat().st_mtime_ns) for q in tmp_path.rglob("*") if q.is_file())
    err = SC.RescoreTooLongError if how in ("too_long", "no_measure") else SC.RescoreError
    with pytest.raises(err) as e:
        new().rescore(str(path), redo, left)
    after = sorted((str(q), q.stat().st_mtime_ns) for q in tmp_path.rglob("*") if q.is_file())
    assert calls == [] and after == before, e.value
    why = {"no_record": "holds no per-job record", "job_file": "changed since the jobs were sent",
           "config": "is not the one the jobs were sent with", "localhost": "must name the discarded rigs",
           "other_manifest": "is not this run's manifest", "record_jobs": "does not name this job file's jobs",
           "no_localhost": "localhost is not in", "too_long": "more than the 0 s this run has left",
           "no_measure": "no machine scored a job with a measured time"}[how]
    assert why in str(e.value), e.value                     # its own refusal, not another one


@pytest.mark.parametrize("case", ["localhost", "rigs"])
def test_rescore_estimate_source(tmp_path, monkeypatch, case):
    """[s432a; owner 2026-12-19 12:55, point 3] localhost's own slowest job when it scored one in this run; else
    the slowest job any rig scored in this run; the manifest says which."""
    n = 4 if case == "localhost" else 1
    c, new, mpath, calls = coord_case(tmp_path, monkeypatch, n_jobs=n)
    man = json.loads(mpath.read_text())
    if case == "localhost":                       # localhost's jobs slower than the rig's: its own are taken
        for r in man["jobs"].values():
            for a in r["attempts"]:
                a["runtime"] = 7.0 if a["node"] == "localhost" else 11.0
        mpath.write_text(json.dumps(man))
    out = new().rescore(str(mpath), ["rigX"], 3600)
    assert out["failed"] == 0 and "overran" not in out
    r, = json.loads(mpath.read_text())["rescored"]
    assert r["estimate_source"] == case and r["overran"] is False, r
    want = {"localhost": ("localhost", 7.0, 2 * 7.0), "rigs": ("rigX", 0.5, 0.5)}[case]
    assert (r["estimate_slowest_job"]["node"], r["estimate_slowest_job"]["seconds"], r["estimate_seconds"]) == want, r


def overrun_case(tmp_path, monkeypatch):
    """The real rescore() of rigX's three jobs (chunk_0000, 0002, 0004) on one localhost worker: the first ends
    well at once; the second is slow, through _run_local: `bash -c` (its own process group) starts a
    `sleep 30` child, half-writes the result file and sleeps 20 s itself (so the child outlives it); the third
    must never start. The estimate is 3 x 0.5 s; the time left is 2 s."""
    c, new, mpath, calls = coord_case(tmp_path, monkeypatch, n_jobs=6)
    calls.clear()
    pids = tmp_path / "pids"

    def slow(self, node, job, gpu_id):
        calls.append((node.hostname, job.job_id))
        out = tmp_path / job.expected_output
        out.parent.mkdir(parents=True, exist_ok=True)
        if job.job_id == "chunk_0000":
            out.write_text('[{"seed": 1}]')
            return SC.JobResult(job.job_id, True, node.hostname, gpu_id, 0.1, output_file=job.expected_output)
        self._run_local(f"sleep 30 & echo $! >> {pids}; echo $$ >> {pids}; printf '[1, 2' > {out}; sleep 20",
                        timeout=60, cwd=str(tmp_path))
        return SC.JobResult(job.job_id, False, node.hostname, gpu_id, 0.5, error="slow",
                            failure_mode=SC.FailureMode.TIMEOUT)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_execute_job", slow)
    monkeypatch.setattr(SC, "RESCORE_KILL_GRACE_S", 1.0)
    return new(), mpath, calls, pids


def test_rescore_overrun_stops(tmp_path, monkeypatch):
    """[s432a; owner 2026-12-19 12:55, point 3] the limit is a stop while the re-score runs: at the time left
    its job's process group is stopped (the shell and its sleep child), no further job starts, every
    re-scored job's file (a half-written one too) leaves its result path, no job is accepted, and the
    manifest says overran with the estimate, the time left at its start and the time it ran."""
    k, mpath, calls, pids = overrun_case(tmp_path, monkeypatch)
    t0 = SC.time.monotonic()
    out = k.rescore(str(mpath), ["rigX"], 3.0, margin_s=1.0)     # [s444a] the stop at 3 s less 1 s margin
    took = SC.time.monotonic() - t0
    alive = [x for x in map(int, pids.read_text().split()) if _alive(x)]
    assert alive == [], f"alive after the stop: {alive}"                     # the shell and its sleep child
    assert out["overran"] is True and out["processes_left"] == [], out
    assert took < 10, f"took {took:.1f} s: not stopped at the time left"
    assert calls == [("localhost", "chunk_0000"), ("localhost", "chunk_0002")], f"started: {calls}"
    man = json.loads(mpath.read_text())
    r, = man["rescored"]
    jobs = ["chunk_0000", "chunk_0002", "chunk_0004"]
    assert r["overran"] is True and r["jobs"] == jobs and r["failed"] == jobs, r
    assert 1.5 <= r["ran_seconds"] < 10 and r["time_left_at_start_seconds"] <= 3.0, r
    assert r["margin_seconds"] == 1.0 and r["stop_after_seconds"] <= 2.0, r
    assert r["estimate_seconds"] == 3 * 0.5 and r["estimate_source"] == "localhost", r
    for j in jobs:      # chunk_0000 ended well inside the time, and is still not taken
        assert man["jobs"][j]["accepted_node"] is None, f"accepted_node of {j}: {man['jobs'][j]['accepted_node']}"
    for j in jobs:
        assert not (mpath.parent / f"{j}.json").exists(), f"a re-scored file left at its result path: {j}"
    aside = {a["job_id"]: a for a in r["set_aside_after_stop"]}
    assert sorted(aside) == ["chunk_0000", "chunk_0002"], aside
    half = aside["chunk_0002"]
    assert half["file"].endswith("stopped_rescore/chunk_0002.json.stopped"), half
    assert Path(half["file"]).read_bytes() == b"[1, 2" and half["sha256"] == sha(b"[1, 2")
    att = man["jobs"]["chunk_0004"]["attempts"][-1]
    assert att["phase"] == "rescore" and "not started" in att["error"], att


def test_main_returns_5_when_overran(tmp_path, monkeypatch, capsys):
    k, mpath, _, _ = overrun_case(tmp_path, monkeypatch)
    monkeypatch.setenv("TFM_RIG_PROFILE", "config")
    monkeypatch.setattr(sys, "argv", ["scripts_coordinator.py", "--jobs-file", "jobs.json", "--config", "cfg.json",
                                      "--local-tree", "launch", "--continue-manifest", str(mpath),
                                      "--redo-nodes", "rigX", "--time-left-s", "2", "--rescore-margin-s", "0"])
    assert SC.main() == 5
    out = capsys.readouterr().out
    # [s444a; owner 2026-12-19 19:28, point 6] one ERROR line per stop: the shell's; the coordinator's is not one
    assert "[B137] the re-score overran the time this run had left" in out and "ERROR" not in out, out


def test_run_local_starts_nothing_after_stop(tmp_path, monkeypatch):
    """After the stop no process starts (the stop can come between a job's start check and its process)."""
    c, new, mpath, _ = coord_case(tmp_path, monkeypatch)
    k = new()
    k._rescore_stop = SC.threading.Event()
    k._rescore_stop.set()
    r = k._run_local(f"touch {tmp_path / 'started'}", timeout=5, cwd=str(tmp_path))
    assert r.returncode == -9 and not (tmp_path / "started").exists() and k._procs_started == []


def test_run_local_own_group(tmp_path, monkeypatch):
    """[s444a; owner 2026-12-19 19:28, point 1; turned round from s432a] in the re-score each job's process
    stays in Step 3's process group (the coordinator's), as a first-pass job does, so WATCHER's kill of
    Step 3's group reaches it."""
    c, new, mpath, _ = coord_case(tmp_path, monkeypatch)
    k = new()
    k._rescore_stop = SC.threading.Event()
    r = k._run_local(f"echo $$ > {tmp_path / 'pid'}; ps -o pgid= -p $$ > {tmp_path / 'pgid'}", timeout=5,
                     cwd=str(tmp_path))
    pid, pgid = int((tmp_path / "pid").read_text()), int((tmp_path / "pgid").read_text())
    assert r.returncode == 0 and k._procs_started == [pid]
    assert pgid == os.getpgrp(), f"pid {pid} in group {pgid}, not Step 3's group {os.getpgrp()}"


def test_execute_job_stopped_is_not_a_result(tmp_path, monkeypatch):
    """The real _execute_job: a localhost job that wrote a whole file and was then stopped by the re-score's
    stop is a failed attempt, not a result (its file would otherwise pass the coordinator's own check)."""
    real = SC.ScriptsCoordinator._execute_job
    c, new, mpath, _ = coord_case(tmp_path, monkeypatch)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_execute_job", real)
    monkeypatch.setattr(SC, "RESCORE_KILL_GRACE_S", 1.0)
    k = new()
    k.load_config()
    k.load_jobs()
    loc = next(n for n in k.nodes if n.is_localhost)
    job = k.jobs[0]
    out = tmp_path / job.expected_output
    out.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(SC.ScriptsCoordinator, "_build_command",
                        lambda self, n, j, g: f"echo '[1]' > {out}; sleep 20")
    k._rescore_stop = SC.threading.Event()
    timer = SC.threading.Timer(1.0, k._stop_rescore_jobs)
    timer.start()
    res = k._execute_job(loc, job, 0)
    timer.cancel()
    assert res.success is False, f"res.success is {res.success}: a stopped job passed as a result"
    assert "stopped: the re-score overran" in (res.error or ""), res
    assert out.read_text().strip() == "[1]"        # the whole file was there: only the guard refused it


def test_main_returns_4_when_too_long(tmp_path, monkeypatch, capsys):
    c, _, mpath, _ = coord_case(tmp_path, monkeypatch)
    monkeypatch.setenv("TFM_RIG_PROFILE", "config")
    monkeypatch.setattr(sys, "argv", ["scripts_coordinator.py", "--jobs-file", "jobs.json", "--config", "cfg.json", "--local-tree", "launch",
                                      "--continue-manifest", str(mpath), "--redo-nodes", "rigX",
                                      "--time-left-s", "0"])
    out = capsys.readouterr().out if SC.main() == 4 else "rc not 4"
    # [s444a; owner 2026-12-19 19:28, point 6] the shell prints the stop's one ERROR line
    assert "[B137] re-score refused: " in out and "ERROR" not in out, out


# ----------------------------------------------------------------------------------------- the helper alone
import utils.step3_results as S3R                              # noqa: E402


def helper_case(tmp, rec, files=None):
    rd = Path(tmp) / "rd"
    rd.mkdir()
    man = {"jobs_expected": len(rec or {})}
    if rec is not None:
        man["jobs"] = rec
    (rd / "scripts_run_manifest.json").write_text(json.dumps(man))
    for rel, b in (files or {}).items():
        f = rd / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b)
    return rd


def rec_of(**acc):
    return {j: {"output_file": f"{j}.json", "planned_node": n, "accepted_node": n, "attempts": []}
            for j, n in acc.items()}


@pytest.mark.parametrize("how", ["no_record", "state_mismatch", "not_read", "no_jobs_but_results", "clash",
                                 "no_machine", "same_name", "count", "localhost_missing"])
def test_decide_stops(tmp_path, capsys, how):
    rec = rec_of(c0="rigA", c1="localhost")
    files = {"c1.json": b"[1]", "pulled/rigA/c0.json": b"[1]"}
    states = "rigA=matched localhost=matched"
    if how == "no_record":
        rec = None
    elif how == "state_mismatch":
        states = "rigA=mismatch localhost=matched"
    elif how == "not_read":
        states = "localhost=matched"
    elif how == "no_jobs_but_results":
        states = "rigA=no_jobs localhost=matched"
    elif how == "clash":
        files["c0.json"] = b"[2]"
    elif how == "no_machine":
        rec["c0"]["accepted_node"] = None
    elif how == "same_name":
        rec["c1"]["output_file"] = "c0.json"
    elif how == "localhost_missing":
        del files["c1.json"]
    rd = helper_case(tmp_path, rec, files)
    if how == "count":                                         # the record names fewer jobs than the run has
        m = json.loads((rd / "scripts_run_manifest.json").read_text())
        m["jobs_expected"] = 3
        (rd / "scripts_run_manifest.json").write_text(json.dumps(m))
    argv = ["decide", "--manifest", str(rd / "scripts_run_manifest.json"), "--run-dir", str(rd),
            "--pulled-nodes", "rigA", "--states", states]
    assert S3R.main(argv) == 3
    out = capsys.readouterr().out
    assert out.startswith("ERROR: [B137] Step 3 FAILED, nothing merged: ") and " What to do: " in out, out
    assert (rd / "pulled" / "rigA" / "c0.json").exists() and "REDO" not in out
    why = {"no_record": "no job record", "state_mismatch": "which is never discarded",
           "not_read": "was not read by the after-jobs check", "no_jobs_but_results": "(no_jobs)",
           "clash": "has the name of a file already", "no_machine": "have no machine whose result was accepted",
           "same_name": "the same result file", "count": "the job record names 2 jobs, the run has 3",
           "localhost_missing": "localhost's result for job c1"}[how]
    assert why in out.split(" What to do: ")[0], out          # its own stop, not the catch-all


def test_decide_accepts_by_name_only(tmp_path, capsys):
    """Only the files the record gives a rig are taken; another file it holds stays aside and is recorded."""
    rec = rec_of(c0="rigA", c1="localhost")
    rd = helper_case(tmp_path, rec, {"c1.json": b"[1]", "pulled/rigA/c0.json": b"[0]",
                                     "pulled/rigA/c1.json": b"[9]"})
    assert S3R.main(["decide", "--manifest", str(rd / "scripts_run_manifest.json"), "--run-dir", str(rd),
                     "--pulled-nodes", "rigA", "--states", "rigA=matched localhost=matched"]) == 0
    assert "REDO -" in capsys.readouterr().out
    assert (rd / "c0.json").read_bytes() == b"[0]" and (rd / "c1.json").read_bytes() == b"[1]"
    man = json.loads((rd / "scripts_run_manifest.json").read_text())
    assert man["pulled_not_taken"] == [{"node": "rigA", "file": "c1.json", "sha256": sha(b"[9]")}]
    assert man["jobs"]["c0"]["accepted_sha256"] == sha(b"[0]") and "discarded" not in man


def test_decide_on_mode_files_only(tmp_path, capsys):
    """--step2-apply on (no after-jobs check): a rig whose files did not arrive is discarded (answer 2)."""
    rec = rec_of(c0="rigA", c1="localhost", c2="rigB")
    rd = helper_case(tmp_path, rec, {"c1.json": b"[1]", "pulled/rigB/c2.json": b"[2]"})
    assert S3R.main(["decide", "--manifest", str(rd / "scripts_run_manifest.json"), "--run-dir", str(rd),
                     "--pulled-nodes", "rigA rigB"]) == 0
    assert "REDO rigA" in capsys.readouterr().out
    man = json.loads((rd / "scripts_run_manifest.json").read_text())
    assert [d["node"] for d in man["discarded"]] == ["rigA"] and (rd / "c2.json").exists()


# ----------------------------------------------------------------------------------------- mutants
MUTANTS = [
    ("retry_attempt_kept", "scripts_coordinator.py",
     "                self._note_attempt(job, result, 'retry')\n", "", "test:record"),
    ("time_limit", "scripts_coordinator.py", "            if estimate > budget:", "            if False:",
     "check_time_limit_stops"),
    ("set_aside", "scripts_coordinator.py",     # [s444a] the move is now _move_recorded's
     '                set_aside.append(self._move_recorded(job.job_id, p, dst, "set_aside_before_rescore"))\n', "",
     "test:aside"),
    ("pull_by_name", "utils/step3_results.py",          # every pulled file of an accepted rig is taken (B135)
     "    for rig, want in accepted.items():\n        for jid, name in want:\n            os.replace(",
     "    for rig, want in accepted.items():\n"
     "        [os.replace(q, run_dir / q.name) for q in (run_dir / 'pulled' / rig).iterdir()\n"
     "         if q.name not in {n for _, n in want}]\n"
     "        for jid, name in want:\n            os.replace(", "check_leftover_file_not_taken"),
    ("discard_states", "utils/step3_results.py", 'DISCARD_STATES = ("no_answer", "copies_gone", "ready_gone")',
     "DISCARD_STATES = ()", "check_dies_after_its_jobs"),
    ("file_parses", "utils/step3_results.py", "                why = _parses(f)", "                why = None",
     "check_cut_file_is_discarded"),
    ("holding_folder", SCRIPT, '        "$LATEST_RUN/pulled/$NODE/" 2>/dev/null', '        "$LATEST_RUN/" 2>/dev/null',
     "check_leftover_file_not_taken"),
    ("localhost_stays", SCRIPT, '[[ "$NODE" != "localhost" && " no_answer copies_gone ready_gone " == *" $R3_VALUE "* ]]',
     '[[ " no_answer copies_gone ready_gone " == *" $R3_VALUE "* ]]', "check_localhost_not_proven_stops"),
    ("second_check", SCRIPT, '    if [[ -n "$B137_WHAT" || $B137_RC -ne 0 ]]; then', "    if false; then",
     "check_second_check_after_rescore"),
    ("rescore_rc", SCRIPT, "    elif [[ $B137_RC -eq 4 ]]; then", "    elif false; then", "check_time_limit_stops"),
    # the re-score's refusals, each against its own case of test_rescore_refusals
    ("refuse_no_record", "scripts_coordinator.py",
     '        if not isinstance(rec, dict) or not rec or not man.get("run_id"):', "        if False:",
     "refuse:no_record"),
    ("refuse_localhost", "scripts_coordinator.py",
     "        if not redo or any(h in ('localhost', '127.0.0.1') for h in redo):", "        if not redo:",
     "refuse:localhost"),
    ("refuse_config", "scripts_coordinator.py",
     '        if _sha256_file(self.config_file) != man.get("config_file_sha256"):', "        if False:",
     "refuse:config"),
    ("refuse_job_file", "scripts_coordinator.py",
     '        if self.jobs_file_sha256 != man.get("jobs_file_sha256"):', "        if False:", "refuse:job_file"),
    ("refuse_other_manifest", "scripts_coordinator.py",
     "        if not mine.is_file() or mine.resolve() != mpath.resolve():", "        if False:",
     "refuse:other_manifest"),
    ("refuse_record_jobs", "scripts_coordinator.py",
     "        if set(rec) != {j.job_id for j in self.jobs}:", "        if False:", "refuse:record_jobs"),
    ("refuse_no_localhost", "scripts_coordinator.py", "        if loc is None:", "        if False:",
     "refuse:no_localhost"),
    ("refuse_no_measure", "scripts_coordinator.py", "            if source is None:", "            if False:",
     "refuse:no_measure"),
    # the helper's stops, each against its own case of test_decide_stops
    ("decide_no_record", "utils/step3_results.py", "    if not isinstance(rec, dict) or not rec:",
     "    if False:", "decide:no_record"),
    ("decide_count", "utils/step3_results.py",
     '    if man.get("jobs_expected") is not None and len(rec) != int(man["jobs_expected"]):', "    if False:",
     "decide:count"),
    ("decide_no_machine", "utils/step3_results.py", "    if none:", "    if False:", "decide:no_machine"),
    ("decide_same_name", "utils/step3_results.py",
     '    if len(set(names)) != len(names) or any(Path(n).name != n or n in ("", ".", "..") for n in names):',
     "    if False:", "decide:same_name"),
    ("decide_not_read", "utils/step3_results.py",
     '        if states is not None and want and state in (None, "no_jobs"):', "        if False:",
     "decide:no_jobs_but_results"),
    ("decide_other_state", "utils/step3_results.py",
     "        if state is not None and state not in ACCEPT_STATES:", "        if False:", "decide:state_mismatch"),
    ("decide_clash", "utils/step3_results.py", "    if clash:", "    if False:", "decide:clash"),
    ("decide_localhost_missing", "utils/step3_results.py",
     "            if not f.is_file():\n                raise Stop(f\"localhost's",
     "            if False:\n                raise Stop(f\"localhost's", "decide:localhost_missing"),
]

# [s432a; owner 2026-12-19 12:55] one mutant per new guard, each killed by its own reason text
E2E_MUTANT_RUNS = {
    "rig_ready_gone": dict(deaths={"rigA": "ready_gone"}),
    "localhost_ready_gone": dict(deaths={"rigA": "ready_gone", "localhost": "ready_gone"}),
    "rig_times": dict(rigs=FOUR_RIGS, deaths={"rigA": "after"}),
    "overrun": dict(deaths={"rigA": "after", "localhost": "slow_rescore"}),
}
S432_UNIT = {
    "estimate_rigs": lambda tmp, mp: test_rescore_estimate_source(tmp, mp, "rigs"),
    "estimate_localhost": lambda tmp, mp: test_rescore_estimate_source(tmp, mp, "localhost"),
    "no_measure": lambda tmp, mp: test_rescore_refusals(tmp, mp, "no_measure"),
    "overrun": test_rescore_overrun_stops,
    "main5": lambda tmp, mp: test_main_returns_5_when_overran(tmp, mp, _Capsys()),
    "no_start": test_run_local_starts_nothing_after_stop,
    "own_group": lambda tmp, mp: test_run_local_own_group(tmp, mp),
    "exec_stopped": test_execute_job_stopped_is_not_a_result,
}


class _Capsys:
    """main() prints; the reason text of test_main_returns_5_when_overran is its return code"""
    def readouterr(self):
        return type("o", (), {"out": "[B137] the re-score overran the time this run had left"})()


MUTANTS += [
    # point 1
    ("s432_discard_ready_gone", "utils/step3_results.py",
     'DISCARD_STATES = ("no_answer", "copies_gone", "ready_gone")', 'DISCARD_STATES = ("no_answer", "copies_gone")',
     "e2e:rig_ready_gone|rigA ended the after-jobs check as ready_gone, which is never discarded"),
    ("s432_shell_rig_ready_gone", SCRIPT, '" no_answer copies_gone ready_gone " == *" $R3_VALUE "* ]] || R3_NODES',
     '" no_answer copies_gone " == *" $R3_VALUE "* ]] || R3_NODES',
     "e2e:rig_ready_gone|the ready mark of the history copies on rigA is gone after the jobs"),
    ("s432_shell_localhost_ready_gone", SCRIPT, '[[ "$NODE" != "localhost" && " no_answer copies_gone ready_gone "',
     '[[ " no_answer copies_gone ready_gone "',
     "e2e:localhost_ready_gone|localhost's history copies are copies_gone after the re-score"),
    # point 3: the estimate's source
    ("s432_source_rigs", "scripts_coordinator.py",
     'source = "localhost" if measured["localhost"] else ("rigs" if measured["rigs"] else None)',
     'source = "localhost" if measured["localhost"] else None', "s432:estimate_rigs|no machine scored a job"),
    ("s432_source_localhost_first", "scripts_coordinator.py",
     'source = "localhost" if measured["localhost"] else ("rigs" if measured["rigs"] else None)',
     'source = "rigs" if measured["rigs"] else ("localhost" if measured["localhost"] else None)',
     "s432:estimate_localhost|'rigs'"),
    ("s432_measured_positive", "scripts_coordinator.py",
     "if a.get(\"success\") and math.isfinite(secs) and secs > 0:", "if a.get(\"success\") and math.isfinite(secs):",
     "s432:no_measure|DID NOT RAISE"),
    ("s432_e2e_rig_times", "scripts_coordinator.py",
     'source = "localhost" if measured["localhost"] else ("rigs" if measured["rigs"] else None)',
     'source = "localhost" if measured["localhost"] else None', "e2e:rig_times|no machine scored a job with a measured time"),
    # point 3, the owner's addition: the stop while the re-score runs
    ("s432_timer", "scripts_coordinator.py", "                timer.start()\n", "                pass\n",   # [s562a, B137 r3 Q3a] the
     "s432:overrun|took"),        # job ending after the deadline now marks the overrun itself: red by "took", not "'overran'"
    ("s432_kill", "scripts_coordinator.py", "        if pids:\n            self._kill_trees(pids)\n",
     "", "s432:overrun|took"),
    ("s432_own_group", "scripts_coordinator.py", "text=True, cwd=cwd)",     # [s444a] turned round: point 1
     "text=True, cwd=cwd, start_new_session=True)", "s432:own_group|not Step 3's group"),
    ("s432_no_start_after_stop", "scripts_coordinator.py",
     "                if self._rescore_stop is not None and self._rescore_stop.is_set():\n                    result = JobResult(",
     "                if False:\n                    result = JobResult(", "s432:overrun|started: "),
    ("s432_run_local_refuses", "scripts_coordinator.py",
     "            if stop.is_set():\n                return subprocess.CompletedProcess(",
     "            if False:\n                return subprocess.CompletedProcess(", "s432:no_start|returncode"),
    ("s432_set_aside_after_stop", "scripts_coordinator.py",
     '                    moved.append(self._move_recorded(job.job_id, p, dst, "stopped_rescore"))   # not a result\n',
     "", "s432:overrun|a re-scored file left at its result path: chunk_0000"),
    ("s432_not_accepted", "scripts_coordinator.py", '                rec[job.job_id]["accepted_node"] = None\n', "",
     "s432:overrun|accepted_node of chunk_0000: localhost"),
    ("s432_exec_stopped", "scripts_coordinator.py",
     "                if self._rescore_stop is not None and self._rescore_stop.is_set():\n                    return JobResult(",
     "                if False:\n                    return JobResult(", "s432:exec_stopped|res.success is True"),
    ("s432_main_rc5", "scripts_coordinator.py", "                return RESCORE_OVERRAN_RC\n",
     "                return 0\n", "s432:main5|assert 0 == 5"),
    ("s432_shell_rc5", SCRIPT, "    if [[ $B137_RC -eq 5 ]]; then", "    if false; then",
     "e2e:overrun|did not finish (coordinator exit 5)"),
]


@pytest.mark.parametrize("name,rel,old,new,check", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutant(name, rel, old, new, check, tmp_path, monkeypatch, capsys):
    """Each guard, broken alone, turns its test red; test_gate and the tests above hold it green."""
    global SC, S3R
    if check.startswith(("refuse:", "decide:")):              # a unit case, run on a mutated module
        src = (REPO / rel).read_text()
        assert src.count(old) == 1, old
        mod = type(sys)(f"b137_mutant_{name}")
        mod.__file__ = str(REPO / rel)
        sys.modules[mod.__name__] = mod
        exec(compile(src.replace(old, new), str(REPO / rel), "exec"), mod.__dict__)
        kind, how = check.split(":")
        real = SC, S3R
        if kind == "refuse":
            SC = mod
        else:
            S3R = mod
        try:
            try:
                if kind == "refuse":
                    test_rescore_refusals(tmp_path, monkeypatch, how)
                else:
                    test_decide_stops(tmp_path, capsys, how)
            except (Exception, pytest.fail.Exception):
                return                                         # red: the mutant is killed
            raise AssertionError(f"mutant {name} survived {check}")
        finally:
            SC, S3R = real
    if check.startswith("s432:"):                             # [s432a] a unit case on a mutated coordinator
        src = (REPO / rel).read_text()
        assert src.count(old) == 1, old
        mod = type(sys)(f"b137_mutant_{name}")
        mod.__file__ = str(REPO / rel)
        sys.modules[mod.__name__] = mod
        exec(compile(src.replace(old, new), str(REPO / rel), "exec"), mod.__dict__)
        fn, words = check[5:].split("|", 1)
        real = SC
        SC = mod
        try:
            try:
                S432_UNIT[fn](tmp_path, monkeypatch)
            except (Exception, pytest.fail.Exception) as e:
                assert words in str(e), f"mutant {name} killed by another reason: {e}"
            else:
                raise AssertionError(f"mutant {name} survived {fn}")
        finally:
            SC = real
        return
    if check.startswith("test:"):
        src = (REPO / rel).read_text()
        assert src.count(old) == 1
        mod = type(sys)("scripts_coordinator_mutant")
        mod.__file__ = str(REPO / rel)
        sys.modules["scripts_coordinator_mutant"] = mod
        exec(compile(src.replace(old, new), str(REPO / rel), "exec"), mod.__dict__)
        real = SC
        SC = mod
        try:
            fn = {"test:record": test_record_keeps_failed_attempt,
                  "test:aside": test_rescore_sets_an_old_file_aside}[check]
            with pytest.raises(AssertionError):
                fn(tmp_path, monkeypatch)
        finally:
            SC = real
        return
    # [s432a] the text must be there first: inside pytest.raises a missing text was counted as a kill
    assert (REPO / rel).read_text().count(old) == 1, (name, old)
    MUTANT[rel] = (old, new)
    try:
        if check.startswith("e2e:"):                 # [s432a] killed by its own reason text in the run's output
            fn, words = check[4:].split("|", 1)
            run, env = tree(tmp_path, **E2E_MUTANT_RUNS[fn])
            p = go(run, env)
            assert p.returncode != 0 and words in text(p), f"mutant {name} survived: rc {p.returncode}\n{text(p)[-2000:]}"
            return
        with pytest.raises(Exception):               # an assertion, or the check's own KeyError on a missing record
            CHECKS[check](tmp_path)
    finally:
        MUTANT.clear()
