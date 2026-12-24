#!/usr/bin/env python3
"""
tests/test_step3_stale_chunk_repro.py -- independent reproducer for the Step 3 stale-chunk
fault (s82r, 2026-12-03). Written on HEAD e67ea98 without reading any fix; RED today is the
point, so the assertions here encode the fault being ABSENT.

ADOPTED by s83b (2026-12-03) on the fixed tree. The assertions still encode the fault being
ABSENT; with the landed fix they are GREEN except where noted in the case bodies: A1, A4 and
A5 were re-scoped to assert the END result (the fix drops the failed node and self-heals
instead of refusing the run, and guards at the worker and the merge, not in the coordinator);
each re-scope carries a one-line comment saying why. The pre-fix RED record is
docs/drafts/item7_v1/REPRO_STEP3_STALE_CHUNK_20261203.md.

Run from the worktree root, CPU only, no rig, no network, nothing set in the shell:
    python3 -B -u tests/test_step3_stale_chunk_repro.py [--keep] [--out DIR]
Options: --out DIR (default logs/test_step3_stale_chunk_repro/run, removed and recreated; must
be under <worktree>/logs/). Writes nothing outside --out. Never writes /dev/shm.

THE CLAIM UNDER TEST (docs/TODO_CONSOLIDATED.md section 0, "Step 3 with --step2-apply off can
score a stale chunk on a rig", and docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md
section 3): with --step2-apply off,
  1. a failed chunk copy to a remote node is hidden (run_step3_full_scoring.sh:444 sends the
     scp's errors to /dev/null and follows it with `|| true`; :447 prints success either way)
     and the node still gets jobs (only the ramdisk filter applies, :406-408);
  2. the worker scores whatever scoring_chunks/chunk_NNNN.json it finds, with no byte check
     (full_scoring_worker.py:640-648, :707-710);
  3. the coordinator checks the output's shape only (scripts_coordinator.py:1232-1272);
  4. the aggregator does not compare the row count or the seeds with the NPZ
     (run_step3_full_scoring.sh:668-680, :796-806).

CASES
  A  the stale chunk is scored and nothing fails: asserts the fault is ABSENT (RED pre-fix;
     GREEN on the fixed tree; A1/A4/A5 re-scoped to the end result, see the case body)
  B  the aggregate with foreign or missing seeds: asserts refusal (RED pre-fix, GREEN on the
     fixed tree); B0 is the control with correct rows
  C  a good run (copy works, worker scores this run's chunk): passes (GREEN pre- and post-fix)

HOW MUCH REAL CODE RUNS
  Real: run_step3_full_scoring.sh end to end (Phases 1-6) with its own scp/echo lines; the real
  generate_step3_scoring_jobs.py; the real full_scoring_worker.py main() in a CPU child
  (setup_gpu_environment is blanked so the real scorer runs on CPU, never on the GPU); the
  Phase 5 aggregation and Phase 6 validation heredocs cut verbatim out of the shell; the real
  ScriptsCoordinator.load_config / load_jobs / assign_jobs_to_nodes / _check_output.
  Stubbed, and why: ramdisk_preload.sh (the real one writes /dev/shm/prng, shared live state;
  this suite must not), ssh (no network), scp (transport; a knob makes the chunk push fail in
  Case A), and the coordinator's per-job executor (the real one ssh's distributed_worker.py,
  which would bind a GPU and read /dev/shm/prng/step3). The worker child replaces the job's
  hard-coded /dev/shm/prng/step3/ history paths with the run tree's copies before running --
  the rig's ramdisk histories verified in the preload, so this substitution does not change the
  fault: the fault is that the CHUNK copy failed and nothing noticed.
  Not exercised at all (needs a rig): the ssh/scp transport itself, a worker subprocess on a
  rig, GPU scoring, and the remote branch of _check_output (scripts_coordinator.py:1274-1298).

Synthetic seeds and histories only. No real draw file is read or written.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # this suite is CPU-only
os.environ["TFM_RIG_PROFILE"] = "config"          # [s42a] opt-out: the config's addresses
sys.dont_write_bytecode = True

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = "logs/test_step3_stale_chunk_repro/run"

N_SEEDS, CHUNK = 3, 3                     # one chunk: chunk_0000.json
SEEDS_NEW = [1001, 2002, 3003]            # this run's survivors (synthetic)
SEEDS_STALE = [99001, 99002, 99003]       # a previous run's rows left at the same name
SEEDS_FOREIGN = [77701, 77702, 77703]     # seeds from nowhere, for Case B
N_TRAIN, N_HOLD = 300, 60
RUN_NAME = "full_scoring_results_stubrun"
CONF_BASE = "/home/michael/distributed_prng_analysis"   # the generator's default remote base
SHM = "/dev/shm/prng/step3/"                            # hard-coded in the generator; remapped

SKIP_TOP = {".git", "docs", "data", "logs", "tests", "backups", "__pycache__",
            "diagnostics_outputs", "scoring_chunks", "full_scoring_results",
            "scoring_jobs.json", "optimal_scorer_config.json",
            "optimal_scorer_config.pin.json", "distributed_config.json",
            "train_history.json", "holdout_history.json", "survivors_input.json",
            "bidirectional_survivors_binary.npz", "bidirectional_survivors.json",
            "survivors_with_scores.json", "ramdisk_preload.sh", "scripts_coordinator.py"}

# Test stub for the real ramdisk_preload.sh (which writes /dev/shm/prng, shared live state).
# The preload's job for this suite is only its node list: every node of the run tree's config
# counts as verified, so the chunk copy (not the ramdisk) is what decides the case.
PRELOAD_STUB = (
    "# test stub (s82r): the real ramdisk_preload.sh writes /dev/shm/prng\n"
    "RAMDISK_DIR=\"$PWD/_ramdisk_stub/step3\"\n"
    "preload_ramdisk() { echo \"[TEST STUB] preload skipped: $*\"; return 0; }\n"
    "export _RAMDISK_DOWN_NODES=\"\" _RAMDISK_VERIFIED_NODES=\" $(python3 -c 'import json; "
    "print(\" \".join(n[\"hostname\"] for n in json.load(open(\"distributed_config.json\"))[\"nodes\"]))')\"\n"
    "ramdisk_verified_only() { echo \"$*\"; }\n"
    "ramdisk_dispatch_config() { cp \"$1\" \"$2\"; echo \"$2\"; }\n")

# Stub for scripts_coordinator.py in the run tree. It runs the REAL planning code
# (ScriptsCoordinator.load_config / load_jobs / assign_jobs_to_nodes) on the config the real
# shell handed over, then runs each assigned job with the REAL full_scoring_worker.py main()
# (the CPU child runner of this file), reading the chunk from the node's copy root -- the fake
# rig's tree -- exactly where a rig worker would read it. Failed jobs retry on localhost once,
# as ScriptsCoordinator._retry_on_localhost does. It writes a manifest like the real
# coordinator's. The real coordinator's run() is not used: it ssh's the rigs and would bind a
# GPU; the real planning + real worker + real checks are exercised through the seams above.
COORD_STUB = "\n".join([
    "import importlib.util, json, os, subprocess, sys",
    "from pathlib import Path",
    "a = sys.argv[1:]",
    "jobs_file = a[a.index('--jobs-file') + 1]",
    # [B137] the re-score call (--continue-manifest) names no --config: the real one reads it from the manifest
    "cfg_file = a[a.index('--config') + 1] if '--config' in a else 'distributed_config.json'",
    "run = Path.cwd()",
    "spec = importlib.util.spec_from_file_location('real_coord', os.environ['REAL_COORD'])",
    "rc = importlib.util.module_from_spec(spec)",
    "spec.loader.exec_module(rc)",
    "sc = rc.ScriptsCoordinator(config_file=cfg_file, jobs_file=jobs_file, preserve_paths=True)",
    "sc.load_config()",
    "sc.load_jobs()",
    "assign = sc.assign_jobs_to_nodes()",
    "RUN = " + repr(RUN_NAME),
    "local_rd = run / 'full_scoring_results' / RUN",
    "local_rd.mkdir(parents=True, exist_ok=True)",
    "SHM = " + repr(SHM),
    "STUB_ROOT = Path(os.environ['STUB_ROOT'])",
    "def root(host):",
    "    return run if host == 'localhost' else STUB_ROOT / host",
    "def go(host, job, tag):",
    "    args = [x.replace(SHM, str(run) + '/') for x in job.args]        # private stand-in",
    "    args = [x.replace(" + repr(CONF_BASE + "/") + ", str(root(host)) + '/') for x in args]",
    "    out_dir = root(host) / 'full_scoring_results' / RUN",
    "    out_dir.mkdir(parents=True, exist_ok=True)",
    "    out = out_dir / Path(job.expected_output).name",
    "    args[args.index('--output-file') + 1] = str(out)",
    "    if out.exists():",
    "        out.unlink()",
    "    sp = run / f'coord_{tag}.spec.json'",
    "    res = run / f'coord_{tag}.res.json'",
    "    sp.write_text(json.dumps({'tree': str(run), 'argv': args, 'result': str(res)}))",
    "    p = subprocess.run([sys.executable, '-B', os.environ['T4B_TEST'], '--_runner', str(sp)],",
    "                       capture_output=True, text=True)",
    "    (run / f'coord_{tag}.log').write_text(p.stdout[-20000:] + '\\n--- stderr\\n' + p.stderr[-20000:])",
    "    r = json.loads(res.read_text()) if res.is_file() else {'rc': p.returncode, 'error': 'no result'}",
    "    return {'job_id': job.job_id, 'node': host, 'rc': r.get('rc'), 'output': out.is_file(),",
    "            'output_file': str(out),",
    "            'seeds_file': args[args.index('--seeds-file') + 1]}",
    # [B137] --continue-manifest: re-score on localhost the jobs whose accepted machine is in --redo-nodes,
    # in the same folder, and add the attempts to the manifest's job record (the real coordinator's rescore())
    "if '--continue-manifest' in a:",
    "    mp = Path(a[a.index('--continue-manifest') + 1])",
    "    man = json.loads(mp.read_text())",
    "    redo = set(a[a.index('--redo-nodes') + 1].split())",
    "    done, bad = [], []",
    "    for j in sc.jobs:",
    "        rec = man['jobs'][j.job_id]",
    "        if rec['accepted_node'] not in redo:",
    "            continue",
    "        r = go('localhost', j, f'rescore_{j.job_id}')",
    "        ok = r['rc'] == 0 and r['output']",
    "        rec['attempts'].append({'phase': 'rescore', 'node': 'localhost', 'success': bool(ok), 'runtime': 1.0})",
    "        rec['accepted_node'] = 'localhost' if ok else None",
    "        (done if ok else bad).append(j.job_id)",
    "    man.setdefault('rescored', []).append({'nodes': sorted(redo), 'machine': 'localhost',",
    "                                           'jobs': done + bad, 'failed': bad})",
    "    mp.write_text(json.dumps(man, indent=2))",
    "    print('[stub coordinator] re-scored', len(done + bad), 'jobs', flush=True)",
    "    sys.exit(1 if bad else 0)",
    "log = {'argv': a, 'config_nodes': [n.hostname for n in sc.nodes],",
    "       'assign': {h: [j.job_id for j in js] for h, js in assign.items()}, 'runs': []}",
    "failed = []",
    "for h, js in assign.items():",
    "    for j in js:",
    "        r = go(h, j, f'{h}_{j.job_id}')",
    "        log['runs'].append(r)",
    "        if r['rc'] != 0 or not r['output']:",
    "            failed.append(j)",
    "for j in failed:",
    "    r = go('localhost', j, f'retry_{j.job_id}')",
    "    r['retry'] = True",
    "    log['runs'].append(r)",
    "n_ok = sum(1 for r in log['runs'] if r.get('rc') == 0 and r.get('output'))",
    "manifest = {'manifest_version': '1.0.0', 'script_job_spec_version': '1.0',",
    "            'run_id': RUN, 'jobs_expected': len(sc.jobs), 'jobs_completed': n_ok,",
    "            'jobs_failed': len(sc.jobs) - n_ok, 'output_dir': str(local_rd)}",
    # [B137] the job record: which job went to which machine, every attempt, the accepted machine
    "jrec = {j.job_id: {'output_file': Path(j.expected_output).name, 'planned_node': h, 'accepted_node': None,",
    "                   'attempts': []} for h, js in assign.items() for j in js}",
    "for r in log['runs']:",
    "    ok = r.get('rc') == 0 and bool(r.get('output'))",
    "    jrec[r['job_id']]['attempts'].append({'phase': 'retry' if r.get('retry') else 'first', 'node': r['node'],",
    "                                         'success': ok, 'runtime': 1.0})",
    "    jrec[r['job_id']]['accepted_node'] = r['node'] if ok else None",
    "manifest['jobs'] = jrec",
    "(local_rd / 'scripts_run_manifest.json').write_text(json.dumps(manifest, indent=2))",
    "Path('COORD_LOG.json').write_text(json.dumps(log, indent=1))",
    "Path('DISPATCHED').write_text(' '.join(sys.argv))",
    "print('[stub coordinator] ran', len(log['runs']), 'worker runs', flush=True)",
    ""])

# ssh: log and succeed (the shell's mkdir lines are `|| true` anyway). No network.
SSH_STUB = "\n".join([
    "#!/bin/bash",
    'echo "ssh $*" >> "$STUB_LOG"',
    "exit 0",
    ""])

# scp: pushes are "copied" under $STUB_ROOT/<host>/<path>; pulls copy
# $STUB_ROOT/<host>/<path>/*.json into the last argument. STUB_SCP_CHUNK_RC=1 makes a chunk
# push fail without copying anything -- the failed transfer of Case A.
SCP_STUB = "\n".join([
    "#!/bin/bash",
    'echo "scp $*" >> "$STUB_LOG"',
    'args=("$@"); n=${#args[@]}; dest="${args[$((n-1))]}"',
    'if [[ "$dest" == *:* ]]; then',
    '  host="${dest%%:*}"; path="${dest#*:}"; host="${host#*@}"',
    '  case "$path" in *scoring_chunks*)',
    '    if [[ "${STUB_SCP_CHUNK_RC:-0}" != "0" ]]; then',
    '      echo "scp: chunk push to $host failed (stub)" >&2; exit 1',
    '    fi;;',
    '  esac',
    '  rel="${path#/home/michael/distributed_prng_analysis/}"',
    '  mkdir -p "$STUB_ROOT/$host/$rel"',
    '  for s in "${args[@]:0:$((n-1))}"; do [[ "$s" == -* ]] && continue; cp "$s" "$STUB_ROOT/$host/$rel/"; done',
    "  exit 0",
    "fi",
    'src=""; for a in "${args[@]:0:$((n-1))}"; do [[ "$a" == -* ]] && continue; src="$a"; done',
    'host="${src%%:*}"; host="${host#*@}"; path="${src#*:}"',
    'mapped="$STUB_ROOT/$host/${path#/home/michael/distributed_prng_analysis/}"',
    'shopt -s nullglob; files=( $mapped )',
    'if [[ ${#files[@]} -eq 0 ]]; then echo "scp: no results from $host (stub)" >&2; exit 1; fi',
    'mkdir -p "$dest" && cp "${files[@]}" "$dest/" || exit 1',
    "exit 0",
    ""])

RESULTS = []


def gate(name, ok, detail=""):
    RESULTS.append({"case_gate": name, "ok": bool(ok), "detail": str(detail)[:600]})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {str(detail)[:300]}", flush=True)
    return ok


def env0(**kw):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    for k in ("TFM_RIG_SET_ID", "TFM_STEP23_VERIFIED_NODES", "WATCHER_MANAGED_RAMDISK",
              "_RAMDISK_DOWN_NODES", "_RAMDISK_VERIFIED_NODES"):
        e.pop(k, None)
    e.update(kw)
    return e


# ================================================================ child: run the real worker
def runner_main(spec_path):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    spec = json.loads(Path(spec_path).read_text())
    os.chdir(spec["tree"])
    sys.path.insert(0, spec["tree"])
    out = {"rc": None, "error": None}
    import torch
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        raise SystemExit("runner is CPU-only but torch sees CUDA")
    import full_scoring_worker as fsw
    out["loaded"] = os.path.abspath(fsw.__file__)
    # blank the one GPU-touching line; the REAL scorer (survivor_scorer) then runs on CPU
    fsw.setup_gpu_environment = lambda gpu_id: None
    sys.argv = ["full_scoring_worker.py"] + spec["argv"]
    try:
        fsw.main()
        out["rc"] = 0
    except SystemExit as e:                                       # noqa: BLE001
        out["rc"] = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except Exception as e:                                        # noqa: BLE001
        out["rc"] = 99
        out["error"] = f"{type(e).__name__}: {e}"
    Path(spec["result"]).write_text(json.dumps(out))


def run_worker(run, argv, name):
    spec = {"tree": str(run), "argv": argv, "result": str(run / f"w_{name}.json")}
    sp = run / f"w_{name}.spec.json"
    sp.write_text(json.dumps(spec))
    p = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--_runner", str(sp)],
                       capture_output=True, text=True, env=env0())
    (run / f"w_{name}.log").write_text(p.stdout[-20000:] + "\n--- stderr\n" + p.stderr[-20000:])
    res = json.loads(Path(spec["result"]).read_text()) if Path(spec["result"]).is_file() else \
        {"rc": p.returncode, "error": "runner wrote no result"}
    res["text"] = (p.stdout[-6000:] + p.stderr[-6000:])
    return res


# ================================================================ run trees and fixtures
def build_tree(dst, overrides=None):
    """dst = symlinks to REPO's top-level entries (minus SKIP_TOP) + overridden files."""
    dst.mkdir(parents=True, exist_ok=True)
    for e in sorted(REPO.iterdir()):
        if e.name in SKIP_TOP:
            continue
        os.symlink(e, dst / e.name)
    ov = {"ramdisk_preload.sh": PRELOAD_STUB, "scripts_coordinator.py": COORD_STUB}
    ov.update(overrides or {})
    for rel, text in ov.items():
        parts = Path(rel).parts
        cur = dst
        for part in parts[:-1]:
            nxt = cur / part
            if nxt.is_symlink():
                real = Path(os.readlink(nxt))
                nxt.unlink()
                nxt.mkdir()
                for e in sorted(real.iterdir()):
                    if e.name != "__pycache__":
                        os.symlink(e, nxt / e.name)
            cur = nxt
        f = cur / parts[-1]
        if f.is_symlink() or f.exists():
            f.unlink()
        f.write_text(text)
    return dst


def synth_rows(seeds):
    rng = random.Random(7)
    return [{"seed": s, "forward_count": rng.randint(8, 20), "reverse_count": rng.randint(8, 20),
             "match_rate": round(rng.uniform(0.5, 0.9), 4), "skip_min": 0,
             "skip_max": rng.randint(8, 16)} for s in seeds]


def scored_rows(seeds):
    """A scored-result file's shape: the rows the worker writes (46+ features)."""
    feats = {f"f{i}": round(random.Random(100 + i).uniform(0.0, 1.0), 4) for i in range(50)}
    return [{"seed": s, "score": 0.85, "features": dict(feats),
             "metadata": {"prng_type": "java_lcg", "mod": 1000, "worker_hostname": "stubrig"}}
            for s in seeds]


def place_inputs(run, stale_chunk_bytes=None):
    rng = random.Random(20261203)
    (run / "train_history.json").write_text(json.dumps([rng.randrange(1000) for _ in range(N_TRAIN)]))
    (run / "holdout_history.json").write_text(json.dumps([rng.randrange(1000) for _ in range(N_HOLD)]))
    (run / "survivors_input.json").write_text(json.dumps(synth_rows(SEEDS_NEW)))
    # node order: the rig first, so the single job goes to it (the real config lists localhost
    # first; which node gets job 0 is assignment order, not part of this fault)
    nodes = [
        {"hostname": "stubrig", "username": "michael", "gpu_count": 1, "gpu_type": "cpu",
         "script_path": str(run / "remote"), "python_env": sys.executable},
        {"hostname": "localhost", "username": "michael", "gpu_count": 1, "gpu_type": "cpu",
         "script_path": str(run), "python_env": sys.executable},
    ]
    (run / "distributed_config.json").write_text(json.dumps({"nodes": nodes}))
    if stale_chunk_bytes is not None:
        d = run / "remote" / "stubrig" / "scoring_chunks"   # the rig's tree under STUB_ROOT
        d.mkdir(parents=True)
        (d / "chunk_0000.json").write_bytes(stale_chunk_bytes)


def stub_bin(run, chunk_rc):
    sb = run / "stubbin"
    sb.mkdir(exist_ok=True)
    (sb / "ssh").write_text(SSH_STUB)
    (sb / "scp").write_text(SCP_STUB)
    for f in ("ssh", "scp"):
        os.chmod(sb / f, 0o755)
    return sb


def shell_env(run, chunk_rc):
    return env0(PATH=f"{stub_bin(run, chunk_rc)}:{os.environ.get('PATH', '')}",
                STUB_LOG=str(run / "stub_calls.txt"), STUB_ROOT=str(run / "remote"),
                STUB_SCP_CHUNK_RC=str(chunk_rc), REAL_COORD=str(REPO / "scripts_coordinator.py"),
                T4B_TEST=str(Path(__file__).resolve()))


def run_shell(run, chunk_rc):
    argv = ["bash", str(run / "run_step3_full_scoring.sh"), "--chunk-size", str(CHUNK),
            "--survivors", "survivors_input.json", "--train-history", "train_history.json",
            "--holdout-history", "holdout_history.json"]
    p = subprocess.run(argv, cwd=run, capture_output=True, text=True, timeout=900,
                       env=shell_env(run, chunk_rc))
    (run / "shell.log").write_text(f"argv {argv}\nrc {p.returncode}\n{p.stdout}\n--- stderr\n{p.stderr}")
    return p


def coord_log(run):
    f = run / "COORD_LOG.json"
    return json.loads(f.read_text()) if f.is_file() else None


def survivors_seeds(run):
    f = run / "survivors_with_scores.json"
    if not f.is_file():
        return None
    return [s["seed"] for s in json.loads(f.read_text())]


def worker_output_rows(run):
    """The worker's scored rows, read from wherever the fixed flow produced them: the rig's
    result path (the pre-fix path) or the run tree's own full_scoring_results dir (the fix
    drops the failed node, so the job runs on localhost and its output lands there)."""
    for base in (run / "remote" / "stubrig", run):
        f = base / "full_scoring_results" / RUN_NAME / "chunk_0000.json"
        if f.is_file():
            return json.loads(f.read_text())
    return None


# ================================================================ real coordinator pieces
def real_coord(run):
    spec = importlib.util.spec_from_file_location("real_coord", str(REPO / "scripts_coordinator.py"))
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    sc = rc.ScriptsCoordinator(config_file=str(run / "distributed_config.json"),
                               jobs_file=str(run / "scoring_jobs.json"), local_tree="config")
    sc.load_config()
    return sc


def check_output_real(run, path):
    """The real ScriptsCoordinator._check_output (localhost branch, scripts_coordinator.py
    :1232-1272) on an output file. Returns (success, error, failure_mode)."""
    sc = real_coord(run)
    node = next(n for n in sc.nodes if n.is_localhost)
    return sc._check_output(node, str(path))


# ================================================================ real aggregation heredocs
def heredoc(shell_text, name):
    return shell_text.split(f"<< '{name}'", 1)[1].split("\n", 1)[1].split(f"\n{name}\n", 1)[0] + "\n"


def aggregate_script(shell_text):
    a = shell_text.split("<< 'AGGREGATE_EOF'\n", 1)[1].split("\nAGGREGATE_EOF\n", 1)[0]
    return a + "\n"


def run_aggregate(run, results, tag):
    """Run the shell's real Phase 5 aggregation and Phase 6 validation heredocs over a fresh
    results dir holding `results` {filename: bytes}. Returns (agg, val, survivors bytes)."""
    rd = run / "full_scoring_results" / "full_scoring_results_aggb"
    if rd.exists():
        shutil.rmtree(rd)
    rd.mkdir(parents=True)
    for n, b in results.items():
        (rd / n).write_bytes(b)
    out = run / "survivors_with_scores.json"
    if out.exists():
        out.unlink()
    env = env0(TRAIN_HISTORY="train_history.json",
               LATEST_RUN=f"full_scoring_results/{rd.name}", STEP2_APPLY="off",
               # the real shell always hands the heredoc SURVIVORS_FILE (run_step3_full_scoring.sh:586);
               # the s81b off check reads it (adopted by s83b: without it the control B0 refused as
               # "cannot check" instead of proving good rows pass the comparison)
               SURVIVORS_FILE="survivors_input.json")
    shell = (run / "run_step3_full_scoring.sh").read_text()
    p = subprocess.run([sys.executable, "-B", "-"], input=aggregate_script(shell), cwd=run,
                       capture_output=True, text=True, env=env)
    q = subprocess.run([sys.executable, "-B", "-"], input=heredoc(shell, "VALIDATE_EOF"), cwd=run,
                       capture_output=True, text=True, env=env)
    (run / f"agg_{tag}.log").write_text(
        f"aggregate rc {p.returncode}\n{p.stdout}\n--- validation rc {q.returncode}\n{q.stdout}\n{q.stderr}")
    return p, q, (out.read_bytes() if out.is_file() else None)


# ================================================================ the cases
def case_a(C):
    print("\n=== Case A: a failed chunk copy, a stale chunk of the same name, scored, "
          "nothing fails. Assertions encode the fault being ABSENT (RED pre-fix, GREEN on "
          "the fixed tree).")
    r = build_tree(C.T / "tree_a")
    place_inputs(r, stale_chunk_bytes=json.dumps(synth_rows(SEEDS_STALE)).encode())
    p = run_shell(r, chunk_rc=1)
    log = coord_log(r)
    assigned = (log or {}).get("assign", {})
    rows = worker_output_rows(r)
    sv = survivors_seeds(r)

    # A1 re-scoped (s83b): the landed fix drops the failed node and the run completes on
    # localhost (self-heal) -- it does not refuse the whole run. The end result asserted: a
    # failed copy is never silent (the run refuses, or the named WARNING is printed and the
    # node is dropped; A2/A3 assert the drop halves).
    gate("A1.shell_refuses_or_drops_failed_node",
         p.returncode != 0 or "[s81b] chunk transfer to stubrig failed" in p.stdout,
         f"observed: shell rc {p.returncode}; "
         f"{'named WARNING printed' if '[s81b] chunk transfer to stubrig failed' in p.stdout else 'no named WARNING'}"
         f" -- a failed chunk copy changed nothing")
    gate("A2.no_success_line_for_failed_node",
         "Chunks distributed to stubrig" not in p.stdout,
         f"observed: {'no success line for the failed node' if 'Chunks distributed to stubrig' not in p.stdout else 'success line printed although its scp returned 1'}")
    gate("A3.failed_node_gets_no_jobs",
         not assigned.get("stubrig"),
         f"observed: real assign_jobs_to_nodes gave stubrig {assigned.get('stubrig')} -- the "
         f"node was dropped from dispatch and got no jobs")
    # A4 re-scoped (s83b): with the fix the failed node is dropped and the job runs on
    # localhost, so the worker's output lands in the run tree, not at the rig path
    # (worker_output_rows reads both). The assertion itself is unchanged: the worker scores
    # THIS run's seeds.
    gate("A4.worker_scores_this_runs_seeds",
         rows is not None and sorted(x["seed"] for x in rows) == sorted(SEEDS_NEW),
         f"observed: the real worker main() scored "
         f"{sorted(x['seed'] for x in rows) if rows else None} -- "
         f"{'this run' if rows is not None and sorted(x['seed'] for x in rows) == sorted(SEEDS_NEW) else 'the stale chunk'}s seeds")
    # A5 re-scoped (s83b, task decision (i)): the fix guards at the worker (byte check) and
    # the merge, not in the coordinator -- _check_output stays shape-only (its control is
    # C4.coordinator_accepts_correct_output). The END result asserted: no foreign-seed output
    # is produced at all (the failed node is dropped, or the worker refuses and self-heals on
    # localhost), so foreign rows never reach survivors_with_scores.json (A6 asserts the
    # survivors equal the input seed set).
    foreign_rows = rows is not None and sorted(x["seed"] for x in rows) != sorted(SEEDS_NEW)
    gate("A5.no_foreign_seed_output_reaches_aggregate",
         not foreign_rows,
         f"observed: worker output seeds {sorted(x['seed'] for x in rows) if rows else None} -- "
         f"{'FOREIGN (this is the fault)' if foreign_rows else 'this run'}")
    gate("A6.aggregate_equals_input_seed_set",
         sv is not None and sorted(sv) == sorted(SEEDS_NEW) and len(sv) == len(SEEDS_NEW),
         f"observed: survivors_with_scores.json holds {sorted(sv) if sv else sv} "
         f"({len(sv) if sv else 0} rows) -- "
         f"{'equal to the input seed set' if sv is not None and sorted(sv) == sorted(SEEDS_NEW) else 'the stale seeds passed aggregation and validation'}")
    return r


def case_b(C):
    print("\n=== Case B: an aggregate with foreign or missing seeds. "
          "Assertions encode refusal (RED pre-fix, GREEN on the fixed tree).")
    r = build_tree(C.T / "tree_b")
    place_inputs(r)
    shell = (r / "run_step3_full_scoring.sh").read_text()

    good = json.dumps(scored_rows(SEEDS_NEW)).encode()
    foreign = json.dumps(scored_rows(SEEDS_FOREIGN)).encode()
    missing = json.dumps(scored_rows(SEEDS_NEW)[:-1]).encode()   # one seed's row never produced

    p0, q0, sv0 = run_aggregate(r, {"chunk_0000.json": good}, "control")
    gate("B0.control_correct_rows_pass",
         p0.returncode == 0 and q0.returncode == 0 and sv0 is not None
         and sorted(x["seed"] for x in json.loads(sv0)) == sorted(SEEDS_NEW),
         f"observed: aggregate rc {p0.returncode}, validation rc {q0.returncode}, "
         f"seeds {sorted(x['seed'] for x in json.loads(sv0)) if sv0 else None}")

    p1, q1, sv1 = run_aggregate(r, {"chunk_0000.json": foreign}, "foreign")
    gate("B1.validation_refuses_foreign_seeds",
         q1.returncode != 0 and sv1 is None,
         f"observed: aggregate rc {p1.returncode} (refused: "
         f"{[l for l in p1.stdout.splitlines() if 'refused' in l][-1:] if p1.returncode != 0 else 'accepted'}), "
         f"validation rc {q1.returncode}, survivors written: {sv1 is not None}")
    p2, q2, sv2 = run_aggregate(r, {"chunk_0000.json": missing}, "missing")
    gate("B2.validation_refuses_missing_seeds",
         q2.returncode != 0 and sv2 is None,
         f"observed: aggregate rc {p2.returncode} (refused: "
         f"{[l for l in p2.stdout.splitlines() if 'refused' in l][-1:] if p2.returncode != 0 else 'accepted'}), "
         f"validation rc {q2.returncode}, survivors written: {sv2 is not None}")
    return r


def case_c(C):
    print("\n=== Case C: a good run -- the copy works, the worker scores this run's chunk. "
          "GREEN today and must stay green.")
    r = build_tree(C.T / "tree_c")
    place_inputs(r)
    p = run_shell(r, chunk_rc=0)
    rows = worker_output_rows(r)
    sv = survivors_seeds(r)

    gate("C1.shell_completes", p.returncode == 0,
         f"observed: shell rc {p.returncode}")
    gate("C2.worker_scores_this_runs_seeds",
         rows is not None and sorted(x["seed"] for x in rows) == sorted(SEEDS_NEW),
         f"observed: worker scored {sorted(x['seed'] for x in rows) if rows else None}")
    gate("C3.aggregate_equals_input_seed_set",
         sv is not None and sorted(sv) == sorted(SEEDS_NEW) and len(sv) == len(SEEDS_NEW),
         f"observed: survivors_with_scores.json holds {sv} ({len(sv) if sv else 0} rows)")
    if rows is not None:
        ok, err, mode = check_output_real(r, r / "remote" / "stubrig" / "full_scoring_results" / RUN_NAME / "chunk_0000.json")
        gate("C4.coordinator_accepts_correct_output",
             ok,
             f"observed: real _check_output success={ok}, error={err}, failure_mode={mode}")
    else:
        gate("C4.coordinator_accepts_correct_output", False, "observed: no worker output")
    return r


def shm_listing():
    p = subprocess.run(["ls", "-la", "/dev/shm/prng"], capture_output=True, text=True)
    return p.stdout if p.returncode == 0 else f"listing failed rc {p.returncode}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    out = (REPO / a.out).resolve()
    if not str(out).startswith(str((REPO / "logs").resolve())):
        raise SystemExit(f"--out must be under <worktree>/logs/, got {out}")
    if out.exists():
        shutil.rmtree(out)
    C = type("C", (), {})()
    C.T = out / "work"
    C.T.mkdir(parents=True)

    status0 = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                             capture_output=True, text=True).stdout
    shm0 = shm_listing()
    t0 = time.time()

    for fn in (case_a, case_b, case_c):
        try:
            fn(C)
        except Exception as e:                                    # noqa: BLE001
            gate(f"{fn.__name__}.raised", False, f"{type(e).__name__}: {e}")

    gate("Z.worktree_unchanged",
         subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                        capture_output=True, text=True).stdout == status0,
         "git status --porcelain equal before/after")
    gate("Z.dev_shm_prng_unchanged", shm0 == shm_listing(),
         "/dev/shm/prng listing before == after (this suite never writes it)")
    n_ok = sum(r["ok"] for r in RESULTS)   # [s83b] after the Z gates: counting earlier made
                                           # an all-green run exit 1 (n_ok == 13 of 15)
    (out / "results.json").write_text(json.dumps(
        {"results": RESULTS, "seconds": round(time.time() - t0)}, indent=1))
    print(f"SUMMARY {n_ok}/{len(RESULTS)} gates "
          f"in {round(time.time() - t0)} s (Case A and Case B assert the fault is ABSENT: "
          f"RED pre-fix, GREEN on the fixed tree; Case C must always be green)")
    if not a.keep:
        shutil.rmtree(C.T, ignore_errors=True)
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--_runner":
        runner_main(sys.argv[2])
        sys.exit(0)
    sys.exit(main())
