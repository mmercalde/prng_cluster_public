"""Behaviour tests for two recorded Step 2-3 plumbing faults (red-first; s36b).

B16 -- Step 3 main-tree coupling. Recorded: docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:93
       and :158 (row 4); docs/drafts/item7_v1/RUNBOOK_STEP0_6_TEST_RUN_20261201.md:421-427.
O-6 -- Steps 2-3 address the rigs at bare-metal addresses and are not consumers of the resolved
       rig profile. Recorded: docs/CHAPTER_9_AUDIT.md:162;
       docs/drafts/item7_v1/VERIFY_STEP0_6_UNVERIFIED_POINTS_20261201.md section B2.
Owner ruling: logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt (main tree).

What the tests require (behaviour, not implementation):
 (1) Step 3 started from a copy of the tree other than the localhost script_path in
     distributed_config.json reads its scoring chunks from, and writes its results into, that
     copy. A decoy chunk set and results folder at the configured script_path are never read
     or written.
 (2) Step 3 started from the configured tree behaves as today: chunks at
     <script_path>/scoring_chunks, results in <script_path>/full_scoring_results/<run>/, the
     aggregate written, exit 0.
 (3) With the proxmox rig profile resolved, every remote address used by the Step 2 and Step 3
     dispatch, push and pull paths is that profile's endpoint from rig_profiles_config.json
     and none is a bare-metal address; with the baremetal profile, the reverse. A job sent to
     a rig carries the ROCm environment under either profile.
 (4) distributed_config.json is never written.

How it is observed (no builder interface is assumed):
 * Every script runs inside `unshare -r -m -n` (user + mount + network namespace). Inside it:
   - the configured script_path (read from distributed_config.json, today the main tree) is
     bind-mounted over by a temporary directory, so nothing can reach the real main tree;
   - /dev/shm is a private tmpfs, so /dev/shm/prng is never touched;
   - there is no network: no packet can leave the box.
 * `ssh` and `scp` on PATH are fakes that log their argv and exit 0 without doing anything.
   A sitecustomize on PYTHONPATH logs every Python socket connect (paramiko pull path) and
   refuses it. Addresses are read from these logs.
 * The GPU workers (full_scoring_worker.py, scorer_trial_worker.py) are replaced in the
   temporary copies by CPU stubs that log what they read and where they write. Two Step 2
   input gates that need a real Step 1 generation (utils/step2_input_check.py,
   generate_scorer_jobs.py) are replaced by stubs in the copies; they are not the subject.
 * The rig profile is selected the documented way: `default_profile` in the copy's
   rig_profiles_config.json ("flip this one value ... and all six consumers move together",
   rig_profiles_config.json `_default_profile_note`). That is also what WATCHER falls back to
   (execution_set.py:583). The expected endpoints come from execution_set.resolve_execution_set.

CPU only. No GPU, no rig, no ssh, no write outside pytest's tmp_path. Never commits or pushes.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable

RUN_SEEDS = [11, 22, 33, 44]                 # what the run's survivors file holds
DECOY_SEEDS = [900001, 900002, 900003, 900004]  # what the decoy chunks at script_path hold
SENTINEL = ".step23_bind_sentinel"
RUN_TIMEOUT = 900

IPV4 = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])")


# --------------------------------------------------------------------------------------------
# Facts read from committed files (no hardcoding)
# --------------------------------------------------------------------------------------------
def _configured_localhost():
    cfg = json.loads((REPO / "distributed_config.json").read_text())
    for n in cfg["nodes"]:
        if n["hostname"] == "localhost":
            return n["script_path"], n["python_env"]
    raise AssertionError("distributed_config.json has no localhost node")


CONFIGURED_PATH, LOCAL_PYTHON = _configured_localhost()


def _resolved_remote_endpoints(profile: str) -> dict:
    """node_id -> endpoint for the remote nodes, from the production resolver."""
    import execution_set  # noqa: E402  (repo root is on sys.path under pytest rootdir)

    sig = inspect.signature(execution_set.resolve_execution_set)
    needed = {"backend", "invoked_by", "rig_profile", "config_path", "profile_map_path",
              "repo_root"}
    missing = needed - set(sig.parameters)
    assert not missing, f"resolve_execution_set signature changed, missing {missing}: {sig}"
    s = execution_set.resolve_execution_set(
        backend=execution_set.BACKEND_LEGACY,
        invoked_by="test_step23_runtree_endpoints_proof",
        rig_profile=profile,
        config_path=str(REPO / "distributed_config.json"),
        profile_map_path=str(REPO / "rig_profiles_config.json"),
        repo_root=str(REPO),
    )
    return {n.node_id: n.endpoint for n in s.nodes if not n.local}


# --------------------------------------------------------------------------------------------
# Stubs
# --------------------------------------------------------------------------------------------
FAKE_NET_TOOL = r'''#!{py}
import fcntl, json, os, sys
tool = os.path.basename(sys.argv[0])
log = os.environ.get("STEP23_NETLOG")
if log:
    with open(log, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps({{"tool": tool, "argv": sys.argv[1:]}}) + "\n")
# [s43r] the preload's content check (cd <ramdisk> && [ -f .ready ] && sha256sum -- ...) runs on
# this host's private /dev/shm, where the preload has just loaded localhost: a rig holding the copies
if tool == "ssh" and "sha256sum -- " in sys.argv[-1]:
    os.execvp("bash", ["bash", "-c", sys.argv[-1]])
sys.exit(0)
'''

SITECUSTOMIZE = r'''
import errno, fcntl, json, os, socket
_log = os.environ.get("STEP23_NETLOG")
_orig_connect = socket.socket.connect
_orig_connect_ex = socket.socket.connect_ex

def _record(sock, address):
    if sock.family not in (socket.AF_INET, socket.AF_INET6):
        return False
    host = str(address[0]) if isinstance(address, tuple) else str(address)
    if host.startswith("127.") or host in ("::1", "localhost"):
        return False
    if _log:
        with open(_log, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps({"tool": "socket", "argv": [host, str(address[1])]}) + "\n")
    return True

def _connect(self, address):
    if _record(self, address):
        raise ConnectionRefusedError(errno.ECONNREFUSED, "step23 test: network refused")
    return _orig_connect(self, address)

def _connect_ex(self, address):
    if _record(self, address):
        return errno.ECONNREFUSED
    return _orig_connect_ex(self, address)

socket.socket.connect = _connect
socket.socket.connect_ex = _connect_ex
'''

STUB_FULL_SCORING_WORKER = r'''#!/usr/bin/env python3
"""CPU stub of full_scoring_worker.py for test_step23_runtree_endpoints_proof (logs reads/writes)."""
import argparse, fcntl, json, os, sys
p = argparse.ArgumentParser()
p.add_argument("--seeds-file"); p.add_argument("--output-file")
a, _ = p.parse_known_args()
rec = {"worker": "full_scoring", "cwd": os.path.realpath(os.getcwd()), "argv": sys.argv[1:],
       "seeds_file": os.path.realpath(a.seeds_file) if a.seeds_file else None,
       "output_file": os.path.realpath(a.output_file) if a.output_file else None}
seeds = []
try:
    with open(a.seeds_file) as f:
        seeds = [s["seed"] if isinstance(s, dict) else s for s in json.load(f)]
except Exception as e:
    rec["read_error"] = repr(e)
rec["seeds_read"] = seeds
root, main = os.environ.get("STEP23_ROOT", "/nonexistent"), os.environ.get("STEP23_MAIN", "/nonexistent")
out = rec["output_file"]
ok = bool(out and seeds and (out.startswith(root + os.sep) or out.startswith(main + os.sep)))
if ok:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump([{"seed": s, "score": 0.5, "stub_seeds_file": rec["seeds_file"],
                    "features": {f"stub_f{i}": float(i) for i in range(50)}} for s in seeds], f)
rec["wrote"] = ok
with open(os.environ["STEP23_WORKER_LOG"], "a") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    f.write(json.dumps(rec) + "\n")
print(json.dumps({"success": ok}))
'''

STUB_SCORER_TRIAL_WORKER = r'''#!/usr/bin/env python3
"""CPU stub of scorer_trial_worker.py for test_step23_runtree_endpoints_proof."""
import argparse, fcntl, json, os, sys
p = argparse.ArgumentParser(); p.add_argument("--output-file"); p.add_argument("--trial-id", type=int)
p.add_argument("--optuna-study-name"); p.add_argument("--per-study-results", action="store_true")
a, _ = p.parse_known_args()
if a.per_study_results:     # [s43b B17] the real worker's per-study layout
    a.output_file = os.path.join("scorer_trial_results", a.optuna_study_name, os.path.basename(a.output_file))
os.makedirs(os.path.dirname(os.path.abspath(a.output_file)), exist_ok=True)
with open(a.output_file, "w") as f:
    json.dump({"trial_id": a.trial_id, "accuracy": 0.1, "params": {"optuna_trial_number": a.trial_id}}, f)
with open(os.environ["STEP23_WORKER_LOG"], "a") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    f.write(json.dumps({"worker": "scorer_trial", "cwd": os.path.realpath(os.getcwd()),
                        "argv": sys.argv[1:]}) + "\n")
print(json.dumps({"success": True}))
'''

STUB_GENERATE_SCORER_JOBS = r'''#!/usr/bin/env python3
"""Stub of generate_scorer_jobs.py (Step 2 job generation is not the subject of these tests)."""
import argparse, json
p = argparse.ArgumentParser(); p.add_argument("--trials", type=int); p.add_argument("--study-name")
a, _ = p.parse_known_args()
jobs = [{"job_id": f"scorer_trial_{i}", "script": "scorer_trial_worker.py",
         "args": ["--trial-id", str(i), "--output-file", f"scorer_trial_results/trial_{i:04d}.json",
                  "--optuna-study-name", a.study_name],
         "expected_output": f"scorer_trial_results/trial_{i:04d}.json", "timeout": 120}
        for i in range(a.trials)]
json.dump(jobs, open("scorer_jobs.json", "w"), indent=1)
'''

STUB_STEP2_INPUT_CHECK = r'''"""Stub of utils.step2_input_check (needs a real Step 1 generation; not the subject here)."""
import json
print(json.dumps({"generation_id": "stub", "artifact_sha256": "0" * 64, "sidecar_sha256": "0" * 64,
                  "row_count": 4, "run_id": "stub", "npz_realpath": "stub", "copies_checked": []}))
'''

NS_RUN = r'''#!/bin/bash
# usage: ns_run.sh <dir to bind at the configured script_path> <configured path> <cwd> <cmd...>
set -e
BIND_SRC="$1"; MAIN="$2"; WORK="$3"; shift 3
mount --bind "$BIND_SRC" "$MAIN"
mount -t tmpfs step23shm /dev/shm
# refuse to run unless the bind really took (never touch the real tree)
if [ ! -f "$MAIN/{sentinel}" ]; then echo "STEP23: bind check failed" >&2; exit 97; fi
cd "$WORK"
set +e
"$@"
echo "STEP23_EXIT=$?"
'''.replace("{sentinel}", SENTINEL)


# --------------------------------------------------------------------------------------------
# Tree copies
# --------------------------------------------------------------------------------------------
def _userns_ok() -> bool:
    if not shutil.which("unshare"):
        return False
    r = subprocess.run(["unshare", "-r", "-m", "-n", "true"], capture_output=True)
    return r.returncode == 0


pytestmark = pytest.mark.skipif(not _userns_ok(),
                                reason="needs unprivileged user+mount+net namespaces (unshare -rmn)")


def _tree_files():
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-co", "--exclude-standard", "-z"],
                         capture_output=True, check=True).stdout.decode().split("\0")
    skip = ("docs/", "tests/", "backups/", ".git/")
    return [f for f in out if f and not f.startswith(skip) and (REPO / f).is_file()]


def _write(path: Path, text: str, mode: int = 0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        path.unlink()
    path.write_text(text)
    path.chmod(mode)


def _make_tree(template: Path, dst: Path) -> Path:
    shutil.copytree(template, dst, symlinks=True)
    (dst / SENTINEL).write_text(str(dst))
    return dst


def _snapshot(root: Path) -> dict:
    snap = {}
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        if p.is_symlink():
            snap[rel] = ("link", os.readlink(p))
        elif p.is_file():
            st = p.stat()
            snap[rel] = ("file", st.st_size, st.st_mtime_ns,
                         hashlib.sha256(p.read_bytes()).hexdigest())
        elif p.is_dir():
            snap[rel] = ("dir",)
    return snap


def _file_id(p: Path):
    st = p.stat()
    return (st.st_ino, st.st_size, st.st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())


def _set_profile(tree: Path, profile: str):
    f = tree / "rig_profiles_config.json"
    doc = json.loads(f.read_text())
    if doc.get("default_profile") != profile:
        doc["default_profile"] = profile
        f.write_text(json.dumps(doc, indent=2))


def _step3_inputs(tree: Path):
    import numpy as np
    n = len(RUN_SEEDS)
    np.savez(tree / "bidirectional_survivors_binary.npz",
             seeds=np.array(RUN_SEEDS, dtype=np.uint32),
             forward_matches=np.full(n, 0.5, dtype=np.float32),
             reverse_matches=np.full(n, 0.5, dtype=np.float32))
    (tree / "train_history.json").write_text(json.dumps([(i * 37) % 1000 for i in range(60)]))
    (tree / "holdout_history.json").write_text(json.dumps([(i * 53) % 1000 for i in range(20)]))
    if not (tree / "optimal_scorer_config.json").exists():
        (tree / "optimal_scorer_config.json").write_text("{}")


def _decoy_contents(tree: Path):
    """A decoy chunk set and results folder at the configured script_path."""
    chunks = tree / "scoring_chunks"
    if chunks.exists():
        shutil.rmtree(chunks)
    chunks.mkdir()
    for i, s in enumerate(DECOY_SEEDS):
        (chunks / f"chunk_{i:04d}.json").write_text(json.dumps([{"seed": s, "decoy": True}]))
    res = tree / "full_scoring_results"
    if res.exists():
        shutil.rmtree(res)
    (res / "full_scoring_results_19990101_000000").mkdir(parents=True)
    (res / "full_scoring_results_19990101_000000" / "chunk_0000.json").write_text(
        json.dumps([{"seed": DECOY_SEEDS[0], "score": 9.9, "features": {}}]))


# --------------------------------------------------------------------------------------------
# Runs (all started at once, each in its own namespace: uses several cores)
# --------------------------------------------------------------------------------------------
class Run:
    def __init__(self, name, base: Path):
        self.name = name
        self.base = base
        self.netlog = base / "netlog.jsonl"
        self.workerlog = base / "workerlog.jsonl"
        self.stdout = ""
        self.exit = None
        self.run_tree = None
        self.decoy = None
        self.cfg_before = {}
        self.cfg_after = {}
        self.decoy_before = None
        self.decoy_after = None
        self.profile = None

    def net(self):
        if not self.netlog.exists():
            return []
        return [json.loads(l) for l in self.netlog.read_text().splitlines() if l.strip()]

    def workers(self):
        if not self.workerlog.exists():
            return []
        return [json.loads(l) for l in self.workerlog.read_text().splitlines() if l.strip()]


def _launch(run: Run, bind_src: Path, cwd: str, cmd: list, bindir: Path, pydir: Path):
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    env["PATH"] = f"{bindir}:{Path(PY).parent}:/usr/bin:/bin"
    env["PYTHONPATH"] = str(pydir)
    env["STEP23_NETLOG"] = str(run.netlog)
    env["STEP23_WORKER_LOG"] = str(run.workerlog)
    env["STEP23_ROOT"] = str(run.base)
    env["STEP23_MAIN"] = CONFIGURED_PATH
    env.pop("_RAMDISK_NODES_CACHED", None)
    env.pop("_RAMDISK_CLUSTER_NODES", None)
    full = ["unshare", "-r", "-m", "-n", "bash", str(run.base.parent / "ns_run.sh"),
            str(bind_src), CONFIGURED_PATH, cwd] + cmd
    return subprocess.Popen(full, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("step23")
    repo_cfg_before = _file_id(REPO / "distributed_config.json")

    template = root / "template"
    for f in _tree_files():
        d = template / f
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / f, d, follow_symlinks=False)
    _write(template / "full_scoring_worker.py", STUB_FULL_SCORING_WORKER, 0o755)
    _write(template / "scorer_trial_worker.py", STUB_SCORER_TRIAL_WORKER, 0o755)

    bindir = root / "bin"
    for tool in ("ssh", "scp"):
        _write(bindir / tool, FAKE_NET_TOOL.format(py=PY), 0o755)
    pydir = root / "pydir"
    _write(pydir / "sitecustomize.py", SITECUSTOMIZE)
    _write(root / "ns_run.sh", NS_RUN, 0o755)

    step3_cmd = ["bash", "run_step3_full_scoring.sh",
                 "--survivors", "bidirectional_survivors_binary.npz",
                 "--config", "optimal_scorer_config.json",
                 "--train-history", "train_history.json",
                 "--holdout-history", "holdout_history.json",
                 "--chunk-size", "1"]
    step2_cmd = ["bash", "run_scorer_meta_optimizer.sh", "4"]

    plan = {}

    # (1) Step 3 from a copy other than the configured path; decoy bound at the configured path.
    r = Run("step3_runtree", root / "step3_runtree"); r.base.mkdir()
    r.run_tree = _make_tree(template, r.base / "runtree")
    r.decoy = _make_tree(template, r.base / "decoy")
    _step3_inputs(r.run_tree); _decoy_contents(r.decoy)
    r.profile = "proxmox"; _set_profile(r.run_tree, "proxmox"); _set_profile(r.decoy, "proxmox")
    plan[r.name] = (r, r.decoy, str(r.run_tree), step3_cmd)

    # (2)/(3) Step 3 from the configured tree, per profile.
    for prof in ("proxmox", "baremetal"):
        r = Run(f"step3_configured_{prof}", root / f"step3_configured_{prof}"); r.base.mkdir()
        r.run_tree = _make_tree(template, r.base / "tree")
        _step3_inputs(r.run_tree)
        r.profile = prof; _set_profile(r.run_tree, prof)
        plan[r.name] = (r, r.run_tree, CONFIGURED_PATH, step3_cmd)

    # (3) Step 2 from the configured tree, per profile.
    for prof in ("proxmox", "baremetal"):
        r = Run(f"step2_configured_{prof}", root / f"step2_configured_{prof}"); r.base.mkdir()
        t = r.run_tree = _make_tree(template, r.base / "tree")
        _step3_inputs(t)
        _write(t / "generate_scorer_jobs.py", STUB_GENERATE_SCORER_JOBS, 0o755)
        _write(t / "utils" / "step2_input_check.py", STUB_STEP2_INPUT_CHECK)
        r.profile = prof; _set_profile(t, prof)
        plan[r.name] = (r, t, CONFIGURED_PATH, step2_cmd)

    procs = {}
    for name, (r, bind_src, cwd, cmd) in plan.items():
        for t in {r.run_tree, r.decoy} - {None}:
            r.cfg_before[str(t)] = _file_id(t / "distributed_config.json")
        if r.decoy is not None:
            r.decoy_before = _snapshot(r.decoy)
        procs[name] = _launch(r, bind_src, cwd, cmd, bindir, pydir)

    def _wait(name):
        p = procs[name]
        try:
            out, _ = p.communicate(timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired:
            p.kill()
            out, _ = p.communicate()
            out += "\nSTEP23: TIMEOUT"
        plan[name][0].stdout = out

    threads = [threading.Thread(target=_wait, args=(n,)) for n in procs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    result = {}
    for name, (r, _b, _c, _cmd) in plan.items():
        m = re.findall(r"STEP23_EXIT=(\d+)", r.stdout)
        r.exit = int(m[-1]) if m else None
        for t in {r.run_tree, r.decoy} - {None}:
            r.cfg_after[str(t)] = _file_id(t / "distributed_config.json")
        if r.decoy is not None:
            r.decoy_after = _snapshot(r.decoy)
        (r.base / "stdout.txt").write_text(r.stdout)
        result[name] = r
    result["_repo_cfg"] = (repo_cfg_before, _file_id(REPO / "distributed_config.json"))
    return result


def _tail(r: Run, n=40):
    return "\n".join(r.stdout.splitlines()[-n:])


# --------------------------------------------------------------------------------------------
# (1) B16: run from a copy other than the configured script_path
# --------------------------------------------------------------------------------------------
def test_b16_runtree_step3_completes_from_the_copy(runs):
    r = runs["step3_runtree"]
    assert r.exit == 0, f"Step 3 started from {r.run_tree} exited {r.exit}\n{_tail(r)}"
    out = r.run_tree / "survivors_with_scores.json"
    assert out.exists(), "no survivors_with_scores.json in the run copy"
    seeds = sorted(s["seed"] for s in json.loads(out.read_text()))
    assert seeds == sorted(RUN_SEEDS), f"aggregate holds {seeds}, expected the run's seeds"


def test_b16_runtree_localhost_workers_read_the_copys_chunks(runs):
    r = runs["step3_runtree"]
    ws = [w for w in r.workers() if w["worker"] == "full_scoring"]
    assert ws, f"no localhost scoring worker ran\n{_tail(r)}"
    bad = [(w["cwd"], w["seeds_file"]) for w in ws
           if not (w["seeds_file"] or "").startswith(str(r.run_tree) + os.sep)
           or not w["cwd"].startswith(str(r.run_tree))]
    assert not bad, ("localhost scoring workers ran/read outside the run copy "
                     f"{r.run_tree} (configured path {CONFIGURED_PATH}): {bad}")
    read = sorted(s for w in ws for s in w["seeds_read"])
    assert not set(read) & set(DECOY_SEEDS), f"decoy chunk seeds were scored: {read}"
    assert sorted(set(read)) == sorted(RUN_SEEDS), f"scored seeds {read} != run seeds"


def test_b16_runtree_results_land_in_the_copy(runs):
    r = runs["step3_runtree"]
    ws = [w for w in r.workers() if w["worker"] == "full_scoring"]
    assert ws, f"no localhost scoring worker ran\n{_tail(r)}"
    outside = [w["output_file"] for w in ws
               if not (w["output_file"] or "").startswith(
                   str(r.run_tree / "full_scoring_results") + os.sep)]
    assert not outside, f"results written outside {r.run_tree}/full_scoring_results: {outside}"
    runs_dirs = sorted((r.run_tree / "full_scoring_results").glob("full_scoring_results_*"))
    assert runs_dirs, "no run-scoped results directory in the run copy"
    got = sorted(p.name for p in runs_dirs[-1].glob("chunk_*.json"))
    assert len(got) == len(RUN_SEEDS), f"result chunks in the copy: {got}"


def test_b16_decoy_at_configured_path_untouched(runs):
    r = runs["step3_runtree"]
    before, after = r.decoy_before, r.decoy_after
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    changed = sorted(k for k in set(before) & set(after) if before[k] != after[k])
    assert not (added or removed or changed), (
        f"the tree at the configured script_path was written: added={added[:10]} "
        f"removed={removed[:10]} changed={changed[:10]}")
    ws = [w for w in r.workers() if w["worker"] == "full_scoring"]
    decoy_reads = [w["seeds_file"] for w in ws
                   if (w["seeds_file"] or "").startswith(CONFIGURED_PATH + os.sep)]
    assert not decoy_reads, f"decoy chunks at the configured path were read: {decoy_reads}"


# --------------------------------------------------------------------------------------------
# (2) Started from the configured tree: as today
# --------------------------------------------------------------------------------------------
def test_configured_tree_step3_as_today(runs):
    r = runs["step3_configured_proxmox"]
    assert r.exit == 0, f"Step 3 from the configured tree exited {r.exit}\n{_tail(r)}"
    seeds = sorted(s["seed"] for s in json.loads((r.run_tree / "survivors_with_scores.json").read_text()))
    assert seeds == sorted(RUN_SEEDS)
    ws = [w for w in r.workers() if w["worker"] == "full_scoring"]
    assert ws
    for w in ws:
        assert w["cwd"] == CONFIGURED_PATH, w
        assert re.fullmatch(re.escape(CONFIGURED_PATH) + r"/scoring_chunks/chunk_\d{4}\.json",
                            w["seeds_file"]), w
        assert re.fullmatch(re.escape(CONFIGURED_PATH)
                            # [s297a] the run id now ends in 8 random hex characters (one folder per start)
                            + r"/full_scoring_results/full_scoring_results_\d{8}_\d{6}_[0-9a-f]{8}/chunk_\d{4}\.json",
                            w["output_file"]), w
        argv = w["argv"]
        # today's worker CLI (MAP_E2E_THIN_PATH_20261122.md :93 block, run_step3 worker CLI)
        for flag in ("--seeds-file", "--train-history", "--holdout-history", "--output-file",
                     "--gpu-id"):
            assert flag in argv, (flag, argv)
        th = argv[argv.index("--train-history") + 1]
        assert th.endswith("/step3/train_history.json"), th   # ramdisk-served, as today


# --------------------------------------------------------------------------------------------
# (3) O-6: every remote address in Steps 2-3 is the resolved profile's endpoint
# --------------------------------------------------------------------------------------------
def _classify(entries):
    """(category, address) for every address the script used."""
    out = []
    for e in entries:
        tool, argv = e["tool"], e["argv"]
        if tool == "socket":
            out.append(("pull(socket)", argv[0]))
            continue
        joined = " ".join(argv)
        for ip in IPV4.findall(joined):
            if ip.startswith("127.") or ip == "0.0.0.0":
                continue
            if tool == "ssh":
                cat = "dispatch(ssh job)" if "distributed_worker.py" in joined else "control(ssh)"
            else:  # scp: push if the address is on the destination (last) argument
                last = argv[-1] if argv else ""
                cat = "push(scp)" if ip in last and ":" in last else "pull(scp)"
            out.append((cat, ip))
    return out


@pytest.mark.parametrize("name", ["step3_configured_proxmox", "step3_configured_baremetal",
                                  "step2_configured_proxmox", "step2_configured_baremetal"])
def test_o6_remote_addresses_follow_resolved_profile(runs, name):
    r = runs[name]
    want = _resolved_remote_endpoints(r.profile)
    other = "baremetal" if r.profile == "proxmox" else "proxmox"
    forbid = set(_resolved_remote_endpoints(other).values())
    assert not set(want.values()) & forbid
    used = _classify(r.net())
    assert used, f"{name}: no remote address used at all (vacuous)\n{_tail(r)}"
    wrong = sorted({(c, ip) for c, ip in used if ip not in set(want.values())})
    bare = sorted({(c, ip) for c, ip in used if ip in forbid})
    assert not wrong, (f"{name}: profile {r.profile} resolves {sorted(want.values())}, but the "
                       f"script used {wrong} (other-profile addresses among them: {bare})")
    # each rig in the resolved set is dispatched to
    dispatched = {ip for c, ip in used if c.startswith("dispatch")}
    assert set(want.values()) <= dispatched, (
        f"{name}: rigs not dispatched to: {sorted(set(want.values()) - dispatched)}")


@pytest.mark.parametrize("name", ["step3_configured_proxmox", "step2_configured_proxmox"])
def test_o6_push_and_pull_reach_profile_endpoints(runs, name):
    """Push and pull paths exist for every rig, at the profile endpoint (not only dispatch)."""
    r = runs[name]
    want = set(_resolved_remote_endpoints(r.profile).values())
    used = _classify(r.net())
    pushed = {ip for c, ip in used if c.startswith("push")}
    pulled = {ip for c, ip in used if c.startswith("pull")}
    assert want <= pushed, f"{name}: no push to {sorted(want - pushed)}; pushes went to {sorted(pushed)}"
    assert want <= pulled, f"{name}: no pull from {sorted(want - pulled)}; pulls came from {sorted(pulled)}"


@pytest.mark.parametrize("name", ["step3_configured_proxmox", "step3_configured_baremetal"])
def test_o6_rig_jobs_carry_rocm_env_under_either_profile(runs, name):
    r = runs[name]
    want = set(_resolved_remote_endpoints(r.profile).values())
    jobs = [e for e in r.net() if e["tool"] == "ssh" and "distributed_worker.py" in " ".join(e["argv"])]
    rig_jobs = [e for e in jobs if any(ip in want for ip in IPV4.findall(" ".join(e["argv"])))]
    assert rig_jobs, f"{name}: no job dispatched to a {r.profile} rig endpoint"
    missing = [IPV4.findall(" ".join(e["argv"]))[0] for e in rig_jobs
               if "HSA_OVERRIDE_GFX_VERSION" not in " ".join(e["argv"])]
    assert not missing, f"{name}: rig jobs without the ROCm environment: {sorted(set(missing))}"


# --------------------------------------------------------------------------------------------
# (4) distributed_config.json is never written
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["step3_runtree", "step3_configured_proxmox",
                                  "step3_configured_baremetal", "step2_configured_proxmox",
                                  "step2_configured_baremetal"])
def test_distributed_config_never_written(runs, name):
    r = runs[name]
    assert r.exit is not None, f"{name}: run did not report an exit\n{_tail(r)}"
    for t, before in r.cfg_before.items():
        assert r.cfg_after[t] == before, f"{name}: {t}/distributed_config.json was written"
    before, after = runs["_repo_cfg"]
    assert before == after, "the repository's distributed_config.json was written"


def test_harness_isolation_held(runs):
    """Guard on the harness itself: every run got past the bind check (exit 97 = refused)."""
    for name, r in runs.items():
        if name.startswith("_"):
            continue
        assert r.exit is not None and r.exit != 97 and "STEP23: bind check failed" not in r.stdout, (
            f"{name}: namespace bind check failed\n{_tail(r)}")
