"""Blind tests: Steps 2-3 resolve their addresses automatically (s42t, 2026-12-02).

Written without reading the build (s42a). Spec under test, from the task brief:
 S1  No TFM_RIG_PROFILE and no --rig-profile: Steps 2 and 3 reach the addresses that
     execution_set.py resolves from default_profile in rig_profiles_config.json. Never the raw
     distributed_config.json addresses.
 S2  One explicit opt-out value gives the raw config addresses (name: OPT_OUT_VALUE below).
 S3  A missing profile map or resolver stops with an ERROR and a non-zero exit; no fallback.
 S4  Under WATCHER, the Step 2 and Step 3 child environment carries the FROZEN execution set's
     profile name, also when the map's default is edited after the freeze.
 S5  A localhost job path that after mapping still resolves under the configured tree and not
     the launch tree stops the run, rc 2, unless the override flag (LOCAL_PATH_OVERRIDE_FLAG
     below) is given.
 S6  The whole Step 2 / Step 3 address set of one run comes from one profile: ramdisk preload,
     dispatch (scripts_coordinator), push and collection agree.
 S7  The ROCm environment is still set for rig jobs sent to the translated addresses.

Owner rulings (main tree, read only): logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt,
logs/e2e_session/OWNER_RULING_o6_automatic_20261201.txt.

Harness: the namespace method of tests/test_step23_runtree_endpoints_proof.py (s36b), copied, not
imported. Every Step 2/3 script runs inside `unshare -r -m -n`: the configured localhost
script_path (distributed_config.json, today the main tree) is bind-mounted over by a temp copy,
/dev/shm is a private tmpfs, there is no network. `ssh`/`scp` are fakes that log argv; a
sitecustomize logs and refuses every Python socket connect (paramiko). GPU workers are CPU stubs.
Plumbing only: nothing here says anything about TFM hit rate.

CPU only. No GPU, no rig, no ssh, nothing written outside pytest's tmp_path. Never commits.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

# --------------------------------------------------------------------------------------------
# NAMES THE BUILDER MUST MATCH (the only interface these tests assume; change here only)
# --------------------------------------------------------------------------------------------
PROFILE_ENV_VAR = "TFM_RIG_PROFILE"                # S2 opt-out is a value of this; S4 checks it
OPT_OUT_VALUE = "config"                           # S2: the one explicit opt-out value
LOCAL_PATH_OVERRIDE_FLAG = "--allow-unmapped-local-paths"   # S5: scripts_coordinator.py flag
S5_REFUSE_RC = 2                                   # S5: exit code of the refusal (spec)
ERROR_RE = re.compile(r"\bERROR\b")                # S3: "stops with an ERROR"
# --------------------------------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
RUN_SEEDS = [11, 22, 33, 44]
SENTINEL = ".step23_bind_sentinel"
RUN_TIMEOUT = 900
IPV4 = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])")
STEP_SCRIPTS = ("run_scorer_meta_optimizer.sh", "run_step3_full_scoring.sh")


# --------------------------------------------------------------------------------------------
# Facts from committed files (no hardcoded addresses)
# --------------------------------------------------------------------------------------------
def _cfg_nodes():
    return json.loads((REPO / "distributed_config.json").read_text())["nodes"]


def _configured_localhost():
    for n in _cfg_nodes():
        if n["hostname"] == "localhost":
            return n["script_path"]
    raise AssertionError("distributed_config.json has no localhost node")


CONFIGURED_PATH = _configured_localhost()
RAW_REMOTE = {n["hostname"] for n in _cfg_nodes() if n["hostname"] not in ("localhost", "127.0.0.1")}


def _resolved_remote(profile: str) -> set:
    """Remote endpoints of `profile`, from the production resolver on the committed files."""
    import execution_set
    s = execution_set.resolve_execution_set(
        backend=execution_set.BACKEND_LEGACY, invoked_by="test_step23_auto_proof",
        rig_profile=profile, config_path=str(REPO / "distributed_config.json"),
        profile_map_path=str(REPO / "rig_profiles_config.json"), repo_root=str(REPO))
    return {n.endpoint for n in s.nodes if not n.local}


def _rocm_env_names():
    sys.path.insert(0, str(REPO))
    import scripts_coordinator as sc  # noqa: E402  (import only; nothing runs)
    return [v.split("=", 1)[0] for v in sc.ROCM_ENV_VARS]


# --------------------------------------------------------------------------------------------
# Stubs (copied from the s36b proof harness)
# --------------------------------------------------------------------------------------------
FAKE_NET_TOOL = r'''#!{py}
import fcntl, json, os, sys
log = os.environ.get("STEP23_NETLOG")
if log:
    with open(log, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps({{"tool": os.path.basename(sys.argv[0]), "argv": sys.argv[1:]}}) + "\n")
# [s50c, as s43r in test_step23_runtree_endpoints_proof.py] the preload's content check
# (cd <ramdisk> && [ -f .ready ] && sha256sum -- ...) runs on this test's private /dev/shm, where
# the preload has just loaded localhost: a rig holding the copies
if os.path.basename(sys.argv[0]) == "ssh" and "sha256sum -- " in sys.argv[-1]:
    os.execvp("bash", ["bash", "-c", sys.argv[-1]])
sys.exit(0)
'''

SITECUSTOMIZE = r'''
import errno, fcntl, json, os, socket
_log = os.environ.get("STEP23_NETLOG")
_oc, _ocx = socket.socket.connect, socket.socket.connect_ex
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
    return _oc(self, address)
def _connect_ex(self, address):
    if _record(self, address):
        return errno.ECONNREFUSED
    return _ocx(self, address)
socket.socket.connect = _connect
socket.socket.connect_ex = _connect_ex
'''

STUB_FULL_SCORING_WORKER = r'''#!/usr/bin/env python3
import argparse, fcntl, json, os, sys
p = argparse.ArgumentParser(); p.add_argument("--seeds-file"); p.add_argument("--output-file")
a, _ = p.parse_known_args()
seeds = []
try:
    seeds = [s["seed"] if isinstance(s, dict) else s for s in json.load(open(a.seeds_file))]
except Exception:
    pass
out = os.path.realpath(a.output_file) if a.output_file else None
root, main = os.environ.get("STEP23_ROOT", "/nonexistent"), os.environ.get("STEP23_MAIN", "/nonexistent")
ok = bool(out and seeds and (out.startswith(root + os.sep) or out.startswith(main + os.sep)))
if ok:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump([{"seed": s, "score": 0.5, "features": {f"stub_f{i}": float(i) for i in range(50)}}
               for s in seeds], open(out, "w"))
with open(os.environ["STEP23_WORKER_LOG"], "a") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    f.write(json.dumps({"worker": "full_scoring", "argv": sys.argv[1:], "wrote": ok}) + "\n")
print(json.dumps({"success": ok}))
'''

STUB_SCORER_TRIAL_WORKER = r'''#!/usr/bin/env python3
import argparse, fcntl, json, os, sys
p = argparse.ArgumentParser(); p.add_argument("--output-file"); p.add_argument("--trial-id", type=int)
p.add_argument("--optuna-study-name"); p.add_argument("--per-study-results", action="store_true")
a, _ = p.parse_known_args()
if a.per_study_results:     # [s50c, as s43b] the real worker's per-study layout (B17)
    a.output_file = os.path.join("scorer_trial_results", a.optuna_study_name, os.path.basename(a.output_file))
os.makedirs(os.path.dirname(os.path.abspath(a.output_file)), exist_ok=True)
json.dump({"trial_id": a.trial_id, "accuracy": 0.1, "params": {"optuna_trial_number": a.trial_id}},
          open(a.output_file, "w"))
with open(os.environ["STEP23_WORKER_LOG"], "a") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    f.write(json.dumps({"worker": "scorer_trial", "argv": sys.argv[1:]}) + "\n")
print(json.dumps({"success": True}))
'''

STUB_GENERATE_SCORER_JOBS = r'''#!/usr/bin/env python3
import argparse, json
p = argparse.ArgumentParser(); p.add_argument("--trials", type=int); p.add_argument("--study-name")
a, _ = p.parse_known_args()
jobs = [{"job_id": f"scorer_trial_{i}", "script": "scorer_trial_worker.py",      # [s50c, as s43b] study name
         "args": ["--trial-id", str(i), "--output-file", f"scorer_trial_results/trial_{i:04d}.json",
                  "--optuna-study-name", a.study_name],
         "expected_output": f"scorer_trial_results/trial_{i:04d}.json", "timeout": 120}
        for i in range(a.trials)]
json.dump(jobs, open("scorer_jobs.json", "w"), indent=1)
'''

STUB_STEP2_INPUT_CHECK = r'''import json
print(json.dumps({"generation_id": "stub", "artifact_sha256": "0" * 64, "sidecar_sha256": "0" * 64,
                  "row_count": 4, "run_id": "stub", "npz_realpath": "stub", "copies_checked": []}))
'''

# S5: the localhost distributed_worker.py stub (job json path in argv[1]); logs that it ran.
STUB_DISTRIBUTED_WORKER = r'''import fcntl, json, os, sys
job = json.load(open(sys.argv[1]))
a = job["args"]
chunk = a[a.index("--chunk-file") + 1]
out = a[a.index("--output-file") + 1]
rows = json.load(open(chunk))
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump([{"seed": r, "src": os.path.realpath(chunk)} for r in rows], open(out, "w"))
with open(os.environ["STEP23_WORKER_LOG"], "a") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    f.write(json.dumps({"worker": "distributed_worker", "chunk": os.path.realpath(chunk),
                        "out": os.path.realpath(out)}) + "\n")
print(json.dumps({"success": True}))
'''

NS_RUN = r'''#!/bin/bash
# usage: ns_run.sh <dir bound at the configured script_path> <configured path> <cwd> <cmd...>
set -e
BIND_SRC="$1"; MAIN="$2"; WORK="$3"; shift 3
mount --bind "$BIND_SRC" "$MAIN"
mount -t tmpfs step23shm /dev/shm
if [ ! -f "$MAIN/{sentinel}" ]; then echo "STEP23: bind check failed" >&2; exit 97; fi
cd "$WORK"
set +e
"$@"
echo "STEP23_EXIT=$?"
'''.replace("{sentinel}", SENTINEL)

# S4 driver: real WatcherAgent.run_step (real _ensure_execution_set freeze), Popen of the Step 2/3
# child replaced by a recorder that raises. Runs inside the tree copy, in `unshare -r -n`.
WATCHER_DRIVER = r'''
import json, os, subprocess, sys
tree, out, freeze_profile, edit_to = sys.argv[1:5]
os.chdir(tree); sys.path.insert(0, tree)
def setmap(p):
    f = os.path.join(tree, "rig_profiles_config.json")
    d = json.load(open(f)); d["default_profile"] = p
    json.dump(d, open(f, "w"), indent=2)
setmap(freeze_profile)
base_env = dict(os.environ)
import agents.watcher_agent as WAm
captured, steps = [], []
class _Captured(Exception):
    pass
_real = subprocess.Popen
def _popen(cmd, *a, **kw):
    joined = " ".join(map(str, cmd)) if isinstance(cmd, (list, tuple)) else str(cmd)
    if any(s in joined for s in ("run_scorer_meta_optimizer.sh", "run_step3_full_scoring.sh")):
        env = kw.get("env")
        env = dict(os.environ) if env is None else dict(env)
        captured.append({"cmd": joined, "env": env})
        raise _Captured("step child captured")
    return _real(cmd, *a, **kw)
subprocess.Popen = _popen
w = WAm.WatcherAgent.__new__(WAm.WatcherAgent)
want = dict(manifests_dir=os.path.join(tree, "agent_manifests"), use_llm=False, force_steps={2, 3},
            history_file=os.path.join(tree, "wh.json"), log_file=os.path.join(tree, "wd.jsonl"),
            halt_file=os.path.join(tree, "halt"), progress_file=os.path.join(tree, "prog.json"),
            pid_file=os.path.join(tree, "w.pid"))
import dataclasses
names = {f.name for f in dataclasses.fields(WAm.WatcherConfig)}
w.config = WAm.WatcherConfig(**{k: v for k, v in want.items() if k in names})
w._run_preflight_check = lambda s: (True, "")
w._run_post_step_cleanup = lambda s: None
w._find_results = lambda s: None
if hasattr(WAm, "_P05_DATASET_PARAM_KEYS"):
    WAm._P05_DATASET_PARAM_KEYS = ()
def go(step, phase):
    n = len(captured)
    try:
        r = w.run_step(step, {})
    except _Captured:
        r = "captured (raised through)"
    except Exception as e:
        r = f"EXC {type(e).__name__}: {e}"
    for c in captured[n:]:
        c["step"], c["phase"] = step, phase
    steps.append({"step": step, "phase": phase, "captured": len(captured) - n, "result": repr(r)[:400]})
go(2, "freeze")
import execution_set
fr = execution_set._peek_execution_set()
setmap(edit_to)
go(2, "after_edit"); go(3, "after_edit")
json.dump({"frozen_profile": fr.rig_profile if fr is not None else None,
           "frozen_set_id": fr.set_id() if fr is not None else None,
           "captured": [{"step": c["step"], "phase": c["phase"], "cmd": c["cmd"],
                         "added": {k: v for k, v in c["env"].items() if base_env.get(k) != v},
                         "removed": sorted(k for k in base_env if k not in c["env"])}
                        for c in captured],
           "steps": steps}, open(out, "w"), indent=1)
'''


# --------------------------------------------------------------------------------------------
# Tree copies
# --------------------------------------------------------------------------------------------
def _userns_ok() -> bool:
    if not shutil.which("unshare"):
        return False
    return subprocess.run(["unshare", "-r", "-m", "-n", "true"], capture_output=True).returncode == 0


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


def _set_profile(tree: Path, profile: str):
    f = tree / "rig_profiles_config.json"
    doc = json.loads(f.read_text())
    doc["default_profile"] = profile
    f.write_text(json.dumps(doc, indent=2))


def _step3_inputs(tree: Path):
    import numpy as np
    n = len(RUN_SEEDS)
    np.savez(tree / "bidirectional_survivors_binary.npz", seeds=np.array(RUN_SEEDS, dtype=np.uint32),
             forward_matches=np.full(n, 0.5, dtype=np.float32),
             reverse_matches=np.full(n, 0.5, dtype=np.float32))
    (tree / "train_history.json").write_text(json.dumps([(i * 37) % 1000 for i in range(60)]))
    (tree / "holdout_history.json").write_text(json.dumps([(i * 53) % 1000 for i in range(20)]))
    if not (tree / "optimal_scorer_config.json").exists():
        (tree / "optimal_scorer_config.json").write_text("{}")


def _sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


class Run:
    def __init__(self, name, base: Path):
        self.name, self.base = name, base
        self.netlog, self.workerlog = base / "netlog.jsonl", base / "workerlog.jsonl"
        self.stdout, self.exit, self.tree, self.profile = "", None, None, None
        self.cfg_before = self.cfg_after = None

    def _jl(self, p):
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []

    def net(self):
        return self._jl(self.netlog)

    def workers(self):
        return self._jl(self.workerlog)

    def tail(self, n=40):
        return "\n".join(self.stdout.splitlines()[-n:])


def _base_env(run: Run, bindir: Path, pydir: Path, extra: dict | None = None):
    env = dict(os.environ)
    for k in ("VIRTUAL_ENV", "_RAMDISK_NODES_CACHED", "_RAMDISK_CLUSTER_NODES", PROFILE_ENV_VAR):
        env.pop(k, None)
    env["PATH"] = f"{bindir}:{Path(PY).parent}:/usr/bin:/bin"
    env["PYTHONPATH"] = str(pydir)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["STEP23_NETLOG"] = str(run.netlog)
    env["STEP23_WORKER_LOG"] = str(run.workerlog)
    env["STEP23_ROOT"] = str(run.base)
    env["STEP23_MAIN"] = CONFIGURED_PATH
    env.update(extra or {})
    return env


def _wait_all(procs: dict, runs: dict):
    def _w(name):
        p = procs[name]
        try:
            out, _ = p.communicate(timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired:
            p.kill()
            out, _ = p.communicate()
            out += "\nSTEP23: TIMEOUT"
        runs[name].stdout = out
    ts = [threading.Thread(target=_w, args=(n,)) for n in procs]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


# --------------------------------------------------------------------------------------------
# The runs (S4 capture first; then every namespace run at once, one process each)
# --------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("s42t")
    repo_cfg_before = _sha(REPO / "distributed_config.json")
    repo_map_before = _sha(REPO / "rig_profiles_config.json")

    template = root / "template"
    for f in _tree_files():
        d = template / f
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / f, d, follow_symlinks=False)
    _write(template / "full_scoring_worker.py", STUB_FULL_SCORING_WORKER, 0o755)
    _write(template / "scorer_trial_worker.py", STUB_SCORER_TRIAL_WORKER, 0o755)
    bindir, pydir = root / "bin", root / "pydir"
    for tool in ("ssh", "scp"):
        _write(bindir / tool, FAKE_NET_TOOL.format(py=PY), 0o755)
    _write(pydir / "sitecustomize.py", SITECUSTOMIZE)
    _write(root / "ns_run.sh", NS_RUN, 0o755)

    W = {"_root": root}

    # ---- S4: WATCHER child environment (two freezes: proxmox then edit, baremetal then edit)
    for frz, edit in (("proxmox", "baremetal"), ("baremetal", "proxmox")):
        name = f"watcher_freeze_{frz}"
        b = root / name
        b.mkdir()
        t = _make_tree(template, b / "tree")
        _write(b / "driver.py", WATCHER_DRIVER)
        r = Run(name, b)
        env = _base_env(r, bindir, pydir)
        env.pop("PYTHONPATH", None)          # no socket logger needed; nothing may connect
        p = subprocess.run(["unshare", "-r", "-n", PY, str(b / "driver.py"), str(t),
                            str(b / "capture.json"), frz, edit],
                           env=env, cwd=str(t), capture_output=True, text=True, timeout=600)
        cap = json.loads((b / "capture.json").read_text()) if (b / "capture.json").exists() else None
        W[name] = {"rc": p.returncode, "out": (p.stdout + p.stderr)[-4000:], "cap": cap,
                   "frozen": frz, "edited_to": edit}

    step3_cmd = ["bash", "run_step3_full_scoring.sh", "--survivors", "bidirectional_survivors_binary.npz",
                 "--config", "optimal_scorer_config.json", "--train-history", "train_history.json",
                 "--holdout-history", "holdout_history.json", "--chunk-size", "1"]
    step2_cmd = ["bash", "run_scorer_meta_optimizer.sh", "4"]

    plan = {}

    def add(name, step, map_profile, extra_env=None, remove=()):
        r = Run(name, root / name)
        r.base.mkdir()
        t = r.tree = _make_tree(template, r.base / "tree")
        _step3_inputs(t)
        if step == 2:
            _write(t / "generate_scorer_jobs.py", STUB_GENERATE_SCORER_JOBS, 0o755)
            _write(t / "utils" / "step2_input_check.py", STUB_STEP2_INPUT_CHECK)
        _set_profile(t, map_profile)
        for f in remove:
            (t / f).unlink()
        r.profile = map_profile
        plan[name] = (r, step3_cmd if step == 3 else step2_cmd, extra_env or {})

    # S1 / S6 / S7: no variable, map default proxmox (endpoints differ from the raw config)
    add("s3_auto_proxmox", 3, "proxmox")
    add("s2_auto_proxmox", 2, "proxmox")
    # S1 guard: no variable, map default baremetal (follows the map; not a hardcoded proxmox)
    add("s3_auto_baremetal", 3, "baremetal")
    # S2: the opt-out value, map default proxmox
    add("s3_optout", 3, "proxmox", {PROFILE_ENV_VAR: OPT_OUT_VALUE})
    add("s2_optout", 2, "proxmox", {PROFILE_ENV_VAR: OPT_OUT_VALUE})
    # S3: map missing / resolver missing, no variable
    add("s3_nomap", 3, "proxmox", remove=("rig_profiles_config.json",))
    add("s2_nomap", 2, "proxmox", remove=("rig_profiles_config.json",))
    add("s3_noresolver", 3, "proxmox", remove=("execution_set.py",))
    add("s2_noresolver", 2, "proxmox", remove=("execution_set.py",))
    # S4 behaviour: the env WATCHER added for the child (frozen proxmox), map edited to baremetal
    cap = W["watcher_freeze_proxmox"]["cap"]
    for step in (2, 3):
        added = {}
        if cap:
            for c in cap["captured"]:
                if c["step"] == step and c["phase"] == "after_edit":
                    added = {k: v for k, v in c["added"].items() if k != "PYTHONUNBUFFERED"}
        add(f"s{step}_watcher_env", step, "baremetal", added)
        plan[f"s{step}_watcher_env"][0].profile = "proxmox"   # what the frozen set says

    procs = {}
    runs = {}
    for name, (r, cmd, extra) in plan.items():
        r.cfg_before = _sha(r.tree / "distributed_config.json")
        env = _base_env(r, bindir, pydir, extra)
        full = ["unshare", "-r", "-m", "-n", "bash", str(root / "ns_run.sh"),
                str(r.tree), CONFIGURED_PATH, CONFIGURED_PATH] + cmd
        procs[name] = subprocess.Popen(full, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
        runs[name] = r

    # ---- S5: scripts_coordinator.py from a launch tree, localhost-only fleet (no namespace mount)
    for name, kind, extra_args in (("s5_refuse", "link", []),
                                   ("s5_override", "link", [LOCAL_PATH_OVERRIDE_FLAG]),
                                   ("s5_guard_good_paths", "good", [])):
        r = Run(name, root / name)
        r.base.mkdir()
        cfg_tree = r.base / "configured"
        (cfg_tree / "scoring_chunks").mkdir(parents=True)
        (cfg_tree / "scoring_chunks" / "chunk_0000.json").write_text(json.dumps([900001]))
        link = r.base / "configured_link"
        link.symlink_to(cfg_tree)
        t = r.tree = _make_tree(template, r.base / "run")
        (t / "scoring_chunks").mkdir(exist_ok=True)
        (t / "scoring_chunks" / "chunk_0000.json").write_text(json.dumps([222]))
        _write(t / "distributed_worker.py", STUB_DISTRIBUTED_WORKER)
        loc = next(n for n in _cfg_nodes() if n["hostname"] == "localhost")
        loc = dict(loc, script_path=str(cfg_tree), python_env=PY, gpu_count=1,
                   max_concurrent_script_jobs=1)
        (t / "distributed_config.json").write_text(json.dumps({"nodes": [loc]}, indent=1))
        pm = json.loads((t / "rig_profiles_config.json").read_text())
        pm["nodes"] = [n for n in pm["nodes"] if n.get("local")]
        (t / "rig_profiles_config.json").write_text(json.dumps(pm, indent=1))
        chunk_base = str(link) if kind == "link" else str(cfg_tree)
        jobs = [{"job_id": "full_scoring_0000", "script": "full_scoring_worker.py",
                 "args": ["--chunk-file", f"{chunk_base}/scoring_chunks/chunk_0000.json",
                          "--output-file", f"{cfg_tree}/full_scoring_results/chunk_0000.json"],
                 "expected_output": "full_scoring_results/chunk_0000.json",
                 "chunk_file": "scoring_chunks/chunk_0000.json", "timeout": 120}]
        (t / "s5_jobs.json").write_text(json.dumps(jobs))
        r.cfg_before = _sha(t / "distributed_config.json")
        r.cfg_snapshot_before = sorted(str(p.relative_to(cfg_tree)) for p in cfg_tree.rglob("*"))
        env = _base_env(r, bindir, pydir)
        cmd = ["unshare", "-r", "-n", "bash", "-c", 'cd "$0" && "$@"; echo "STEP23_EXIT=$?"',
               str(t), PY, "scripts_coordinator.py", "--jobs-file", "s5_jobs.json",
               "--config", "distributed_config.json", "--max-retries", "0"] + extra_args
        procs[name] = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
        r.cfg_tree = cfg_tree
        runs[name] = r

    _wait_all(procs, runs)
    for name, r in runs.items():
        m = re.findall(r"STEP23_EXIT=(\d+)", r.stdout)
        r.exit = int(m[-1]) if m else None
        r.cfg_after = _sha(r.tree / "distributed_config.json")
        (r.base / "stdout.txt").write_text(r.stdout)
        W[name] = r
    W["_repo"] = ((repo_cfg_before, repo_map_before),
                  (_sha(REPO / "distributed_config.json"), _sha(REPO / "rig_profiles_config.json")))
    return W


# --------------------------------------------------------------------------------------------
# Address classification
# --------------------------------------------------------------------------------------------
def _classify(entries):
    """(category, ip) per remote address used. Categories: ramdisk (anything naming /dev/shm),
    dispatch (ssh running distributed_worker.py), push (scp to a remote destination), collect
    (scp from a remote source, or a Python socket connect: paramiko), control (other ssh)."""
    out = []
    for e in entries:
        tool, argv = e["tool"], e["argv"]
        if tool == "socket":
            out.append(("collect", argv[0]))
            continue
        joined = " ".join(argv)
        for ip in IPV4.findall(joined):
            if ip.startswith("127.") or ip == "0.0.0.0":
                continue
            if tool == "ssh" and "distributed_worker.py" in joined:
                cat = "dispatch"          # first: a Step 3 job argv also names /dev/shm
            elif "/dev/shm" in joined:
                cat = "ramdisk"
            elif tool == "ssh":
                cat = "control"
            else:
                last = argv[-1] if argv else ""
                cat = "push" if (ip in last and ":" in last) else "collect"
            out.append((cat, ip))
    return out


def _by_cat(r: Run):
    d = {}
    for c, ip in _classify(r.net()):
        d.setdefault(c, set()).add(ip)
    return d


STEP2_DONE_MARK = "trial results from all nodes"   # run_scorer_meta_optimizer.sh collection print


def _assert_completed(r: Run, label: str):
    """Step 3: exit 0. Step 2: the collection line printed. In this harness Step 2 stops after
    collection on the Optuna study the stubbed job generator never created (KeyError in
    load_study, exit 1); that is a stub limit, not the subject, so its exit is not used."""
    if r.name.startswith("s2_"):
        assert STEP2_DONE_MARK in r.stdout, f"{label}: Step 2 never reached collection; exit {r.exit}\n{r.tail()}"
    else:
        assert r.exit == 0, f"{label}: exit {r.exit}\n{r.tail()}"


def _all_ips(r: Run):
    return {ip for _c, ip in _classify(r.net())}


# --------------------------------------------------------------------------------------------
# S1: no variable -> the map default's endpoints, never the raw addresses
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["s3_auto_proxmox", "s2_auto_proxmox"])
def test_s1_no_variable_reaches_map_default_endpoints(world, name):
    r = world[name]
    want = _resolved_remote(r.profile)
    assert want and not (want & RAW_REMOTE), f"precondition: proxmox endpoints {want} differ from raw {RAW_REMOTE}"
    used = _all_ips(r)
    assert used, f"{name}: no remote address used at all (vacuous); exit {r.exit}\n{r.tail()}"
    raw = sorted(used & RAW_REMOTE)
    assert not raw, (f"{name}: no {PROFILE_ENV_VAR}, map default '{r.profile}' resolves {sorted(want)}, "
                     f"but the run reached the raw distributed_config.json addresses {raw}")
    assert used <= want, f"{name}: addresses outside the resolved set: {sorted(used - want)}"
    _assert_completed(r, name)


def test_s1_guard_follows_map_default_baremetal(world):
    """Guard (expected green at start): with default_profile=baremetal the run reaches the
    baremetal endpoints, so S1 is 'follow the map', not 'always proxmox'."""
    r = world["s3_auto_baremetal"]
    want = _resolved_remote("baremetal")
    used = _all_ips(r)
    assert used, f"no remote address used\n{r.tail()}"
    assert used <= want, f"addresses outside the baremetal set: {sorted(used - want)}"
    assert r.exit == 0, f"exit {r.exit}\n{r.tail()}"


# --------------------------------------------------------------------------------------------
# S2: the opt-out value gives the raw config addresses
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["s3_optout", "s2_optout"])
def test_s2_opt_out_value_gives_raw_config_addresses(world, name):
    r = world[name]
    _assert_completed(r, f"{name} ({PROFILE_ENV_VAR}={OPT_OUT_VALUE!r}, opt-out)")
    used = _all_ips(r)
    assert used, f"{name}: no remote address used (vacuous)\n{r.tail()}"
    assert used <= RAW_REMOTE, f"{name}: opt-out reached non-config addresses {sorted(used - RAW_REMOTE)}"
    dispatched = _by_cat(r).get("dispatch", set())
    assert RAW_REMOTE <= dispatched, f"{name}: raw rigs not dispatched to: {sorted(RAW_REMOTE - dispatched)}"


# --------------------------------------------------------------------------------------------
# S3: missing map or resolver -> ERROR, non-zero, no address reached
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["s3_nomap", "s2_nomap", "s3_noresolver", "s2_noresolver"])
def test_s3_missing_map_or_resolver_stops_with_error(world, name):
    r = world[name]
    used = sorted(_all_ips(r))
    assert not used, (f"{name}: the map/resolver is missing, yet the run reached {used} "
                      f"(silent fallback); exit {r.exit}\n{r.tail()}")
    assert r.exit not in (None, 0), f"{name}: exit {r.exit}, expected non-zero\n{r.tail()}"
    assert ERROR_RE.search(r.stdout), f"{name}: no ERROR line\n{r.tail()}"
    ran = [w for w in r.workers()]
    assert not ran, f"{name}: workers ran after the stop: {ran[:3]}"


# --------------------------------------------------------------------------------------------
# S4: WATCHER hands the frozen set's profile name to Steps 2-3
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("frozen", ["proxmox", "baremetal"])
def test_s4_watcher_child_env_carries_frozen_profile(world, frozen):
    w = world[f"watcher_freeze_{frozen}"]
    cap = w["cap"]
    assert cap is not None, f"WATCHER driver wrote no capture: rc {w['rc']}\n{w['out']}"
    assert cap["frozen_profile"] == frozen, f"set frozen as {cap['frozen_profile']}, expected {frozen}"
    got = {(c["step"], c["phase"]): c for c in cap["captured"]}
    for key in ((2, "freeze"), (2, "after_edit"), (3, "after_edit")):
        assert key in got, (f"Step {key[0]} child ({key[1]}) never reached Popen: {cap['steps']}\n"
                            f"{w['out']}")
        val = got[key]["added"].get(PROFILE_ENV_VAR)
        when = ("first step, the freeze" if key[1] == "freeze"
                else f"map default edited to {w['edited_to']} after the freeze")
        assert val == frozen, (f"Step {key[0]} child ({when}): {PROFILE_ENV_VAR}={val!r}, "
                               f"expected the frozen profile {frozen!r}. WATCHER added: "
                               f"{ {k: v for k, v in got[key]['added'].items() if k != 'PYTHONUNBUFFERED'} }")


@pytest.mark.parametrize("name", ["s3_watcher_env", "s2_watcher_env"])
def test_s4_child_with_watcher_env_reaches_frozen_endpoints(world, name):
    """The env WATCHER added (frozen proxmox) given to a real Step 2/3 whose map now says
    baremetal: the child reaches the proxmox endpoints, not the map's current default."""
    r = world[name]
    want, other = _resolved_remote("proxmox"), _resolved_remote("baremetal")
    used = _all_ips(r)
    assert used, f"{name}: no remote address used\n{r.tail()}"
    assert not (used & other), (f"{name}: frozen proxmox, map edited to baremetal after the freeze; the "
                                f"child reached {sorted(used & other)} (map/raw addresses)")
    assert used <= want, f"{name}: outside the frozen set: {sorted(used - want)}"


# --------------------------------------------------------------------------------------------
# S5: localhost job path still under the configured tree after mapping -> rc 2 unless overridden
# --------------------------------------------------------------------------------------------
def test_s5_unmapped_configured_tree_path_refused(world):
    r = world["s5_refuse"]
    ran = r.workers()
    assert not ran, (f"the localhost job ran although its chunk path resolves into the configured "
                     f"tree {r.cfg_tree}: {ran}; exit {r.exit}\n{r.tail()}")
    assert r.exit == S5_REFUSE_RC, f"exit {r.exit}, expected {S5_REFUSE_RC}\n{r.tail()}"
    after = sorted(str(p.relative_to(r.cfg_tree)) for p in r.cfg_tree.rglob("*"))
    assert after == r.cfg_snapshot_before, f"configured tree written: {sorted(set(after) - set(r.cfg_snapshot_before))}"


def test_s5_override_flag_lets_the_run_proceed(world):
    r = world["s5_override"]
    assert r.exit == 0, f"with {LOCAL_PATH_OVERRIDE_FLAG}: exit {r.exit}\n{r.tail()}"
    ran = r.workers()
    assert len(ran) == 1, f"with {LOCAL_PATH_OVERRIDE_FLAG} the job should run once: {ran}\n{r.tail()}"


def test_s5_guard_correct_paths_not_refused(world):
    """Guard (expected green at start): job paths written against the configured tree string
    are mapped to the launch tree and run there; no refusal."""
    r = world["s5_guard_good_paths"]
    assert r.exit == 0, f"exit {r.exit}\n{r.tail()}"
    ran = r.workers()
    assert len(ran) == 1 and ran[0]["chunk"].startswith(str(r.tree) + os.sep), (ran, r.tail())


# --------------------------------------------------------------------------------------------
# S6: one run, one profile, across preload, dispatch, push and collection
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["s3_auto_proxmox", "s2_auto_proxmox"])
def test_s6_every_address_path_uses_one_profile(world, name):
    r = world[name]
    want = _resolved_remote("proxmox")
    cats = _by_cat(r)
    assert cats, f"{name}: no remote address used\n{r.tail()}"
    mixed = {c: sorted(ips - want) for c, ips in cats.items() if ips - want}
    assert not mixed, f"{name}: paths outside the proxmox set: {mixed} (all paths: { {c: sorted(v) for c, v in cats.items()} })"
    for c in ("ramdisk", "dispatch", "push", "collect"):
        got = cats.get(c, set())
        assert want <= got, f"{name}: {c} did not reach {sorted(want - got)} (got {sorted(got)})"


# --------------------------------------------------------------------------------------------
# S7: ROCm env on rig jobs at the translated addresses
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["s3_auto_proxmox", "s2_auto_proxmox"])
def test_s7_rig_jobs_at_translated_addresses_carry_rocm_env(world, name):
    r = world[name]
    want = _resolved_remote("proxmox")
    names = _rocm_env_names()
    jobs = [e for e in r.net() if e["tool"] == "ssh" and "distributed_worker.py" in " ".join(e["argv"])]
    rig = [e for e in jobs if set(IPV4.findall(" ".join(e["argv"]))) & want]
    assert rig, f"{name}: no job dispatched to a translated (proxmox) rig endpoint {sorted(want)}"
    hit = {ip for e in rig for ip in IPV4.findall(" ".join(e["argv"])) if ip in want}
    assert hit == want, f"{name}: translated rigs without a job: {sorted(want - hit)}"
    missing = sorted({(IPV4.findall(" ".join(e["argv"]))[0], v) for e in rig for v in names
                      if f"{v}=" not in " ".join(e["argv"])})
    assert not missing, f"{name}: rig jobs missing ROCm variables: {missing[:8]}"


# --------------------------------------------------------------------------------------------
# Guards on the harness and the repository
# --------------------------------------------------------------------------------------------
def test_guard_no_config_written_and_isolation_held(world):
    for name, r in world.items():
        if not isinstance(r, Run):
            continue
        assert r.exit != 97 and "STEP23: bind check failed" not in r.stdout, f"{name}: bind check failed"
        assert r.cfg_after == r.cfg_before, f"{name}: its distributed_config.json was written"
    before, after = world["_repo"]
    assert before == after, "the repository's distributed_config.json or rig_profiles_config.json changed"
