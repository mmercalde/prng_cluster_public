#!/usr/bin/env python3
"""s37x attack reproducers for the s36a Step 2-3 build (B16, O-6). CPU only, fake trees, no ssh.

Run from the worktree root that holds the s36a build, torch venv:
    python3 -B docs/drafts/step06_v1/attack_step23_repro.py <scratch dir under logs/>
Each case prints  CASE <id> <BREAK|WEAK|NOTE|OK> <observed>. Never touches the main tree:
every fixture node's script_path is inside the scratch dir.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path.cwd().resolve()
S = Path(sys.argv[1]).resolve()
assert str(S).startswith(str(REPO / "logs") + "/"), "scratch must be under <worktree>/logs/"
if S.exists():
    shutil.rmtree(S)
S.mkdir(parents=True)
PY = sys.executable
COPY = ["scripts_coordinator.py", "step23_endpoints.py", "execution_set.py",
        "rig_profiles_config.json", "ramdisk_preload.sh"]
RIGS = ["192.168.3.120", "192.168.3.154", "192.168.3.162"]


def out(case, label, msg):
    print(f"CASE {case} {label} {msg}", flush=True)


def cfg_doc(local_path, remote_path, extra=()):
    nodes = [{"hostname": "localhost", "username": "michael", "gpu_count": 2, "gpu_type": "RTX 3080 Ti",
              "script_path": str(local_path), "python_env": PY}]
    for h in list(RIGS) + list(extra):
        nodes.append({"hostname": h, "username": "michael", "gpu_count": 8, "gpu_type": "RX 6600 XT",
                      "script_path": str(remote_path), "python_env": "/home/michael/rocm_env/bin/python"})
    return {"nodes": nodes}


def make_tree(p, cfg):
    p.mkdir(parents=True)
    for f in COPY:
        shutil.copy2(REPO / f, p / f)
    # sourcing must never reach /dev/shm
    t = (p / "ramdisk_preload.sh").read_text().replace('RAMDISK_BASE="/dev/shm/prng"',
                                                       f'RAMDISK_BASE="{p}/_ramdisk"')
    (p / "ramdisk_preload.sh").write_text(t)
    (p / "distributed_worker.py").write_text("# stub\n")
    (p / "distributed_config.json").write_text(json.dumps(cfg, indent=1))
    return p


MAIN = S / "main"                       # stands for the configured main tree
REMOTE = "/home/michael/distributed_prng_analysis"   # remote script_path; never touched (string only)
make_tree(MAIN, cfg_doc(MAIN, REMOTE))
T = make_tree(S / "run", cfg_doc(MAIN, REMOTE))      # a run tree, config names MAIN for localhost

sys.path.insert(0, str(T))
os.chdir(T)
import scripts_coordinator as sc   # noqa: E402  (the build's copy inside T)


def job(base, i=0):
    return {"job_id": f"j{i}", "script": "full_scoring_worker.py",
            "args": ["--seeds-file", f"{base}/scoring_chunks/chunk_{i:04d}.json",
                     "--train-history", "/dev/shm/prng/step3/train_history.json",
                     "--output-file", f"{base}/full_scoring_results/chunk_{i:04d}.json"],
            "expected_output": f"{base}/full_scoring_results/chunk_{i:04d}.json", "timeout": 60}


def coord(cwd, jobs, **kw):
    jf = S / f"jobs_{time.time_ns()}.json"
    jf.write_text(json.dumps(jobs))
    here = os.getcwd()
    os.chdir(cwd)
    try:
        c = sc.ScriptsCoordinator(str(T / "distributed_config.json"), str(jf), **kw)
        c.load_config()
        c.load_jobs()
    finally:
        os.chdir(here)
    return c


def loc(c):
    return next(n for n in c.nodes if n.is_localhost)


def rem(c):
    return next(n for n in c.nodes if not n.is_localhost)


# ---------------- B16
# B1: auto from a directory that is not a tree (a sub-directory of the run tree): silent 'config'
sub = T / "logs_sub"
sub.mkdir()
c = coord(sub, [job(MAIN)])
cmd = c._build_command(loc(c), c.jobs[0], 0)
out("B1", "WEAK" if f"cd '{MAIN}'" in cmd else "OK",
    f"auto from {sub.name}/: effective={c.effective_local_tree}; localhost cmd cd main={f'cd {chr(39)}{MAIN}' in cmd}; "
    f"banner would print Local tree: {loc(c).script_path.rstrip('/') != c.job_base}")

# B2: --job-base relative / not the string the jobs were written with -> nothing mapped, no warning
c = coord(T, [job(MAIN)], local_tree="launch", job_base=".")
cmd = c._build_command(loc(c), c.jobs[0], 0)
out("B2", "WEAK" if f"{MAIN}/scoring_chunks" in cmd else "OK",
    f"--job-base . : localhost cd run tree={f'cd {chr(39)}{T}' in cmd}; chunk read from main={f'{MAIN}/scoring_chunks' in cmd}")
LMAIN = S / "main_link"
LMAIN.symlink_to(MAIN)
c = coord(T, [job(LMAIN)], local_tree="launch", job_base=str(MAIN))
cmd = c._build_command(loc(c), c.jobs[0], 0)
out("B2b", "WEAK" if f"{LMAIN}/scoring_chunks" in cmd else "OK",
    f"jobs written via symlink {LMAIN.name}, job_base = its target: chunk still read via the link (main)="
    f"{f'{LMAIN}/scoring_chunks' in cmd}")

# B3: run tree nested under job_base; a path already inside the run tree is mapped twice
NEST_MAIN = make_tree(S / "nmain", cfg_doc(S / "nmain", REMOTE))
NT = make_tree(NEST_MAIN / "runs" / "T1", cfg_doc(NEST_MAIN, REMOTE))
c = sc.ScriptsCoordinator(str(NT / "distributed_config.json"), str(S / "x.json"), local_tree="launch")
here = os.getcwd(); os.chdir(NT)
try:
    c.load_config()
finally:
    os.chdir(here)
v_ok = f"{NEST_MAIN}/scoring_chunks/c.json"
v_in = f"{NT}/scoring_chunks/c.json"
m_ok, m_in = c._map_path_for_node(loc(c), v_ok), c._map_path_for_node(loc(c), v_in)
out("B3", "WEAK" if m_in != v_in else "OK",
    f"nested tree: base path -> {m_ok == v_in}; path already in run tree -> {m_in.replace(str(S), '<S>')}")

# B4: job_base that is a string prefix of another path
c = coord(T, [job(MAIN)], local_tree="launch")
v = f"{MAIN}2/scoring_chunks/c.json"
out("B4", "OK" if c._map_path_for_node(loc(c), v) == v else "BREAK",
    f"prefix path {Path(v).parent.parent.name}/... mapped={c._map_path_for_node(loc(c), v) != v}")

# B5: retry on localhost of a job first built for a remote node
c = coord(T, [job(MAIN)])
rc_ = c._build_command(rem(c), c.jobs[0], 0)
lc_ = c._build_command(loc(c), c.jobs[0], 0)
out("B5", "OK" if (f"{T}/scoring_chunks" in lc_ and f"{MAIN}/scoring_chunks" in rc_) else "BREAK",
    f"same Job object: remote keeps base path {f'{MAIN}/scoring_chunks' in rc_}; localhost retry gets run tree "
    f"{f'{T}/scoring_chunks' in lc_}; expected_output is run-relative "
    f"{not c.jobs[0].expected_output.startswith('/')} (checked under the node tree)")

# B6: symlinked run tree
LT = S / "run_link"
LT.symlink_to(T)
c = coord(LT, [job(MAIN)])
lc_ = c._build_command(loc(c), c.jobs[0], 0)
out("B6", "OK" if f"cd '{T}'" in lc_ else "BREAK",
    f"started via symlink: localhost tree = resolved target {loc(c).script_path == str(T)}")

# B7: --preserve-paths: auto -> config; explicit launch moves cwd but not a worker that writes under $HOME
c = coord(T, [job(MAIN)], preserve_paths=True)
c2 = coord(T, [job(MAIN)], preserve_paths=True, local_tree="launch")
out("B7", "NOTE", f"preserve auto={c.effective_local_tree}; preserve+launch={c2.effective_local_tree} "
    f"(expected_output relative: {not c2.jobs[0].expected_output.startswith('/')})")

# B8: two runs at once
a = sc.ScriptsCoordinator(str(T / "distributed_config.json"), "x")
b = sc.ScriptsCoordinator(str(T / "distributed_config.json"), "x")
out("B8", "NOTE" if a.run_id == b.run_id else "OK",
    f"two coordinators in one second: run_id equal={a.run_id == b.run_id} (remote output dir and job_<id>.json "
    f"in the remote cwd are then shared)")

# B9: a remote node whose script_path equals the launch tree
cfg9 = cfg_doc(MAIN, T)
(S / "cfg9.json").write_text(json.dumps(cfg9))
jf = S / "j9.json"; jf.write_text(json.dumps([job(MAIN)]))
here = os.getcwd(); os.chdir(T)
try:
    c = sc.ScriptsCoordinator(str(S / "cfg9.json"), str(jf)); c.load_config(); c.load_jobs()
finally:
    os.chdir(here)
rc_ = c._build_command(rem(c), c.jobs[0], 0)
out("B9", "NOTE", f"remote script_path = run tree: remote cd run tree {f'cd {chr(39)}{T}' in rc_}; remote args keep "
    f"base {f'{MAIN}/scoring_chunks' in rc_} (as HEAD: remote paths are never mapped)")


# ---------------- O-6
def ep(what, cwd, env_extra=None, cfg="distributed_config.json"):
    env = dict(os.environ)
    env.pop("TFM_RIG_PROFILE", None)
    env.pop("_RAMDISK_NODES_CACHED", None)
    env.pop("_RAMDISK_CLUSTER_NODES", None)
    env.update(env_extra or {})
    p = subprocess.run([PY, "step23_endpoints.py", what, "--config", cfg], cwd=cwd, env=env,
                       capture_output=True, text=True)
    return p.returncode, p.stdout.split(), p.stderr.strip()[-200:]


# O1: the ramdisk node cache from a shell that sourced ramdisk_preload.sh without the variable
script = (f'cd "{T}"; source ramdisk_preload.sh; '
          f'TFM_RIG_PROFILE=default bash -c \'source ramdisk_preload.sh; echo "$TFM_RIG_PROFILE|${{CLUSTER_NODES[*]}}"\'')
env = {k: v for k, v in os.environ.items() if not k.startswith("_RAMDISK") and k != "TFM_RIG_PROFILE"}
p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)
nodes = p.stdout.strip().split("|")[-1].split()
out("O1", "BREAK" if set(RIGS) & set(nodes) else ("NOTE" if not nodes else "OK"),
    f"owner shell sourced ramdisk_preload.sh (e.g. for clear_ramdisk), then TFM_RIG_PROFILE=default child: "
    f"CLUSTER_NODES={nodes}; rc {p.returncode} (bash does not export arrays: the child inherits "
    f"_RAMDISK_NODES_CACHED=1 and no node list; same at HEAD)")
fresh = ep("hosts", T, {"TFM_RIG_PROFILE": "default"})
out("O1b", "NOTE", f"same tree, no cache: hosts={fresh[1]}")

# O2: default_profile flipped between two consumers of one run (no set id is handed down)
r1 = ep("remote-hosts", T, {"TFM_RIG_PROFILE": "default"})
mp = json.loads((T / "rig_profiles_config.json").read_text())
mp["default_profile"] = "baremetal" if mp["default_profile"] == "proxmox" else "proxmox"
(T / "rig_profiles_config.json").write_text(json.dumps(mp, indent=1))
r2 = ep("remote-hosts", T, {"TFM_RIG_PROFILE": "default"})
shutil.copy2(REPO / "rig_profiles_config.json", T / "rig_profiles_config.json")
out("O2", "WEAK" if r1[1] != r2[1] else "OK",
    f"Phase 2 resolve {r1[1]} then map edited, Phase 3/4 resolve {r2[1]}; both rc 0={r1[0] == r2[0] == 0}")

# O3: a node in distributed_config.json and not in the profile map
X = make_tree(S / "xnode", cfg_doc(S / "xnode", REMOTE, extra=["192.168.3.200"]))
u = ep("hosts", X)
s_ = ep("hosts", X, {"TFM_RIG_PROFILE": "default"})
out("O3", "WEAK" if ("192.168.3.200" in u[1] and "192.168.3.200" not in s_[1] and s_[0] == 0) else "NOTE",
    f"unset {u[1]}; set rc {s_[0]} {s_[1]} (dropped silently)")

# O4: bad profile, and a map made invalid mid-run
bad = ep("hosts", T, {"TFM_RIG_PROFILE": "bogus"})
out("O4", "OK" if bad[0] == 2 and not bad[1] else "BREAK", f"bogus profile rc {bad[0]} stdout {bad[1]}")
p = subprocess.run(["bash", "-c", f'set -e; cd "{T}"; source ramdisk_preload.sh; echo SURVIVED'], capture_output=True,
                   text=True, env={**env, "TFM_RIG_PROFILE": "bogus"})
out("O4b", "OK" if "SURVIVED" not in p.stdout and p.returncode != 0 else "BREAK",
    f"ramdisk_preload.sh sourced under set -e (as both callers) with bogus profile: rc {p.returncode}, caller continued={'SURVIVED' in p.stdout}")

# O5: ROCm env for every node of a re-pointed set, and the item 4b dispatch subset
os.environ["TFM_RIG_PROFILE"] = "default"
from step23_endpoints import resolve_for_steps23, requested_profile   # noqa: E402
from execution_set import clear_execution_set                          # noqa: E402
clear_execution_set()
rs = resolve_for_steps23(requested_profile(), consumer="s37x", fleet_config_path=str(T / "distributed_config.json"),
                         repo_root=str(T))
sub_cfg = cfg_doc(MAIN, REMOTE)
sub_cfg["nodes"] = [n for n in sub_cfg["nodes"] if n["hostname"] != "192.168.3.154"]
(S / "sub.json").write_text(json.dumps(sub_cfg))
jf = S / "j5.json"; jf.write_text(json.dumps([job(MAIN)]))
c = sc.ScriptsCoordinator(str(S / "sub.json"), str(jf), resolved_set=rs)
here = os.getcwd(); os.chdir(T)
try:
    c.load_config(); c.load_jobs()
finally:
    os.chdir(here)
rig = [n for n in c.nodes if not n.is_localhost]
envs = {n.hostname: ("HSA_OVERRIDE_GFX_VERSION" in c._build_command(n, c.jobs[0], 1)) for n in rig}
out("O5", "OK" if rig and all(envs.values()) and not (set(RIGS) & {n.hostname for n in rig}) else "BREAK",
    f"subset without .154, profile {rs.rig_profile}: rig nodes {[(n.hostname, n.config_hostname) for n in rig]}; "
    f"ROCm env {envs}")
clear_execution_set()
os.environ.pop("TFM_RIG_PROFILE")
print("DONE", flush=True)
