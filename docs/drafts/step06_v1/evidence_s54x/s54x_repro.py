#!/usr/bin/env python3
"""s54x attack reproducer for the combined Step 2-3 batch (s50c). CPU only, no rig, no real ssh.

Usage (from the worktree root, torch venv):
    python3 -B docs/drafts/step06_v1/evidence_s54x/s54x_repro.py <case> [<case> ...]
Cases:
    ns          whole Step 2 / Step 3 scripts in `unshare -r -m -n` (fake ssh/scp, private /dev/shm,
                a temp tree bind-mounted over the configured localhost path), six runs at once:
                s3/s2_stale_samekey, s3/s2_optout_setid, s3/s2_down156
    cache       ramdisk_preload.sh source-time node list in nested bash shells (no ssh)
    race        two preloads of the same step on one host, private /dev/shm (`unshare -r -m`)
    ldpath      Step 2 first lines with LD_LIBRARY_PATH unset; which shells set it
    handdown    WatcherAgent._hand_down_rig_profile with no frozen set and an inherited stale id
    cost        sha256sum throughput on a 1 GiB file (the content check's per-node cost)
    misc        empty array under set -u; dispatch argv order; old worker flag parse
Results: docs/drafts/step06_v1/evidence_s54x/results/<case>.json. Sandboxes: logs/s54x/ (git-ignored).
Writes nothing in the main tree, /dev/shm/prng (only private tmpfs mounts) or any rig.
"""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
EVID = Path(__file__).resolve().parent
RES = EVID / "results"
SAND = REPO / "logs" / "s54x"
PY = sys.executable
RES.mkdir(parents=True, exist_ok=True)
SAND.mkdir(parents=True, exist_ok=True)


def save(name, obj):
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
    print(f"[s54x] wrote results/{name}.json")


def sh(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    return {"rc": p.returncode, "out": p.stdout[-6000:], "err": p.stderr[-4000:]}


def load_proof():
    spec = importlib.util.spec_from_file_location("s42t_proof", REPO / "tests" / "test_step23_auto_proof.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------
# a small sandbox tree for source-time cases: the four files the preload's resolve needs
# ------------------------------------------------------------------------------------------------
SRC_FILES = ("ramdisk_preload.sh", "step23_endpoints.py", "execution_set.py",
             "rig_profiles_config.json", "distributed_config.json")


def mini_tree(name):
    d = SAND / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for f in SRC_FILES:
        shutil.copy2(REPO / f, d / f)
    return d


def edit_map(tree, *, default=None, endpoint=None):
    f = tree / "rig_profiles_config.json"
    doc = json.loads(f.read_text())
    if default:
        doc["default_profile"] = default
    if endpoint:
        node_id, prof, value = endpoint
        for n in doc["nodes"]:
            if n["node_id"] == node_id:
                n["endpoints"][prof] = value
    f.write_text(json.dumps(doc, indent=2))


def clean_env(extra=None):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("TFM_", "_RAMDISK_", "STEP23_", "S54X_"))}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.update(extra or {})
    return env


# ------------------------------------------------------------------------------------------------
# case: cache (C1 key; items 2 and 6)
# ------------------------------------------------------------------------------------------------
PROBE = r'''
cd "$1"
source ./ramdisk_preload.sh >/dev/null 2>&1; rc=$?
echo "PRELOAD_RC=$rc"
echo "KEY=${_RAMDISK_NODES_KEY-<none>}"
echo "LIST=${CLUSTER_NODES[*]:-}"
echo "RESOLVER_NOW=$(python3 step23_endpoints.py hosts --config distributed_config.json 2>/dev/null | tr '\n' ' ')"
'''


def _parse(out):
    return dict(l.split("=", 1) for l in out.splitlines() if "=" in l and l.split("=", 1)[0].isupper())


def case_cache():
    res = {}
    probe = SAND / "probe.sh"
    probe.write_text(PROBE)

    # (a) same key, endpoint edited between a parent's source and a child's source
    t = mini_tree("cache_a")
    env = clean_env({"TFM_RIG_PROFILE": "proxmox"})
    parent = subprocess.run(["bash", "-c", f'source "{probe}" "{t}" >"{t}/parent.txt"; '
                             f'python3 -c "import json,sys; sys.path.insert(0,\\"{t}\\")" ; '
                             f'env | grep ^_RAMDISK_ > "{t}/exported.txt"'],
                            env=env, capture_output=True, text=True)
    exported = dict(l.split("=", 1) for l in (t / "exported.txt").read_text().splitlines() if "=" in l)
    edit_map(t, endpoint=("rrig6600", "proxmox", "192.168.3.123"))
    child_env = dict(env, **exported)
    child = subprocess.run(["bash", str(probe), str(t)], env=child_env, capture_output=True, text=True)
    res["a_same_key_endpoint_edited"] = {
        "parent": _parse((t / "parent.txt").read_text()), "exported_to_child": exported,
        "child": _parse(child.stdout), "child_rc": child.returncode}

    # (b) unpinned direct source (run_full_scoring.sh:16-17 style; no pin block): key "|" both
    #     times; map default flipped proxmox -> baremetal between parent and child
    t = mini_tree("cache_b")
    env = clean_env()
    subprocess.run(["bash", "-c", f'source "{probe}" "{t}" >"{t}/parent.txt"; '
                    f'env | grep ^_RAMDISK_ > "{t}/exported.txt"'], env=env, capture_output=True, text=True)
    exported = dict(l.split("=", 1) for l in (t / "exported.txt").read_text().splitlines() if "=" in l)
    edit_map(t, default="baremetal")
    child = subprocess.run(["bash", str(probe), str(t)], env=dict(env, **exported),
                           capture_output=True, text=True)
    res["b_unpinned_default_flipped"] = {
        "parent": _parse((t / "parent.txt").read_text()), "exported_to_child": exported,
        "child": _parse(child.stdout)}

    # (c) run_full_scoring.sh: its preload list vs its own chunk-push list (text cut :52-59)
    #     vs the coordinator.py it dispatches with (no frozen set in that process)
    t = mini_tree("cache_c")
    lines = (REPO / "run_full_scoring.sh").read_text().splitlines()
    remote_snip = "\n".join(lines[51:59])          # REMOTE_NODES=$(python3 -c " ... ")
    assert remote_snip.lstrip().startswith("REMOTE_NODES=$(python3 -c"), remote_snip[:60]
    script = (f'cd "{t}"\nexport RAMDISK_STEP_ID=3\nsource ramdisk_preload.sh\n'
              f'echo "PRELOAD_LIST=${{CLUSTER_NODES[*]}}"\n{remote_snip}\n'
              f'echo "CHUNK_PUSH_LIST=$(echo $REMOTE_NODES)"\n')
    p = subprocess.run(["bash", "-c", script], env=clean_env(), capture_output=True, text=True)
    res["c_run_full_scoring_split"] = {"rc": p.returncode, **_parse(p.stdout),
                                       "cut_lines": "run_full_scoring.sh:52-59",
                                       "coordinator_py_dispatch": "coordinator.py nodes from its config, "
                                       "re-pointed only if a set is frozen in that process (by reading)"}
    save("cache", res)


# ------------------------------------------------------------------------------------------------
# case: race (two preloads of the same step on one host)
# ------------------------------------------------------------------------------------------------
RACE = r'''
set -u
mount -t tmpfs s54xshm /dev/shm
A="$1"; B="$2"
export RAMDISK_STEP_ID=3 TFM_RIG_PROFILE=config
cd "$A"; source ./ramdisk_preload.sh >/dev/null
preload_ramdisk train_history.json holdout_history.json > "$A/preload.txt" 2>&1; echo "A_RC=$?"
echo "A_VERIFIED=$_RAMDISK_VERIFIED_NODES"
echo "A_WANT_TRAIN=$(sha256sum < "$A/train_history.json" | cut -c1-16)"
# run B (another tree, other bytes) loads the same step dir while A's jobs have not run yet
( cd "$B"; unset _RAMDISK_NODES_CACHED _RAMDISK_NODE_LIST _RAMDISK_NODES_KEY
  source ./ramdisk_preload.sh >/dev/null
  preload_ramdisk train_history.json holdout_history.json > "$B/preload.txt" 2>&1; echo "B_RC=$?" )
echo "B_WANT_TRAIN=$(sha256sum < "$B/train_history.json" | cut -c1-16)"
# what A's off jobs read: --train-history /dev/shm/prng/step3/train_history.json
# (generate_step3_scoring_jobs.py:240, :247)
echo "A_JOB_READS_TRAIN=$(sha256sum < /dev/shm/prng/step3/train_history.json | cut -c1-16)"
echo "A_STILL_VERIFIED=$_RAMDISK_VERIFIED_NODES"
'''


def case_race():
    a, b = mini_tree("race_A"), mini_tree("race_B")
    for t, seed in ((a, 37), (b, 41)):
        (t / "distributed_config.json").write_text(json.dumps({"nodes": [
            {"hostname": "localhost", "username": "michael", "gpu_count": 1, "gpu_type": "x",
             "script_path": str(t), "python_env": PY}]}))
        (t / "train_history.json").write_text(json.dumps([(i * seed) % 1000 for i in range(60)]))
        (t / "holdout_history.json").write_text(json.dumps([1, 2, 3]))
    s = SAND / "race.sh"
    s.write_text(RACE)
    p = subprocess.run(["unshare", "-r", "-m", "bash", str(s), str(a), str(b)],
                       env=clean_env(), capture_output=True, text=True)
    r = _parse(p.stdout)
    r.update({"rc": p.returncode, "stderr": p.stderr[-1500:],
              "A_preload": (a / "preload.txt").read_text(), "B_preload": (b / "preload.txt").read_text()})
    save("race", r)


# ------------------------------------------------------------------------------------------------
# case: ldpath (report section 5)
# ------------------------------------------------------------------------------------------------
def case_ldpath():
    res = {}
    head = "\n".join((REPO / "run_scorer_meta_optimizer.sh").read_text().splitlines()[:16])
    assert "set -euo pipefail" in head and "activate" in head.splitlines()[-1]
    f = SAND / "step2_head16.sh"
    f.write_text(head + '\necho "REACHED_LINE_17"\n')
    env = clean_env()
    env.pop("LD_LIBRARY_PATH", None)
    res["step2_lines_1_16_ld_unset"] = sh(["bash", str(f)], env=env)
    res["step2_lines_1_16_ld_set"] = sh(["bash", str(f)], env=clean_env({"LD_LIBRARY_PATH": "/x"}))
    res["step2_lines_1_16_ld_empty"] = sh(["bash", str(f)], env=clean_env({"LD_LIBRARY_PATH": ""}))
    base = {"HOME": os.environ["HOME"], "PATH": "/usr/bin:/bin", "USER": "michael"}
    probe = 'echo "LD=${LD_LIBRARY_PATH-UNSET}"'
    res["shell_noninteractive_bash_c"] = sh(["env", "-i", *[f"{k}={v}" for k, v in base.items()],
                                             "bash", "-c", probe])
    res["shell_login_noninteractive_bash_lc (su - michael -c, ssh host cmd)"] = sh(
        ["env", "-i", *[f"{k}={v}" for k, v in base.items()], "bash", "-lc", probe])
    res["shell_interactive_bash_ic (web terminal)"] = sh(
        ["env", "-i", *[f"{k}={v}" for k, v in base.items()], "bash", "-ic", probe], stdin=subprocess.DEVNULL)
    res["bashrc_guard_and_sets"] = sh(["/bin/grep", "-n", r"case \$- in\|\*) return;;\|LD_LIBRARY_PATH",
                                       os.path.expanduser("~/.bashrc")])
    res["activate_lines_70_71"] = sh(["sed", "-n", "70,71p", os.path.expanduser("~/venvs/torch/bin/activate")])
    res["head_at_HEAD_identical"] = (sh(["git", "-C", str(REPO), "show", "HEAD:run_scorer_meta_optimizer.sh"])
                                     ["out"].splitlines()[14:16] == head.splitlines()[14:16])
    save("ldpath", res)


# ------------------------------------------------------------------------------------------------
# case: handdown (s45f; WATCHER method with no frozen set)
# ------------------------------------------------------------------------------------------------
HANDDOWN = r'''
import json, sys, logging
sys.path.insert(0, sys.argv[1])
logging.basicConfig(level=logging.WARNING)
import execution_set
from agents.watcher_agent import WatcherAgent
out = {}
# 1. no frozen set (the peek returns None): inherited values pass through to the Step 2-3 child
execution_set._peek_execution_set = lambda: None
env = {"TFM_RIG_PROFILE": "config", "TFM_RIG_SET_ID": "stale" + "0" * 59}
r = WatcherAgent._hand_down_rig_profile(None, env, 3)
out["no_frozen_set"] = {"returned": r, "child_env": env}
# 2. a step outside 2-3 never calls the method; _run_step_streaming copies os.environ as is
out["steps_handed_down"] = "step in (2, 3) only (agents/watcher_agent.py:3157)"
print(json.dumps(out))
'''


def case_handdown():
    f = SAND / "handdown_driver.py"
    f.write_text(HANDDOWN)
    p = sh(["unshare", "-r", "-n", PY, str(f), str(REPO)], env=clean_env(), cwd=str(REPO))
    try:
        r = json.loads(p["out"].strip().splitlines()[-1])
    except Exception:
        r = {}
    r["raw"] = p
    save("handdown", r)


# ------------------------------------------------------------------------------------------------
# case: cost
# ------------------------------------------------------------------------------------------------
def case_cost():
    f = SAND / "one_gib.bin"
    with open(f, "wb") as fh:
        blk = os.urandom(1 << 20)
        for _ in range(1024):
            fh.write(blk)
    t0 = time.time()
    subprocess.run(["sha256sum", str(f)], capture_output=True, check=True)
    dt = time.time() - t0
    f.unlink()
    sizes = {p: (Path("/home/michael/distributed_prng_analysis") / p).stat().st_size
             for p in ("bidirectional_survivors_binary.npz", "train_history.json",
                       "holdout_history.json", "optimal_scorer_config.json")}
    save("cost", {"sha256sum_1GiB_seconds_vm101": round(dt, 3), "main_tree_source_sizes_bytes_read_only": sizes})


# ------------------------------------------------------------------------------------------------
# case: misc
# ------------------------------------------------------------------------------------------------
def case_misc():
    res = {}
    res["empty_array_set_u_bash"] = sh(["bash", "-c", 'set -euo pipefail; A=(); '
                                        'printf "<%s>" --preserve-paths --local-tree launch "${A[@]}"; echo'])
    res["bash_version"] = sh(["bash", "--version"])["out"].splitlines()[0]
    line = [l for l in (REPO / "run_scorer_meta_optimizer.sh").read_text().splitlines()
            if "--preserve-paths --local-tree launch" in l]
    res["dispatch_line"] = line
    # old (HEAD) worker: an unknown flag falls into `else: i += 1`
    old = sh(["git", "-C", str(REPO), "show", "HEAD:scorer_trial_worker.py"])["out"]
    res["head_worker_has_per_study_flag"] = "--per-study-results" in old
    m = re.search(r"\n(\s+)else:\n\s+i \+= 1\n", old)
    res["head_worker_unknown_arg_skipped"] = bool(m)
    save("misc", res)


# ------------------------------------------------------------------------------------------------
# case: ns (whole scripts)
# ------------------------------------------------------------------------------------------------
FAKE_NET = r'''#!{py}
import fcntl, json, os, sys
tool = os.path.basename(sys.argv[0])
log = os.environ.get("STEP23_NETLOG")
if log:
    with open(log, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps({{"tool": tool, "argv": sys.argv[1:]}}) + "\n")
if tool == "ssh" and "sha256sum -- " in sys.argv[-1]:
    host = [a for a in sys.argv[1:-1] if not a.startswith("-")][0].split("@")[-1]
    if host in os.environ.get("S54X_BAD_HOSTS", "").split():
        print("0" * 64 + "  stale_copy")       # this rig's copies do not match
        sys.exit(0)
    os.execvp("bash", ["bash", "-c", sys.argv[-1]])   # a rig holding the localhost copies
sys.exit(0)
'''


def case_ns():
    P = load_proof()
    root = SAND / "ns"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    template = root / "template"
    for f in P._tree_files():
        d = template / f
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / f, d, follow_symlinks=False)
    P._write(template / "full_scoring_worker.py", P.STUB_FULL_SCORING_WORKER, 0o755)
    P._write(template / "scorer_trial_worker.py", P.STUB_SCORER_TRIAL_WORKER, 0o755)
    bindir, pydir = root / "bin", root / "pydir"
    for tool in ("ssh", "scp"):
        P._write(bindir / tool, FAKE_NET.format(py=PY), 0o755)
    P._write(pydir / "sitecustomize.py", P.SITECUSTOMIZE)
    P._write(root / "ns_run.sh", P.NS_RUN, 0o755)

    step3 = ["bash", "run_step3_full_scoring.sh", "--survivors", "bidirectional_survivors_binary.npz",
             "--config", "optimal_scorer_config.json", "--train-history", "train_history.json",
             "--holdout-history", "holdout_history.json", "--chunk-size", "1"]
    step2 = ["bash", "run_scorer_meta_optimizer.sh", "4"]

    # the id WATCHER would hand down for the proxmox set of this tree (real helper, real resolver)
    t0 = P._make_tree(template, root / "id_tree")
    idp = sh([PY, "-c", "import sys; sys.path.insert(0,'.'); from step23_endpoints import "
              "resolve_for_steps23, handdown_set_id; print(handdown_set_id(resolve_for_steps23("
              "'proxmox', consumer='s54x')))"], cwd=str(t0), env=clean_env())
    set_id = idp["out"].strip().splitlines()[-1] if idp["rc"] == 0 else "f" * 64

    stale = {"TFM_RIG_PROFILE": "proxmox", "_RAMDISK_NODES_CACHED": "1",
             "_RAMDISK_NODE_LIST": "localhost 192.168.3.122 192.168.3.156 192.168.3.164",
             "_RAMDISK_NODES_KEY": "proxmox|"}
    plan = {
        "s3_stale_samekey": (3, step3, stale, ("rrig6600", "proxmox", "192.168.3.123")),
        "s2_stale_samekey": (2, step2, stale, ("rrig6600", "proxmox", "192.168.3.123")),
        "s3_optout_setid": (3, step3, {"TFM_RIG_PROFILE": "config", "TFM_RIG_SET_ID": set_id}, None),
        "s2_optout_setid": (2, step2, {"TFM_RIG_PROFILE": "config", "TFM_RIG_SET_ID": set_id}, None),
        "s3_down156": (3, step3, {"S54X_BAD_HOSTS": "192.168.3.156"}, None),
        "s2_down156": (2, step2, {"S54X_BAD_HOSTS": "192.168.3.156"}, None),
    }
    procs, runs = {}, {}
    t_start = time.strftime("%H:%M:%S")
    for name, (step, cmd, extra, ep) in plan.items():
        r = P.Run(name, root / name)
        r.base.mkdir()
        t = r.tree = P._make_tree(template, r.base / "tree")
        P._step3_inputs(t)
        if step == 2:
            P._write(t / "generate_scorer_jobs.py", P.STUB_GENERATE_SCORER_JOBS, 0o755)
            P._write(t / "utils" / "step2_input_check.py", P.STUB_STEP2_INPUT_CHECK)
        P._set_profile(t, "proxmox")
        if ep:
            edit_map(t, endpoint=ep)
        env = P._base_env(r, bindir, pydir, extra)
        full = ["unshare", "-r", "-m", "-n", "bash", str(root / "ns_run.sh"),
                str(t), P.CONFIGURED_PATH, P.CONFIGURED_PATH] + cmd
        procs[name] = subprocess.Popen(full, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
        runs[name] = r
    P._wait_all(procs, runs)
    t_end = time.strftime("%H:%M:%S")
    out = {"start": t_start, "end": t_end, "handed_down_set_id": set_id}
    for name, r in runs.items():
        m = re.findall(r"STEP23_EXIT=(\d+)", r.stdout)
        cats = {}
        for c, ip in P._classify(r.net()):
            cats.setdefault(c, set()).add(ip)
        ssh_per_host = {}
        for e in r.net():
            if e["tool"] in ("ssh", "scp"):
                for ip in set(P.IPV4.findall(" ".join(e["argv"]))):
                    k = f'{e["tool"]}:{ip}'
                    ssh_per_host[k] = ssh_per_host.get(k, 0) + 1
        (r.base / "stdout.txt").write_text(r.stdout)
        coord_cfg = None
        for cand in ("step3_dispatch_nodes.json", "step2_dispatch_nodes.json"):
            if (r.tree / cand).exists():
                coord_cfg = {cand: [n["hostname"] for n in json.loads((r.tree / cand).read_text())["nodes"]]}
        out[name] = {
            "exit": int(m[-1]) if m else None,
            "by_category": {c: sorted(v) for c, v in sorted(cats.items())},
            "net_calls_per_host": dict(sorted(ssh_per_host.items())),
            "dispatch_config_written": coord_cfg,
            "workers_local": len(r.workers()),
            "key_lines": [l for l in r.stdout.splitlines()
                          if re.search(r"ERROR|WARNING|Execution set|pinned|→ |← |Refused|dispatch nodes|"
                                       r"Collected|Latest run|STEP23_EXIT|Ramdisk preload|Already loaded|Preloaded",
                                       l)][:80],
            "stdout_file": str((r.base / "stdout.txt").relative_to(REPO)),
            "stdout_sha256": hashlib.sha256(r.stdout.encode()).hexdigest(),
        }
    save("ns", out)


CASES = {"cache": case_cache, "race": case_race, "ldpath": case_ldpath, "handdown": case_handdown,
         "cost": case_cost, "misc": case_misc, "ns": case_ns}

if __name__ == "__main__":
    for c in sys.argv[1:] or CASES:
        CASES[c]()
