#!/usr/bin/env python3
"""s43x ATTACK reproducer for the s42a build (Steps 2-3 automatic addresses), 2026-12-02.

Usage (from the worktree root, torch venv, CPU only):
    python3 docs/drafts/step06_v1/evidence_s43x/s43x_repro.py --out logs/s43x/work [--case NAME ...]

Every case builds its own sandbox tree under --out from COPIES of the worktree's
step23_endpoints.py, execution_set.py, ramdisk_preload.sh, scripts_coordinator.py,
distributed_config.json and rig_profiles_config.json. ssh/scp are fakes on PATH that log argv
and exit 0. Every subprocess runs under `unshare -r -n` (no network). Nothing is written outside
--out. No GPU, no rig, no commit. Plumbing only: nothing here says anything about TFM hit rate.

Cases (each prints one JSON line per sub-case and writes <out>/<case>.json):
  tokens     opt-out / default token spellings through helper, pin block, coordinator
  broken     missing or broken map / resolver / helper through every consumer; the opt-out with no map
  handdown   real WatcherAgent._hand_down_rig_profile, then the map's proxmox ENDPOINT edited after the freeze
  w5b        W5b refusal against path forms: symlink, ./, //, relative ../, --opt=/abs, absolute script
  cache      ramdisk node cache inherited from the launching environment
  mapsrc     coordinator started by absolute path from another directory: which map each consumer reads
  rcpass     the real dispatch lines of each shell under its own set -e, coordinator rc 2
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
PY = sys.executable
FILES = ("step23_endpoints.py", "execution_set.py", "ramdisk_preload.sh", "scripts_coordinator.py",
         "distributed_config.json", "rig_profiles_config.json")
FAKE = """#!/bin/sh
printf '%s %s\\n' "$(basename "$0")" "$*" >> "$S43X_NETLOG"
exit 0
"""


def tree(root: Path, name: str) -> Path:
    t = root / name
    if t.exists():
        shutil.rmtree(t)
    t.mkdir(parents=True)
    for f in FILES:
        shutil.copy2(REPO / f, t / f)
    (t / "distributed_worker.py").write_text("# stub: marks a TFM tree for --local-tree\n")
    b = t / "_bin"
    b.mkdir()
    for tool in ("ssh", "scp"):
        (b / tool).write_text(FAKE)
        (b / tool).chmod(0o755)
    return t


def env_for(t: Path, **extra):
    e = {k: v for k, v in os.environ.items()
         if k not in ("TFM_RIG_PROFILE", "_RAMDISK_NODES_CACHED", "_RAMDISK_CLUSTER_NODES")}
    e["PATH"] = f"{t / '_bin'}:{os.path.dirname(PY)}:{e.get('PATH', '')}"
    e["S43X_NETLOG"] = str(t / "netlog.txt")
    e["CUDA_VISIBLE_DEVICES"] = ""
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    for k, v in extra.items():
        if v is None:
            e.pop(k, None)
        else:
            e[k] = v
    return e


def run(cmd, t, env, cwd=None):
    r = subprocess.run(["unshare", "-r", "-n"] + list(cmd), cwd=cwd or t, env=env,
                       capture_output=True, text=True, timeout=300)
    return r


def netlog(t: Path):
    p = t / "netlog.txt"
    out = p.read_text().splitlines() if p.exists() else []
    if p.exists():
        p.unlink()
    return out


def pin_block(script: str) -> str:
    lines = (REPO / script).read_text().splitlines()
    a = next(i for i, l in enumerate(lines) if "[s38f W4] BEGIN pin" in l)
    b = next(i for i, l in enumerate(lines) if "[s38f W4] END pin" in l)
    return "\n".join(lines[a:b + 1])


def collection_block() -> str:
    lines = (REPO / "run_scorer_meta_optimizer.sh").read_text().splitlines()
    a = next(i for i, l in enumerate(lines) if l.startswith("if os.environ.get('TFM_RIG_PROFILE'"))
    b = next(i for i in range(a, len(lines)) if "sys.exit(EXIT_COLLECTION_FAILED)" in lines[i])
    return "import os, sys\nEXIT_COLLECTION_FAILED = 4\n" + "\n".join(lines[a:b + 1]) + "\nprint('COLLECTION_FREEZE_OK')\n"


def jobs_remote(t: Path):
    """Two Step 3 style jobs; the coordinator dry run assigns them across the fleet."""
    base = json.loads((t / "distributed_config.json").read_text())["nodes"][0]["script_path"]
    jobs = [{"job_id": f"j{i}", "script": "full_scoring_worker.py",
             "args": ["--seeds-file", f"{base}/scoring_chunks/c{i}.json",
                      "--output-file", f"{base}/full_scoring_results/chunk_{i:04d}.json"],
             "expected_output": f"{base}/full_scoring_results/chunk_{i:04d}.json"} for i in range(4)]
    (t / "jobs.json").write_text(json.dumps(jobs))


def ips(text: str):
    import re
    return sorted(set(re.findall(r"192\.168\.\d+\.\d+", text)))


def emit(res, case, **kw):
    kw["case"] = case
    print(json.dumps(kw), flush=True)
    res.append(kw)


# ------------------------------------------------------------------------------------- tokens
def case_tokens(root: Path, res):
    t = tree(root, "tokens")
    pin3 = pin_block("run_step3_full_scoring.sh")
    for label, val in (("unset", None), ("config", "config"), ("lead_space", " config"),
                       ("trail_space", "config "), ("upper", "CONFIG"), ("default", "default"),
                       ("empty", ""), ("baremetal", "baremetal")):
        e = env_for(t, TFM_RIG_PROFILE=val)
        h = run([PY, "step23_endpoints.py", "remote-hosts"], t, e)
        p = run(["bash", "-c", f"set -e\n{pin3}\necho \"PINNED=[${{TFM_RIG_PROFILE:-}}]\"\n"
                 "source ./ramdisk_preload.sh\necho \"PRELOAD=${CLUSTER_NODES[*]}\""], t, e)
        c = run([PY, "scripts_coordinator.py", "--jobs-file", "jobs.json", "--dry-run"], t, e) \
            if (t / "jobs.json").exists() or jobs_remote(t) is None else None
        emit(res, "tokens", sub=label, value=val,
             helper_rc=h.returncode, helper_hosts=h.stdout.split(), helper_err=h.stderr.strip()[-160:],
             pin_rc=p.returncode, pin_out=[l for l in p.stdout.splitlines() if l.startswith(("PINNED", "PRELOAD", "[INFO]"))],
             coord_rc=c.returncode, coord_ips=ips(c.stdout), net=netlog(t))


# ------------------------------------------------------------------------------------- broken
def case_broken(root: Path, res):
    variants = {
        "nomap": lambda t: (t / "rig_profiles_config.json").unlink(),
        "badjson": lambda t: (t / "rig_profiles_config.json").write_text("{ not json"),
        "unknown_default": lambda t: _edit_map(t, lambda m: m.update(default_profile="pve")),
        "map_shape": lambda t: _edit_map(t, lambda m: [n.pop("endpoints") for n in m["nodes"][1:2]]),
        "resolver_missing": lambda t: (t / "execution_set.py").unlink(),
        "resolver_syntax": lambda t: (t / "execution_set.py").write_text("def broken(:\n"),
        "resolver_raises": lambda t: (t / "execution_set.py").write_text(
            (REPO / "execution_set.py").read_text()
            + "\n_orig = resolve_execution_set\n"
              "def resolve_execution_set(**kw):\n    raise KeyError('s43x injected')\n"),
        "helper_missing": lambda t: (t / "step23_endpoints.py").unlink(),
    }
    coll = collection_block()
    for opt in (None, "config"):
        for name, breakit in variants.items():
            t = tree(root, f"broken_{name}_{opt or 'unset'}")
            jobs_remote(t)
            breakit(t)
            e = env_for(t, TFM_RIG_PROFILE=opt)
            out = {}
            r = run([PY, "step23_endpoints.py", "hosts"], t, e)
            out["helper"] = (r.returncode, r.stdout.split(), ("ERROR" in r.stderr))
            for s in ("run_step3_full_scoring.sh", "run_scorer_meta_optimizer.sh"):
                r = run(["bash", "-c", f"set -e\n{pin_block(s)}\necho REACHED"], t, e)
                out["pin_" + s[:9]] = (r.returncode, "REACHED" in r.stdout, "ERROR" in r.stderr + r.stdout)
            r = run(["bash", "-c", "set -e\nsource ./ramdisk_preload.sh\necho \"N=${CLUSTER_NODES[*]}\""], t, e)
            out["preload"] = (r.returncode, [l for l in r.stdout.splitlines() if l.startswith("N=")],
                              "ERROR" in r.stdout + r.stderr)
            r = run([PY, "scripts_coordinator.py", "--jobs-file", "jobs.json", "--dry-run"], t, e)
            out["coordinator"] = (r.returncode, ips(r.stdout), "ERROR" in r.stdout + r.stderr,
                                  (r.stdout + r.stderr).strip().splitlines()[-1:] if r.returncode else [])
            r = run([PY, "-c", coll], t, e)
            out["collection_freeze"] = (r.returncode, "COLLECTION_FREEZE_OK" in r.stdout, "ERROR" in r.stdout)
            emit(res, "broken", sub=name, value=opt, net=netlog(t), **out)


def _edit_map(t: Path, fn):
    p = t / "rig_profiles_config.json"
    m = json.loads(p.read_text())
    fn(m)
    p.write_text(json.dumps(m, indent=2))


# ------------------------------------------------------------------------------------- handdown
HANDDOWN_DRIVER = r'''
import importlib.util, json, os, subprocess, sys, types
t = sys.argv[1]; repo = sys.argv[2]
os.chdir(t); sys.path.insert(0, t); sys.path.insert(1, repo); sys.path.insert(2, os.path.join(repo, "agents"))
import execution_set as X
frozen = X.freeze_execution_set(X.resolve_execution_set(
    backend="legacy", invoked_by="s43x", repo_root=t))
spec = importlib.util.spec_from_file_location("s43x_watcher", os.path.join(repo, "agents", "watcher_agent.py"))
W = importlib.util.module_from_spec(spec); spec.loader.exec_module(W)
agent = object.__new__(W.WatcherAgent)
env = {k: v for k, v in os.environ.items() if k != "TFM_RIG_PROFILE"}
handed = agent._hand_down_rig_profile(env, 3)
# AFTER the freeze: the operator edits the proxmox ENDPOINT of one rig (not default_profile)
p = os.path.join(t, "rig_profiles_config.json")
m = json.load(open(p))
for n in m["nodes"]:
    if n["node_id"] == "rrig6600":
        n["endpoints"]["proxmox"] = sys.argv[3]
json.dump(m, open(p, "w"), indent=2)
child = subprocess.run([sys.executable, "step23_endpoints.py", "remote-hosts"], env=env,
                       capture_output=True, text=True, cwd=t)
desc = subprocess.run([sys.executable, "step23_endpoints.py", "describe"], env=env,
                      capture_output=True, text=True, cwd=t)
print(json.dumps({"frozen_profile": frozen.rig_profile, "frozen_set_id": frozen.set_id()[:12],
                  "frozen_remote": [n.endpoint for n in frozen.nodes if not n.local],
                  "handed_down": handed, "child_env": env.get("TFM_RIG_PROFILE"),
                  "child_rc": child.returncode, "child_remote": child.stdout.split(),
                  "child_describe": desc.stdout.strip(), "child_err": child.stderr.strip()[-200:]}))
'''


def case_handdown(root: Path, res):
    # S43X_PROVISIONING=<path to a dataset_provisioning.json> copies it in (read only at the
    # source), so the resolver's cross-check of proxmox endpoints runs as on the live box.
    prov = os.environ.get("S43X_PROVISIONING")
    t = tree(root, "handdown" + ("_prov" if prov else ""))
    if prov:
        shutil.copy2(prov, t / "dataset_provisioning.json")
    drv = t / "_handdown_driver.py"
    drv.write_text(HANDDOWN_DRIVER)
    new_ep = "192.168.3.123"   # an address no profile uses: shows which file the child read
    r = run([PY, str(drv), str(t), str(REPO), new_ep], t, env_for(t))
    line = next((l for l in r.stdout.splitlines() if l.startswith("{")), None)
    d = json.loads(line) if line else {"rc": r.returncode, "err": r.stderr[-800:]}
    d["edited_endpoint"] = new_ep
    d["matches_frozen"] = ("child_remote" in d and d["child_remote"] == d["frozen_remote"])
    emit(res, "handdown", sub="proxmox_endpoint_edited_after_freeze" + ("+provisioning" if prov else ""), net=netlog(t), **d)


# ------------------------------------------------------------------------------------- w5b
W5B_DRIVER = r'''
import json, os, sys
sys.path.insert(0, os.getcwd())
import scripts_coordinator as S
c = S.ScriptsCoordinator(config_file="distributed_config.json", jobs_file="jobs.json",
                         dry_run=True, allow_unmapped_local_paths=True)
c.load_config(); c.load_jobs()
loc = next(n for n in c.nodes if n.is_localhost)
mapped = [[c._map_path_for_node(loc, a) for a in j.args] for j in c.jobs]
print(json.dumps({"effective": c.effective_local_tree, "tree": loc.script_path,
                  "mapped_args": mapped, "script": [j.script for j in c.jobs],
                  "hits": c._unmapped_localhost_paths()}))
'''


def case_w5b(root: Path, res):
    base = root / "w5b"
    if base.exists():
        shutil.rmtree(base)
    cfg = base / "cfgtree"
    (cfg / "scoring_chunks").mkdir(parents=True)
    (cfg / "distributed_worker.py").write_text("#\n")
    (base / "link").symlink_to(cfg)
    run_t = tree(base, "runtree")
    m = json.loads((run_t / "distributed_config.json").read_text())
    m["nodes"] = [dict(next(n for n in m["nodes"] if n["hostname"] == "localhost"), script_path=str(cfg))]
    (run_t / "distributed_config.json").write_text(json.dumps(m, indent=2))
    (run_t / "_w5b.py").write_text(W5B_DRIVER)
    C = str(cfg)
    forms = {
        "good": ["--seeds-file", f"{C}/scoring_chunks/c.json"],
        "symlink": ["--seeds-file", f"{base}/link/scoring_chunks/c.json"],
        "dot": ["--seeds-file", f"{C}/./scoring_chunks/c.json"],
        "dotdot_abs": ["--seeds-file", f"{run_t}/../cfgtree/scoring_chunks/c.json"],
        "double_slash": ["--seeds-file", f"/{C}/scoring_chunks/c.json"],
        "relative_up": ["--seeds-file", "../cfgtree/scoring_chunks/c.json"],
        "eq_form": [f"--seeds-file={C}/scoring_chunks/c.json"],
        "abs_script": ["--seeds-file", "scoring_chunks/c.json"],
    }
    for name, args in forms.items():
        job = {"job_id": "j0", "script": f"{C}/full_scoring_worker.py" if name == "abs_script" else "full_scoring_worker.py",
               "args": args + ["--output-file", f"{C}/full_scoring_results/chunk_0000.json"],
               "expected_output": f"{C}/full_scoring_results/chunk_0000.json"}
        (run_t / "jobs.json").write_text(json.dumps([job]))
        e = env_for(run_t, TFM_RIG_PROFILE="config")
        r = run([PY, "scripts_coordinator.py", "--jobs-file", "jobs.json", "--dry-run"], run_t, e)
        ro = run([PY, "scripts_coordinator.py", "--jobs-file", "jobs.json", "--dry-run",
                  "--allow-unmapped-local-paths"], run_t, e)
        d = run([PY, "_w5b.py"], run_t, e)
        info = json.loads(d.stdout.strip().splitlines()[-1]) if d.returncode == 0 else {"err": d.stderr[-400:]}
        a0 = info.get("mapped_args", [[None, None]])[0]
        seeds = next((x for x in a0 if x and "c.json" in x), None)
        reads = os.path.realpath(os.path.join(str(run_t), seeds.split("=", 1)[-1])) if seeds else None
        emit(res, "w5b", sub=name, rc=r.returncode, refused="Refused" in r.stdout,
             override_rc=ro.returncode, mapped_seeds_arg=seeds, worker_reads=reads,
             reads_configured_tree=bool(reads and reads.startswith(os.path.realpath(C) + "/")),
             script=info.get("script"), hits=info.get("hits"), net=netlog(run_t))


# ------------------------------------------------------------------------------------- cache
def case_cache(root: Path, res):
    t = tree(root, "cache")
    pin3 = pin_block("run_step3_full_scoring.sh")
    probe = (f"set -e\n{pin3}\nsource ./ramdisk_preload.sh\n"
             "echo \"PINNED=$TFM_RIG_PROFILE CN=${CLUSTER_NODES[*]}\"\n"
             "for n in \"${CLUSTER_NODES[@]}\"; do check_ramdisk_headroom \"$n\" >/dev/null || true; done\n")
    # (a) operator shell sourced the preload under the opt-out, then runs a default-follow child
    r = run(["bash", "-c", "export TFM_RIG_PROFILE=config\nsource ./ramdisk_preload.sh\n"
             "env -u TFM_RIG_PROFILE bash -c " + shlex.quote(probe)], t, env_for(t))
    emit(res, "cache", sub="sourced_parent_then_child", rc=r.returncode,
         out=[l for l in r.stdout.splitlines() if l.startswith("PINNED")], net=netlog(t))
    # (b) a launching environment that carries the cache as plain strings (a Python parent or a
    # hand `export`), stale bare-metal list, while the run resolves proxmox
    nodes = " ".join(["localhost"] + [n["hostname"] for n in json.loads(
        (t / "distributed_config.json").read_text())["nodes"] if n["hostname"] != "localhost"])
    r = run(["bash", "-c", probe], t, env_for(t, _RAMDISK_NODES_CACHED="1", _RAMDISK_CLUSTER_NODES=nodes))
    emit(res, "cache", sub="string_cache_in_env", rc=r.returncode,
         out=[l for l in r.stdout.splitlines() if l.startswith("PINNED")], net=netlog(t))
    r = run([PY, "step23_endpoints.py", "remote-hosts"], t, env_for(t))
    emit(res, "cache", sub="dispatch_would_use", hosts=r.stdout.split())


# ------------------------------------------------------------------------------------- mapsrc
def case_mapsrc(root: Path, res):
    code = tree(root, "mapsrc_code")              # map default: proxmox (committed)
    jobs_remote(code)
    rundir = tree(root, "mapsrc_run")             # a launch tree whose map says baremetal
    _edit_map(rundir, lambda m: m.update(default_profile="baremetal"))
    shutil.copy2(code / "jobs.json", rundir / "jobs.json")
    e = env_for(rundir)
    h = run([PY, str(code / "step23_endpoints.py"), "remote-hosts"], rundir, e)
    c = run([PY, str(code / "scripts_coordinator.py"), "--jobs-file", "jobs.json", "--dry-run"], rundir, e)
    emit(res, "mapsrc", sub="abs_code_from_run_dir", helper_hosts=h.stdout.split(),
         coordinator_ips=ips(c.stdout), coordinator_rc=c.returncode,
         coordinator_execset=[l.strip() for l in c.stdout.splitlines() if "Execution set" in l])
    (rundir / "rig_profiles_config.json").unlink()
    h = run([PY, str(code / "step23_endpoints.py"), "remote-hosts"], rundir, e)
    c = run([PY, str(code / "scripts_coordinator.py"), "--jobs-file", "jobs.json", "--dry-run"], rundir, e)
    emit(res, "mapsrc", sub="abs_code_run_dir_without_map", helper_rc=h.returncode,
         coordinator_rc=c.returncode, coordinator_ips=ips(c.stdout))


# ------------------------------------------------------------------------------------- rcpass
def _block(script, start_pat, end_pat):
    lines = (REPO / script).read_text().splitlines()
    a = next(i for i, l in enumerate(lines) if start_pat in l)
    b = next(i for i in range(a, len(lines)) if end_pat in lines[i])
    return "\n".join(lines[a:b + 1])


def case_rcpass(root: Path, res):
    """The REAL dispatch lines of each shell (cut from the script text, not retyped), run under
    the script's own error mode, with a coordinator that returns 2."""
    case_w5b(root, [])                                   # builds w5b/runtree with a localhost-only fleet
    t = root / "w5b" / "runtree"
    cfg = json.loads((t / "distributed_config.json").read_text())["nodes"][0]["script_path"]
    job = {"job_id": "j0", "script": "full_scoring_worker.py",
           "args": ["--seeds-file", f"{root}/w5b/link/scoring_chunks/c.json",
                    "--output-file", f"{cfg}/full_scoring_results/chunk_0000.json"],
           "expected_output": f"{cfg}/full_scoring_results/chunk_0000.json"}
    (t / "scoring_jobs.json").write_text(json.dumps([job]))
    s3 = _block("run_step3_full_scoring.sh", "# UPDATED: Use scripts_coordinator.py instead of coordinator.py",
                'scripts_coordinator.py --jobs-file scoring_jobs.json --config distributed_config.json')
    s3 += "\nfi"  # the else branch ends at the matched line
    r = run(["bash", "-c", f"set -e\nPYTHON_LOCAL={PY}\nSTEP2_APPLY=off\n{s3}\necho AFTER_DISPATCH"],
            t, env_for(t, TFM_RIG_PROFILE="config"))
    emit(res, "rcpass", sub="step3_w5b_refusal", rc=r.returncode, after="AFTER_DISPATCH" in r.stdout,
         error=[l for l in r.stdout.splitlines() if l.startswith("ERROR")][:1], block=s3.splitlines())
    s2 = _block("run_scorer_meta_optimizer.sh", "python3 scripts_coordinator.py \\", "--preserve-paths")
    (t / "scorer_jobs.json").write_text(json.dumps([]))
    r = run(["bash", "-c", f"set -euo pipefail\nset -e\n{s2}\necho AFTER_DISPATCH"], t,
            env_for(t, TFM_RIG_PROFILE="no_such_profile"))
    emit(res, "rcpass", sub="step2_unresolved_profile", rc=r.returncode, after="AFTER_DISPATCH" in r.stdout,
         error=[l for l in r.stdout.splitlines() if l.startswith("ERROR")][:1], block=s2.splitlines())


CASES = {"tokens": case_tokens, "broken": case_broken, "handdown": case_handdown,
         "w5b": case_w5b, "cache": case_cache, "mapsrc": case_mapsrc,
         "rcpass": case_rcpass}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--case", nargs="*", default=list(CASES))
    a = ap.parse_args()
    root = Path(a.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name in a.case:
        res = []
        CASES[name](root, res)
        (root / f"{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
