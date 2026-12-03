"""B17 (s43b): Step 2 results and localhost worker code follow the launch tree, per study.

Recorded: docs/drafts/PLAN_STEP2_REPAIR_20261122.md F9 (the planned test: scratch HOME, no file
under ~/distributed_prng_analysis, results under the run root, a mutant restoring Path.home());
docs/drafts/item7_v1/RUNBOOK_STEP0_6_TEST_RUN_20261201.md:62, :430-436; map
MAP_B17_AND_RAMDISK_20261202.md (s42r) A1-A6. Owner rulings (main tree, read only):
OWNER_RULING_b17_ramdisk_same_batch_20261202.txt, OWNER_RULING_file_hash_policy_20261202.txt.

What is run (all real code unless named):
 E  run_scorer_meta_optimizer.sh end to end, VM101 alone, inside `unshare -r -m -n`: a private
    tmpfs on /dev/shm (so /dev/shm/prng is never touched), the real main tree bind-mounted over
    by a decoy (so it cannot be written), no network. Real: the shell, ramdisk_preload.sh,
    generate_scorer_jobs.py, scripts_coordinator.py, distributed_worker.py, scorer_trial_worker.py,
    coordinator.py collect_scorer_results, utils/step2_config.py. Stubbed (not the subject):
    utils/step2_input_check.py (needs a real Step 1 generation), ssh/scp (log only), and the
    localhost python_env is a wrapper that hides every GPU and blocks torch/cupy imports.
    The launch tree T differs from the configured localhost tree C (the config's script_path);
    C holds a worker file with other bytes, so a trial that ran C's code is told apart by hash.
 U  scorer_trial_worker.py run as a process (cwd = a node's tree), and the real
    MultiGPUCoordinator collector, for localhost and for a rig. The rig transport (paramiko)
    is replaced by a fake that maps the remote commands onto a local directory standing for the
    rig's tree, and refuses any path outside the test's own directory.
 P  the Step 2 shell's own collection block (cut verbatim from run_scorer_meta_optimizer.sh)
    in pin mode, over results written by the real worker.

Mutants: each one source change in a copy; each must turn its named check red for its reason.
CPU only. No GPU, no rig, no ssh, no write outside pytest's tmp_path. Never commits or pushes.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
RUN_TIMEOUT = 900
TRIALS = 3
SENTINEL = ".s43b_bind_sentinel"


def _configured_main():
    cfg = json.loads((REPO / "distributed_config.json").read_text())
    return next(n["script_path"] for n in cfg["nodes"] if n["hostname"] == "localhost")


MAIN = _configured_main()          # the real main tree path; bind-mounted over in E runs


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _userns_ok() -> bool:
    if not shutil.which("unshare"):
        return False
    return subprocess.run(["unshare", "-r", "-m", "-n", "true"], capture_output=True).returncode == 0


# ------------------------------------------------------------------------------------------
# Stubs and helpers
# ------------------------------------------------------------------------------------------
FAKE_NET_TOOL = r'''#!/bin/bash
echo "$(basename "$0") $*" >> "${S43B_NETLOG:-/dev/null}"
exit 0
'''

BLOCK_GPU_SITECUSTOMIZE = '''import sys
for _m in ("torch", "cupy", "cupyx", "pycuda"):
    sys.modules[_m] = None      # s43b test: no GPU library can load
'''

PYWRAP = '''#!/bin/bash
# s43b test python_env: every GPU hidden, torch/cupy blocked (sitecustomize), then the venv python
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES=""
export PYTHONPATH="{block}"
exec "{py}" "$@"
'''

STUB_INPUT_CHECK = r'''"""s43b test stub of utils.step2_input_check (needs a real Step 1 generation; not the subject)."""
import hashlib, json
h = hashlib.sha256(open("bidirectional_survivors_binary.npz", "rb").read()).hexdigest()
print(json.dumps({"generation_id": "s43b-test", "artifact_sha256": h, "sidecar_sha256": "0" * 64,
                  "row_count": 40, "run_id": "s43b-test", "npz_realpath": "stub", "copies_checked": []}))
'''

NS_RUN = r'''#!/bin/bash
# usage: ns_run.sh <decoy dir bound over the main tree> <main tree> <cwd> <cmd...>
set -e
mount --bind "$1" "$2"
mount -t tmpfs s43bshm /dev/shm
if [ ! -f "$2/{sentinel}" ]; then echo "S43B: bind check failed" >&2; exit 97; fi
cd "$3"; shift 3
set +e
"$@"
echo "S43B_EXIT=$?"
'''.replace("{sentinel}", SENTINEL)


def _tree_files():
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-co", "--exclude-standard", "-z"],
                         capture_output=True, check=True).stdout.decode().split("\0")
    skip = ("docs/", "tests/", "backups/", ".git/", "logs/")
    return [f for f in out if f and not f.startswith(skip) and (REPO / f).is_file()]


def _write(path: Path, text: str, mode: int = 0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        path.unlink()
    path.write_text(text)
    path.chmod(mode)


def _mutate(tree: Path, rel: str, old: str, new: str):
    f = tree / rel
    src = f.read_text()
    assert src.count(old) == 1, f"mutant anchor in {rel} found {src.count(old)} times: {old!r}"
    f.write_text(src.replace(old, new))


def _snapshot(root: Path) -> dict:
    snap = {}
    for p in sorted(root.rglob("*")):
        if "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(root))
        if p.is_symlink():
            snap[rel] = ("link", os.readlink(p))
        elif p.is_file():
            snap[rel] = ("file", sha(p))
        elif p.is_dir():
            snap[rel] = ("dir",)
    return snap


def _write_npz(path: Path, n: int = 40):
    import numpy as np
    rng = np.random.default_rng(7)
    np.savez(path, seeds=rng.integers(0, 2**32, size=n).astype(np.uint32),
             forward_matches=rng.random(n).astype(np.float32),
             reverse_matches=rng.random(n).astype(np.float32),
             bidirectional_count=np.ones(n, dtype=np.float32),
             intersection_ratio=np.zeros(n, dtype=np.float32),
             trial_number=np.ones(n, dtype=np.int32),
             skip_mode=np.ones(n, dtype=np.int32))


def _localhost_configs(tree: Path, script_path: Path, python_env: Path):
    """Fixture copies of both configs: localhost only (VM101 alone), script_path = C."""
    for name in ("distributed_config.json", "ml_coordinator_config.json"):
        cfg = json.loads((REPO / name).read_text())
        loc = dict(next(n for n in cfg["nodes"] if n["hostname"] == "localhost"))
        loc.update(script_path=str(script_path), python_env=str(python_env), gpu_count=1,
                   max_concurrent_script_jobs=1)
        cfg["nodes"] = [loc]
        (tree / name).write_text(json.dumps(cfg, indent=2))


# Mutants (file, old, new). The anchors are the s43b lines.
M_WORKER_HOME = ("scorer_trial_worker.py",
                 'results_dir = Path.cwd() / "scorer_trial_results" / study_name',
                 'results_dir = Path.home() / "distributed_prng_analysis" / "scorer_trial_results" / study_name')
M_WORKER_FLAT = ("scorer_trial_worker.py",
                 'results_dir = Path.cwd() / "scorer_trial_results" / study_name',
                 'results_dir = Path.cwd() / "scorer_trial_results"')
M_WORKER_NO_TRACE = ("scorer_trial_worker.py",
                     "        result.update(trace)    # [s43b]", "        pass    # [s43b]")
M_SHELL_NO_LAUNCH = ("run_scorer_meta_optimizer.sh",
                     "--preserve-paths --local-tree launch", "--preserve-paths")
M_COLLECT_LOCAL_FLAT = ("coordinator.py",
                        "local_path = local_path / study_name        # [s43b B17] this study only",
                        "local_path = local_path        # mutant: no study folder")
M_COLLECT_REMOTE_FLAT = ("coordinator.py",
                         "remote_path = f\"{node.script_path.rstrip('/')}/scorer_trial_results/{study_name}\"",
                         "remote_path = f\"{node.script_path.rstrip('/')}/scorer_trial_results\"")
M_PIN_NO_CHECK = ("run_scorer_meta_optimizer.sh",
                  "if local_ran - {worker_sha256}:", "if False:")


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("s43b_template")
    t = root / "tree"
    for f in _tree_files():
        d = t / f
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / f, d, follow_symlinks=False)
    return t


def _copy_tree(template: Path, dst: Path, *mutants) -> Path:
    shutil.copytree(template, dst, symlinks=True)
    for m in mutants:
        _mutate(dst, *m)
    return dst


# ------------------------------------------------------------------------------------------
# E: the Step 2 shell end to end, VM101 alone
# ------------------------------------------------------------------------------------------
class E2E:
    def __init__(self, base: Path):
        self.base = base
        self.T = base / "launch"          # the launch tree (a run tree)
        self.C = base / "configured"      # the config's localhost script_path
        self.home = base / "home"         # scratch HOME
        self.decoy = base / "main_decoy"  # bound over the real main tree
        self.netlog = base / "net.log"
        self.stdout = ""
        self.exit = None
        self.c_before = None
        self.c_after = None
        self.leftovers = {}


def _prepare_e2e(template: Path, base: Path, mutants=()) -> E2E:
    r = E2E(base)
    base.mkdir(parents=True)
    _copy_tree(template, r.T, *mutants)
    _copy_tree(template, r.C)
    # C's worker has other bytes: a trial that ran C's code shows another worker_sha256
    with open(r.C / "scorer_trial_worker.py", "a") as f:
        f.write("\n# s43b test: configured-tree copy (other bytes)\n")
    r.home.mkdir()
    r.decoy.mkdir()
    (r.decoy / SENTINEL).write_text("decoy")
    block = base / "block"
    _write(block / "sitecustomize.py", BLOCK_GPU_SITECUSTOMIZE)
    pywrap = base / "pywrap"
    _write(pywrap, PYWRAP.format(block=block, py=PY), 0o755)
    for tool in ("ssh", "scp"):
        _write(base / "bin" / tool, FAKE_NET_TOOL, 0o755)
    _write(base / "ns_run.sh", NS_RUN, 0o755)
    for t in (r.T, r.C):
        _localhost_configs(t, r.C, pywrap)
        _write(t / "utils" / "step2_input_check.py", STUB_INPUT_CHECK)
    _write_npz(r.T / "bidirectional_survivors_binary.npz")
    (r.T / "train_history.json").write_text(json.dumps([(i * 37) % 1000 for i in range(60)]))
    (r.T / "holdout_history.json").write_text(json.dumps([(i * 53) % 1000 for i in range(20)]))
    # an aborted run's leftovers, both layouts: before s43b (flat) and per study
    res = r.T / "scorer_trial_results"
    (res / "scorer_meta_opt_1000000000").mkdir(parents=True)
    stale = {"trial_id": 0, "params": {"optuna_trial_number": 0, "residue_mod_1": 999},
             "accuracy": 0.9, "status": "success"}
    for rel in ("trial_0000.json", "scorer_meta_opt_1000000000/trial_0000.json"):
        (res / rel).write_text(json.dumps(stale))
        r.leftovers[rel] = sha(res / rel)
    r.c_before = _snapshot(r.C)
    return r


def _launch_e2e(r: E2E):
    env = dict(os.environ)
    for k in ("VIRTUAL_ENV", "_RAMDISK_NODES_CACHED", "_RAMDISK_CLUSTER_NODES", "PYTHONPATH"):
        env.pop(k, None)
    env.update(HOME=str(r.home), TFM_RIG_PROFILE="config", CUDA_VISIBLE_DEVICES="",
               HIP_VISIBLE_DEVICES="", S43B_NETLOG=str(r.netlog),
               PATH=f"{r.base / 'bin'}:{Path(PY).parent}:/usr/bin:/bin")
    cmd = ["unshare", "-r", "-m", "-n", "bash", str(r.base / "ns_run.sh"), str(r.decoy), MAIN,
           str(r.T), "bash", "run_scorer_meta_optimizer.sh", str(TRIALS),
           "--step2-config-mode", "pin"]
    return subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


E2E_PLAN = {
    "base": (),
    "mut_worker_home": (M_WORKER_HOME,),
    "mut_shell_no_launch": (M_SHELL_NO_LAUNCH,),
    "mut_collect_local_flat": (M_COLLECT_LOCAL_FLAT,),
}


@pytest.fixture(scope="module")
def e2e(template, tmp_path_factory):
    if not _userns_ok():
        pytest.skip("needs unprivileged user+mount+net namespaces (unshare -rmn)")
    root = tmp_path_factory.mktemp("s43b_e2e")
    runs = {n: _prepare_e2e(template, root / n, m) for n, m in E2E_PLAN.items()}
    procs = {n: _launch_e2e(r) for n, r in runs.items()}

    def wait(n):
        try:
            out, _ = procs[n].communicate(timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired:
            procs[n].kill()
            out = procs[n].communicate()[0] + "\nS43B: TIMEOUT"
        runs[n].stdout = out

    ths = [threading.Thread(target=wait, args=(n,)) for n in procs]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    for n, r in runs.items():
        m = re.findall(r"S43B_EXIT=(\d+)", r.stdout)
        r.exit = int(m[-1]) if m else None
        r.c_after = _snapshot(r.C)
        (r.base / "stdout.txt").write_text(r.stdout)
    return runs


def _tail(r: E2E, n=30):
    return "\n".join(r.stdout.splitlines()[-n:])


def check_f9(r: E2E):
    """F9 + A5: no file under $HOME/distributed_prng_analysis, the configured tree untouched,
    the aborted run's leftovers untouched, exit 0, results collected from the launch tree's
    per-study folder, and the pin names the worker that ran on localhost (the launch tree's)."""
    assert r.exit not in (None, 97), f"run did not report an exit / bind failed\n{_tail(r)}"
    home_tree = r.home / "distributed_prng_analysis"
    written = sorted(str(p.relative_to(r.home)) for p in home_tree.rglob("*")) if home_tree.exists() else []
    assert not home_tree.exists(), f"written under HOME/distributed_prng_analysis: {written}"
    changed = sorted(set(r.c_before.items()) ^ set(r.c_after.items()))
    assert r.c_after == r.c_before, f"configured tree C changed (localhost ran there): {changed[:6]}"
    res = r.T / "scorer_trial_results"
    for rel, h in r.leftovers.items():
        assert (res / rel).is_file() and sha(res / rel) == h, f"aborted run's leftover touched: {rel}"
    assert r.exit == 0, f"exit {r.exit}\n{_tail(r)}"
    study = re.search(r"Study name: (\S+)", r.stdout).group(1)
    assert f"Collection: {TRIALS} of {TRIALS} trials accepted" in r.stdout, _tail(r)
    assert not (res / study).exists(), "this study's folder was not emptied by the collection"
    # the dispatcher ran localhost in the launch tree and its own file check (expected_output under
    # the node's tree, scripts_coordinator.py _check_output) found each result in this study's folder
    assert f"    node localhost: tree {r.T}\n" in r.stdout, "localhost did not run in the launch tree"
    for i in range(TRIALS):
        assert re.search(r'"success": true,\s+"node": "localhost",[^}]*"output_file": '
                         rf'"scorer_trial_results/{study}/trial_{i:04d}\.json"', r.stdout), (
            f"trial {i}: no localhost success record for scorer_trial_results/{study}/")
    pin = json.loads((r.T / "optimal_scorer_config.pin.json").read_text())
    prod = pin["producer"]
    t_sha, c_sha = sha(r.T / "scorer_trial_worker.py"), sha(r.C / "scorer_trial_worker.py")
    assert t_sha != c_sha
    assert prod["worker_sha256"] == t_sha, "pin worker_sha256 is not the launch tree's worker"
    assert prod["worker_sha256_by_host"] == {socket.gethostname(): [t_sha]}, (
        f"localhost trials ran {prod['worker_sha256_by_host']}; launch tree {t_sha}, configured {c_sha}")
    return study


def test_f9_step2_vm101_alone_follows_launch_tree(e2e):
    check_f9(e2e["base"])
    # nothing reached a rig or the network in this localhost-only run except the (fake) code push
    net = e2e["base"].netlog.read_text().splitlines() if e2e["base"].netlog.exists() else []
    assert all(l.startswith("scp ") for l in net), net


@pytest.mark.parametrize("name,why", [
    ("mut_worker_home", "written under HOME/distributed_prng_analysis"),
    ("mut_shell_no_launch", "configured tree C changed"),
    ("mut_collect_local_flat", "aborted run's leftover touched"),
])
def test_f9_mutants_turn_red(e2e, name, why):
    with pytest.raises(AssertionError) as ei:
        check_f9(e2e[name])
    assert why in str(ei.value), f"{name} red for another reason: {str(ei.value)[:400]}"
    print(f"[MUTANT RED] {name}: {str(ei.value).splitlines()[0][:300]}")


# ------------------------------------------------------------------------------------------
# U: real worker + real collector; two studies on one host; a rig; defaults; hash trace
# ------------------------------------------------------------------------------------------
U_DRIVER = r'''
import json, os, shutil, subprocess, sys, hashlib, socket
from pathlib import Path
spec = json.loads(sys.argv[1])
L, R, base, home = (Path(spec[k]) for k in ("L", "R", "base", "home"))
sys.path.insert(0, str(L))
os.chdir(L)
sys.argv = [sys.argv[0]]
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
from generate_scorer_jobs import define_search_space
from coordinator import MultiGPUCoordinator

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
env = dict(os.environ, HOME=str(home), CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="",
           PYTHONPATH=spec["block"])
npz = str(base / "s.npz")
params = {}
for study, seed in (("study_A", 1), ("study_B", 2)):
    s = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
    params[study] = []
    for i in range(2):
        p = define_search_space(s.ask(), sample_size=5000); p["optuna_trial_number"] = i
        params[study].append(p)
procs = []
for tree in (L, R):                           # both studies, same trial ids, same tree
    for study in ("study_A", "study_B"):
        for i in range(2):
            procs.append(subprocess.Popen(
                [sys.executable, "-B", str(tree / "scorer_trial_worker.py"), npz, "x", "y", str(i),
                 json.dumps(params[study][i]), "--optuna-study-name", study,
                 "--optuna-study-db", "sqlite:///unused.db", "--per-study-results"],
                cwd=tree, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
# default path (other callers): no flag -> HOME tree, flat
procs.append(subprocess.Popen(
    [sys.executable, "-B", str(L / "scorer_trial_worker.py"), npz, "x", "y", "7",
     json.dumps(params["study_A"][0]), "--optuna-study-name", "study_A"],
    cwd=base, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
rcs = [p.wait() for p in procs]

def listing(tree):
    d = tree / "scorer_trial_results"
    return sorted(str(p.relative_to(d)) for p in d.rglob("*.json"))

files_after_workers = {"L": listing(L), "R": listing(R),
                       "home": sorted(str(p.relative_to(home)) for p in home.rglob("*.json"))}
# an aborted run's leftover in the old flat layout, on both nodes
leftover = {"trial_id": 0, "params": {"optuna_trial_number": 0}, "accuracy": 0.5, "status": "success"}
for tree in (L, R):
    (tree / "scorer_trial_results").mkdir(exist_ok=True)
    (tree / "scorer_trial_results" / "trial_0000.json").write_text(json.dumps(leftover))

class FakeSFTP:
    def _ok(self, p):
        p = os.path.realpath(p)
        if not p.startswith(str(base) + os.sep):
            raise PermissionError(f"s43b fake sftp: outside the test dir: {p}")
        return p
    def get(self, src, dst): shutil.copyfile(self._ok(src), dst)
    def remove(self, p): os.remove(self._ok(p))
    def rmdir(self, p): os.rmdir(self._ok(p))
    def close(self): pass

class FakeOut:
    def __init__(self, b): self.b = b
    def read(self): return self.b

class FakeSSH:
    seen = []
    def exec_command(self, cmd):
        FakeSSH.seen.append(cmd)
        assert cmd.startswith("ls ") and cmd.endswith(" 2>/dev/null"), cmd
        pat = cmd[3:-len(" 2>/dev/null")]
        import glob
        hits = sorted(glob.glob(pat)) if os.path.realpath(pat).startswith(str(base) + os.sep) else []
        return None, FakeOut("\n".join(hits).encode()), FakeOut(b"")
    def open_sftp(self): return FakeSFTP()

class FakePool:
    def get_connection(self, host, user, password): return FakeSSH()
    def return_connection(self, host, ssh): pass

ml = json.loads((L / "ml_coordinator_config.json").read_text())
loc = dict(next(n for n in ml["nodes"] if n["hostname"] == "localhost"), script_path=str(L))
rig = dict(next(n for n in ml["nodes"] if n["hostname"] != "localhost"), hostname="rig-s43b-test",
           script_path=str(R))
(base / "coord_fleet.json").write_text(json.dumps(dict(ml, nodes=[loc, rig])))
(base / "coord_local.json").write_text(json.dumps(dict(ml, nodes=[loc])))

def collect(cfg, *a, **kw):
    c = MultiGPUCoordinator(str(base / cfg))
    c.ssh_pool = FakePool()
    try:
        return c.collect_scorer_results(*a, **kw)
    except Exception as e:
        return {"error": repr(e)}

out = {"rcs": rcs, "files_after_workers": files_after_workers, "params": params,
       "sha": {"L": sha(L / "scorer_trial_worker.py"), "R": sha(R / "scorer_trial_worker.py"),
               "npz": sha(npz)}, "npz": npz}
lres = str(L / "scorer_trial_results")
out["A"] = collect("coord_fleet.json", 4, study_name="study_A", local_results_dir=lres)
out["files_after_A"] = {"L": listing(L), "R": listing(R)}
out["B"] = collect("coord_fleet.json", 4, study_name="study_B", local_results_dir=lres)
out["files_after_B"] = {"L": listing(L), "R": listing(R)}
out["default"] = collect("coord_local.json", 1)
out["home_after_default"] = sorted(str(p.relative_to(home)) for p in home.rglob("*.json"))
out["bad_name"] = collect("coord_local.json", 1, study_name="../x", local_results_dir=lres)
out["ssh_cmds"] = FakeSSH.seen
print("S43B_U_REPORT " + json.dumps(out))
'''

U_PLAN = {
    "base": (),
    "mut_worker_flat": (M_WORKER_FLAT,),
    "mut_worker_no_trace": (M_WORKER_NO_TRACE,),
    "mut_collect_local_flat": (M_COLLECT_LOCAL_FLAT,),
    "mut_collect_remote_flat": (M_COLLECT_REMOTE_FLAT,),
}


@pytest.fixture(scope="module")
def ucol(template, tmp_path_factory):
    root = tmp_path_factory.mktemp("s43b_u")
    procs, bases = {}, {}
    for name, muts in U_PLAN.items():
        base = root / name
        base.mkdir()
        L = _copy_tree(template, base / "vm101_tree", *muts)
        R = _copy_tree(template, base / "rig_tree", *muts)
        (base / "home").mkdir()
        _write(base / "block" / "sitecustomize.py", BLOCK_GPU_SITECUSTOMIZE)
        _write_npz(base / "s.npz")
        spec = {"L": str(L), "R": str(R), "base": str(base), "home": str(base / "home"),
                "block": str(base / "block")}
        _write(base / "driver.py", U_DRIVER)
        env = dict(os.environ, HOME=str(base / "home"), CUDA_VISIBLE_DEVICES="",
                   HIP_VISIBLE_DEVICES="", PYTHONPATH=str(base / "block"))
        procs[name] = subprocess.Popen([PY, "-B", str(base / "driver.py"), json.dumps(spec)],
                                       cwd=L, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
        bases[name] = base
    out = {}
    for name, p in procs.items():
        so = p.communicate(timeout=RUN_TIMEOUT)[0]
        (bases[name] / "stdout.txt").write_text(so)
        m = re.search(r"^S43B_U_REPORT (.*)$", so, re.M)
        out[name] = json.loads(m.group(1)) if m else {"driver_failed": so[-3000:]}
    return out


def _ids(res, study_params):
    """(trial_id, params match this study) for each collected result."""
    return sorted((r["trial_id"], r["params"] == study_params[r["trial_id"]]
                   if r["trial_id"] < len(study_params) else False) for r in res)


def check_u_studies(u):
    """Two studies (same trial ids) in one tree, on VM101 and on a rig: each collection returns
    exactly its own study's results from each node and leaves the other study's and an aborted
    run's files alone."""
    assert "driver_failed" not in u, u.get("driver_failed")
    assert u["rcs"] == [0] * len(u["rcs"]), f"worker exits {u['rcs']}"
    for node in ("L", "R"):         # both studies' files existed side by side before collection
        assert u["files_after_workers"][node] == [
            "study_A/trial_0000.json", "study_A/trial_0001.json",
            "study_B/trial_0000.json", "study_B/trial_0001.json"], (
            f"collect study_A: wanted trials 0,1 written per study; {node} held "
            f"{u['files_after_workers'][node]}")
    for study, key, other in (("study_A", "A", "study_B"), ("study_B", "B", "study_A")):
        res = u[key]
        assert isinstance(res, list), f"collect {study} failed: {res}"
        ids = _ids(res, u["params"][study])
        assert ids == [(0, True), (0, True), (1, True), (1, True)], (
            f"collect {study}: wanted trials 0,1 from VM101 and from the rig, all this study's; got {ids}")
    assert u["files_after_A"]["L"] == ["study_B/trial_0000.json", "study_B/trial_0001.json",
                                       "trial_0000.json"], f"after A, VM101: {u['files_after_A']['L']}"
    assert u["files_after_A"]["R"] == ["study_B/trial_0000.json", "study_B/trial_0001.json",
                                       "trial_0000.json"], f"after A, rig: {u['files_after_A']['R']}"
    assert u["files_after_B"] == {"L": ["trial_0000.json"], "R": ["trial_0000.json"]}, (
        f"after B: {u['files_after_B']}")


def check_u_rig_tree(u):
    """The rig's results are read from the rig's own configured tree, this study's folder only."""
    cmds = u["ssh_cmds"]
    rig = [c for c in cmds if "rig_tree" in c]
    assert rig and all("/rig_tree/scorer_trial_results/study_" in c for c in rig), (
        f"rig listing commands: {cmds}")


def check_u_trace(u):
    """Each result records the sha256 of the worker file that ran and of the NPZ it read, and the
    collector returns them."""
    for key in ("A", "B"):
        for r in u[key]:
            assert r.get("worker_sha256") in (u["sha"]["L"], u["sha"]["R"]), (
                f"result without the worker hash: { {k: r.get(k) for k in ('trial_id', 'worker_sha256')} }")
            assert r.get("survivors_sha256") == u["sha"]["npz"] and r.get("survivors_path") == u["npz"]
            assert r.get("worker_path", "").endswith("/scorer_trial_worker.py")
        by_path = {r["worker_path"].rsplit("/", 2)[-2]: r["worker_sha256"] for r in u[key]}
        assert by_path == {"vm101_tree": u["sha"]["L"], "rig_tree": u["sha"]["R"]}, by_path


def check_u_default(u):
    """Other callers (no study_name, no flag): today's HOME-tree path, flat, unchanged."""
    assert u["files_after_workers"]["home"] == ["distributed_prng_analysis/scorer_trial_results/trial_0007.json"]
    d = u["default"]
    assert isinstance(d, list) and [r["trial_id"] for r in d] == [7], d
    assert u["home_after_default"] == [], u["home_after_default"]
    assert "ValueError" in str(u["bad_name"]), u["bad_name"]


def test_u_two_studies_one_host_and_rig_do_not_collide(ucol):
    check_u_studies(ucol["base"])


def test_u_rig_results_stay_in_rig_tree(ucol):
    check_u_rig_tree(ucol["base"])


def test_u_trace_by_hash(ucol):
    check_u_trace(ucol["base"])


def test_u_default_callers_unchanged(ucol):
    check_u_default(ucol["base"])


@pytest.mark.parametrize("name,check,why", [
    ("mut_worker_flat", check_u_studies, "collect study_A: wanted trials 0,1"),
    ("mut_worker_no_trace", check_u_trace, "result without the worker hash"),
    ("mut_collect_local_flat", check_u_studies, "collect study_A: wanted trials 0,1"),
    ("mut_collect_remote_flat", check_u_rig_tree, "rig listing commands"),
])
def test_u_mutants_turn_red(ucol, name, check, why):
    with pytest.raises(AssertionError) as ei:
        check(ucol[name])
    assert why in str(ei.value), f"{name} red for another reason: {str(ei.value)[:400]}"
    print(f"[MUTANT RED] {name}: {str(ei.value).splitlines()[0][:300]}")


# ------------------------------------------------------------------------------------------
# P: pin mode, the shell's collection block, worker hash per host (A5)
# ------------------------------------------------------------------------------------------
def _collection_block(shell: Path) -> str:
    src = shell.read_text()
    start = src.index('"$STEP2_CONFIG_MODE" <<\'PYEOF\'\n') + len('"$STEP2_CONFIG_MODE" <<\'PYEOF\'\n')
    return src[start:src.index("\nPYEOF\n", start)]


def _run_pin(template: Path, base: Path, tamper: str, mutants=()):
    """Real generator (study + jobs), real worker per job (cwd = the tree, as the coordinator's
    cd), then the shell's collection block in pin mode. tamper: none | local | rig."""
    T = _copy_tree(template, base / "tree", *mutants)
    _write(base / "block" / "sitecustomize.py", BLOCK_GPU_SITECUSTOMIZE)
    _localhost_configs(T, T, Path(PY))
    _write_npz(T / "s.npz")
    (T / "th.json").write_text("[1, 2, 3]")
    (T / "hh.json").write_text("[4, 5]")
    env = dict(os.environ, HOME=str(base / "home"), TFM_RIG_PROFILE="config",
               CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", PYTHONPATH=str(base / "block"))
    study, db = "scorer_meta_opt_s43b", "sqlite:///./optuna_studies/scorer_meta_opt_s43b.db"
    subprocess.run([PY, "-B", "generate_scorer_jobs.py", "--trials", "2", "--survivors", "s.npz",
                    "--train-history", "th.json", "--holdout-history", "hh.json",
                    "--study-name", study, "--study-db", db, "--sample-size", "5000"],
                   cwd=T, env=env, check=True, capture_output=True)
    jobs = json.loads((T / "scorer_jobs.json").read_text())
    ps = [subprocess.Popen([PY, "-B", "scorer_trial_worker.py", str(T / "s.npz")] + j["args"][1:]
                           + ["--per-study-results"], cwd=T, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for j in jobs]
    assert [p.wait() for p in ps] == [0, 0]
    rdir = T / "scorer_trial_results" / study
    if tamper != "none":
        f = rdir / "trial_0001.json"
        d = json.loads(f.read_text())
        d["worker_sha256"] = "f" * 64          # this trial ran another worker file
        if tamper == "rig":
            d["hostname"] = "rig-s43b-test"
        f.write_text(json.dumps(d))
    ident = json.dumps({"artifact_sha256": sha(T / "s.npz")})
    block = _collection_block(T / "run_scorer_meta_optimizer.sh")
    # [s57f B-1] the shell sets TFM_STEP23_VERIFIED_NODES on this block's command line (the nodes the
    # preload verified); the block is run here without the shell, on a localhost-only fleet
    r = subprocess.run([PY, "-", study, db, "2", "2", ident, "s.npz", "th.json", "hh.json", "5000", "pin"],
                       input=block, cwd=T, env=dict(env, TFM_STEP23_VERIFIED_NODES="localhost"),
                       capture_output=True, text=True, timeout=RUN_TIMEOUT)
    pin = T / "optimal_scorer_config.pin.json"
    return r, (json.loads(pin.read_text()) if pin.exists() else None), sha(T / "scorer_trial_worker.py")


@pytest.fixture(scope="module")
def pins(template, tmp_path_factory):
    root = tmp_path_factory.mktemp("s43b_pin")
    plan = {"none": ("none", ()), "local": ("local", ()), "rig": ("rig", ()),
            "mut_no_check": ("local", (M_PIN_NO_CHECK,))}
    out = {}

    def go(n):
        out[n] = _run_pin(template, root / n, *plan[n])

    ths = [threading.Thread(target=go, args=(n,)) for n in plan]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return out


def check_pin_local_mismatch(res):
    r, pin, _ = res
    assert r.returncode == 5 and pin is None, (
        f"a localhost trial that ran another worker file was pinned: rc {r.returncode}\n{r.stderr[-600:]}")
    assert "localhost trials ran worker sha256" in r.stderr


def test_pin_names_worker_that_ran(pins):
    r, pin, t_sha = pins["none"]
    assert r.returncode == 0, r.stderr[-1500:]
    assert pin["producer"]["worker_sha256"] == t_sha
    assert pin["producer"]["worker_sha256_by_host"] == {socket.gethostname(): [t_sha]}


def test_pin_refuses_localhost_worker_mismatch(pins):
    check_pin_local_mismatch(pins["local"])


def test_pin_records_rig_worker_hash_without_refusing(pins):
    r, pin, t_sha = pins["rig"]
    assert r.returncode == 0, r.stderr[-1500:]
    assert pin["producer"]["worker_sha256_by_host"] == {
        socket.gethostname(): [t_sha], "rig-s43b-test": ["f" * 64]}


def test_pin_mutant_no_check_turns_red(pins):
    with pytest.raises(AssertionError) as ei:
        check_pin_local_mismatch(pins["mut_no_check"])
    assert "was pinned" in str(ei.value)
    print(f"[MUTANT RED] mut_no_check: {str(ei.value).splitlines()[0][:300]}")
