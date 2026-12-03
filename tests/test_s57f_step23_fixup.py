"""s57f fix-up of the combined Step 2-3 batch after attack s54x (2026-12-02): gates and mutants.

Items (owner rulings in logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt, 12:14 and 13:04):
 B-1  Steps 2 and 3 push, dispatch and pull only to nodes whose ramdisk copies verified in THIS
      run (allow-list from _RAMDISK_VERIFIED_NODES); a node neither verified nor down is left out
      with a WARNING naming it. The launch shells drop an inherited node-list cache first.
 W-1a TFM_RIG_PROFILE=config with TFM_RIG_SET_ID: the Step 2 and Step 3 shells and the preload
      refuse (rc 2, the coordinator's message) before any ssh, scp or rm.
 N-6  a rig that dies mid-copy does not stop the step under set -e; it goes to the down list.
 LD   run_scorer_meta_optimizer.sh gets past the venv activate with LD_LIBRARY_PATH unset.
 (W-2, the survivors hash at Step 2 collection, is gated in tests/test_step2_launcher_c1.py,
  K-SURV-MISMATCH / K-SURV-MISSING, mutants MS16 / MS17.)

Whole-script runs use the s42t namespace harness (tests/test_step23_auto_proof.py, imported, not
copied): `unshare -r -m -n`, the configured localhost path bind-mounted over by a temp tree, a
private /dev/shm, fake ssh/scp that log argv (the fake ssh runs the preload's sha256 probe on the
private /dev/shm: a rig holding the copies), Python sockets logged and refused. Map default proxmox.
Plumbing only: nothing here says anything about TFM hit rate.

CPU only. No GPU, no rig, no ssh, nothing written outside pytest's tmp_path. Never commits.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
_spec = importlib.util.spec_from_file_location("s42t_proof_for_s57f", REPO / "tests" / "test_step23_auto_proof.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

pytestmark = pytest.mark.skipif(not P._userns_ok(),
                                reason="needs unprivileged user+mount+net namespaces (unshare -rmn)")

REFUSAL = ("ERROR: TFM_RIG_PROFILE=config (or --rig-profile config) with TFM_RIG_SET_ID handed down by "
           "WATCHER; the --config addresses are not WATCHER's set. Refused.")
EDIT_NODE, EDIT_PROFILE = "rrig6600", "proxmox"


def _proxmox_endpoint(node_id):
    doc = json.loads((REPO / "rig_profiles_config.json").read_text())
    return next(n for n in doc["nodes"] if n["node_id"] == node_id)["endpoints"][EDIT_PROFILE]


OLD_EP = _proxmox_endpoint(EDIT_NODE)                       # the map's own value (committed file)
NEW_EP = ".".join(OLD_EP.split(".")[:3] + [str(int(OLD_EP.split(".")[3]) + 1)])   # an address no test probes

# fake ssh/scp: s54x's (log argv; run the sha256 probe on the private /dev/shm) plus one hook: when
# the probe reaches S57F_EDIT_AT, the tree's map is edited (EDIT_NODE's endpoint -> S57F_EDIT_TO)
# once, i.e. AFTER the preload resolved and checked its nodes and BEFORE the shell and the
# coordinator resolve theirs (an endpoint edit mid-run, hand run, no frozen set).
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
    at = os.environ.get("S57F_EDIT_AT")
    if at and host == at and not os.path.exists(".s57f_edited"):
        doc = json.load(open("rig_profiles_config.json"))
        for n in doc["nodes"]:
            if n["node_id"] == "{node}":
                n["endpoints"]["{prof}"] = os.environ["S57F_EDIT_TO"]
        json.dump(doc, open("rig_profiles_config.json", "w"), indent=2)
        open(".s57f_edited", "w").write("1")
    os.execvp("bash", ["bash", "-c", sys.argv[-1]])
sys.exit(0)
'''.replace("{node}", EDIT_NODE).replace("{prof}", EDIT_PROFILE)

STEP3 = ["bash", "run_step3_full_scoring.sh", "--survivors", "bidirectional_survivors_binary.npz",
         "--config", "optimal_scorer_config.json", "--train-history", "train_history.json",
         "--holdout-history", "holdout_history.json", "--chunk-size", "1"]
STEP2 = ["bash", "run_scorer_meta_optimizer.sh", "4"]
BINDING = "survivors_with_scores.step2_binding.json"


def _edit_map(tree: Path, value: str):
    f = tree / "rig_profiles_config.json"
    doc = json.loads(f.read_text())
    for n in doc["nodes"]:
        if n["node_id"] == EDIT_NODE:
            n["endpoints"][EDIT_PROFILE] = value
    f.write_text(json.dumps(doc, indent=2))


def _set_id(template: Path, base: Path) -> str:
    t = P._make_tree(template, base / "id_tree")
    p = subprocess.run([PY, "-c", "import sys; sys.path.insert(0,'.'); from step23_endpoints import "
                        "resolve_for_steps23, handdown_set_id; print(handdown_set_id(resolve_for_steps23("
                        "'proxmox', consumer='s57f')))"], cwd=str(t), capture_output=True, text=True,
                       env={k: v for k, v in os.environ.items() if not k.startswith(("TFM_", "_RAMDISK_"))})
    assert p.returncode == 0, p.stderr
    return p.stdout.strip().splitlines()[-1]


def _mut(path: str, old: str, new: str):
    src = (REPO / path).read_text()
    assert src.count(old) == 1, f"{path}: mutant anchor found {src.count(old)} times: {old[:80]!r}"
    return {path: src.replace(old, new)}


# one change each; (file, old, new)
M_SHELL3_NO_ALLOW = _mut("run_step3_full_scoring.sh", "    REMOTE_NODES=$(ramdisk_verified_only $REMOTE_NODES)\n", "    :\n")
M_SHELL2_NO_ALLOW = _mut("run_scorer_meta_optimizer.sh", "PUSH_NODES=$(ramdisk_verified_only $PUSH_NODES)\n", "")
M_COORD_NO_ALLOW = _mut("scripts_coordinator.py", "        _verified = os.environ.get(VERIFIED_NODES_ENV)\n",
                        "        _verified = None\n")
M_COLLECT_NO_ALLOW = _mut("run_scorer_meta_optimizer.sh",
                          "    only_hosts=os.environ['TFM_STEP23_VERIFIED_NODES'].split())",
                          "    )")
M_SHELL3_NO_UNSET = _mut("run_step3_full_scoring.sh",
                         "unset _RAMDISK_NODES_CACHED _RAMDISK_NODE_LIST _RAMDISK_NODES_KEY\nexport RAMDISK_STEP_ID=3",
                         "export RAMDISK_STEP_ID=3")
M_SHELL2_NO_UNSET = _mut("run_scorer_meta_optimizer.sh",
                         "unset _RAMDISK_NODES_CACHED _RAMDISK_NODE_LIST _RAMDISK_NODES_KEY\nexport RAMDISK_STEP_ID=2",
                         "export RAMDISK_STEP_ID=2")
_REF_SH = ('if [[ "${TFM_RIG_PROFILE:-}" == "config" && -n "${_S57F_SET_ID//[[:space:]]/}" ]]; then\n')
_REF_PRE = ('if [ "${TFM_RIG_PROFILE:-}" = "config" ] && [ -n "${_RAMDISK_SET_ID//[[:space:]]/}" ]; then\n')
M_SHELL3_NO_REFUSE = _mut("run_step3_full_scoring.sh", _REF_SH, "if false; then\n")
M_PRELOAD_NO_REFUSE = _mut("ramdisk_preload.sh", _REF_PRE, "if false; then\n")
# the first build read ${TFM_RIG_SET_ID//...} directly: under Step 2's set -u an unset id killed
# every TFM_RIG_PROFILE=config run (found by the c1, auto and b17 suites)
M_SHELL2_UNSET_ID_UNSAFE = _mut("run_scorer_meta_optimizer.sh", _REF_SH,
                                _REF_SH.replace("_S57F_SET_ID//", "TFM_RIG_SET_ID//"))
M_PRELOAD_UNSET_ID_UNSAFE = _mut("ramdisk_preload.sh", _REF_PRE,
                                 _REF_PRE.replace("_RAMDISK_SET_ID//", "TFM_RIG_SET_ID//"))
M_SHELL2_AND_PRELOAD_NO_REFUSE = {**_mut("run_scorer_meta_optimizer.sh", _REF_SH, "if false; then\n"),
                                  **M_PRELOAD_NO_REFUSE}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("s57f")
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
    set_id = _set_id(template, root)

    prox = sorted(P._resolved_remote("proxmox"))
    assert OLD_EP in prox and NEW_EP not in prox, (OLD_EP, NEW_EP, prox)
    last = prox[-1] if prox[-1] != OLD_EP else prox[-2]     # the probe that triggers the edit
    stale = {"TFM_RIG_PROFILE": "proxmox", "_RAMDISK_NODES_CACHED": "1",
             "_RAMDISK_NODE_LIST": "localhost " + " ".join(prox), "_RAMDISK_NODES_KEY": "proxmox|"}
    midrun = {"S57F_EDIT_AT": last, "S57F_EDIT_TO": NEW_EP}
    optout = {"TFM_RIG_PROFILE": "config", "TFM_RIG_SET_ID": set_id}
    s3on = STEP3 + ["--step2-apply", "on"]
    # name -> (step, cmd, env, edit the map to NEW_EP before the run, overrides)
    plan = {
        "s3_stale_samekey": (3, STEP3, stale, True, {}),
        "s2_stale_samekey": (2, STEP2, stale, True, {}),
        "s3_midrun_edit": (3, STEP3, midrun, False, {}),
        "s2_midrun_edit": (2, STEP2, midrun, False, {}),
        "s3_optout_setid": (3, s3on, optout, False, {}),
        "s2_optout_setid": (2, STEP2, optout, False, {}),
        "s2_config_noid": (2, STEP2, {"TFM_RIG_PROFILE": "config"}, False, {}),
        "s3_config_noid": (3, STEP3, {"TFM_RIG_PROFILE": "config"}, False, {}),
        # mutants (each must turn its named test red)
        "m_s3_no_allow": (3, STEP3, midrun, False, M_SHELL3_NO_ALLOW),
        "m_s2_no_allow": (2, STEP2, midrun, False, M_SHELL2_NO_ALLOW),
        "m_s3_coord_no_allow": (3, STEP3, midrun, False, M_COORD_NO_ALLOW),
        "m_s2_collect_no_allow": (2, STEP2, midrun, False, M_COLLECT_NO_ALLOW),
        "m_s3_no_unset": (3, STEP3, stale, True, M_SHELL3_NO_UNSET),
        "m_s2_no_unset": (2, STEP2, stale, True, M_SHELL2_NO_UNSET),
        "m_s3_no_refuse": (3, s3on, optout, False, M_SHELL3_NO_REFUSE),
        "m_s2_no_refuse": (2, STEP2, optout, False, M_SHELL2_AND_PRELOAD_NO_REFUSE),
        "m_s2_unset_id_unsafe": (2, STEP2, {"TFM_RIG_PROFILE": "config"}, False, M_SHELL2_UNSET_ID_UNSAFE),
        "m_s2_preload_unset_id_unsafe": (2, STEP2, {"TFM_RIG_PROFILE": "config"}, False, M_PRELOAD_UNSET_ID_UNSAFE),
    }
    procs, runs = {}, {}
    for name, (step, cmd, extra, edit, ov) in plan.items():
        r = P.Run(name, root / name)
        r.base.mkdir()
        t = r.tree = P._make_tree(template, r.base / "tree")
        P._step3_inputs(t)
        if step == 2:
            P._write(t / "generate_scorer_jobs.py", P.STUB_GENERATE_SCORER_JOBS, 0o755)
            P._write(t / "utils" / "step2_input_check.py", P.STUB_STEP2_INPUT_CHECK)
        else:
            (t / BINDING).write_text('{"status": "from the last run"}\n')
        P._set_profile(t, "proxmox")
        if edit:
            _edit_map(t, NEW_EP)
        for rel, text in ov.items():
            P._write(t / rel, text, (REPO / rel).stat().st_mode & 0o777)
        env = P._base_env(r, bindir, pydir, extra)
        for k in ("_RAMDISK_NODE_LIST", "_RAMDISK_NODES_KEY", "TFM_RIG_SET_ID", "S57F_EDIT_AT", "S57F_EDIT_TO"):
            if k not in extra:
                env.pop(k, None)
        full = ["unshare", "-r", "-m", "-n", "bash", str(root / "ns_run.sh"),
                str(t), P.CONFIGURED_PATH, P.CONFIGURED_PATH] + cmd
        procs[name] = subprocess.Popen(full, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
        runs[name] = r
    P._wait_all(procs, runs)
    for name, r in runs.items():
        m = re.findall(r"STEP23_EXIT=(\d+)", r.stdout)
        r.exit = int(m[-1]) if m else None
        (r.base / "stdout.txt").write_text(r.stdout)
    runs["_eps"] = {"old": OLD_EP, "new": NEW_EP, "prox": prox, "last": last}
    return runs


def _probed(r):
    return {ip for e in r.net() if e["tool"] == "ssh" and "sha256sum -- " in e["argv"][-1]
            for ip in P.IPV4.findall(" ".join(e["argv"]))}


def _used(r):
    """every remote address used by anything that is not the preload itself"""
    return {ip for c, ip in P._classify(r.net()) if c != "ramdisk"}


def _check_samekey(r, eps):
    probed, used, all_ips = _probed(r), _used(r), P._all_ips(r)
    assert eps["new"] in probed, (f"the preload never checked {eps['new']} (it reused an inherited list); "
                                  f"probed {sorted(probed)}\n{r.tail()}")
    assert eps["old"] not in all_ips, f"the stale cached address {eps['old']} was reached\n{r.tail()}"
    assert used and used <= probed, f"used but never checked by this run's preload: {sorted(used - probed)}"


def _check_midrun(r, eps):
    probed, all_ips = _probed(r), P._all_ips(r)
    assert eps["new"] not in probed, "precondition: the edited address was never probed"
    assert eps["new"] not in all_ips, (f"{eps['new']} (edited in after the preload's check) was reached: "
                                       f"{sorted(c for c, ip in P._classify(r.net()) if ip == eps['new'])}\n{r.tail()}")
    assert re.search(r"WARNING.*" + re.escape(eps["new"]), r.stdout), f"no WARNING names {eps['new']}\n{r.tail()}"
    used = _used(r)
    assert used and used <= probed, f"used but never checked: {sorted(used - probed)}"


def _check_refused(r):
    assert r.exit == 2, f"exit {r.exit}, expected 2\n{r.tail()}"
    assert REFUSAL in r.stdout, f"refusal message missing\n{r.tail()}"
    assert not r.net(), f"network tools called before the refusal: {r.net()[:4]}"
    if r.name.startswith(("s3_", "m_s3_")):
        assert (r.tree / BINDING).exists(), "the item 4c binding record was removed (rm) before the refusal"


def _check_config_noid(r):
    P._assert_completed(r, r.name)
    assert REFUSAL not in r.stdout and "unbound variable" not in r.stdout, r.tail()
    assert P._all_ips(r), f"the opt-out run reached no address (vacuous)\n{r.tail()}"


# ------------------------------------------------------------------------------------- B-1
@pytest.mark.parametrize("name", ["s3_stale_samekey", "s2_stale_samekey"])
def test_b1_s54x_stale_samekey_reaches_only_checked_nodes(world, name):
    r = world[name]
    P._assert_completed(r, name)
    _check_samekey(r, world["_eps"])


@pytest.mark.parametrize("name", ["s3_midrun_edit", "s2_midrun_edit"])
def test_b1_endpoint_edited_after_the_check_gets_nothing(world, name):
    r = world[name]
    P._assert_completed(r, name)
    _check_midrun(r, world["_eps"])


@pytest.mark.parametrize("mutant,check", [
    ("m_s3_no_allow", "midrun"), ("m_s2_no_allow", "midrun"), ("m_s3_coord_no_allow", "midrun"),
    ("m_s2_collect_no_allow", "midrun"), ("m_s3_no_unset", "samekey"), ("m_s2_no_unset", "samekey"),
    ("m_s3_no_refuse", "refused"), ("m_s2_no_refuse", "refused"),
    ("m_s2_unset_id_unsafe", "config_noid"), ("m_s2_preload_unset_id_unsafe", "config_noid")])
def test_mutant_turns_red(world, mutant, check):
    r = world[mutant]
    fn = {"midrun": lambda: _check_midrun(r, world["_eps"]),
          "samekey": lambda: _check_samekey(r, world["_eps"]),
          "refused": lambda: _check_refused(r),
          "config_noid": lambda: _check_config_noid(r)}[check]
    with pytest.raises(AssertionError):
        fn()


# ------------------------------------------------------------------------------------- W-1a
@pytest.mark.parametrize("name", ["s3_optout_setid", "s2_optout_setid"])
def test_w1a_optout_with_set_id_refused_before_any_ssh_scp_rm(world, name):
    _check_refused(world[name])


@pytest.mark.parametrize("name", ["s3_config_noid", "s2_config_noid"])
def test_w1a_optout_without_set_id_still_runs_under_set_u(world, name):
    """TFM_RIG_PROFILE=config with no TFM_RIG_SET_ID (the plain opt-out) is not refused and the
    refusal check itself survives Step 2's set -u."""
    _check_config_noid(world[name])


PRELOAD_DIRECT = r'''
set -e
cd "$1"
export RAMDISK_STEP_ID=9
source ./ramdisk_preload.sh
preload_ramdisk a.json
echo "PRELOADED"
'''


def _preload_tree(tmp: Path, preload_text: str, nodes):
    t = tmp / "t"
    t.mkdir()
    (t / "ramdisk_preload.sh").write_text(preload_text.replace(
        'RAMDISK_BASE="/dev/shm/prng"', f'RAMDISK_BASE="{t}/rd"'))
    (t / "distributed_config.json").write_text(json.dumps({"nodes": [{"hostname": h} for h in nodes]}))
    (t / "a.json").write_text("[1, 2, 3]\n")
    (t / "run.sh").write_text(PRELOAD_DIRECT)
    b = tmp / "bin"
    b.mkdir()
    return t, b


def _preload_refusal(tmp, text):
    t, b = _preload_tree(tmp, text, ["localhost", "rigx"])
    for tool in ("ssh", "scp"):
        P._write(b / tool, f'#!/bin/bash\necho "{tool} $*" >> "{t}/net.log"\nexit 0\n', 0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TFM_", "_RAMDISK_"))}
    env.update(PATH=f"{b}:{env['PATH']}", TFM_RIG_PROFILE="config", TFM_RIG_SET_ID="a" * 64)
    p = subprocess.run(["bash", str(t / "run.sh"), str(t)], env=env, capture_output=True, text=True)
    assert p.returncode == 2, f"rc {p.returncode}\n{p.stdout}\n{p.stderr}"
    assert REFUSAL in p.stderr, p.stderr
    assert not (t / "net.log").exists(), (t / "net.log").read_text()
    assert not (t / "rd").exists(), "the preload wrote its ramdisk"


def test_w1a_preload_refuses_at_source_time(tmp_path):
    _preload_refusal(tmp_path, (REPO / "ramdisk_preload.sh").read_text())


def test_w1a_mutant_preload_without_refusal_turns_red(tmp_path):
    with pytest.raises(AssertionError):
        _preload_refusal(tmp_path, M_PRELOAD_NO_REFUSE["ramdisk_preload.sh"])


# ------------------------------------------------------------------------------------- B-1 unit
def test_b1_verified_only_names_unchecked_nodes(tmp_path):
    t, _ = _preload_tree(tmp_path, (REPO / "ramdisk_preload.sh").read_text(), ["localhost"])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TFM_", "_RAMDISK_"))}
    env["TFM_RIG_PROFILE"] = "config"
    p = subprocess.run(["bash", "-c", 'cd "$1"; source ./ramdisk_preload.sh >/dev/null; '
                        '_RAMDISK_VERIFIED_NODES=" localhost a"; _RAMDISK_DOWN_NODES=" b"; '
                        'echo "KEPT=$(ramdisk_verified_only a b c)"', "x", str(t)],
                       env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "KEPT=a\n" in p.stdout, p.stdout
    warned = re.findall(r"WARNING: ramdisk copies on (\S+) were not checked", p.stderr)
    assert warned == ["c"], p.stderr


# ------------------------------------------------------------------------------------- N-6
NODE_DIES_SSH = r'''#!/bin/bash
# rigx answers until its copy starts; the scp kills it (marker); every later ssh fails (255)
[ -f "$DEAD" ] && exit 255
cmd="${@: -1}"
case "$cmd" in *sha256sum*) exit 1;; *df*) echo 10; exit 0;; esac
exit 0
'''
NODE_DIES_SCP = '#!/bin/bash\ntouch "$DEAD"\nexit 1\n'
N6_LINE = 'ssh "$NODE" "rm -f $RAMDISK_SENTINEL" 2>/dev/null || true  # Remove stale sentinel'


def _n6(tmp, text):
    t, b = _preload_tree(tmp, text, ["localhost", "rigx"])
    P._write(b / "ssh", NODE_DIES_SSH, 0o755)
    P._write(b / "scp", NODE_DIES_SCP, 0o755)
    (t / "run.sh").write_text(PRELOAD_DIRECT + 'echo "DOWN=$_RAMDISK_DOWN_NODES"\necho "VERIFIED=$_RAMDISK_VERIFIED_NODES"\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TFM_", "_RAMDISK_"))}
    env.update(PATH=f"{b}:{env['PATH']}", TFM_RIG_PROFILE="config", DEAD=str(t / "dead"))
    p = subprocess.run(["bash", str(t / "run.sh"), str(t)], env=env, capture_output=True, text=True)
    assert p.returncode == 0, f"the step stopped (rc {p.returncode}) when rigx died mid-copy\n{p.stdout[-800:]}"
    assert "PRELOADED" in p.stdout and "INCOMPLETE" in p.stdout, p.stdout[-800:]
    assert re.search(r"^DOWN=.*\brigx\b", p.stdout, re.M), p.stdout[-400:]
    assert re.search(r"^VERIFIED= localhost$", p.stdout, re.M), p.stdout[-400:]
    assert "no jobs go to rigx" in p.stdout, p.stdout[-800:]


def test_n6_node_dies_mid_copy_goes_down_step_continues(tmp_path):
    _n6(tmp_path, (REPO / "ramdisk_preload.sh").read_text())


def test_n6_mutant_without_or_true_turns_red(tmp_path):
    src = (REPO / "ramdisk_preload.sh").read_text()
    assert src.count(N6_LINE) == 1
    with pytest.raises(AssertionError):
        _n6(tmp_path, src.replace(N6_LINE, N6_LINE.replace(" || true", "")))


# ------------------------------------------------------------------------------------- LD_LIBRARY_PATH
# The one gate run with a bare environment (env -i): Step 2's first lines, cut from the real
# script up to the line after the venv activate, then a marker.
def _step2_head(src: str) -> str:
    lines = src.splitlines()
    i = next(n for n, l in enumerate(lines) if l.startswith("source /home/michael/venvs/torch/bin/activate"))
    j = i + 1 if i + 1 < len(lines) and lines[i + 1].strip() == "set -u" else i
    return "\n".join(lines[:j + 1]) + '\necho "REACHED LD=${LD_LIBRARY_PATH:+set}"\n'


def _ld_run(tmp, src):
    f = tmp / "head.sh"
    f.write_text(_step2_head(src))
    return subprocess.run(["env", "-i", f"HOME={os.environ['HOME']}", "PATH=/usr/bin:/bin", "bash", str(f)],
                          capture_output=True, text=True)


@pytest.mark.skipif(not Path("/home/michael/venvs/torch/bin/activate").exists(), reason="needs the torch venv")
def test_ld_step2_first_lines_run_with_ld_library_path_unset(tmp_path):
    p = _ld_run(tmp_path, (REPO / "run_scorer_meta_optimizer.sh").read_text())
    assert p.returncode == 0 and "REACHED LD=set" in p.stdout, (p.returncode, p.stdout, p.stderr)


@pytest.mark.skipif(not Path("/home/michael/venvs/torch/bin/activate").exists(), reason="needs the torch venv")
def test_ld_mutant_without_set_plus_u_turns_red(tmp_path):
    src = (REPO / "run_scorer_meta_optimizer.sh").read_text()
    old = "set +u\nsource /home/michael/venvs/torch/bin/activate"
    assert src.count(old) == 1
    p = _ld_run(tmp_path, src.replace(old, "source /home/michael/venvs/torch/bin/activate"))
    assert p.returncode != 0 and "unbound variable" in p.stderr, (p.returncode, p.stderr)
