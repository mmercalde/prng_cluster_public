#!/usr/bin/env python3
"""
GATE SUITE — run-1 fix list rows R1-1, R1-2, R1-3 (2026-12-05)
==============================================================
Standalone. Fakes only: a fake `ssh` on PATH runs the remote command through a
real local shell against a fake `loginctl` (or refuses, exit 255, per host). No
rig is contacted. Datasets are SYNTHETIC records built here; no real draw value
is read or printed.

WHAT THIS PROVES
  R1-2  Step 1 preflight checks the run's REAL dataset:
        S1-REAL      alias daily3.json -> the version daily3_current.json names,
                     with path + sha256 recorded; no synthetic_lottery.json needed
        S1-FROZEN    a dataset this run already froze wins over a moved pointer
        S1-PARAM     an explicit lottery_file param is resolved the same way
        S1-MISSING   no pointer / tampered version / no manifest -> FAIL
        S1-HARD      that failure, run through WATCHER's own _run_preflight_check
                     and classify_preflight_failure, is HARD (the step is blocked)
        S1-NOFREEZE  preflight does not freeze the dataset (P0.5 gate keeps it)
  R1-1  login linger on every remote node:
        L-YES / L-NO / L-UNREAD / L-SSH / L-GARBLED / L-USER / L-STEPS /
        L-EXECSET / L-HARD, and R-STEP2 (Step 2 preflight does not demand the
        /dev/shm/prng/step2 copies, which the step script makes after preflight)
  R1-3  gpu_cleanup:
        C-EXECSET    frozen proxmox set -> CT endpoints, never .120/.154/.162
        C-NOSET      no set frozen, default profile -> the same CT endpoints
        C-OPTOUT     rig_profile=config -> the config addresses, on purpose
        C-UNREACH    ssh 255 -> UNAVAILABLE, not counted as cleaned
        C-FAILED     reached, command fails -> FAILED (not UNAVAILABLE)
        C-RESOLVE    resolver error -> UNAVAILABLE and ZERO ssh calls
        C-WATCHER    WATCHER's _run_post_step_cleanup logs the real count
  MUTANTS (each APPLIED, EXECUTED, DETECTED — an exception is not a detection):
        M-PRE-PF     preflight_check.py at 1637ebe (the pre-fix file) -> S1-REAL
                     and L-NO red
        M-PRE-GC     gpu_cleanup.py at 1637ebe -> C-EXECSET reds
        M-SOFT       Step 1 failure text without the hard keyword -> S1-HARD reds
        M-UNREAD-OK  UNAVAILABLE linger treated as yes -> L-UNREAD reds
        M-255-OK     ssh 255 classified CLEANED -> C-UNREACH reds

RUN:  source ~/venvs/torch/bin/activate
      TMPDIR=<your folder>/tmp python3 -u tests/test_preflight_cleanup_r1_fixes.py
"""

import contextlib
import hashlib
import io
import json
import logging
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.chdir(REPO)

import preflight_check as PF                     # noqa: E402
import gpu_cleanup as GC                         # noqa: E402
import execution_set as XS                       # noqa: E402
from miner import dataset_authority as DSA       # noqa: E402

PRE_FIX_REV = "1637ebe"
CT_ENDPOINTS = ["192.168.3.122", "192.168.3.156", "192.168.3.164"]
BARE_METAL = ["192.168.3.120", "192.168.3.154", "192.168.3.162"]

GREEN, RED, YELLOW, RESET = "\033[92m", "\033[91m", "\033[93m", "\033[0m"
_RESULTS = []


def record(name, ok, detail=""):
    tag = f"{GREEN}PASS{RESET}" if ok else f"{RED}FAIL{RESET}"
    _RESULTS.append((name, bool(ok)))
    print(f"  [{tag}] {name:<16} {detail}")


def unavailable(name, detail=""):
    _RESULTS.append((name, False))
    print(f"  [{YELLOW}UNAVAIL{RESET}] {name:<16} {detail}")


def run_arm(name, fn):
    """An arm returns (ok, detail). An exception is a FAIL with its text."""
    try:
        ok, detail = fn()
    except Exception as e:
        ok, detail = False, f"EXCEPTION {type(e).__name__}: {e}"
    record(name, ok, detail)
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# Fakes
# ──────────────────────────────────────────────────────────────────────────────
SSH_SHIM = r"""#!/usr/bin/env bash
# Fake ssh: drop options, take the host, log it, then either refuse (255) or run
# the remaining argument through a real shell with FAKE_HOST set.
while [ $# -gt 0 ]; do
  case "$1" in
    -o) shift 2 ;;
    -*) shift ;;
    *)  break ;;
  esac
done
host="$1"; shift
echo "$host" >> "$FAKE_DIR/ssh_hosts.log"
for d in $FAKE_SSH_DOWN; do
  if [ "$d" = "$host" ]; then
    echo "ssh: connect to host $host port 22: No route to host" >&2
    exit 255
  fi
done
for d in $FAKE_SSH_FAILCMD; do
  if [ "$d" = "$host" ]; then exit 1; fi
done
export FAKE_HOST="$host"
exec bash -c "$*"
"""

LOGINCTL = r"""#!/usr/bin/env bash
# Fake loginctl: answers from $FAKE_DIR/linger_<host>; no file = cannot read.
echo "$FAKE_HOST $*" >> "$FAKE_DIR/loginctl_args.log"
f="$FAKE_DIR/linger_$FAKE_HOST"
if [ -f "$f" ]; then cat "$f"; exit 0; fi
echo "Failed to get user: User michael is not logged in or lingering." >&2
exit 1
"""


def _write_exec(path: Path, body: str):
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class Fake:
    """A temp world: bin/ (ssh, loginctl) first on PATH, per-host answers."""

    def __init__(self, linger=None, down=(), failcmd=()):
        self.dir = Path(tempfile.mkdtemp(prefix="tfm_r1_"))
        self.bin = self.dir / "bin"
        self.bin.mkdir()
        _write_exec(self.bin / "ssh", SSH_SHIM)
        _write_exec(self.bin / "loginctl", LOGINCTL)
        for host, text in (linger or {}).items():
            (self.dir / f"linger_{host}").write_text(text)
        self.env = {"FAKE_DIR": str(self.dir), "FAKE_SSH_DOWN": " ".join(down),
                    "FAKE_SSH_FAILCMD": " ".join(failcmd)}

    def __enter__(self):
        self._saved = {k: os.environ.get(k) for k in list(self.env) + ["PATH"]}
        os.environ.update(self.env)
        os.environ["PATH"] = f"{self.bin}{os.pathsep}{os.environ['PATH']}"
        return self

    def __exit__(self, *exc):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self.dir, ignore_errors=True)
        return False

    def ssh_hosts(self):
        p = self.dir / "ssh_hosts.log"
        return p.read_text().split() if p.exists() else []

    def loginctl_args(self):
        p = self.dir / "loginctl_args.log"
        return p.read_text().splitlines() if p.exists() else []


def one_node_config(tmp: Path, host="rig-under-test", username="michael") -> str:
    cfg = tmp / "distributed_config.json"
    node = {"hostname": host, "gpu_count": 8, "ramdisk_path": "/dev/shm/prng"}
    if username:
        node["username"] = username
    cfg.write_text(json.dumps({"nodes": [{"hostname": "localhost", "gpu_count": 1},
                                         node]}))
    return str(cfg)


# ──────────────────────────────────────────────────────────────────────────────
# A synthetic published dataset tree
# ──────────────────────────────────────────────────────────────────────────────
def _publish(root: Path, n_records: int, stamp: str) -> Path:
    """Write a synthetic version file + pointer manifest; return the version path."""
    data = json.dumps([{"synthetic": i} for i in range(n_records)]).encode()
    sha = hashlib.sha256(data).hexdigest()
    name = f"daily3-{stamp}Z-{sha[:12]}.json"
    (root / name).write_bytes(data)
    (root / DSA.POINTER_MANIFEST_NAME).write_text(json.dumps({
        "manifest_schema_version": 1, "version_id": name[:-5], "filename": name,
        "sha256": sha, "size_bytes": len(data), "record_count": n_records}))
    return root / name


def dataset_tree(with_pointer=True, with_manifest=True) -> Path:
    root = Path(tempfile.mkdtemp(prefix="tfm_r1_tree_"))
    (root / DSA.LEGACY_ALIAS_NAME).write_text("[]")
    if with_pointer:
        _publish(root, 5, "20261205T000000000000")
    if with_manifest:
        (root / "agent_manifests").mkdir()
        src = REPO / "agent_manifests" / PF.STEP1_MANIFEST_NAME
        (root / "agent_manifests" / PF.STEP1_MANIFEST_NAME).write_text(src.read_text())
    (root / "distributed_config.json").write_text(json.dumps({"nodes": []}))
    return root


def checker_for(root: Path, mod=PF):
    kw = {"config_file": str(root / "distributed_config.json")}
    if mod is PF:
        kw["repo_root"] = str(root)
    return mod.PreflightChecker(**kw)


@contextlib.contextmanager
def clean_dataset_freeze():
    DSA.clear_frozen_dataset()
    try:
        yield
    finally:
        DSA.clear_frozen_dataset()


@contextlib.contextmanager
def frozen_set(profile="proxmox"):
    s = XS.resolve_execution_set(backend="legacy", invoked_by="r1-suite",
                                 rig_profile=profile)
    with XS.execution_set_scope(s):
        yield s


@contextlib.contextmanager
def no_set():
    XS.clear_execution_set()
    try:
        yield
    finally:
        XS.clear_execution_set()


def load_pre_fix(fname: str):
    """The file as it was at PRE_FIX_REV, loaded as a fresh module."""
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{PRE_FIX_REV}:{fname}"],
                         capture_output=True, text=True, timeout=30)
    if src.returncode != 0:
        return None
    mod = types.ModuleType(f"prefix_{fname[:-3]}")
    mod.__file__ = str(REPO / fname)
    exec(compile(src.stdout, f"{PRE_FIX_REV}:{fname}", "exec"), mod.__dict__)
    return mod


# ──────────────────────────────────────────────────────────────────────────────
# R1-2 arms
# ──────────────────────────────────────────────────────────────────────────────
def arm_s1_real(mod=PF):
    root = dataset_tree()
    try:
        with clean_dataset_freeze():
            r = checker_for(root, mod).check_step_inputs(1, {})
            res = r.get("resolved") or []
            want = sorted(root.glob("daily3-*.json"))[0]
            ok = (r["all_present"] and len(res) == 1
                  and res[0]["path"] == str(want)
                  and res[0]["sha256"] == hashlib.sha256(want.read_bytes()).hexdigest()
                  and res[0]["resolution_source"] == "pointer"
                  and not (root / "synthetic_lottery.json").exists())
            return ok, f"resolved={[x.get('path', '')[-40:] for x in res]} missing={r['missing']}"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def arm_s1_frozen():
    root = dataset_tree()
    try:
        with clean_dataset_freeze():
            first = DSA.freeze_for_run(str(root / DSA.LEGACY_ALIAS_NAME), run_label="r1")
            second = _publish(root, 7, "20261205T010000000000")   # pointer moves
            r = checker_for(root).check_step_inputs(1, {})
            ok = (r["all_present"] and r["resolved"][0]["path"] == first.path
                  and first.path != str(second))
            return ok, f"preflight={Path(r['resolved'][0]['path']).name[:30]} frozen={Path(first.path).name[:30]}"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def arm_s1_param():
    root = dataset_tree()
    try:
        with clean_dataset_freeze():
            ver = sorted(root.glob("daily3-*.json"))[0]
            r = checker_for(root).check_step_inputs(1, {"lottery_file": str(ver)})
            ok = (r["all_present"]
                  and r["resolved"][0]["resolution_source"] == "explicit_version")
            r2 = checker_for(root).check_step_inputs(
                1, {"lottery_file": str(root / "nope.json")})
            ok = ok and not r2["all_present"]
            return ok, f"explicit={r['all_present']} absent-param refused={not r2['all_present']}"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def arm_s1_missing():
    out = []
    for label, kw, tamper in (("no-pointer", dict(with_pointer=False), False),
                              ("no-manifest", dict(with_manifest=False), False),
                              ("tampered", {}, True)):
        root = dataset_tree(**kw)
        try:
            if tamper:
                v = sorted(root.glob("daily3-*.json"))[0]
                v.write_bytes(v.read_bytes().replace(b"0", b"1", 1))
            with clean_dataset_freeze():
                res = checker_for(root).check_all(step=1, auto_remediate=False)
            failed = (not res.passed and any(f.startswith(PF.STEP1_INPUT_FAILURE_PREFIX)
                                             for f in res.failures))
            out.append((label, failed))
        finally:
            shutil.rmtree(root, ignore_errors=True)
    return all(x for _, x in out), " ".join(f"{l}={'FAIL' if x else 'PASSED?!'}" for l, x in out)


def arm_s1_hard(mod=PF):
    """Through WATCHER's real code: _run_preflight_check + classify_preflight_failure."""
    import agents.watcher_agent as W
    root = dataset_tree(with_pointer=False)
    saved = W.PreflightChecker
    try:
        W.PreflightChecker = lambda: checker_for(root, mod)
        with clean_dataset_freeze(), contextlib.redirect_stdout(io.StringIO()):
            passed, msg = W.WatcherAgent._run_preflight_check(object(), 1)
        cls = W.classify_preflight_failure(msg) if not passed else "PASSED"
        return (not passed and cls == "HARD"), f"passed={passed} class={cls}"
    finally:
        W.PreflightChecker = saved
        shutil.rmtree(root, ignore_errors=True)


def arm_s1_nofreeze():
    root = dataset_tree()
    try:
        with clean_dataset_freeze():
            checker_for(root).check_step_inputs(1, {})
            return DSA.get_frozen_dataset() is None, "no freeze after preflight"
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ──────────────────────────────────────────────────────────────────────────────
# R1-1 arms
# ──────────────────────────────────────────────────────────────────────────────
H = "rig-under-test"


def _linger_check(linger, down=(), step=2, username="michael", mod=PF):
    with Fake(linger=linger, down=down) as f:
        cfg = one_node_config(f.dir, username=username)
        with no_set():
            res = mod.PreflightChecker(config_file=cfg).check_all(step=step,
                                                                  auto_remediate=False)
        return res, f


def arm_l_yes():
    res, _ = _linger_check({H: "Linger=yes\n"})
    d = res.details.get("linger", {})
    return (d.get("all_yes") is True and not any("linger" in x.lower() for x in res.failures)), \
        f"linger={d.get('nodes', {}).get(H, {}).get('status')}"


def arm_l_no(mod=PF):
    res, _ = _linger_check({H: "Linger=no\n"}, mod=mod)
    fails = [x for x in res.failures if "linger" in x.lower()]
    return (not res.passed and len(fails) == 1 and "Linger=no" in fails[0]
            and H in fails[0]), f"passed={res.passed} failures={len(fails)}"


def arm_l_unread():
    res, _ = _linger_check({})          # fake loginctl exits 1
    d = res.details.get("linger", {}).get("nodes", {}).get(H, {})
    fails = [x for x in res.failures if PF.LINGER_UNAVAILABLE in x]
    return (not res.passed and d.get("status") == PF.LINGER_UNAVAILABLE
            and d.get("reason", "").startswith("loginctl_exit_1") and fails), \
        f"status={d.get('status')} reason={(d.get('reason') or '')[:40]}"


def arm_l_ssh():
    res, _ = _linger_check({H: "Linger=yes\n"}, down=(H,))
    d = res.details.get("linger", {}).get("nodes", {}).get(H, {})
    return (d.get("status") == PF.LINGER_UNAVAILABLE
            and d.get("reason", "").startswith("ssh_exit_255")
            and any(PF.LINGER_UNAVAILABLE in x for x in res.failures)), \
        f"status={d.get('status')}"


def arm_l_garbled():
    res, _ = _linger_check({H: "Linger=maybe\n"})
    d = res.details.get("linger", {}).get("nodes", {}).get(H, {})
    return (d.get("status") == PF.LINGER_UNAVAILABLE and not res.passed), \
        f"status={d.get('status')} reason={d.get('reason')}"


def arm_l_user():
    _, f = None, None
    with Fake(linger={H: "Linger=yes\n"}) as f:
        cfg = one_node_config(f.dir, username="tfmuser")
        with no_set():
            PF.PreflightChecker(config_file=cfg).check_login_linger()
        a1 = f.loginctl_args()
    with Fake(linger={H: "Linger=yes\n"}) as f:
        cfg = one_node_config(f.dir, username=None)
        with no_set():
            PF.PreflightChecker(config_file=cfg).check_login_linger()
        a2 = f.loginctl_args()
    me = subprocess.run(["id", "-un"], capture_output=True, text=True).stdout.strip()
    ok = (a1 == [f"{H} show-user tfmuser --property=Linger"]
          and a2 == [f"{H} show-user {me} --property=Linger"])
    return ok, f"declared={a1} undeclared-uses-login-user={bool(a2)}"


def arm_l_steps():
    ran = {}
    for step in (1, 2, 3, 4, 5, 6):
        with Fake(linger={H: "Linger=yes\n"}) as f:
            cfg = one_node_config(f.dir)
            with no_set(), clean_dataset_freeze():
                PF.PreflightChecker(config_file=cfg).check_all(step=step,
                                                               auto_remediate=False)
            ran[step] = bool(f.loginctl_args())
    ok = ran == {1: True, 2: True, 3: True, 4: False, 5: False, 6: False}
    return ok, f"linger checked at steps {[s for s, v in ran.items() if v]}"


def arm_l_execset():
    with Fake(linger={h: "Linger=yes\n" for h in CT_ENDPOINTS}) as f:
        with frozen_set("proxmox"):
            pf = PF.PreflightChecker(config_file=str(REPO / "distributed_config.json"))
            r = pf.check_login_linger()
        hosts = f.ssh_hosts()
        users = {n["ssh_user"] for n in pf.nodes}
    ok = hosts == CT_ENDPOINTS and r["all_yes"] and users == {"michael"}
    return ok, f"linger probed on {hosts}"


def arm_l_hard():
    import agents.watcher_agent as W
    out = []
    for label, linger in (("no", {H: "Linger=no\n"}), ("unread", {})):
        with Fake(linger=linger) as f:
            cfg = one_node_config(f.dir)
            saved = W.PreflightChecker
            try:
                W.PreflightChecker = lambda: PF.PreflightChecker(config_file=cfg)
                with no_set(), contextlib.redirect_stdout(io.StringIO()):
                    passed, msg = W.WatcherAgent._run_preflight_check(object(), 2)
            finally:
                W.PreflightChecker = saved
            out.append((label, (not passed) and W.classify_preflight_failure(msg) == "HARD"))
    return all(x for _, x in out), " ".join(f"{l}={'HARD' if x else 'NOT-HARD'}" for l, x in out)


def arm_r_step2():
    with Fake(linger={H: "Linger=yes\n"}) as f:
        cfg = one_node_config(f.dir)
        with no_set():
            res = PF.PreflightChecker(config_file=cfg).check_all(step=2,
                                                                 auto_remediate=False)
    ram = [x for x in res.failures if "amdisk" in x]
    return (2 not in PF.PreflightChecker.RAMDISK_REQUIRED_STEPS and not ram
            and "ramdisk" not in res.details), "Step 2 preflight asks for no step2 copies"


# ──────────────────────────────────────────────────────────────────────────────
# R1-3 arms
# ──────────────────────────────────────────────────────────────────────────────
def _quiet():
    return contextlib.redirect_stderr(io.StringIO())


def arm_c_execset(mod=GC):
    with Fake() as f:
        with frozen_set("proxmox"):
            r = mod.cleanup_all_nodes(config_file=str(REPO / "distributed_config.json"))
        hosts = f.ssh_hosts()
    ok = (hosts == CT_ENDPOINTS and not set(hosts) & set(BARE_METAL)
          and r.get("nodes_cleaned") == 3 and r.get("status") == GC.CLEANUP_PASS)
    return ok, f"ssh to {hosts} cleaned={r.get('nodes_cleaned')} status={r.get('status')}"


def arm_c_noset():
    saved = os.environ.pop("TFM_RIG_PROFILE", None), os.environ.pop("TFM_RIG_SET_ID", None)
    try:
        with Fake() as f, no_set():
            r = GC.cleanup_all_nodes(config_file=str(REPO / "distributed_config.json"))
            hosts = f.ssh_hosts()
    finally:
        for k, v in zip(("TFM_RIG_PROFILE", "TFM_RIG_SET_ID"), saved):
            if v is not None:
                os.environ[k] = v
    pmap = json.loads((REPO / "rig_profiles_config.json").read_text())
    want = CT_ENDPOINTS if pmap.get("default_profile") == "proxmox" else BARE_METAL
    return hosts == want, f"default profile {pmap.get('default_profile')} -> {hosts}"


def arm_c_optout():
    with Fake() as f, no_set():
        r = GC.cleanup_all_nodes(config_file=str(REPO / "distributed_config.json"),
                                 rig_profile="config")
        hosts = f.ssh_hosts()
    return (hosts == BARE_METAL and r.get("node_source") == "config_opt_out"), \
        f"opt-out -> {hosts}"


def arm_c_unreach(mod=GC):
    with Fake(down=(CT_ENDPOINTS[1],)) as f, _quiet():
        with frozen_set("proxmox"):
            r = mod.cleanup_all_nodes(config_file=str(REPO / "distributed_config.json"))
    n = r["nodes"].get(CT_ENDPOINTS[1], {})
    ok = (n.get("status") == GC.CLEANUP_UNAVAILABLE and n.get("success") is False
          and r.get("nodes_cleaned") == 2
          and r.get("nodes_unavailable") == [CT_ENDPOINTS[1]]
          and r.get("status") == GC.CLEANUP_UNAVAILABLE)
    return ok, (f"node={n.get('status')} cleaned={r.get('nodes_cleaned')} "
                f"unavailable={r.get('nodes_unavailable')} status={r.get('status')}")


def arm_c_failed():
    with Fake(failcmd=(CT_ENDPOINTS[0],)) as f, _quiet():
        with frozen_set("proxmox"):
            r = GC.cleanup_all_nodes(config_file=str(REPO / "distributed_config.json"))
    n = r["nodes"].get(CT_ENDPOINTS[0], {})
    ok = (n.get("status") == GC.CLEANUP_FAILED and r.get("nodes_failed") == [CT_ENDPOINTS[0]]
          and r.get("nodes_unavailable") == [] and r.get("status") == GC.CLEANUP_FAILED)
    return ok, f"node={n.get('status')} status={r.get('status')}"


def arm_c_resolve():
    with Fake() as f, no_set():
        r = GC.cleanup_all_nodes(config_file=str(REPO / "distributed_config.json"),
                                 rig_profile="does-not-exist")
        hosts = f.ssh_hosts()
        r2 = GC.cleanup_all_nodes(config_file=str(f.dir / "absent.json"))
        hosts2 = f.ssh_hosts()
    ok = (hosts == [] and hosts2 == [] and r.get("status") == GC.CLEANUP_UNAVAILABLE
          and r2.get("status") == GC.CLEANUP_UNAVAILABLE and r.get("success") is True)
    return ok, f"ssh calls={len(hosts) + len(hosts2)} status={r.get('status')},{r2.get('status')}"


def arm_c_watcher():
    import agents.watcher_agent as W
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    W.logger.addHandler(h)
    saved_level = W.logger.level
    W.logger.setLevel(logging.INFO)
    saved = W.cleanup_all_nodes
    try:
        W.cleanup_all_nodes = lambda: GC.cleanup_all_nodes(
            config_file=str(REPO / "distributed_config.json"))
        with Fake(down=(CT_ENDPOINTS[2],)), _quiet(), frozen_set("proxmox"):
            W.WatcherAgent._run_post_step_cleanup(object(), 1)
    finally:
        W.cleanup_all_nodes = saved
        W.logger.removeHandler(h)
        W.logger.setLevel(saved_level)
    text = buf.getvalue()
    return "Complete: 2 nodes cleaned" in text, \
        [l for l in text.splitlines() if "Complete:" in l][-1:].__str__()


# ──────────────────────────────────────────────────────────────────────────────
# Mutants
# ──────────────────────────────────────────────────────────────────────────────
def mutant(name, apply, arm, restore):
    """APPLIED (apply() returns True), EXECUTED (arm returns a result),
    DETECTED (that result is False). An exception counts as NOT detected."""
    applied = False
    try:
        applied = bool(apply())
        if not applied:
            record(name, False, "mutant NOT APPLIED")
            return
        try:
            ok, detail = arm()
        except Exception as e:
            record(name, False, f"mutant raised, not a detection: {type(e).__name__}: {e}")
            return
        record(name, not ok, f"arm {'RED (detected)' if not ok else 'GREEN (survived)'}: {detail}")
    finally:
        if applied:
            restore()


def run_mutants():
    pre_pf = load_pre_fix("preflight_check.py")
    pre_gc = load_pre_fix("gpu_cleanup.py")
    if pre_pf is None or pre_gc is None:
        unavailable("M-PRE-*", f"git show {PRE_FIX_REV} failed")
    else:
        mutant("M-PRE-PF/S1", lambda: "synthetic_lottery.json" in pre_pf.PreflightChecker.STEP_INPUTS[1],
               lambda: arm_s1_real(pre_pf), lambda: None)
        mutant("M-PRE-PF/L", lambda: not hasattr(pre_pf, "LINGER_REQUIRED_STEPS"),
               lambda: arm_l_no(pre_pf), lambda: None)
        mutant("M-PRE-GC", lambda: not hasattr(pre_gc, "resolve_cleanup_nodes"),
               lambda: arm_c_execset(pre_gc), lambda: None)

    saved_prefix = PF.STEP1_INPUT_FAILURE_PREFIX

    def _soft():
        PF.STEP1_INPUT_FAILURE_PREFIX = "Missing inputs"
        return PF.STEP1_INPUT_FAILURE_PREFIX == "Missing inputs"
    mutant("M-SOFT", _soft, arm_s1_hard,
           lambda: setattr(PF, "STEP1_INPUT_FAILURE_PREFIX", saved_prefix))

    saved_parse = PF._parse_linger_probe

    def _unread_ok():
        PF._parse_linger_probe = lambda out: (
            {"status": PF.LINGER_YES, "reason": None}
            if saved_parse(out)["status"] == PF.LINGER_UNAVAILABLE else saved_parse(out))
        return PF._parse_linger_probe is not saved_parse
    mutant("M-UNREAD-OK", _unread_ok, arm_l_unread,
           lambda: setattr(PF, "_parse_linger_probe", saved_parse))

    saved_cls = GC._classify_cleanup_rc

    def _255_ok():
        GC._classify_cleanup_rc = lambda rc: GC.CLEANUP_CLEANED if rc == 255 else saved_cls(rc)
        return GC._classify_cleanup_rc is not saved_cls
    mutant("M-255-OK", _255_ok, arm_c_unreach,
           lambda: setattr(GC, "_classify_cleanup_rc", saved_cls))


def main():
    logging.basicConfig(level=logging.CRITICAL)
    if not str(Path(tempfile.gettempdir()).resolve()).startswith(str(REPO)):
        print(f"{YELLOW}note{RESET}: TMPDIR is {tempfile.gettempdir()} (set it inside the work folder)")
    print("R1-2  Step 1 input = the run's real dataset")
    run_arm("S1-REAL", arm_s1_real)
    run_arm("S1-FROZEN", arm_s1_frozen)
    run_arm("S1-PARAM", arm_s1_param)
    run_arm("S1-MISSING", arm_s1_missing)
    run_arm("S1-HARD", arm_s1_hard)
    run_arm("S1-NOFREEZE", arm_s1_nofreeze)
    print("R1-1  login linger")
    run_arm("L-YES", arm_l_yes)
    run_arm("L-NO", arm_l_no)
    run_arm("L-UNREAD", arm_l_unread)
    run_arm("L-SSH", arm_l_ssh)
    run_arm("L-GARBLED", arm_l_garbled)
    run_arm("L-USER", arm_l_user)
    run_arm("L-STEPS", arm_l_steps)
    run_arm("L-EXECSET", arm_l_execset)
    run_arm("L-HARD", arm_l_hard)
    run_arm("R-STEP2", arm_r_step2)
    print("R1-3  gpu_cleanup")
    run_arm("C-EXECSET", arm_c_execset)
    run_arm("C-NOSET", arm_c_noset)
    run_arm("C-OPTOUT", arm_c_optout)
    run_arm("C-UNREACH", arm_c_unreach)
    run_arm("C-FAILED", arm_c_failed)
    run_arm("C-RESOLVE", arm_c_resolve)
    run_arm("C-WATCHER", arm_c_watcher)
    print("MUTANTS")
    run_mutants()
    passed = sum(1 for _, ok in _RESULTS if ok)
    total = len(_RESULTS)
    print(f"\nRESULT: {passed}/{total}")
    if passed == total:
        print("COMPLETION SENTINEL: PASS")
        return 0
    print("COMPLETION SENTINEL: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
