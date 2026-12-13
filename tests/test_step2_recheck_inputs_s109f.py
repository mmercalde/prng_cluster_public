#!/usr/bin/env python3
"""
GATE SUITE — s109f: Step 2/3 use-time ramdisk re-check, Steps 2-6 preflight inputs,
gpu_cleanup GPU probe (2026-12-05)
=====================================================================================
Standalone. Fakes only: PATH shims for `ssh`, `scp` and `python3` (the last only to catch
`scripts_coordinator.py`; everything else goes to the real interpreter). The fake ssh maps
each host to a folder under the temp world and runs ONLY the two probe commands this suite
is about (the ramdisk re-check probe and the preflight GPU probe); any other remote command
is logged and answered with exit 0. No rig is contacted, no GPU is used. File contents are
synthetic; no real draw value is read or printed.

WHAT THIS PROVES
  Q3  ramdisk_use_recheck, inlined in both step scripts (owner ruling 2026-12-05 21:56, pt 3)
        R-OK        all copies match -> every node kept, rc 0, no WARNING
        R-MISSING   a copy deleted on one node -> WARNING names node + file; node moved to
                    the down list; others kept
        R-DIFF      a copy with other bytes -> WARNING "sha256 ... != source"; refused
        R-NOREADY   .ready gone -> refused, names .ready
        R-NODIR     the whole step dir gone (run-1 shape) -> refused
        R-UNREACH   ssh exit 255 -> refused (UNAVAILABLE), never kept
        R-TRUNC     reply with every digest right but no end marker -> refused
        R-LOCAL     localhost copy bad -> rc 1 (callers stop before dispatch)
        R-NONE      no verified node given -> rc 1
        R-ONLYVER   only nodes on the verified list are probed, one ssh each
        R-PIPEFAIL  40 files under set -euo pipefail -> no false refusal
        R-NODATA    output carries names and 12-hex digests only, no file content
        R-SAME      the Step 2 and Step 3 inlined blocks are byte-identical
      Step 2 script segment (run_scorer_meta_optimizer.sh, code push .. dispatch, real text)
        S2-GOOD     all good -> scripts_coordinator gets all 4 nodes, no --config; the re-check
                    probes run AFTER the code-push scp and BEFORE dispatch
        S2-MISSING  one CT's copy deleted -> that CT is out of TFM_STEP23_VERIFIED_NODES and of
                    the --config dispatch file; WARNING names it
        S2-LOCAL    localhost copy bad -> exit 3, scripts_coordinator never started
      Step 3 script segment (run_step3_full_scoring.sh, allow-list .. Phase 3, real text)
        S3-GOOD     off, all good -> all nodes; re-check after the chunk scp, before dispatch
        S3-MISSING  off, one CT's history copy deleted -> CT out of dispatch, WARNING
        S3-ON-SKIP  on -> no re-check probe (on jobs read the on-only dir, worker-checked)
  F-1 preflight_check.py STEP_INPUTS for steps 2-6
        I-STEPS     each step's list is exactly the verified file set; each single missing
                    file is reported
        I-HARD      a missing input, through WATCHER's real _run_preflight_check +
                    classify_preflight_failure, is HARD for steps 2-5 (6 lists none)
        I-PRESENT   all inputs present -> WATCHER's preflight passes (no false block)
        I-MANIFEST  relation to agent_manifests required_inputs pinned (2,3,4 equal; 5 and 6
                    the documented differences)
        I-RUNTREE   read-only: every listed input exists in the run06r1b run tree
  F-3 gpu_cleanup.verify_gpu_health_after_cleanup
        G-OK / G-NOBIN / G-SSH / G-EXIT   OK 8 / UNAVAILABLE (None, never 0) x3
        G-TEXT      status text: '8 GPUs' only when observed
        G-POSTBATCH post_batch_cleanup(verify=True) warns with UNAVAILABLE, returns True
  MUTANTS (each APPLIED, EXECUTED, DETECTED — an exception is not a detection)
        M-NOCMP     digest comparison removed            -> R-DIFF red
        M-NOREADY   .ready test removed                  -> R-NOREADY red
        M-NOEND     end-marker test removed              -> R-TRUNC red
        M-NOMOVE    refused node not put on the down list -> R-MISSING red
        M-S2-BASE   Step 2 segment as at 1637ebe          -> S2-MISSING red
        M-S3-BASE   Step 3 segment as at 1637ebe          -> S3-MISSING red
        M-OLD-INPUTS STEP_INPUTS as at 1637ebe            -> I-STEPS red
        M-SOFTTEXT  failure text back to "Missing inputs" -> I-HARD red
        M-OLD-VERIFY verify_gpu_health_after_cleanup as at 1637ebe -> G-NOBIN red

RUN:  source ~/venvs/torch/bin/activate
      TMPDIR=<your folder>/tmp python3 -u tests/test_step2_recheck_inputs_s109f.py
"""

import contextlib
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

BASE_REV = "1637ebe"
RIGS = ["192.168.3.120", "192.168.3.154", "192.168.3.162"]
RUN_TREE = Path("/home/michael/run06r1b_20261205")
REAL_PY = sys.executable
CONTENT_MARK = "SYNTH_CONTENT_MARKER_7f3a"

GREEN, RED, YELLOW, RESET = "\033[92m", "\033[91m", "\033[93m", "\033[0m"
_RESULTS = []


def record(name, ok, detail=""):
    tag = f"{GREEN}PASS{RESET}" if ok else f"{RED}FAIL{RESET}"
    _RESULTS.append((name, bool(ok)))
    print(f"  [{tag}] {name:<13} {detail}")


def unavailable(name, detail=""):
    _RESULTS.append((name, False))
    print(f"  [{YELLOW}UNAVAIL{RESET}] {name:<13} {detail}")


def run_arm(name, fn):
    try:
        ok, detail = fn()
    except Exception as e:
        ok, detail = False, f"EXCEPTION {type(e).__name__}: {e}"
    record(name, ok, detail)
    return ok


def mutant(name, apply, arm, restore=lambda: None):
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


def git_show(path):
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_REV}:{path}"],
                       capture_output=True, text=True, timeout=30)
    return r.stdout if r.returncode == 0 else None


# ──────────────────────────────────────────────────────────────────────────────
# Fakes
# ──────────────────────────────────────────────────────────────────────────────
SSH_SHIM = r"""#!/usr/bin/env bash
# Fake ssh. Drops options, strips user@, logs, then: refuse (255) for FAKE_SSH_DOWN hosts;
# run the ramdisk re-check probe with $FAKE_RD mapped to this host's folder; run the GPU probe
# (or the 1637ebe rocm-smi line) with HOME and PATH confined; log anything else and exit 0.
while [ $# -gt 0 ]; do
  case "$1" in -o) shift 2 ;; -*) shift ;; *) break ;; esac
done
host="${1#*@}"; shift
cmd="$*"
kind=OTHER
case "$cmd" in *S109F_END*) kind=PROBE ;; *TFM_PROBE_STATUS*|*"rocm-smi --showuse"*) kind=GPU ;; esac
echo "ssh $host $kind" >> "$FAKE_DIR/seq.log"
for d in $FAKE_SSH_DOWN; do
  if [ "$d" = "$host" ]; then echo "ssh: connect to host $host port 22: No route to host" >&2; exit 255; fi
done
export HOME="$FAKE_DIR/home"
case "$kind" in
  PROBE)
    cmd="${cmd//$FAKE_RD/$FAKE_DIR/hosts/$host/rd}"
    for t in $FAKE_TRUNC; do
      if [ "$t" = "$host" ]; then bash -c "$cmd" | grep -v '^S109F_END$'; exit 0; fi
    done
    exec bash -c "$cmd" ;;
  GPU)
    PATH="/usr/bin:/bin" exec bash -c "$cmd" ;;
  *) exit 0 ;;
esac
"""

SCP_SHIM = r"""#!/usr/bin/env bash
echo "scp $*" >> "$FAKE_DIR/seq.log"
exit 0
"""

PY_SHIM = r"""#!/usr/bin/env bash
if [ "${1:-}" = "scripts_coordinator.py" ]; then
  echo "COORD verified=[${TFM_STEP23_VERIFIED_NODES-<unset>}] args=$*" >> "$FAKE_DIR/seq.log"
  exit 0
fi
exec "$REAL_PY" "$@"
"""


def _write_exec(path: Path, body: str):
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


STEP2_FILES = ["bidirectional_survivors_binary.npz", "train_history.json", "holdout_history.json"]
STEP3_FILES = ["bidirectional_survivors_binary.npz", "optimal_scorer_config.json",
               "train_history.json", "holdout_history.json"]


class World:
    """Temp world: bin/ shims first on PATH; src/ = the source files; local_rd = localhost's
    ramdisk dir ($FAKE_RD); hosts/<h>/rd = each rig's copy of it."""

    def __init__(self, files=STEP2_FILES, hosts=RIGS, down=(), trunc=()):
        self.dir = Path(tempfile.mkdtemp(prefix="s109f_"))
        self.bin = self.dir / "bin"
        self.bin.mkdir()
        (self.dir / "home").mkdir()
        _write_exec(self.bin / "ssh", SSH_SHIM)
        _write_exec(self.bin / "scp", SCP_SHIM)
        _write_exec(self.bin / "python3", PY_SHIM)
        self.src = self.dir / "src"
        self.src.mkdir()
        self.files = list(files)
        for i, f in enumerate(self.files):
            (self.src / f).write_text(f"{CONTENT_MARK} {i} {f}\n")
        self.rd = self.dir / "local_rd"
        self.hosts = list(hosts)
        for d in [self.rd] + [self.host_rd(h) for h in self.hosts]:
            d.mkdir(parents=True)
            for f in self.files:
                shutil.copy(self.src / f, d / f)
            (d / ".ready").touch()
        self.env = {"FAKE_DIR": str(self.dir), "FAKE_RD": str(self.rd),
                    "FAKE_SSH_DOWN": " ".join(down), "FAKE_TRUNC": " ".join(trunc),
                    "REAL_PY": REAL_PY,
                    "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}"}

    def host_rd(self, h):
        return self.dir / "hosts" / h / "rd"

    def rd_of(self, h):
        return self.rd if h == "localhost" else self.host_rd(h)

    def seq(self):
        p = self.dir / "seq.log"
        return p.read_text().splitlines() if p.exists() else []

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def run_bash(self, script, cwd=None):
        env = dict(os.environ)
        env.update(self.env)
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                              env=env, cwd=cwd or str(self.dir), timeout=120)


@contextlib.contextmanager
def world(**kw):
    w = World(**kw)
    try:
        yield w
    finally:
        w.close()


# ──────────────────────────────────────────────────────────────────────────────
# Q3: ramdisk_use_recheck (the function)
# ──────────────────────────────────────────────────────────────────────────────
BLOCK_START = "# >>> s109f ramdisk_use_recheck"
BLOCK_END = "# <<< s109f ramdisk_use_recheck"


def recheck_block(text):
    """The inlined ramdisk_use_recheck block, markers included."""
    i = text.index(BLOCK_START)
    j = text.index(BLOCK_END, i) + len(BLOCK_END)
    return text[i:j] + "\n"


_RC_DIR = Path(tempfile.mkdtemp(prefix="s109f_block_"))
RECHECK = _RC_DIR / "recheck_block.sh"     # extracted from the Step 2 script, the shipped text
RECHECK.write_text(recheck_block((REPO / "run_scorer_meta_optimizer.sh").read_text()))
_recheck_src = {"path": RECHECK}      # a mutant points this at a mutated copy


def arm_r_same():
    a = recheck_block((REPO / "run_scorer_meta_optimizer.sh").read_text())
    b = recheck_block((REPO / "run_step3_full_scoring.sh").read_text())
    return (a == b and "ramdisk_use_recheck() {" in a), \
        f"Step 2 and Step 3 blocks identical: {a == b} ({len(a.splitlines())} lines)"


def call_recheck(w, verified, down="", files=None, preload=True):
    files = files or w.files
    srcs = " ".join(str(w.src / f) for f in files)
    # the real ramdisk_preload.sh defines verify_ramdisk_files; the block runs only behind it
    stand_in = "verify_ramdisk_files() { return 0; }\n" if preload else ""
    script = f"""set -euo pipefail
{stand_in}source '{_recheck_src['path']}'
RAMDISK_DIR='{w.rd}'
_RAMDISK_VERIFIED_NODES='{verified}'
_RAMDISK_DOWN_NODES='{down}'
rc=0
ramdisk_use_recheck "Step 2" {srcs} || rc=$?
echo "RC=$rc"
echo "V=[$_RAMDISK_VERIFIED_NODES]"
echo "D=[$_RAMDISK_DOWN_NODES]"
"""
    p = w.run_bash(script)
    out = p.stdout + p.stderr

    def _get(tag):
        for line in p.stdout.splitlines():
            if line.startswith(tag):
                return line[len(tag):]
        return None
    rc = _get("RC=")
    v = (_get("V=") or "[]").strip("[]").split()
    d = (_get("D=") or "[]").strip("[]").split()
    return (int(rc) if rc is not None else None), v, d, out


ALL = "localhost " + " ".join(RIGS)


def _warn_lines(out):
    return [l for l in out.splitlines() if l.startswith("WARNING:")]


def arm_r_ok():
    with world() as w:
        rc, v, d, out = call_recheck(w, ALL)
    return (rc == 0 and v == ["localhost"] + RIGS and d == [] and not _warn_lines(out)), \
        f"rc={rc} V={v} D={d}"


def arm_r_missing():
    with world() as w:
        (w.host_rd(RIGS[1]) / "train_history.json").unlink()
        rc, v, d, out = call_recheck(w, ALL)
    warn = _warn_lines(out)
    ok = (rc == 0 and v == ["localhost", RIGS[0], RIGS[2]] and d == [RIGS[1]]
          and len(warn) == 1 and RIGS[1] in warn[0] and "train_history.json: missing" in warn[0]
          and "no jobs go to" in warn[0])
    return ok, f"rc={rc} V={v} D={d} warn={warn[:1]}"


def arm_r_stub():
    # a harness whose preload stub defines no verify_ramdisk_files: NOTE, no re-check, lists kept
    with world() as w:
        (w.host_rd(RIGS[1]) / "train_history.json").unlink()
        rc, v, d, out = call_recheck(w, ALL, preload=False)
    ok = (rc == 0 and v == ["localhost"] + RIGS and d == [] and not _warn_lines(out)
          and "use-time re-check skipped" in out)
    return ok, f"rc={rc} V={v} D={d} note={'use-time re-check skipped' in out}"


def arm_r_diff():
    with world() as w:
        (w.host_rd(RIGS[2]) / "bidirectional_survivors_binary.npz").write_text("other bytes\n")
        rc, v, d, out = call_recheck(w, ALL)
    warn = _warn_lines(out)
    ok = (rc == 0 and RIGS[2] not in v and d == [RIGS[2]] and len(warn) == 1
          and "bidirectional_survivors_binary.npz: sha256" in warn[0] and "!= source" in warn[0])
    return ok, f"rc={rc} V={v} D={d}"


def arm_r_noready():
    with world() as w:
        (w.host_rd(RIGS[0]) / ".ready").unlink()
        rc, v, d, out = call_recheck(w, ALL)
    warn = _warn_lines(out)
    ok = rc == 0 and d == [RIGS[0]] and RIGS[0] not in v and warn and ".ready: missing" in warn[0]
    return bool(ok), f"rc={rc} V={v} D={d}"


def arm_r_nodir():
    with world() as w:
        for h in RIGS:                                   # run-1 shape: gone on every CT
            shutil.rmtree(w.host_rd(h))
        rc, v, d, out = call_recheck(w, ALL)
    warn = _warn_lines(out)
    ok = (rc == 0 and v == ["localhost"] and d == RIGS and len(warn) == 3
          and all("directory missing" in x for x in warn))
    return ok, f"rc={rc} V={v} D={d} warnings={len(warn)}"


def arm_r_unreach():
    with world(down=[RIGS[1]]) as w:
        rc, v, d, out = call_recheck(w, ALL)
    warn = _warn_lines(out)
    ok = rc == 0 and d == [RIGS[1]] and RIGS[1] not in v and warn and "UNAVAILABLE" in warn[0]
    return bool(ok), f"rc={rc} V={v} D={d}"


def arm_r_trunc():
    with world(trunc=[RIGS[0]]) as w:
        rc, v, d, out = call_recheck(w, ALL)
    warn = _warn_lines(out)
    ok = rc == 0 and d == [RIGS[0]] and RIGS[0] not in v and warn and "UNAVAILABLE" in warn[0]
    return bool(ok), f"rc={rc} V={v} D={d}"


def arm_r_local():
    with world() as w:
        (w.rd / "holdout_history.json").write_text("stale\n")
        rc, v, d, out = call_recheck(w, ALL)
    ok = rc == 1 and "localhost" in d and "stopping before dispatch" in out
    return ok, f"rc={rc} V={v} D={d}"


def arm_r_none():
    with world() as w:
        rc, v, d, out = call_recheck(w, "", down=" ".join(RIGS))
        probes = [l for l in w.seq() if l.endswith(" PROBE")]
    return (rc == 1 and not probes), f"rc={rc} probes={len(probes)}"


def arm_r_onlyver():
    with world() as w:
        rc, v, d, out = call_recheck(w, f"localhost {RIGS[0]} {RIGS[2]}", down=RIGS[1])
        probes = [l.split()[1] for l in w.seq() if l.endswith(" PROBE")]
    ok = rc == 0 and probes == [RIGS[0], RIGS[2]] and d == [RIGS[1]]
    return ok, f"probed={probes} D={d}"


def arm_r_pipefail():
    files = [f"f{i:02d}.json" for i in range(40)]
    with world(files=files) as w:
        rc, v, d, out = call_recheck(w, ALL)
    return (rc == 0 and v == ["localhost"] + RIGS and d == []), f"rc={rc} kept={len(v)} files=40"


def arm_r_nodata():
    with world() as w:
        (w.host_rd(RIGS[0]) / "train_history.json").write_text("changed\n")
        rc, v, d, out = call_recheck(w, ALL)
    return (CONTENT_MARK not in out and "!= source" in out), "no file content in output"


# ──────────────────────────────────────────────────────────────────────────────
# Q3: the real script text, run between two markers with shims
# ──────────────────────────────────────────────────────────────────────────────
def _segment(text, start, end):
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if start in l)
    j = next(k for k, l in enumerate(lines) if k > i and end in l)
    return "\n".join(lines[i:j]) + "\n"


def _tree(w, files):
    tree = w.dir / "tree"
    tree.mkdir()
    for f in files:
        shutil.copy(w.src / f, tree / f)
    shutil.copy(REPO / "ramdisk_preload.sh", tree / "ramdisk_preload.sh")
    for f in ("survivor_scorer.py", "reinforcement_engine.py", "scorer_trial_worker.py"):
        (tree / f).write_text("# stub\n")
    (tree / "distributed_config.json").write_text(json.dumps({"nodes": [
        {"hostname": "localhost", "gpu_count": 1, "python_env": "python3"}] + [
        {"hostname": h, "gpu_count": 8} for h in RIGS]}))
    return tree


def _prelude(w, step):
    return f"""set -euo pipefail
export TFM_RIG_PROFILE=config
unset TFM_RIG_SET_ID _RAMDISK_NODES_CACHED _RAMDISK_NODE_LIST _RAMDISK_NODES_KEY
export RAMDISK_STEP_ID={step}
source ./ramdisk_preload.sh
RAMDISK_DIR='{w.rd}'
_RAMDISK_VERIFIED_NODES='{ALL}'
_RAMDISK_DOWN_NODES=''
export _RAMDISK_VERIFIED_NODES _RAMDISK_DOWN_NODES
"""


def run_step2_segment(w, script_text):
    tree = _tree(w, STEP2_FILES)
    seg = _segment(script_text, "# CRITICAL: Push latest code",
                   "# Rest of script (collection + Optuna reporting)")
    body = _prelude(w, 2) + """SURVIVORS=bidirectional_survivors_binary.npz
TRAIN_HISTORY=train_history.json
HOLDOUT_HISTORY=holdout_history.json
EXIT_INPUT_REFUSED=3
""" + _fn_defs(script_text, STEP3_OUTSIDE_FNS) + seg + "echo SEGMENT_DONE\n"
    (tree / "seg2.sh").write_text(body)
    env = dict(os.environ)
    env.update(w.env)
    p = subprocess.run(["bash", str(tree / "seg2.sh")], capture_output=True, text=True,
                       env=env, cwd=str(tree), timeout=120)
    return p, tree


def _coord(w):
    return [l for l in w.seq() if l.startswith("COORD ")]


def _order_ok(w, copy_prefix):
    s = w.seq()
    copies = [k for k, l in enumerate(s) if l.startswith(copy_prefix)]
    probes = [k for k, l in enumerate(s) if l.endswith(" PROBE")]
    coord = [k for k, l in enumerate(s) if l.startswith("COORD ")]
    return bool(copies and probes and coord and max(copies) < min(probes)
                and max(probes) < min(coord))


def _verified_of(coord_line):
    return coord_line.split("verified=[", 1)[1].split("]", 1)[0].split()


def arm_s2_good(script_text=None):
    script_text = script_text or (REPO / "run_scorer_meta_optimizer.sh").read_text()
    with world() as w:
        p, tree = run_step2_segment(w, script_text)
        c = _coord(w)
        order = _order_ok(w, "scp ")
    ok = (p.returncode == 0 and len(c) == 1 and _verified_of(c[0]) == ["localhost"] + RIGS
          and "--config" not in c[0] and order)
    return ok, f"rc={p.returncode} coord={c[:1]} order={order}"


def arm_s2_missing(script_text=None):
    script_text = script_text or (REPO / "run_scorer_meta_optimizer.sh").read_text()
    with world() as w:
        (w.host_rd(RIGS[1]) / "bidirectional_survivors_binary.npz").unlink()
        p, tree = run_step2_segment(w, script_text)
        c = _coord(w)
        cfg_nodes = None
        disp = tree / "step2_dispatch_nodes.json"
        if disp.exists():
            cfg_nodes = [n["hostname"] for n in json.loads(disp.read_text())["nodes"]]
    out = p.stdout + p.stderr
    ok = (p.returncode == 0 and len(c) == 1 and RIGS[1] not in _verified_of(c[0])
          and "--config step2_dispatch_nodes.json" in c[0]
          and cfg_nodes is not None and RIGS[1] not in cfg_nodes
          and any(RIGS[1] in l and "bidirectional_survivors_binary.npz" in l
                  for l in _warn_lines(out)))
    return ok, (f"rc={p.returncode} verified={_verified_of(c[0]) if c else None} "
                f"dispatch_cfg={cfg_nodes}")


def arm_s2_local():
    script_text = (REPO / "run_scorer_meta_optimizer.sh").read_text()
    with world() as w:
        (w.rd / "train_history.json").write_text("stale\n")
        p, tree = run_step2_segment(w, script_text)
        c = _coord(w)
    return (p.returncode == 3 and not c and "SEGMENT_DONE" not in p.stdout), \
        f"rc={p.returncode} coordinator_started={bool(c)}"


def _fn_defs(text, names):
    """[lead 2026-12-13, owner 08:35; package_s321a] the Step 3 block cut out below calls shell
    helpers that the one-dataset package defines above it (_r3_sha, _step3_run_dirs). Their
    definitions are copied, as written in the script, in front of the block. A name the script does
    not define is skipped, so the script before the package is run exactly as before."""
    lines, out = text.splitlines(), []
    for n in names:
        starts = [k for k, l in enumerate(lines) if l.startswith(n + "() {") or l.startswith(n + "(){")]
        if not starts:
            continue
        i = starts[0]
        if lines[i].rstrip().endswith("}"):
            out.append(lines[i])
            continue
        j = next(k for k in range(i + 1, len(lines)) if lines[k] == "}")
        out.extend(lines[i:j + 1])
    return "\n".join(out) + ("\n" if out else "")

STEP3_OUTSIDE_FNS = ("_r3_sha", "_step3_run_dirs")

def run_step3_segment(w, script_text, apply="off"):
    tree = _tree(w, STEP3_FILES)
    (tree / "scoring_chunks").mkdir()
    (tree / "scoring_chunks" / "chunk_0000.json").write_text("[]")
    seg = _segment(script_text, '# [s57f B-1] allow-list (owner 2026-12-02 13:04, "lets check the rigs"): off',
                   'echo "✓ Job execution complete"')
    body = _prelude(w, 3) + f"""STEP2_APPLY={apply}
REMOTE_NODES='{" ".join(RIGS)}'
REMOTE_USER=michael
REMOTE_BASE='{w.dir}/remote_base'
PYTHON_LOCAL=python3
TRAIN_HISTORY=train_history.json
HOLDOUT_HISTORY=holdout_history.json
STEP2_HIST_SUB=step2_on_history/x_y
""" + _fn_defs(script_text, STEP3_OUTSIDE_FNS) + seg + "echo SEGMENT_DONE\n"
    (tree / "seg3.sh").write_text(body)
    env = dict(os.environ)
    env.update(w.env)
    p = subprocess.run(["bash", str(tree / "seg3.sh")], capture_output=True, text=True,
                       env=env, cwd=str(tree), timeout=120)
    return p, tree


def arm_s3_good():
    with world(files=STEP3_FILES) as w:
        p, tree = run_step3_segment(w, (REPO / "run_step3_full_scoring.sh").read_text())
        c = _coord(w)
        order = _order_ok(w, "scp -q scoring_chunks")
    ok = (p.returncode == 0 and len(c) == 1 and _verified_of(c[0]) == ["localhost"] + RIGS
          and "--config distributed_config.json" in c[0] and order)
    return ok, f"rc={p.returncode} coord={c[:1]} order={order}"


def arm_s3_missing(script_text=None):
    script_text = script_text or (REPO / "run_step3_full_scoring.sh").read_text()
    with world(files=STEP3_FILES) as w:
        (w.host_rd(RIGS[2]) / "holdout_history.json").unlink()
        p, tree = run_step3_segment(w, script_text)
        c = _coord(w)
        cfg_nodes = None
        disp = tree / "step3_dispatch_nodes.json"
        if disp.exists():
            cfg_nodes = [n["hostname"] for n in json.loads(disp.read_text())["nodes"]]
    out = p.stdout + p.stderr
    ok = (p.returncode == 0 and len(c) == 1 and RIGS[2] not in _verified_of(c[0])
          and cfg_nodes is not None and RIGS[2] not in cfg_nodes
          and any(RIGS[2] in l and "holdout_history.json" in l for l in _warn_lines(out)))
    return ok, (f"rc={p.returncode} verified={_verified_of(c[0]) if c else None} "
                f"dispatch_cfg={cfg_nodes}")


def arm_s3_on_skip():
    with world(files=STEP3_FILES) as w:
        p, tree = run_step3_segment(w, (REPO / "run_step3_full_scoring.sh").read_text(), apply="on")
        probes = [l for l in w.seq() if l.endswith(" PROBE")]
        c = _coord(w)
    return (p.returncode == 0 and not probes and len(c) == 1), \
        f"rc={p.returncode} probes={len(probes)} coord={len(c)}"


# ──────────────────────────────────────────────────────────────────────────────
# F-1: STEP_INPUTS for steps 2-6
# ──────────────────────────────────────────────────────────────────────────────
EXPECTED_INPUTS = {   # verified against the scripts and run06r1b EXEC CMD lines (report)
    2: ["bidirectional_survivors_binary.npz", "train_history.json", "holdout_history.json"],
    3: ["bidirectional_survivors_binary.npz", "optimal_scorer_config.json",
        "train_history.json", "holdout_history.json"],
    4: ["optimal_window_config.json", "train_history.json"],
    5: ["survivors_with_scores.json", "train_history.json"],
    6: [],      # on purpose (preflight_check.py STEP_INPUTS comment; G7 of test_preflight_gpu_probe)
}


@contextlib.contextmanager
def in_dir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _touch_inputs(root: Path, names):
    for n in names:
        (root / n).parent.mkdir(parents=True, exist_ok=True)
        (root / n).write_text("{}")


def local_only_checker(root: Path):
    cfg = root / "distributed_config.json"
    cfg.write_text(json.dumps({"nodes": [{"hostname": "localhost", "gpu_count": 1}]}))
    return PF.PreflightChecker(config_file=str(cfg), repo_root=str(root))


def arm_i_steps():
    bad = []
    for step, want in EXPECTED_INPUTS.items():
        if list(PF.PreflightChecker.STEP_INPUTS.get(step, [])) != want:
            bad.append(f"step{step}:list={PF.PreflightChecker.STEP_INPUTS.get(step)}")
            continue
        for gone in want:
            root = Path(tempfile.mkdtemp(prefix="s109f_in_"))
            try:
                _touch_inputs(root, [n for n in want if n != gone])
                with in_dir(root):
                    r = local_only_checker(root).check_step_inputs(step)
                if r["all_present"] or r["missing"] != [gone]:
                    bad.append(f"step{step}:{gone}:{r}")
            finally:
                shutil.rmtree(root, ignore_errors=True)
    return not bad, (f"bad={bad[:3]}" if bad else "2-6 lists exact; each missing file reported")


def _watcher_preflight(step, present):
    import agents.watcher_agent as W
    root = Path(tempfile.mkdtemp(prefix="s109f_w_"))
    saved = W.PreflightChecker
    try:
        if present:
            _touch_inputs(root, EXPECTED_INPUTS[step])
        checker = local_only_checker(root)
        W.PreflightChecker = lambda: checker
        with in_dir(root), contextlib.redirect_stdout(io.StringIO()):
            passed, msg = W.WatcherAgent._run_preflight_check(object(), step)
        cls = W.classify_preflight_failure(msg) if not passed else "PASSED"
        return passed, cls, msg
    finally:
        W.PreflightChecker = saved
        shutil.rmtree(root, ignore_errors=True)


def arm_i_hard():
    out = []
    for step in (2, 3, 4, 5):
        passed, cls, msg = _watcher_preflight(step, present=False)
        out.append((step, (not passed) and cls == "HARD" and "rimary input missing" in msg, cls))
    return all(x for _, x, _ in out), " ".join(f"s{s}={c}" for s, _, c in out)


def arm_i_present():
    out = []
    for step in (2, 3, 4, 5, 6):
        passed, cls, msg = _watcher_preflight(step, present=True)
        out.append((step, passed, msg if not passed else ""))
    bad = [(s, m[:120]) for s, p, m in out if not p]
    return not bad, (f"blocked={bad}" if bad else "steps 2-6 pass with their inputs present (6: none listed)")


MANIFESTS = {2: "scorer_meta.json", 3: "full_scoring.json", 4: "ml_meta.json",
             5: "reinforcement.json", 6: "prediction.json"}


def arm_i_manifest():
    rel = {}
    for step, m in MANIFESTS.items():
        req = set(json.loads((REPO / "agent_manifests" / m).read_text())["required_inputs"])
        ours = set(PF.PreflightChecker.STEP_INPUTS[step])
        rel[step] = (sorted(req - ours), sorted(ours - req))
    want = {2: ([], []), 3: ([], []), 4: ([], []),
            5: (["reinforcement_engine_config.json"], []),
            6: (["forward_survivors.json", "models/reinforcement/best_model.meta.json",
                 "optimal_window_config.json", "survivors_with_scores.json"], [])}
    return rel == want, f"(manifest-only, preflight-only)={rel}"


def arm_i_runtree():
    if not RUN_TREE.is_dir():
        return False, f"{RUN_TREE} absent (UNAVAILABLE)"
    missing = [(s, n) for s, names in EXPECTED_INPUTS.items() for n in names
               if not (RUN_TREE / n).exists()]
    return not missing, f"missing in run06r1b: {missing}" if missing else \
        "every Steps 2-6 input exists in run06r1b (names only checked)"


# ──────────────────────────────────────────────────────────────────────────────
# F-3: gpu_cleanup.verify_gpu_health_after_cleanup
# ──────────────────────────────────────────────────────────────────────────────
@contextlib.contextmanager
def gpu_world(rocm=None, down=()):
    """rocm: None = no rocm-smi anywhere; 'ok' = 8 devices; 'exit2' = exits 2."""
    w = World(files=[], hosts=[], down=down)
    saved_env = {k: os.environ.get(k) for k in w.env}
    saved_fb = PF.ROCM_SMI_FALLBACK_PATHS
    fake = w.dir / "rocm-smi"
    if rocm == "ok":
        _write_exec(fake, "#!/bin/bash\necho '=== ROCm ==='\n"
                    + "".join(f"echo '{i}       1     0x73ff   gfx1032'\n" for i in range(8)))
    elif rocm == "exit2":
        _write_exec(fake, "#!/bin/bash\necho broken >&2\nexit 2\n")
    PF.ROCM_SMI_FALLBACK_PATHS = (str(fake),)
    os.environ.update(w.env)
    try:
        yield w
    finally:
        PF.ROCM_SMI_FALLBACK_PATHS = saved_fb
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        w.close()


def arm_g_ok(mod=GC):
    with gpu_world("ok"):
        h = mod.verify_gpu_health_after_cleanup("rig-a")
    return (h.get("status") == "OK" and h["gpu_count"] == 8 and h["healthy"]), \
        f"status={h.get('status')} count={h['gpu_count']}"


def arm_g_nobin(mod=GC):
    with gpu_world(None):
        h = mod.verify_gpu_health_after_cleanup("rig-a")
    return (h.get("status") == "UNAVAILABLE" and h["gpu_count"] is None and not h["healthy"]), \
        f"status={h.get('status')} count={h['gpu_count']} reason={h.get('reason')}"


def arm_g_ssh():
    with gpu_world("ok", down=["rig-a"]):
        h = GC.verify_gpu_health_after_cleanup("rig-a")
    return (h["status"] == "UNAVAILABLE" and h["gpu_count"] is None
            and h["reason"] == "ssh_exit_255"), f"status={h['status']} reason={h['reason']}"


def arm_g_exit():
    with gpu_world("exit2"):
        h = GC.verify_gpu_health_after_cleanup("rig-a")
    return (h["status"] == "UNAVAILABLE" and h["gpu_count"] is None
            and h["reason"] == "rocm_smi_exit_2"), f"status={h['status']} reason={h['reason']}"


def arm_g_text():
    a = GC._health_text({"status": "OK", "gpu_count": 8})
    b = GC._health_text({"status": "UNAVAILABLE", "gpu_count": None, "reason": "ssh_exit_255"})
    return (a == "8 GPUs" and "UNAVAILABLE" in b and "0 GPUs" not in b), f"{a!r} / {b!r}"


def arm_g_postbatch():
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    lg = logging.getLogger(GC.__name__)
    old = lg.level
    lg.addHandler(h)
    lg.setLevel(logging.WARNING)
    try:
        with gpu_world(None):
            ret = GC.post_batch_cleanup(["rig-a"], verify=True)
    finally:
        lg.removeHandler(h)
        lg.setLevel(old)
    text = buf.getvalue()
    return (ret is True and "UNAVAILABLE" in text and "rig-a" in text), \
        f"returned={ret} warning_has_UNAVAILABLE={'UNAVAILABLE' in text}"


# ──────────────────────────────────────────────────────────────────────────────
# Mutants
# ──────────────────────────────────────────────────────────────────────────────
def _text_mutant(name, old, new, arm):
    src = RECHECK.read_text()
    tmpdir = Path(tempfile.mkdtemp(prefix="s109f_mut_"))
    mpath = tmpdir / "ramdisk_recheck.sh"

    def apply():
        if src.count(old) != 1:
            return False
        mpath.write_text(src.replace(old, new))
        _recheck_src["path"] = mpath
        return True

    def restore():
        _recheck_src["path"] = RECHECK
    mutant(name, apply, arm, restore)
    shutil.rmtree(tmpdir, ignore_errors=True)


def run_mutants():
    _text_mutant("M-NOCMP", 'elif [ "$got" != "${_RC_WANT[$n]}" ]; then', 'elif false; then',
                 arm_r_diff)
    _text_mutant("M-NOREADY", '[ "$ready" -eq 1 ] || echo "$dir/.ready: missing"', ':',
                 arm_r_noready)
    _text_mutant("M-NOEND", 'if [ "$rc" -ne 0 ] || [ "$ended" -ne 1 ]; then',
                 'if [ "$rc" -ne 0 ]; then', arm_r_trunc)
    _text_mutant("M-NOMOVE", '_RAMDISK_DOWN_NODES="${_RAMDISK_DOWN_NODES:-}$refused"', ':',
                 arm_r_missing)
    _gate = 'if ! declare -F verify_ramdisk_files >/dev/null; then'
    _text_mutant("M-SKIPALL", _gate, 'if true; then', arm_r_missing)
    _text_mutant("M-NOGATE", _gate, 'if false; then', arm_r_stub)

    base2 = git_show("run_scorer_meta_optimizer.sh")
    base3 = git_show("run_step3_full_scoring.sh")
    if base2 is None or base3 is None:
        unavailable("M-S*-BASE", f"git show {BASE_REV} failed")
    else:
        mutant("M-S2-BASE", lambda: "ramdisk_use_recheck" not in base2,
               lambda: arm_s2_missing(base2))
        mutant("M-S3-BASE", lambda: "ramdisk_use_recheck" not in base3,
               lambda: arm_s3_missing(base3))

    saved_inputs = dict(PF.PreflightChecker.STEP_INPUTS)
    base_inputs = {1: [], 2: ["bidirectional_survivors.json", "optimal_window_config.json"],
                   3: ["bidirectional_survivors_binary.npz", "optimal_scorer_config.json"],
                   4: ["survivors_with_scores.json"], 5: ["survivors_with_scores.json"], 6: []}

    def _old_inputs():
        pf_base = git_show("preflight_check.py")
        if pf_base is None or "\"bidirectional_survivors.json\", \"optimal_window_config.json\"" \
                not in pf_base:
            return False
        PF.PreflightChecker.STEP_INPUTS = base_inputs
        return True
    mutant("M-OLD-INPUTS", _old_inputs, arm_i_steps,
           lambda: setattr(PF.PreflightChecker, "STEP_INPUTS", saved_inputs))

    saved_prefix = PF.STEP_INPUT_FAILURE_PREFIX

    def _soft():
        PF.STEP_INPUT_FAILURE_PREFIX = "Missing inputs"
        return True
    mutant("M-SOFTTEXT", _soft, arm_i_hard,
           lambda: setattr(PF, "STEP_INPUT_FAILURE_PREFIX", saved_prefix))

    gc_base = git_show("gpu_cleanup.py")
    if gc_base is None:
        unavailable("M-OLD-VERIFY", f"git show {BASE_REV}:gpu_cleanup.py failed")
    else:
        mod = types.ModuleType("gc_base")
        mod.__file__ = str(REPO / "gpu_cleanup.py")
        exec(compile(gc_base, f"{BASE_REV}:gpu_cleanup.py", "exec"), mod.__dict__)
        mutant("M-OLD-VERIFY", lambda: "|| echo 0" in gc_base, lambda: arm_g_nobin(mod))


def main():
    logging.basicConfig(level=logging.CRITICAL)
    if not str(Path(tempfile.gettempdir()).resolve()).startswith(str(REPO.resolve())):
        print(f"{YELLOW}note{RESET}: TMPDIR is {tempfile.gettempdir()} (set it inside the work folder)")
    print("Q3  ramdisk_use_recheck")
    for n, f in [("R-OK", arm_r_ok), ("R-MISSING", arm_r_missing), ("R-DIFF", arm_r_diff),
                 ("R-NOREADY", arm_r_noready), ("R-NODIR", arm_r_nodir),
                 ("R-UNREACH", arm_r_unreach), ("R-TRUNC", arm_r_trunc),
                 ("R-LOCAL", arm_r_local), ("R-NONE", arm_r_none), ("R-ONLYVER", arm_r_onlyver),
                 ("R-PIPEFAIL", arm_r_pipefail), ("R-NODATA", arm_r_nodata), ("R-STUB", arm_r_stub),
                 ("R-SAME", arm_r_same)]:
        run_arm(n, f)
    print("Q3  Step 2 / Step 3 script segments")
    for n, f in [("S2-GOOD", arm_s2_good), ("S2-MISSING", arm_s2_missing),
                 ("S2-LOCAL", arm_s2_local), ("S3-GOOD", arm_s3_good),
                 ("S3-MISSING", arm_s3_missing), ("S3-ON-SKIP", arm_s3_on_skip)]:
        run_arm(n, f)
    print("F-1 preflight inputs, steps 2-6")
    for n, f in [("I-STEPS", arm_i_steps), ("I-HARD", arm_i_hard), ("I-PRESENT", arm_i_present),
                 ("I-MANIFEST", arm_i_manifest), ("I-RUNTREE", arm_i_runtree)]:
        run_arm(n, f)
    print("F-3 gpu_cleanup GPU probe")
    for n, f in [("G-OK", arm_g_ok), ("G-NOBIN", arm_g_nobin), ("G-SSH", arm_g_ssh),
                 ("G-EXIT", arm_g_exit), ("G-TEXT", arm_g_text), ("G-POSTBATCH", arm_g_postbatch)]:
        run_arm(n, f)
    print("MUTANTS")
    run_mutants()
    shutil.rmtree(_RC_DIR, ignore_errors=True)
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
