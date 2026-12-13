#!/usr/bin/env python3
"""
scripts/diagnostics/e2e_walk_forward.py -- DEVELOPMENT walk-forward driver (TASK_LOOP_WF,
2026-11-23). NON-CERTIFYING. Every number it writes is DEVELOPMENT evidence on blocks that
have been looked at before; it can never produce a counted verdict.

FRAME (lead decision in logs/e2e_session/TASK_LOOP_COMMON.txt, revised by TASK_LOOP_ADDENDUM_1;
every element is a setting, defaults shown):
  Range [start, end): default start = the earliest workable origin (train >= --min-train-draws
  2000 and, with --labels-after-sieve on, a label window that starts at or after the sieve
  window end), default end = the dataset end. The range is cut into blocks of about
  --block-length 600 draws; with --block-cut date each cut moves forward to a new date.
  For origin block i = [b_i, b_{i+1}):
    train    Step 3 features use [0, T_i) only; T_i = b_i - L (--label-window fixed, L =
             --label-draws 1807, run H's label size), so the train end moves with the origin
    labels   Step 3 holdout labels use [T_i, b_i) only (positional, never session-filtered)
    training Step 5 trains on those labels (shim, one run per family and split seed)
    choice   --model-choice cv (default, the run H winner rule on CV scores), or
             prev_block_hits / prev_block_rank: every family is voted and graded on every
             block, and origin i takes the family that did best on the previous graded
             origin's block (always before b_i). Graded results go back in and change the
             next round. The first origin falls back to cv.
    vote     pools for every draw of block i, learned arm (winner), unlearned arm (Step-1-only
             key), and with prev_block_* one arm per family; sealed at b_i
    grade    block i through the grader in DEVELOPMENT mode, per session and pooled
             (--grade-sessions midday,evening,pooled), against k/1000; rank of the drawn number
             in the vote (RANK_RULE) beside the hits.
  Then block i is inside the train/label history of every later origin.

WHAT IT CALLS (each as a subprocess, each fail-closed on a non-zero exit; nothing retried):
  scripts/diagnostics/e2e_build_run_copy.py   this worktree; per-origin run copy
  scripts/diagnostics/e2e_step3_harness.py    this worktree; Step 3 on that copy
  scripts/diagnostics/e2e_step5_shim.py       this worktree; Step 5 (module unchanged)
  scripts/diagnostics/e2e_step5_check.py      this worktree; per-family checks
  <vote worktree>/scripts/diagnostics/e2e_vote_harness.py   READ ONLY, pinned by sha256
  <grader worktree>/scripts/diagnostics/e2e_grader.py       READ ONLY, pinned by sha256,
                                                            --mode development required
LEAK RULE (checked at run time, before the step that would use the data, and by the
self-test's perturbation gate): no draw at or after the origin block start b_i reaches
labels, training or model choice for origin i. Runtime checks (fail closed, exit 4):
  L1 the run copy's label block is exactly dataset draws [T_i, b_i) and its train history is
     exactly [0, T_i), by length and value
  L2 Step 3's recorded holdout and train inputs are those files (sha256)
  L3 Step 5's --survivors is that origin's Step 3 output (or the shim's derived target file
     made from it) and --lottery-data is the train history [0, T_i)
  L4 the choice uses Step 5 check reports and, for prev_block_*, only grades of blocks that
     end at or before b_i; the winner and every family are frozen (sha256, read-only) before
     the first vote of the origin
  L5 every vote is sealed at b_i (--seal-from b_i) with history = train + labels = [0, b_i)
  L6 every grade is of block i only, with upstream_unseen_from_index = b_i and
     frequency_control_block [0, b_i)
Exit codes: 0 done; 2 refused before anything ran; 3 a step failed (stop, no retry);
            4 a leak check failed; 5 a guard stopped a step (memory, card);
            6 a switch check failed: a trained family's sidecar does not hold the LL-3 feature
            selection its run record names (per family: --step5-extra-args for every family,
            --nn-args added for neural_net; lead TASK_LL_SWITCHES_ADDENDUM_2 Fix 2);
            7 (--arms-file only) an arm read-back or pairing check failed: an arm did not run as
            declared (Step 2 config, device, fresh study, frozen scope, targets, k).
TWO ARMS (--arms-file, item 7 Lane 1 U1; PLAN_ITEM7_v3 §B.6, §B.6a, §B.7): see the section
"two arms" below. Without --arms-file nothing of it runs and every output is today's.
"""
from __future__ import annotations

import sys as _sys
_sys.dont_write_bytecode = True

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import math
import os
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
LABEL = "DEVELOPMENT"
LABEL_TEXT = ("DEVELOPMENT: walk-forward over blocks that have been looked at before; "
              "never a counted test, never a counted verdict")
VERSION = "e2e_walk_forward 0.2.0-draft-20261123 (ADDENDUM_1)"
BUILDER = HERE / "e2e_build_run_copy.py"
STEP3 = HERE / "e2e_step3_harness.py"
SHIM = HERE / "e2e_step5_shim.py"
CHECK5 = HERE / "e2e_step5_check.py"
RANKER = HERE / "e2e_step5_ranker.py"
CAPS = HERE / "e2e_pipeline_caps.py"   # pipeline-switch capability check (ADDENDUM_1 of TASK_LAND_WF_VOTE_20261125)
# Options the driver (and the Step 5 shim) set themselves. A passthrough (--step3-extra-args,
# --step5-extra-args, --nn-args) may not carry any of them, in either form (lead ADDENDUM_4 Fix 3,
# Beta X-E2E-WF-VOTE R1 Q2). Each list is checked against the argv the driver actually builds
# (own_options_check below), so it cannot drift from the construction.
STEP3_DRIVER_SET = {"--run-copy", "--out-dir", "--chunk-size", "--workers", "--device", "--config", "--gpu-ids"}
STEP5_DRIVER_SET = {"--survivors", "--lottery-data", "--model-type", "--output-dir", "--trials", "--k-folds",
                    "--holdout-history"}   # [R1-6] the label block Step 3 scored (L2)
SHIM_SET = {"--split-seed", "--capture-dir", "--script", "--target-field"}
RANKER_OBJECTIVES = ["xgb_rank_ndcg", "xgb_rank_pairwise", "lgbm_lambdarank", "catboost_yetirank"]
MODULE5 = WT / "meta_prediction_optimizer_anti_overfit.py"
TST = WT / "train_single_trial.py"
FAMILY_TIE_ORDER = ["neural_net", "lightgbm", "xgboost", "catboost"]   # run H winner rule
WINNER_RULE = ("among families whose run exits 0 with a fresh sidecar and a loadable matching "
               "checkpoint, the highest finite Optuna cross-validation score on the same survivor "
               "folds and the same trial budget; tie order neural_net, lightgbm, xgboost, catboost; "
               "the winner and its artifacts are frozen before any grade.")
MUTANT_ENV = "E2E_WF_MUTANT"        # self-test only; recorded in every record when set
RETRAIN_ARMS_MODES = ("off", "fresh_vs_stale")   # [s284a U1b] --retrain-arms; off = case S
WARMUP = "warmup"                                # [s284a U1b] the ungraded origin before the first
FORBIDDEN = [Path("~/distributed_prng_analysis").expanduser(), Path("/dev/shm"), Path("/tmp"),
             Path("~/miner_staging").expanduser()]


class Refused(Exception):
    pass


class StepFailed(Exception):
    pass


class LeakCheck(Exception):
    pass


class GuardStop(Exception):
    pass


class SwitchCheck(Exception):
    """A trained family's sidecar does not hold the switch setting the run record names."""


def mutant():
    return os.environ.get(MUTANT_ENV) or None


def mut(name):
    m = mutant()
    return bool(m) and name in m.split("+")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def write_json(path: Path, obj):
    tmp = Path(str(path) + ".partial")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=False, default=str) + "\n")
    os.replace(tmp, path)


def now():
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def is_under(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------- dataset ----
def load_dataset_index(path: Path):
    """(date, session) for every row, and the draw values. The driver itself reads draw
    values only through held_draws(limit) for check L1."""
    rows = json.load(open(path))
    if not isinstance(rows, list) or not rows:
        raise Refused("dataset is not a non-empty list")
    idx, draws = [], []
    for i, r in enumerate(rows):
        if not (isinstance(r, dict) and {"date", "session", "draw"} <= set(r)):
            raise Refused(f"dataset row {i} is not {{date, session, draw}}")
        idx.append((str(r["date"]), str(r["session"])))
        draws.append(r["draw"])
    return idx, draws


def cut_blocks(idx, h0, h1, b, mode):
    """Block starts b_0 = h0 < b_1 < ... < b_B = h1."""
    n = h1 - h0
    if b < 2 or n < 2 * b:
        raise Refused(f"--blocks {b} on {n} holdout rows: need B >= 2 and >= 2 rows per block")
    cuts = [h0]
    for j in range(1, b):
        c = h0 + round(j * n / b)
        if mode == "date":
            while c < h1 and idx[c][0] == idx[c - 1][0]:
                c += 1
        if c <= cuts[-1] or c >= h1:
            raise Refused(f"block cut {j} at {c} is empty or past the holdout end")
        cuts.append(c)
    cuts.append(h1)
    return cuts


# --------------------------------------------------------------------------- guards -----
class Watch:
    """Samples MemAvailable, the child's process-group RSS and card memory once a second.
    Kills the group (recorded PGID, never a pattern) if MemAvailable < floor or the card
    passes the ceiling."""

    def __init__(self, pgid, mem_floor_mib, card_ceiling_mib, log_path):
        self.pgid, self.floor, self.ceiling = pgid, mem_floor_mib, card_ceiling_mib
        self.log = open(log_path, "a")
        self.min_avail = None
        self.peak_rss = 0
        self.peak_card = None
        self.fired = None
        self._stop = threading.Event()
        self.t = threading.Thread(target=self.loop, daemon=True)

    @staticmethod
    def mem_available_mib():
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
        return None

    def group_rss_mib(self):
        tot = 0
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                st = open(f"/proc/{d}/stat").read()
                fields = st[st.rindex(")") + 2:].split()
                if int(fields[2]) != self.pgid:
                    continue
                tot += int(open(f"/proc/{d}/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            except (OSError, ValueError, IndexError):
                continue
        return tot // (1024 * 1024)

    @staticmethod
    def card_used_mib():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout.split()
            return int(out[0]) if out else None
        except (OSError, subprocess.SubprocessError, ValueError):
            return None

    def loop(self):
        while not self._stop.is_set():
            av, rss, card = self.mem_available_mib(), self.group_rss_mib(), self.card_used_mib()
            self.min_avail = av if self.min_avail is None else min(self.min_avail, av)
            self.peak_rss = max(self.peak_rss, rss)
            if card is not None:
                self.peak_card = card if self.peak_card is None else max(self.peak_card, card)
            self.log.write(f"{now()} avail_mib={av} group_rss_mib={rss} card_mib={card}\n")
            self.log.flush()
            why = None
            if av is not None and av < self.floor:
                why = f"MemAvailable {av} MiB < floor {self.floor} MiB"
            elif self.ceiling and card is not None and card > self.ceiling:
                why = f"card memory {card} MiB > ceiling {self.ceiling} MiB"
            if why:
                self.fired = why
                self.log.write(f"{now()} GUARD: {why}; killing PGID {self.pgid}\n")
                self.log.flush()
                try:
                    os.killpg(self.pgid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                return
            self._stop.wait(1.0)

    def start(self):
        self.t.start()

    def stop(self):
        self._stop.set()
        self.t.join(timeout=15)
        self.log.close()


def gpu_precheck(allowed_names, min_free_mib):
    """Owner ruling 2026-11-14: only `sunshine` may be on the card. Reads the process table
    of plain nvidia-smi (graphics and compute) and the free memory."""
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout
        free = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20).stdout.split()
    except (OSError, subprocess.SubprocessError) as e:
        raise GuardStop(f"nvidia-smi failed: {e}")
    procs, in_tab = [], False
    for line in out.splitlines():
        if "Processes:" in line:
            in_tab = True
            continue
        if in_tab and line.startswith("|") and "PID" not in line and "No running" not in line:
            parts = line.strip("|").split()
            if len(parts) >= 6 and parts[0].isdigit():
                name = " ".join(parts[5:-1]) if parts[-1].endswith("MiB") else " ".join(parts[5:])
                procs.append(os.path.basename(name))
    others = [p for p in procs if p not in allowed_names]
    free_mib = int(free[0]) if free else 0
    if others:
        raise GuardStop(f"card busy: processes {others} (allowed: {allowed_names})")
    if free_mib < min_free_mib:
        raise GuardStop(f"card free {free_mib} MiB < {min_free_mib} MiB")
    return {"processes": procs, "free_mib": free_mib, "checked": now()}


# --------------------------------------------------------------------------- runner -----
class Runner:
    def __init__(self, args, out: Path, record_sha: str):
        self.a, self.out, self.record_sha = args, out, record_sha
        self.log = open(out / "driver.log", "a")
        self.seq = 0

    def say(self, msg):
        line = f"{now()} [{LABEL}] {msg}"
        print(line, flush=True)
        self.log.write(line + "\n")
        self.log.flush()

    def step(self, name, argv, cwd: Path, env: dict, log_path: Path, done_path: Path,
             outputs, gpu=False, prepare=None):
        """Run one subprocess step. `outputs` is a callable returning {relname: path} after
        success; their sha256s go in the DONE record. With --resume a step whose DONE record
        has the same argv and whose outputs still verify is skipped."""
        self.seq += 1
        if done_path.exists():
            if not self.a.resume:
                raise Refused(f"{done_path} exists and --resume not given")
            d = json.load(open(done_path))
            if d.get("argv") != argv or d.get("run_record_sha256") != self.record_sha:
                raise Refused(f"resume: {done_path} was made by a different argv or run record")
            for rel, s in d["outputs"].items():
                p = Path(rel) if os.path.isabs(rel) else cwd / rel
                if not p.is_file() or sha256_file(p) != s:
                    raise Refused(f"resume: output {p} missing or changed since {done_path}")
            self.say(f"skip (resume, verified) {name}")
            return d
        if self.a.resume and log_path.exists():
            raise Refused(f"resume: {name} has a log but no DONE record (partial); "
                          f"remove it by hand after inspection")
        gcheck = gpu_precheck(self.a.gpu_allowed_procs.split(","), self.a.gpu_min_free_mib) if gpu else None
        if prepare:
            prepare()
        self.say(f"start {name}: {shlex.join(argv)} (cwd {cwd})")
        t0 = time.time()
        with open(log_path, "w") as lf:
            p = subprocess.Popen(argv, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            w = Watch(p.pid, self.a.mem_floor_mib, self.a.card_ceiling_mib, str(log_path) + ".watch")
            w.start()
            rc = p.wait()
            w.stop()
        wall = round(time.time() - t0, 2)
        if w.fired:
            raise GuardStop(f"{name}: {w.fired} (rc {rc}); see {log_path}.watch")
        if rc != 0:
            raise StepFailed(f"{name}: exit {rc}; see {log_path} (no retry)")
        outs = {}
        for rel, pth in outputs().items():
            if not Path(pth).is_file():
                raise StepFailed(f"{name}: expected output {pth} missing")
            outs[str(pth)] = sha256_file(pth)
        d = {"label": LABEL, "step": name, "seq": self.seq, "argv": argv, "cwd": str(cwd),
             "env": {k: env.get(k) for k in sorted(env) if k in ENV_KEYS},
             "rc": rc, "wall_seconds": wall, "started": _dt.datetime.fromtimestamp(t0).isoformat(),
             "finished": now(), "min_mem_available_mib": w.min_avail,
             "peak_group_rss_mib": w.peak_rss, "peak_card_used_mib": w.peak_card,
             "gpu_precheck": gcheck, "outputs": outs, "run_record_sha256": self.record_sha,
             "mutant": mutant()}
        write_json(done_path, d)
        self.say(f"done {name}: {wall} s, peak group RSS {w.peak_rss} MiB, card peak {w.peak_card} MiB")
        return d


ENV_KEYS = {"PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH",
            "MPLCONFIGDIR", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "S88_FORCE_LGBM_CPU",
            "OMP_NUM_THREADS", MUTANT_ENV, "E2E_SHIM_MUTANT", "E2E_WF_GATE_HOOKS"}


def base_env(scratch: Path, cuda_visible: str):
    for d in ("tmp", "cache", "cuda_cache", "mpl"):
        (scratch / d).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("OMP_NUM_THREADS", None)
    env.update(PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(scratch / "tmp"),
               XDG_CACHE_HOME=str(scratch / "cache"), CUDA_CACHE_PATH=str(scratch / "cuda_cache"),
               MPLCONFIGDIR=str(scratch / "mpl"), CUDA_VISIBLE_DEVICES=cuda_visible)
    return env


# --------------------------------------------------------------------------- plan -------
def check_argv_settings(argv) -> None:
    """[s296a F2] The driver run refuses, before parsing, an abbreviated option name (argparse
    would resolve it silently) and an option named twice (argparse keeps the last; a reader of the
    argv text, such as the gate, may read the first). Options declared action="append" may repeat.
    Equivalent to allow_abbrev=False plus a doubled-option check, applied by main() to the argv
    it runs with; unknown options are left to argparse, which refuses them."""
    ap = build_parser()
    opts, app = set(), set()
    for act in ap._actions:                                  # noqa: SLF001 (argparse has no public list)
        opts |= set(act.option_strings)
        if isinstance(act, (argparse._AppendAction, argparse._CountAction)):   # noqa: SLF001
            app |= set(act.option_strings)
    names = []
    for t in argv:
        if not isinstance(t, str) or not t.startswith("--") or t == "--":
            continue
        n = t.split("=", 1)[0]
        if n not in opts:
            full = sorted(o for o in opts if o.startswith(n))
            if full:
                raise Refused(f"{n} is an abbreviation of {full}; write the option in full")
            continue
        names.append(n)
    for n in sorted(set(names)):
        if n not in app and names.count(n) > 1:
            raise Refused(f"{n} is given {names.count(n)} times; give each setting once")


def parse_args(argv=None):
    return build_parser().parse_args(argv)


def build_parser():
    ap = argparse.ArgumentParser(description=f"{LABEL_TEXT}. {VERSION}")
    g = ap.add_argument_group("inputs (all sha256-bound)")
    g.add_argument("--dataset", required=True, help="frozen [{date, session, draw}]; the only draw source")
    g.add_argument("--dataset-sha256", required=True)
    g.add_argument("--npz", required=True)
    g.add_argument("--generation-digest", required=True)
    g.add_argument("--scorer-config", action="append", default=[],
                   help="passed to the run-copy builder as --config (repeatable); Step 3 reads "
                        "configs/<basename of the first>")
    g.add_argument("--sieve-window-end-index", type=int, required=True,
                   help="combined index one past the last draw the Step 1 sieve saw (a property of the "
                        "generation; run H: 1112 = 2002-12-10 midday + 1)")
    g = ap.add_argument_group("frame (TASK_LOOP_ADDENDUM_1 item 1)")
    g.add_argument("--range-start", default="auto",
                   help="first origin block start: combined index, YYYY-MM-DD (first row on/after), "
                        "or auto = the earliest workable origin (see --min-train-draws, --label-draws)")
    g.add_argument("--range-end", default="end", help="exclusive end: index, date, or end = dataset end")
    g.add_argument("--block-length", type=int, default=600, help="about this many draws per block")
    g.add_argument("--blocks", type=int, default=0, help="override: exact block count (0 = from length)")
    g.add_argument("--block-cut", choices=["date", "index"], default="date")
    g.add_argument("--origins", default="all", help="'all' or comma list of block numbers (0-based)")
    g.add_argument("--origin-stride", type=int, default=1, help="every n-th block of the selection")
    g.add_argument("--label-window", choices=["fixed", "expanding"], default="fixed",
                   help="fixed: labels [b-L, b), train [0, b-L) (train end moves with the origin); "
                        "expanding: labels [--label-start-index, b), train [0, label start)")
    g.add_argument("--label-draws", type=int, default=1807, help="L for fixed (run H label block: 1807)")
    g.add_argument("--label-start-index", default="sieve_end",
                   help="expanding: first label index (default the sieve window end)")
    g.add_argument("--min-train-draws", type=int, default=2000,
                   help="refuse an origin whose train history is shorter (2000 = every global_* "
                        "feature computed: global_state_tracker.py:156 (<100 -> defaults), :264 "
                        "(regime features need 2 x 1000))")
    g.add_argument("--labels-after-sieve", choices=["on", "off"], default="on",
                   help="on: refuse a label window that overlaps the sieve window")
    g.add_argument("--grade-sessions", default="midday,evening,pooled",
                   help="sessions graded and reported, each alone; 'pooled' = all of them together "
                        "(ADDENDUM_1 item 3, default both and pooled)")
    g.add_argument("--pool-sizes", default="20", help="comma list; each is --k N --pool-size N")
    g.add_argument("--previously-inspected", action="append", default=[],
                   help="START:END (half-open) already looked at; recorded per arm by the grader")
    g = ap.add_argument_group("learned arm")
    g.add_argument("--target-field", default="holdout_quality",
                   help="Step 5 target via the shim (default holdout_quality = today; holdout_hits; "
                        "holdout_features.<name>)")
    g.add_argument("--families", default=",".join(FAMILY_TIE_ORDER))
    g.add_argument("--split-seeds", default="42", help="comma list; one learned arm per seed")
    g.add_argument("--trials", type=int, default=20)
    g.add_argument("--k-folds", type=int, default=20)
    g.add_argument("--nn-args", default="--normalize-features --use-leaky-relu",
                   help="extra module args for neural_net (compare-models Option A, :240-245)")
    g.add_argument("--step5-extra-args", default="--enable-diagnostics")
    g.add_argument("--step5-cuda", choices=["visible", "hidden"], default="visible")
    g.add_argument("--on-family-failure", choices=["stop", "exclude"], default="stop")
    g.add_argument("--model-choice", choices=["cv", "prev_block_hits", "prev_block_rank"], default="cv",
                   help="cv = the declared run H winner rule (default). prev_block_* = every family "
                        "is voted and graded on each block; origin i picks the family with the most "
                        "hits / the lowest mean rank on the previous graded origin's block (always "
                        "before b_i); the first origin falls back to cv")
    g.add_argument("--choice-pool-size", type=int, default=0, help="0 = the largest pool size")
    g.add_argument("--choice-session", default="pooled")
    g.add_argument("--ranker-arms", default="",
                   help="ADDENDUM_2: comma list of ranker Step 5 arms (xgb_rank_ndcg, xgb_rank_pairwise, "
                        "lgbm_lambdarank, catboost_yetirank); each is its own learned arm, voted and graded at "
                        "every pool size; default none = today")
    g.add_argument("--ranker-groups", type=int, default=0, help="label draws sampled as groups (0 = all)")
    g.add_argument("--ranker-negatives", type=int, default=0, help="negatives kept per group (0 = all)")
    g.add_argument("--ranker-n-estimators", type=int, default=200)
    g.add_argument("--ranker-max-depth", type=int, default=6)
    g.add_argument("--ranker-learning-rate", type=float, default=0.1)
    g.add_argument("--ranker-device", choices=["cpu", "cuda"], default="cpu")
    g.add_argument("--ranker-max-rows", type=int, default=5_000_000)
    g.add_argument("--vote-all-families", choices=["auto", "on", "off"], default="auto",
                   help="auto = on when --model-choice is prev_block_*; family arms vote at the "
                        "choice pool size")
    g = ap.add_argument_group("Step 3")
    g.add_argument("--step3-device", choices=["cpu", "cuda"], default="cpu")
    g.add_argument("--step3-workers", type=int, default=4)
    g.add_argument("--step3-chunk-size", type=int, default=1000)
    g.add_argument("--step3-extra-args", default="")
    g = ap.add_argument_group("unlearned arm")
    g.add_argument("--unlearned-fields", default="forward_matches,reverse_matches")
    g.add_argument("--unlearned-tie-break", default="seed_asc")
    g = ap.add_argument_group("vote and grader (read only, pinned)")
    g.add_argument("--vote-harness", default=str(HERE / "e2e_vote_harness.py"))   # this repo's copy
    g.add_argument("--vote-harness-sha256", required=True)
    g.add_argument("--vote-config", default=str(WT / "prediction_generator_config.json"))
    g.add_argument("--vote-config-sha256", required=True)
    g.add_argument("--vote-workers", type=int, default=6)
    g.add_argument("--vote-allow-gpu", action="store_true",
                   help="needed for a neural_net arm (vote READY E2E-V6)")
    g.add_argument("--grader", default=str(HERE / "e2e_grader.py"))   # this repo's copy (landed 76234eb)
    g.add_argument("--grader-sha256", required=True)
    g.add_argument("--grader-workers", type=int, default=4)
    g.add_argument("--control-reps", type=int, default=200)
    g.add_argument("--rank-test-reps", type=int, default=10000, help="grader R24 Monte Carlo reps")
    g.add_argument("--vote-value-ordering", choices=["off", "full_vote"], default="off",
                   help="full_vote: the vote harness emits every value's score from the module's own vote "
                        "over all survivors (MISS agent, TODO-E2E-V12) on the rank-depth pool, and the "
                        "grader ranks the drawn number in it (R24); off = rank censored at the largest pool")
    g = ap.add_argument_group("guards and run")
    g.add_argument("--out-dir", required=True, help="new, under <worktree>/data/")
    g.add_argument("--gpu-id", default="0")
    g.add_argument("--gpu-allowed-procs", default="sunshine")
    g.add_argument("--gpu-min-free-mib", type=int, default=8192)
    g.add_argument("--mem-floor-mib", type=int, default=2048)
    g.add_argument("--card-ceiling-mib", type=int, default=0, help="0 = off")
    g.add_argument("--resume", action="store_true")
    g.add_argument("--check-only", action="store_true",
                   help="preflight only: every refusal the driver has (inputs, pins, pipeline switches, "
                        "passthroughs, out-dir), then exit 0 having written nothing (ADDENDUM_4 Fix 1)")
    g.add_argument("--plan-only", action="store_true",
                   help="write run_record.json and PLAN.md and stop (reads dates/sessions only)")
    g = ap.add_argument_group("two arms (item 7 Lane 1 U1; PLAN_ITEM7_v3 §B.6, §B.7)")
    g.add_argument("--arms-file", default=None,
                   help="tfm.wf_arms.v1: incumbent and challenger, each with step2_apply off|on (and its "
                        "pinned config, one or per origin), one k, one device, the gate's declaration "
                        "{path, sha256}. Absent (default) = today's driver, every output unchanged")
    g.add_argument("--gate-primary-k", type=int, default=100,
                   help="--arms-file: the k both arms must declare (PLAN v3 §B.3: k = 100 primary)")
    g.add_argument("--step3-max-error-rows", type=int, default=0,
                   help="--arms-file: Step 3 error rows allowed per arm and origin (default 0: one refuses)")
    # [s99f] the gate's own route (agents/walk_forward_gate.py _wf_argv, config wf.declaration_flag)
    g.add_argument("--gate-declaration", default=None,
                   help="--arms-file inside a gate try: the gate's tries/<slice>/<i>/declaration.json. "
                        "Its sha256 and (slice, try_index) are the gate_try the reservation verifies; "
                        "its span bounds the frame and the holdout file. Absent (default) = no gate try")
    g.add_argument("--arms-distinct-k-rule", choices=DISTINCT_K_RULES, default=None,
                   help="the distinct_k_rule for a gate-written arms file (tfm.gate.arms_file.v1 has no "
                        "such field); no default: a gate arms file without it refuses")
    # [s284a U1b] the older-model arm (PLAN_s193c §6 item 6; owner q8 2026-12-01: fresh versus
    # one interval old). Off by default; the gate sets fresh_vs_stale for a case R try only.
    g.add_argument("--retrain-arms", choices=RETRAIN_ARMS_MODES, default="off",
                   help="--arms-file only. off (default) = both arms train at every origin (case S). "
                        "fresh_vs_stale = the challenger trains at every origin; the incumbent votes "
                        "with the challenger's frozen model and scored file of the PREVIOUS origin "
                        "(lag 1; the first origin uses an ungraded warm-up origin trained one block "
                        "earlier). Needs consecutive origins and identical Step 2 settings on both "
                        "arms; the arms file must say the same mode")
    return ap


def csv_list(s, typ=str):
    return [typ(x.strip()) for x in s.split(",") if x.strip()]


def resolve_index(spec, idx, what):
    if isinstance(spec, str) and len(spec) == 10 and spec[4] == "-":
        for t, (d, _) in enumerate(idx):
            if d >= spec:
                return t
        raise Refused(f"{what} {spec}: no row on or after that date")
    try:
        return int(spec)
    except ValueError:
        raise Refused(f"{what} {spec!r}: integer index or YYYY-MM-DD")


def label_window(fr, b):
    """(T, b): train [0, T), labels [T, b)."""
    if fr["label_window"] == "fixed":
        return b - fr["label_draws"], b
    return fr["label_start_index"], b


def earliest_origin(fr):
    L = fr["label_draws"] if fr["label_window"] == "fixed" else None
    if fr["label_window"] == "fixed":
        lo = fr["min_train_draws"] + L
        if fr["labels_after_sieve"] == "on":
            lo = max(lo, fr["sieve_window_end_index"] + L)
        return max(lo, fr["sieve_window_end_index"])
    ls = fr["label_start_index"]
    return max(ls + 1, fr["sieve_window_end_index"])


def _caps():
    spec = importlib.util.spec_from_file_location("e2e_pipeline_caps", CAPS)
    caps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(caps)
    return caps


def check_passthroughs(a) -> dict:
    """Before any write (ADDENDUM_4 Fixes 2-3): every extra-args token must be a full option name the
    receiving parser declares (read as source), and none may be one the driver or shim sets."""
    caps = _caps()
    m = os.environ.get(MUTANT_ENV)
    s3_known = caps.parser_options(STEP3)
    m5_known = caps.parser_options(MODULE5)
    try:
        caps.check_passthrough(a.step3_extra_args, s3_known, STEP3_DRIVER_SET, "--step3-extra-args", m)
        caps.check_passthrough(a.step5_extra_args, m5_known, STEP5_DRIVER_SET | SHIM_SET, "--step5-extra-args", m)
        caps.check_passthrough(a.nn_args, m5_known, STEP5_DRIVER_SET | SHIM_SET, "--nn-args", m)
    except caps.PassthroughRefused as e:
        raise Refused(f"passthrough refused: {e}")
    return {"step3_receiver": str(STEP3), "step5_receiver": str(MODULE5),
            "driver_set": {"step3": sorted(STEP3_DRIVER_SET), "step5": sorted(STEP5_DRIVER_SET),
                           "shim": sorted(SHIM_SET)},
            "rule": "full declared option names only; no option the driver or shim sets"}


def own_options_check(argv, allowed: set, where: str) -> None:
    """The options the driver itself put in argv must be exactly within the declared set."""
    own = {x.split("=", 1)[0] for x in argv if isinstance(x, str) and x.startswith("--")}
    if not own <= allowed:
        raise StepFailed(f"internal: {where} builds {sorted(own - allowed)} not in its declared "
                         f"driver-set list; the passthrough guard would miss them")


def pipeline_switches(a) -> dict:
    spec = importlib.util.spec_from_file_location("e2e_pipeline_caps", CAPS)
    caps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(caps)
    requests = {"LL-1": caps.requested_ll1(Path(a.vote_config).expanduser()),
                "LL-2": caps.requested_ll2(a.step3_extra_args),
                "LL-3": ll3_request(caps, a)}
    roots = {"LL-1": Path(a.vote_harness).expanduser().resolve().parents[2],   # the vote harness imports its repo's prediction_generator
             "LL-2": WT,                                                       # the Step 3 harness imports this repo's full_scoring_worker
             "LL-3": MODULE5.parent}                                           # Step 5 runs this repo's module
    try:
        return caps.check(requests, roots)
    except caps.MissingSwitch as e:
        raise Refused(f"pipeline switch missing, nothing run: {e}")


def ll3_request(caps, a) -> dict:
    """[LL-3] the request per family (lead TASK_LL_SWITCHES_ADDENDUM_2 Fix 2, Beta X-LL-SWITCHES
    R1 Q2): what --step5-extra-args gives every family and what --nn-args adds for neural_net.
    An empty value refuses here, before any write."""
    fams = csv_list(a.families)
    try:
        if mut("ll3_flat_record"):      # self-test mutant: the old record (last value of both strings)
            flat = caps.requested_ll3(a.step5_extra_args + " " + a.nn_args)
            return {} if not flat else {"step5_extra_args (every family)": flat, "nn_args (neural_net only)": {},
                                        "per_family": {f: dict(flat) for f in fams}}
        return caps.requested_ll3_by_family(a.step5_extra_args, a.nn_args, fams)
    except caps.BadSwitchRequest as e:
        if mut("ll3_empty_ignored"):    # self-test mutant: the empty value is dropped silently
            return {}
        raise Refused(f"pipeline switch request refused, nothing run: {e}")


def retrain_warmup(a, fr, idx, blocks, origins, swe):
    """[s284a U1b] The warm-up origin of a fresh_vs_stale run: trained like any origin, never voted
    or graded. Its model is the older model the incumbent votes with on the first origin's block
    (Beta X-ITEM7-PLAN R2 Q5: a matched stale checkpoint before the first origin). It starts one
    first-block length before the first origin (moved forward to a date change under
    --block-cut date), so its age at the first block matches the lag of every later block.
    Refuses, before anything is written, when it cannot be trained under the frame's own rules."""
    if not a.arms_file:
        raise Refused(f"--retrain-arms {a.retrain_arms} needs --arms-file (two arms)")
    if origins != list(range(origins[0], origins[-1] + 1)):
        raise Refused(f"--retrain-arms {a.retrain_arms}: origins {origins} are not consecutive blocks; the "
                      f"older model must be exactly one block older (lag 1)")
    b0 = blocks[origins[0]]["start_index"]
    wb = b0 - blocks[origins[0]]["rows"]
    if a.block_cut == "date":
        while 0 < wb < b0 and idx[wb][0] == idx[wb - 1][0]:
            wb += 1
    if not 0 < wb < b0:
        raise Refused(f"--retrain-arms: no warm-up block before the first origin (start {wb}, origin {b0})")
    T, _ = label_window(fr, wb)
    if T < a.min_train_draws:
        raise Refused(f"--retrain-arms: warm-up origin at {wb}: train [0, {T}) shorter than "
                      f"--min-train-draws {a.min_train_draws}")
    if wb - T < 1:
        raise Refused(f"--retrain-arms: warm-up origin at {wb}: empty label window")
    if a.labels_after_sieve == "on" and T < swe:
        raise Refused(f"--retrain-arms: warm-up label window [{T}, {wb}) overlaps the sieve window (ends {swe})")
    return {"block": WARMUP, "start_index": wb, "end_index": b0, "rows": b0 - wb,
            "first_date": idx[wb][0], "last_date": idx[b0 - 1][0], "train": [0, T], "labels": [T, wb],
            "graded": False, "lag_origins": 1,
            "rule": "train [0, T_w), labels [T_w, w) with w = b_first - rows(first block) (date-aligned); "
                    "never voted or graded; its frozen model is the incumbent's on the first block"}


def build_declaration(a, plan_only=False):
    ds = Path(a.dataset).expanduser().resolve()
    if not ds.is_file() or sha256_file(ds) != a.dataset_sha256.lower():
        raise Refused("--dataset missing or its sha256 != --dataset-sha256")
    for p, s, what in [(a.vote_harness, a.vote_harness_sha256, "vote harness"),
                       (a.grader, a.grader_sha256, "grader"),
                       (a.vote_config, a.vote_config_sha256, "vote config")]:
        if not Path(p).is_file() or sha256_file(p) != s.lower():
            raise Refused(f"{what} {p} missing or sha256 != pinned {s}")
    # Pipeline switches (owner, TASK_LAND_WF_VOTE_20261125_ADDENDUM_1): a setting that needs an
    # LL-1/2/3 switch the pipeline files to be called do not have refuses here, before anything
    # is written. The files are read as source (e2e_pipeline_caps.py); the record below says
    # which switches were requested and applied, so no output carries a label it did not get.
    switches = pipeline_switches(a)        # first, so a missing LL switch is named as such
    passthrough = check_passthroughs(a)
    genv = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    gh = subprocess.run([sys.executable, "-B", a.grader, "--help"], capture_output=True, text=True, env=genv)
    if "--mode" not in gh.stdout or "development" not in gh.stdout or "--per-draw-detail" not in gh.stdout:
        raise Refused("pinned grader has no --mode development / --per-draw-detail (TASK_LOOP_GRADE "
                      "items 1-2); the walk-forward grades only in development mode")
    vh = subprocess.run([sys.executable, "-B", a.vote_harness, "--help"], capture_output=True, text=True, env=genv)
    if "--seal-from" not in vh.stdout:
        raise Refused("pinned vote harness has no --seal-from")
    if "--rank-summary" not in gh.stdout:
        raise Refused("pinned grader has no --rank-summary (R24)")
    if a.vote_value_ordering != "off" and "--emit-value-ordering" not in vh.stdout:
        raise Refused("pinned vote harness has no --emit-value-ordering (TODO-E2E-V12)")
    idx, draws = load_dataset_index(ds)
    N = len(idx)
    fams = csv_list(a.families)
    if not fams or any(f not in FAMILY_TIE_ORDER for f in fams) or len(set(fams)) != len(fams):
        raise Refused(f"--families {a.families}: subset of {FAMILY_TIE_ORDER}")
    seeds = csv_list(a.split_seeds, int)
    pools = csv_list(a.pool_sizes, int)
    if not seeds or not pools or any(k < 1 for k in pools) or len(set(pools)) != len(pools):
        raise Refused("--split-seeds and --pool-sizes must be non-empty, distinct, pool sizes >= 1")
    sess_all = sorted({s for _, s in idx})
    gsess = csv_list(a.grade_sessions)
    for s in gsess:
        if s != "pooled" and s not in sess_all:
            raise Refused(f"--grade-sessions {s}: not a dataset session {sess_all}")
    if not gsess:
        raise Refused("--grade-sessions is empty")
    rankers = csv_list(a.ranker_arms)
    if any(r not in RANKER_OBJECTIVES for r in rankers) or len(set(rankers)) != len(rankers):
        raise Refused(f"--ranker-arms {a.ranker_arms}: subset of {RANKER_OBJECTIVES}")
    choice_k = a.choice_pool_size or max(pools)
    vote_fams = a.vote_all_families == "on" or (a.vote_all_families == "auto" and a.model_choice != "cv")
    if a.model_choice != "cv":
        if not vote_fams:
            raise Refused("--model-choice prev_block_* needs --vote-all-families on/auto")
        if choice_k not in pools or a.choice_session not in gsess:
            raise Refused("--choice-pool-size must be one of --pool-sizes and --choice-session graded")
    if "neural_net" in fams and vote_fams and not a.vote_allow_gpu:
        raise Refused("neural_net family arms vote only on the GPU (vote READY E2E-V6): add --vote-allow-gpu")
    swe = a.sieve_window_end_index
    if not 0 < swe < N:
        raise Refused(f"--sieve-window-end-index {swe} outside the dataset")
    fr = {"sieve_window_end_index": swe, "label_window": a.label_window, "label_draws": a.label_draws,
          "label_start_index": (swe if a.label_start_index == "sieve_end"
                                else resolve_index(a.label_start_index, idx, "--label-start-index")),
          "min_train_draws": a.min_train_draws, "labels_after_sieve": a.labels_after_sieve}
    if a.label_window == "fixed" and a.label_draws < 1:
        raise Refused("--label-draws must be >= 1")
    e0 = earliest_origin(fr)
    start = e0 if a.range_start == "auto" else resolve_index(a.range_start, idx, "--range-start")
    end = N if a.range_end == "end" else resolve_index(a.range_end, idx, "--range-end")
    if start < e0:
        raise Refused(f"--range-start {start} is before the earliest workable origin {e0} "
                      f"(train >= {a.min_train_draws}, labels {a.label_window}"
                      f"{' after the sieve window' if a.labels_after_sieve == 'on' else ''})")
    if a.block_cut == "date":
        while 0 < start < N and idx[start][0] == idx[start - 1][0]:
            start += 1
    if not start < end <= N:
        raise Refused(f"range [{start}, {end}) is empty or past the dataset ({N} rows)")
    B = a.blocks or max(1, round((end - start) / a.block_length))
    cuts = cut_blocks(idx, start, end, B, a.block_cut) if B > 1 else [start, end]
    prev = []
    for s in a.previously_inspected:
        x, y = (int(v) for v in s.split(":"))
        if not 0 <= x < y:
            raise Refused(f"--previously-inspected {s}")
        prev.append([x, y])
    blocks = []
    for j in range(B):
        s, e = cuts[j], cuts[j + 1]
        per = {}
        for t in range(s, e):
            per[idx[t][1]] = per.get(idx[t][1], 0) + 1
        T, _ = label_window(fr, s)
        blocks.append({"block": j, "start_index": s, "end_index": e, "rows": e - s,
                       "first_date": idx[s][0], "last_date": idx[e - 1][0], "sessions": per,
                       "train": [0, T], "labels": [T, s],
                       "train_dates": [idx[0][0], idx[T - 1][0]] if T > 0 else None,
                       "label_dates": [idx[T][0], idx[s - 1][0]] if s > T else None,
                       "overlaps_previously_inspected": [p for p in prev if p[0] < e and s < p[1]]})
    sel = list(range(B)) if a.origins == "all" else csv_list(a.origins, int)
    if not sel or any(o < 0 or o >= B for o in sel) or sel != sorted(set(sel)):
        raise Refused(f"--origins {a.origins}: need ascending block numbers in 0..{B - 1}")
    origins = sel[::max(1, a.origin_stride)]
    for o in origins:
        T, b = blocks[o]["train"][1], blocks[o]["start_index"]
        if T < a.min_train_draws:
            raise Refused(f"origin {o}: train [0, {T}) shorter than --min-train-draws {a.min_train_draws}")
        if b - T < 1:
            raise Refused(f"origin {o}: empty label window")
        if a.labels_after_sieve == "on" and T < swe:
            raise Refused(f"origin {o}: label window [{T}, {b}) overlaps the sieve window (ends {swe})")
    warmup = retrain_warmup(a, fr, idx, blocks, origins, swe) if a.retrain_arms != "off" else None
    code = {str(p.relative_to(WT)): sha256_file(p) for p in (Path(__file__).resolve(), BUILDER, STEP3,
                                                              SHIM, CHECK5, RANKER, MODULE5, TST, CAPS)}
    head = subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    fr.update({"range": [start, end], "earliest_workable_origin": e0, "blocks": B,
               "block_length_setting": a.block_length, "block_cut": a.block_cut,
               "block_table": blocks, "origins": origins, "grade_sessions": gsess,
               "dataset_sessions": sess_all, "pool_sizes": pools, "rank_depth": max(pools),
               "previously_inspected": prev,
               "label_block_rule": "fixed: [b_i - L, b_i); expanding: [label_start, b_i)",
               "train_rule": "[0, label start): the train-history end moves with the origin",
               "grade_block_rule": "[b_i, b_{i+1})",
               "seal_rule": "vote --seal-from b_i; history = train + label window = [0, b_i)",
               "unseen_rule": "grader upstream_unseen_from_index = b_i; frequency block [0, b_i)"})
    if warmup is not None:          # [s284a U1b] only with --retrain-arms on: G01 outputs unchanged
        fr["warmup"] = warmup
    decl = {
        "kind": "e2e_walk_forward_run_record", "label": LABEL, "label_text": LABEL_TEXT,
        "version": VERSION,
        "authority": {"task": "logs/e2e_session/TASK_LOOP_WF.txt + TASK_LOOP_ADDENDUM_1.txt (main tree)",
                      "frame": "TASK_LOOP_COMMON.txt (lead decision, a setting)"},
        "inputs": {"dataset": {"path": str(ds), "sha256": a.dataset_sha256.lower(), "rows": N},
                   "npz": {"path": str(Path(a.npz).expanduser().resolve()),
                           "generation_digest": a.generation_digest.lower()},
                   "scorer_configs": [{"path": str(Path(c).expanduser().resolve()),
                                       "sha256": sha256_file(Path(c).expanduser())}
                                      for c in a.scorer_config]},
        "frame": fr,
        "learned": {"target_field": a.target_field, "families": fams, "split_seeds": seeds,
                    "trials": a.trials, "k_folds": a.k_folds, "nn_args": shlex.split(a.nn_args),
                    "step5_extra_args": shlex.split(a.step5_extra_args), "step5_cuda": a.step5_cuda,
                    "on_family_failure": a.on_family_failure, "winner_rule": WINNER_RULE,
                    "tie_order": FAMILY_TIE_ORDER, "model_choice": a.model_choice,
                    "choice_pool_size": choice_k, "choice_session": a.choice_session,
                    "vote_all_families": vote_fams,
                    "ranker": {"arms": rankers, "groups": a.ranker_groups, "negatives_per_group": a.ranker_negatives,
                               "n_estimators": a.ranker_n_estimators, "max_depth": a.ranker_max_depth,
                               "learning_rate": a.ranker_learning_rate, "device": a.ranker_device,
                               "max_rows": a.ranker_max_rows,
                               "role": "separate learned arms (not in the family choice); relevance = the "
                                       "survivor's Step 6 vote equals the drawn number, label draws only"},
                    "choice_rule": {
                        "cv": "the declared winner rule (WINNER_RULE)",
                        "prev_block_hits": "most hits at the choice pool size and session on the previous "
                                           "graded origin's block; ties: higher cv, then tie order",
                        "prev_block_rank": "lowest mean rank (RANK_RULE) on the previous graded origin's "
                                           "block; ties: higher cv, then tie order",
                        "first_origin": "no previous block in this run: falls back to cv"}},
        "rank": {"rule": RANK_RULE, "depth": max(pools), "vote_value_ordering": a.vote_value_ordering,
                 "grader": "--rank-summary on, --rank-source record_or_pool, --rank-test-reps "
                           f"{a.rank_test_reps}; with ordering off the grader's pool-derived rank must equal "
                           "the driver's (checked per draw, fail closed)"},
        "unlearned": {"ranking": "field_sum", "fields": csv_list(a.unlearned_fields),
                      "tie_break": a.unlearned_tie_break, "data_cutoff_index": "b_i (origin)"},
        "pipeline_switches": switches,
        "passthrough_guard": passthrough,
        "step3": {"device": a.step3_device, "workers": a.step3_workers,
                  "chunk_size": a.step3_chunk_size, "extra_args": shlex.split(a.step3_extra_args)},
        "vote": {"harness": str(Path(a.vote_harness).resolve()), "harness_sha256": a.vote_harness_sha256,
                 "config": str(Path(a.vote_config).resolve()), "config_sha256": a.vote_config_sha256,
                 "workers": a.vote_workers, "allow_gpu": a.vote_allow_gpu},
        "grader": {"path": str(Path(a.grader).resolve()), "sha256": a.grader_sha256,
                   "mode": "development", "per_draw_detail": "on",
                   "provenance": "off (--no-provenance; the driver records the grader sha256)",
                   "out_of_block_records": "exclude_and_count", "control_reps": a.control_reps,
                   "workers": a.grader_workers,
                   "abstention": {"allow_abstention": False, "empty_pool": "error"}},
        "guards": {"gpu_id": a.gpu_id, "gpu_allowed_procs": a.gpu_allowed_procs,
                   "gpu_min_free_mib": a.gpu_min_free_mib, "mem_floor_mib": a.mem_floor_mib,
                   "card_ceiling_mib": a.card_ceiling_mib},
        "code": {"head": head, "sha256": code, "python": sys.executable},
        "mutant": mutant(),
    }
    check_frame_reservation(a, ds, fr)                 # [s99f] L-3: every mode, plan-only too
    if a.arms_file:
        decl["arms"] = load_arms(a, ds, Path(a.npz).expanduser().resolve(), fr, idx, pools, seeds, rankers)
    return decl, idx, draws


RANK_RULE = ("rank of the drawn number in the arm's vote at depth R (the largest pool size): the "
             "pool's distinct values in first-occurrence (vote) order get ranks 1..d; a drawn number "
             "not among them gets the mid-rank of the unvoted values, (d + 1 + 1000) / 2. Under the "
             "uniform background every draw has expected rank 500.5 exactly; its variance is computed "
             "exactly per draw from d. Descriptive (normal approximation), development only. "
             "Censored at R because Step 6 votes cost O(R x t) per draw (prediction_generator.py:841-846).")


# --------------------------------------------------------------- selfplay interface -----
SELFPLAY_INTERFACE = "e2e_walk_forward.selfplay_window v1"


def selfplay_window(frame, i):
    """STABLE INTERFACE for selfplay's shadow validator (TASK_LOOP_ADDENDUM_3, window nn; lead
    answer to selfplay Q3/Q4). `frame` is run_record.json["frame"] of a walk-forward run (or the
    dict build_declaration returns). For origin block i >= 1:
      validate_block  [b_{i-1}, b_i): candidates are judged on it (pool hits / rank via the grader
                      in development mode)
      validate_labels [T', b_{i-1}) and validate_train [0, T'), T' = label start for b_{i-1}
                      under the run's label window: what the candidate may learn from
      use_block       [b_i, b_{i+1}): where the promoted policy is used; nothing in the
                      validation pass reads it
      seal            b_i: no draw at or after it may be read by the validation pass
    Raises ValueError for i < 1 or i >= number of blocks. Fields are only ever added."""
    bt = frame["block_table"]
    if not 1 <= i < len(bt):
        raise ValueError(f"selfplay_window: origin block {i} not in 1..{len(bt) - 1}")
    v, u = bt[i - 1], bt[i]
    T, b = label_window(frame, v["start_index"])
    return {"interface": SELFPLAY_INTERFACE, "origin_block": i,
            "validate_block": [v["start_index"], v["end_index"]], "validate_dates": [v["first_date"], v["last_date"]],
            "validate_labels": [T, b], "validate_train": [0, T],
            "use_block": [u["start_index"], u["end_index"]], "use_dates": [u["first_date"], u["last_date"]],
            "seal": u["start_index"], "label_window": frame["label_window"], "label_draws": frame["label_draws"],
            "sieve_window_end_index": frame["sieve_window_end_index"]}


# --------------------------------------------------------------------------- rank -------
def rank_of(pool, y, space=1000):
    seen, order = set(), []
    for v in pool:
        if v not in seen:
            seen.add(v)
            order.append(v)
    d = len(order)
    if y in seen:
        r = order.index(y) + 1
        cens = False
    else:
        r = (d + 1 + space) / 2
        cens = True
    mid = (d + 1 + space) / 2
    var = (sum((q - 500.5) ** 2 for q in range(1, d + 1)) + (space - d) * (mid - 500.5) ** 2) / space
    return r, cens, d, var


def rank_summary(rows):
    n = len(rows)
    if not n:
        return None
    s = sum(r["rank"] for r in rows)
    v = sum(r["rank_null_var"] for r in rows)
    mean = s / n
    z = (s - 500.5 * n) / math.sqrt(v) if v > 0 else None
    return {"n": n, "mean_rank": mean, "expected_mean_rank": 500.5,
            "sd_of_mean_under_uniform": math.sqrt(v) / n, "z_lower_is_better": z,
            "censored": sum(1 for r in rows if r["rank_censored"]),
            "note": "descriptive; normal approximation; ties = mid-rank of unvoted values"}


# --------------------------------------------------------------- two arms (item 7 U1) ---
# PLAN_ITEM7_v3_20261201.md §B.6, §B.6a, §B.7, §C Lane 1 (G01-G10, G29); v2 §B.6, §C :391-402.
# Everything below runs only with --arms-file. Without it the driver is today's driver
# (G01: no new key in any record, no new file, no new step).
ARMS_SCHEMA = "tfm.wf_arms.v1"
ARMS_RESULT_SCHEMA = "tfm.wf_arms_result.v1"
ARMS_VERSION = "e2e_walk_forward arms 1.0.0-draft-20261201 (item 7 U1)"
ARM_NAMES = ("incumbent", "challenger")
ARMS_TOP_KEYS = {"schema", "declaration", "device", "primary_k", "distinct_k_rule", "abstention", "arms", "note",
                 "retrain_arms"}   # [s284a U1b] optional; absent = off
# How a primary-k pool's distinct values are held to k. No default: the arms file must say.
#   exact          every primary-k pool has exactly k distinct values (PLAN v3 §B.7 step 5 as written)
#   raw_pool_size  every primary-k pool has raw length k, as Step 6 emits it (prediction_generator.py
#                  :953-966 takes the top pool_size survivors' votes, no de-duplication); the distinct
#                  k_t <= k of each draw is recorded per partition. Recorded fact: at pool size 100 only
#                  9-10 of 1,807 run H draws had 100 distinct values (READY_H6_VOTE_HARNESS_20261123.md:18)
DISTINCT_K_RULES = ("exact", "raw_pool_size")
ARM_KEYS = {"name", "k", "device", "step2_apply", "step2_config", "step2_config_by_origin", "note"}
ARMS_STEP3_SET = {"--step2-apply", "--step2-config"}                    # harness options the driver sets
ARMS_STEP5_SET = {"--step2-apply", "--step2-config", "--step3-binding"}  # module options the driver sets
ARMS_SHIM_SET = {"--readback"}
GATE_HOOKS_MODULE = WT / "agents" / "walk_forward_gate.py"   # gate module (item 7, other lane)
GATE_HOOKS_ENV = "E2E_WF_GATE_HOOKS"   # self-test only: a stub hooks file; recorded, marks every output
GATE_HOOK_FUNCS = ("check_reservation", "search_input_horizon")
FORBIDDEN_RESULT_KEYS = {"above_chance", "headline", "p_one_sided", "p_adjusted", "verdict",
                         "development_above_background", "lift_point"}
STEP2_ROW_KEY = "step2"                # utils/step2_config.ROW_KEY (read back, not imported at module load)


class ArmCheck(Exception):
    """A two-arm read-back or pairing check failed (exit 7): the arm did not run as declared."""


class ArmsResultError(Exception):
    """verify_arms_result: the aggregate result file does not check out."""


def _step2_mod():
    if str(WT) not in sys.path:
        sys.path.insert(0, str(WT))
    import utils.step2_config as s2
    return s2


def gate_hooks():
    """THE ONE CALL SITE for the gate module's reservation reader and search-input horizon
    (PLAN v3 §B.2b, §B.2c; built by another Lane 1 agent). Absent module or function: refuse,
    never pass (owner rule 2026-11-25: a run that needs a switch not yet present must refuse)."""
    stub = os.environ.get(GATE_HOOKS_ENV)
    path = Path(stub) if stub else GATE_HOOKS_MODULE
    need = (f"a two-arm run needs {', '.join(GATE_HOOK_FUNCS)} from the gate module "
            f"{GATE_HOOKS_MODULE.relative_to(WT)} (item 7 gate lane); refusing (owner rule 2026-11-25: "
            f"a run that needs a switch not yet present must refuse)")
    if not path.is_file():
        raise Refused(f"gate module {path} is not present: {need}")
    import importlib.machinery
    if str(WT) not in sys.path:                    # the gate module imports agents.* and utils.*
        sys.path.insert(0, str(WT))
    loader = importlib.machinery.SourceFileLoader("walk_forward_gate_hooks", str(path))
    spec = importlib.util.spec_from_file_location("walk_forward_gate_hooks", path, loader=loader)
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
    except Exception as e:                                       # noqa: BLE001 -- refused, named
        raise Refused(f"gate module {path} does not import ({type(e).__name__}: {e}): {need}")
    missing = [f for f in GATE_HOOK_FUNCS if not callable(getattr(m, f, None))]
    if missing:
        raise Refused(f"gate module {path} has no {missing}: {need}")
    return m, {"path": str(path), "sha256": sha256_file(path), "test_stub": bool(stub)}


GATE_ARMS_SCHEMA = "tfm.gate.arms_file.v1"       # agents/walk_forward_gate.py _arms_file (U2 D5)
GATE_ARMS_KEYS = {"schema", "case", "gate_declaration_sha256", "device", "primary_k", "arms", "retrain_arms"}
GATE_RESULT_NAME = "ARMS_RESULT.json"           # BUILD_BRIEF_ITEM7_LANE1 §2.2: <wf_out>/ARMS_RESULT.json


def load_gate_declaration(a):
    """[s99f] --gate-declaration: the gate's declaration file for this try (D13/R-6). Returns
    None outside a gate try. Its path must be <state_root>/tries/<slice>/<i>/declaration.json and
    name the same slice and try index; the sha256 of its bytes is the gate_try's
    declaration_sha256 (the reservation verifies it against the gate journal)."""
    if a.gate_declaration is None:
        return None
    if getattr(a, "_gate_decl", None) is not None:        # read once per run (one sha for the run)
        return a._gate_decl
    if not a.arms_file:
        raise Refused("--gate-declaration needs --arms-file (a gate try is a two-arm run)")
    dp = Path(a.gate_declaration).expanduser().resolve()
    if not dp.is_file():
        raise Refused(f"--gate-declaration {dp} missing")
    raw = dp.read_bytes()
    try:
        d = json.loads(raw)
    except ValueError as e:
        raise Refused(f"--gate-declaration is not JSON: {e}")
    sl, ti, span = d.get("slice"), d.get("try_index"), d.get("span")
    if (not isinstance(sl, str) or isinstance(ti, bool) or not isinstance(ti, int) or ti < 1
            or not isinstance(span, list) or len(span) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in span) or not span[0] < span[1]):
        raise Refused("--gate-declaration needs slice (str), try_index (int >= 1), span [start, end)")
    if dp.name != "declaration.json" or dp.parent.name != str(ti) or dp.parent.parent.name != sl \
            or dp.parent.parent.parent.name != "tries":
        raise Refused(f"--gate-declaration {dp} is not <state_root>/tries/{sl}/{ti}/declaration.json")
    sha = hashlib.sha256(raw).hexdigest()
    a._gate_decl = {"path": dp, "sha256": sha, "content": d, "span": list(span),
                    "state_root": dp.parents[3],
                    "gate_try": {"slice": sl, "try_index": ti, "declaration_sha256": sha}}
    return a._gate_decl


def _is_sha(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def gate_step2_blobs(G, arm_id, value):
    """[s99f] The (config, pin) blob sha256 pair of a gate settings value step2_config, in the
    shapes the gate writes (agents/walk_forward_gate.py _validate_changes: {config_sha256,
    pin_sha256}) and U3 admits (walk_forward_gate_apply.validate_settings: a bare config blob sha,
    or {config_sha256, pin_sha256|null}). A pin the value does not name is taken from the
    declaration's step2.blobs only when that names the same config; otherwise refused (the
    driver's Step 2 binding needs the pin beside the config)."""
    if _is_sha(value):
        cfg_sha, pin_sha = value, None
    elif (isinstance(value, dict) and set(value) <= {"config_sha256", "pin_sha256"}
          and _is_sha(value.get("config_sha256"))
          and (value.get("pin_sha256") is None or _is_sha(value.get("pin_sha256")))):
        cfg_sha, pin_sha = value["config_sha256"], value.get("pin_sha256")
    else:
        raise Refused(f"arm {arm_id}: step2_config {value!r} is not a blob reference (a sha256, or "
                      f"{{config_sha256, pin_sha256}})")
    if pin_sha is None:
        blobs = (G["content"].get("step2") or {}).get("blobs") or {}
        if blobs.get("config") != cfg_sha or not _is_sha(blobs.get("pin")):
            raise Refused(f"arm {arm_id}: step2_config blob {cfg_sha} names no pin and is not the "
                          f"declaration's step2.blobs.config; refused")
        pin_sha = blobs["pin"]
    return cfg_sha, pin_sha


def _gate_step2_config(G, arm_id, value, out_parent):
    """A gate settings value step2_config names a config blob and its pin blob under
    <state_root>/blobs (gate_step2_blobs). The driver's Step 2 binding needs a config file with its
    pin beside it (utils.step2_config.pin_path_for), so both blobs are copied, hash-checked, into a
    content-addressed folder beside the out-dir."""
    blob_sha, pin_sha = gate_step2_blobs(G, arm_id, value)
    blobs = {"pin": pin_sha}
    bdir = G["state_root"] / "blobs"
    src_c, src_p = bdir / blob_sha, bdir / blobs["pin"]
    for f, want in ((src_c, blob_sha), (src_p, blobs["pin"])):
        if not f.is_file() or sha256_file(f) != want:
            raise Refused(f"arm {arm_id}: gate blob {f} missing or does not hash to its name")
    s2 = _step2_mod()
    dst = out_parent / f"gate_step2_{blob_sha[:16]}" / "optimal_scorer_config.json"
    pin = s2.pin_path_for(dst)
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_c, dst)
        shutil.copyfile(src_p, pin)
    if sha256_file(dst) != blob_sha or sha256_file(pin) != blobs["pin"]:
        raise Refused(f"arm {arm_id}: materialised Step 2 config {dst} does not hash to its blob")
    return {"path": str(dst), "sha256": blob_sha, "pin_sha256": blobs["pin"]}


def gate_arms_to_wf(a, B, G):
    """[s99f] D5: map the gate's arms file (tfm.gate.arms_file.v1, agents/walk_forward_gate.py
    _arms_file) to this driver's tfm.wf_arms.v1 form, then every check of load_arms runs on it.
    arm_id and role must agree and be exactly incumbent, challenger (B-1b at the producer)."""
    if G is None:
        raise Refused(f"{GATE_ARMS_SCHEMA} needs --gate-declaration (the gate declares first)")
    if set(B) - GATE_ARMS_KEYS:
        raise Refused(f"gate arms file: unknown keys {sorted(set(B) - GATE_ARMS_KEYS)}")
    if B.get("gate_declaration_sha256") != G["sha256"]:
        raise Refused("G09 gate arms file gate_declaration_sha256 != the --gate-declaration bytes")
    # [s284a U1b] case S: retrain_arms null and --retrain-arms off; case R: retrain_arms
    # fresh_vs_stale and --retrain-arms fresh_vs_stale. Any other pairing refuses before a write.
    want = {"S": (None, "off"), "R": ("fresh_vs_stale", "fresh_vs_stale")}.get(B.get("case"))
    if want is None or (B.get("retrain_arms"), a.retrain_arms) != want:
        raise Refused(f"gate arms file case {B.get('case')!r} retrain_arms {B.get('retrain_arms')!r} with "
                      f"--retrain-arms {a.retrain_arms!r}: only case S with null/off or case R with "
                      f"fresh_vs_stale/fresh_vs_stale runs here")
    if a.arms_distinct_k_rule is None:
        raise Refused("a gate arms file needs --arms-distinct-k-rule (no default)")
    arms = B.get("arms")
    if not isinstance(arms, list) or [x.get("arm_id") if isinstance(x, dict) else None for x in arms] != list(ARM_NAMES):
        raise Refused(f"gate arms file arms must be arm_id {list(ARM_NAMES)}, in that order")
    ab = G["content"].get("abstention")
    if not isinstance(ab, dict) or ab.get("allow_abstention") is not False:
        raise Refused(f"gate declaration abstention {ab!r}: v1 runs only with allow_abstention false")
    out_parent = Path(os.path.abspath(Path(a.out_dir).expanduser())).parent
    wf_arms, cblobs = [], {}
    for x in arms:
        if x.get("role") != x.get("arm_id") or set(x) - {"arm_id", "role", "settings"}:
            raise Refused(f"gate arm {x.get('arm_id')}: role {x.get('role')!r} must equal arm_id; keys "
                          f"{sorted(x)}")
        st = x.get("settings")
        if not isinstance(st, dict) or set(st) - {"step2_apply", "step2_config"}:
            raise Refused(f"gate arm {x['arm_id']}: settings must hold only step2_apply, step2_config")
        arm = {"name": x["arm_id"], "k": B.get("primary_k"), "step2_apply": st.get("step2_apply")}
        if st.get("step2_apply") == "on":
            if not st.get("step2_config"):
                raise Refused(f"gate arm {x['arm_id']}: step2_apply on with no step2_config")
            arm["step2_config"] = _gate_step2_config(G, x["arm_id"], st["step2_config"], out_parent)
            cblobs[x["arm_id"]] = arm["step2_config"]["sha256"]       # the config blob sha (string)
        elif st.get("step2_config") is not None:
            raise Refused(f"gate arm {x['arm_id']}: a Step 2 config with step2_apply off")
        else:
            cblobs[x["arm_id"]] = None
        wf_arms.append(arm)
    G["arm_ids"] = {x["arm_id"]: x["role"] for x in arms}
    G["config_blobs"] = cblobs
    out = {"schema": ARMS_SCHEMA, "declaration": {"path": str(G["path"]), "sha256": G["sha256"]},
           "device": B.get("device"), "primary_k": B.get("primary_k"),
           "distinct_k_rule": a.arms_distinct_k_rule, "abstention": {"allow": False}, "arms": wf_arms,
           "note": f"mapped from {GATE_ARMS_SCHEMA} by the driver (s99f D5)"}
    if B.get("retrain_arms") is not None:            # [s284a U1b] case R only
        out["retrain_arms"] = B["retrain_arms"]
    return out


def check_frame_reservation(a, ds, frame):
    """[s99f] L-3: the reservation is read for every run that reads draws by index, not only for
    --arms-file; a plan-only run is checked too, before anything is planned or written. The frame
    (train, labels, grade of every selected origin, half-open) is checked as purpose wf_frame with
    utils.gate_reservation.check_range (light import, read by default, no off switch; plan v3
    §B.2b). A frame that reaches into the active slice refuses ACTIVE_SLICE_OUTSIDE_TRY, one that
    reaches into a sealed slice RESERVATION_OVERLAP. Nothing is recorded, so a run outside the
    slices keeps today's outputs (G01).
    Inside a gate try (--gate-declaration, which needs --arms-file) the same ranges are checked
    once, by the gate hook in load_arms, as purpose wf_arms WITH the gate_try (the purpose a gate
    try admits); here only the tiling is checked: the selected origins' grade blocks must tile the
    declared span exactly."""
    G = load_gate_declaration(a)
    if G is None:
        if str(WT) not in sys.path:
            sys.path.insert(0, str(WT))
        from utils import gate_reservation as gr
        wu = [WARMUP] if frame.get("warmup") else []         # [s284a U1b] train + labels only
        for o in wu + frame["origins"]:
            bt = frame["warmup"] if o == WARMUP else frame["block_table"][o]
            for part, (s_, e_) in (("train", bt["train"]), ("labels", bt["labels"]),
                                   ("grade", (bt["start_index"], bt["end_index"]))):
                if o == WARMUP and part == "grade":
                    continue
                try:
                    gr.check_range(int(s_), int(e_), purpose="wf_frame", dataset_path=ds,
                                   dataset_sha256=a.dataset_sha256.lower(), gate_try=None)
                except gr.ReservationError as e:
                    raise Refused(f"reservation check refused (wf_frame, origin {o} {part} "
                                  f"[{s_}, {e_})): {e}")
        return
    blocks = [(frame["block_table"][o]["start_index"], frame["block_table"][o]["end_index"])
              for o in frame["origins"]]
    tiled = all(blocks[j][1] == blocks[j + 1][0] for j in range(len(blocks) - 1))
    if not tiled or blocks[0][0] != G["span"][0] or blocks[-1][1] != G["span"][1]:
        raise Refused(f"gate try: origins' grade blocks {blocks} do not tile the declared span "
                      f"{G['span']} exactly")


def check_hook_gate_try(res, G):
    """[s99f R-6] The reservation hook's record names the gate try it checked under
    (`gate_try`, None outside one). Inside a gate try (--gate-declaration) it must be exactly the
    declaration's {slice, try_index, declaration_sha256}; outside one it must be absent or None.
    A hook record that names no gate_try key inside a gate try refuses (fail closed: a stub or an
    old hook did not check under the try)."""
    got = res.get("gate_try") if isinstance(res, dict) else None
    if G is None:
        if got is not None:
            raise Refused(f"reservation hook checked under gate try {got} but this run has no "
                          f"--gate-declaration")
        return
    if not isinstance(res, dict) or "gate_try" not in res:
        raise Refused("reservation hook record names no gate_try inside a gate try (--gate-declaration); "
                      "the ranges were not checked under the try")
    if got != G["gate_try"]:
        raise Refused(f"reservation hook checked under gate try {got}, not this run's --gate-declaration "
                      f"try {G['gate_try']}")


def _opt_names(s):
    return {t.split("=", 1)[0] for t in shlex.split(s or "") if t.startswith("--")}


def load_arms(a, ds_path, npz_path, frame, idx, pools, seeds, rankers):
    """--arms-file: validate everything before anything is written (exit 2 on refusal)."""
    p = Path(a.arms_file).expanduser().resolve()
    if not p.is_file():
        raise Refused(f"--arms-file {p} missing")
    raw = p.read_bytes()
    try:
        A = json.loads(raw)
    except ValueError as e:
        raise Refused(f"--arms-file is not JSON: {e}")
    G = load_gate_declaration(a)
    if isinstance(A, dict) and A.get("schema") == GATE_ARMS_SCHEMA:
        A = gate_arms_to_wf(a, A, G)
    elif G is not None:
        d0 = A.get("declaration") if isinstance(A, dict) else None
        if not isinstance(d0, dict) or Path(str(d0.get("path"))).expanduser().resolve() != G["path"]:
            raise Refused("--gate-declaration differs from the arms file's declaration path")
    if not isinstance(A, dict) or A.get("schema") != ARMS_SCHEMA:
        raise Refused(f"--arms-file schema must be {ARMS_SCHEMA} or {GATE_ARMS_SCHEMA}")
    extra = set(A) - ARMS_TOP_KEYS
    if extra:
        raise Refused(f"--arms-file: unknown keys {sorted(extra)}")
    arms = A.get("arms")
    if not isinstance(arms, list) or [x.get("name") if isinstance(x, dict) else None for x in arms] != list(ARM_NAMES):
        raise Refused(f"--arms-file arms must be exactly {list(ARM_NAMES)}, in that order")
    for x in arms:
        if set(x) - ARM_KEYS:
            raise Refused(f"arm {x['name']}: unknown keys {sorted(set(x) - ARM_KEYS)}")
    # G08 (a), (b): one primary k, the same on both arms, equal to the gate's primary k
    pk = A.get("primary_k")
    if isinstance(pk, bool) or not isinstance(pk, int) or pk < 1:
        raise Refused("--arms-file primary_k must be a positive int")
    ks = {x["name"]: x.get("k") for x in arms}
    if any(k != pk for k in ks.values()) and not mut("unequal_k_accepted"):
        raise Refused(f"G08(a) unequal k: arms declare k {ks}, primary_k {pk}; both arms must use the same k")
    if pk != a.gate_primary_k and not mut("low_k_accepted"):
        raise Refused(f"G08(b) primary_k {pk} != the gate's primary k {a.gate_primary_k} "
                      f"(--gate-primary-k; PLAN v3 §B.3: k = 100 primary)")
    if pk not in pools:
        raise Refused(f"primary_k {pk} is not one of --pool-sizes {pools}")
    if A.get("distinct_k_rule") not in DISTINCT_K_RULES:
        raise Refused(f"--arms-file distinct_k_rule must be one of {list(DISTINCT_K_RULES)} (no default)")
    if not isinstance(A.get("abstention"), dict) or A["abstention"] != {"allow": False}:
        raise Refused("--arms-file abstention must be {\"allow\": false} (v1 declares no abstention; "
                      "G08(d))")
    # G29 (a): one device per try, both arms, and the driver's own device switches agree
    dev = A.get("device")
    if dev not in ("cpu", "cuda"):
        raise Refused("--arms-file device must be cpu or cuda")
    adev = {x["name"]: x.get("device", dev) for x in arms}
    if not mut("mixed_device_accepted"):
        if any(d != dev for d in adev.values()):
            raise Refused(f"G29(a) mixed devices {adev} in one try (declared {dev}); one device class per try "
                          f"(device determinism is an open lead, LEADS.md L-move-3)")
        want = ({"--step3-device": "cpu", "--step5-cuda": "hidden", "--vote-allow-gpu": False,
                 "--ranker-device": "cpu"} if dev == "cpu" else
                {"--step3-device": "cuda", "--step5-cuda": "visible"})
        got = {"--step3-device": a.step3_device, "--step5-cuda": a.step5_cuda,
               "--vote-allow-gpu": a.vote_allow_gpu, "--ranker-device": a.ranker_device}
        bad = {k: got[k] for k in want if got[k] != want[k]}
        if bad:
            raise Refused(f"G29(a) declared device {dev} but driver switches {bad} (need {want})")
    # G09: the gate's declaration exists (written before this driver started) and is the declared bytes
    d = A.get("declaration")
    if not isinstance(d, dict) or not d.get("path") or not d.get("sha256"):
        raise Refused("G09 --arms-file declaration {path, sha256} missing: the gate declares first")
    dp = Path(d["path"]).expanduser().resolve()
    if not dp.is_file() or sha256_file(dp) != str(d["sha256"]).lower():
        raise Refused(f"G09 declaration {dp} missing or its sha256 != the declared {d['sha256']}")
    if len(seeds) != 1:
        raise Refused("--arms-file: one split seed per try (--split-seeds); the gate compares one learned arm")
    if rankers:
        raise Refused("--arms-file: ranker arms are not part of a two-arm try (v1)")
    # passthroughs may not carry an option the driver sets for the arms
    for opt, s, setx in (("--step3-extra-args", a.step3_extra_args, ARMS_STEP3_SET),
                         ("--step5-extra-args", a.step5_extra_args, ARMS_STEP5_SET | ARMS_SHIM_SET),
                         ("--nn-args", a.nn_args, ARMS_STEP5_SET | ARMS_SHIM_SET)):
        hit = _opt_names(s) & setx
        if hit:
            raise Refused(f"passthrough refused: {opt} carries {sorted(hit)}, which the driver sets per arm")
    # Step 2 per arm and per origin (B.6a binding; provenance itself is the gate's G07b)
    s2 = _step2_mod()
    origins = frame["origins"]
    spec = {}
    for x in arms:
        ap_ = x.get("step2_apply")
        if ap_ not in ("off", "on"):
            raise Refused(f"arm {x['name']}: step2_apply must be off or on")
        has1, hasN = "step2_config" in x, "step2_config_by_origin" in x
        if ap_ == "off":
            if has1 or hasN:
                raise Refused(f"arm {x['name']}: a Step 2 config with step2_apply off")
            spec[x["name"]] = {"name": x["name"], "k": x.get("k"), "device": adev[x["name"]],
                               "step2_apply": "off", "step2_by_origin": None}
            continue
        if has1 == hasN:
            raise Refused(f"arm {x['name']}: step2_apply on needs exactly one of step2_config, "
                          f"step2_config_by_origin")
        if has1:
            by = {str(o): x["step2_config"] for o in origins}
        else:
            by = x["step2_config_by_origin"]
            if not isinstance(by, dict) or set(by) != {str(o) for o in origins}:
                raise Refused(f"arm {x['name']}: step2_config_by_origin must name exactly origins {origins}")
        bound = {}
        for o, c in by.items():
            if not isinstance(c, dict) or not {"path", "sha256", "pin_sha256"} <= set(c):
                raise Refused(f"arm {x['name']} origin {o}: step2 config needs path, sha256, pin_sha256")
            cp = Path(c["path"]).expanduser().resolve()
            pp = s2.pin_path_for(cp)
            if not cp.is_file() or sha256_file(cp) != str(c["sha256"]).lower():
                raise Refused(f"G07 arm {x['name']} origin {o}: Step 2 config {cp} missing or sha256 != declared")
            if not pp.is_file() or sha256_file(pp) != str(c["pin_sha256"]).lower():
                raise Refused(f"G07 arm {x['name']} origin {o}: pin {pp} missing or sha256 != declared")
            try:
                pin = s2.load_pinned(cp, expect_npz=npz_path)
            except s2.Step2ConfigError as e:
                raise Refused(f"G07 arm {x['name']} origin {o}: Step 2 config refused: {e}")
            bound[o] = {"path": str(cp), "sha256": sha256_file(cp), "pin_path": str(pp),
                        "pin_sha256": sha256_file(pp), "config_sha256": pin.config_sha256,
                        "pin_digest": pin.digest, "survivors_npz_sha256": pin.pin.get("survivors_npz_sha256"),
                        "search_space_matches_current": pin.search_space_matches_current}
        spec[x["name"]] = {"name": x["name"], "k": x.get("k"), "device": adev[x["name"]],
                           "step2_apply": "on", "step2_by_origin": bound}
    # [s284a U1b] the older-model arm: the arms file and --retrain-arms name the same mode, and a
    # fresh_vs_stale run compares model age only, so both arms carry the same Step 2 setting
    rmode = A.get("retrain_arms", "off")
    if rmode not in RETRAIN_ARMS_MODES or rmode != a.retrain_arms:
        raise Refused(f"--arms-file retrain_arms {rmode!r} != --retrain-arms {a.retrain_arms!r} "
                      f"(one of {list(RETRAIN_ARMS_MODES)}, the same in both)")
    if rmode != "off":
        s_inc = {k: v for k, v in spec["incumbent"].items() if k != "name"}
        s_ch = {k: v for k, v in spec["challenger"].items() if k != "name"}
        if s_inc != s_ch:
            raise Refused("--retrain-arms fresh_vs_stale: the arms' settings differ; a retrain try "
                          "compares a fresh model with an older one under the same settings")
        by = s_ch.get("step2_by_origin") or {}
        if len({canon(v) for v in by.values()}) > 1:
            raise Refused("--retrain-arms fresh_vs_stale: Step 2 config differs by origin; the older "
                          "model must have been trained under the setting the arm votes under")
        if not frame.get("warmup"):
            raise Refused("--retrain-arms fresh_vs_stale: no warm-up origin in the frame")
    # reservation and search-input horizon: the gate module's (one call site, refuses when absent)
    hooks, hook_id = gate_hooks()
    ranges = []
    if frame.get("warmup"):        # [s284a U1b] train and labels of the warm-up; it has no grade
        wu = frame["warmup"]
        ranges.append({"origin": WARMUP, "train": wu["train"], "labels": wu["labels"],
                       "grade": [wu["start_index"], wu["start_index"]]})
    for o in origins:
        bt = frame["block_table"][o]
        ranges.append({"origin": o, "train": bt["train"], "labels": bt["labels"],
                       "grade": [bt["start_index"], bt["end_index"]]})
    dsha = sha256_file(ds_path)
    try:
        # [s99f R-6] the U1 READY §C signatures, exactly (agents/walk_forward_gate.py
        # check_reservation / search_input_horizon, D-ALIAS). purpose wf_arms. The gate try is NOT
        # an argument: the gate hands it to its own wf child in WF_GATE_HOOK_CONTEXT (run_try), so
        # a hand-run wf can not name one; the hook verifies it against the journal (D-GATETRY)
        # and returns it, and this driver checks it is the try of its --gate-declaration below.
        res = hooks.check_reservation(dataset_path=str(ds_path), dataset_sha256=dsha, ranges=ranges,
                                      purpose="wf_arms")
    except Exception as e:                                         # noqa: BLE001 -- refused, named
        raise Refused(f"reservation check refused: {type(e).__name__}: {e}")
    check_hook_gate_try(res, G)
    try:
        hz = hooks.search_input_horizon(npz_path=str(npz_path), generation_digest=sha256_file(npz_path),
                                        dataset_sha256=dsha)
    except Exception as e:                                         # noqa: BLE001
        raise Refused(f"search-input horizon refused: {type(e).__name__}: {e}")
    if isinstance(hz, bool) or not isinstance(hz, int) or hz < 0:
        raise Refused(f"search-input horizon {hz!r} is not a non-negative int")
    early = [r for r in ranges if r["grade"][0] < hz and r["origin"] != WARMUP]
    if early:
        raise Refused(f"origin {early[0]['origin']}: grade block starts at {early[0]['grade'][0]}, before the "
                      f"search-input horizon {hz} (every graded draw t must have t >= horizon_exclusive)")
    return {"version": ARMS_VERSION, "file": {"path": str(p), "sha256": sha256_file(p)},
            "content": A, "primary_k": pk, "gate_primary_k": a.gate_primary_k, "device": dev,
            "distinct_k_rule": A["distinct_k_rule"],
            "arms": spec, "declaration": {"path": str(dp), "sha256": sha256_file(dp)},
            "abstention": {"allow": False}, "sessions": "pooled (every dataset session)",
            "gate_hooks": hook_id, "reservation": res if isinstance(res, (dict, list, str)) else repr(res),
            "search_input_horizon_exclusive": hz, "step3_max_error_rows": a.step3_max_error_rows,
            # [s284a U1b] requested (flag), declared (arms file) and effective (what runs)
            "retrain_arms": {"requested": a.retrain_arms, "arms_file": A.get("retrain_arms"),
                             "effective": rmode, "lag_origins": 1 if rmode != "off" else None,
                             "stale_arm": "incumbent" if rmode != "off" else None},
            "gate": None if G is None else {"declaration": {"path": str(G["path"]), "sha256": G["sha256"]},
                                            "gate_try": G["gate_try"], "span": G["span"],
                                            "arm_ids": G.get("arm_ids"),
                                            "config_blobs": G.get("config_blobs"),
                                            # [s99f3] the gate config the hook checked under; the
                                            # run-copy builder reads the same reservation
                                            "config_path": (res.get("config_path")
                                                            if isinstance(res, dict) else None)},
            "rules": {"targets": "every draw of [b_i, b_{i+1}), every dataset session, one pool per arm",
                      "k": "exactly primary_k distinct values in every primary-k pool of both arms",
                      "layout": "origin_i/split shared; origin_i/arms/<arm>/{copy,step3,step5,frozen,winner,"
                                "vote,grade} per arm"}}


def check_declaration(decl, when):
    """G09: the gate's declaration is unchanged since the driver started."""
    if mut("declaration_recheck_skipped"):
        return
    d = decl["arms"]["declaration"]
    p = Path(d["path"])
    if not p.is_file() or sha256_file(p) != d["sha256"]:
        raise Refused(f"G09 declaration {p} changed or vanished {when} (was {d['sha256'][:12]}...); "
                      f"the try is an ERROR")


def check_fresh_study(rd: Path, trials: int) -> dict:
    """G03: the Step 5 run made exactly one fresh Optuna study in its own directory, holding
    exactly the declared number of trials (a pre-seeded or reused study holds more)."""
    sd = rd / "optuna_studies"
    files = sorted(sd.glob("*")) if sd.is_dir() else []
    dbs = [f for f in files if f.suffix in (".db", ".log")]
    out = {"dir": str(sd), "files": [f.name for f in files], "studies": []}
    if mut("study_not_checked"):
        out["ok"] = True
        return out
    ok = len(dbs) == 1 and len(files) == 1
    for f in dbs:
        n, names = None, None
        if f.suffix == ".db":
            import sqlite3
            con = sqlite3.connect(f"file:{f}?mode=ro&immutable=1", uri=True)
            try:
                names = [r[0] for r in con.execute("select study_name from studies")]
                n = con.execute("select count(*) from trials").fetchone()[0]
            finally:
                con.close()
        out["studies"].append({"file": f.name, "study_names": names, "trials": n})
        ok = ok and names is not None and len(names) == 1 and n == trials
    out["ok"] = ok
    return out


def device_readback_step3(declared, s3):
    """G29: Step 3 ran on the declared device class, read from its own per-chunk record."""
    chunks = s3.get("chunks") or []
    seen = [c.get("torch_cuda_available") for c in chunks]
    args_dev = (s3.get("args") or {}).get("device")
    if declared == "cpu":
        ok = args_dev == "cpu" and bool(chunks) and all(v is False for v in seen)
    else:
        ok = args_dev == "cuda" and bool(chunks) and all(v is True for v in seen) and \
            all(c.get("cuda_device_name") for c in chunks)
    if mut("device_fallback_accepted"):
        ok = True
    return {"declared": declared, "args_device": args_dev, "chunk_torch_cuda_available": sorted(set(map(str, seen))),
            "ok": ok}


def device_readback_step5(declared, shim):
    """G29: a Step 5 child ran on its declared device class (shim --readback on)."""
    rb = ((shim.get("readback") or {}).get("device")) or {}
    vis = rb.get("cuda_visible_devices_at_start")
    kids = rb.get("child_calls_cuda_visible_devices") or []
    if not rb:
        ok = False
    elif declared == "cpu":
        ok = vis == "" and rb.get("torch_cuda_initialized") is not True and all(k in ("", "None") for k in kids)
    else:
        ok = bool(vis) and (rb.get("torch_cuda_initialized") is True or any(k not in ("", "None") for k in kids))
    if mut("device_fallback_accepted"):
        ok = True
    return {"declared": declared, "readback": rb, "ok": ok}


def device_readback_vote(declared, vrec):
    """G29: the vote child ran with the declared device visibility (vote harness run record)."""
    vis = vrec.get("cuda_visible_devices")
    allow = (vrec.get("declared_parameters") or {}).get("allow_gpu")
    ok = (vis == "" and not allow) if declared == "cpu" else (bool(vis) and bool(allow))
    if mut("device_fallback_accepted"):
        ok = True
    return {"declared": declared, "cuda_visible_devices": vis, "allow_gpu": allow, "ok": ok}


def step5_child_device(arms_dev, fam):
    """The device a Step 5 family child is declared to run on in a try: lightgbm is forced to CPU by
    the driver (S88_FORCE_LGBM_CPU, as the compare-models parent); the others take the try's device."""
    return "cpu" if arms_dev == "cpu" or fam == "lightgbm" else "cuda"


def read_pools(path):
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def distinct_hist(recs):
    h = {}
    for r in recs:
        d = len(set(r["pool"]))
        h[str(d)] = h.get(str(d), 0) + 1
    return dict(sorted(h.items(), key=lambda x: int(x[0])))


def pool_k_ok(r, k, rule):
    if rule == "exact":
        return len(r["pool"]) == k and len(set(r["pool"])) == k
    return len(r["pool"]) == k and len(set(r["pool"])) >= 1


def check_pair_pools(expected_targets, pools_by_arm, k, rule="exact"):
    """G08 (c), (d) and the declared distinct-k rule, before anything is handed to the gate.
    `pools_by_arm` = {arm: [pool records]}. Every declared target has exactly one record in every
    arm; no record abstains (v1 declares no abstention); no extra targets; every pool meets the
    distinct_k_rule (exact: k distinct values; raw_pool_size: raw length k, distinct recorded)."""
    want = sorted(expected_targets)
    problems = []
    per = {}
    for arm, recs in pools_by_arm.items():
        tg = [r["target"]["combined_index"] for r in recs]
        per[arm] = {"records": len(recs), "targets": len(set(tg)), "distinct_k_histogram": distinct_hist(recs)}
        if not mut("pair_targets_unchecked"):
            if len(tg) != len(set(tg)):
                problems.append(f"G08(c) arm {arm}: a target has more than one pool")
            miss = sorted(set(want) - set(tg))
            if miss:
                problems.append(f"G08(c) arm {arm}: declared target(s) {miss[:3]} missing ({len(miss)})")
            extra = sorted(set(tg) - set(want))
            if extra:
                problems.append(f"G08(c) arm {arm}: undeclared target(s) {extra[:3]}")
        if not mut("abstention_unchecked"):
            ab = [r["target"]["combined_index"] for r in recs if r.get("abstain")]
            if ab:
                problems.append(f"G08(d) arm {arm}: undeclared abstention at {ab[:3]} ({len(ab)})")
        bad_k = [r["target"]["combined_index"] for r in recs if not r.get("abstain") and not pool_k_ok(r, k, rule)]
        if bad_k and not mut("distinct_k_unchecked"):
            problems.append(f"G08 arm {arm}: {len(bad_k)} pool(s) break distinct_k_rule {rule} at k {k} "
                            f"(first target {bad_k[0]}; distinct k histogram {per[arm]['distinct_k_histogram']})")
    return {"expected_targets": len(want), "distinct_k_rule": rule, "per_arm": per, "problems": problems,
            "ok": not problems}


def _canon_sha(obj):
    return hashlib.sha256(canon(obj).encode()).hexdigest()


def _find_forbidden(obj, path=""):
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_RESULT_KEYS:
                hits.append(f"{path}/{k}")
            hits += _find_forbidden(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for n, v in enumerate(obj):
            hits += _find_forbidden(v, f"{path}[{n}]")
    return hits


def write_arms_result(out: Path, decl, recs, pairs, decl_checks):
    """The aggregate file the gate reads (PLAN v3 §B.7 steps 3-5): one partition per (arm, origin)
    with that partition's primary-k pool file, targets, seal/cutoff and every binding; no verdict,
    no p-value, no above_chance (the gate grades each partition in counted mode itself)."""
    A = decl["arms"]
    pk = A["primary_k"]
    parts = []
    for r in recs:
        arm, i = r["arm"], r["origin"]
        bt = r["block"]
        lv = [v for v in r["votes"] if v["role"] == "learned" and v["pool_size"] == pk]
        if len(lv) != 1:
            raise StepFailed(f"arms result: origin {i} arm {arm}: {len(lv)} learned votes at k {pk}")
        v = lv[0]
        pp = Path(v["dir"]) / "pools.jsonl"
        recs_p = read_pools(pp)
        targets = [x["target"]["combined_index"] for x in recs_p]
        w = next(iter(r["step5"].values()))
        vrr = Path(v["dir"]) / "run_record.json"
        g = [x for x in r["grades"] if x["arm_id"] == v["arm_id"]]
        parts.append({
            "arm": arm, "origin": i, "block": [bt["start_index"], bt["end_index"]],
            "upstream_unseen_from_index": bt["start_index"], "seal_from": bt["start_index"],
            "data_cutoff_index": bt["start_index"], "frequency_control_block": [0, bt["start_index"]],
            "train": r["train"], "labels": r["label_block"],
            "targets": {"count": len(targets), "first": min(targets), "last": max(targets),
                        "combined_index_sha256": _canon_sha(sorted(targets))},
            "pools": {"path": str(pp), "sha256": sha256_file(pp), "records": len(recs_p), "k": pk,
                      "distinct_k_histogram": distinct_hist(recs_p)},
            "vote": {"arm_id": v["arm_id"], "config_id": v["config_id"], "dir": v["dir"],
                     "run_record_sha256": sha256_file(vrr)},
            "model": {"family": w["model_type"], "sidecar_sha256": w["frozen_sha256"]["best_model.meta.json"],
                      "checkpoint_sha256": w["checkpoint_sha256"], "winner_json_sha256": w["winner_json_sha256"],
                      "rule_used": w["rule_used"]},
            "step2": r["arm_checks"]["G07_step2"],
            "device_readback": r["arm_checks"]["G29_device"],
            "fresh_studies": r["arm_checks"]["G03_fresh_study"],
            "cutoff": r["arm_checks"]["G04_cutoff"],
            "step3": r["arm_checks"]["G05_step3"],
            "scope": r["arm_checks"]["G06_scope"],
            # [s284a U1b] the origin whose fresh model this partition voted with, and G28
            "model_origin": r.get("model_origin", i),
            "older_model": r["arm_checks"].get("G28_stale_source"),
            "origin_summary": {"path": str(Path(r["dir"]) / "origin_summary.json"),
                               "sha256": sha256_file(Path(r["dir"]) / "origin_summary.json")},
            "development_grades": [{"session": x["session"], "dir": x["dir"], "summary_sha256": x["summary_sha256"],
                                    "per_draw_detail_sha256": x["detail_sha256"]} for x in g],
        })
    body = {
        "schema": ARMS_RESULT_SCHEMA, "label": LABEL,
        "label_text": ("DEVELOPMENT driver output: per-(arm, origin) pool partitions for the gate to grade in "
                       "counted mode; carries no verdict and no p-value"),
        "producer": {"driver": str(Path(__file__).resolve()), "driver_sha256": sha256_file(Path(__file__).resolve()),
                     "version": VERSION, "arms_version": ARMS_VERSION,
                     "run_record": {"path": str(out / "run_record.json"), "sha256": sha256_file(out / "run_record.json")},
                     "mutant": mutant(), "gate_hooks": A["gate_hooks"]},
        "arms_file": A["file"], "declaration": {**A["declaration"], "checks": decl_checks},
        "dataset": decl["inputs"]["dataset"], "generation_digest": decl["inputs"]["npz"]["generation_digest"],
        "search_input_horizon_exclusive": A["search_input_horizon_exclusive"],
        "device": A["device"], "primary_k": pk, "distinct_k_rule": A["distinct_k_rule"],
        "sessions": decl["frame"]["dataset_sessions"],
        "abstention": A["abstention"], "arms": list(ARM_NAMES), "origins": decl["frame"]["origins"],
        "arm_settings": {n: {"step2_apply": s["step2_apply"], "step2_by_origin": s["step2_by_origin"]}
                         for n, s in A["arms"].items()},
        "retrain_arms": A["retrain_arms"],           # [s284a U1b] requested / effective
        "pair_checks": pairs,
        "partitions": parts,
        "written": now(),
    }
    hits = _find_forbidden(body)
    if hits:
        raise StepFailed(f"arms result would carry verdict-like keys {hits[:3]}")
    body["result_sha256"] = _canon_sha(body)
    write_json(out / "arms_result.json", body)
    return body


def write_gate_result(out: Path, decl, body, recs) -> dict:
    """[s99f] D5 / BUILD_BRIEF_ITEM7_LANE1 §2.2: the gate's view of this run, <out>/ARMS_RESULT.json,
    written only inside a gate try (--gate-declaration). Every value is read back from the arms
    result and run records just written and verified: step2.apply is what Step 3 read (G07
    read-back), not what was declared; role is the gate's own arm_id (B-1a, B-1b at the producer).
    The producer's mutant and gate-hook identity are carried so the gate can refuse a self-test
    result (R-7)."""
    A = decl["arms"]
    GT = A["gate"]
    by = {(r["arm"], r["origin"]): r for r in recs}
    origins = []
    for o in decl["frame"]["origins"]:
        arms = []
        for p_ in [x for x in body["partitions"] if x["origin"] == o]:
            r = by[(p_["arm"], o)]
            g7, g29 = p_["step2"], p_["device_readback"]
            arms.append({
                "arm_id": p_["arm"], "role": GT["arm_ids"][p_["arm"]],
                "config_id": p_["vote"]["config_id"], "pool_size": A["primary_k"],
                # the arm_id every line of pools_path carries (the vote's per-partition id); the
                # gate's grader arm list must declare this id, not the role (e2e test, s99f)
                "pools_arm_id": p_["vote"]["arm_id"],
                "pools_path": p_["pools"]["path"], "pools_sha256": p_["pools"]["sha256"],
                "step2": {"apply": (g7.get("step3") or {}).get("step2_apply"),
                          "declared_apply": g7.get("step2_apply"),
                          "config_blob_sha256": GT["config_blobs"].get(p_["arm"]),
                          "consumed_sha256": {
                              "step3": (g7.get("step3") or {}).get("config_sha256"),
                              "step5": {k: v.get("config_sha256") for k, v in (g7.get("step5") or {}).items()},
                              "vote": {k: v.get("config_sha256") for k, v in (g7.get("vote") or {}).items()}},
                          "ok": bool(g7.get("ok"))},
                "device_readback": {"step3": g29.get("step3"), "step5": g29.get("step5"),
                                    "vote": g29.get("vote"), "ok": bool(g29.get("ok"))},
                "history_sha256": {"train": r["train_history"]["sha256"],
                                   "labels": r["leak_checks"]["L1_label_block"]["sha256"]},
                "model_origin": p_["model_origin"]})          # [s284a U1b]
        b = p_["block"]
        origins.append({"origin": o, "b_i": b[0], "b_next": b[1], "arms": arms})
    rr = out / "run_record.json"
    ar = out / "arms_result.json"
    g = {"schema": "tfm.wf.arms_result.v1", "label": LABEL,
         "run_record_sha256": sha256_file(rr), "dataset_sha256": decl["inputs"]["dataset"]["sha256"],
         "gate_declaration_sha256": GT["declaration"]["sha256"], "gate_try": GT["gate_try"],
         "device_declared": A["device"], "origins": origins,
         "retrain_arms": dict({k: A["retrain_arms"].get(k) for k in ("requested", "effective", "lag_origins")},
                              # [s301a B1] the warm-up block cut (the first lag tested), for the gate's check
                              **({"warmup": {k: decl["frame"]["warmup"][k] for k in ("start_index", "end_index", "rows")}}
                                 if decl["frame"].get("warmup") else {})),
         "arms_result": {"path": str(ar), "sha256": sha256_file(ar)},
         "producer": {"driver_sha256": sha256_file(Path(__file__).resolve()), "mutant": mutant(),
                      "gate_hooks": A["gate_hooks"]},
         "written": now()}
    hits = _find_forbidden(g)
    if hits:
        raise StepFailed(f"gate result would carry verdict-like keys {hits[:3]}")
    write_json(out / GATE_RESULT_NAME, g)
    return g


def verify_arms_result(path) -> dict:
    """For the gate: re-check an arms_result.json against the files it names. Raises
    ArmsResultError naming the first problem; returns a summary. Never reads a grade."""
    path = Path(path)
    try:
        R = json.loads(path.read_bytes())
    except (OSError, ValueError) as e:
        raise ArmsResultError(f"{path}: unreadable: {e}")
    if not isinstance(R, dict) or R.get("schema") != ARMS_RESULT_SCHEMA:
        raise ArmsResultError(f"{path}: schema is not {ARMS_RESULT_SCHEMA}")
    body = {k: v for k, v in R.items() if k != "result_sha256"}
    if _canon_sha(body) != R.get("result_sha256"):
        raise ArmsResultError("result_sha256 does not match the file's contents (edited after writing)")
    hits = _find_forbidden(R)
    if hits:
        raise ArmsResultError(f"verdict-like keys present {hits[:3]}; a result file carries none")
    rr = R["producer"]["run_record"]
    if not Path(rr["path"]).is_file() or sha256_file(rr["path"]) != rr["sha256"]:
        raise ArmsResultError(f"run record {rr['path']} missing or changed")
    run = json.loads(Path(rr["path"]).read_bytes())
    origins = run["frame"]["origins"]
    if R["origins"] != origins:
        raise ArmsResultError(f"origins {R['origins']} != the run record's {origins}")
    if R["arms"] != list(ARM_NAMES) or list(run.get("arms", {}).get("arms", {})) != list(ARM_NAMES):
        raise ArmsResultError("arms are not the run record's incumbent and challenger")
    if run["arms"]["file"]["sha256"] != R["arms_file"]["sha256"] or \
            run["arms"]["declaration"]["sha256"] != R["declaration"]["sha256"]:
        raise ArmsResultError("arms file or declaration sha256 differs from the run record's")
    dp = Path(R["declaration"]["path"])
    if not dp.is_file() or sha256_file(dp) != R["declaration"]["sha256"]:
        raise ArmsResultError(f"G09 declaration {dp} missing or changed since the run")
    pk = R["primary_k"]
    if pk != run["arms"]["primary_k"] or R.get("distinct_k_rule") != run["arms"]["distinct_k_rule"]:
        raise ArmsResultError("primary_k or distinct_k_rule differs from the run record's")
    rule = R["distinct_k_rule"]
    keys = [(p["arm"], p["origin"]) for p in R["partitions"]]
    want = [(a_, o) for o in origins for a_ in ARM_NAMES]
    if sorted(keys) != sorted(want) or len(keys) != len(set(keys)):
        raise ArmsResultError(f"partitions {sorted(keys)} are not exactly arms x origins {want}")
    bt = {b["block"]: b for b in run["frame"]["block_table"]}
    tsets = {}
    for p in R["partitions"]:
        b = bt[p["origin"]]
        blk = [b["start_index"], b["end_index"]]
        if p["block"] != blk or p["upstream_unseen_from_index"] != blk[0] or p["seal_from"] != blk[0] \
                or p["data_cutoff_index"] != blk[0]:
            raise ArmsResultError(f"{p['arm']} origin {p['origin']}: block/seal/cutoff not the run record's {blk}")
        pf = Path(p["pools"]["path"])
        if not pf.is_file() or sha256_file(pf) != p["pools"]["sha256"]:
            raise ArmsResultError(f"{p['arm']} origin {p['origin']}: pools file {pf} missing or changed")
        recs = read_pools(pf)
        tg = sorted(x["target"]["combined_index"] for x in recs)
        if len(recs) != p["pools"]["records"] or len(recs) != p["targets"]["count"] or \
                _canon_sha(tg) != p["targets"]["combined_index_sha256"] or tg != list(range(blk[0], blk[1])):
            raise ArmsResultError(f"{p['arm']} origin {p['origin']}: targets are not every draw of {blk}")
        for x in recs:
            if x.get("abstain") or not pool_k_ok(x, pk, rule):
                raise ArmsResultError(f"{p['arm']} origin {p['origin']}: target {x['target']['combined_index']} "
                                      f"abstains or breaks distinct_k_rule {rule} at k {pk}")
            if x.get("config_id") != p["vote"]["config_id"] or x.get("arm_id") != p["vote"]["arm_id"]:
                raise ArmsResultError(f"{p['arm']} origin {p['origin']}: pool record config_id/arm_id is not "
                                      f"the partition's binding")
            if x.get("data_cutoff_index") != blk[0]:
                raise ArmsResultError(f"{p['arm']} origin {p['origin']}: pool cutoff != {blk[0]}")
        vr = Path(p["vote"]["dir"]) / "run_record.json"
        if not vr.is_file() or sha256_file(vr) != p["vote"]["run_record_sha256"]:
            raise ArmsResultError(f"{p['arm']} origin {p['origin']}: vote run record missing or changed")
        vrec = json.loads(vr.read_bytes())
        if vrec.get("config_id") != p["vote"]["config_id"] or vrec.get("arm_id") != p["vote"]["arm_id"]:
            raise ArmsResultError(f"{p['arm']} origin {p['origin']}: config_id/arm_id differ from the vote's own record")
        os_ = Path(p["origin_summary"]["path"])
        if not os_.is_file() or sha256_file(os_) != p["origin_summary"]["sha256"]:
            raise ArmsResultError(f"{p['arm']} origin {p['origin']}: origin summary missing or changed")
        for chk in ("step2", "device_readback", "fresh_studies", "cutoff", "step3", "scope"):
            if not (p.get(chk) or {}).get("ok"):
                raise ArmsResultError(f"{p['arm']} origin {p['origin']}: {chk} not ok")
        tsets.setdefault(p["origin"], {})[p["arm"]] = tg
    for o, d in tsets.items():
        if d["incumbent"] != d["challenger"]:
            raise ArmsResultError(f"origin {o}: the arms' target sets differ")
    _verify_retrain(R, run, origins)
    return {"ok": True, "origins": origins, "partitions": len(keys), "primary_k": pk, "distinct_k_rule": rule,
            "targets": sum(len(d["incumbent"]) for d in tsets.values()),
            "config_ids": {f"{p['arm']}/o{p['origin']}": p["vote"]["config_id"] for p in R["partitions"]},
            "gate_hooks_test_stub": R["producer"]["gate_hooks"].get("test_stub")}


def _verify_retrain(R, run, origins):
    """[s284a U1b] G28 re-checked from the files: with retrain_arms effective off (or absent, a
    result made before U1b) every partition voted with its own origin's model. With
    fresh_vs_stale every challenger partition did, and the incumbent partition of origin o voted
    with exactly the model of the challenger partition of the previous origin (the warm-up's,
    read from its hash-checked record, for the first origin)."""
    rt = R.get("retrain_arms") or {"effective": "off"}
    if rt.get("effective") != (((run.get("arms") or {}).get("retrain_arms") or {}).get("effective", "off")):
        raise ArmsResultError("retrain_arms effective differs from the run record's")
    by = {(p["arm"], p["origin"]): p for p in R["partitions"]}
    if rt.get("effective") in (None, "off"):
        for p in R["partitions"]:
            if p.get("model_origin", p["origin"]) != p["origin"]:
                raise ArmsResultError(f"{p['arm']} origin {p['origin']}: voted with origin "
                                      f"{p.get('model_origin')}'s model with retrain_arms off")
        return
    lag = rt.get("lag_origins")
    if rt.get("effective") != "fresh_vs_stale" or type(lag) is not int or lag != 1:   # [s296a F4] int 1 only
        raise ArmsResultError(f"retrain_arms {rt!r}: unknown mode")
    ws = rt.get("warmup_summary") or {}
    if not ws.get("path") or not Path(ws["path"]).is_file() or sha256_file(ws["path"]) != ws.get("sha256"):
        raise ArmsResultError("the warm-up origin's record is missing or changed")
    W = json.loads(Path(ws["path"]).read_bytes())
    if W.get("origin") != WARMUP or not W.get("train_only"):
        raise ArmsResultError("the warm-up record is not a train-only warm-up origin")
    wm = next(iter(W["step5"].values()))
    prev_model = (wm["checkpoint_sha256"], wm["frozen_sha256"]["best_model.meta.json"])
    for o in origins:
        c, n = by[("challenger", o)], by[("incumbent", o)]
        if c.get("model_origin") != o:
            raise ArmsResultError(f"challenger origin {o}: voted with origin {c.get('model_origin')}'s model")
        want = WARMUP if o == origins[0] else origins[origins.index(o) - 1]
        got = (n["model"]["checkpoint_sha256"], n["model"]["sidecar_sha256"])
        if n.get("model_origin") != want or got != prev_model or not (n.get("older_model") or {}).get("ok"):
            raise ArmsResultError(f"incumbent origin {o}: not the fresh model of origin {want!r} (G28)")
        prev_model = (c["model"]["checkpoint_sha256"], c["model"]["sidecar_sha256"])


def swap_step2_config(s2o, decl):
    """Self-test fault (G07 b): replace the declared config and its pin by another VALID pinned
    config for the same NPZ after the declaration (load_pinned accepts it; only the read-back of
    the declared bytes can catch it). Once per file."""
    s2 = _step2_mod()
    cp = Path(s2o["path"])
    if sha256_file(cp) != s2o["sha256"]:
        return
    pin = json.loads(s2.pin_path_for(cp).read_bytes())
    params = dict(pin["params"])
    sp = pin["search_space"]["residue_mod_1"]
    params["residue_mod_1"] = sp["low"] if params["residue_mod_1"] != sp["low"] else sp["low"] + 1
    s2.write_config_and_pin(params, cp, producer={**pin.get("producer", {}), "mutant": "swap_step2_config"},
                            inputs=pin["inputs"])


def other_pinned_config(s2o, d: Path) -> str:
    """Self-test fault (G07 c): a second valid pin for the same NPZ, other params, for Step 5 only."""
    s2 = _step2_mod()
    d.mkdir(parents=True, exist_ok=True)
    pin = json.loads(Path(s2o["pin_path"]).read_bytes())
    params = dict(pin["params"])
    sp = pin["search_space"]["residue_mod_2"]
    params["residue_mod_2"] = sp["low"] if params["residue_mod_2"] != sp["low"] else sp["low"] + 1
    cp = d / Path(s2o["path"]).name
    if not cp.exists():
        s2.write_config_and_pin(params, cp, producer={**pin.get("producer", {}), "mutant": "step5_other_pin"},
                                inputs=pin["inputs"])
    return str(cp)


ARM_OWN_DIRS = ("copy", "step3", "step5", "frozen", "winner", "vote", "grade")


def arm_isolation(out, i, arm, P, s3):
    """G02: this arm's copy, Step 3, Step 5, frozen, winner, vote and grade directories are its
    own (no path equal to or inside another arm's), and Step 3's record is of this arm's copy."""
    problems = []
    mine = {k: Path(P[k]).resolve() for k in ARM_OWN_DIRS}
    for other in ARM_NAMES:
        if other == arm:
            continue
        Q = origin_paths(out, i, other)
        for k in ARM_OWN_DIRS:
            q = Path(Q[k]).resolve()
            for kk, m in mine.items():
                if m == q or is_under(m, q) or is_under(q, m):
                    problems.append(f"{kk} {m} overlaps {other}'s {k}")
    rc = Path(((s3.get("run_copy") or {}).get("dir")) or "/nonexistent").resolve()
    if rc != mine["copy"]:
        problems.append(f"Step 3 record is of run copy {rc}, not this arm's {mine['copy']}")
    return {"own_dirs": {k: str(v) for k, v in mine.items()}, "shared": {"split": str(P["split"])},
            "problems": problems, "ok": not problems}


def step3_error_check(rows, s3, max_rows):
    """G05: Step 3 exit (the step ran to exit 0: R.step raises otherwise), its status, and the
    error rows in its output (a row with an 'error' key, and the chunks' own seed-error counts)."""
    n_rows = sum(1 for r in rows if isinstance(r, dict) and "error" in r)
    n_flag = sum(int((c.get("flags") or {}).get("seed_errors") or 0) for c in (s3.get("chunks") or []))
    n = max(n_rows, n_flag)
    if mut("step3_error_rows_dropped"):
        n = 0
    return {"exit": 0, "status": s3.get("status"), "partial": s3.get("partial"), "rows": len(rows),
            "error_rows": n, "error_rows_in_output": n_rows, "chunk_seed_errors": n_flag,
            "max_error_rows": max_rows, "ok": s3.get("status") == "ok" and not s3.get("partial") and n <= max_rows}


def _row_step2(r):
    md = r.get("metadata") if isinstance(r, dict) else None
    return md.get(STEP2_ROW_KEY) if isinstance(md, dict) else None


def step2_readback_step3(s2o, s3, rows):
    """G07, Step 3: what the harness recorded it read, and the stamp on every row."""
    problems = []
    rec = s3.get("step2")
    stamps = {json.dumps(_row_step2(r), sort_keys=True) for r in rows}
    if s2o is None:
        if rec is not None:
            problems.append("an off arm's Step 3 ran with Step 2 on")
        if stamps != {"null"}:
            problems.append(f"an off arm's rows carry Step 2 stamps {sorted(stamps)[:2]}")
        return {"step2_apply": "off", "row_stamps": sorted(stamps), "problems": problems, "ok": not problems}
    if not isinstance(rec, dict) or rec.get("step2_apply") != "on":
        problems.append("Step 3 recorded no Step 2 on (the on arm ran off)")
        rec = {}
    cfg, pin = rec.get("config") or {}, rec.get("pin") or {}
    if cfg.get("sha256") != s2o["sha256"] or Path(cfg.get("path") or "/x").resolve() != Path(s2o["path"]).resolve():
        problems.append(f"Step 3 read config {cfg.get('sha256')}, declared {s2o['sha256']}")
    if pin.get("sha256") != s2o["pin_sha256"]:
        problems.append(f"Step 3 read pin {pin.get('sha256')}, declared {s2o['pin_sha256']}")
    if rec.get("config_sha256") != s2o["config_sha256"] or rec.get("pin_digest") != s2o["pin_digest"]:
        problems.append("Step 3's config_sha256/pin_digest are not the declared pin's")
    want = json.dumps({"applied": True, "config_sha256": s2o["config_sha256"]}, sort_keys=True)
    if stamps != {want}:
        problems.append(f"rows carry stamps {sorted(stamps)[:2]}, not the declared config only")
    br = rec.get("binding_record") or {}
    if not br.get("path") or not Path(br["path"]).is_file() or sha256_file(br["path"]) != br.get("sha256"):
        problems.append("Step 3 binding record missing or changed")
    return {"step2_apply": "on", "config_sha256": rec.get("config_sha256"), "pin_digest": rec.get("pin_digest"),
            "config_file_sha256": cfg.get("sha256"), "pin_file_sha256": pin.get("sha256"),
            "binding_record": br, "row_stamps": sorted(stamps), "problems": problems, "ok": not problems}


def step2_readback_step5(s2o, shim, side, s3, surv):
    """G07, Step 5: the module argv the shim recorded (with each file's sha256) and the Step 2
    record the module wrote into the sidecar (data_context.step2)."""
    problems = []
    rb = ((shim.get("readback") or {}).get("step2")) or {}
    dc2 = (side.get("data_context") or {}).get("step2")
    if not rb:
        problems.append("the shim recorded no Step 2 read-back")
    if s2o is None:
        if rb.get("step2_apply") != "off":
            problems.append(f"an off arm's Step 5 ran with --step2-apply {rb.get('step2_apply')}")
        if dc2 is not None:
            problems.append("an off arm's sidecar records a Step 2 config")
        return {"step2_apply": "off", "problems": problems, "ok": not problems}
    if rb.get("step2_apply") != "on":
        problems.append(f"Step 5 ran with --step2-apply {rb.get('step2_apply')}")
    if (rb.get("step2_config") or {}).get("sha256") != s2o["sha256"]:
        problems.append(f"Step 5 read config {(rb.get('step2_config') or {}).get('sha256')}, declared {s2o['sha256']}")
    if (rb.get("step2_pin") or {}).get("sha256") != s2o["pin_sha256"]:
        problems.append(f"Step 5 read pin {(rb.get('step2_pin') or {}).get('sha256')}, declared {s2o['pin_sha256']}")
    br = ((s3.get("step2") or {}).get("binding_record") or {})
    if (rb.get("step3_binding") or {}).get("sha256") != br.get("sha256"):
        problems.append("Step 5's --step3-binding is not this arm's Step 3 binding record")
    if not isinstance(dc2, dict) or dc2.get("config_sha256") != s2o["config_sha256"] \
            or dc2.get("pin_digest") != s2o["pin_digest"]:
        problems.append(f"sidecar data_context.step2 {None if not isinstance(dc2, dict) else dc2.get('config_sha256')} "
                        f"is not the declared config {s2o['config_sha256']}")
    elif dc2.get("step3_aggregate_sha256") != sha256_file(surv):
        problems.append("sidecar data_context.step2 names another Step 3 aggregate")
    return {"step2_apply": "on", "argv": rb, "sidecar_step2": dc2, "problems": problems, "ok": not problems}


def step2_readback_vote(s2o, vr, models_dir, sidecar_sha):
    """G07, the consumer (Step 6 vote): it verified the frozen sidecar's bytes, and that sidecar
    records the declared Step 2 config (on) or none (off)."""
    problems = []
    dp_ = vr.get("declared_parameters") or {}
    if dp_.get("expect_sidecar_sha256") != sidecar_sha:
        problems.append("the vote did not verify the frozen winner sidecar")
    sp = Path(models_dir) / "best_model.meta.json"
    side = json.load(open(sp)) if sp.is_file() else {}
    if sha256_file(sp) != sidecar_sha if sp.is_file() else True:
        problems.append("frozen sidecar missing or changed")
    dc2 = (side.get("data_context") or {}).get("step2")
    if s2o is None:
        if dc2 is not None:
            problems.append("an off arm's voted model records a Step 2 config")
    elif not isinstance(dc2, dict) or dc2.get("config_sha256") != s2o["config_sha256"]:
        problems.append("the voted model does not record the declared Step 2 config")
    return {"sidecar_sha256": sidecar_sha, "model_step2_config_sha256": (dc2 or {}).get("config_sha256")
            if isinstance(dc2, dict) else None, "problems": problems, "ok": not problems}


def frozen_scope_check(rec, P, surv, decl, winners, frozen_all, AC):
    """G06: right before the first vote, re-hash every input the votes read: the scored file,
    the run copy's NPZ, the Step 3 binding record (on), each frozen winner and family."""
    problems = []
    if sha256_file(surv) != rec["labels"]["survivors_with_scores_sha256"]:
        problems.append(f"scored file {surv} changed after Step 3/Step 5 read it")
    npz = P["copy"] / "bidirectional_survivors_binary.npz"
    if sha256_file(npz) != decl["inputs"]["npz"]["generation_digest"]:
        problems.append("run copy NPZ is not the generation digest")
    br = ((AC.get("G07_step2") or {}).get("step3") or {}).get("binding_record") or {}
    if br.get("path") and sha256_file(br["path"]) != br.get("sha256"):
        problems.append("Step 3 binding record changed")
    for s_, w in winners.items():
        for n, h in w["frozen_sha256"].items():
            if sha256_file(Path(w["frozen_dir"]) / n) != h:
                problems.append(f"winner s{s_} {n} changed")
    for s_, fams in frozen_all.items():
        for fam, f in fams.items():
            for n, h in f["sha256"].items():
                if sha256_file(Path(f["dir"]) / n) != h:
                    problems.append(f"frozen {fam} s{s_} {n} changed")
    return {"scored_sha256": rec["labels"]["survivors_with_scores_sha256"], "problems": problems,
            "ok": not problems}


def check_origin_pair(decl, i, by_arm):
    """After both arms of origin i: G08 (c), (d) and the distinct-k rule on the primary-k pools;
    both arms share the split files, block, seal and k (G02)."""
    A = decl["arms"]
    pk = A["primary_k"]
    bt = decl["frame"]["block_table"][i]
    expected = range(bt["start_index"], bt["end_index"])
    pools = {}
    shared = {}
    for arm, r in by_arm.items():
        lv = [v for v in r["votes"] if v["role"] == "learned" and v["pool_size"] == pk]
        pools[arm] = read_pools(Path(lv[0]["dir"]) / "pools.jsonl") if len(lv) == 1 else []
        if mut("drop_target_challenger") and arm == "challenger" and pools[arm]:   # self-test fault (G08 c)
            pools[arm] = pools[arm][1:]
        if mut("abstain_challenger") and arm == "challenger" and pools[arm]:       # self-test fault (G08 d)
            pools[arm][0] = {**pools[arm][0], "abstain": True, "pool": []}
        shared[arm] = (r["train_history"]["sha256"], r["leak_checks"]["L5_vote_seal"]["seal_from"],
                       tuple(r["leak_checks"]["L6_grade_block"]["grade_block"]))
    out = check_pair_pools(expected, pools, pk, A["distinct_k_rule"])
    if len(set(shared.values())) != 1:
        out["problems"].append(f"G02 arms do not share split files, seal and grade block: {shared}")
        out["ok"] = False
    out["origin"] = i
    return out


# --------------------------------------------------------------------------- origin -----
def py():
    return [sys.executable, "-u", "-B"]


def origin_paths(out: Path, i: int, arm=None):
    """arm None (no --arms-file) = today's layout. With an arm: split files stay shared at
    origin_i/split; everything an arm builds lives under origin_i/arms/<arm>/ (G02)."""
    o0 = out / f"origin_{i}"
    o = o0 if arm is None else o0 / "arms" / arm
    return {"o": o, "split": o0 / "split", "copy": o / "copy", "step3": o / "step3", "step5": o / "step5",
            "frozen": o / "frozen", "winner": o / "winner", "vote": o / "vote", "grade": o / "grade",
            "scratch": o / "_env"}


def freeze(src_dir: Path, ck: Path, dst: Path):
    dst.mkdir(parents=True)
    shutil.copyfile(src_dir / "best_model.meta.json", dst / "best_model.meta.json")
    shutil.copyfile(ck, dst / ck.name)
    shas = {n: sha256_file(dst / n) for n in ("best_model.meta.json", ck.name)}
    return shas


def make_read_only(d: Path):
    for f in d.iterdir():
        f.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    d.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)


def run_origin(R: Runner, a, decl, i, idx, draws, prev_rec, arm=None, train_only=False):
    """One origin of one arm. train_only ([s284a U1b], the warm-up origin i == WARMUP): stops after
    the model is frozen and chosen; nothing is voted or graded."""
    fr = decl["frame"]
    bt = fr["warmup"] if i == WARMUP else fr["block_table"][i]
    if (i == WARMUP) != bool(train_only):
        raise StepFailed(f"origin {i}: train_only {train_only} (only the warm-up origin is train-only)")
    b_i, b_next = bt["start_index"], bt["end_index"]
    T, _ = label_window(fr, b_i)
    P = origin_paths(R.out, i, arm)
    P["o"].mkdir(parents=arm is not None, exist_ok=a.resume)
    P["scratch"].mkdir(exist_ok=True)
    rec = {"label": LABEL, "origin": i, "block": bt, "train": [0, T], "label_block": [T, b_i],
           "leak_checks": {}, "mutant": mutant()}
    AS = decl.get("arms")
    spec = AS["arms"][arm] if (AS is not None and arm is not None) else None
    armed = spec is not None              # two-arm checks run only with --arms-file
    if armed:
        rec.update(arm=arm, dir=str(P["o"]), arm_checks={})
        AC = rec["arm_checks"]
        # [s284a U1b] the warm-up trains under the first origin's setting (one setting per run)
        s2k = str(fr["origins"][0]) if i == WARMUP else str(i)
        s2o = spec["step2_by_origin"][s2k] if spec["step2_apply"] == "on" else None
        arm_pre = f"{arm}_"
    else:
        s2o, arm_pre = None, ""
    label_end = b_next if mut("label_includes_origin") else b_i
    GT = (AS or {}).get("gate") if armed else None          # [s99f] the gate try, if any
    # [s104a owner R12] in a gate try the holdout ends at the label block's end (the origin b_i):
    # no draw at or after the origin is written for the run-copy builder (Step 3's inputs)
    hold_end = label_end if GT else len(draws)
    cpu_env = base_env(P["scratch"], "")

    # ---- 0. split files: train [0, T), holdout [T, N) as the builder's contract needs --------
    P["split"].mkdir(exist_ok=True)
    trp, hop = P["split"] / "train_history.json", P["split"] / "holdout_history.json"
    if not trp.exists():
        cut = T + 1 if (armed and mut("train_off_by_one")) else T   # self-test fault (G04)
        write_json(trp, draws[:cut])
        # [s99f] L-4, [s104a owner R12]: in a gate try the holdout ends at the origin b_i (so no
        # row at or after the origin, and none of a later sealed slice, is written); outside a
        # gate try it runs to the dataset end, as before.
        write_json(hop, draws[cut:hold_end])    # the builder checks dataset == train + holdout; it
                                                # lists holdout[label_count:] only as grade records
    train_sha = sha256_file(trp)
    rec["train_history"] = {"path": str(trp), "sha256": train_sha, "draws": T}
    # [s109e A3-4, owner R12] in a gate try the builder gets a dataset file that stops at the
    # origin (rows [0, hold_end) of the declared dataset, byte-for-byte records), never the whole
    # reserved dataset; outside a gate try it gets the declared dataset as before.
    ds_arg = {"path": decl["inputs"]["dataset"]["path"], "sha256": decl["inputs"]["dataset"]["sha256"]}
    if GT:
        dsp = P["split"] / "dataset_prefix.json"
        if not dsp.exists():
            src = Path(decl["inputs"]["dataset"]["path"])
            raw = src.read_bytes()
            if hashlib.sha256(raw).hexdigest() != decl["inputs"]["dataset"]["sha256"]:
                raise Refused(f"dataset {src} changed since the declaration (sha256)")
            rows = json.loads(raw)
            if not isinstance(rows, list) or len(rows) < hold_end:
                raise Refused(f"dataset {src} has no rows [0, {hold_end})")
            write_json(dsp, rows[:hold_end])
        ds_arg = {"path": str(dsp), "sha256": sha256_file(dsp)}
        rec["dataset_prefix"] = {"path": ds_arg["path"], "sha256": ds_arg["sha256"],
                                 "rows": hold_end}
    if armed:
        # G04 cutoff, first part: the bytes every child will consume end exactly at T and b_i
        n_tr, n_ho = len(json.load(open(trp))), len(json.load(open(hop)))
        AC["G04_cutoff"] = {"train_file_draws": n_tr, "T": T, "b_i": b_i,
                            "split_total": n_tr + n_ho, "dataset_rows": len(draws),
                            "holdout_end": hold_end,
                            "ok": n_tr == T and n_tr + n_ho == hold_end}
        if not AC["G04_cutoff"]["ok"] and not mut("cutoff_unreconciled"):
            raise LeakCheck(f"G04 origin {i} arm {arm}: train file holds {n_tr} draws, the origin's train is "
                            f"[0, {T}) (split total {n_tr + n_ho} of {len(draws)}); cutoff does not reconcile")

    # ---- 1. run copy (labels = [T, b_i)) ----------------------------------------------
    argv = py() + [str(BUILDER), "--npz", decl["inputs"]["npz"]["path"],
                   "--generation-digest", decl["inputs"]["npz"]["generation_digest"],
                   "--train-history", str(trp), "--holdout-history", str(hop),
                   "--dataset", ds_arg["path"],
                   "--dataset-digest", ds_arg["sha256"]]
    for c in decl["inputs"]["scorer_configs"]:
        argv += ["--config", c["path"]]
    argv += ["--label-start", "0", "--label-count", str(label_end - T),
             "--grade-sessions", "all", "--out-dir", str(P["copy"])]
    if GT:      # [s99f] the label block may lie inside the active slice: the gate try names it
        argv += ["--gate-try", json.dumps(GT["gate_try"], sort_keys=True),
                 "--holdout-end-index", str(hold_end),
                 # [s109e A3-4] the declared dataset the prefix was cut from (bound by sha256)
                 "--dataset-prefix-of", decl["inputs"]["dataset"]["path"],
                 "--dataset-prefix-of-digest", decl["inputs"]["dataset"]["sha256"]]
        if GT.get("config_path"):       # [s99f3] same reservation as the gate's hook check
            argv += ["--gate-config", str(GT["config_path"])]
    R.step(f"o{i}/copy", argv, WT, cpu_env, P["o"] / "copy.log", P["o"] / "copy.DONE.json",
           lambda: {"label": P["copy"] / "label_block_history.json",
                    "train": P["copy"] / "train_history.json",
                    "record": P["copy"] / "run_record.json"})
    lab = json.load(open(P["copy"] / "label_block_history.json"))
    ok_l1 = (len(lab) == b_i - T and lab == draws[T:b_i]
             and sha256_file(P["copy"] / "train_history.json") == train_sha)
    rec["leak_checks"]["L1_label_block"] = {"expected": [T, b_i], "len": len(lab), "ok": ok_l1,
                                            "sha256": sha256_file(P["copy"] / "label_block_history.json")}
    if not ok_l1 and not mut("nocheck"):
        raise LeakCheck(f"L1 origin {i}: label block is not dataset draws [{T}, {b_i}) or train != [0, {T})")

    # ---- 2. Step 3 -------------------------------------------------------------------
    cfg = Path(decl["inputs"]["scorer_configs"][0]["path"]).name if decl["inputs"]["scorer_configs"] else None
    argv = py() + [str(STEP3), "--run-copy", str(P["copy"]), "--out-dir", str(P["step3"]),
                   "--chunk-size", str(a.step3_chunk_size), "--workers", str(a.step3_workers),
                   "--device", a.step3_device]
    if cfg:
        argv += ["--config", f"configs/{cfg}"]
    if a.step3_device == "cuda":
        argv += ["--gpu-ids", a.gpu_id]
    if s2o is not None:
        if mut("swap_step2_config"):          # self-test fault (G07 b): config replaced after declaration
            swap_step2_config(s2o, decl)
        if not mut("arm_on_runs_off"):         # self-test fault (G07 a): the on arm silently runs off
            argv += ["--step2-apply", "on", "--step2-config", s2o["path"]]
    own_options_check(argv[len(py()) + 1:], STEP3_DRIVER_SET | (ARMS_STEP3_SET if armed else set()),
                      "Step 3 argv")
    argv += shlex.split(a.step3_extra_args)
    s3env = base_env(P["scratch"], a.gpu_id if a.step3_device == "cuda" else "")
    reuse = armed and arm == "challenger" and mut("challenger_reuses_incumbent_step3")   # fault (G02)
    if reuse:
        P["step3"] = origin_paths(R.out, i, "incumbent")["step3"]
    else:
        R.step(f"o{i}/{arm_pre}step3", argv, WT, s3env, P["o"] / "step3.log", P["o"] / "step3.DONE.json",
               lambda: {"survivors": P["step3"] / "survivors_with_scores.json",
                        "record": P["step3"] / "run_record.json"}, gpu=(a.step3_device == "cuda"))
    s3 = json.load(open(P["step3"] / "run_record.json"))
    if armed:
        AC["G02_isolation"] = arm_isolation(R.out, i, arm, P, s3)
        if not AC["G02_isolation"]["ok"] and not mut("isolation_unchecked"):
            raise ArmCheck(f"G02 origin {i} arm {arm}: {AC['G02_isolation']['problems']}")
    s3_in = s3.get("inputs", {})
    hold_sha = (s3_in.get("holdout") or {}).get("sha256")
    s3_train = (s3_in.get("train") or {}).get("sha256")
    ok_l2 = (s3.get("status") == "ok" and not s3.get("partial") and
             hold_sha == rec["leak_checks"]["L1_label_block"]["sha256"] and s3_train == train_sha)
    surv = P["step3"] / "survivors_with_scores.json"
    rec["leak_checks"]["L2_step3_inputs"] = {"holdout_sha256": hold_sha, "train_sha256": s3_train,
                                             "status": s3.get("status"), "ok": ok_l2}
    if not ok_l2 and not mut("nocheck"):
        raise LeakCheck(f"L2 origin {i}: Step 3 inputs are not the label block and train history")
    rec["labels"] = {"survivors_with_scores_sha256": sha256_file(surv),
                     "rows": (s3.get("checks") or {}).get("rows")}
    if armed:
        rows3 = json.load(open(surv))
        AC["G05_step3"] = step3_error_check(rows3, s3, a.step3_max_error_rows)
        if not AC["G05_step3"]["ok"]:
            raise StepFailed(f"G05 origin {i} arm {arm}: Step 3 wrote {AC['G05_step3']['error_rows']} error "
                             f"row(s) (allowed {a.step3_max_error_rows}); refused")
        AC["G07_step2"] = {"step3": step2_readback_step3(s2o, s3, rows3), "step5": {}, "vote": {}}
        if not AC["G07_step2"]["step3"]["ok"] and not mut("step2_readback_off"):
            raise ArmCheck(f"G07 origin {i} arm {arm}: Step 3 did not read the declared Step 2 setting: "
                           f"{AC['G07_step2']['step3']['problems']}")
        del rows3
        AC["G29_device"] = {"declared": AS["device"], "step3": device_readback_step3(AS["device"], s3),
                            "step5": {}, "vote": {}}
        if not AC["G29_device"]["step3"]["ok"]:
            raise ArmCheck(f"G29 origin {i} arm {arm}: Step 3 did not run on the declared device "
                           f"{AS['device']}: {AC['G29_device']['step3']}")
        AC["G03_fresh_study"] = {}

    # ---- 3. Step 5 per seed and family ----------------------------------------------
    lottery = str(trp)
    if mut("step5_lottery_future"):
        fut = P["o"] / "lottery_with_future.json"
        json.dump(draws[:b_next], open(fut, "w"))     # self-test mutant: block i reaches Step 5
        lottery = str(fut)
    fam_by_seed = {}
    for seed in decl["learned"]["split_seeds"]:
        fam_res = {}
        for fam in decl["learned"]["families"]:
            rd = P["step5"] / f"s{seed}" / fam
            rd.parent.mkdir(parents=True, exist_ok=True)
            if rd.exists() and not a.resume:
                raise Refused(f"{rd} exists and --resume not given")
            cuda = a.gpu_id if decl["learned"]["step5_cuda"] == "visible" else ""
            env = base_env(rd / "_env", cuda)
            env["PYTHONPATH"] = str(WT)
            if fam == "lightgbm":
                env["S88_FORCE_LGBM_CPU"] = "1"     # as the compare-models parent (:264-265)

            def prepare(rd=rd, fam=fam, seed=seed, env=env):
                if armed:
                    # G03: the module keeps its Optuna study in <cwd>/optuna_studies with
                    # load_if_exists=True (meta_prediction_optimizer_anti_overfit.py:1899-1935);
                    # a study already there would be continued, not started fresh
                    if mut("preseed_study"):         # self-test fault (G03)
                        (rd / "optuna_studies").mkdir(parents=True, exist_ok=True)
                        (rd / "optuna_studies" / "preseeded.db").write_bytes(b"")
                    if (rd / "optuna_studies").exists() and not mut("study_not_checked"):
                        raise ArmCheck(f"G03 origin {i} arm {arm} s{seed}/{fam}: {rd / 'optuna_studies'} "
                                       f"exists before Step 5 starts (a pre-seeded or reused study)")
                # The final NN call runs train_single_trial.py relative to cwd (:2563, :2602);
                # fold calls use the module's directory (:1949-1953). Both are worktree files.
                shutil.copyfile(TST, rd / "train_single_trial.py")
                lines = [f"date={now()}", f"family={fam}", f"split_seed={seed}", f"cwd={rd}",
                         f"train_single_trial_sha256={sha256_file(rd / 'train_single_trial.py')}",
                         f"module_sha256={sha256_file(MODULE5)}"]
                lines += sorted(f"{k}={env[k]}" for k in env if k in ENV_KEYS)
                (rd / "run_env.txt").write_text("\n".join(lines) + "\n")

            margs = ["--survivors", str(surv), "--lottery-data", lottery, "--model-type", fam,
                     "--output-dir", str(rd / "models" / "reinforcement"),
                     "--trials", str(decl["learned"]["trials"]), "--k-folds", str(decl["learned"]["k_folds"]),
                     # [R1-6] the sidecar's holdout_window comes from this file: the label block
                     # Step 3 scored against (checked by L2 above), so it ends at draw b_i
                     "--holdout-history", str(P["copy"] / "label_block_history.json")]
            binding3 = P["step3"] / "survivors_with_scores.step2_binding.json"
            if s2o is not None and not mut("arm_on_runs_off"):
                cfg5 = s2o["path"]
                if mut("step5_other_pin"):       # self-test fault (G07 c): Step 5 gets another pin
                    cfg5 = other_pinned_config(s2o, P["o"] / "other_pin")
                margs += ["--step2-apply", "on", "--step2-config", cfg5, "--step3-binding", str(binding3)]
            own_options_check(margs, STEP5_DRIVER_SET | (ARMS_STEP5_SET if armed else set()),
                              "Step 5 module argv")
            margs += decl["learned"]["step5_extra_args"]
            if fam == "neural_net":
                margs += decl["learned"]["nn_args"]
            shim_own = ["--split-seed", str(seed), "--capture-dir", str(rd / "shim_capture"),
                        "--script", str(MODULE5), "--target-field", decl["learned"]["target_field"]]
            if armed:
                shim_own += ["--readback", "on"]
            own_options_check(shim_own, SHIM_SET | (ARMS_SHIM_SET if armed else set()), "Step 5 shim argv")
            argv = py() + [str(SHIM)] + shim_own + ["--"] + margs
            gpu = bool(cuda) and fam in ("neural_net", "xgboost", "catboost")
            try:
                R.step(f"o{i}/{arm_pre}step5/s{seed}/{fam}", argv, rd, env, Path(str(rd) + ".log"),
                       Path(str(rd) + ".DONE.json"),
                       lambda rd=rd: {"sidecar": rd / "models" / "reinforcement" / "best_model.meta.json",
                                      "shim": rd / "shim_capture" / "shim_summary.json"},
                       gpu=gpu, prepare=prepare)
                ck_out = Path(str(rd) + ".check.json")
                R.step(f"o{i}/{arm_pre}step5/s{seed}/{fam}/check",
                       py() + [str(CHECK5), "--run-dir", str(rd), "--family", fam,
                               "--expected-trials", str(decl["learned"]["trials"]), "--out", str(ck_out)],
                       WT, base_env(rd / "_env", ""), Path(str(rd) + ".check.log"),
                       Path(str(rd) + ".check.DONE.json"), lambda ck_out=ck_out: {"check": ck_out})
                ck = json.load(open(ck_out))
            except StepFailed as e:
                if decl["learned"]["on_family_failure"] == "stop":
                    raise
                fam_res[fam] = {"eligible": False, "reason": str(e)}
                continue
            shim = json.load(open(rd / "shim_capture" / "shim_summary.json"))
            sargv = shim.get("argv", [])
            used_surv = sargv[sargv.index("--survivors") + 1] if "--survivors" in sargv else None
            used_lot = sargv[sargv.index("--lottery-data") + 1] if "--lottery-data" in sargv else None
            tgt = shim.get("target") or {}
            surv_ok = (used_surv == str(surv)) if not tgt.get("rewritten") else \
                (tgt.get("original_sha256") == rec["labels"]["survivors_with_scores_sha256"]
                 and used_surv == tgt.get("derived_survivors"))
            lot_ok = used_lot is not None and sha256_file(used_lot) == train_sha
            rec["leak_checks"].setdefault("L3_step5_inputs", {})[f"s{seed}/{fam}"] = {
                "survivors": used_surv, "lottery_data": used_lot, "target": tgt.get("field"),
                "ok": surv_ok and lot_ok}
            if not (surv_ok and lot_ok) and not mut("nocheck"):
                raise LeakCheck(f"L3 origin {i} s{seed}/{fam}: Step 5 inputs are not this origin's "
                                f"labels and train history")
            # [LL-3] the trained sidecar must hold exactly this family's recorded selection
            ll3_rec = decl["pipeline_switches"]["LL-3"]
            fam_req = ((ll3_rec.get("requested") or {}).get("per_family") or {}).get(fam, {})
            if mut("ll3_sidecar_differs"):    # self-test mutant: the record names another setting
                fam_req = {**fam_req, "--exclude-feature-groups": "global"}
            sc = _caps().check_ll3_sidecar(rd / "models" / "reinforcement" / "best_model.meta.json", fam_req)
            rec.setdefault("switch_checks", {}).setdefault("LL3_sidecar_selection", {})[f"s{seed}/{fam}"] = sc
            if not sc["ok"] and not mut("nocheck"):
                raise SwitchCheck(f"LL-3 origin {i} s{seed}/{fam}: the trained sidecar's feature selection "
                                  f"{sc['found']} is not the recorded request {sc['expected']}")
            if armed:
                key = f"s{seed}/{fam}"
                side = json.load(open(rd / "models" / "reinforcement" / "best_model.meta.json"))
                AC["G03_fresh_study"][key] = check_fresh_study(rd, decl["learned"]["trials"])
                if not AC["G03_fresh_study"][key]["ok"]:
                    raise ArmCheck(f"G03 origin {i} arm {arm} {key}: not exactly one fresh study with "
                                   f"{decl['learned']['trials']} trials: {AC['G03_fresh_study'][key]}")
                AC["G07_step2"]["step5"][key] = step2_readback_step5(s2o, shim, side, s3, surv)
                if not AC["G07_step2"]["step5"][key]["ok"] and not mut("step2_readback_off"):
                    raise ArmCheck(f"G07 origin {i} arm {arm} {key}: Step 5 did not read the declared Step 2 "
                                   f"setting: {AC['G07_step2']['step5'][key]['problems']}")
                AC["G29_device"]["step5"][key] = device_readback_step5(step5_child_device(AS["device"], fam), shim)
                if not AC["G29_device"]["step5"][key]["ok"]:
                    raise ArmCheck(f"G29 origin {i} arm {arm} {key}: Step 5 did not run on its declared device: "
                                   f"{AC['G29_device']['step5'][key]}")
                tw = ((side.get("data_context") or {}).get("training_window") or {})
                c5 = {"sidecar_training_draws": tw.get("draw_count"), "T": T, "ok": tw.get("draw_count") == T}
                AC["G04_cutoff"].setdefault("step5", {})[key] = c5
                if not c5["ok"]:
                    AC["G04_cutoff"]["ok"] = False
                    if not mut("cutoff_unreconciled"):
                        raise LeakCheck(f"G04 origin {i} arm {arm} {key}: Step 5 trained on {tw.get('draw_count')} "
                                        f"draws, the origin's train is [0, {T})")
            fam_res[fam] = {"eligible": ck.get("status") == "ok" and ck.get("cv_score") is not None
                            and math.isfinite(ck["cv_score"]),
                            "cv_score": ck.get("cv_score"), "check_status": ck.get("status"),
                            "problems": ck.get("problems"),
                            "first_permutation_sha256": (ck.get("shim", {}).get("first_permutation") or {}).get("sha256"),
                            "sidecar_sha256": ck.get("sidecar", {}).get("sha256"),
                            "checkpoint_path": ck.get("checkpoint", {}).get("path"),
                            "checkpoint_sha256": ck.get("checkpoint", {}).get("sha256"),
                            "model_dir": str(rd / "models" / "reinforcement")}
            if ck.get("status") != "ok" and decl["learned"]["on_family_failure"] == "stop":
                raise StepFailed(f"o{i} s{seed}/{fam}: check problems {ck.get('problems')}")
        fam_by_seed[seed] = fam_res

    # ---- 4. freeze every eligible family, then choose (L4) ----------------------------
    winners, frozen_all = {}, {}
    for seed, fam_res in fam_by_seed.items():
        frozen_all[seed] = {}
        for fam, r in fam_res.items():
            if not r.get("eligible"):
                continue
            fd = P["frozen"] / f"s{seed}" / fam
            if fd.exists():
                if not a.resume:
                    raise Refused(f"{fd} exists")
                shas = {n: sha256_file(fd / n) for n in ("best_model.meta.json", Path(r["checkpoint_path"]).name)}
            else:
                shas = freeze(Path(r["model_dir"]), Path(r["checkpoint_path"]), fd)
                make_read_only(fd)
            if shas["best_model.meta.json"] != r["sidecar_sha256"] or \
                    shas[Path(r["checkpoint_path"]).name] != r["checkpoint_sha256"]:
                raise StepFailed(f"o{i} s{seed}/{fam}: frozen copy differs from the checked artifacts")
            frozen_all[seed][fam] = {"dir": str(fd), "sha256": shas, **{k: r[k] for k in (
                "cv_score", "checkpoint_sha256", "sidecar_sha256", "first_permutation_sha256")}}
        winners[seed] = choose(R, a, decl, P, i, seed, fam_res, frozen_all[seed], prev_rec, b_i)
    rec["step5"] = {f"s{s}": w for s, w in winners.items()}
    rec["frozen_families"] = {f"s{s}": v for s, v in frozen_all.items()}
    rec["leak_checks"]["L4_choice"] = {
        f"s{s}": {"model_type": w["model_type"], "frozen_at": w["frozen_at"], "rule": w["rule_used"],
                  "evidence_blocks": w["evidence_blocks"], "winner_json_sha256": w["winner_json_sha256"],
                  "ok": all(e[1] <= b_i for e in w["evidence_blocks"])} for s, w in winners.items()}
    if not all(v["ok"] for v in rec["leak_checks"]["L4_choice"].values()) and not mut("nocheck"):
        raise LeakCheck(f"L4 origin {i}: model choice used a block at or after b_i")

    # ---- 4b. ranker arms (ADDENDUM_2), label draws [T, b_i) only (L7) -------------------
    rankers = {}
    for seed in decl["learned"]["split_seeds"]:
        for obj in decl["learned"]["ranker"]["arms"]:
            if not frozen_all[seed]:
                raise StepFailed(f"o{i} s{seed}: no frozen Step 5 sidecar to template the ranker on")
            tpl = Path(next(iter(frozen_all[seed].values()))["dir"]) / "best_model.meta.json"
            rd = P["step5"] / f"s{seed}" / f"R_{obj}"
            rk = decl["learned"]["ranker"]
            lab_p = P["copy"] / "label_block_history.json"
            argv = py() + [str(RANKER), "--survivors", str(surv), "--label-history", str(lab_p),
                           "--label-start", str(T + 1 if mut("ranker_label_shift") else T), "--expect-label-sha256", rec["leak_checks"]["L1_label_block"]["sha256"],
                           "--sidecar-template", str(tpl), "--pg-config", decl["vote"]["config"],
                           "--objective", obj, "--seed", str(seed), "--groups", str(rk["groups"]),
                           "--negatives-per-group", str(rk["negatives_per_group"]),
                           "--n-estimators", str(rk["n_estimators"]), "--max-depth", str(rk["max_depth"]),
                           "--learning-rate", str(rk["learning_rate"]), "--device", rk["device"],
                           "--workers", str(a.step3_workers), "--max-rows", str(rk["max_rows"]),
                           "--out-dir", str(rd)]
            renv = base_env(P["scratch"], a.gpu_id if rk["device"] == "cuda" else "")
            renv["PYTHONPATH"] = str(WT)
            R.step(f"o{i}/step5/s{seed}/R_{obj}", argv, WT, renv, Path(str(rd) + ".log"),
                   Path(str(rd) + ".DONE.json"),
                   lambda rd=rd: {"sidecar": rd / "best_model.meta.json", "record": rd / "ranker_record.json"},
                   gpu=(rk["device"] == "cuda"))
            rr = json.load(open(rd / "ranker_record.json"))
            ok7 = (rr["inputs"]["label_history"]["sha256"] == rec["leak_checks"]["L1_label_block"]["sha256"]
                   and rr["ranking_objective"]["label_start_T"] == T
                   and rr["ranking_objective"]["label_draws_L"] == b_i - T
                   and rr["inputs"]["survivors"]["sha256"] == rec["labels"]["survivors_with_scores_sha256"])
            rec["leak_checks"].setdefault("L7_ranker_inputs", {})[f"s{seed}/{obj}"] = {
                "label_sha256": rr["inputs"]["label_history"]["sha256"], "T": rr["ranking_objective"]["label_start_T"],
                "L": rr["ranking_objective"]["label_draws_L"], "ok": ok7}
            if not ok7 and not mut("nocheck"):
                raise LeakCheck(f"L7 origin {i} s{seed}/{obj}: ranker inputs are not this origin's labels [{T}, {b_i})")
            ck = Path(rr["checkpoint"]["path"])
            fd = P["frozen"] / f"s{seed}" / f"R_{obj}"
            if fd.exists():
                if not a.resume:
                    raise Refused(f"{fd} exists")
                shas = {n: sha256_file(fd / n) for n in ("best_model.meta.json", ck.name)}
            else:
                shas = freeze(rd, ck, fd)
                make_read_only(fd)
            if shas[ck.name] != rr["checkpoint"]["sha256"]:
                raise StepFailed(f"o{i} s{seed}/{obj}: frozen ranker differs from its record")
            rankers.setdefault(seed, {})[obj] = {"dir": str(fd), "sha256": shas,
                                                 "checkpoint_sha256": rr["checkpoint"]["sha256"],
                                                 "training_metrics": rr["training_metrics"],
                                                 "ranking_objective": rr["ranking_objective"]}
    rec["rankers"] = {f"s{s}": v for s, v in rankers.items()}
    if train_only:                  # [s284a U1b] warm-up: frozen and chosen, never voted or graded
        rec["train_only"] = True
        if armed:
            AC["G03_fresh_study"] = {"per_family": AC["G03_fresh_study"],
                                     "ok": all(v["ok"] for v in AC["G03_fresh_study"].values())}
        rec["finished"] = now()
        write_json(P["o"] / "origin_summary.json", rec)
        return rec
    hist = [str(trp), str(P["copy"] / "label_block_history.json")]
    return vote_and_grade(R, a, decl, i, draws, rec, P, P, surv, hist, winners, frozen_all, rankers,
                          s2o, spec, arm, AC if armed else None, cpu_env)


def stale_source_origin(decl, i):
    """[s284a U1b] The origin whose fresh model the older-model arm votes with at origin i: the
    previous origin (lag 1), or the warm-up origin for the first one."""
    o = decl["frame"]["origins"]
    k = o.index(i)
    return WARMUP if k == 0 else o[k - 1]


def stale_source_check(out: Path, decl, i, src):
    """[s284a U1b] G28 (BUILD_BRIEF_ITEM7_LANE1 :86, PLAN_s193c §6 item 6): the older model the
    incumbent votes with at origin i is exactly the fresh arm's frozen model of the previous origin
    (lag 1; the warm-up for the first origin), read from that origin's own record, and every file
    it names still hashes to what was recorded there. src = {"origin", "summary_sha256"} as the
    run recorded them when that origin finished. Returns (check record, the source record or
    None); any problem fails the check closed."""
    problems = []
    want = stale_source_origin(decl, i)
    o = src.get("origin") if isinstance(src, dict) else None
    if o != want:
        problems.append(f"source origin {o!r} is not the previous origin {want!r} (lag 1)")
    S, sp = None, None
    if o == WARMUP or o in decl["frame"]["origins"]:
        PM = origin_paths(out, o, "challenger")
        sp = PM["o"] / "origin_summary.json"
        if not sp.is_file():
            problems.append(f"the older model's record {sp} is missing")
        elif sha256_file(sp) != src.get("summary_sha256"):
            problems.append(f"the older model's record {sp} does not hash to the sha256 recorded when its "
                            f"origin finished")
        else:
            S = json.loads(sp.read_bytes())
    else:
        problems.append(f"source origin {o!r} is not an origin of this run")
    if S is not None:
        fr = decl["frame"]
        sb = fr["warmup"] if o == WARMUP else fr["block_table"][o]
        bi = fr["block_table"][i]["start_index"]
        T_now, _ = label_window(fr, bi)
        if S.get("origin") != o or S.get("arm") != "challenger":
            problems.append(f"record is of origin {S.get('origin')!r} arm {S.get('arm')!r}, not {o!r} challenger")
        if (o == WARMUP) != bool(S.get("train_only")):
            problems.append("warm-up record and train_only disagree")
        if S.get("label_block") != [label_window(fr, sb["start_index"])[0], sb["start_index"]] or \
                not S["label_block"][1] < bi or not S["train"][1] < T_now:
            problems.append(f"model trained on {S.get('train')}/{S.get('label_block')} is not one block older "
                            f"than origin {i} (train [0, {T_now}), b_i {bi})")
        scored = PM["step3"] / "survivors_with_scores.json"
        if not scored.is_file() or sha256_file(scored) != (S.get("labels") or {}).get("survivors_with_scores_sha256"):
            problems.append(f"the older model's scored file {scored} is missing or changed")
        npz = PM["copy"] / "bidirectional_survivors_binary.npz"
        if not npz.is_file() or sha256_file(npz) != decl["inputs"]["npz"]["generation_digest"]:
            problems.append("the older origin's run-copy NPZ is not the generation digest")
        if not S.get("step5"):
            problems.append("the older model's record names no winner")
        for sk, w in (S.get("step5") or {}).items():
            wd = Path(w.get("frozen_dir", ""))
            if wd != PM["winner"] / sk:
                problems.append(f"winner {sk} frozen_dir {wd} is not the older origin's own")
            wj = wd / "WINNER.json"
            if not wj.is_file() or sha256_file(wj) != w.get("winner_json_sha256"):
                problems.append(f"winner {sk} WINNER.json missing or changed")
            for n, h in (w.get("frozen_sha256") or {}).items():
                if not (wd / n).is_file() or sha256_file(wd / n) != h:
                    problems.append(f"winner {sk} {n} missing or changed")
        for sk, fams in (S.get("frozen_families") or {}).items():
            for fam, f in fams.items():
                for n, h in f["sha256"].items():
                    if not (Path(f["dir"]) / n).is_file() or sha256_file(Path(f["dir"]) / n) != h:
                        problems.append(f"frozen {fam} {sk} {n} missing or changed")
    rec = {"source_origin": o, "expected_source_origin": want, "lag_origins": 1,
           "summary": {"path": str(sp) if sp else None, "sha256": src.get("summary_sha256") if isinstance(src, dict) else None},
           "model": {sk: {"family": w.get("model_type"), "checkpoint_sha256": w.get("checkpoint_sha256"),
                          "sidecar_sha256": (w.get("frozen_sha256") or {}).get("best_model.meta.json"),
                          "winner_json_sha256": w.get("winner_json_sha256")}
                     for sk, w in ((S or {}).get("step5") or {}).items()},
           "model_train": (S or {}).get("train"), "model_labels": (S or {}).get("label_block"),
           "problems": problems, "ok": not problems}
    return rec, S


def run_stale_origin(R: Runner, a, decl, i, draws, src, arm="incumbent"):
    """[s284a U1b] The older-model arm at origin i (case R, owner q8 2026-12-01: fresh versus one
    interval old). Nothing is trained here: the arm votes, sealed at b_i with history [0, b_i), with
    the fresh arm's frozen model AND scored file of the previous origin (as the live loop would
    between retrains: it runs only Step 6), then grades block i exactly like the fresh arm. The
    training-side checks it reports (G03, G05, G07 and G29 for Steps 3 and 5) are those of the
    origin that trained the model, read from its hash-checked record (G28)."""
    fr = decl["frame"]
    bt = fr["block_table"][i]
    b_i = bt["start_index"]
    T, _ = label_window(fr, b_i)
    AS = decl["arms"]
    spec = AS["arms"][arm]
    P = origin_paths(R.out, i, arm)
    P["o"].mkdir(parents=True, exist_ok=a.resume)
    P["scratch"].mkdir(exist_ok=True)
    rec = {"label": LABEL, "origin": i, "block": bt, "train": None, "label_block": None,
           "leak_checks": {}, "mutant": mutant(), "arm": arm, "dir": str(P["o"]), "arm_checks": {},
           "older_model_arm": True}
    AC = rec["arm_checks"]
    s2o = spec["step2_by_origin"][str(i)] if spec["step2_apply"] == "on" else None
    # history [0, b_i): this origin's shared train file (the fresh arm, which runs first, wrote
    # it) and this arm's own copy of the label block [T, b_i)
    trp = P["split"] / "train_history.json"
    if not trp.is_file():
        raise StepFailed(f"origin {i} arm {arm}: shared train file {trp} missing (the fresh arm runs first)")
    n_tr = len(json.load(open(trp)))
    labp = P["o"] / "history" / "label_block_history.json"
    if not labp.exists():
        labp.parent.mkdir(exist_ok=True)
        write_json(labp, draws[T:b_i])
    lab = json.load(open(labp))
    rec["train_history"] = {"path": str(trp), "sha256": sha256_file(trp), "draws": T}
    ok_l1 = len(lab) == b_i - T and lab == draws[T:b_i]
    rec["leak_checks"]["L1_label_block"] = {"expected": [T, b_i], "len": len(lab), "ok": ok_l1,
                                            "sha256": sha256_file(labp)}
    if not ok_l1 and not mut("nocheck"):
        raise LeakCheck(f"L1 origin {i} arm {arm}: history label block is not dataset draws [{T}, {b_i})")
    AC["G04_cutoff"] = {"train_file_draws": n_tr, "T": T, "b_i": b_i, "ok": n_tr == T}
    if not AC["G04_cutoff"]["ok"] and not mut("cutoff_unreconciled"):
        raise LeakCheck(f"G04 origin {i} arm {arm}: train file holds {n_tr} draws, not [0, {T})")
    if mut("stale_tamper_source"):          # self-test fault (G28): the older record changes
        with open(origin_paths(R.out, src["origin"], "challenger")["o"] / "origin_summary.json", "a") as f_:
            f_.write("\n")
    g28, S = stale_source_check(R.out, decl, i, src)
    AC["G28_stale_source"] = g28
    if not g28["ok"] and not mut("stale_source_unchecked"):
        raise ArmCheck(f"G28 origin {i} arm {arm}: the older model is refused: {g28['problems']}")
    if S is None:
        raise ArmCheck(f"G28 origin {i} arm {arm}: the older model's record could not be read")
    o = S["origin"]
    PM = origin_paths(R.out, o, "challenger")
    SA = S["arm_checks"]
    rec.update(train=S["train"], label_block=S["label_block"], model_origin=o, labels=S["labels"],
               step5=S["step5"], frozen_families=S["frozen_families"], rankers={})
    AC["G04_cutoff"]["model"] = {"model_train": S["train"], "model_labels": S["label_block"], "b_i": b_i,
                                 "ok": S["label_block"][1] < b_i}
    if not AC["G04_cutoff"]["model"]["ok"]:
        AC["G04_cutoff"]["ok"] = False
        raise LeakCheck(f"G04 origin {i} arm {arm}: the older model's labels reach {S['label_block'][1]} >= b_i")
    own = {k: str(Path(P[k]).resolve()) for k in ("vote", "grade")}
    clash = [k for k, v in own.items() for other in ARM_NAMES if other != arm
             for kk in ARM_OWN_DIRS if v == str(Path(origin_paths(R.out, i, other)[kk]).resolve())]
    AC["G02_isolation"] = {"own_dirs": own, "shared": {"split": str(P["split"])},
                           "model_dirs": {"origin": o, "winner": str(PM["winner"]), "step3": str(PM["step3"])},
                           "problems": clash, "ok": not clash}
    note = f"no training at this origin; read from origin {o}'s record (G28)"
    AC["G03_fresh_study"] = {"per_family": {}, "model_origin": o, "note": note,
                             "ok": bool((SA.get("G03_fresh_study") or {}).get("ok"))}
    AC["G05_step3"] = dict(SA.get("G05_step3") or {}, model_origin=o, note=note)
    g7 = SA.get("G07_step2") or {}
    AC["G07_step2"] = {"step3": g7.get("step3") or {"ok": False}, "step5": dict(g7.get("step5") or {}),
                       "vote": {}, "model_origin": o}
    g29 = SA.get("G29_device") or {}
    AC["G29_device"] = {"declared": AS["device"], "step3": g29.get("step3") or {"ok": False},
                        "step5": dict(g29.get("step5") or {}), "vote": {}, "model_origin": o}
    winners = {int(k[1:]): w for k, w in S["step5"].items()}
    frozen_all = {int(k[1:]): v for k, v in S["frozen_families"].items()}
    surv = PM["step3"] / "survivors_with_scores.json"
    return vote_and_grade(R, a, decl, i, draws, rec, P, PM, surv, [str(trp), str(labp)], winners, frozen_all,
                          {}, s2o, spec, arm, AC, base_env(P["scratch"], ""))


def vote_and_grade(R, a, decl, i, draws, rec, P, PM, surv, hist, winners, frozen_all, rankers, s2o, spec,
                   arm, AC, cpu_env):
    """Sections 5-7 of an origin: votes sealed at b_i, grades of block i, the per-draw hit file.
    P = this arm's own folders (vote, grade). PM = the folders of the origin that trained the voted
    model (P itself, except for the older-model arm, [s284a U1b]); surv = that origin's scored file;
    hist = the history files [0, b_i)."""
    fr = decl["frame"]
    bt = fr["block_table"][i]
    b_i, b_next = bt["start_index"], bt["end_index"]
    armed = AC is not None
    arm_pre = f"{arm}_" if armed else ""

    # ---- 5. votes (sealed at b_i) ----------------------------------------------------
    if mut("grade_before_freeze"):          # self-test: the vote would run with no frozen winner
        for s in winners:
            (PM["winner"] / f"s{s}").chmod(0o755)
            (PM["winner"] / f"s{s}" / "WINNER.json").unlink()
    seal = b_next if mut("seal_after_origin") else b_i
    hist = list(hist)
    if mut("seal_after_origin"):
        extra = P["o"] / "block_i_history.json"
        json.dump(draws[b_i:b_next], open(extra, "w"))
        hist.append(str(extra))
    rec["leak_checks"]["L5_vote_seal"] = {"seal_from": seal, "history": hist,
                                          "history_sha256": [sha256_file(h) for h in hist], "ok": seal == b_i}
    if seal != b_i and not mut("nocheck"):
        raise LeakCheck(f"L5 origin {i}: vote seal {seal} != b_i {b_i}")
    if armed:
        # G06 frozen scope: every input the votes read is still the bytes checked and frozen above
        if mut("swap_scored_file"):            # self-test fault (G06): the scored file changes after freeze
            with open(surv, "a") as f_:
                f_.write("\n")
        AC["G06_scope"] = frozen_scope_check(rec, PM, surv, decl, winners, frozen_all, AC)
        if not AC["G06_scope"]["ok"] and not mut("scope_rehash_skipped"):
            raise LeakCheck(f"G06 origin {i} arm {arm}: frozen scope changed before the vote: "
                            f"{AC['G06_scope']['problems']}")
    P["vote"].mkdir(exist_ok=True)
    plan = []          # (arm_id, role, seed, family, k, models_dir, sidecar_sha, ck_sha)
    for k in fr["pool_sizes"]:
        for s, w in winners.items():
            plan.append((f"{arm_pre}A1s{s}_o{i}_p{k}", "learned", s, w["model_type"], k, w["frozen_dir"],
                         w["frozen_sha256"]["best_model.meta.json"], w["checkpoint_sha256"]))
        plan.append((f"{arm_pre}A0_o{i}_p{k}", "unlearned", None, None, k, None, None, None))
        for s, objs in rankers.items():
            for obj, rinfo in objs.items():
                plan.append((f"{arm_pre}R{obj}s{s}_o{i}_p{k}", "ranker", s, obj, k, rinfo["dir"],
                             rinfo["sha256"]["best_model.meta.json"], rinfo["checkpoint_sha256"]))
    if decl["learned"]["vote_all_families"]:
        ck_k = decl["learned"]["choice_pool_size"]
        for s, fams in frozen_all.items():
            for fam, f in fams.items():
                plan.append((f"{arm_pre}F{fam}s{s}_o{i}_p{ck_k}", "family", s, fam, ck_k, f["dir"],
                             f["sha256"]["best_model.meta.json"], f["checkpoint_sha256"]))
    votes = []
    for arm_id, role, s, fam, k, mdir, ssha, csha in plan:
        vd = P["vote"] / arm_id
        common = ["--survivors", str(surv), "--dataset", decl["inputs"]["dataset"]["path"],
                  "--seal-from", str(seal), "--history", *hist,
                  "--config", decl["vote"]["config"], "--k", str(k), "--pool-size", str(k),
                  "--block-start", str(b_i), "--block-end", str(b_next),
                  "--workers", str(a.vote_workers), "--out-dir", str(vd), "--arm-id", arm_id,
                  "--data-cutoff-index", str(b_i)]
        if decl["rank"]["vote_value_ordering"] != "off" and k == fr["rank_depth"]:
            common += ["--emit-value-ordering", decl["rank"]["vote_value_ordering"]]
        if role in ("learned", "family", "ranker"):
            if role == "learned":
                wj = PM["winner"] / f"s{s}" / "WINNER.json"
                if not wj.is_file() and not mut("nocheck"):
                    raise LeakCheck(f"L4 origin {i}: winner s{s} not frozen before the vote")
            extra = ["--models-dir", mdir, "--expect-sidecar-sha256", ssha, "--expect-checkpoint-sha256", csha]
            gpu = decl["vote"]["allow_gpu"]
            if gpu:
                extra.append("--allow-gpu")
        else:
            extra = ["--ranking", "field_sum", "--ranking-fields", ",".join(decl["unlearned"]["fields"]),
                     "--ranking-npz", str(PM["copy"] / "bidirectional_survivors_binary.npz"),
                     "--tie-break", decl["unlearned"]["tie_break"]]
            gpu = False
        venv = base_env(P["scratch"], a.gpu_id if gpu else "")
        R.step(f"o{i}/vote/{arm_id}", py() + [decl["vote"]["harness"]] + common + extra, P["o"], venv,
               P["vote"] / f"{arm_id}.log", P["vote"] / f"{arm_id}.DONE.json",
               lambda vd=vd: {"pools": vd / "pools.jsonl", "record": vd / "run_record.json"}, gpu=gpu)
        vr = json.load(open(vd / "run_record.json"))
        votes.append({"arm_id": arm_id, "role": role, "split_seed": s, "family": fam, "pool_size": k,
                      "dir": str(vd), "config_id": vr["config_id"],
                      "pools_sha256": sha256_file(vd / "pools.jsonl"),
                      "model_type": (vr.get("ranking_info") or {}).get("model_type")})
        if armed:
            vdev = device_readback_vote("cuda" if gpu else "cpu", vr)
            AC["G29_device"]["vote"][arm_id] = vdev
            if not vdev["ok"]:
                raise ArmCheck(f"G29 origin {i} arm {arm} vote {arm_id}: not run on its declared device: {vdev}")
            dp_ = vr.get("declared_parameters") or {}
            hn = sum(len(json.load(open(h))) for h in hist)
            cv = {"seal_from": dp_.get("seal_from"), "data_cutoff_index": dp_.get("data_cutoff_index"),
                  "history_draws": hn, "b_i": b_i,
                  "ok": dp_.get("seal_from") == b_i and dp_.get("data_cutoff_index") == b_i and hn == b_i}
            AC["G04_cutoff"].setdefault("vote", {})[arm_id] = cv
            if not cv["ok"]:
                AC["G04_cutoff"]["ok"] = False
                if not mut("cutoff_unreconciled"):
                    raise LeakCheck(f"G04 origin {i} arm {arm} vote {arm_id}: seal/cutoff/history {cv} != b_i {b_i}")
            if role == "learned":
                AC["G07_step2"]["vote"][arm_id] = step2_readback_vote(s2o, vr, mdir, ssha)
                if not AC["G07_step2"]["vote"][arm_id]["ok"] and not mut("step2_readback_off"):
                    raise ArmCheck(f"G07 origin {i} arm {arm} vote {arm_id}: the consumer's model is not the "
                                   f"declared Step 2 setting: {AC['G07_step2']['vote'][arm_id]['problems']}")
    rec["votes"] = votes
    if armed:
        g7 = AC["G07_step2"]
        g7["ok"] = (g7["step3"]["ok"] and all(v["ok"] for v in g7["step5"].values())
                    and all(v["ok"] for v in g7["vote"].values()))
        g7["step2_apply"] = spec["step2_apply"]
        g7["declared"] = s2o
        g29 = AC["G29_device"]
        g29["ok"] = (g29["step3"]["ok"] and all(v["ok"] for v in g29["step5"].values())
                     and all(v["ok"] for v in g29["vote"].values()))
        if not rec.get("older_model_arm"):   # [s284a U1b] the older-model arm set its own (G28)
            AC["G03_fresh_study"] = {"per_family": AC["G03_fresh_study"],
                                     "ok": all(v["ok"] for v in AC["G03_fresh_study"].values())}

    # ---- 6. grades (DEVELOPMENT, block i only) ---------------------------------------
    P["grade"].mkdir(exist_ok=True)
    prev_bt = fr["block_table"][i - 1] if i > 0 else None
    gb_start, gb_end = ((prev_bt["start_index"], prev_bt["end_index"]) if mut("grade_previous_block") and prev_bt
                        else (b_i, b_next))
    unseen = b_i
    rec["leak_checks"]["L6_grade_block"] = {"grade_block": [gb_start, gb_end], "upstream_unseen": unseen,
                                            "ok": [gb_start, gb_end] == [b_i, b_next]}
    if [gb_start, gb_end] != [b_i, b_next] and not mut("nocheck"):
        raise LeakCheck(f"L6 origin {i}: grade block {[gb_start, gb_end]} != block i {[b_i, b_next]}")
    for s in winners:
        wj = PM["winner"] / f"s{s}" / "WINNER.json"
        if not wj.is_file() or sha256_file(wj) != winners[s]["winner_json_sha256"]:
            raise LeakCheck(f"L4 origin {i}: WINNER.json s{s} missing or changed before grading")
    abst = P["grade"] / "abstention.json"
    write_json(abst, {"schema": "tfm.e2e.abstention.v1", "allow_abstention": False,
                      "allowed_reasons": None, "empty_pool": "error"})
    grades = []
    for sess in fr["grade_sessions"]:
        ss = fr["dataset_sessions"] if sess == "pooled" else [sess]
        gbp = P["grade"] / f"grade_block_{sess}.json"
        write_json(gbp, {"schema": "tfm.e2e.grade_block.v1",
                         "name": f"{LABEL} walk-forward origin {i} block [{gb_start},{gb_end}) {sess}",
                         "start_index": gb_start, "end_index": gb_end, "sessions": ss,
                         "frequency_control_block": {"start_index": 0, "end_index": b_i, "sessions": ss},
                         "mode": "development"})
        for v in votes:
            gid = f"{v['arm_id']}_{sess}"
            armp = P["grade"] / f"arms_{gid}.json"
            write_json(armp, {"schema": "tfm.e2e.arms.v1", "arms": [{
                "arm_id": v["arm_id"], "config_id": v["config_id"], "upstream_unseen_from_index": unseen,
                "min_k": 1, "max_k": v["pool_size"], "previously_inspected_blocks": fr["previously_inspected"],
                "description": f"{LABEL} {v['role']} arm, origin {i}, pool {v['pool_size']}"}],
                "family_alpha": 0.05, "correction": "bonferroni"})
            gd = P["grade"] / gid
            mode = "counted" if mut("counted_mode") else "development"
            argv = py() + [decl["grader"]["path"], "--pools", str(Path(v["dir"]) / "pools.jsonl"),
                           "--pools-sha256", v["pools_sha256"],
                           "--dataset", decl["inputs"]["dataset"]["path"],
                           "--dataset-sha256", decl["inputs"]["dataset"]["sha256"],
                           "--grade-block", str(gbp), "--arms", str(armp), "--abstention", str(abst),
                           "--out-dir", str(gd), "--run-label", f"{LABEL} walk-forward o{i} {gid}",
                           "--out-of-block-records", ("error" if sess == "pooled" and
                                                      set(ss) >= set(fr["dataset_sessions"]) else
                                                      "exclude_and_count"),
                           "--control-reps", str(a.control_reps), "--workers", str(a.grader_workers),
                           "--no-provenance", "--mode", mode, "--per-draw-detail", "on",
                           "--rank-summary", "on", "--rank-test-reps", str(a.rank_test_reps)]
            R.step(f"o{i}/grade/{gid}", argv, P["o"], cpu_env, P["grade"] / f"{gid}.log",
                   P["grade"] / f"{gid}.DONE.json",
                   lambda gd=gd: {"summary": gd / "summary.json", "per_draw": gd / "per_draw.jsonl",
                                  "detail": gd / "per_draw_detail.jsonl", "marker": gd / "DEVELOPMENT"})
            sm = json.load(open(gd / "summary.json"))
            if str(sm.get("mode", "")).upper() != "DEVELOPMENT" or not (gd / "DEVELOPMENT").is_file():
                raise LeakCheck(f"o{i} {gid}: grader output is not stamped DEVELOPMENT")
            if not sm.get("controls_ok"):
                raise StepFailed(f"o{i} {gid}: grader controls failed; results not read")
            r0 = sm["results"][0]
            st = r0["stats"]
            # rank (RANK_RULE), from the pool as written and the grader's drawn number
            pools = {json.loads(l)["target"]["combined_index"]: json.loads(l)["pool"]
                     for l in open(Path(v["dir"]) / "pools.jsonl")}
            rrows, mism = [], 0
            ordered = decl["rank"]["vote_value_ordering"] != "off" and v["pool_size"] == fr["rank_depth"]
            for line in open(gd / "per_draw_detail.jsonl"):
                row = json.loads(line)
                if row.get("status") != "graded":
                    continue
                rk, cens, d, var = rank_of(pools[row["combined_index"]], row["drawn"])
                if mut("rank_off_by_one"):
                    rk += 1
                if not ordered and row.get("rank") is not None and abs(float(row["rank"]) - rk) > 1e-9:
                    mism += 1
                rrows.append({"combined_index": row["combined_index"], "rank": rk, "rank_censored": cens,
                              "rank_distinct_d": d, "rank_null_var": var, "rank_grader": row.get("rank")})
            if mism:
                raise StepFailed(f"o{i} {gid}: driver and grader ranks differ on {mism} draws (ordering off)")
            grades.append({"arm_id": v["arm_id"], "role": v["role"], "split_seed": v["split_seed"],
                           "family": v["family"], "pool_size": v["pool_size"], "session": sess,
                           "n_graded": st["n_graded"], "hits": st["hits"],
                           "expected_hits": st["expected_hits"], "null_sd": st["null_sd"],
                           "sum_k": st["sum_k"], "p_one_sided": st["p_one_sided"],
                           "lift_point": st["lift_point"], "lift_ci": r0.get("lift_ci_descriptive"),
                           "development_above_background": r0.get("development_above_background"),
                           "n_abstained": r0.get("n_abstained"), "n_pending": r0.get("n_pending"),
                           "previously_inspected_overlaps": r0.get("previously_inspected_overlaps"),
                           "rank": rank_summary(rrows) if v["pool_size"] == fr["rank_depth"] or
                           v["role"] == "family" else None,
                           "_rank_rows": rrows,
                           "rank_grader": r0.get("rank_summary"),
                           "rank_check": ("full ordering: grader rank is full-depth, driver rank is censored"
                                          if ordered else "driver == grader on every graded draw"),
                           "summary_sha256": sha256_file(gd / "summary.json"),
                           "detail_sha256": sha256_file(gd / "per_draw_detail.jsonl"),
                           "headline": r0.get("headline"), "dir": str(gd)})

    # ---- 7. per-draw hit file --------------------------------------------------------
    pdh = P["o"] / "per_draw_hits.jsonl"
    with open(str(pdh) + ".partial", "w") as f:
        for g in grades:
            rk = {r["combined_index"]: r for r in g["_rank_rows"]}
            for line in open(Path(g["dir"]) / "per_draw_detail.jsonl"):
                row = json.loads(line)
                if row.get("status") == "excluded_out_of_block":
                    continue
                rr = rk.get(row.get("combined_index"), {})
                row.update(label=LABEL, origin=i, role=g["role"], split_seed=g["split_seed"],
                           family=g["family"], pool_size_declared=g["pool_size"], session_view=g["session"],
                           rank_driver=rr.get("rank"), rank_censored=rr.get("rank_censored"),
                           rank_distinct_d=rr.get("rank_distinct_d"))
                f.write(canon(row) + "\n")
    os.replace(str(pdh) + ".partial", pdh)
    for g in grades:
        g.pop("_rank_rows")
    rec["grades"] = grades
    rec["per_draw_hits"] = {"path": str(pdh), "sha256": sha256_file(pdh)}
    rec["finished"] = now()
    write_json(P["o"] / "origin_summary.json", rec)
    return rec


def choose(R, a, decl, P, i, seed, fam_res, frozen, prev_rec, b_i):
    """Model choice (L4). cv: the declared winner rule on Step 5 check reports. prev_block_*:
    the previous graded origin's per-family grades, whose block ends at or before b_i."""
    elig = {f: r for f, r in fam_res.items() if r.get("eligible") and f in frozen}
    if not elig:
        raise StepFailed(f"o{i} s{seed}: no eligible family ({ {f: r.get('reason') or r.get('problems') for f, r in fam_res.items()} })")
    perms = {r["first_permutation_sha256"] for r in elig.values()}
    if len(perms) != 1:
        raise StepFailed(f"o{i} s{seed}: families saw different splits {perms} (same-folds rule)")
    mc = decl["learned"]["model_choice"]
    rule, evidence, metric = "cv", [], {}
    if mc != "cv" and prev_rec is not None:
        ck, cs = decl["learned"]["choice_pool_size"], decl["learned"]["choice_session"]
        for g in prev_rec["grades"]:
            if g["role"] == "family" and g["split_seed"] == seed and g["pool_size"] == ck and g["session"] == cs:
                if g["family"] in elig:
                    metric[g["family"]] = (g["hits"] if mc == "prev_block_hits" else -g["rank"]["mean_rank"])
                    evidence.append([prev_rec["block"]["start_index"], prev_rec["block"]["end_index"],
                                     g["summary_sha256"]])
        if mut("choice_uses_current_block"):
            evidence.append([b_i, b_i + 1, "mutant"])
        if metric:
            rule = mc
    if rule == "cv":
        best = max(r["cv_score"] for r in elig.values())
        ties = [f for f in FAMILY_TIE_ORDER if f in elig and elig[f]["cv_score"] == best]
    else:
        best = max(metric.values())
        cand = [f for f in metric if metric[f] == best]
        top_cv = max(elig[f]["cv_score"] for f in cand)
        ties = [f for f in FAMILY_TIE_ORDER if f in cand and elig[f]["cv_score"] == top_cv]
    fam = ties[0]
    w = elig[fam]
    wd = P["winner"] / f"s{seed}"
    if (wd / "WINNER.json").exists():
        if not a.resume:
            raise Refused(f"{wd} exists")
        prev = json.load(open(wd / "WINNER.json"))
        if prev["model_type"] != fam or prev["checkpoint_sha256"] != w["checkpoint_sha256"]:
            raise Refused(f"resume: frozen winner {wd} differs from the rule's choice now")
        prev["winner_json_sha256"] = sha256_file(wd / "WINNER.json")
        return prev
    wd.mkdir(parents=True)
    fz = Path(frozen[fam]["dir"])
    for n in frozen[fam]["sha256"]:
        shutil.copyfile(fz / n, wd / n)
    shas = {n: sha256_file(wd / n) for n in frozen[fam]["sha256"]}
    if shas != frozen[fam]["sha256"]:
        raise StepFailed(f"o{i} s{seed}: winner copy differs from the frozen family")
    out = {"label": LABEL, "origin": i, "split_seed": seed, "model_type": fam,
           "cv_score": w["cv_score"], "rule_declared": mc, "rule_used": rule,
           "rule_text": WINNER_RULE if rule == "cv" else decl["learned"]["choice_rule"][rule],
           "choice_metric": metric or None, "evidence_blocks": evidence,
           "cv_ranking": sorted(([f, r["cv_score"]] for f, r in elig.items()), key=lambda x: -x[1]),
           "ranking": sorted(([f, r["cv_score"]] for f, r in elig.items()), key=lambda x: -x[1]),
           "ties_at_best": ties, "ineligible": {f: r for f, r in fam_res.items() if not r.get("eligible")},
           "first_permutation_sha256": next(iter(perms)), "frozen_dir": str(wd), "frozen_sha256": shas,
           "checkpoint_path_in_sidecar": w["checkpoint_path"], "checkpoint_sha256": w["checkpoint_sha256"],
           "frozen_at": now(),
           "inputs_used": ("Step 5 check reports (cv_score) only" if rule == "cv" else
                           "previous origin's per-family DEVELOPMENT grades (blocks listed) + cv for ties")}
    write_json(wd / "WINNER.json", out)
    make_read_only(wd)
    out["winner_json_sha256"] = sha256_file(wd / "WINNER.json")
    R.say(f"o{i} s{seed}: winner {fam} by {rule} (cv {w['cv_score']:.6g}; metric {metric or '-'}) frozen in {wd}")
    return out


# --------------------------------------------------------------------------- table ------
def write_table(out: Path, decl, recs):
    rows = []
    for r in recs:
        for g in r["grades"]:
            rows.append({"origin": r["origin"], "block": [r["block"]["start_index"], r["block"]["end_index"]],
                         "dates": [r["block"]["first_date"], r["block"]["last_date"]],
                         "train_draws": r["train"][1], "label_block": r["label_block"],
                         **{k: g[k] for k in ("arm_id", "role", "split_seed", "family", "pool_size", "session",
                                              "n_graded", "hits", "expected_hits", "null_sd",
                                              "p_one_sided", "lift_point", "rank", "rank_grader")},
                         "winner_rule": ((r["step5"].get(f"s{g['split_seed']}") or {}).get("rule_used")
                                         if g["role"] == "learned" else None)})
    if mut("table_drop_origin") and rows:
        rows = [x for x in rows if x["origin"] != rows[-1]["origin"]]
    want = {(r["origin"], g["arm_id"], g["session"]) for r in recs for g in r["grades"]}
    have = {(x["origin"], x["arm_id"], x["session"]) for x in rows}
    if want != have:
        raise StepFailed(f"table incomplete: missing {sorted(want - have)}")
    tab = {"label": LABEL, "label_text": LABEL_TEXT, "kind": "e2e_walk_forward_table",
           "run_record_sha256": sha256_file(out / "run_record.json"), "rows": rows, "rank_rule": RANK_RULE,
           "note": ("Rows are not independent: the same survivors vote in every origin, pools are "
                    "nested across pool sizes, arms share draws, and 'pooled' contains the session rows. "
                    "No combined p-value is given. Background: each draw uniform on 0-999, independent "
                    "(assumed).")}
    write_json(out / "table.json", tab)
    L = [f"# Walk-forward table — {LABEL}", "", LABEL_TEXT + ".", "",
         f"Run record sha256 `{tab['run_record_sha256']}`. {tab['note']}", "",
         "## Hits against k/1000", "",
         "| origin | block | dates | train | session | pool | arm | family | graded | hits | expected | null sd | p (one-sided, unadj.) | lift |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = {s: n for n, s in enumerate(decl["frame"]["grade_sessions"])}
    for x in sorted(rows, key=lambda x: (order.get(x["session"], 9), x["pool_size"], x["origin"],
                                         ["learned", "unlearned", "family", "ranker"].index(x["role"]), x["arm_id"])):
        L.append(f"| {x['origin']} | [{x['block'][0]},{x['block'][1]}) | {x['dates'][0]}..{x['dates'][1]} | "
                 f"{x['train_draws']} | {x['session']} | {x['pool_size']} | {x['arm_id']} | {x['family'] or '-'} | "
                 f"{x['n_graded']} | {x['hits']} | {x['expected_hits']:.2f} | {x['null_sd']:.2f} | "
                 f"{x['p_one_sided']:.4g} | {x['lift_point'] if x['lift_point'] is None else round(x['lift_point'], 3)} |")
    L += ["", f"## Rank of the drawn number (depth {decl['frame']['rank_depth']}; lower is better; uniform expectation 500.5)",
          "", RANK_RULE, "",
          "Grader columns: R24 rank summary (mid-ranks, exact null, Monte Carlo p toward small ranks); "
          "driver columns: RANK_RULE (equal to the grader's when the full ordering is off).", "",
          "| origin | session | arm | family | n | mean rank (grader) | expected | p lower (MC) | mean rank (driver, censored) | censored draws |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for x in sorted(rows, key=lambda x: (order.get(x["session"], 9), x["origin"], x["arm_id"])):
        if x["rank"]:
            q, gq = x["rank"], x.get("rank_grader") or {}
            fmt = lambda v, d=1: "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))
            L.append(f"| {x['origin']} | {x['session']} | {x['arm_id']} | {x['family'] or '-'} | {q['n']} | "
                     f"{fmt(gq.get('mean_rank'))} | {fmt(gq.get('expected_mean_rank'))} | "
                     f"{fmt(gq.get('p_lower_monte_carlo'), 4)} | {q['mean_rank']:.1f} | {q['censored']} |")
    L += ["", "## Sums over origins (plain arithmetic; rows are not independent)", "",
          "| session | pool | arm role | graded | hits | expected |", "|---|---|---|---|---|---|"]
    agg = {}
    for x in rows:
        key = (x["session"], x["pool_size"], x["role"] + (f" {x['family']}" if x["role"] == "family" else "")
               + (f" s{x['split_seed']}" if x["split_seed"] is not None else ""))
        a = agg.setdefault(key, [0, 0, 0.0])
        a[0] += x["n_graded"]
        a[1] += x["hits"]
        a[2] += x["expected_hits"]
    for key in sorted(agg, key=lambda k: (order.get(k[0], 9), k[1], k[2])):
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | {agg[key][0]} | {agg[key][1]} | {agg[key][2]:.2f} |")
    (out / "TABLE.md").write_text("\n".join(L) + "\n")
    return tab


# --------------------------------------------------------------------------- plan text --
def write_plan(out: Path, decl):
    fr = decl["frame"]
    L = [f"# Walk-forward plan — {LABEL}", "", LABEL_TEXT + ".", "",
         f"Range [{fr['range'][0]}, {fr['range'][1]}); earliest workable origin {fr['earliest_workable_origin']}; "
         f"sieve window ends at {fr['sieve_window_end_index']}; label window {fr['label_window']} "
         f"(L = {fr['label_draws']}); {fr['blocks']} blocks; origins {fr['origins']}.", "",
         "| block | grade [start, end) | dates | rows | sessions | train [0, T) | labels [T, b) | previously inspected |",
         "|---|---|---|---|---|---|---|---|"]
    for b in fr["block_table"]:
        L.append(f"| {b['block']} | [{b['start_index']}, {b['end_index']}) | {b['first_date']}..{b['last_date']} | "
                 f"{b['rows']} | {b['sessions']} | {b['train'][1]} | [{b['labels'][0]}, {b['labels'][1]}) | "
                 f"{b['overlaps_previously_inspected'] or '-'} |")
    w = fr.get("warmup")
    if w:                            # [s284a U1b] only with --retrain-arms on
        L += ["", f"Warm-up origin (trained, never voted or graded; the older model of the first block): "
                  f"[{w['start_index']}, {w['end_index']}), train [0, {w['train'][1]}), labels "
                  f"[{w['labels'][0]}, {w['labels'][1]}). Older-model arm (incumbent): votes at origin i with the "
                  f"challenger's frozen model and scored file of the previous origin (lag 1)."]
    L += ["", "Per origin: split files -> run copy -> Step 3 -> Step 5 per seed x family (shim) -> check -> "
          "freeze every family -> choose (rule) -> votes sealed at b_i (pool sizes x arms; family arms at the "
          "choice pool size when voted) -> grader (development) per vote x session view."]
    (out / "PLAN.md").write_text("\n".join(L) + "\n")


# --------------------------------------------------------------------------- main -------
def main(argv=None) -> int:
    av = sys.argv[1:] if argv is None else list(argv)
    if av[:1] == ["--verify-arms-result"]:
        # for the gate: re-check an arms_result.json (no driver run, nothing written)
        if len(av) != 2:
            print("usage: e2e_walk_forward.py --verify-arms-result PATH", file=sys.stderr)
            return 2
        try:
            print(json.dumps(verify_arms_result(av[1]), indent=1, sort_keys=True), flush=True)
            return 0
        except ArmsResultError as e:
            print(f"[{LABEL}] ARMS RESULT REFUSED: {e}", file=sys.stderr, flush=True)
            return 7
    try:
        check_argv_settings(av)                  # [s296a F2] no abbreviation, no setting twice
    except Refused as e:
        print(f"[{LABEL}] REFUSED: {e}", file=sys.stderr, flush=True)
        return 2
    a = parse_args(argv)
    try:
        out = Path(os.path.abspath(Path(a.out_dir).expanduser()))
        if not is_under(out.parent if not out.exists() else out, WT / "data"):
            raise Refused(f"--out-dir {out} must lie under {WT / 'data'}")
        if any(is_under(out.parent if not out.exists() else out, f) for f in FORBIDDEN):
            raise Refused(f"--out-dir {out} lies under a forbidden root")
        if out.exists() and not a.resume:
            raise Refused(f"--out-dir {out} exists (use --resume to continue a run)")
        if a.check_only and (a.plan_only or a.resume):
            raise Refused("--check-only cannot be combined with --plan-only or --resume")
        decl, idx, draws = build_declaration(a)
        if a.check_only:
            print(f"[{LABEL}] PREFLIGHT OK: {out} would be written; pipeline switches "
                  f"{ {k: v['applied'] for k, v in decl['pipeline_switches'].items()} }; nothing written",
                  flush=True)
            return 0
        if a.plan_only:
            del draws
        if out.exists():
            prev = json.load(open(out / "run_record.json"))
            strip = lambda d: {k: v for k, v in d.items() if k not in ("written",)}
            if canon(strip(prev)) != canon(strip(decl)):
                raise Refused("resume: the declaration differs from the existing run_record.json")
        else:
            out.mkdir(parents=False)
            decl["written"] = now()
            write_json(out / "run_record.json", decl)
            write_plan(out, decl)
    except Refused as e:
        print(f"[{LABEL}] REFUSED: {e}", file=sys.stderr, flush=True)
        return 2
    rsha = sha256_file(out / "run_record.json")
    if a.plan_only:
        print(f"[{LABEL}] plan written: {out / 'run_record.json'} (sha256 {rsha}), {out / 'PLAN.md'}")
        return 0
    R = Runner(a, out, rsha)
    R.say(f"run record {rsha}; origins {decl['frame']['origins']}; mutant {mutant()}")
    recs = []
    pins = [(decl["vote"]["harness"], decl["vote"]["harness_sha256"]),
            (decl["grader"]["path"], decl["grader"]["sha256"])]
    armed = "arms" in decl
    if armed:
        arm_names = list(ARM_NAMES)
    elif mut("default_arms_injected"):         # self-test mutant (G01): arms layout with no arms file
        arm_names = ["incumbent"]
    else:
        arm_names = [None]                     # today's driver
    prev = {n: None for n in arm_names}
    pairs, decl_checks = [], []
    # [s284a U1b] fresh_vs_stale: the fresh arm (challenger) runs first at each origin; the
    # older-model arm (incumbent) then votes with the fresh model of the PREVIOUS origin
    retrain = armed and decl["arms"]["retrain_arms"]["effective"] != "off"
    if retrain:
        arm_names = ["challenger", "incumbent"]
    stale_src = None
    try:
        if retrain:
            check_declaration(decl, "before the warm-up origin")
            decl_checks.append({"when": "before the warm-up origin", "at": now(), "ok": True})
            w = run_origin(R, a, decl, WARMUP, idx, draws, None, arm="challenger", train_only=True)
            stale_src = warm_src = {"origin": WARMUP,
                                    "summary_sha256": sha256_file(Path(w["dir"]) / "origin_summary.json")}
            decl["arms"]["retrain_arms"]["warmup_summary"] = {
                "path": str(Path(w["dir"]) / "origin_summary.json"), "sha256": stale_src["summary_sha256"]}
        for i in decl["frame"]["origins"]:
            for p, s in pins:
                if sha256_file(p) != s:
                    raise Refused(f"pinned file changed during the run: {p}")
            by_arm = {}
            for n in arm_names:
                if armed:
                    check_declaration(decl, f"before origin {i} arm {n}")
                    decl_checks.append({"when": f"before origin {i} arm {n}", "at": now(), "ok": True})
                if retrain and n == "incumbent":
                    src = stale_src
                    if mut("stale_uses_fresh"):          # self-test fault (G28): this origin's model
                        src = {"origin": i, "summary_sha256": sha256_file(
                            Path(by_arm["challenger"]["dir"]) / "origin_summary.json")}
                    if mut("stale_lag_two") and i != decl["frame"]["origins"][0]:   # fault (G28): an
                        src = warm_src                  # older model, but not the previous origin's
                    r = run_stale_origin(R, a, decl, i, draws, src, arm=n)
                else:
                    r = run_origin(R, a, decl, i, idx, draws, prev[n], arm=n)
                recs.append(r)
                prev[n] = by_arm[n] = r
                if armed and mut("edit_declaration") and i == decl["frame"]["origins"][0] and n == ARM_NAMES[0]:
                    with open(decl["arms"]["declaration"]["path"], "a") as f_:   # self-test fault (G09)
                        f_.write(" ")
                if retrain and n == "challenger":
                    nxt = {"origin": i, "summary_sha256": sha256_file(Path(r["dir"]) / "origin_summary.json")}
            if retrain:
                stale_src = nxt
            if armed:
                pc = check_origin_pair(decl, i, by_arm)
                pairs.append(pc)
                if not pc["ok"]:
                    raise ArmCheck(f"origin {i}: {pc['problems']}")
        for p, s in pins:
            if sha256_file(p) != s:
                raise Refused(f"pinned file changed during the run: {p}")
        tab = write_table(out, decl, recs)
        if armed:
            check_declaration(decl, "at the end of the run")
            decl_checks.append({"when": "end of run", "at": now(), "ok": True})
            res = write_arms_result(out, decl, recs, pairs, decl_checks)
            try:
                v = verify_arms_result(out / "arms_result.json")
            except ArmsResultError as e:
                raise StepFailed(f"the arms result just written does not verify: {e}")
            R.say(f"arms result {out / 'arms_result.json'} (sha256 {res['result_sha256']}): "
                  f"{v['partitions']} partitions, {v['targets']} targets per arm, k {v['primary_k']}")
            if decl["arms"].get("gate"):
                write_gate_result(out, decl, res, recs)
                R.say(f"gate result {out / GATE_RESULT_NAME} written (§2.2 view of the arms result)")
    except Refused as e:
        R.say(f"REFUSED: {e}")
        return 2
    except StepFailed as e:
        R.say(f"STEP FAILED (stopped, no retry): {e}")
        return 3
    except LeakCheck as e:
        R.say(f"LEAK CHECK FAILED: {e}")
        return 4
    except SwitchCheck as e:
        R.say(f"SWITCH CHECK FAILED: {e}")
        return 6
    except ArmCheck as e:
        R.say(f"ARM CHECK FAILED: {e}")
        return 7
    except GuardStop as e:
        R.say(f"GUARD STOP: {e}")
        return 5
    if armed:
        R.say(f"done: {len(decl['frame']['origins'])} origins x {len(arm_names)} arms, {len(tab['rows'])} table rows; "
              f"{out / 'TABLE.md'}")
    else:
        R.say(f"done: {len(recs)} origins, {len(tab['rows'])} table rows; {out / 'TABLE.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
