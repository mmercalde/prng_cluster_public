#!/usr/bin/env python3
"""
tests/test_item4_step2_reach.py -- item 4 (2026-11-28): Step 2's tuned scorer settings reach
Step 3, and Step 5 records them. Plan: docs/drafts/item4_v1/PLAN_ITEM4_STEP2_REACH_20261128.md
section 5 (the nine checks). Owner scope: logs/e2e_session/OWNER_RULING_item4_scope_20261128.txt.

Run from the worktree root, with the torch venv (CPU only):
    CUDA_VISIBLE_DEVICES="" python3 -B -u tests/test_item4_step2_reach.py
Options: --out DIR (default logs/test_item4_step2_reach/run, removed and recreated; must be
under <worktree>/logs/), --baseline-rev REV (default $STEP2_TEST_BASE, else 435a46b, main before item 4;
refused if it already holds item 4; also passed to the c2 suite as STEP2_TEST_BASE),
--skip-c1c2, --keep (keep the scratch trees).

WHAT IT RUNS. Real code, real CLIs, synthetic data only (no draw file is read):
  * generate_step3_scoring_jobs.py and run_step3_full_scoring.sh --dry-run, in scratch run
    trees (symlinks to the code + fixture files), never in the worktree's own cwd;
  * full_scoring_worker.main() on the generated chunks, in a child process of THIS file
    (mode --_runner) that blanks CUDA_VISIBLE_DEVICES, makes setup_gpu_environment a no-op
    (it would otherwise set CUDA_VISIBLE_DEVICES=<gpu id>, full_scoring_worker.py:97-105) and
    refuses to go on if torch sees a GPU;
  * meta_prediction_optimizer_anti_overfit.py, single model lightgbm on CPU
    (S88_FORCE_LGBM_CPU=1), 1 trial, 2 folds;
  * the coordinator's job-file heredoc (scripts_coordinator.py:964-1000) and
    distributed_worker.py's argv rule (:343), on localhost, no ssh.
The baseline is the same files at --baseline-rev, unpacked with git archive (not HEAD), so the
"off is today" gates compare new code with old code, not with itself. [s81b, 2026-12-03] The
G1.gen_off_identical / G1.shell_off_identical comparisons set aside the s81b off chunk binding
(checked): off jobs now carry --chunk-sha256 = their chunk bytes. Everything else about off
must still equal the baseline; the s81b behaviours themselves are tested in
tests/test_s81b_stale_chunk_off.py.

THE NINE PLAN CHECKS -> GATES
  1 off is today        G1.gen_off_identical, G1.shell_off_identical, G1.worker_off_identical,
                        G1.step5_off_identical, G1.step5_off_log_identical (fix B1),
                        G1.worker_off_identical_fallback
  2 settings arrive     G2.gen_on_delivers, G2.shell_on_delivers, G2.worker_on_uses_settings,
                        G2.rows_stamped (+ _fallback: the forced sequential path, chunk 0)
  3 label unchanged     G3.label_unchanged, G3.label_unchanged_fallback
  4 transport           G4.transport_bytes, G4.transport_worker_parses
  5 refusals            G5.gen_refuses <case> (8 cases + bad mode), G5.worker_refuses <case>
                        (5 cases), G5.step5_refuses <case> (5 cases),
                        G5.step5_off_refuses <case> (4 cases; fix B1, 2026-11-28: Step 5
                        refuses two configs or a stamped/unstamped mix in both modes, and
                        any stamped row under off)
  6 Step 5 records      G6.step5_records
  7 Step 6 refuses      G7.step6_schema_check_fail_refuses_renamed
  8 mutants             one MUTANT row per gate family; each must turn its gate red
  9 C1/C2 suites        G9.c1_suite, G9.c2_suite (tests/test_step2_launcher_c1.py,
                        tests/test_step2_worker_c2.py, ported from 930fa8b)
  plus P0.baseline_is_pre_item4 and Z.worktree_unchanged.
  [fix 2, 2026-11-29; Beta X-ITEM4-STEP2 R1 finding 2] the Step 3 shell's ramdisk preload runs
  before --dry-run is parsed and wrote the host-wide /dev/shm/prng/step3. Every shell case now
  runs the tree's own preload with RAMDISK_BASE pointed at <run>/_ramdisk/prng (redirect_preload;
  refuses any base under /dev/shm). Gates G0.preload_redirected (positive control),
  G0.shm_unchanged_after_first_shells, Z.shm_unchanged (names/sizes/mtimes of /dev/shm/prng,
  whole suite); mutants RM_preload_hostwide (old behaviour, against a stand-in dir) and
  RM_shm_mtime_only.

INTERFACE UNDER TEST (plan section 4; names as in the item-4 code draft, agent s12a):
  --step2-apply off|on            generator, Step 3 shell, Step 5 (default off)
  optimal_scorer_config.pin.json  beside the flat config; schema step2_pin/1; digest =
                                  sha256(canonical JSON of the pin without "digest")
  --scorer-config-json '<json>'   one per Step 3 job: the 7 scorer keys + config_sha256
  metadata.step2                  {"config_sha256": ..., "applied": true} on each Step 3 row
  --step2-config PATH             Step 5: the config whose pin it checks
  data_context["step2"]           Step 5 sidecar: config_sha256, pin_digest, params (11)
The pin is built HERE, independently, from the documented format (make_pin), not with the
code's own writer, so a writer bug cannot hide a reader bug. If the format changes, change
make_pin and the INTERFACE constants only.

MUTANTS. Two kinds:
  CM_*  one text change to one source file in a scratch copy of the tree (old text must be
        found exactly as written; if it is not, the row reads PENDING and counts as FAIL)
  RM_*  a monkeypatch applied inside the runner child (counted: it must have run)
Each mutant re-runs only the stages its gate needs and must make that gate FAIL.

Writes only under --out (in logs/, git-ignored). Leaves no file in the worktree (gate Z).
No .py file is written under data/.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import io
import time
from types import SimpleNamespace
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TFM_RIG_PROFILE"] = "config"   # [s42a] opt-out: config addresses (75dc413), so the base-identity gates compare like with like
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures"
FX_CONFIG = FIXTURES / "item4_step2_config_nondefault.json.txt"
# [testbase 2026-11-29] Fixed default: 435a46b, main just before item 4 (4135951). STEP2_TEST_BASE
# overrides it (and --baseline-rev overrides both). The same baseline is handed to the c2 suite
# (G9.c2_suite) as STEP2_TEST_BASE, so both suites compare against the same old code.
DEFAULT_BASELINE_REV = "435a46b"
BASELINE_REV = os.environ.get("STEP2_TEST_BASE") or DEFAULT_BASELINE_REV

# ---------------------------------------------------------------- interface constants
APPLY_FLAG = "--step2-apply"
JOB_ARG = "--scorer-config-json"
STEP5_CONFIG_FLAG = "--step2-config"
PIN_SCHEMA = "step2_pin/1"
ROW_KEY = "step2"
SCORER_KEYS = ("residue_mod_1", "residue_mod_2", "residue_mod_3", "max_offset",
               "temporal_window_size", "temporal_num_windows", "min_confidence_threshold")
DEFAULT_MODS = (8, 125, 1000)
REMOTE = "/REMOTE"                 # --remote-base-path for generator runs (strings only)
SHM = "/dev/shm/prng/step3"        # hard-coded in the generator (generate_step3_scoring_jobs.py:240-241); strings only
HOSTWIDE_SHM = Path("/dev/shm/prng")          # [fix 2] host-wide ramdisk base; read (snapshot) only
PRELOAD_BASE_LINE = 'RAMDISK_BASE="/dev/shm/prng"'   # ramdisk_preload.sh:20
N_SEEDS = 40
CHUNK = 20
N_TRAIN = 800
N_HOLD = 120
KW_TWO_CONFIGS = "more than one step 2 config identity"   # [fix B1] utils/step2_config.check_row_stamps
KW_MIX = "mix stamped"
KW_OFF_STAMPED = "pass --step2-apply on"
S5_NAME = "survivors_with_scores.json"   # one name for every Step 5 input: the fingerprint hashes it

SKIP_TOP = {".git", "docs", "data", "logs", "tests", "backups", "diagnostics_outputs",
            "scoring_chunks", "full_scoring_results", "scoring_jobs.json", "__pycache__",
            "optimal_scorer_config.json", "optimal_scorer_config.pin.json",
            "distributed_config.json", "train_history.json", "holdout_history.json",
            "bidirectional_survivors_binary.npz", "bidirectional_survivors.json",
            "optuna_studies", "optuna_studies.db", "survivors_with_scores.json"}

RESULTS = []
MUTANT_ROWS = []


def gate(name, ok, detail=""):
    RESULTS.append({"gate": name, "ok": bool(ok), "detail": str(detail)[:600]})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {str(detail)[:300]}", flush=True)
    return ok


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha_bytes(Path(p).read_bytes())


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


# ================================================================ runner child (GPU-safe)
def runner_main(spec_path):
    """Child process: run full_scoring_worker.main() (or only its argparse) from a run tree."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    spec = json.loads(Path(spec_path).read_text())
    tree = spec["tree"]
    os.chdir(tree)
    sys.path.insert(0, tree)
    out = {"rc": None, "calls": 0, "parsed": None, "error": None}
    import torch
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        raise SystemExit("runner is CPU-only but torch sees CUDA")
    import full_scoring_worker as fsw
    import survivor_scorer as ss
    out["loaded"] = os.path.abspath(fsw.__file__)
    fsw.setup_gpu_environment = lambda gpu_id: None      # never set CUDA_VISIBLE_DEVICES
    calls = {"n": 0}
    mutant = spec.get("mutant")
    if mutant == "RM_off_applies":
        # weaker code: every scorer built without settings silently gets the Step 2 settings
        applied = spec["applied"]
        orig = ss.SurvivorScorer.__init__

        def init(self, prng_type="java_lcg", mod=1000, residue_mods=None, config_dict=None):
            if not config_dict:
                calls["n"] += 1
                config_dict = dict(applied)
            orig(self, prng_type=prng_type, mod=mod, residue_mods=residue_mods,
                 config_dict=config_dict)
        ss.SurvivorScorer.__init__ = init
    if spec.get("force_fallback"):
        # the sequential fallback path (full_scoring_worker.py: except around the batch call)
        def _boom(*x, **k):
            calls["n"] += 1
            raise RuntimeError("self-test: batch path forced to fail")
        ss.SurvivorScorer.extract_ml_features_batch = _boom
    import argparse as _ap
    orig_parse = _ap.ArgumentParser.parse_args

    class _ParsedOnly(Exception):
        pass

    def parse(self, *a, **k):
        ns = orig_parse(self, *a, **k)
        out["parsed"] = {k2: v for k2, v in vars(ns).items()}
        if spec.get("parse_only"):
            raise _ParsedOnly()
        return ns
    _ap.ArgumentParser.parse_args = parse
    sys.argv = ["full_scoring_worker.py"] + spec["argv"]
    try:
        fsw.main()
        out["rc"] = 0
    except _ParsedOnly:
        out["rc"] = 0
    except SystemExit as e:
        out["rc"] = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except Exception as e:                                   # noqa: BLE001
        out["rc"] = 99
        out["error"] = f"{type(e).__name__}: {e}"
    if torch.cuda.is_available():
        out["error"] = "torch saw CUDA after the run"
        out["rc"] = 98
    out["calls"] = calls["n"]
    Path(spec["result"]).write_text(json.dumps(out, sort_keys=True))


# ================================================================ fixtures
def recording_space(tree):
    """Step 2's declared ranges, read from generate_scorer_jobs.define_search_space."""
    code = (
        "import json,sys\n"
        f"sys.path.insert(0,{str(tree)!r})\n"
        "from generate_scorer_jobs import define_search_space\n"
        "class T:\n"
        "  def __init__(s): s.space={}\n"
        "  def suggest_int(s,n,lo,hi,step=1,log=False):\n"
        "    s.space[n]={'type':'int','low':int(lo),'high':int(hi),'step':int(step),'log':bool(log)}; return int(lo)\n"
        "  def suggest_float(s,n,lo,hi,step=None,log=False):\n"
        "    s.space[n]={'type':'float','low':float(lo),'high':float(hi),'step':step,'log':bool(log)}; return float(lo)\n"
        "  def suggest_categorical(s,n,ch):\n"
        "    s.space[n]={'type':'categorical','choices':list(ch)}; return ch[0]\n"
        "t=T(); define_search_space(t); print(json.dumps(t.space))\n")
    p = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    if p.returncode != 0:
        raise SystemExit(f"cannot read the Step 2 search space: {p.stderr[-400:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def config_bytes(params):
    """Step 2 writes json.dump(best.params, f, indent=2) (run_scorer_meta_optimizer.sh:307-308)."""
    return json.dumps(params, indent=2).encode()


def make_pin(params, npz_path, space, *, study="item4_test_study", trial=3,
             config_sha=None, npz_sha=None):
    body = {
        "schema_version": PIN_SCHEMA,
        "config_file": "optimal_scorer_config.json",
        "config_sha256": config_sha or sha_bytes(config_bytes(params)),
        "study_name": study,
        "best_trial_number": trial,
        "survivors_npz_sha256": npz_sha or sha_file(npz_path),
        "params": dict(params),
        "search_space": space,
        "producer": {"study_name": study, "best_trial_number": trial, "made_by": "test"},
        "inputs": {"survivors_npz": {"sha256": npz_sha or sha_file(npz_path)}},
    }
    body["digest"] = sha_bytes(canonical(body))
    return body


def java_seq(seed, n):
    """java_lcg as the scorer's CPU reference computes it (survivor_scorer.py:202, :206-212)."""
    sys.path.insert(0, str(REPO))
    from prng_registry import get_cpu_reference
    f = get_cpu_reference("java_lcg")
    return [int(v) % 1000 for v in f(seed=int(seed), n=n, skip=0)]


def make_data(fx: Path, rng_seed=11):
    """Synthetic survivors NPZ + train/holdout histories. Four planted seeds' own outputs make
    up 60% of the history, so match-rate, temporal and holdout features are not all zero."""
    import numpy as np
    fx.mkdir(parents=True)
    r = random.Random(rng_seed)
    planted = [r.randrange(1, 2 ** 31) for _ in range(4)]
    seeds = planted + [r.randrange(1, 2 ** 31) for _ in range(N_SEEDS - len(planted))]
    seqs = [java_seq(s, N_TRAIN + N_HOLD) for s in planted]
    hist = []
    for i in range(N_TRAIN + N_HOLD):
        if r.random() < 0.6:
            hist.append(seqs[i % len(seqs)][i])
        else:
            hist.append(r.randrange(1000))
    train, hold = hist[:N_TRAIN], hist[N_TRAIN:]
    cols = {"seeds": np.array(seeds, dtype=np.uint32)}
    for k, lo, hi in (("forward_matches", 0.3, 0.7), ("reverse_matches", 0.3, 0.7),
                      ("forward_count", 50, 150), ("reverse_count", 50, 150),
                      ("bidirectional_count", 5, 20), ("intersection_count", 5, 20),
                      ("intersection_ratio", 0, 1), ("intersection_weight", 0, 1),
                      ("bidirectional_selectivity", 0, 1), ("forward_only_count", 40, 90),
                      ("reverse_only_count", 40, 90), ("survivor_overlap_ratio", 0, 1),
                      ("score", 0.3, 0.5), ("window_size", 12, 12), ("offset", 25, 25),
                      ("trial_number", 1, 1)):
        cols[k] = np.array([lo + (hi - lo) * r.random() for _ in seeds], dtype=np.float64)
    cols["skip_min"] = np.zeros(len(seeds), dtype=np.int64)
    cols["skip_max"] = np.full(len(seeds), 16, dtype=np.int64)
    cols["skip_range"] = np.full(len(seeds), 16, dtype=np.int64)
    np.savez(fx / "bidirectional_survivors_binary.npz", **cols)
    (fx / "train_history.json").write_text(json.dumps(train))
    (fx / "holdout_history.json").write_text(json.dumps(hold))
    # a second NPZ with one seed changed (a pin "made from another NPZ")
    other = dict(cols)
    other["seeds"] = cols["seeds"].copy()
    other["seeds"][-1] = other["seeds"][-1] ^ 1
    np.savez(fx / "other_survivors.npz", **other)
    return {"planted": planted, "seeds": seeds}


# ================================================================ run trees
def build_tree(src: Path, dst: Path, overrides=None):
    """dst = symlinks to src's top-level entries (minus SKIP_TOP) + overridden files."""
    dst.mkdir(parents=True)
    for e in sorted(src.iterdir()):
        if e.name in SKIP_TOP:
            continue
        os.symlink(e, dst / e.name)
    for rel, text in (overrides or {}).items():
        parts = Path(rel).parts
        cur = dst
        for part in parts[:-1]:
            nxt = cur / part
            if nxt.is_symlink():
                real = Path(os.readlink(nxt))
                nxt.unlink()
                nxt.mkdir()
                for e in sorted(real.iterdir()):
                    if e.name == "__pycache__":
                        continue
                    os.symlink(e, nxt / e.name)
            cur = nxt
        f = cur / parts[-1]
        if f.is_symlink() or f.exists():
            f.unlink()
        f.write_text(text)
    return dst


def place_inputs(run: Path, fx: Path, params=None, pin=None, config_raw=None):
    for n in ("bidirectional_survivors_binary.npz", "train_history.json", "holdout_history.json"):
        shutil.copyfile(fx / n, run / n)
    if config_raw is not None:
        (run / "optimal_scorer_config.json").write_bytes(config_raw)
    elif params is not None:
        (run / "optimal_scorer_config.json").write_bytes(config_bytes(params))
    if pin is not None:
        (run / "optimal_scorer_config.pin.json").write_text(json.dumps(pin, indent=2, sort_keys=True))
    (run / "distributed_config.json").write_text(json.dumps({"nodes": [{
        "hostname": "localhost", "username": "michael", "gpu_count": 1, "gpu_type": "cpu",
        "script_path": str(run), "python_env": sys.executable}]}))


def tree_python(run: Path, script: str):
    """argv prefix that runs <run>/<script> as __main__ with the RUN TREE first on sys.path.
    `python <symlink>` would put the symlink TARGET's directory first (Python resolves the
    script path), so a mutated utils/ in the run tree would be silently skipped."""
    code = ("import runpy,sys; s=sys.argv[1]; sys.argv=sys.argv[1:]; "
            f"sys.path.insert(0,{str(run)!r}); runpy.run_path(s, run_name='__main__')")
    return [sys.executable, "-B", "-c", code, str(run / script)]


def run_gen(run: Path, extra=()):
    argv = tree_python(run, "generate_step3_scoring_jobs.py") + [
            "--survivors", "bidirectional_survivors_binary.npz",
            "--train-history", "train_history.json", "--holdout-history", "holdout_history.json",
            "--chunk-size", str(CHUNK), "--remote-base-path", REMOTE,
            "--output-file", "scoring_jobs.json"] + list(extra)
    p = subprocess.run(argv, cwd=run, capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"))
    (run / "gen.log").write_text(f"argv {argv}\nrc {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p


def shm_refuse(base: Path):
    """[fix 2] Never let a test preload aim at the real host-wide ramdisk."""
    rb = Path(os.path.realpath(base))
    for bad in (Path("/dev/shm"), Path(os.path.realpath("/dev/shm"))):
        if rb == bad or bad in rb.parents:
            raise SystemExit(f"[fix 2] refused: preload base {base} lies under {bad}")


def redirect_preload(run: Path, base: Path):
    """[fix 2, Beta X-ITEM4-STEP2 R1 finding 2] run_step3_full_scoring.sh sources
    ramdisk_preload.sh (run_step3_full_scoring.sh:40-47) BEFORE it parses --dry-run, and the
    preload stages its four files in the host-wide RAMDISK_BASE="/dev/shm/prng"
    (ramdisk_preload.sh:20-23, 104-129). Replace the run tree's symlink with a copy of the
    tree's own preload (real code, same logic) whose base is `base`, a test-owned dir.
    Refuses if the base line is not found exactly once or any /dev/shm/prng text remains."""
    shm_refuse(base)
    f = run / "ramdisk_preload.sh"
    text = f.read_text()                         # follows the symlink to the tree's source
    if text.count(PRELOAD_BASE_LINE) != 1:
        raise SystemExit(f"[fix 2] refused: {PRELOAD_BASE_LINE!r} found "
                         f"{text.count(PRELOAD_BASE_LINE)} times in {os.path.realpath(f)}")
    new = text.replace(PRELOAD_BASE_LINE, f'RAMDISK_BASE="{base}"')
    if str(HOSTWIDE_SHM) in new:
        raise SystemExit(f"[fix 2] refused: {HOSTWIDE_SHM} still named in the redirected preload")
    f.unlink()                                   # removes the link, not its target
    f.write_text(new)
    return base


# env names the preload reads that could add ssh nodes or change its cleanup
# (ramdisk_preload.sh:26-40, 86)
PRELOAD_ENV_DROP = ("_RAMDISK_NODES_CACHED", "_RAMDISK_CLUSTER_NODES", "WATCHER_MANAGED_RAMDISK",
                    "_RAMDISK_NODE_LIST", "_RAMDISK_VERIFIED_NODES", "_RAMDISK_DOWN_NODES",   # [s43r]
                    "_RAMDISK_NODES_KEY")                                                  # [s50c C1]


def run_shell(run: Path, extra=(), preload_base=None):
    base = redirect_preload(run, Path(preload_base) if preload_base else run / "_ramdisk" / "prng")
    argv = ["bash", str(run / "run_step3_full_scoring.sh"), "--chunk-size", str(CHUNK),
            "--dry-run"] + list(extra)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    for k in PRELOAD_ENV_DROP:
        env.pop(k, None)
    p = subprocess.run(argv, cwd=run, capture_output=True, text=True, env=env, timeout=600)
    (run / "shell.log").write_text(f"argv {argv}\npreload base {base}\nrc {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p


def shm_snapshot(root: Path):
    """[fix 2] names, types, sizes and mtimes (ns) of everything under root, root included.
    None if root is absent. Read only."""
    if not os.path.lexists(root):
        return None
    out = {}
    for dp, dns, fns in os.walk(root, followlinks=False):
        for n in [""] + dns + fns:
            p = os.path.join(dp, n) if n else dp
            if n == "" and dp != str(root):
                continue
            st = os.lstat(p)
            out[os.path.relpath(p, root)] = (oct(st.st_mode), st.st_size, st.st_mtime_ns)
    return out


def shm_diff(a, b):
    if a == b:
        return []
    if a is None or b is None:
        return [f"root {'appeared' if a is None else 'vanished'}"]
    d = [f"+{k}" for k in sorted(set(b) - set(a))] + [f"-{k}" for k in sorted(set(a) - set(b))]
    d += [f"~{k} {a[k]}->{b[k]}" for k in sorted(set(a) & set(b)) if a[k] != b[k]]
    return d


def g_shm_unchanged(before, after, root):
    d = shm_diff(before, after)
    n = "absent" if before is None else f"{len(before)} entries"
    return (not d, f"{root}: {n}, names/sizes/mtimes unchanged" if not d else
            f"{root} CHANGED: {d[:8]}")


def g_preload_redirected(run: Path):
    """Positive control: the preload ran and staged its four files in the run tree's own dir."""
    d = run / "_ramdisk" / "prng" / "step3"
    want = ("bidirectional_survivors_binary.npz", "optimal_scorer_config.json",
            "train_history.json", "holdout_history.json", ".ready")
    have = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
    ok = all(w in have for w in want) and not (run / "ramdisk_preload.sh").is_symlink()
    return ok, f"{d.relative_to(run)}: {have}"


def jobs_of(run: Path):
    f = run / "scoring_jobs.json"
    return json.loads(f.read_text()) if f.is_file() else None


def remap(args, run: Path):
    out = []
    for a in args:
        # [item 4c fix 3] an on job names its histories in SHM/step2_on_history/<key>/; fold it
        # onto the flat run tree that holds the CLI files (utils/step2_config.bind_history)
        a = re.sub(SHM + r"/step2_on_history/[0-9a-f]{64}_[0-9a-f]{64}/", SHM + "/", a)
        a = a.replace(REMOTE + "/", str(run) + "/").replace(SHM + "/", str(run) + "/")
        out.append(a)
    return out


def run_runner(run: Path, argv, name, mutant=None, applied=None, parse_only=False,
               force_fallback=False):
    spec = {"tree": str(run), "argv": argv, "mutant": mutant, "applied": applied,
            "parse_only": parse_only, "force_fallback": force_fallback, "result": str(run / f"runner_{name}.json")}
    sp = run / f"runner_{name}.spec.json"
    sp.write_text(json.dumps(spec))
    p = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--_runner", str(sp)],
                       capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"))
    (run / f"runner_{name}.log").write_text(p.stdout[-20000:] + "\n--- stderr\n" + p.stderr[-20000:])
    res = json.loads(Path(spec["result"]).read_text()) if Path(spec["result"]).is_file() else \
        {"rc": p.returncode, "error": "runner wrote no result", "calls": 0}
    res["stdout"] = p.stdout[-4000:]
    res["stderr"] = p.stderr[-4000:]
    return res


def run_worker_jobs(run: Path, which=None, mutant=None, applied=None, force_fallback=False):
    """Run the worker on each generated job (or the first `which`). Returns (rows, results)."""
    jobs = jobs_of(run) or []
    rows, results = [], []
    for j in jobs[: which or len(jobs)]:
        argv = remap(j["args"], run)
        if force_fallback:
            argv[argv.index("--output-file") + 1] += ".fallback.json"
        res = run_runner(run, argv, j["job_id"] + ("_fb" if force_fallback else ""), mutant=mutant,
                         applied=applied, force_fallback=force_fallback)
        results.append(res)
        out = Path(argv[argv.index("--output-file") + 1])
        if res.get("rc") == 0 and out.is_file():
            rows.extend(json.loads(out.read_text()))
    return strip_rows(rows), results


def strip_rows(rows):
    for r in rows:
        (r.get("metadata") or {}).pop("timestamp", None)
    return rows


def run_step5(run: Path, d: Path, survivors: Path, extra=()):
    d.mkdir(parents=True)
    lot = d / "lottery.json"
    lot.write_text(json.dumps(list(range(300))))
    (d / "holdout_history.json").write_text(json.dumps(list(range(60))))  # [R1-6] holdout file Step 5 reads (cwd d)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", S88_FORCE_LGBM_CPU="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(run))
    argv = tree_python(run, "meta_prediction_optimizer_anti_overfit.py") + [
            "--survivors", str(survivors), "--lottery-data", str(lot), "--model-type", "lightgbm",
            "--trials", "1", "--k-folds", "2", "--holdout-draws", "60",
            "--output-dir", str(d / "models"), "--study-name", "item4_s5",
            "--storage", f"sqlite:///{d / 'optuna.db'}"] + list(extra)
    p = subprocess.run(argv, cwd=d, env=env, capture_output=True, text=True, timeout=1200)
    (d / "cli.log").write_text(f"argv {argv}\nrc {p.returncode}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}")
    (d / "proc.json").write_text(json.dumps({"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}))
    side = d / "models" / "best_model.meta.json"
    return p, (json.loads(side.read_text()) if side.is_file() else None)


# ================================================================ gate functions
CHUNK_ARG = "--chunk-sha256"      # [s81b] the off job's chunk binding


def g_gen_identical(a: Path, b: Path):
    """Base (a) vs new (b): jobs + chunks equal once the s81b off chunk binding is set aside
    (checked: --chunk-sha256 = the job's chunk bytes, and the chunk_sha256 field)."""
    ja, jb = a / "scoring_jobs.json", b / "scoring_jobs.json"
    if not ja.is_file() or not jb.is_file():
        return False, f"jobs file missing: a={ja.is_file()} b={jb.is_file()}"
    stripped, ok_bind = [], True
    for j in json.loads(jb.read_text()):
        j = dict(j)
        argv = list(j.get("args") or [])
        want = sha_file(Path(b) / j["chunk_file"]) if j.get("chunk_file") else None
        if (len(argv) >= 2 and argv[-2] == CHUNK_ARG and len(str(argv[-1])) == 64
                and argv[-1] == want and j.get("chunk_sha256") == want):
            argv = argv[:-2]
        else:
            ok_bind = False
        j.pop("chunk_sha256", None)
        j["args"] = argv
        stripped.append(j)
    if not ok_bind or json.loads(ja.read_text()) != stripped:
        return False, (f"scoring_jobs.json differs after the s81b set-aside "
                       f"(binding checked {ok_bind}; {sha_file(ja)[:12]} vs {sha_file(jb)[:12]})")
    ca = sorted(p.name for p in (a / "scoring_chunks").glob("*"))
    cb = sorted(p.name for p in (b / "scoring_chunks").glob("*"))
    if ca != cb:
        return False, f"chunk lists differ {ca} vs {cb}"
    for n in ca:
        if (a / "scoring_chunks" / n).read_bytes() != (b / "scoring_chunks" / n).read_bytes():
            return False, f"chunk {n} differs"
    return True, f"jobs equal after the s81b set-aside ({sha_file(ja)[:12]}), {len(ca)} chunks byte-identical"


def g_delivers(run: Path, params):
    jobs = jobs_of(run)
    if not jobs:
        return False, "no scoring_jobs.json"
    want = {k: params[k] for k in SCORER_KEYS}
    want["config_sha256"] = sha_bytes(config_bytes(params))
    for j in jobs:
        a = j["args"]
        if a.count(JOB_ARG) != 1:
            return False, f"{j['job_id']}: {JOB_ARG} appears {a.count(JOB_ARG)} times"
        v = a[a.index(JOB_ARG) + 1]
        if "\n" in v:
            return False, f"{j['job_id']}: delivery holds a newline (breaks the job-file heredoc)"
        try:
            got = json.loads(v)
        except ValueError as e:
            return False, f"{j['job_id']}: not JSON: {e}"
        if got != want:
            return False, f"{j['job_id']}: delivery {got} != {want}"
    return True, f"{len(jobs)} jobs, each with one {JOB_ARG} = 7 keys + config_sha256 {want['config_sha256'][:12]}"


def by_seed(rows):
    return {r["seed"]: r for r in rows}


def g_rows_identical(a, b):
    if not a or not b:
        return False, f"rows missing: a={len(a or [])} b={len(b or [])}"
    ba, bb = json.dumps(a, sort_keys=True).encode(), json.dumps(b, sort_keys=True).encode()
    if ba != bb:
        sa, sb = by_seed(a), by_seed(b)
        for s in sa:
            if s in sb and sa[s] != sb[s]:
                diff = sorted(k for k in set(sa[s]["features"]) ^ set(sb[s]["features"]))[:6]
                return False, f"rows differ (seed {s}); feature-name diff {diff}"
        return False, "rows differ"
    return True, f"{len(a)} rows byte-identical (metadata.timestamp removed: wall clock)"


def residue_names(row):
    return sorted({int(k.split("_")[1]) for k in row.get("features", {})
                   if k.startswith("residue_") and k.split("_")[1].isdigit()})


def g_uses_settings(on, off, params):
    if not on or not off:
        return False, f"rows missing: on={len(on or [])} off={len(off or [])}"
    want = sorted((params["residue_mod_1"], params["residue_mod_2"], params["residue_mod_3"]))
    so, sf = by_seed(on), by_seed(off)
    for s, r in so.items():
        if residue_names(r) != want:
            return False, f"seed {s}: residue moduli in features {residue_names(r)} != {want}"
    diff_temporal = sum(1 for s in so if s in sf and any(
        so[s]["features"].get(k) != sf[s]["features"].get(k)
        for k in so[s]["features"] if k.startswith("temporal_stability_")))
    if diff_temporal == 0:
        return False, "no row's temporal_stability_* differs from the off run (window settings not used)"
    return True, f"{len(on)} rows: residue features {want}; temporal_stability_* differ on {diff_temporal} rows"


def g_stamped(on, off, params):
    if not on:
        return False, "no on rows"
    want = {"config_sha256": sha_bytes(config_bytes(params)), "applied": True}
    bad = [r["seed"] for r in on if (r.get("metadata") or {}).get(ROW_KEY) != want]
    leak = [r["seed"] for r in (off or []) if ROW_KEY in (r.get("metadata") or {})]
    if bad or leak:
        return False, f"{len(bad)} on rows without metadata.{ROW_KEY}={want}; {len(leak)} off rows stamped"
    return True, f"{len(on)} on rows carry metadata.{ROW_KEY} = {{config_sha256 {want['config_sha256'][:12]}, applied true}}; off rows carry none"


def g_label(on, off):
    if not on or not off:
        return False, f"rows missing: on={len(on or [])} off={len(off or [])}"
    so, sf = by_seed(on), by_seed(off)
    if set(so) != set(sf):
        return False, "seed sets differ"
    for s in so:
        for k in ("holdout_quality", "holdout_features", "holdout_hits"):
            if so[s].get(k) != sf[s].get(k):
                return False, f"seed {s}: {k} differs (on {str(so[s].get(k))[:80]} vs off {str(sf[s].get(k))[:80]})"
    nz = sum(1 for s in so if so[s].get("holdout_quality"))
    if nz == 0:
        return False, "every holdout_quality is 0: the fixture cannot show a label change"
    names = residue_names({"features": next(iter(so.values())).get("holdout_features", {})})
    if names != sorted(DEFAULT_MODS):
        return False, f"holdout_features use moduli {names}, not today's {sorted(DEFAULT_MODS)}"
    return True, f"{len(so)} rows: holdout_quality/features/hits equal to off; {nz} nonzero; label moduli {names}"


def g_refused(p, run: Path, keyword, scored_out=None):
    text = (p.stdout + p.stderr) if hasattr(p, "stdout") else (p.get("stdout", "") + p.get("stderr", ""))
    rc = p.returncode if hasattr(p, "returncode") else p.get("rc")
    low = text.lower()
    nojobs = not (run / "scoring_jobs.json").exists()
    nochunks = not any((run / "scoring_chunks").glob("*")) if (run / "scoring_chunks").exists() else True
    if scored_out is not None:
        nojobs = not Path(scored_out).exists()
        nochunks = True
    ok = (rc not in (0, None) and "refused" in low and keyword.lower() in low
          and "unrecognized arguments" not in low and nojobs and nochunks)
    line = next((l for l in text.splitlines() if "refused" in l.lower()), text.strip()[-200:])
    return ok, f"rc {rc}; output written: {'no' if nojobs and nochunks else 'YES'}; want '{keyword}': {line.strip()[:220]}"


def dc_core(side):
    dc = dict((side or {}).get("data_context") or {})
    dc.pop("timestamp", None)
    # [grading fix 6] Step 5 --record-training-input defaults to on (owner ruling 2026-11-29 21:00):
    # the new tree's default sidecar adds data_context.training_input, which the base (435a46b)
    # never writes. That key alone is the reason it is set aside here; it is gated in
    # tests/test_grading_link.py G59/G61.
    dc.pop("training_input", None)
    # [hash policy B4, 2026-12-02] data_context.lottery_data is new as well; the base never
    # writes it (gated in tests/test_hash_policy_b1_b6.py, B4)
    dc.pop("lottery_data", None)
    # [R1-6, 2026-12-05] data_context.holdout_data (the --holdout-history file) is new; the base never writes it (gated in tests/test_r16_holdout_window.py)
    dc.pop("holdout_data", None)
    # [item 26, 2026-12-26] data_context.retrain_recipe is new: it names the Step 2 pin, so on and off differ (gated in
    # tests/test_retrain_histories.py); it is added after the fingerprint, and fingerprint_hash is still compared here
    dc.pop("retrain_recipe", None)
    src = dict(dc.get("survivor_source") or {})
    src.pop("file_path", None)
    dc["survivor_source"] = src
    return dc


def g_step5_off(base_side, new_side):
    if not base_side or not new_side:
        return False, f"sidecar missing: base={bool(base_side)} new={bool(new_side)}"
    a, b = dc_core(base_side), dc_core(new_side)
    if ROW_KEY in (new_side.get("data_context") or {}):
        return False, f"off run wrote data_context.{ROW_KEY}"
    if a != b:
        return False, f"data_context differs: {sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))}"
    fa, fb = base_side.get("feature_schema"), new_side.get("feature_schema")
    if fa != fb:
        return False, "feature_schema differs"
    return True, f"data_context (timestamp, file_path removed) and feature_schema equal; fingerprint {a.get('fingerprint_hash')}"


def _mask_log(text):
    import re
    return [re.sub(r"[0-9]+", "N", l) for l in text.splitlines()]


def g_step5_off_log(pb, pn, db: Path, dn: Path):
    """[fix B1] Step 5 off on unstamped rows: the run's stdout and stderr equal the baseline's
    line for line once digit runs are masked (timestamps, durations, run ids, and the metrics,
    which differ run to run for the same code), with the run dirs' paths made equal."""
    if pb.returncode != 0 or pn.returncode != 0:
        return False, f"rc base {pb.returncode} new {pn.returncode}"
    probs = []
    for what, a, b in (("stdout", pb.stdout, pn.stdout), ("stderr", pb.stderr, pn.stderr)):
        la = _mask_log(a.replace(str(db), "<D>"))
        lb = _mask_log(b.replace(str(dn), "<D>"))
        if la != lb:
            i = next((k for k in range(min(len(la), len(lb))) if la[k] != lb[k]), min(len(la), len(lb)))
            probs.append(f"{what} differs at line {i} ({len(la)} vs {len(lb)} lines): "
                         f"{(la[i] if i < len(la) else '<end>')[:80]!r} vs {(lb[i] if i < len(lb) else '<end>')[:80]!r}")
    if probs:
        return False, "; ".join(probs)
    return True, (f"stdout {len(pb.stdout.splitlines())} lines, stderr {len(pb.stderr.splitlines())} "
                  f"lines, equal with digits masked")


def write_step3_record(scored: Path):
    """[item 4c] the Step 3 aggregate's binding record beside a Step 5 on input: the scored
    file's sha256 and the rows' one train and one holdout history hash
    (utils/step2_config.check_step3_handoff). These rows come from the worker, not from the
    aggregate, so the suite writes the record the aggregate would write."""
    rows = json.loads(scored.read_text())
    h = {k: sorted({str(((r.get("metadata") or {}).get("step2_history") or {}).get(k)) for r in rows})
         for k in ("train_history_sha256", "holdout_history_sha256")}
    rec = {k: (v[0] if len(v) == 1 else v) for k, v in h.items()}
    rec["aggregate_sha256"] = sha_bytes(scored.read_bytes())
    # [item 4c fix 2, F2] as published by Step 3 after its Phase 6 validator passed
    rec["step3_result"] = {"status": "validated", "aggregate_sha256": rec["aggregate_sha256"]}
    scored.with_name(scored.stem + ".step2_binding.json").write_text(json.dumps(rec, indent=2, sort_keys=True))


def g_step5_record(p, side, off_side, params, pin):
    if p.returncode != 0 or not side:
        return False, f"rc {p.returncode}; sidecar {'present' if side else 'absent'}: {p.stderr.strip()[-200:]}"
    rec = (side.get("data_context") or {}).get(ROW_KEY)
    if not isinstance(rec, dict):
        return False, f"data_context.{ROW_KEY} absent"
    want_sha = sha_bytes(config_bytes(params))
    probs = []
    if rec.get("config_sha256") != want_sha:
        probs.append(f"config_sha256 {rec.get('config_sha256')}")
    if rec.get("pin_digest") != pin["digest"]:
        probs.append(f"pin_digest {rec.get('pin_digest')}")
    if rec.get("params") != params:
        probs.append(f"params {rec.get('params')}")
    core_on = dc_core(side)
    core_on.pop(ROW_KEY, None)
    if off_side and core_on != dc_core(off_side):
        probs.append("the rest of data_context differs from the off run (fingerprint must not move)")
    if probs:
        return False, "; ".join(probs)
    return True, f"data_context.{ROW_KEY}: config_sha256 {want_sha[:12]}, pin_digest {pin['digest'][:12]}, 11 params; rest of data_context = off run"


def g_step5_refused(p, d: Path, keyword):
    low = (p.stdout + p.stderr).lower()
    made = (d / "models").exists() or (d / "optuna.db").exists()
    ok = (p.returncode != 0 and "refused" in low and keyword.lower() in low and not made
          and "unrecognized arguments" not in low)
    line = next((l for l in (p.stdout + p.stderr).splitlines() if "refused" in l.lower()),
                (p.stdout + p.stderr).strip()[-200:])
    return ok, f"rc {p.returncode}; model dir/study {'CREATED' if made else 'absent'}; want '{keyword}': {line.strip()[:220]}"


# ================================================================ mutants
# (id, file, old, new, what the weaker code does, the gate family it must turn red)
CODE_MUTANTS = [
    ("CM_gen_off_leaks", "generate_step3_scoring_jobs.py",
     "if args.step2_apply == 'on':", "if args.step2_apply in ('on', 'off'):",
     "off still delivers the settings", "G1.gen_off_identical"),
    ("CM_shell_off_leaks", "run_step3_full_scoring.sh",
     'if [[ "$STEP2_APPLY" == "on" ]]; then', 'if [[ "$STEP2_APPLY" == "on" || 1 == 1 ]]; then',
     "shell passes --step2-apply on by default", "G1.shell_off_identical"),
    ("CM_step5_off_checks", "meta_prediction_optimizer_anti_overfit.py",
     "if getattr(args, 'step2_apply', 'off') == 'on':", "if True:",
     "Step 5 off still checks and records", "G1.step5_off_identical"),
    ("CM_gen_drops_arg", "generate_step3_scoring_jobs.py",
     'args.extend(["--scorer-config-json", scorer_config_json])', "pass",
     "generator checks the pin but never passes the settings", "G2.gen_on_delivers + G2.worker_on_uses_settings"),
    ("CM_shell_drops_flag", "run_step3_full_scoring.sh",
     'GEN_CMD="$GEN_CMD --config $CONFIG_FILE --step2-apply on"', 'GEN_CMD="$GEN_CMD --config $CONFIG_FILE"',
     "shell accepts on but does not pass it", "G2.shell_on_delivers"),
    ("CM_worker_ignores_config", "full_scoring_worker.py",
     "scorer = scorer_class(prng_type=prng_type, mod=mod, config_dict=dict(scorer_config))",
     "scorer = scorer_class(prng_type=prng_type, mod=mod)",
     "worker receives the settings but scores with defaults", "G2.worker_on_uses_settings"),
    ("CM_worker_no_stamp", "full_scoring_worker.py",
     "r.setdefault('metadata', {})[ROW_KEY] = row_record(step2_delivery)", "pass",
     "rows not stamped with the config identity", "G2.rows_stamped"),
    ("CM_label_uses_applied", "full_scoring_worker.py",
     "label_scorer = scorer_class(prng_type=prng_type, mod=mod)", "label_scorer = scorer",
     "label computed with the applied scorer", "G3.label_unchanged"),
    ("CM_label_uses_applied_fallback", "full_scoring_worker.py",
     "label_scorer = scorer_class(prng_type=prng_type, mod=mod)", "label_scorer = scorer",
     "label computed with the applied scorer (fallback path)", "G3.label_unchanged_fallback"),
    ("CM_no_npz_check", "utils/step2_config.py",
     "if want != got:", "if False:",
     "pin's survivor NPZ not compared", "G5.gen_refuses pin_other_npz"),
    ("CM_no_config_sha_check", "utils/step2_config.py",
     'if sha256_bytes(raw) != pin.get("config_sha256"):', "if False:",
     "config bytes not compared with the pin", "G5.gen_refuses pin_wrong_config_sha"),
    ("CM_no_digest_check", "utils/step2_config.py",
     'if pin.get("digest") != sha256_bytes(canonical(body)):', "if False:",
     "an edited pin is accepted", "G5.gen_refuses pin_edited"),
    ("CM_no_key_check", "utils/step2_config.py",
     "if missing or extra:", "if False:",
     "missing/extra keys not refused cleanly", "G5.gen_refuses config_missing_key"),
    ("CM_no_distinct_check", "utils/step2_config.py",
     "if len(set(mods)) != len(mods):", "if False:",
     "two equal moduli accepted", "G5.worker_refuses equal_moduli"),
    ("CM_worker_no_parse_check", "full_scoring_worker.py",
     "step2_delivery = parse_delivery(args.scorer_config_json)",
     "step2_delivery = {'settings': json.loads(args.scorer_config_json), 'config_sha256': '0' * 64}",
     "worker trusts the delivery unchecked", "G5.worker_refuses missing_key"),
    ("CM_step5_no_row_check", "meta_prediction_optimizer_anti_overfit.py",
     "n = check_scored_rows(iter_rows(survivors_path), pinned.config_sha256)", "n = -1",
     "Step 5 does not check the rows' config", "G5.step5_refuses rows_other_config"),
    ("CM_s5_no_stamp_scan", "meta_prediction_optimizer_anti_overfit.py",
     "    _item4_row_stamp_check(getattr(args, 'step2_apply', 'off'), args.survivors)\n", "",
     "Step 5 never scans the stamps (the attack's B1 code)", "G5.step5_off_refuses stamped_one_config"),
    ("CM_s5_off_accepts_stamped", "utils/step2_config.py",
     'if stamped and mode != "on":', "if False:",
     "off trains on rows scored with Step 2 settings", "G5.step5_off_refuses stamped_one_config"),
    ("CM_s5_no_two_config_check", "utils/step2_config.py",
     "if len(idents) > 1:", "if False:",
     "rows from two configs not named as such", "G5.step5_off_refuses two_configs + G5.step5_refuses rows_mixed"),
    ("CM_s5_no_mix_check", "utils/step2_config.py",
     "if stamped and first_unstamped is not None:", "if False:",
     "stamped/unstamped mix not named as such", "G5.step5_off_refuses half_stamped + G5.step5_refuses rows_half_stamped"),
    ("CM_s5_off_prints", "meta_prediction_optimizer_anti_overfit.py",
     "        check_row_stamps(iter_rows(survivors_path), mode)\n",
     "        print('[item 4] rows scanned', check_row_stamps(iter_rows(survivors_path), mode), flush=True)\n",
     "off prints a new line on today's rows", "G1.step5_off_log_identical"),
    ("CM_step5_no_record", "meta_prediction_optimizer_anti_overfit.py",
     "optimizer.data_context['step2'] = _step2_record", "pass",
     "Step 5 does not record the config", "G6.step5_records"),
]


def mutant_tree(src: Path, dst: Path, rel, old, new):
    f = src / rel
    if not f.is_file():
        return None, f"{rel} absent"
    text = f.read_text()
    n = text.count(old)
    if n == 0:
        return None, "old text not found"
    return build_tree(src, dst, {rel: text.replace(old, new)}), f"{n} site(s)"


def mutant_row(mid, what, target, applied, killed, detail):
    status = "PENDING" if applied is None else ("KILLED" if killed else "SURVIVED")
    MUTANT_ROWS.append({"mutant": mid, "weaker_code": what, "target_gate": target,
                        "status": status, "detail": str(detail)[:300]})
    gate(f"MUTANT {mid} killed", status == "KILLED", f"{status}: {detail}")


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--_runner", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=str(REPO / "logs" / "test_item4_step2_reach" / "run"))
    ap.add_argument("--baseline-rev", default=BASELINE_REV)
    ap.add_argument("--skip-c1c2", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--git-root", default=str(REPO),
                    help="git checkout to read --baseline-rev from (default: this worktree)")
    a = ap.parse_args()
    if a._runner:
        return runner_main(a._runner)

    out = Path(a.out).resolve()
    if not str(out).startswith(str(REPO / "logs") + "/"):
        raise SystemExit("--out must lie under <worktree>/logs/ (git-ignored)")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t0 = time.time()
    shm0 = shm_snapshot(HOSTWIDE_SHM)       # [fix 2] host-wide ramdisk, before anything runs
    print(f"[fix 2] {HOSTWIDE_SHM} before: {'absent' if shm0 is None else sorted(shm0)}", flush=True)
    status0 = subprocess.run(["git", "-C", a.git_root, "status", "--porcelain"], capture_output=True,
                             text=True).stdout

    # ---- baseline tree: git archive of --baseline-rev (code only)
    base_src = out / "baseline_src"
    base_src.mkdir()
    arc = subprocess.run(["git", "-C", a.git_root, "archive", a.baseline_rev], capture_output=True)
    if arc.returncode != 0:
        raise SystemExit(f"git archive {a.baseline_rev}: {arc.stderr.decode()[:300]}")
    with tarfile.open(fileobj=io.BytesIO(arc.stdout)) as tf:
        members = [m for m in tf.getmembers() if m.name.split("/")[0] not in SKIP_TOP]
        tf.extractall(base_src, members=members)
    bgen = (base_src / "generate_step3_scoring_jobs.py").read_text()
    gate("P0.baseline_is_pre_item4", APPLY_FLAG not in bgen and JOB_ARG not in bgen
         and not (base_src / "utils" / "step2_config.py").exists(),
         f"baseline {a.baseline_rev}: generator has no {APPLY_FLAG}/{JOB_ARG}, no utils/step2_config.py")
    if not RESULTS[-1]["ok"]:                # [testbase] a baseline that holds item 4 proves nothing
        raise SystemExit(f"REFUSED: baseline {a.baseline_rev} already holds the item-4 code "
                         f"({APPLY_FLAG}/{JOB_ARG} in the generator or utils/step2_config.py present); "
                         f"use a commit before item 4 (default {DEFAULT_BASELINE_REV}, or STEP2_TEST_BASE)")

    params = json.loads(FX_CONFIG.read_text())
    gate("P1.fixture_config_is_11_nondefault_values",
         len(params) == 11 and sorted((params["residue_mod_1"], params["residue_mod_2"],
                                       params["residue_mod_3"])) != sorted(DEFAULT_MODS),
         f"{FX_CONFIG.name}: moduli {params['residue_mod_1']},{params['residue_mod_2']},{params['residue_mod_3']}")
    space = recording_space(REPO)
    fx = out / "fx"
    info = make_data(fx)
    npz = fx / "bidirectional_survivors_binary.npz"
    pin = make_pin(params, npz, space)
    applied7 = {k: params[k] for k in SCORER_KEYS}

    T = out / "trees"

    def new_run(name, src=REPO, overrides=None, **inputs):
        r = build_tree(src, T / name, overrides)
        place_inputs(r, fx, **inputs)
        return r

    # ---------------- check 1: off is today
    r_base = new_run("base_off", base_src, params=params, pin=pin)
    r_new0 = new_run("new_noflag", params=params, pin=pin)
    r_newo = new_run("new_off", params=params, pin=pin)
    pb, pn0, pno = run_gen(r_base), run_gen(r_new0), run_gen(r_newo, [APPLY_FLAG, "off"])
    gate("G1.gen_off_identical (no flag)", *g_gen_identical(r_base, r_new0))
    gate("G1.gen_off_identical (--step2-apply off)", *g_gen_identical(r_base, r_newo))

    s_base = new_run("shell_base_off", base_src, params=params, pin=pin)
    s_new = new_run("shell_new_off", params=params, pin=pin)
    run_shell(s_base)
    run_shell(s_new)
    gate("G1.shell_off_identical", *g_gen_identical(s_base, s_new))
    gate("G0.preload_redirected (baseline shell)", *g_preload_redirected(s_base))
    gate("G0.preload_redirected (new shell)", *g_preload_redirected(s_new))
    gate("G0.shm_unchanged_after_first_shells", *g_shm_unchanged(shm0, shm_snapshot(HOSTWIDE_SHM), HOSTWIDE_SHM))

    rows_base, res_b = run_worker_jobs(r_base)
    rows_off, res_o = run_worker_jobs(r_new0)
    gate("G1.worker_off_identical", *g_rows_identical(rows_base, rows_off))

    s5in_off = out / "s5in_off" / S5_NAME
    s5in_off.parent.mkdir()
    s5in_off.write_text(json.dumps(rows_off))
    p5b, side_b = run_step5(r_base, out / "s5_base_off", s5in_off)
    p5n, side_n = run_step5(r_new0, out / "s5_new_off", s5in_off)
    gate("G1.step5_off_identical", *g_step5_off(side_b, side_n),)
    gate("G1.step5_off_log_identical", *g_step5_off_log(p5b, p5n, out / "s5_base_off", out / "s5_new_off"))

    # ---------------- check 2 + 3: settings arrive, label unchanged
    r_on = new_run("new_on", params=params, pin=pin)
    pon = run_gen(r_on, ["--config", "optimal_scorer_config.json", APPLY_FLAG, "on"])
    gate("G2.gen_on_delivers", *g_delivers(r_on, params))
    s_on = new_run("shell_new_on", params=params, pin=pin)
    run_shell(s_on, [APPLY_FLAG, "on"])
    gate("G2.shell_on_delivers", *g_delivers(s_on, params))
    rows_on, res_on = run_worker_jobs(r_on)
    gate("G2.worker_on_uses_settings", *g_uses_settings(rows_on, rows_off, params))
    gate("G2.rows_stamped", *g_stamped(rows_on, rows_off, params))
    gate("G3.label_unchanged", *g_label(rows_on, rows_off))
    # the same three on the forced sequential fallback path (Beta X-STEP2-WIRING R1 4.2), chunk 0
    fb_base, fbr_b = run_worker_jobs(r_base, which=1, force_fallback=True)
    fb_off, fbr = run_worker_jobs(r_new0, which=1, force_fallback=True)
    fb_on, fbr_on = run_worker_jobs(r_on, which=1, force_fallback=True)
    fb_calls = sum(x.get("calls", 0) for x in fbr_b + fbr + fbr_on)
    gate("G1.worker_off_identical_fallback", fb_calls > 0 and g_rows_identical(fb_base, fb_off)[0],
         f"batch forced to raise {fb_calls}x; {g_rows_identical(fb_base, fb_off)[1]}")
    gate("G2.worker_on_uses_settings_fallback", *g_uses_settings(fb_on, fb_off, params))
    gate("G2.rows_stamped_fallback", *g_stamped(fb_on, fb_off, params))
    gate("G3.label_unchanged_fallback", *g_label(fb_on, fb_off))

    # ---------------- check 4: transport through the coordinator heredoc + worker argparse
    sys.path.insert(0, str(REPO))
    import scripts_coordinator as sc
    jobs = jobs_of(r_on)
    if jobs and JOB_ARG in jobs[0]["args"]:
        job0, src_note = jobs[0], "generator job"
    else:
        d = dict(applied7)
        d["config_sha256"] = sha_bytes(config_bytes(params))
        base_jobs = jobs_of(r_base) or [{"job_id": "full_scoring_0000", "script": "full_scoring_worker.py",
                                         "args": [], "expected_output": "x", "chunk_file": "", "seed_count": 0,
                                         "timeout": 7200}]
        job0 = dict(base_jobs[0])
        job0["args"] = list(job0["args"]) + [JOB_ARG, canonical(d).decode()]
        src_note = "SYNTHESISED job (the generator delivered none)"
    tdir = out / "transport"
    tdir.mkdir()
    job = sc.Job(job_id=job0["job_id"], script=job0["script"], args=job0["args"],
                 expected_output=job0["expected_output"], chunk_file=job0.get("chunk_file", ""),
                 seed_count=job0.get("seed_count", 0), timeout=job0.get("timeout", 7200))
    node = sc.NodeConfig(hostname="localhost", username="michael", gpu_count=1, gpu_type="cpu",
                         script_path=str(tdir), python_env=sys.executable)

    def transport(job, mutant=None):
        cmd = sc.ScriptsCoordinator._build_command(object.__new__(sc.ScriptsCoordinator), node, job, 0)
        head, sep, _ = cmd.partition("\nJSON\n")
        if not sep:
            return None, "no heredoc in the coordinator command"
        script = head + sep
        if mutant == "RM_transport_reencode":
            payload = json.loads(script.split("<<'JSON'\n", 1)[1].rsplit("\nJSON\n", 1)[0])
            i = payload["args"].index(JOB_ARG)
            payload["args"][i + 1] = json.dumps(json.loads(payload["args"][i + 1]), indent=1)
            script = script.split("<<'JSON'\n", 1)[0] + "<<'JSON'\n" + json.dumps(payload) + "\nJSON\n"
        for f in tdir.glob("job_*.json"):
            f.unlink()
        p = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
        files = list(tdir.glob("job_*.json"))
        if p.returncode != 0 or len(files) != 1:
            return None, f"heredoc rc {p.returncode}, files {len(files)}"
        payload = json.loads(files[0].read_text())
        return payload.get("args"), "ok"

    def g_transport(args_after):
        if args_after is None:
            return False, "transport failed"
        v0 = job0["args"][job0["args"].index(JOB_ARG) + 1]
        if JOB_ARG not in args_after:
            return False, f"{JOB_ARG} lost in transport"
        v1 = args_after[args_after.index(JOB_ARG) + 1]
        return (args_after == job0["args"] and v1 == v0,
                f"{src_note}: args list and the {len(v0)}-byte delivery {'identical' if v1 == v0 else 'CHANGED'} after the job-file heredoc")

    args_after, note = transport(job)
    gate("G4.transport_bytes", *g_transport(args_after))
    argv_worker = remap(args_after or job0["args"], r_on)     # distributed_worker.py:343: [python, -u, script] + args
    pr = run_runner(r_on, argv_worker, "parse_only", parse_only=True)
    v0 = job0["args"][job0["args"].index(JOB_ARG) + 1]
    got = (pr.get("parsed") or {}).get("scorer_config_json")
    gate("G4.transport_worker_parses", pr.get("rc") == 0 and got == v0,
         f"worker argparse rc {pr.get('rc')}; parsed value {'== the delivered string' if got == v0 else repr(got)[:80]}; "
         f"{(pr.get('stderr') or '').strip().splitlines()[-1:] }")
    am, _ = transport(job, mutant="RM_transport_reencode")
    okm, detm = g_transport(am)
    mutant_row("RM_transport_reencode", "the delivery is re-encoded on the way (other bytes, same values)",
               "G4.transport_bytes", True, not okm, detm)

    # ---------------- check 5: refusals
    def gen_case(name, params_c=None, pin_c=None, config_raw=None, extra=None, keyword="", tree_src=REPO,
                 overrides=None):
        r = build_tree(tree_src, T / f"ref_{name}", overrides)
        place_inputs(r, fx, params=params_c, pin=pin_c, config_raw=config_raw)
        p = run_gen(r, extra if extra is not None else ["--config", "optimal_scorer_config.json", APPLY_FLAG, "on"])
        return p, r

    other_npz = fx / "other_survivors.npz"
    p_missing_key = {k: v for k, v in params.items() if k != "temporal_num_windows"}
    p_string = dict(params, temporal_window_size="abc")
    pin_edit = dict(pin, study_name="edited_after_signing")
    pin_wrong_sha = make_pin(params, npz, space, config_sha="0" * 64)
    edited_cfg = dict(params, residue_mod_2=98)
    GEN_CASES = [
        ("no_pin", dict(params_c=params, pin_c=None), "pin"),
        ("no_config", dict(params_c=None, pin_c=None), "config"),
        ("pin_edited", dict(params_c=params, pin_c=pin_edit), "digest"),
        ("pin_wrong_config_sha", dict(params_c=params, pin_c=pin_wrong_sha), "config_sha256"),
        ("config_edited_after_pin", dict(params_c=edited_cfg, pin_c=pin), "config_sha256"),
        ("pin_other_npz", dict(params_c=params, pin_c=make_pin(params, other_npz, space)), "npz"),
        ("config_missing_key", dict(params_c=p_missing_key,
                                    pin_c=make_pin(p_missing_key, npz, space)), "missing"),
        ("value_not_a_number", dict(params_c=p_string, pin_c=make_pin(p_string, npz, space)), "temporal_window_size"),
    ]
    gen_ok = gate("G5.positive_control (good pin accepted)", pon.returncode == 0 and bool(jobs_of(r_on)),
                  f"rc {pon.returncode}: {(pon.stdout + pon.stderr).strip().splitlines()[-1:] }")
    gen_case_args = {}
    for name, kw, keyword in GEN_CASES:
        p, r = gen_case(name, **kw)
        gen_case_args[name] = (kw, keyword)
        ok, det = g_refused(p, r, keyword)
        gate(f"G5.gen_refuses {name}", ok and gen_ok, det)
    p, r = gen_case("bad_mode", params_c=params, pin_c=pin,
                    extra=["--config", "optimal_scorer_config.json", APPLY_FLAG, "bogus"])
    low = (p.stdout + p.stderr).lower()
    gate("G5.gen_refuses bad_mode", p.returncode != 0 and "invalid choice" in low and "bogus" in low
         and not (r / "scoring_jobs.json").exists(), f"rc {p.returncode}: {low.strip().splitlines()[-1:]}")

    # worker refusals: a good chunk, a bad delivery
    good = dict(applied7)
    good["config_sha256"] = sha_bytes(config_bytes(params))
    WORKER_CASES = [
        ("equal_moduli", dict(good, residue_mod_2=good["residue_mod_1"]), "distinct"),
        ("missing_key", {k: v for k, v in good.items() if k != "max_offset"}, "max_offset"),
        ("extra_key", dict(good, hidden_layers="128_64"), "keys"),
        ("not_json", "{residue_mod_1: 7", "json"),
        ("nan_threshold", dict(good, min_confidence_threshold=float("nan")), "min_confidence_threshold"),
    ]
    base_job = (jobs_of(r_new0) or [None])[0]

    def worker_case(name, value, tree_src=REPO, overrides=None):
        r = build_tree(tree_src, T / f"wref_{name}", overrides)
        place_inputs(r, fx, params=params, pin=pin)
        run_gen(r)
        j = (jobs_of(r) or [None])[0]
        if j is None:
            return {"rc": None, "stdout": "", "stderr": "no job"}, r, None
        argv = remap(j["args"], r)
        outf = Path(argv[argv.index("--output-file") + 1])
        v = value if isinstance(value, str) else json.dumps(value, sort_keys=True, separators=(",", ":"))
        res = run_runner(r, argv + [JOB_ARG, v], f"wref_{name}")
        return res, r, outf

    pos = run_runner(r_on, remap((jobs_of(r_on) or [{"args": []}])[0]["args"], r_on), "positive_control") \
        if jobs_of(r_on) else {"rc": None}
    w_ok = gate("G5.worker_positive_control (good delivery accepted)", pos.get("rc") == 0,
                f"rc {pos.get('rc')}")
    for name, value, keyword in WORKER_CASES:
        res, r, outf = worker_case(name, value)
        ok, det = g_refused(res, r, keyword, scored_out=outf or (r / "none"))
        gate(f"G5.worker_refuses {name}", ok and w_ok, det)

    # ---------------- check 6: Step 5 records; Step 5 refusals
    s5in_on = out / "s5in_on" / S5_NAME
    s5in_on.parent.mkdir()
    s5in_on.write_text(json.dumps(rows_on))
    write_step3_record(s5in_on)          # [item 4c] Step 5 on needs the Step 3 binding record
    cfg_on = r_on / "optimal_scorer_config.json"
    p6, side_on = run_step5(r_on, out / "s5_new_on", s5in_on, [APPLY_FLAG, "on", STEP5_CONFIG_FLAG, str(cfg_on)])
    gate("G6.step5_records", *g_step5_record(p6, side_on, side_n, params, pin))

    mixed = json.loads(json.dumps(rows_on))
    for rr in mixed[: len(mixed) // 2]:
        rr.setdefault("metadata", {})[ROW_KEY] = {"config_sha256": "f" * 64, "applied": True}
    s5_mixed = out / "s5in_mixed" / S5_NAME
    s5_mixed.parent.mkdir()
    s5_mixed.write_text(json.dumps(mixed))
    nopin_dir = out / "s5_nopin_cfg"
    nopin_dir.mkdir()
    (nopin_dir / "optimal_scorer_config.json").write_bytes(config_bytes(params))
    other = json.loads(json.dumps(rows_on))
    for rr in other:
        rr.setdefault("metadata", {})[ROW_KEY] = {"config_sha256": "f" * 64, "applied": True}
    s5_other = out / "s5in_other" / S5_NAME
    s5_other.parent.mkdir()
    s5_other.write_text(json.dumps(other))
    half = json.loads(json.dumps(rows_on))
    for rr in half[len(half) // 2:]:
        rr["metadata"].pop(ROW_KEY)
    s5_half = out / "s5in_half" / S5_NAME
    s5_half.parent.mkdir()
    s5_half.write_text(json.dumps(half))
    # [fix B1] rows_mixed (two configs) now names its own reason, before the pin compare
    S5_CASES = [("rows_unstamped", s5in_off, cfg_on, "not from step 2 config"),
                ("rows_mixed", s5_mixed, cfg_on, KW_TWO_CONFIGS),
                ("rows_other_config", s5_other, cfg_on, "not from step 2 config"),
                ("rows_half_stamped", s5_half, cfg_on, KW_MIX),
                ("no_pin", s5in_on, nopin_dir / "optimal_scorer_config.json", "pin")]
    s5_ok = p6.returncode == 0
    for name, rows_f, cfg, keyword in S5_CASES:
        d = out / f"s5_ref_{name}"
        p, _ = run_step5(r_on, d, rows_f, [APPLY_FLAG, "on", STEP5_CONFIG_FLAG, str(cfg)])
        ok, det = g_step5_refused(p, d, keyword)
        gate(f"G5.step5_refuses {name}", ok and s5_ok, det)

    # [fix B1] Step 5 with --step2-apply off (no flag = the default, and the flag given)
    S5_OFF_CASES = [("stamped_one_config", s5in_on, KW_OFF_STAMPED, []),
                    ("stamped_one_config_flag", s5in_on, KW_OFF_STAMPED, [APPLY_FLAG, "off"]),
                    ("two_configs", s5_mixed, KW_TWO_CONFIGS, []),
                    ("half_stamped", s5_half, KW_MIX, [])]
    for name, rows_f, keyword, extra in S5_OFF_CASES:
        d = out / f"s5_offref_{name}"
        p, _ = run_step5(r_on, d, rows_f, extra)
        ok, det = g_step5_refused(p, d, keyword)
        gate(f"G5.step5_off_refuses {name}", ok and s5_ok, det)

    # ---------------- check 7: Step 6 schema_check fail refuses renamed columns (LL-1, landed)
    import models.feature_manifest as fm
    names_off = sorted((rows_off[0]["features"] if rows_off else {}).keys())
    if rows_on:
        rows6, note6 = rows_on, "item-4 on rows"
    else:
        rows6 = []
        for r0 in rows_off:
            f = {}
            for k, v in r0["features"].items():
                for m_old, m_new in zip(DEFAULT_MODS, sorted((params["residue_mod_1"], params["residue_mod_2"],
                                                              params["residue_mod_3"]))):
                    if k.startswith(f"residue_{m_old}_"):
                        k = k.replace(f"residue_{m_old}_", f"residue_{m_new}_", 1)
                        break
                f[k] = v
            rows6.append({"seed": r0["seed"], "features": f})
        note6 = "off rows with residue_* renamed (no item-4 rows available)"

    def step6(mode, rows):
        try:
            fm.check_rows_against_schema(names_off, fm.schema_hash(names_off), rows, mode=mode)
            return False, "accepted"
        except fm.ManifestError as e:
            return True, str(e)[:200]
    ok_fail, det_fail = step6("fail", rows6)
    ok_ctrl, _ = step6("fail", rows_off)
    gate("G7.step6_schema_check_fail_refuses_renamed", bool(names_off) and ok_fail and not ok_ctrl,
         f"{note6}: fail mode {'refuses' if ok_fail else 'ACCEPTS'}; matching rows "
         f"{'refused (BAD)' if ok_ctrl else 'accepted'}: {det_fail}")
    ok_warn, _ = step6("warn", rows6)
    mutant_row("CFG_schema_check_warn", "Step 6 run with schema_check warn instead of fail",
               "G7.step6_schema_check_fail_refuses_renamed", True, not ok_warn,
               "warn accepts the renamed rows (gate red)" if not ok_warn else "warn also refused")

    # ---------------- check 8: mutants
    # RM_off_applies: the worker off run with every default scorer forced to the Step 2 settings
    rm_rows, rm_res = run_worker_jobs(r_new0, which=1, mutant="RM_off_applies", applied=applied7)
    calls = sum(x.get("calls", 0) for x in rm_res)
    okm, detm = g_rows_identical(rows_base[:CHUNK], rm_rows)
    mutant_row("RM_off_applies", "off run silently uses the Step 2 settings", "G1.worker_off_identical",
               True if calls > 0 else None, calls > 0 and not okm, f"calls={calls}: {detm}")

    # [fix 2] RM_preload_hostwide: the OLD behaviour, preload staged in the shared host-wide base
    # (ramdisk_preload.sh:20) instead of the run tree's own dir. The host-wide base is played
    # by a stand-in dir under --out, laid out like /dev/shm/prng today (prng/ + empty step3/);
    # the real /dev/shm is never the target (shm_refuse). Gate: the Z.shm_unchanged check.
    hw = T / "hostwide_standin" / "prng"
    (hw / "step3").mkdir(parents=True)
    hw0 = shm_snapshot(hw)
    r_hw = new_run("shell_hostwide_mutant", params=params, pin=pin)
    p_hw = run_shell(r_hw, preload_base=hw)
    ok_hw, det_hw = g_shm_unchanged(hw0, shm_snapshot(hw), "stand-in")
    ran = p_hw.returncode == 0 and (r_hw / "scoring_jobs.json").is_file()
    mutant_row("RM_preload_hostwide", "shell preload writes the shared host-wide ramdisk (old behaviour)",
               "Z.shm_unchanged", True if ran else None, ran and not ok_hw,
               f"shell rc {p_hw.returncode}; {det_hw}")
    # [fix 2] RM_shm_mtime_only: a write that keeps names and sizes (same bytes rewritten) must
    # still be seen: one file's mtime moved by 1 s
    st = T / "snap_standin"
    st.mkdir()
    (st / "x.npz").write_bytes(b"abc")
    st0 = shm_snapshot(st)
    m = (st / "x.npz").stat().st_mtime_ns
    os.utime(st / "x.npz", ns=(m + 10**9, m + 10**9))
    ok_st, det_st = g_shm_unchanged(st0, shm_snapshot(st), "stand-in")
    mutant_row("RM_shm_mtime_only", "same names and sizes, one mtime changed", "Z.shm_unchanged",
               True, not ok_st, det_st)

    MD = T / "mutants"
    for mid, rel, old, new, what, target in CODE_MUTANTS:
        tree, how = mutant_tree(REPO, MD / f"{mid}_src", rel, old, new)
        if tree is None:
            mutant_row(mid, what, target, None, False, f"{rel}: {how} (code not landed or text changed)")
            continue
        try:
            killed, det = run_code_mutant(mid, tree, fx, params, pin, space, npz, other_npz,
                                          rows_base, rows_off, side_n, r_base, s_base, gen_case_args,
                                          p_missing_key, good, T / f"m_{mid}", out)
        except Exception as e:                                   # noqa: BLE001
            killed, det = False, f"harness error {type(e).__name__}: {e}"
        mutant_row(mid, what, target, True, killed, f"{how}; {det}")

    # ---------------- check 9: C1/C2 suites (ported from 930fa8b)
    if not a.skip_c1c2:
        for gname, suite in (("G9.c1_suite", "tests/test_step2_launcher_c1.py"),
                             ("G9.c2_suite", "tests/test_step2_worker_c2.py")):
            f = REPO / suite
            if not f.is_file():
                gate(gname, False, f"{suite} absent (C1/C2 not ported to this tree)")
                continue
            p = subprocess.run([sys.executable, "-B", "-u", str(f)], cwd=REPO, capture_output=True, text=True,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES="",
                                        STEP2_TEST_BASE=a.baseline_rev), timeout=3600)
            (out / f"{Path(suite).stem}.log").write_text(p.stdout + "\n--- stderr\n" + p.stderr)
            gate(gname, p.returncode == 0, f"rc {p.returncode}; {(p.stdout.strip().splitlines() or [''])[-1][:200]}")

    # ---------------- Z: the worktree is untouched
    status1 = subprocess.run(["git", "-C", a.git_root, "status", "--porcelain"], capture_output=True,
                             text=True).stdout
    gate("Z.worktree_unchanged", status0 == status1,
         "git status --porcelain same before and after" if status0 == status1 else
         f"new entries: {sorted(set(status1.splitlines()) - set(status0.splitlines()))[:6]}")

    # ---------------- Z: the host-wide ramdisk is untouched (whole suite, C1/C2 children included)
    gate("Z.shm_unchanged", *g_shm_unchanged(shm0, shm_snapshot(HOSTWIDE_SHM), HOSTWIDE_SHM))

    n_fail = sum(1 for r in RESULTS if not r["ok"])
    summary = {"gates": len(RESULTS), "failed": n_fail, "seconds": round(time.time() - t0, 1),
               "baseline_rev": a.baseline_rev, "results": RESULTS, "mutants": MUTANT_ROWS,
               "fixture": {"config": FX_CONFIG.name, "config_sha256": sha_bytes(config_bytes(params)),
                           "seeds": N_SEEDS, "planted": len(info["planted"]), "train": N_TRAIN,
                           "holdout": N_HOLD, "npz_sha256": sha_file(npz)}}
    (out / "results.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print("\nMUTANT TABLE")
    for m in MUTANT_ROWS:
        print(f"  {m['mutant']:28s} {m['status']:9s} -> {m['target_gate']}")
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} gates pass; {round(time.time() - t0)} s; results {out / 'results.json'}")
    if not a.keep:
        shutil.rmtree(out / "trees", ignore_errors=True)
        shutil.rmtree(out / "baseline_src", ignore_errors=True)
    return 0 if n_fail == 0 else 1


def run_code_mutant(mid, tree, fx, params, pin, space, npz, other_npz, rows_base, rows_off, side_off,
                    r_base, s_base, gen_case_args, p_missing_key, good, work: Path, out: Path):
    """Run the stages the mutant's target gate needs, in a run tree built from the mutant
    source; return (killed, detail). killed = the target gate FAILS."""
    work.mkdir(parents=True)

    def run_from(name, **inputs):
        r = build_tree(tree, work / name)
        place_inputs(r, fx, **inputs)
        return r
    on_args = ["--config", "optimal_scorer_config.json", APPLY_FLAG, "on"]
    if mid == "CM_gen_off_leaks":
        r = run_from("off", params=params, pin=pin)
        run_gen(r)
        ok, det = g_gen_identical(r_base, r)
        return not ok, det
    if mid == "CM_shell_off_leaks":
        r = run_from("shell_off", params=params, pin=pin)
        run_shell(r)
        ok, det = g_gen_identical(s_base, r)
        return not ok, det
    if mid == "CM_shell_drops_flag":
        r = run_from("shell_on", params=params, pin=pin)
        run_shell(r, [APPLY_FLAG, "on"])
        ok, det = g_delivers(r, params)
        return not ok, det
    if mid in ("CM_gen_drops_arg", "CM_worker_ignores_config", "CM_worker_no_stamp", "CM_label_uses_applied",
               "CM_label_uses_applied_fallback"):
        r = run_from("on", params=params, pin=pin)
        run_gen(r, on_args)
        fb = mid.endswith("_fallback")
        rows, _ = run_worker_jobs(r, which=1, force_fallback=fb)
        if fb:
            r0 = run_from("off_fb", params=params, pin=pin)
            run_gen(r0)
            rows_off, _ = run_worker_jobs(r0, which=1, force_fallback=True)
        off1 = [x for x in rows_off if x["seed"] in {y["seed"] for y in rows}]
        if mid == "CM_gen_drops_arg":
            ok1, d1 = g_delivers(r, params)
            ok2, d2 = g_uses_settings(rows, off1, params)
            return (not ok1) and (not ok2), f"delivers: {d1} | uses: {d2}"
        if mid == "CM_worker_ignores_config":
            ok, det = g_uses_settings(rows, off1, params)
        elif mid == "CM_worker_no_stamp":
            ok, det = g_stamped(rows, off1, params)
        else:
            ok, det = g_label(rows, off1)
        return not ok, det
    if mid in ("CM_no_npz_check", "CM_no_config_sha_check", "CM_no_digest_check", "CM_no_key_check"):
        case = {"CM_no_npz_check": "pin_other_npz", "CM_no_config_sha_check": "pin_wrong_config_sha",
                "CM_no_digest_check": "pin_edited", "CM_no_key_check": "config_missing_key"}[mid]
        kw, keyword = gen_case_args[case]
        r = run_from(f"ref_{case}", params=kw["params_c"], pin=kw["pin_c"])
        p = run_gen(r, on_args)
        ok, det = g_refused(p, r, keyword)
        return not ok, f"case {case}: {det}"
    if mid in ("CM_no_distinct_check", "CM_worker_no_parse_check"):
        value = dict(good, residue_mod_2=good["residue_mod_1"]) if mid == "CM_no_distinct_check" else \
            {k: v for k, v in good.items() if k != "max_offset"}
        keyword = "distinct" if mid == "CM_no_distinct_check" else "max_offset"
        r = run_from("wref", params=params, pin=pin)
        run_gen(r)
        j = (jobs_of(r) or [None])[0]
        if j is None:
            return False, "no job generated"
        argv = remap(j["args"], r)
        outf = Path(argv[argv.index("--output-file") + 1])
        res = run_runner(r, argv + [JOB_ARG, json.dumps(value, sort_keys=True, separators=(",", ":"))], "m")
        ok, det = g_refused(res, r, keyword, scored_out=outf)
        return not ok, det
    if mid in ("CM_s5_no_stamp_scan", "CM_s5_off_accepts_stamped", "CM_s5_no_two_config_check",
               "CM_s5_no_mix_check", "CM_s5_off_prints"):
        r = run_from("s5tree", params=params, pin=pin)
        cfg = r / "optimal_scorer_config.json"
        if mid == "CM_s5_off_prints":
            d = work / "s5"
            p, _ = run_step5(r, d, out / "s5in_off" / S5_NAME)
            pb = SimpleNamespace(**json.loads((out / "s5_base_off" / "proc.json").read_text()))
            ok, det = g_step5_off_log(pb, p, out / "s5_base_off", d)
            return not ok, det
        cases = {"CM_s5_no_stamp_scan": [("s5in_on", KW_OFF_STAMPED, [])],
                 "CM_s5_off_accepts_stamped": [("s5in_on", KW_OFF_STAMPED, [])],
                 "CM_s5_no_two_config_check": [("s5in_mixed", KW_TWO_CONFIGS, []),
                                               ("s5in_mixed", KW_TWO_CONFIGS, ["on"])],
                 "CM_s5_no_mix_check": [("s5in_half", KW_MIX, []), ("s5in_half", KW_MIX, ["on"])]}[mid]
        dets, all_red = [], True
        for i, (src_dir, keyword, mode) in enumerate(cases):
            d = work / f"s5_{i}"
            extra = [APPLY_FLAG, "on", STEP5_CONFIG_FLAG, str(cfg)] if mode else []
            p, _ = run_step5(r, d, out / src_dir / S5_NAME, extra)
            ok, det = g_step5_refused(p, d, keyword)
            all_red = all_red and not ok
            dets.append(f"{'on' if mode else 'off'}: {det}")
        return all_red, " | ".join(dets)
    if mid in ("CM_step5_off_checks", "CM_step5_no_row_check", "CM_step5_no_record"):
        r = run_from("s5tree", params=params, pin=pin)
        cfg = r / "optimal_scorer_config.json"
        if mid == "CM_step5_off_checks":
            p, side = run_step5(r, work / "s5", out / "s5in_off" / S5_NAME)
            ok, det = g_step5_off(side_off, side) if side else (False, f"rc {p.returncode}, no sidecar")
            return not ok, det
        if mid == "CM_step5_no_row_check":
            d = work / "s5"
            p, _ = run_step5(r, d, out / "s5in_other" / S5_NAME, [APPLY_FLAG, "on", STEP5_CONFIG_FLAG, str(cfg)])
            ok, det = g_step5_refused(p, d, "not from step 2 config")
            return not ok, det
        p, side = run_step5(r, work / "s5", out / "s5in_on" / S5_NAME, [APPLY_FLAG, "on", STEP5_CONFIG_FLAG, str(cfg)])
        ok, det = g_step5_record(p, side, side_off, params, pin)
        return not ok, det
    return False, "no runner for this mutant"


if __name__ == "__main__":
    sys.exit(main())
