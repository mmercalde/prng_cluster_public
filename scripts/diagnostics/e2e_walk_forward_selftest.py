#!/usr/bin/env python3
"""
scripts/diagnostics/e2e_walk_forward_selftest.py -- self-test for e2e_walk_forward.py and the
shim's --target-field. CPU only, SYNTHETIC FIXTURE ONLY (no run H row is read). Everything is
written under <worktree>/data/e2e_wf_selftest_<stamp>/.

    ~/venvs/torch/bin/python3 -B scripts/diagnostics/e2e_walk_forward_selftest.py

Pins: the vote harness and the grader run from sha-verified SNAPSHOTS made at test start (their
agents edit them in place); the driver refuses if a pinned file changes during a run.

Gates:
  W1  full run on the fixture (360 rows, sieve end 20, L = 40, ~40-draw blocks), origins 1-3,
      lightgbm + xgboost, pools 20 and 60, sessions midday / evening / pooled, model choice
      prev_block_rank: rc 0; 54 table rows; DEVELOPMENT on every driver output and per-draw row;
      grader DEVELOPMENT marker everywhere; L1-L6 ok; train [0, b_i - L) and labels
      [b_i - L, b_i) (the train end moves); range starts at the earliest workable origin; cuts
      on date changes; origin 1 chooses by cv, origins 2-3 by the previous graded block; winner
      and every family frozen read-only before the first vote; counts per session view, pooled
      = midday + evening; rank re-derived independently
  W2  LEAK (perturbation): every draw at or after b_2 replaced; origins 1 and 2 identical in
      every field upstream of the grade (17 for origin 2), outcomes differ
  W2m three leaking mutants with runtime checks off; the W2 comparison sees each one
  W3  runtime checks, one mutant each: L1, L3, L4 (choice from the current block; vote with no
      frozen winner), L5, L6, counted mode refused by the grader (R22), table completeness,
      driver/grader rank mismatch
  W4  refusals (exit 2, nothing created)
  W5  resume: every step skipped after verification, same table
  W6  Step 5 target setting through the shim
  W8  ranker arms (ADDENDUM_2): exact groups (each survivor's vote = the vote harness's own pool, row
      for row, at every label draw), planted good survivors ranked on top for all four objectives,
      bounded sizes, label sha refusal, driver integration (L7, frozen, voted, graded), mutants
      relevance_shift and ranker_label_shift
  W9  grader R24 rank on every grade (equal to the driver's with ordering off); full-vote
      value ordering plumbing; the selfplay_window interface
  W10 pipeline switches (owner, TASK_LAND_WF_VOTE_20261125_ADDENDUM_1): for LL-1, LL-2 and LL-3,
      (a) the capability check refuses each switch on pipeline files that lack it (git show of
      --caps-without-rev, default 50cd683, pinned), naming the switch and the file; (b) non-vacuity: the
      same requests pass on files that have it (--caps-with-root, default this tree when it has
      all three switches, else the e2e-map worktree);
      (c) the driver on THIS tree: refuses (exit 2, nothing created, switch and file named) when
      this tree lacks the switch, and records it as applied (--plan-only) when it has it;
      (d) the Step 3 harness run directly with --per-seed-sieve-features on refuses before its
      out-dir exists when this tree lacks LL-2
  W11 run H wrappers (lead ADDENDUM_4 Fix 1, Beta X-E2E-WF-VOTE R1 Q1): the REAL runH_commands
      scripts, in a tree built from this one whose Step 3 pipeline files lack LL-2 (git show of
      --caps-without-rev): 01_sieve_on exits non-zero having created no log, no .time file, no
      out-dir and no launch; non-vacuity: the same script in a tree whose files have LL-2
      (--caps-with-root) passes the preflight and reaches the launch; 00, 02, 03 launch on the
      files without LL-2. `taskset` is a stub that records its call, so nothing heavy runs.
      Needs the run H inputs under ~/skipsw_run_thr3030 (read only).
  W12 passthroughs (ADDENDUM_4 Fixes 2-3, Beta Q1/Q2): abbreviations refused by the driver
      (--per-seed-sieve-f on) and by the Step 3 harness and shim parsers; driver-set options
      refused in --opt VALUE and --opt=VALUE form (--survivors=PATH, --k-folds 2, --k-folds=2,
      --trials=3 via --nn-args, --out-dir via Step 3); --check-only writes nothing; Beta's
      regression: through the real shim and main's own optimizer parser body, a holdout_hits run
      reads the derived file (target 2, not the source's 0.045) with the declared folds, and a
      trailing --survivors=SRC is refused by the shim; one mutant per guard
  W13 LL-3 family scope (lead TASK_LL_SWITCHES_ADDENDUM_2 Fix 2, Beta X-LL-SWITCHES R1 Q2): the
      record is per family (dead via --step5-extra-args for lightgbm, global via --nn-args for
      neural_net; --plan-only); an empty LL-3 value ('' or ',') refuses before any write; after
      training each family's sidecar holds the recorded selection (W1 with none, a real run with
      dead), and a sidecar that differs fails the run with exit 6; one mutant per guard
  W7  no-write: the main tree's git status (ignored entries included; lines under docs/, which
      other sessions edit, recorded and not gated) and its write targets (by content) unchanged,
      no new __pycache__ in the main tree or the vote and grader worktrees, pinned files unchanged
  G   two arms (item 7 Lane 1 U1, PLAN_ITEM7_v3 §C Lane 1): G01 control (no --arms-file: the
      driver's outputs equal those of the driver at 04582e3, same path, normalised as g01_compare
      states; mutant default_arms_injected), G02-G06, G07 (a)-(c), G08 (a)-(d) and the declared
      distinct-k rule, G09, G10 (the gate's read of arms_result.json, forgeries refused), G29
      (a)-(b); refusals before any write; the gate hooks call site (absent module refuses). Driver
      runs go side by side (--g-workers). The refusal and mutant runs use the fixture stub
      tests/fixtures/wf_gate/u1/gate_hooks_stub.py.txt (marked test_stub in every output); the
      main two-arm run R0 uses the REAL hooks of agents/walk_forward_gate.py (D13) unless
      --g-hooks stub is given (a tree without the gate lane's aliases; recorded in the summary,
      and the separate "G gate hooks" gate still checks the real module, so such a run is not
      evidence for the real hooks).
  Sections: --sections W,G (default both). Run as two lanes side by side:
      ... e2e_walk_forward_selftest.py --sections W   and   ... --sections G
"""
from __future__ import annotations

import sys as _sys
_sys.dont_write_bytecode = True

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
DRIVER = HERE / "e2e_walk_forward.py"
SHIM = HERE / "e2e_step5_shim.py"
MODULE5 = WT / "meta_prediction_optimizer_anti_overfit.py"
PY = sys.executable
VOTE = HERE / "e2e_vote_harness.py"     # this repo's copy (was the e2e-vote worktree)
GRADER = HERE / "e2e_grader.py"         # this repo's copy (was the e2e-grader worktree)
VCFG = WT / "prediction_generator_config.json"
MAIN = Path("~/distributed_prng_analysis").expanduser()
RESULTS = []


def gate(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ST3 = load(HERE / "e2e_step3_selftest.py", "e2e_step3_selftest")
WF = load(DRIVER, "e2e_walk_forward")


def git_status(root):
    return subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True,
                          text=True).stdout


# [s99f F6] W7 reads the main tree's status with ignored entries, so a write into an ignored path
# (data/, scoring_chunks/, ...) is seen too. Lines under docs/ are recorded, not gated: other
# sessions edit the main tree's docs/ while a selftest runs (READY_ITEM7_PORT §4.3 F6: LEDGER.md
# changed mid-run by another session), and no code this selftest runs writes there (the driver,
# builder, harness, shim, Steps 3/5, vote and grader name no main-tree docs/ path; the driver
# refuses any out-dir under the main tree, e2e_walk_forward.py FORBIDDEN). Everything else in the
# main tree stays gated, and so do the write targets below, by content identity.
MAIN_OTHER_SESSIONS = ("docs/",)
# Main-tree locations this run's tools write when misrouted (the Step 3 launcher's legacy outputs,
# e2e_step3_selftest.WATCHED; the Step 2 worker's result folder, e2e_step2_local.py WORKER_RESULT_REL;
# Step 5's default model folder; data/). Their files are fingerprinted (path, size, mtime_ns).
MAIN_WRITE_TARGETS = ("scoring_chunks", "full_scoring_results", "survivors_with_scores.json",
                      "scoring_jobs.json", "scorer_trial_results", "models", "data")


def git_status_all(root):
    """git status with ignored entries (collapsed per ignored folder), one line per entry."""
    return subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--ignored"],
                          capture_output=True, text=True).stdout


def status_split(text):
    """(gated lines, lines under MAIN_OTHER_SESSIONS) of a porcelain status text."""
    gated, other = set(), set()
    for ln in text.splitlines():
        path = ln[3:].strip('"')
        paths = path.split(" -> ")
        (other if all(p.startswith(MAIN_OTHER_SESSIONS) for p in paths) else gated).add(ln)
    return gated, other


def main_fingerprint(root, rels):
    out = {}
    for rel in rels:
        p = Path(root) / rel
        if not os.path.lexists(p):
            out[rel] = None
            continue
        items = [p] if not p.is_dir() or p.is_symlink() else [p] + sorted(p.rglob("*"))
        for q in items:
            try:
                st = q.lstat()
            except OSError:
                continue
            out[str(q.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return out


def pycaches(root):
    return sorted(str(p) for p in Path(root).rglob("__pycache__")
                  if "data" not in p.relative_to(root).parts)


class Ctx:
    pass


def snapshot_vote(dst: Path):
    """Frozen copy of the vote harness that keeps its repo-relative imports: a real copy of
    scripts/diagnostics/e2e_vote_harness.py (REPO_ROOT = parents[2] of the resolved file, so
    dst) plus read-only symlinks to the vote worktree's other top-level entries. Its agent
    may keep editing the harness in place; the test runs the snapshot, pinned."""
    src_root = VOTE.parents[2]
    (dst / "scripts" / "diagnostics").mkdir(parents=True)
    shutil.copyfile(VOTE, dst / "scripts" / "diagnostics" / VOTE.name)
    caps = VOTE.parent / "e2e_pipeline_caps.py"     # the harness's LL-1 check (ADDENDUM_2) sits beside it
    if caps.is_file():
        shutil.copyfile(caps, dst / "scripts" / "diagnostics" / caps.name)
    for e in src_root.iterdir():
        if e.name in ("scripts", "data", "docs", "logs", "tests", ".git", "__pycache__"):
            continue
        os.symlink(e, dst / e.name)
    return dst / "scripts" / "diagnostics" / VOTE.name


FX_FRAME = {"--sieve-window-end-index": "20", "--min-train-draws": "100", "--label-draws": "40",
            "--block-length": "40"}     # fixture: 360 rows -> range [140, 360), 6 blocks


def driver_args(C, fx, out, origins="1,2,3", families="lightgbm,xgboost", pools="20,60",
                sessions="midday,evening,pooled", choice="prev_block_rank", **over):
    d = {"--dataset": fx["dataset"], "--dataset-sha256": sha(fx["dataset"]), "--npz": fx["npz"],
         "--generation-digest": fx["digest"], "--scorer-config": fx["config"], **FX_FRAME,
         "--origins": origins, "--grade-sessions": sessions, "--model-choice": choice,
         "--pool-sizes": pools, "--families": families, "--trials": "2", "--k-folds": "3",
         "--step5-cuda": "hidden", "--step3-workers": "2", "--step3-chunk-size": "40",
         "--vote-harness": C.vote, "--vote-harness-sha256": C.vsha, "--grader": C.grader, "--grader-sha256": C.gsha,
         "--vote-config-sha256": C.csha, "--vote-workers": "2", "--grader-workers": "4",
         "--control-reps": "50", "--out-dir": out}
    d.update(over)
    argv = []
    for k, v in d.items():
        if v is None:
            continue
        argv += [k] if v is True else [k, str(v)]
    return argv


def run_driver(argv, mutant=None, shim_mutant=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("E2E_WF_MUTANT", None)
    env.pop("E2E_SHIM_MUTANT", None)
    if mutant:
        env["E2E_WF_MUTANT"] = mutant
    if shim_mutant:
        env["E2E_SHIM_MUTANT"] = shim_mutant
    t0 = time.time()
    p = subprocess.run([PY, "-B", str(DRIVER)] + [str(x) for x in argv], capture_output=True,
                       text=True, env=env)
    p.seconds = round(time.time() - t0, 1)
    return p


def perturbed_fixture(fx, d: Path, cut: int, seed=7):
    """Copy of the fixture whose draws at combined index >= cut are replaced."""
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    ds = json.load(open(fx["dataset"]))
    for t in range(cut, len(ds)):
        ds[t]["draw"] = int((ds[t]["draw"] + 1 + rng.integers(0, 998)) % 1000)
    (d / "daily3.json").write_text(json.dumps(ds, indent=2))
    hold = [r["draw"] for r in ds[fx["n_train"]:]]
    (d / "holdout_history.json").write_text(json.dumps(hold, indent=2))
    for n in ("train_history.json", "optimal_scorer_config.json"):
        shutil.copyfile(Path(fx["dir"]) / n, d / n)
    shutil.copyfile(fx["npz"], d / "survivors.npz")
    return {"dir": d, "npz": d / "survivors.npz", "digest": fx["digest"], "train": d / "train_history.json",
            "hold": d / "holdout_history.json", "dataset": d / "daily3.json",
            "config": d / "optimal_scorer_config.json", "n_train": fx["n_train"]}


def fp_step3(out: Path, i: int):
    o = out / f"origin_{i}"
    s3 = ST3.strip_ts(json.load(open(o / "step3" / "survivors_with_scores.json")))  # metadata.timestamp = run time
    return {"label_block": sha(o / "copy" / "label_block_history.json"),
            "train_history": sha(o / "copy" / "train_history.json"),
            "step3_survivors": hashlib.sha256(json.dumps(s3, sort_keys=True).encode()).hexdigest()}


def fingerprint(out: Path, i: int):
    """Everything upstream of the grade for origin i, plus the outcomes (separately)."""
    o = out / f"origin_{i}"
    rec = json.load(open(o / "origin_summary.json"))
    fp = fp_step3(out, i)
    for key, w in rec["step5"].items():
        fp[f"winner/{key}"] = (w["model_type"], w["checkpoint_sha256"], w["cv_score"], w["rule_used"],
                               json.dumps(w["choice_metric"], sort_keys=True))
        for fam, cv in w["cv_ranking"]:
            fp[f"cv/{key}/{fam}"] = cv
    for key, v in rec["leak_checks"]["L3_step5_inputs"].items():
        fp[f"step5_lottery/{key}"] = sha(v["lottery_data"])
    for fam_dir in sorted((o / "step5").glob("s*/*/models/reinforcement")):
        for f in sorted(fam_dir.glob("best_model.*")):
            if not f.name.endswith(".json"):
                fp[f"checkpoint/{fam_dir.parts[-4]}/{fam_dir.parts[-3]}"] = sha(f)
    fp["vote_history"] = rec["leak_checks"]["L5_vote_seal"]["history_sha256"]
    fp["vote_seal"] = rec["leak_checks"]["L5_vote_seal"]["seal_from"]
    for v in rec["votes"]:
        pools = [(json.loads(l)["target"]["combined_index"], json.loads(l)["pool"])
                 for l in open(Path(v["dir"]) / "pools.jsonl")]
        fp[f"pools/{v['arm_id']}"] = hashlib.sha256(json.dumps(pools).encode()).hexdigest()
    outcomes = [(json.loads(l)["combined_index"], json.loads(l).get("drawn"))
                for l in open(o / "per_draw_hits.jsonl")]
    return fp, outcomes


def diff_keys(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def all_json_label(out: Path):
    bad = []
    for p in out.rglob("*.json"):
        rel = p.relative_to(out).parts
        if any(x in ("copy", "step3", "step5", "vote", "grade", "frozen", "split") for x in rel[1:2]) and not p.name.endswith("DONE.json"):
            continue           # files written by the called tools; their stamps are checked separately
        if p.name.endswith(".partial") or "_env" in rel or (len(rel) > 1 and rel[1] == "winner"
                                                             and p.name != "WINNER.json"):
            continue
        try:
            obj = json.load(open(p))
        except Exception:
            bad.append(str(p))
            continue
        if isinstance(obj, dict) and obj.get("label") != "DEVELOPMENT":
            bad.append(str(p))
    return bad


# W10/W11/G19 "without" side: main at the commit before the LL-1/2/3 pipeline landing (full sha).
# Pinned, not HEAD: after that landing HEAD has the switches (lead TASK_LL_SWITCHES_ADDENDUM_1).
CAPS_WITHOUT_REV = "50cd6837abda2821277fc1cf6cc5f2d0e8f35a9a"
CAPS_FALLBACK_WITH_ROOT = Path("~/tfm_worktrees/e2e-map").expanduser()


def default_caps_with_root() -> Path:
    """The tree under test when its own pipeline files have all three switches; else the e2e-map
    worktree (the only tree with them before the LL landing)."""
    caps = load(HERE / "e2e_pipeline_caps.py", "e2e_pipeline_caps_default_root")
    c = caps.capabilities(WT)
    return WT if all(c[k]["present"] for k in ("LL-1", "LL-2", "LL-3")) else CAPS_FALLBACK_WITH_ROOT


CAPS_FILES = ["prediction_generator.py", "full_scoring_worker.py", "survivor_scorer.py",
              "meta_prediction_optimizer_anti_overfit.py", "models/feature_manifest.py"]


def w10_switches(C, fx, base, A, w1):
    caps = load(HERE / "e2e_pipeline_caps.py", "e2e_pipeline_caps")
    vc = json.load(open(VCFG))
    (vc.get("prediction", vc))["schema_check"] = "fail"
    vc1 = base / "w10_vote_config_ll1.json"
    vc1.write_text(json.dumps(vc, indent=2))
    REQ = {"LL-1": ({"schema_check": "fail"}, {"--vote-config": str(vc1), "--vote-config-sha256": sha(vc1)}),
           "LL-2": ({"--per-seed-sieve-features": "on"}, {"--step3-extra-args": "--per-seed-sieve-features on"}),
           "LL-3": ({"--exclude-feature-groups": "dead"},
                    {"--step5-extra-args": "--enable-diagnostics --exclude-feature-groups dead"})}
    # the "without" side: this tree's committed pipeline files at --caps-without-rev
    wo = base / "w10_without"
    for f in CAPS_FILES:
        g = subprocess.run(["git", "-C", str(WT), "show", f"{A.caps_without_rev}:{f}"], capture_output=True)
        if g.returncode == 0:
            (wo / f).parent.mkdir(parents=True, exist_ok=True)
            (wo / f).write_bytes(g.stdout)
    wi = Path(A.caps_with_root)
    cw, cwi, here = caps.capabilities(wo), caps.capabilities(wi), caps.capabilities(WT)
    for sw, (req, over) in REQ.items():
        gate(f"W10 precondition: {A.caps_without_rev[:12]} lacks {sw} and {wi} has it",
             not cw[sw]["present"] and cwi[sw]["present"],
             (f"without lacks {cw[sw]['lacks'][:1]}; with has it: {cwi[sw]['present']}" if not cw[sw]["present"]
              else f"PINNED REVISION {A.caps_without_rev} HAS {sw}: the refusal side would test nothing; "
                   f"pass --caps-without-rev a revision without it"))
        try:
            caps.check({sw: req}, {k: wo for k in REQ})
            ok, det = False, "no refusal"
        except caps.MissingSwitch as e:
            ok = sw in str(e) and any(str(wo / f) in str(e) for f in CAPS_FILES)
            det = str(e)[:160]
        gate(f"W10 {sw} missing: the check refuses, naming the switch and the file", ok, det)
        try:
            r = caps.check({sw: req}, {k: wi for k in REQ})
            ok, det = r[sw]["pipeline_has_switch"] and r[sw]["applied"] == req, f"applied {r[sw]['applied']}"
        except caps.MissingSwitch as e:
            ok, det = False, str(e)[:160]
        gate(f"W10 {sw} non-vacuity: the same request passes on {wi.name}'s files and is recorded applied", ok, det)
        out = base / f"w10_driver_{sw}"
        if not here[sw]["present"]:
            p = run_driver(driver_args(C, fx, out, origins="1", families="lightgbm", **over))
            ok = (p.returncode == 2 and "pipeline switch missing" in p.stderr and sw in p.stderr
                  and not out.exists())
            gate(f"W10 {sw} absent from this tree: the driver refuses before any write (exit 2, no out-dir)",
                 ok, f"rc {p.returncode}: {p.stderr.strip()[-160:]}")
        else:
            p = run_driver(driver_args(C, fx, out, origins="1", families="lightgbm", **over) + ["--plan-only"])
            rr = json.load(open(out / "run_record.json")) if (out / "run_record.json").exists() else {}
            # LL-3 is recorded per family (lead TASK_LL_SWITCHES_ADDENDUM_2 Fix 2)
            want = req if sw != "LL-3" else {"step5_extra_args (every family)": req,
                                             "nn_args (neural_net only)": {}, "per_family": {"lightgbm": req}}
            ok = p.returncode == 0 and rr.get("pipeline_switches", {}).get(sw, {}).get("applied") == want
            gate(f"W10 {sw} present in this tree: the driver plans it and records it applied",
                 ok, f"rc {p.returncode}: {rr.get('pipeline_switches', {}).get(sw)}")
    if not here["LL-2"]["present"]:
        out = base / "w10_harness_ll2"
        copy = w1 / "origin_1" / "copy"
        p = ST3.run_harness(copy, out, "--per-seed-sieve-features", "on")
        ok = p.returncode == 2 and "LL-2 switch" in p.stderr and not out.exists()
        gate("W10 LL-2 absent: the Step 3 harness run directly refuses before its out-dir exists",
             ok, f"rc {p.returncode}: {p.stderr.strip()[-160:]}")
    else:
        print("INFO  W10 this tree has LL-2: the direct-harness refusal case does not apply", flush=True)


def w13_ll3_family(C, fx, base, w1):
    """Lead TASK_LL_SWITCHES_ADDENDUM_2 Fix 2 (Beta X-LL-SWITCHES R1 Q2): the LL-3 record is per
    family, an empty LL-3 value refuses before any write, and after training each family's
    sidecar must hold the recorded selection or the run fails (exit 6)."""
    caps_here = load(HERE / "e2e_pipeline_caps.py", "e2e_pipeline_caps")
    if not caps_here.capabilities(WT)["LL-3"]["present"]:
        print("INFO  W13 this tree lacks LL-3: the family-scope cases do not apply", flush=True)
        return
    dead = {"--exclude-feature-groups": "dead"}
    glob = {"--exclude-feature-groups": "global"}
    fam_over = {"--families": "neural_net,lightgbm", "--vote-allow-gpu": True,
                "--step5-extra-args": "--enable-diagnostics --exclude-feature-groups dead",
                "--nn-args": "--exclude-feature-groups global"}
    want = {"step5_extra_args (every family)": dead, "nn_args (neural_net only)": glob,
            "per_family": {"neural_net": glob, "lightgbm": dead}}

    def plan(name, mutant=None, **over):
        out = base / f"w13_{name}"
        p = run_driver(driver_args(C, fx, out, origins="1", **over) + ["--plan-only"], mutant=mutant)
        rr = json.load(open(out / "run_record.json")) if (out / "run_record.json").exists() else {}
        return p, out, rr.get("pipeline_switches", {}).get("LL-3", {}).get("applied")

    p, out, got = plan("family_scope", **fam_over)
    gate("W13 LL-3 per family: dead via --step5-extra-args for lightgbm, global via --nn-args for neural_net",
         p.returncode == 0 and got == want, f"rc {p.returncode}: {got} {p.stderr.strip()[-160:]}")
    p, out, got = plan("family_scope_mut", mutant="ll3_flat_record", **fam_over)
    gate("W13 MUTANT ll3_flat_record (the old last-value record) killed", got != want,
         f"rc {p.returncode}: recorded {got}")
    for name, s5 in (("include_blank", "--enable-diagnostics --include-feature-groups ''"),
                     ("exclude_groups_comma", "--enable-diagnostics --exclude-feature-groups ,")):
        out = base / f"w13_{name}"
        p = run_driver(driver_args(C, fx, out, origins="1", families="lightgbm",
                                   **{"--step5-extra-args": s5}) + ["--plan-only"])
        gate(f"W13 empty LL-3 value refused before any write ({name}: exit 2, no out-dir)",
             p.returncode == 2 and "empty value" in p.stderr and not out.exists(),
             f"rc {p.returncode}: {p.stderr.strip()[-160:]}")
        out = base / f"w13_{name}_mut"
        p = run_driver(driver_args(C, fx, out, origins="1", families="lightgbm",
                                   **{"--step5-extra-args": s5}) + ["--plan-only"], mutant="ll3_empty_ignored")
        gate(f"W13 MUTANT ll3_empty_ignored killed ({name})",
             not (p.returncode == 2 and not out.exists()), f"rc {p.returncode}; out-dir exists {out.exists()}")
    # after training: the default run (W1) checked every family's sidecar holds no selection
    recs = [json.load(open(f)) for f in sorted(w1.glob("origin_*/origin_summary.json"))]
    chk = [v for r in recs for v in (r.get("switch_checks", {}).get("LL3_sidecar_selection") or {}).values()]
    gate("W13 W1 (no LL-3): every trained family's sidecar checked, no feature selection, all ok",
         bool(chk) and all(v["ok"] and v["expected"] is None and v["found"] is None for v in chk),
         f"{len(chk)} family sidecars checked in {len(recs)} origins")
    # a real run with LL-3 on: the sidecar holds the recorded selection
    run_kw = dict(origins="1", families="lightgbm", pools="20", sessions="midday", choice="cv",
                  **{"--step5-extra-args": "--enable-diagnostics --exclude-feature-groups dead"})
    out = base / "w13_run_dead"
    p = run_driver(driver_args(C, fx, out, **run_kw))
    r1 = out / "origin_1" / "origin_summary.json"
    sc = (json.load(open(r1)).get("switch_checks", {}).get("LL3_sidecar_selection") or {}) if r1.exists() else {}
    v = next(iter(sc.values()), {})
    gate("W13 LL-3 dead, real run: the trained sidecar holds the recorded selection (checked after training)",
         p.returncode == 0 and v.get("ok") and (v.get("found") or {}).get("exclude_groups") == ["dead"],
         f"rc {p.returncode}: {v} {p.stderr.strip()[-160:]}")
    out = base / "w13_run_dead_differs"
    p = run_driver(driver_args(C, fx, out, **run_kw), mutant="ll3_sidecar_differs")
    gate("W13 a sidecar that differs from the record fails the run (exit 6, SWITCH CHECK FAILED, family named)",
         p.returncode == 6 and "SWITCH CHECK FAILED" in (p.stdout + p.stderr) and "lightgbm" in (p.stdout + p.stderr),
         f"rc {p.returncode}: {(p.stdout + p.stderr).strip()[-200:]}")
    out = base / "w13_run_dead_differs_nocheck"
    p = run_driver(driver_args(C, fx, out, **run_kw), mutant="ll3_sidecar_differs+nocheck")
    gate("W13 MUTANT ll3_sidecar_differs+nocheck (check off) killed: the run then exits 0",
         p.returncode == 0, f"rc {p.returncode}")


RUNH_INPUTS = Path("~/skipsw_run_thr3030").expanduser()
WRAPPERS = ["00_base", "01_sieve_on", "02_target_hits", "03_rankers"]
STUB_PARSER = r"""
import ast, json, os, sys, importlib.util
M = os.environ["E2E_STUB_MODULE"]; OUT = os.environ["E2E_STUB_OUT"]
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("m5_for_stub", M)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
fn = next(n for n in ast.parse(open(M).read()).body if isinstance(n, ast.FunctionDef) and n.name == "main")
body = []
for st in fn.body:
    body.append(st)
    if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call) and getattr(st.value.func, "attr", "") == "parse_args":
        break
else:
    raise SystemExit("stub: no parse_args in main()")
body += ast.parse("__stub_out__ = vars(args)").body
mod = ast.Module(body=body, type_ignores=[]); ast.fix_missing_locations(mod)
g = dict(vars(m)); exec(compile(mod, M, "exec"), g)
a = g["__stub_out__"]
rows = json.load(open(a["survivors"]))
json.dump({"args": a, "holdout_quality_read": sorted({r.get("holdout_quality") for r in rows})},
          open(OUT, "w"), default=str)
"""


def wrapper_tree(dst: Path, fsw: bytes, ss: bytes) -> Path:
    """A tree like this one, with the given Step 3 pipeline files: scripts/diagnostics and the run H
    wrappers are real copies (the driver resolves its own tree from __file__); every other top-level
    entry is a read-only symlink into this tree."""
    (dst / "scripts" / "diagnostics").mkdir(parents=True)
    for f in HERE.iterdir():
        if f.is_file() and f.suffix == ".py":
            shutil.copyfile(f, dst / "scripts" / "diagnostics" / f.name)
    rc = dst / "docs" / "drafts" / "loop_v1" / "runH_commands"
    rc.mkdir(parents=True)
    for w in WRAPPERS:
        shutil.copyfile(WT / "docs/drafts/loop_v1/runH_commands" / f"{w}.sh", rc / f"{w}.sh")
    for e in WT.iterdir():
        if e.name in ("scripts", "docs", "data", "logs", ".git", "tests", "__pycache__",
                      "full_scoring_worker.py", "survivor_scorer.py"):
            continue
        os.symlink(e, dst / e.name)
    (dst / "full_scoring_worker.py").write_bytes(fsw)
    (dst / "survivor_scorer.py").write_bytes(ss)
    (dst / "data").mkdir()
    return dst


def run_wrapper(tree: Path, name: str, stub_dir: Path):
    mark = stub_dir / f"taskset_called_{tree.name}_{name}"
    (stub_dir / "taskset").write_text("#!/bin/bash\n" + 'echo "$@" > "$STUB_MARK"\nexit 0\n')
    (stub_dir / "taskset").chmod(0o755)
    env = dict(os.environ, CORES="0", W="1", STAGE="smoke", CUDA_VISIBLE_DEVICES="",
               PYTHONDONTWRITEBYTECODE="1", STUB_MARK=str(mark), PATH=f"{stub_dir}:{os.environ['PATH']}")
    p = subprocess.run(["bash", str(tree / "docs/drafts/loop_v1/runH_commands" / f"{name}.sh")],
                       capture_output=True, text=True, env=env, cwd=str(base_cwd()))
    if p.returncode == 0:              # the launch is backgrounded (nohup ... &): give the stub time
        t0 = time.time()
        while not mark.exists() and time.time() - t0 < 20:
            time.sleep(0.2)
    out = tree / "data" / f"e2e_runH_wf_{name}_smoke"
    files = {"log": (tree / "logs" / f"e2e_runH_wf_{name}_smoke.log").exists(),
             "logs_dir": (tree / "logs").exists(),
             "time": Path(str(out) + ".time").exists(), "out_dir": out.exists(), "launched": mark.exists()}
    return p, files


def base_cwd():
    return Path("/")


def w11_wrappers(base, A):
    if not (RUNH_INPUTS / "daily3.json").is_file():
        gate("W11 precondition: run H inputs present (read only)", False, f"{RUNH_INPUTS} missing")
        return
    stub = base / "w11_stub"
    stub.mkdir()
    get = lambda f: subprocess.run(["git", "-C", str(WT), "show", f"{A.caps_without_rev}:{f}"],
                                   capture_output=True).stdout
    wo = wrapper_tree(base / "w11_without", get("full_scoring_worker.py"), get("survivor_scorer.py"))
    wi_root = Path(A.caps_with_root)
    wi = wrapper_tree(base / "w11_with", (wi_root / "full_scoring_worker.py").read_bytes(),
                      (wi_root / "survivor_scorer.py").read_bytes())
    caps = load(HERE / "e2e_pipeline_caps.py", "e2e_pipeline_caps_w11")
    wo_has = caps.capabilities(wo)["LL-2"]["present"]
    gate("W11 precondition: the without-tree lacks LL-2 and the with-tree has it",
         not wo_has and caps.capabilities(wi)["LL-2"]["present"],
         f"without = {A.caps_without_rev[:12]}, with = {wi_root}" if not wo_has else
         f"PINNED REVISION {A.caps_without_rev} HAS LL-2: pass --caps-without-rev a revision without it")
    p, f = run_wrapper(wo, "01_sieve_on", stub)
    txt = p.stdout + p.stderr
    ok = (p.returncode != 0 and "PREFLIGHT REFUSED" in txt and "LL-2" in txt and "full_scoring_worker.py" in txt
          and not any(f.values()))
    gate("W11 01_sieve_on without LL-2: non-zero exit; no log, no .time, no out-dir, no logs/, no launch",
         ok, f"rc {p.returncode} {f} :: {txt.strip()[-220:]}")
    p, f = run_wrapper(wi, "01_sieve_on", stub)
    ok = p.returncode == 0 and "started" in p.stdout and f["launched"] and f["log"] and not f["out_dir"]
    gate("W11 non-vacuity: 01_sieve_on with LL-2 passes the same preflight and reaches the launch",
         ok, f"rc {p.returncode} {f} :: {(p.stdout + p.stderr).strip()[-220:]}")
    for w in ("00_base", "02_target_hits", "03_rankers"):
        p, f = run_wrapper(wo, w, stub)
        ok = p.returncode == 0 and "started" in p.stdout and f["launched"] and not f["out_dir"]
        gate(f"W11 {w} on the files without LL-2: preflight passes, launch reached",
             ok, f"rc {p.returncode} {f} :: {(p.stdout + p.stderr).strip()[-200:]}")


def w12_passthroughs(C, fx, base, w1):
    def refused(tag, over, want, mutant=None, check_only=True):
        out = base / f"w12_{tag}"
        argv = driver_args(C, fx, out, origins="1", families="lightgbm", **over) + (["--check-only"] if check_only else [])
        p = run_driver(argv, mutant=mutant)
        return (p.returncode == 2 and "passthrough refused" in p.stderr and want in p.stderr
                and not out.exists()), p, out
    cases = [
        ("abbrev_s3", {"--step3-extra-args": "--per-seed-sieve-f on"}, "abbreviation", "passthrough_abbrev_allowed"),
        ("surv_eq", {"--step5-extra-args": "--enable-diagnostics --survivors=/nonexistent/x.json"}, "--survivors",
         "passthrough_eq_form_ignored"),
        ("folds_sp", {"--step5-extra-args": "--enable-diagnostics --k-folds 2"}, "--k-folds",
         "passthrough_driver_set_ignored"),
        ("folds_eq", {"--step5-extra-args": "--enable-diagnostics --k-folds=2"}, "--k-folds", None),
        ("trials_nn", {"--nn-args": "--normalize-features --trials=3"}, "--trials", None),
        ("outdir_s3", {"--step3-extra-args": "--out-dir data/elsewhere"}, "--out-dir", None),
        ("unknown_s5", {"--step5-extra-args": "--enable-diagnostics --no-such-option"}, "not an option", None),
    ]
    for tag, over, want, mname in cases:
        ok, p, out = refused(tag, over, want)
        gate(f"W12 driver refuses {list(over.values())[0]!r} before any write (exit 2, names it)",
             ok, f"rc {p.returncode}: {p.stderr.strip()[-170:]}")
        if mname:
            okm, pm, _ = refused(tag + "_mut", over, want, mutant=mname)
            gate(f"W12 mutant {mname}: applied, ran, the refusal gate catches it (not refused under the mutant)",
                 not okm, f"rc {pm.returncode}: {(pm.stdout + pm.stderr).strip()[-140:]}")
    out = base / "w12_checkonly_ok"
    p = run_driver(driver_args(C, fx, out, origins="1", families="lightgbm") + ["--check-only"])
    gate("W12 non-vacuity: default passthroughs pass --check-only, which writes nothing",
         p.returncode == 0 and "PREFLIGHT OK" in p.stdout and not out.exists(), f"rc {p.returncode}: {p.stdout.strip()[-150:]}")
    # parsers a passthrough reaches: no abbreviations
    copy = w1 / "origin_1" / "copy"
    o3 = base / "w12_harness_abbrev"
    ph = ST3.run_harness(copy, o3, "--per-seed-sieve-f", "on")
    gate("W12 the Step 3 harness parser rejects --per-seed-sieve-f (allow_abbrev=False), nothing created",
         ph.returncode == 2 and "unrecognized arguments" in ph.stderr and not o3.exists(), f"rc {ph.returncode}: {ph.stderr.strip()[-120:]}")
    cap0 = base / "w12_shim_abbrev_cap"
    ps = subprocess.run([PY, "-B", str(SHIM), "--split-seed", "1", "--capture-dir", str(cap0), "--script", str(MODULE5),
                         "--target", "holdout_hits", "--", "--survivors", "x"], capture_output=True, text=True,
                        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    gate("W12 the shim parser rejects --target (abbreviation of --target-field), nothing created",
         ps.returncode == 2 and not cap0.exists(), f"rc {ps.returncode}: {ps.stderr.strip()[-120:]}")
    # Beta's regression gate: what the optimizer actually reads, through the real shim and main's parser body
    d = base / "w12_regress"; d.mkdir()
    src = d / "survivors_src.json"
    src.write_text(json.dumps([{"seed": i, "features": {"f1": float(i)}, "holdout_quality": 0.045, "holdout_hits": 2}
                               for i in range(6)]))
    stub = d / "optimizer_parser_stub.py"; stub.write_text(STUB_PARSER)
    def shim_run(tag, extra, smut=None):
        cap, res = d / f"cap_{tag}", d / f"parsed_{tag}.json"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
                   E2E_STUB_MODULE=str(MODULE5), E2E_STUB_OUT=str(res))
        env.pop("E2E_SHIM_MUTANT", None)
        if smut:
            env["E2E_SHIM_MUTANT"] = smut
        q = subprocess.run([PY, "-B", str(SHIM), "--split-seed", "1", "--capture-dir", str(cap), "--script", str(stub),
                            "--target-field", "holdout_hits", "--", "--survivors", str(src),
                            "--lottery-data", str(fx["train"]), "--model-type", "lightgbm", "--output-dir", str(d / "o"),
                            "--trials", "2", "--k-folds", "3"] + extra, capture_output=True, text=True, env=env)
        parsed = json.load(open(res)) if res.exists() else None
        summ = json.load(open(cap / "shim_summary.json")) if (cap / "shim_summary.json").exists() else {}
        return q, parsed, summ
    def regress_ok(q, parsed, summ):
        derived = (summ.get("target") or {}).get("derived_survivors")
        return (q.returncode == 0 and parsed is not None and parsed["args"]["survivors"] == derived
                and parsed["holdout_quality_read"] == [2] and int(parsed["args"]["k_folds"]) == 3)
    q, parsed, summ = shim_run("plain", [])
    gate("W12 regression: a holdout_hits run makes the optimizer read the derived file (target 2, not 0.045) "
         "with the declared 3 folds", regress_ok(q, parsed, summ),
         f"rc {q.returncode}; parsed {parsed and {k: parsed['args'].get(k) for k in ('survivors', 'k_folds')}} "
         f"read {parsed and parsed['holdout_quality_read']} {q.stderr.strip()[-150:]}")
    q, parsed, summ = shim_run("eq", [f"--survivors={src}"])
    gate("W12 regression: a trailing --survivors=SRC is refused by the shim before the optimizer runs",
         q.returncode != 0 and parsed is None and "refuse" in (q.stdout + q.stderr),
         f"rc {q.returncode}: {(q.stdout + q.stderr).strip()[-150:]}")
    q, parsed, summ = shim_run("eq_mut", [f"--survivors={src}"], smut="survivors_eq_allowed")
    killed = not (q.returncode != 0 and parsed is None) and not regress_ok(q, parsed, summ)
    gate("W12 mutant survivors_eq_allowed: applied, ran, killed (the optimizer reads the source file, "
         "target 0.045)", killed and parsed is not None and parsed["holdout_quality_read"] == [0.045],
         f"rc {q.returncode}; read {parsed and parsed['holdout_quality_read']}")


# ============================================================== G: two arms (item 7 U1) ====
# PLAN_ITEM7_v3_20261201.md §C Lane 1: G01 (control), G02-G06 (v2 text), G07, G08, G09, G10, G29.
# Driver runs go side by side (--g-workers); checks of pure functions run in-process.
U1_FIX = WT / "tests" / "fixtures" / "wf_gate" / "u1"
HOOKS_STUB = U1_FIX / "gate_hooks_stub.py.txt"
G01_BASE_REV = "04582e3"       # main, the commit Land 2 lands on: Land 1 in, item 7 not (s111a).
G01_START_REV = "75dc413"      # the HEAD this build started from (PLAN v3 G01 names 673bfad; the
                               # three files are byte-identical there and at 75dc413: checked in the run)
G01_LAND1_REV = "ccb1d75"      # Land 1: Step 5 refuses without --holdout-history, so a driver from
                               # before it cannot run on this tree. The only commit between
                               # G01_START_REV and G01_BASE_REV that touches the three files: checked in the run
G_FILES = ["e2e_walk_forward.py", "e2e_step3_harness.py", "e2e_step5_shim.py"]
STEP2_PARAMS = {"residue_mod_1": 7, "residue_mod_2": 60, "residue_mod_3": 600, "max_offset": 3,
                "temporal_window_size": 50, "temporal_num_windows": 3, "min_confidence_threshold": 0.1,
                "hidden_layers": "128_64", "dropout": 0.2, "learning_rate": 0.001, "batch_size": 32}


def g_pinned_config(d: Path, npz):
    """A pinned Step 2 config for the fixture NPZ (utils/step2_config.write_config_and_pin)."""
    sys.path.insert(0, str(WT))
    import utils.step2_config as s2
    d.mkdir(parents=True)
    cfg = d / "optimal_scorer_config.json"
    s2.write_config_and_pin(dict(STEP2_PARAMS), cfg,
                            producer={"study_name": "u1_selftest_fixture", "best_trial_number": 0,
                                      "made_by": "e2e_walk_forward_selftest G section (synthetic)"},
                            inputs={"survivors_npz": {"sha256": sha(npz)}})
    return {"path": str(cfg), "sha256": sha(cfg), "pin_sha256": sha(s2.pin_path_for(cfg))}


def g_arms_file(d: Path, name, s2cfg, decl_path, k=20, rule="raw_pool_size", device="cpu", **over):
    a = {"schema": "tfm.wf_arms.v1", "declaration": {"path": str(decl_path), "sha256": sha(decl_path)},
         "device": device, "primary_k": k, "distinct_k_rule": rule, "abstention": {"allow": False},
         "arms": [{"name": "incumbent", "k": k, "step2_apply": "off"},
                  {"name": "challenger", "k": k, "step2_apply": "on", "step2_config": dict(s2cfg)}]}
    for key, v in over.items():
        if key.startswith("arm_"):
            n, f = key[4:].split("__")
            a["arms"][0 if n == "incumbent" else 1][f] = v
        else:
            a[key] = v
    p = d / f"arms_{name}.json"
    p.write_text(json.dumps(a, indent=1))
    return p


def g_generation(gb: Path, fx):
    """[s99f] R0 runs with the real gate hooks (agents/walk_forward_gate.py check_reservation and
    search_input_horizon, D13), not the stub. search_input_horizon reads the NPZ's generation folder
    (provenance.json) and the search record in its run's prng_analysis.db, so the fixture NPZ is
    placed in a synthetic generation (tests/fixtures/wf_gate/u4/u4_fixtures.py) whose pinned
    search window is [0, sieve-window-end) of the fixture dataset. Same NPZ bytes, so the Step 2
    pin (bound to the NPZ sha256) still holds. The fixture dataset's dates lie outside slices A and
    B (2001), so the reservation admits it as a foreign dataset (admit_disjoint_dates)."""
    sys.path.insert(0, str(WT / "tests" / "fixtures" / "wf_gate" / "u4"))
    import u4_fixtures as u4
    rows = json.loads(Path(fx["dataset"]).read_text())
    run = u4.make_run(gb / "gen_run", rows)
    sw = int(FX_FRAME["--sieve-window-end-index"])
    sess = sorted({r["session"] for r in rows})
    gdir = u4.add_generation(run, "u1_selftest_g", npz_bytes=Path(fx["npz"]).read_bytes(),
                             search_space=u4.pinned_space(0, sw, sess),
                             dataset_sha=sha(fx["dataset"]))
    npz = gdir / "bidirectional_survivors_binary.npz"
    # [s99f DRIVER-2] the real search_input_horizon reads consumer.survivor_npz /
    # survivor_generation_dir and the --dataset of wf.base_args from the gate config the hook
    # context names (agents/walk_forward_gate.py _hook_context, WF_GATE_HOOK_CONTEXT; outside a gate
    # try only config_path, never a gate_try). The committed config leaves them unset (owner), so R0
    # gets a copy of it naming this fixture's generation and dataset; the reservation stays the
    # committed one (the fixture's 2001 dates lie outside slices A and B).
    gc = json.loads((WT / "configs" / "walk_forward_gate.json").read_text())
    gc["consumer"] = dict(gc["consumer"], survivor_npz=str(npz), survivor_generation_dir=str(gdir))
    gc["wf"] = dict(gc["wf"], base_args=list(gc["wf"]["base_args"]) + [
        "--dataset", str(fx["dataset"]), "--dataset-sha256", sha(fx["dataset"])])
    gcp = gb / "gate_hooks_config" / "walk_forward_gate.json"
    gcp.parent.mkdir(parents=True, exist_ok=True)
    gcp.write_text(json.dumps(gc, indent=1))
    return dict(fx, npz=npz, digest=sha(npz),
                hook_context=json.dumps({"config_path": str(gcp)}, sort_keys=True))


def g_args(C, fx, out, arms, origins="1", pools="20", gk="20", extra=None):
    over = {"--arms-file": str(arms), "--gate-primary-k": gk} if arms else {}
    over.update(extra or {})
    return driver_args(C, fx, out, origins=origins, families="lightgbm", pools=pools, sessions="pooled",
                       choice="cv", **over)


def g_run(argv, mutant=None, hooks=True, env_extra=None, driver=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for k in ("E2E_WF_MUTANT", "E2E_SHIM_MUTANT", "E2E_WF_GATE_HOOKS", "E2E_WF_STUB_RESERVATION",
              "E2E_WF_STUB_HORIZON", "WF_GATE_HOOK_CONTEXT"):
        env.pop(k, None)
    if mutant:
        env["E2E_WF_MUTANT"] = mutant
    if hooks:
        env["E2E_WF_GATE_HOOKS"] = str(HOOKS_STUB)
    env.update(env_extra or {})
    t0 = time.time()
    p = subprocess.run([PY, "-B", str(driver or DRIVER)] + [str(x) for x in argv], capture_output=True,
                       text=True, env=env)
    p.seconds = round(time.time() - t0, 1)
    p.text = p.stdout + p.stderr
    return p


def g_tail(p, n=200):
    t = p.text.strip()
    return t.splitlines()[-1][:n] if t else ""


class _Mut:
    """In-process mutant for the driver's pure functions (they read E2E_WF_MUTANT per call)."""
    def __init__(self, m):
        self.m = m

    def __enter__(self):
        self.old = os.environ.get("E2E_WF_MUTANT")
        if self.m:
            os.environ["E2E_WF_MUTANT"] = self.m
        else:
            os.environ.pop("E2E_WF_MUTANT", None)

    def __exit__(self, *a):
        if self.old is None:
            os.environ.pop("E2E_WF_MUTANT", None)
        else:
            os.environ["E2E_WF_MUTANT"] = self.old


VOLATILE = {"written", "started", "finished", "frozen_at", "checked", "wall_seconds", "seconds", "timestamp",
            "min_mem_available_mib", "peak_group_rss_mib", "peak_card_used_mib", "gpu_precheck", "eval_seconds",
            "started_unix", "peak_rss_kib", "pid", "generated_at", "created_at", "date", "time", "elapsed",
            "fit_seconds", "train_seconds", "duration_s", "duration_seconds", "run_started_at", "datetime",
            "mtime", "memory", "timing"}      # file mtime; the vote record's resource peaks and timings


import re as _re
_HEX64 = _re.compile(r"[0-9a-f]{64}")
_STAMP = _re.compile(r"(?<!\d)\d{8}_\d{6}(?!\d)")    # Step 3's results dir: full_scoring_results_<YYYYmmdd_HHMMSS>
_ISO = _re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}([.,]\d+)?(Z|[+-]\d{2}:?\d{2})?")   # wall-clock times


def g_norm(obj):
    """Drop VOLATILE keys; replace every 64-hex digest, time stamp and ISO wall-clock time by a
    placeholder (a Step 5 sidecar carries its write time, so its digest, and every digest and
    config_id derived from it, differs between any two runs of the same code). Every other value
    (pools, hits, ranks, CV scores, argv, keys) stays."""
    if isinstance(obj, dict):
        return {(_HEX64.sub("<sha256>", k)): g_norm(v) for k, v in obj.items() if k not in VOLATILE}
    if isinstance(obj, list):
        return [g_norm(v) for v in obj]
    if isinstance(obj, str):
        return _ISO.sub("<time>", _STAMP.sub("<stamp>", _HEX64.sub("<sha256>", obj)))
    return obj


def g01_s115_setaside(obj):
    """[S115, 2026-12-07] G01 sets aside exactly the shim's S115 observation additions and their
    recorded copies, nothing else. In the shim summary (kind == e2e_step5_shim) and the check
    tool's embedded copy of it (key "shim"): the new declared key split_seed_passed_to_module,
    the first_permutation record (the new shim also records the module's local RandomState
    permutations; BASE_REV's shim records only the global ones), the --split-seed VALUE pair
    the shim now appends to the module argv, and [s122a R-3] the shim's own reach verdict
    split_seed_reached_module (true only when the new shim verified that the seed demonstrably
    reached the module's split; BASE_REV's shim writes no such key) and [s129a Q5] its evidence
    list split_seed_checks (one sidecar check per single fit or successful compare child). The driver's record of that
    permutation (first_permutation_sha256, null on the base side because the base shim recorded
    none) is set aside wherever it is written, at any depth (origin_summary nests it under
    step5/ and frozen_families/). A Step 5 sidecar's step5_split.seed_source only records where
    the same split seed came from (BASE_REV's shim seeded the global RNG; the new shim passes
    the same value as the module's --split-seed flag; the seed, the permutation and its sha256
    are unchanged and stay compared). The sidecar's [s122a R-1] step5_study_marker (the fixed
    package marker on every Step 5 study name) is set aside wherever it is written, at any
    depth. Every other key and value in every json/jsonl stays compared exactly."""
    if isinstance(obj, dict):
        for body in ([obj] if obj.get("kind") == "e2e_step5_shim" else []) + \
                    ([obj["shim"]] if isinstance(obj.get("shim"), dict)
                     and isinstance(obj["shim"].get("argv"), list) else []):
            body.pop("split_seed_passed_to_module", None)
            body.pop("split_seed_reached_module", None)
            body.pop("split_seed_checks", None)   # [s129a Q5] the reach verdict's per-sidecar evidence
            body.pop("first_permutation", None)
            pair = ["--split-seed", str(body.get("split_seed"))]
            argv, out, i = body.get("argv"), [], 0
            while i < len(argv):
                if argv[i:i + 2] == pair:
                    i += 2
                    continue
                out.append(argv[i])
                i += 1
            body["argv"] = out
        obj.pop("first_permutation_sha256", None)
        obj.pop("step5_study_marker", None)
        sp = obj.get("step5_split")
        if isinstance(sp, dict):
            sp.pop("seed_source", None)
        for v in obj.values():                    # the driver's records nest these fields
            g01_s115_setaside(v)
    elif isinstance(obj, list):
        for v in obj:
            g01_s115_setaside(v)
    return obj


def g01_split_digests(obj, path=""):
    """[s129a Q4] Every step5_split.permutation_sha256 in obj, with its key path, read BEFORE g_norm.
    g_norm replaces every 64-hex string by "<sha256>" (rightly so for digests that carry a write
    time), which also erased this one; it is stable (seed + row count) and identifies the split, so
    g01_compare compares it by value separately: a changed split digest fails G01."""
    out = []
    if isinstance(obj, dict):
        sp = obj.get("step5_split")
        if isinstance(sp, dict) and "permutation_sha256" in sp:
            out.append((f"{path}/step5_split/permutation_sha256", sp["permutation_sha256"]))
        for k in sorted(obj, key=str):
            out.extend(g01_split_digests(obj[k], f"{path}/{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(g01_split_digests(v, f"{path}[{i}]"))
    return out


def g01_tree(dst: Path, files: dict) -> Path:
    """A tree at dst whose scripts/diagnostics holds the given bytes for G_FILES (the rest of
    scripts/diagnostics copied from this tree) and every other top-level entry a symlink into
    this tree. The driver resolves its tree from __file__, so out-dirs land in dst/data."""
    (dst / "scripts" / "diagnostics").mkdir(parents=True)
    for f in HERE.iterdir():
        if f.is_file() and f.suffix == ".py":
            shutil.copyfile(f, dst / "scripts" / "diagnostics" / f.name)
    for n, b in files.items():
        (dst / "scripts" / "diagnostics" / n).write_bytes(b)
    for e in WT.iterdir():
        if e.name in ("scripts", "data", "logs", ".git", "__pycache__"):
            continue
        os.symlink(e, dst / e.name)
    (dst / "data").mkdir()
    return dst


def g01_compare(a: Path, b: Path):
    """G01 identity rule (stated): the same relative file list (Step 3's time-stamped results dir name
    normalised); for every .json and .jsonl the same content after g_norm (VOLATILE keys removed,
    64-hex digests and time stamps replaced) and the shim's S115 observation additions set aside
    (g01_s115_setaside: split_seed_passed_to_module, first_permutation and its recorded sha, the
    appended --split-seed argument, step5_split.seed_source; [s122a] split_seed_reached_module,
    step5_study_marker); [s129a Q4] every step5_split.permutation_sha256 additionally compared BY
    VALUE (read before g_norm, which masks all 64-hex strings); in every run_record.json the code
    identity block removed (the three changed files' sha256 differ by construction); every other
    file compared by name only (logs, model binaries, Optuna databases)."""
    ma = {_STAMP.sub("<stamp>", str(p.relative_to(a))): p for p in a.rglob("*") if p.is_file()}
    mb = {_STAMP.sub("<stamp>", str(p.relative_to(b))): p for p in b.rglob("*") if p.is_file()}
    la, lb = sorted(ma), sorted(mb)
    diffs = []
    if la != lb or len(ma) != sum(1 for p in a.rglob("*") if p.is_file()):
        return ["file lists differ: only old " + str(sorted(set(la) - set(lb))[:4]) +
                " only new " + str(sorted(set(lb) - set(la))[:4])]
    n = 0
    for rel in la:
        if not (rel.endswith(".json") or rel.endswith(".jsonl")):
            continue
        pa, pb = ma[rel], mb[rel]
        try:
            if rel.endswith(".jsonl"):
                ra = [json.loads(x) for x in pa.read_text().splitlines() if x.strip()]
                rb = [json.loads(x) for x in pb.read_text().splitlines() if x.strip()]
            else:
                ra, rb = json.loads(pa.read_text()), json.loads(pb.read_text())
            dga, dgb = g01_split_digests(ra), g01_split_digests(rb)   # [s129a Q4] by value, before g_norm
            ja = [g01_s115_setaside(g_norm(x)) for x in ra] if rel.endswith(".jsonl") else g01_s115_setaside(g_norm(ra))
            jb = [g01_s115_setaside(g_norm(x)) for x in rb] if rel.endswith(".jsonl") else g01_s115_setaside(g_norm(rb))
        except ValueError:
            ja, jb = pa.read_bytes(), pb.read_bytes()
            dga = dgb = None
        if rel.endswith("run_record.json") and isinstance(ja, dict) and isinstance(jb, dict):
            ja.pop("code", None)
            jb.pop("code", None)
        n += 1
        if ja != jb or dga != dgb:
            diffs.append(rel)
    return diffs if diffs else n


def g_section(C, fx, base, A):
    gb = base / "g"
    gb.mkdir()
    s2cfg = g_pinned_config(gb / "step2", fx["npz"])
    decl = gb / "declaration.json"
    decl.write_text(json.dumps({"schema": "selftest.declaration", "note": "stands in for the gate's declaration"}))
    arms_ok = g_arms_file(gb, "ok", s2cfg, decl)
    fx_gen = g_generation(gb, fx)          # [s99f] R0 runs with the REAL gate hooks (--g-hooks real)
    r0_real = A.g_hooks == "real"
    runs = {}

    def job(name, argv, **kw):
        runs[name] = (argv, kw)

    # ---- driver runs (side by side) -------------------------------------------------------
    job("R0", g_args(C, fx_gen, gb / "R0", arms_ok, origins="1,2"), hooks=not r0_real,
        env_extra={"WF_GATE_HOOK_CONTEXT": fx_gen["hook_context"]} if r0_real else None)
    for fault, kill in (("challenger_reuses_incumbent_step3", "isolation_unchecked"),
                        ("preseed_study", "study_not_checked"),
                        ("train_off_by_one", "cutoff_unreconciled"),
                        ("swap_scored_file", "scope_rehash_skipped"),
                        ("arm_on_runs_off", "step2_readback_off"),
                        ("step5_other_pin", "step2_readback_off"),
                        ("edit_declaration", "declaration_recheck_skipped")):
        for m in (fault, f"{fault}+{kill}"):
            dfile = decl
            if fault == "edit_declaration":       # its own declaration file: the fault edits it
                dfile = gb / f"declaration_{m.replace('+', '_')}.json"
                dfile.write_text(decl.read_text())
            af = g_arms_file(gb, f"f_{m.replace('+', '_')}", s2cfg, dfile)
            job(f"F:{m}", g_args(C, fx, gb / f"F_{m.replace('+', '_')}", af), mutant=m)
    # G07 (b): a fresh config file of its own (the fault rewrites it)
    for m in ("swap_step2_config", "swap_step2_config+step2_readback_off"):
        own = g_pinned_config(gb / f"step2_{m.replace('+', '_')}", fx["npz"])
        af = g_arms_file(gb, f"f_{m.replace('+', '_')}", own, decl)
        job(f"F:{m}", g_args(C, fx, gb / f"F_{m.replace('+', '_')}", af), mutant=m)
    # G01: today's driver (no --arms-file) at G01_BASE_REV and now, same path, same arguments
    g01_dir = gb / "g01_tree"
    old = {n: subprocess.run(["git", "-C", str(WT), "show", f"{G01_BASE_REV}:scripts/diagnostics/{n}"],
                             capture_output=True).stdout for n in G_FILES}
    new = {n: (HERE / n).read_bytes() for n in G_FILES}
    g01_args = lambda tree: driver_args(C, fx, tree / "data" / "g01", origins="1", families="lightgbm",
                                        pools="20,60", sessions="midday,evening,pooled", choice="cv")

    def g01_job():
        res = {}
        for tag, files, mutant_ in (("old", old, None), ("new", new, None), ("mut", new, "default_arms_injected")):
            t = g01_tree(g01_dir, files)
            p = g_run(g01_args(t), mutant=mutant_, hooks=False, driver=t / "scripts" / "diagnostics" / DRIVER.name)
            res[tag] = (p, gb / f"g01_{tag}")
            os.rename(g01_dir, gb / f"g01_{tag}")
        return res

    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=A.g_workers) as ex:
        fut01 = ex.submit(g01_job)
        futs = {n: ex.submit(g_run, argv, **kw) for n, (argv, kw) in runs.items()}
        # ---- in-process checks while the runs go ------------------------------------------
        g_preflight(C, fx, gb, s2cfg, decl)
        res = {n: f.result() for n, f in futs.items()}
        r01 = fut01.result()
    print(f"INFO  G driver runs: {len(res) + 3} in {round(time.time() - t0, 1)} s "
          f"({A.g_workers} side by side)", flush=True)

    # ---- G01 control --------------------------------------------------------------------
    po, pn, pm = r01["old"][0], r01["new"][0], r01["mut"][0]
    same3 = all(subprocess.run(["git", "-C", str(WT), "diff", "--quiet", "673bfad", G01_START_REV, "--",
                                f"scripts/diagnostics/{n}"]).returncode == 0 for n in G_FILES)
    gate(f"G01 precondition: the three files are identical at 673bfad (plan) and {G01_START_REV} (this build's start)",
         same3)
    g3 = [f"scripts/diagnostics/{n}" for n in G_FILES]
    touch = subprocess.run(["git", "-C", str(WT), "log", "--format=%H", f"{G01_START_REV}..{G01_BASE_REV}", "--"] + g3,
                           capture_output=True, text=True)
    land1 = subprocess.run(["git", "-C", str(WT), "rev-parse", f"{G01_LAND1_REV}^{{commit}}"],
                           capture_output=True, text=True).stdout.strip()
    same_l1 = subprocess.run(["git", "-C", str(WT), "diff", "--quiet", G01_LAND1_REV, G01_BASE_REV, "--"] + g3).returncode == 0
    gate(f"G01 precondition: between {G01_START_REV} and {G01_BASE_REV} (base) only Land 1 ({G01_LAND1_REV}) "
         "touches the three files, and they are identical at Land 1 and the base",
         touch.returncode == 0 and bool(land1) and touch.stdout.split() == [land1] and same_l1,
         f"commits {touch.stdout.split()[:4]} {touch.stderr.strip()[-120:]}")
    if po.returncode == 0 and pn.returncode == 0:
        d = g01_compare(r01["old"][1] / "data" / "g01", r01["new"][1] / "data" / "g01")
        gate("G01 control: no --arms-file -> same file list and the same content in every json/jsonl "
             f"(volatile keys and the code block removed) as {G01_BASE_REV}", isinstance(d, int) and d > 0,
             f"{d if isinstance(d, list) else str(d) + ' json/jsonl files compared'}")
        ok_old_sha = (r01["old"][1] / "scripts" / "diagnostics" / DRIVER.name).read_bytes() == old[DRIVER.name]
        gate("G01 non-vacuity: the old side really ran the old driver", ok_old_sha and old[DRIVER.name] != new[DRIVER.name])
    else:
        gate("G01 control: both drivers ran", False, f"old rc {po.returncode} {g_tail(po)}; new rc {pn.returncode} {g_tail(pn)}")
    dm = g01_compare(r01["old"][1] / "data" / "g01", r01["mut"][1] / "data" / "g01") if pm.returncode == 0 else ["mut run failed"]
    gate("G01 MUTANT default_arms_injected killed (the comparison sees it)", isinstance(dm, list) and dm,
         f"rc {pm.returncode}; {str(dm)[:160]}")

    # ---- S115 set-aside exactness ---------------------------------------------------------
    # The set-aside covers exactly the shim's S115 fields and their recorded copies (the shapes
    # G01 sees in this run): the same summaries/sidecars differing only in those fields compare
    # equal, and one different extra field still fails the comparison. [s122a] the two further
    # fields the s122a package adds are covered the same way: split_seed_reached_module in the
    # shim summary (BASE_REV's shim writes no such key) and step5_study_marker in the sidecar
    # (a pre-package sidecar has none).
    s_d = gb / "g01_setaside"
    s115_shim = {"kind": "e2e_step5_shim", "argv": ["--survivors", "s.json", "--split-seed", "42"],
                 "split_seed": 42, "split_seed_passed_to_module": True,
                 "split_seed_reached_module": True,
                 "split_seed_checks": [{"who": "single fit", "ok": True, "seed": 42, "permutation_sha256": "a" * 64}],
                 "first_permutation": {"n": 80, "sha256": "a" * 64, "head": [30, 0, 22]},
                 "target": {"field": "holdout_quality"}, "exit_code": 0, "child_calls": 1}
    base_shim = dict(s115_shim, argv=["--survivors", "s.json"], first_permutation={})
    base_shim.pop("split_seed_passed_to_module")
    base_shim.pop("split_seed_reached_module")
    base_shim.pop("split_seed_checks")
    s115_check = {"family": "lightgbm", "status": "ok",
                  "shim": {"argv": ["--survivors", "s.json", "--split-seed", "42"], "split_seed": 42,
                           "first_permutation": {"n": 80, "sha256": "a" * 64, "head": [30, 0, 22]},
                           "script_sha256": "c" * 64}}
    base_check = {"family": "lightgbm", "status": "ok",
                  "shim": {"argv": ["--survivors", "s.json"], "split_seed": 42,
                           "first_permutation": {}, "script_sha256": "c" * 64}}
    s115_side = {"model_type": "lightgbm", "step5_study_marker": "_r22",
                 "step5_split": {"seed": 42, "seed_source": "cli", "permutation_sha256": "d" * 64}}
    base_side = {"model_type": "lightgbm",
                 "step5_split": {"seed": 42, "seed_source": "default", "permutation_sha256": "d" * 64}}
    s115_win = {"split_seed": 42, "first_permutation_sha256": "a" * 64, "checkpoint_sha256": "e" * 64}
    base_win = {"split_seed": 42, "first_permutation_sha256": None, "checkpoint_sha256": "e" * 64}
    s115_os = {"step5": {"s42": {"split_seed": 42, "first_permutation_sha256": "a" * 64}},
               "frozen_families": {"s42": {"lightgbm": {"first_permutation_sha256": "a" * 64}}}}
    base_os = {"step5": {"s42": {"split_seed": 42, "first_permutation_sha256": None}},
               "frozen_families": {"s42": {"lightgbm": {"first_permutation_sha256": None}}}}
    mut_shim = dict(s115_shim, different_extra_field="planted")
    # [s129a Q4] the same S115 sidecar with only the split digest changed (a different split)
    dig_side = dict(s115_side, step5_split=dict(s115_side["step5_split"], permutation_sha256="f" * 64))
    for tag, files in (("base", {"shim_summary.json": base_shim, "lightgbm.check.json": base_check,
                                 "best_model.meta.json": base_side, "WINNER.json": base_win,
                                 "origin_summary.json": base_os}),
                       ("s115", {"shim_summary.json": s115_shim, "lightgbm.check.json": s115_check,
                                 "best_model.meta.json": s115_side, "WINNER.json": s115_win,
                                 "origin_summary.json": s115_os}),
                       ("mut", {"shim_summary.json": mut_shim, "lightgbm.check.json": s115_check,
                                "best_model.meta.json": s115_side, "WINNER.json": s115_win,
                                "origin_summary.json": s115_os}),
                       ("dig", {"shim_summary.json": s115_shim, "lightgbm.check.json": s115_check,
                                "best_model.meta.json": dig_side, "WINNER.json": s115_win,
                                "origin_summary.json": s115_os})):
        d = s_d / tag
        d.mkdir(parents=True)
        for name, content in files.items():
            (d / name).write_text(json.dumps(content))
    eq = g01_compare(s_d / "base", s_d / "s115")
    mt = g01_compare(s_d / "base", s_d / "mut")
    dg = g01_compare(s_d / "base", s_d / "dig")
    gate("G01 S115 set-aside exact: the shim's S115 fields and their recorded copies are set aside "
         "(base vs S115 compare equal; [s122a] split_seed_reached_module and step5_study_marker "
         "included); a different extra field still fails; [s129a Q4] a changed "
         "step5_split.permutation_sha256 alone fails",
         eq == 5 and mt == ["shim_summary.json"] and dg == ["best_model.meta.json"],
         f"set-aside fields {eq!r}; different extra field {mt!r}; changed split digest {dg!r}")
    # [s129a Q4] strict mutant: the by-value digest comparison removed (today's g_norm-only rule).
    # Killed when the changed-digest pair then compares equal, i.e. the gate above depended on it.
    global g01_split_digests
    _keep = g01_split_digests
    g01_split_digests = lambda obj, path="": []
    try:
        dg_mut = g01_compare(s_d / "base", s_d / "dig")
    finally:
        g01_split_digests = _keep
    gate("G01 MUTANT split_digest_unchecked killed (without the by-value check the changed split "
         "digest is invisible to G01)", dg_mut == 5 and dg == ["best_model.meta.json"],
         f"mutant result {dg_mut!r}; fixed result {dg!r}")

    # ---- R0: the two-arm run every positive check reads ---------------------------------
    p0 = res["R0"]
    out0 = gb / "R0"
    gate("G R0 two-arm run (origins 1-2, incumbent Step 2 off, challenger Step 2 on) rc 0", p0.returncode == 0,
         f"rc {p0.returncode}, {p0.seconds} s: {g_tail(p0)}")
    if p0.returncode != 0:
        print(p0.text[-3000:])
        return
    R = json.load(open(out0 / "arms_result.json"))
    run0 = json.load(open(out0 / "run_record.json"))
    sums = {(r_, o): json.load(open(out0 / f"origin_{o}" / "arms" / r_ / "origin_summary.json"))
            for o in (1, 2) for r_ in ("incumbent", "challenger")}
    # G02
    ok = True
    for o in (1, 2):
        di, dc = sums[("incumbent", o)]["arm_checks"]["G02_isolation"], sums[("challenger", o)]["arm_checks"]["G02_isolation"]
        ok &= di["ok"] and dc["ok"] and not set(di["own_dirs"].values()) & set(dc["own_dirs"].values())
        ok &= di["shared"] == dc["shared"] == {"split": str(out0 / f"origin_{o}" / "split")}
        ok &= sums[("incumbent", o)]["train_history"] == sums[("challenger", o)]["train_history"]
    gate("G02 two arms: own copy/Step 3/Step 5/frozen/winner/vote/grade per origin; shared split files, seal, block, k",
         ok and all(pc["ok"] for pc in R["pair_checks"]))
    gate_fault(res, "challenger_reuses_incumbent_step3", "isolation_unchecked", 7, "G02 origin 1 arm challenger")
    # G03
    fs = [p["fresh_studies"] for p in R["partitions"]]
    gate("G03 fresh study per arm and origin: one study file in each Step 5 dir, exactly the declared 2 trials",
         all(f["ok"] and all(v["studies"][0]["trials"] == 2 and len(v["files"]) == 1 for v in f["per_family"].values())
             for f in fs) and len({v["dir"] for f in fs for v in f["per_family"].values()}) == 4)
    gate_fault(res, "preseed_study", "study_not_checked", 7, "G03 origin 1 arm incumbent")
    q = res["F:preseed_study+study_not_checked"]
    gate("G03 with the driver's check off, the existing Step 5 check (e2e_step5_check.py:116-135, one fresh study db) "
         "still stops the run (rc 3): a second, older line", q.returncode == 3 and "/check: exit 1" in q.text,
         f"rc {q.returncode}: {g_tail(q)}")
    g03_unit(gb)
    # G04
    gate("G04 cutoff reconciles: train file = [0, T), Step 5 sidecar trained on T draws, vote seal = cutoff = history = b_i",
         all(s_["arm_checks"]["G04_cutoff"]["ok"] and s_["arm_checks"]["G04_cutoff"]["step5"]
             and s_["arm_checks"]["G04_cutoff"]["vote"] for s_ in sums.values()))
    gate_fault(res, "train_off_by_one", "cutoff_unreconciled", 4, "G04 origin 1 arm incumbent")
    # G05
    gate("G05 Step 3 exit and error rows recorded per arm and origin (0 here)",
         all(s_["arm_checks"]["G05_step3"]["ok"] and s_["arm_checks"]["G05_step3"]["error_rows"] == 0
             and s_["arm_checks"]["G05_step3"]["exit"] == 0 for s_ in sums.values()))
    g05_unit(out0)
    # G06
    gate("G06 frozen scope re-hashed before the vote, ok", all(s_["arm_checks"]["G06_scope"]["ok"] for s_ in sums.values()))
    gate_fault(res, "swap_scored_file", "scope_rehash_skipped", 4, "G06 origin 1 arm incumbent")
    # G07
    ch = [sums[("challenger", o)]["arm_checks"]["G07_step2"] for o in (1, 2)]
    inc = [sums[("incumbent", o)]["arm_checks"]["G07_step2"] for o in (1, 2)]
    ok = all(c["ok"] and c["step2_apply"] == "on" and c["step3"]["config_file_sha256"] == s2cfg["sha256"]
             and c["step3"]["pin_file_sha256"] == s2cfg["pin_sha256"]
             and all(v["argv"]["step2_config"]["sha256"] == s2cfg["sha256"] for v in c["step5"].values())
             and all(v["sidecar_step2"]["config_sha256"] == c["declared"]["config_sha256"] for v in c["step5"].values())
             and all(v["model_step2_config_sha256"] == c["declared"]["config_sha256"] for v in c["vote"].values())
             for c in ch)
    ok_off = all(c["ok"] and c["step2_apply"] == "off" and c["step3"]["row_stamps"] == ["null"] for c in inc)
    gate("G07 on arm: Step 3 (record + every row stamp), Step 5 (argv + sidecar) and the vote's model read the declared "
         "config and pin bytes; the off arm reads none", ok and ok_off)
    gate_fault(res, "arm_on_runs_off", "step2_readback_off", 7, "G07 origin 1 arm challenger")
    gate_fault(res, "swap_step2_config", "step2_readback_off", 7, "G07 origin 1 arm challenger")
    p = res["F:step5_other_pin"]
    log = "".join(f.read_text() for f in (gb / "F_step5_other_pin").glob("origin_1/arms/challenger/step5/s42/*.log"))
    gate("G07 (c) Step 5 given a different pin than Step 3 -> refused (rc 3; the module's item 4 check names it)",
         p.returncode == 3 and "Step 2 config refused" in log, f"rc {p.returncode}: {g_tail(p)}")
    p = res["F:step5_other_pin+step2_readback_off"]
    gate("G07 (c) with the read-back off the production check still refuses (rc 3): killed in two places",
         p.returncode == 3, f"rc {p.returncode}")
    # G08 (a)/(b) in g_preflight; (c), (d), distinct-k on R0's real pools
    g08_unit(out0, run0)
    # G09
    gate_fault(res, "edit_declaration", "declaration_recheck_skipped", 2, "changed or vanished")
    q = res["F:edit_declaration+declaration_recheck_skipped"]
    gate("G09 with the run's re-check off, verify_arms_result's own declaration re-hash still refuses the result (rc 3)",
         q.returncode == 3 and "G09 declaration" in q.text and "does not verify" in q.text, f"rc {q.returncode}: {g_tail(q)}")
    # G10
    g10_unit(gb, out0)
    # G29
    g29_unit(out0, sums)
    # result file shape
    hk = R["producer"]["gate_hooks"]
    hooks_as_run = ((hk["test_stub"] is False and Path(hk["path"]) == WT / "agents" / "walk_forward_gate.py")
                    if r0_real else (hk["test_stub"] is True and Path(hk["path"]) == HOOKS_STUB))
    gate("G arms result: no verdict, p-value or above_chance anywhere; verifies; made with the "
         + ("REAL gate hooks (test_stub false, agents/walk_forward_gate.py)" if r0_real else
            "STUB gate hooks as --g-hooks stub asked (test_stub true; NOT evidence for the real hooks)"),
         not WF._find_forbidden(R) and WF.verify_arms_result(out0 / "arms_result.json")["ok"] and hooks_as_run,
         str(hk)[:200])
    (base / "g_arms_result_example.json").write_text(json.dumps(R, indent=1))


def gate_fault(res, fault, kill, rc, msg, killed_rc=None):
    p = res[f"F:{fault}"]
    gate(f"G fault {fault}: refused by its credited check (rc {rc}, '{msg}')",
         p.returncode == rc and msg in p.text, f"rc {p.returncode}: {g_tail(p)}")
    q = res[f"F:{fault}+{kill}"]
    killed = msg not in q.text and (killed_rc is None or q.returncode == killed_rc)
    gate(f"G MUTANT {kill} (with {fault}) killed: the credited check no longer fires"
         + (f", run exits {killed_rc}" if killed_rc is not None else ""), killed, f"rc {q.returncode}: {g_tail(q)}")


def g_preflight(C, fx, gb, s2cfg, decl):
    """Refusals before anything is written (--check-only): G08 (a)/(b), declared abstention, G09
    start, G07 declared bytes, G29 (a), the gate hooks call site, passthroughs."""
    def chk(name, af, msg, mutant=None, hooks=True, env_extra=None, extra=None, pools="20", gk="20"):
        out = gb / f"pf_{name}"
        p = g_run(g_args(C, fx, out, af, pools=pools, gk=gk, extra=extra) + ["--check-only"], mutant=mutant,
                  hooks=hooks, env_extra=env_extra)
        return p, out
    cases = [
        ("G08(a) unequal k", dict(arm_challenger__k=21), {}, "G08(a) unequal k", "unequal_k_accepted"),
        ("G08(b) same k below the gate's 100 (both 99)", dict(primary_k=99, arm_incumbent__k=99, arm_challenger__k=99),
         {"pools": "20,99", "gk": "100"}, "G08(b) primary_k 99", "low_k_accepted"),
        ("G29(a) mixed devices", dict(arm_challenger__device="cuda"), {}, "G29(a) mixed devices", "mixed_device_accepted"),
        ("G29(a) declared cpu, vote on the card", {}, {"extra": {"--vote-allow-gpu": True}}, "G29(a) declared device cpu",
         "mixed_device_accepted"),
    ]
    for name, over, kw, msg, mname in cases:
        af = g_arms_file(gb, "pf_" + "".join(ch for ch in name if ch.isalnum()), s2cfg, decl, **over)
        p, out = chk("".join(ch for ch in name if ch.isalnum()), af, msg, **kw)
        gate(f"G {name}: refused before any write (exit 2, named)", p.returncode == 2 and msg in p.text
             and not out.exists(), f"rc {p.returncode}: {g_tail(p)}")
        q, out = chk("".join(ch for ch in name if ch.isalnum()) + "_mut", af, msg, mutant=mname, **kw)
        gate(f"G MUTANT {mname} killed ({name} no longer refused)", msg not in q.text, f"rc {q.returncode}: {g_tail(q)}")
    simple = [
        ("undeclared abstention allowed in the arms file", g_arms_file(gb, "pf_abst", s2cfg, decl, abstention={"allow": True}),
         "abstention must be", {}),
        ("no distinct_k_rule", g_arms_file(gb, "pf_nork", s2cfg, decl, distinct_k_rule=None), "distinct_k_rule", {}),
        ("G09 declaration bytes != declared sha256",
         g_arms_file(gb, "pf_decl", s2cfg, decl, declaration={"path": str(decl), "sha256": "0" * 64}), "G09 declaration", {}),
        ("G07 declared config sha256 wrong",
         g_arms_file(gb, "pf_cfgsha", s2cfg, decl, arm_challenger__step2_config={**s2cfg, "sha256": "0" * 64}),
         "G07 arm challenger origin 1: Step 2 config", {}),
        ("G07 declared pin sha256 wrong",
         g_arms_file(gb, "pf_pinsha", s2cfg, decl, arm_challenger__step2_config={**s2cfg, "pin_sha256": "0" * 64}),
         "G07 arm challenger origin 1: pin", {}),
        ("Step 2 config on an off arm", g_arms_file(gb, "pf_offcfg", s2cfg, decl, arm_incumbent__step2_config=s2cfg),
         "a Step 2 config with step2_apply off", {}),
        ("per-origin config map not covering the origins",
         g_arms_file(gb, "pf_byorig", s2cfg, decl, arm_challenger__step2_config_by_origin={"7": s2cfg}),
         "exactly one of step2_config", {}),
        ("passthrough carrying --step2-apply", arms_ok_for(gb, s2cfg, decl), "passthrough refused",
         {"extra": {"--step3-extra-args": "--step2-apply on"}}),
        ("gate hooks module missing (a hooks path that does not exist)", arms_ok_for(gb, s2cfg, decl),
         "is not present", {"hooks": False, "env_extra": {"E2E_WF_GATE_HOOKS": str(gb / "no_such_hooks.py")}}),
        ("reservation check refuses", arms_ok_for(gb, s2cfg, decl), "reservation check refused",
         {"env_extra": {"E2E_WF_STUB_RESERVATION": "refuse"}}),
        ("search-input horizon after a grade block start", arms_ok_for(gb, s2cfg, decl), "search-input horizon",
         {"env_extra": {"E2E_WF_STUB_HORIZON": "100000"}}),
    ]
    for name, af, msg, kw in simple:
        p, out = chk("".join(ch for ch in name if ch.isalnum())[:40], af, msg, **kw)
        gate(f"G refuse: {name} (exit 2, nothing written)", p.returncode == 2 and msg in p.text and not out.exists(),
             f"rc {p.returncode}: {g_tail(p)}")
    p, out = chk("ok", arms_ok_for(gb, s2cfg, decl), "")
    gate("G non-vacuity: the valid arms file passes --check-only and writes nothing",
         p.returncode == 0 and "PREFLIGHT OK" in p.text and not out.exists(), f"rc {p.returncode}: {g_tail(p)}")
    # [s99f] D13: the real gate module provides both hooks (was "gate module absent", stale once
    # agents/walk_forward_gate.py exists); the stub is loaded only when E2E_WF_GATE_HOOKS names it
    saved = os.environ.pop("E2E_WF_GATE_HOOKS", None)
    try:
        m, hid = WF.gate_hooks()
        real_ok = (all(callable(getattr(m, f, None)) for f in WF.GATE_HOOK_FUNCS) and hid["test_stub"] is False
                   and Path(hid["path"]) == WT / "agents" / "walk_forward_gate.py")
        os.environ["E2E_WF_GATE_HOOKS"] = str(HOOKS_STUB)
        _, sid = WF.gate_hooks()
        stub_marked = sid["test_stub"] is True
    except Exception as e:                                       # noqa: BLE001
        real_ok, stub_marked, hid = False, False, {"error": repr(e)}
    finally:
        os.environ.pop("E2E_WF_GATE_HOOKS", None)
        if saved is not None:
            os.environ["E2E_WF_GATE_HOOKS"] = saved
    gate("G gate hooks: agents/walk_forward_gate.py provides callable check_reservation and search_input_horizon "
         "(not a stub); the stub, when named, is marked test_stub", real_ok and stub_marked, str(hid)[:160])
    # the harness and shim options themselves
    h = subprocess.run([PY, "-B", str(HERE / "e2e_step3_harness.py"), "--run-copy", "/nonexistent", "--out-dir",
                        str(gb / "h_on_nocfg"), "--step2-apply", "on"], capture_output=True, text=True)
    gate("G harness: --step2-apply on without --step2-config refused before anything (exit 2)",
         h.returncode == 2 and "needs --step2-config" in h.stderr and not (gb / "h_on_nocfg").exists(), h.stderr[-150:])


def arms_ok_for(gb, s2cfg, decl):
    return g_arms_file(gb, "ok_pf", s2cfg, decl)


def g03_unit(gb):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    d = gb / "g03_unit" / "rd"
    (d / "optuna_studies").mkdir(parents=True)
    st = optuna.create_study(study_name="pre", storage=f"sqlite:///{d / 'optuna_studies' / 'pre.db'}")
    for _ in range(4):
        st.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=1)
    r = WF.check_fresh_study(d, 2)
    gate("G03 a study holding 4 trials where 2 were declared (a reused study) is refused", not r["ok"], f"{r['studies']}")
    with _Mut("study_not_checked"):
        r2 = WF.check_fresh_study(d, 2)
    gate("G03 MUTANT study_not_checked killed (accepts it)", r2["ok"])
    side = sorted((d / "optuna_studies").iterdir())
    gate("G03 the read-only check wrote no sqlite sidecar", [x.name for x in side] == ["pre.db"], f"{[x.name for x in side]}")


def g05_unit(out0):
    s3 = json.load(open(out0 / "origin_1" / "arms" / "incumbent" / "step3" / "run_record.json"))
    rows = json.load(open(out0 / "origin_1" / "arms" / "incumbent" / "step3" / "survivors_with_scores.json"))
    rows[0] = {**rows[0], "error": "synthetic error row"}
    r = WF.step3_error_check(rows, s3, 0)
    gate("G05 one Step 3 error row refuses by default (max 0)", not r["ok"] and r["error_rows"] == 1, f"{r}")
    r1 = WF.step3_error_check(rows, s3, 1)
    gate("G05 non-vacuity: --step3-max-error-rows 1 admits that one row", r1["ok"])
    with _Mut("step3_error_rows_dropped"):
        r2 = WF.step3_error_check(rows, s3, 0)
    gate("G05 MUTANT step3_error_rows_dropped killed (accepts the error row)", r2["ok"])


def g08_unit(out0, run0):
    pk = run0["arms"]["primary_k"]
    pools = {a_: WF.read_pools(next((out0 / "origin_1" / "arms" / a_ / "vote").glob(f"{a_}_A1s42_o1_p{pk}/pools.jsonl")))
             for a_ in ("incumbent", "challenger")}
    bt = run0["frame"]["block_table"][1]
    exp = range(bt["start_index"], bt["end_index"])
    ok = WF.check_pair_pools(exp, pools, pk, "raw_pool_size")
    gate("G08 R0 origin 1 pools pass: every declared target once per arm, raw length k, no abstention", ok["ok"], str(ok["problems"])[:150])
    for tag, mutate, msg, mname in (
            ("(c) a declared target missing from one arm", lambda p: {**p, "challenger": p["challenger"][1:]}, "G08(c)",
             "pair_targets_unchecked"),
            ("(d) an undeclared abstention", lambda p: {**p, "challenger": [{**p["challenger"][0], "abstain": True, "pool": []}]
                                                         + p["challenger"][1:]}, "G08(d)", "abstention_unchecked")):
        r = WF.check_pair_pools(exp, mutate(pools), pk, "raw_pool_size")
        gate(f"G08 {tag} refused", not r["ok"] and any(msg in x for x in r["problems"]), str(r["problems"])[:150])
        with _Mut(mname):
            r2 = WF.check_pair_pools(exp, mutate(pools), pk, "raw_pool_size")
        gate(f"G08 MUTANT {mname} killed", not any(msg in x for x in r2["problems"]))
    hist = ok["per_arm"]["incumbent"]["distinct_k_histogram"]
    rx = WF.check_pair_pools(exp, pools, pk, "exact")
    short = any(int(k) < pk for k in hist)
    gate("G08 distinct_k_rule exact on the fixture's real pools: pools with fewer than k distinct values refuse "
         "(Step 6 votes are not de-duplicated)", (not rx["ok"]) if short else rx["ok"], f"distinct histogram {hist}")
    with _Mut("distinct_k_unchecked"):
        rm = WF.check_pair_pools(exp, pools, pk, "exact")
    gate("G08 MUTANT distinct_k_unchecked killed", rm["ok"] if short else True, f"short pools present: {short}")


def g10_unit(gb, out0):
    """The gate's read of the result file: a faithful copy verifies; each forgery is refused."""
    cp = gb / "g10_copy"
    shutil.copytree(out0, cp, symlinks=True)

    def relink(obj):
        if isinstance(obj, dict):
            return {k: relink(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [relink(v) for v in obj]
        if isinstance(obj, str) and obj.startswith(str(out0) + "/"):
            return str(cp) + obj[len(str(out0)):]
        return obj

    def write(R, name):
        R = dict(R)
        R.pop("result_sha256", None)
        R["result_sha256"] = WF._canon_sha(R)          # the forger recomputes the self-hash
        p = cp / name
        p.write_text(json.dumps(R, indent=1))
        return p

    def verify(p):
        try:
            return WF.verify_arms_result(p), None
        except WF.ArmsResultError as e:
            return None, str(e)

    R = relink(json.load(open(out0 / "arms_result.json")))
    good = write(R, "arms_result_copy.json")
    v, e = verify(good)
    gate("G10 two origins, different config IDs per origin and arm, partitions verify (faithful copy)",
         v is not None and len(set(v["config_ids"].values())) == 4 and v["partitions"] == 4, e or "")
    cases = []
    F = json.loads(json.dumps(R))
    F["partitions"][1]["vote"]["config_id"] = F["partitions"][3]["vote"]["config_id"]
    cases.append(("(a) one origin's binding forged (config_id)", write(F, "f_a.json"), "config_id"))
    F = json.loads(json.dumps(R))
    F["partitions"] = [p for p in F["partitions"] if p["origin"] != 2]
    F["origins"] = [1]
    cases.append(("(b) one origin dropped (self-hash recomputed)", write(F, "f_b.json"), "origins"))
    pf = Path(R["partitions"][1]["pools"]["path"])
    lines = pf.read_text().splitlines(True)
    pf2 = pf.with_name("pools_dropped.jsonl")
    pf2.write_text("".join(lines[1:]))
    F = json.loads(json.dumps(R))
    P1 = F["partitions"][1]
    P1["pools"].update(path=str(pf2), sha256=sha(pf2), records=len(lines) - 1)
    P1["targets"]["count"] = len(lines) - 1
    cases.append(("(c) one draw row removed after grading (hashes and counts updated)", write(F, "f_c.json"),
                  "targets are not every draw"))
    F = json.loads(json.dumps(R))
    F["partitions"][0]["above_chance"] = True
    cases.append(("(d) an above_chance key planted for the gate to read", write(F, "f_d.json"), "verdict-like keys"))
    raw = json.loads(good.read_text())
    raw["device"] = "cuda"
    p_ = cp / "f_e.json"
    p_.write_text(json.dumps(raw))
    cases.append(("(e) edited without recomputing the self-hash", p_, "result_sha256"))
    for name, p, msg in cases:
        v, e = verify(p)
        gate(f"G10 {name} -> refused by verify_arms_result", v is None and msg in (e or ""), (e or "verified")[:160])
    pf.write_text("".join(lines[1:]))           # last: in place, under the recorded name
    v, e = verify(good)
    gate("G10 (c') one draw row removed in place -> refused by verify_arms_result", v is None and "pools file" in (e or ""),
         (e or "verified")[:160])
    cli = subprocess.run([PY, "-B", str(DRIVER), "--verify-arms-result", str(cases[0][1])], capture_output=True, text=True)
    gate("G10 the CLI form (--verify-arms-result) refuses the forged file (exit 7)", cli.returncode == 7, cli.stderr[-150:])


def g29_unit(out0, sums):
    ok = all(s_["arm_checks"]["G29_device"]["ok"] and s_["arm_checks"]["G29_device"]["declared"] == "cpu"
             for s_ in sums.values())
    gate("G29 device read back per child (Step 3 chunks, Step 5 shim, every vote), all cpu as declared", ok)
    d = out0 / "origin_1" / "arms" / "challenger"
    s3 = json.load(open(d / "step3" / "run_record.json"))
    shim = json.load(open(d / "step5" / "s42" / "lightgbm" / "shim_capture" / "shim_summary.json"))
    vr = json.load(open(next((d / "vote").glob("challenger_A1s42_o1_p*/run_record.json"))))
    for kind, fn, rec in (("Step 3", WF.device_readback_step3, s3), ("Step 5", WF.device_readback_step5, shim),
                          ("vote", WF.device_readback_vote, vr)):
        r = fn("cuda", rec)
        gate(f"G29 (b) a {kind} child that ran on CPU while declared cuda is refused", not r["ok"], str(r)[:140])
        with _Mut("device_fallback_accepted"):
            r2 = fn("cuda", rec)
        gate(f"G29 MUTANT device_fallback_accepted killed ({kind})", r2["ok"])
    gate("G29 Step 5 child device for lightgbm is cpu under a cuda try (S88_FORCE_LGBM_CPU), cuda for the others",
         WF.step5_child_device("cuda", "lightgbm") == "cpu" and WF.step5_child_device("cuda", "xgboost") == "cuda"
         and WF.step5_child_device("cpu", "xgboost") == "cpu")



def w_section(C, fx, base, A, idx):
    # ---------------------------------------------------------------- W1
    w1 = base / "w1"
    a1 = driver_args(C, fx, w1)
    p = run_driver(a1)
    (base / "w1.stdout").write_text(p.stdout + p.stderr)
    ok = p.returncode == 0
    gate("W1 rc 0, origins 1-3, model choice prev_block_rank", ok, f"rc {p.returncode}, {p.seconds} s")
    if not ok:
        print(p.stdout[-3000:], p.stderr[-3000:])
        return 1
    decl = json.load(open(w1 / "run_record.json"))
    bt = decl["frame"]["block_table"]
    cuts = [b["start_index"] for b in bt] + [bt[-1]["end_index"]]
    tab = json.load(open(w1 / "table.json"))
    # per origin: (A1 + A0) x 2 pools + 2 family arms at 60 = 6 votes, x 3 session views
    gate("W1 table rows = 3 origins x 6 votes x 3 session views", len(tab["rows"]) == 54, f"{len(tab['rows'])}")
    bad = all_json_label(w1)
    pd_rows = [json.loads(l) for i in (1, 2, 3) for l in open(w1 / f"origin_{i}" / "per_draw_hits.jsonl")]
    gate("W1 DEVELOPMENT on every driver json and per-draw row",
         not bad and all(r["label"] == "DEVELOPMENT" and r["mode"] == "DEVELOPMENT" for r in pd_rows)
         and "DEVELOPMENT" in (w1 / "TABLE.md").read_text().splitlines()[0],
         f"bad {bad[:3]}, rows {len(pd_rows)}")
    gdirs = [d for d in w1.glob("origin_*/grade/*") if d.is_dir()]
    gate("W1 grader DEVELOPMENT marker in every grade dir",
         len(gdirs) == 54 and all((d / "DEVELOPMENT").is_file() for d in gdirs), f"{len(gdirs)} dirs")
    recs = [json.load(open(w1 / f"origin_{i}" / "origin_summary.json")) for i in (1, 2, 3)]

    def lc_ok(r):
        lc = r["leak_checks"]
        return (lc["L1_label_block"]["ok"] and lc["L2_step3_inputs"]["ok"]
                and all(v["ok"] for v in lc["L3_step5_inputs"].values())
                and all(v["ok"] for v in lc["L4_choice"].values())
                and lc["L5_vote_seal"]["ok"] and lc["L6_grade_block"]["ok"])
    gate("W1 all runtime leak checks ok (L1-L6)", all(lc_ok(r) for r in recs))
    exp = [[[0, cuts[i] - 40], [cuts[i] - 40, cuts[i]]] for i in (1, 2, 3)]
    got = [[r["train"], r["label_block"]] for r in recs]
    tr_len = [len(json.load(open(w1 / f"origin_{i}" / "copy" / "train_history.json"))) for i in (1, 2, 3)]
    gate("W1 train [0, b_i - L) and labels [b_i - L, b_i): the train end moves with the origin",
         got == exp and tr_len == [cuts[i] - 40 for i in (1, 2, 3)], f"{got}; train lengths {tr_len}")
    gate("W1 range starts at the earliest workable origin; cuts fall on date changes",
         decl["frame"]["range"][0] == decl["frame"]["earliest_workable_origin"] == 140
         and all(idx[c - 1][0] != idx[c][0] for c in cuts[1:-1]), f"range {decl['frame']['range']}, cuts {cuts}")
    rules = [r["step5"]["s42"]["rule_used"] for r in recs]
    ev_ok = all(all(e[1] <= r["block"]["start_index"] for e in r["step5"]["s42"]["evidence_blocks"]) for r in recs)
    ev_prev = all(r["step5"]["s42"]["evidence_blocks"] and r["step5"]["s42"]["evidence_blocks"][0][:2] ==
                  [recs[n]["block"]["start_index"], recs[n]["block"]["end_index"]] for n, r in enumerate(recs[1:]))
    gate("W1 choice: origin 1 falls back to cv; origins 2-3 use the previous origin's graded block",
         rules == ["cv", "prev_block_rank", "prev_block_rank"] and ev_ok and ev_prev, f"rules {rules}")
    order_ok, ro_ok = True, True
    for i in (1, 2, 3):
        wd = w1 / f"origin_{i}" / "winner" / "s42"
        wj = json.load(open(wd / "WINNER.json"))
        first_vote = min(json.load(open(f))["started"] for f in (w1 / f"origin_{i}" / "vote").glob("*.DONE.json"))
        order_ok &= _dt.datetime.fromisoformat(wj["frozen_at"]).replace(tzinfo=None) <= _dt.datetime.fromisoformat(first_vote)
        ro_ok &= not os.access(wd / "WINNER.json", os.W_OK) and not (wd.stat().st_mode & 0o222)
        for fd in (w1 / f"origin_{i}" / "frozen" / "s42").iterdir():
            ro_ok &= not (fd.stat().st_mode & 0o222)
    gate("W1 winner and every family frozen read-only before the first vote", order_ok and ro_ok)
    cnt_ok, pooled_ok = True, True
    for r in recs:
        by = {}
        for g in r["grades"]:
            want = sum(r["block"]["sessions"].values()) if g["session"] == "pooled" else r["block"]["sessions"].get(g["session"], 0)
            cnt_ok &= g["n_graded"] == want
            by.setdefault(g["arm_id"], {})[g["session"]] = g
        for arm, d in by.items():
            pooled_ok &= d["pooled"]["hits"] == d["midday"]["hits"] + d["evening"]["hits"]
            pooled_ok &= abs(d["pooled"]["expected_hits"] - d["midday"]["expected_hits"] - d["evening"]["expected_hits"]) < 1e-9
    gate("W1 graded draws = block rows per session view; pooled = midday + evening", cnt_ok and pooled_ok)
    rk_ok = True
    for r in recs:
        for g in r["grades"]:
            if g["pool_size"] == 60:
                det = [json.loads(l) for l in open(Path(g["dir"]) / "per_draw_detail.jsonl")]
                pools = {json.loads(l)["target"]["combined_index"]: json.loads(l)["pool"]
                         for l in open(w1 / f"origin_{r['origin']}" / "vote" / g["arm_id"] / "pools.jsonl")}
                rs = []
                for row in det:
                    if row["status"] != "graded":
                        continue
                    order = list(dict.fromkeys(pools[row["combined_index"]]))
                    rs.append(order.index(row["drawn"]) + 1 if row["drawn"] in order else (len(order) + 1001) / 2)
                    rk_ok &= (row["drawn"] in order) == bool(row["hit"])
                rk_ok &= g["rank"] is not None and abs(g["rank"]["mean_rank"] - sum(rs) / len(rs)) < 1e-9
    gate("W1 rank: mean rank re-derived independently from pools + grader outcomes; hit <=> ranked", rk_ok)
    rg_ok = all(g["rank_grader"] is not None and g["rank_check"].startswith("driver == grader")
                and (g["rank"] is None or abs(g["rank_grader"]["mean_rank"] - g["rank"]["mean_rank"]) < 1e-9)
                for r in recs for g in r["grades"])
    gate("W9 grader R24 rank summary on every grade; equals the driver's rank (ordering off)", rg_ok)
    sw_ok, sw_err = True, ""
    for i in range(1, decl["frame"]["blocks"]):
        w = WF.selfplay_window(decl["frame"], i)
        sw_ok &= (w["validate_block"][1] == w["use_block"][0] == w["seal"] and w["validate_labels"][1] == w["validate_block"][0]
                  and w["validate_train"] == [0, w["validate_labels"][0]] and w["interface"] == WF.SELFPLAY_INTERFACE
                  and w["validate_labels"][0] == w["validate_block"][0] - 40)
    for bad in (0, decl["frame"]["blocks"]):
        try:
            WF.selfplay_window(decl["frame"], bad)
            sw_ok, sw_err = False, f"no error for {bad}"
        except ValueError:
            pass
    gate("W9 selfplay_window interface: validate block i-1 with labels before it, use block i, seal b_i", sw_ok, sw_err)
    w1_table_sha = sha(w1 / "table.json")

    # ---------------------------------------------------------------- W2 leak
    cut = cuts[2]
    fxB = perturbed_fixture(fx, base / "fxB", cut)
    w2 = base / "w2B"
    p = run_driver(driver_args(C, fxB, w2, origins="1,2"))
    gate("W2 perturbed run (draws >= b_2 replaced) rc 0", p.returncode == 0, f"rc {p.returncode}, {p.seconds} s")
    if p.returncode == 0:
        fa, oa = fingerprint(w1, 2)
        fb, ob = fingerprint(w2, 2)
        d = diff_keys(fa, fb)
        gate("W2 LEAK: labels, train, Step 3, Step 5 inputs, CV, checkpoints, choice, vote history and "
             "every pool identical under perturbed future draws", not d, f"{len(fa)} fields compared; differing {d}")
        gate("W2 perturbation effective: outcomes of block 2 differ", oa != ob and len(oa) == len(ob),
             f"{sum(1 for x, y in zip(oa, ob) if x != y)} of {len(oa)} rows differ")
        f1a, _ = fingerprint(w1, 1)
        f1b, _ = fingerprint(w2, 1)
        gate("W2 origin 1 (all before the cut) identical too", not diff_keys(f1a, f1b), f"{diff_keys(f1a, f1b)}")

    expect = {"label_includes_origin": "step3_survivors", "seal_after_origin": "vote_history",
              "step5_lottery_future": "step5_lottery/s42/lightgbm"}
    for m, field in expect.items():
        oa_, ob_ = base / f"w2m_{m}_A", base / f"w2m_{m}_B"
        kw = dict(origins="2", families="lightgbm", pools="20", sessions="midday", choice="cv")
        pa = run_driver(driver_args(C, fx, oa_, **kw), mutant=m + "+nocheck")
        pb = run_driver(driver_args(C, fxB, ob_, **kw), mutant=m + "+nocheck")
        applied = (oa_ / "run_record.json").exists() and \
            json.load(open(oa_ / "run_record.json"))["mutant"] == m + "+nocheck"
        try:
            if (oa_ / "origin_2" / "origin_summary.json").exists() and (ob_ / "origin_2" / "origin_summary.json").exists():
                d = diff_keys(fingerprint(oa_, 2)[0], fingerprint(ob_, 2)[0])
            else:
                d = diff_keys(fp_step3(oa_, 2), fp_step3(ob_, 2))
        except Exception as e:
            d = [f"error {e!r}"]
        gate(f"W2m {m}+nocheck: applied, ran, the leak gate sees it ({field})", applied and field in d,
             f"rc {pa.returncode}/{pb.returncode}; differing {d}")

    # ---------------------------------------------------------------- W3 runtime checks
    w3 = {"label_includes_origin": ("1", 4, "L1 origin 1"), "step5_lottery_future": ("1", 4, "L3 origin 1"),
          "choice_uses_current_block": ("1,2", 4, "L4 origin 2"),
          "grade_before_freeze": ("1", 4, "L4 origin 1"), "seal_after_origin": ("1", 4, "L5 origin 1"),
          "grade_previous_block": ("1", 4, "L6 origin 1"), "counted_mode": ("1", 3, "o1/grade/"),
          "table_drop_origin": ("1", 3, "table incomplete"),
          "rank_off_by_one": ("1", 3, "ranks differ")}
    for m, (orig, rc, msg) in w3.items():
        out = base / f"w3_{m}"
        p = run_driver(driver_args(C, fx, out, origins=orig, families="lightgbm", pools="20",
                                   choice="prev_block_hits" if m == "choice_uses_current_block" else "cv",
                                   **({"--choice-pool-size": "20"} if m == "choice_uses_current_block" else {})),
                       mutant=m)
        applied = (out / "run_record.json").exists() and json.load(open(out / "run_record.json"))["mutant"] == m
        ok = applied and p.returncode == rc and msg in p.stdout
        extra = ""
        if m == "counted_mode":
            glog = out / "origin_1" / "grade" / "A1s42_o1_p20_midday.log"
            txt = glog.read_text() if glog.exists() else ""
            ok = ok and "GRADER ERROR" in txt and "development" in txt.lower()
            extra = txt.strip().splitlines()[-1][:200] if txt else "no grade log"
        if m == "label_includes_origin" and (out / "origin_1" / "copy" / "run_record.json").exists():
            extra = "label_count " + str(json.load(open(out / "origin_1" / "copy" / "run_record.json"))
                                         ["declared_parameters"]["label_count"])
        last = p.stdout.strip().splitlines()[-1][:180] if p.stdout.strip() else p.stderr.strip()[-180:]
        gate(f"W3 {m}: applied, ran, killed by its credited check (rc {rc}, '{msg}')", ok,
             f"rc {p.returncode}; {extra} | {last}")

    # ---------------------------------------------------------------- W4 refusals
    def refuse(name, argv, must_not_exist=True):
        p = run_driver(argv)
        out = Path(argv[argv.index("--out-dir") + 1])
        ok = p.returncode == 2 and "REFUSED" in p.stderr and (not must_not_exist or not out.exists())
        gate(f"W4 refuse: {name}", ok, f"rc {p.returncode}: {p.stderr.strip()[-150:]}")
    refuse("out-dir exists", driver_args(C, fx, w1), must_not_exist=False)
    refuse("out-dir outside data/", driver_args(C, fx, str(WT / "docs" / "wf_x")))
    refuse("wrong vote sha", driver_args(C, fx, base / "r1", **{"--vote-harness-sha256": "0" * 64}))
    refuse("wrong grader sha", driver_args(C, fx, base / "r2", **{"--grader-sha256": "0" * 64}))
    refuse("wrong config sha", driver_args(C, fx, base / "r3", **{"--vote-config-sha256": "0" * 64}))
    refuse("wrong dataset sha", driver_args(C, fx, base / "r4", **{"--dataset-sha256": "0" * 64}))
    refuse("range start before the earliest workable origin", driver_args(C, fx, base / "r5", **{"--range-start": "120"}))
    refuse("label window overlapping the sieve window",
           driver_args(C, fx, base / "r6", **{"--range-start": "140", "--sieve-window-end-index": "120"}))
    refuse("too many blocks", driver_args(C, fx, base / "r7", **{"--blocks": "200"}))
    refuse("origin out of range", driver_args(C, fx, base / "r8", origins="99"))
    refuse("unknown family", driver_args(C, fx, base / "r9", families="lightgbm,svm"))
    refuse("neural_net family arms without --vote-allow-gpu", driver_args(C, fx, base / "r10", families="neural_net,lightgbm"))
    refuse("choice pool size not voted", driver_args(C, fx, base / "r11", **{"--choice-pool-size": "33"}))
    refuse("unknown grade session", driver_args(C, fx, base / "r12", sessions="midday,night"))
    refuse("resume with a changed declaration",
           driver_args(C, fx, w1, pools="20", **{"--resume": True}), must_not_exist=False)

    # ---------------------------------------------------------------- W5 resume
    p = run_driver(a1 + ["--resume"])
    n_skip = p.stdout.count("skip (resume, verified)")
    n_start = sum(1 for l in p.stdout.splitlines() if "] start " in l)
    n_done = len(list(w1.rglob("*.DONE.json")))
    gate("W5 resume skips every step after verifying it, same table", p.returncode == 0 and
         n_start == 0 and n_skip == n_done and sha(w1 / "table.json") == w1_table_sha,
         f"rc {p.returncode}, skipped {n_skip} of {n_done}, started {n_start}")

    # ---------------------------------------------------------------- W6 target
    sh = [json.load(open(f)) for f in w1.glob("origin_*/step5/s42/*/shim_capture/shim_summary.json")]
    gate("W6 default target: no rewrite, module --survivors is the Step 3 output",
         len(sh) == 6 and all(s["target"]["rewritten"] is False and s["target"]["field"] == "holdout_quality"
                              and s["argv"][s["argv"].index("--survivors") + 1].endswith("step3/survivors_with_scores.json")
                              for s in sh), f"{len(sh)} shim summaries")
    src = w1 / "origin_3" / "step3" / "survivors_with_scores.json"
    rows = json.load(open(src))
    names = sorted(rows[0]["holdout_features"])
    fld = max(names, key=lambda n: len({r["holdout_features"][n] for r in rows}))
    want = np.asarray([r["holdout_features"][fld] for r in rows], dtype=np.float32)
    train3 = w1 / "origin_3" / "split" / "train_history.json"
    hold3 = w1 / "origin_3" / "copy" / "label_block_history.json"   # [R1-6] the holdout origin 3's Step 3 scored (L2)

    def shim_run(tag, field, mutant=None, survivors=src):
        rd = base / f"w6_{tag}"
        rd.mkdir()
        shutil.copyfile(WT / "train_single_trial.py", rd / "train_single_trial.py")
        env = WF.base_env(rd / "_env", "")
        env.update(PYTHONPATH=str(WT), S88_FORCE_LGBM_CPU="1")
        env.pop("E2E_SHIM_MUTANT", None)
        if mutant:
            env["E2E_SHIM_MUTANT"] = mutant
        cmd = [PY, "-u", "-B", str(SHIM), "--split-seed", "42", "--capture-dir", str(rd / "cap"),
               "--script", str(MODULE5), "--target-field", field, "--"]
        if survivors:
            cmd += ["--survivors", str(survivors)]
        cmd += ["--lottery-data", str(train3), "--holdout-history", str(hold3), "--model-type", "lightgbm",
                "--output-dir", str(rd / "models" / "reinforcement"), "--trials", "2", "--k-folds", "3"]
        p = subprocess.run(cmd, cwd=rd, env=env, capture_output=True, text=True)
        side = rd / "models" / "reinforcement" / "best_model.meta.json"
        sq = json.load(open(side))["signal_quality"] if side.exists() else None
        summ = json.load(open(rd / "cap" / "shim_summary.json")) if (rd / "cap" / "shim_summary.json").exists() else None
        return p, sq, summ

    def matches(sq):
        return (sq is not None and abs(sq["target_mean"] - float(want.mean())) < 1e-5
                and abs(sq["target_std"] - float(want.std())) < 1e-5
                and sq["unique_target_values"] == len(np.unique(want)))
    p, sq, summ = shim_run("hf", f"holdout_features.{fld}")
    der = json.load(open(summ["target"]["derived_survivors"])) if summ and summ["target"].get("derived_survivors") else []
    same_rest = len(der) == len(rows) and all(
        {k: v for k, v in a_.items() if k != "holdout_quality"} == {k: v for k, v in b_.items() if k != "holdout_quality"}
        for a_, b_ in zip(der, rows))
    gate(f"W6 target holdout_features.{fld}: sidecar target statistics are that field's; rows otherwise unchanged",
         p.returncode == 0 and matches(sq) and same_rest and summ["target"]["original_sha256"] == sha(src),
         f"rc {p.returncode}; sidecar mean {sq and sq['target_mean']} vs {float(want.mean()):.6f}, "
         f"unique {sq and sq['unique_target_values']} vs {len(np.unique(want))}")
    p, sq, summ = shim_run("mut", f"holdout_features.{fld}", mutant="target_not_passed")
    gate("W6 mutant target_not_passed: applied, ran, caught by the statistics check",
         p.returncode == 0 and summ["target"].get("mutant") == "target_not_passed" and not matches(sq),
         f"sidecar mean {sq and sq['target_mean']}")
    bad_rows = json.load(open(src))
    del bad_rows[3]["holdout_hits"]
    badf = base / "w6_missing.json"
    badf.write_text(json.dumps(bad_rows))
    for tag, field, surv, needle in [("ref1", "features.score", src, "not allowed"),
                                     ("ref2", "holdout_hits", badf, "row 3 holdout_hits"),
                                     ("ref3", "holdout_hits", None, "exactly one '--survivors")]:
        p, sq, summ = shim_run(tag, field, survivors=surv)
        gate(f"W6 shim refuses {tag} ({needle})", p.returncode != 0 and needle in (p.stdout + p.stderr)
             and sq is None, (p.stdout + p.stderr).strip()[-160:])

    # ---------------------------------------------------------------- W8 ranker arms (ADDENDUM_2)
    sys.path.insert(0, str(WT))
    from survivor_scorer import SurvivorScorer
    import meta_prediction_optimizer_anti_overfit as mpo
    from models.model_factory import load_model
    w8 = base / "w8"
    w8.mkdir()
    rng = np.random.default_rng(11)
    N8, T8, L8, NG = 60, 30, 60, 20
    seeds8 = [int(x) for x in rng.choice(2 ** 32 - 1, size=N8, replace=False)]
    rows8 = [{"seed": s_, "score": 0.5, "features": {"f_good": 1.0 if r < NG else 0.0,
                                                    "f_noise": float(rng.uniform())},
              "metadata": {}, "holdout_hits": 0.0, "holdout_features": {}, "holdout_quality": float(rng.uniform())}
             for r, s_ in enumerate(seeds8)]
    sc8 = SurvivorScorer(prng_type="java_lcg", mod=1000)
    V8 = np.array([sc8._generate_sequence(s_, T8 + L8, skip=0)[T8:] for s_ in seeds8])
    y8 = [int(V8[g % NG, g]) for g in range(L8)]           # planted: a good survivor's vote is drawn
    train8 = [int(v) for v in rng.integers(0, 1000, T8)]
    ds8 = [{"date": (_dt.date(2001, 1, 1) + _dt.timedelta(days=t // 2)).isoformat(),
            "session": "midday" if t % 2 == 0 else "evening", "draw": v} for t, v in enumerate(train8 + y8)]
    (w8 / "survivors.json").write_text(json.dumps(rows8))
    (w8 / "label.json").write_text(json.dumps(y8))
    (w8 / "history.json").write_text(json.dumps(train8 + y8))
    (w8 / "daily3.json").write_text(json.dumps(ds8))
    fs8 = mpo.get_feature_schema_from_data(str(w8 / "survivors.json"),
                                           ["score", "confidence", "holdout_hits", "holdout_quality"])
    tpl8 = json.load(open(next((w1 / "origin_1" / "frozen" / "s42").glob("lightgbm/best_model.meta.json"))))
    tpl8["feature_schema"] = fs8
    (w8 / "template.meta.json").write_text(json.dumps(tpl8))
    # oracle: the vote harness itself, unlearned file_order ranking, k = pool = N, every label draw
    vo = w8 / "vote_oracle"
    pv = subprocess.run([PY, "-B", C.vote, "--survivors", str(w8 / "survivors.json"), "--dataset", str(w8 / "daily3.json"),
                         "--history", str(w8 / "history.json"), "--config", str(VCFG), "--k", str(N8),
                         "--pool-size", str(N8), "--block-start", str(T8), "--block-end", str(T8 + L8),
                         "--ranking", "file_order", "--data-cutoff-index", str(T8), "--workers", "2",
                         "--out-dir", str(vo), "--arm-id", "oracle"],
                        capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    oracle = {json.loads(l)["target"]["combined_index"]: json.loads(l)["pool"] for l in open(vo / "pools.jsonl")} \
        if pv.returncode == 0 else {}

    def ranker_run(obj, tag, mutant=None):
        out = w8 / f"{tag}_{obj}"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(WT), CUDA_VISIBLE_DEVICES="")
        env.pop("E2E_RANKER_MUTANT", None)
        if mutant:
            env["E2E_RANKER_MUTANT"] = mutant
        p = subprocess.run([PY, "-B", str(HERE / "e2e_step5_ranker.py"), "--survivors", str(w8 / "survivors.json"),
                            "--label-history", str(w8 / "label.json"), "--label-start", str(T8),
                            "--expect-label-sha256", sha(w8 / "label.json"),
                            "--sidecar-template", str(w8 / "template.meta.json"), "--pg-config", str(VCFG),
                            "--objective", obj, "--n-estimators", "60", "--max-depth", "3", "--workers", "2",
                            "--save-votes", "on", "--out-dir", str(out)], capture_output=True, text=True, env=env)
        return p, out

    def votes_equal(out):
        V = np.load(out / "votes.npy")
        return bool(oracle) and all(sorted(oracle[T8 + g]) == sorted(int(v) for v in V[:, g]) for g in range(L8)) \
            and all(oracle[T8 + g] == [int(v) for v in V[:, g]] for g in range(L8))

    def learned_good(out, fam):
        m = load_model(fam, str(next(out.glob("best_model.[jtc]*"))))
        X8 = np.array([[r["features"][n] for n in fs8["feature_names"]] for r in rows8], dtype=np.float32)
        sc = np.asarray(m.predict(X8), dtype=float)
        top = np.argsort(-sc, kind="stable")[:NG]
        return int(sum(1 for r in top if r < NG))

    gate("W8 vote oracle (vote harness, file_order, k = N on the label block) ran", pv.returncode == 0,
         pv.stderr.strip()[-200:])
    fams = {"xgb_rank_ndcg": "xgboost", "xgb_rank_pairwise": "xgboost", "lgbm_lambdarank": "lightgbm",
            "catboost_yetirank": "catboost"}
    for obj, fam in fams.items():
        p, out = ranker_run(obj, "ok")
        rr = json.load(open(out / "ranker_record.json")) if (out / "ranker_record.json").exists() else {}
        ro = rr.get("ranking_objective", {})
        ng = learned_good(out, fam) if p.returncode == 0 else -1
        gate(f"W8 {obj}: groups exact (votes = the vote harness's own pool at every label draw), "
             f"planted good survivors ranked on top", p.returncode == 0 and votes_equal(out) and ng >= NG - 2
             and ro.get("groups_total") == L8 and ro.get("items_per_group_N") == N8,
             f"rc {p.returncode}; good in top {NG}: {ng}; groups {ro.get('groups_used_train')}+{ro.get('groups_used_valid')}, "
             f"rows {ro.get('train_rows')}, valid NDCG {rr.get('training_metrics', {}).get('valid_ndcg_at_k')}")
    p, out = ranker_run("lgbm_lambdarank", "mut", mutant="relevance_shift")
    gate("W8 mutant relevance_shift: applied, ran, caught by the vote-equality gate",
         p.returncode == 0 and json.load(open(out / "ranker_record.json"))["mutant"] == "relevance_shift"
         and not votes_equal(out), f"rc {p.returncode}")
    # bounded rows: the same arm with negatives sampled
    out2 = w8 / "neg5"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(WT), CUDA_VISIBLE_DEVICES="")
    p2 = subprocess.run([PY, "-B", str(HERE / "e2e_step5_ranker.py"), "--survivors", str(w8 / "survivors.json"),
                         "--label-history", str(w8 / "label.json"), "--label-start", str(T8),
                         "--expect-label-sha256", sha(w8 / "label.json"), "--sidecar-template", str(w8 / "template.meta.json"),
                         "--pg-config", str(VCFG), "--objective", "lgbm_lambdarank", "--groups", "30",
                         "--negatives-per-group", "5", "--n-estimators", "30", "--workers", "2", "--out-dir", str(out2)],
                        capture_output=True, text=True, env=env)
    ro2 = json.load(open(out2 / "ranker_record.json"))["ranking_objective"] if p2.returncode == 0 else {}
    want_rows = None
    if p2.returncode == 0:
        pos = json.load(open(out2 / "ranker_record.json"))["positives_per_group"]
        want_rows = ro2["train_rows"]
    gate("W8 bounded size: --groups 30 --negatives-per-group 5 -> 30 groups (train+valid), rows = positives + 5 per train group",
         p2.returncode == 0 and ro2["groups_used_train"] + ro2["groups_used_valid"] == 30
         and ro2["train_rows"] == ro2["train_positives"] + 5 * ro2["groups_used_train"],
         f"rc {p2.returncode}; {ro2.get('groups_used_train')}+{ro2.get('groups_used_valid')} groups, rows {want_rows}, "
         f"positives {ro2.get('train_positives')}")
    p3 = subprocess.run([PY, "-B", str(HERE / "e2e_step5_ranker.py"), "--survivors", str(w8 / "survivors.json"),
                         "--label-history", str(w8 / "label.json"), "--label-start", str(T8),
                         "--expect-label-sha256", "0" * 64, "--sidecar-template", str(w8 / "template.meta.json"),
                         "--pg-config", str(VCFG), "--objective", "lgbm_lambdarank", "--out-dir", str(w8 / "refuse")],
                        capture_output=True, text=True, env=env)
    gate("W8 ranker refuses a label file whose sha256 is not the declared one",
         p3.returncode != 0 and "refuse" in (p3.stdout + p3.stderr) and not (w8 / "refuse").exists())
    # driver integration: two ranker arms on fixture origin 1, voted and graded
    w8d = base / "w8_driver"
    p = run_driver(driver_args(C, fx, w8d, origins="1", families="lightgbm", pools="20", sessions="midday",
                               choice="cv", **{"--ranker-arms": "lgbm_lambdarank,xgb_rank_ndcg"}))
    ok = p.returncode == 0
    if ok:
        r8 = json.load(open(w8d / "origin_1" / "origin_summary.json"))
        rr_rows = [g for g in r8["grades"] if g["role"] == "ranker"]
        ok = (len(rr_rows) == 2 and all(v["ok"] for v in r8["leak_checks"]["L7_ranker_inputs"].values())
              and all(not (Path(d["dir"]).stat().st_mode & 0o222) for d in r8["rankers"]["s42"].values())
              and {g["family"] for g in rr_rows} == {"lgbm_lambdarank", "xgb_rank_ndcg"})
    gate("W8 driver --ranker-arms: each ranker trained on [T, b_i) (L7), frozen read-only, voted and graded as its own arm",
         ok, f"rc {p.returncode}: {p.stdout.strip().splitlines()[-1][:200] if p.stdout.strip() else p.stderr[-200:]}")
    out = base / "w3_ranker_label_shift"
    p = run_driver(driver_args(C, fx, out, origins="1", families="lightgbm", pools="20", sessions="midday",
                               choice="cv", **{"--ranker-arms": "lgbm_lambdarank"}), mutant="ranker_label_shift")
    gate("W8 mutant ranker_label_shift: applied, ran, killed by L7 (rc 4)",
         p.returncode == 4 and "L7 origin 1" in p.stdout and
         json.load(open(out / "run_record.json"))["mutant"] == "ranker_label_shift",
         p.stdout.strip().splitlines()[-1][:200] if p.stdout.strip() else "")

    # ---------------------------------------------------------------- W9 full-vote ordering plumbing
    w9 = base / "w9_full_vote"
    p = run_driver(driver_args(C, fx, w9, origins="1", families="lightgbm", pools="20", sessions="midday",
                               choice="cv", **{"--vote-value-ordering": "full_vote"}))
    ok, det = p.returncode == 0, ""
    if ok:
        r9 = json.load(open(w9 / "origin_1" / "origin_summary.json"))
        pl = [json.loads(l) for l in open(w9 / "origin_1" / "vote" / "A1s42_o1_p20" / "pools.jsonl")]
        g9 = [g for g in r9["grades"] if g["pool_size"] == 20]
        ok = (all(len(x.get("value_scores") or []) == 1000 for x in pl)
              and all(g["rank_grader"] and g["rank_check"].startswith("full ordering") for g in g9))
        det = f"{len(pl)} pool records with value_scores; grader mean ranks {[round(g['rank_grader']['mean_rank'], 1) for g in g9]}, driver censored {[round(g['rank']['mean_rank'], 1) for g in g9]}"
    gate("W9 --vote-value-ordering full_vote: every pool record carries 1000 value scores; the grader ranks in them",
         ok, f"rc {p.returncode}; {det} {'' if ok else p.stdout[-300:]}")

    # ---------------------------------------------------------------- W10 pipeline switches
    w10_switches(C, fx, base, A, w1)
    # ---------------------------------------------------------------- W11, W12 (ADDENDUM_4)
    w11_wrappers(base, A)
    w12_passthroughs(C, fx, base, w1)

    # ---------------------------------------------------------------- W13 LL-3 family scope (ADDENDUM_2)
    w13_ll3_family(C, fx, base, w1)

    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps-without-rev", default=CAPS_WITHOUT_REV,
                    help="W10/W11: a FIXED git revision whose pipeline files lack the LL switches "
                         "(default: main before the LL landing; HEAD would have them once they land)")
    ap.add_argument("--caps-with-root", default=None,
                    help="W10/W11 non-vacuity: a tree whose pipeline files have the LL switches "
                         "(default: this tree when it has all three, else ~/tfm_worktrees/e2e-map)")
    ap.add_argument("--sections", default="W,G",
                    help="W = the walk-forward gates W1-W13 (and W7); G = the two-arm gates (item 7 U1). "
                         "Run them as two lanes side by side (each its own base dir)")
    ap.add_argument("--g-workers", type=int, default=8, help="G: driver runs side by side")
    ap.add_argument("--g-hooks", choices=("real", "stub"), default="real",
                    help="G: the hooks R0 runs with. real (default) = agents/walk_forward_gate.py "
                         "check_reservation / search_input_horizon (D13); stub = the fixture stub, only "
                         "for a tree without the gate lane's aliases (recorded; not evidence for them)")
    A = ap.parse_args()
    A.sections = {x.strip().upper() for x in A.sections.split(",") if x.strip()}
    if not A.sections or not A.sections <= {"W", "G"}:
        ap.error("--sections: W, G or W,G")
    if A.caps_with_root is None:
        A.caps_with_root = str(default_caps_with_root())
    print(f"W10/W11 sides: without = {A.caps_without_rev}; with = {A.caps_with_root}", flush=True)
    t_all = time.time()
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = WT / "data" / f"e2e_wf_selftest_{stamp}_{''.join(sorted(A.sections))}"
    base.mkdir(parents=True)
    C = Ctx()
    # The grader worktree is being edited by its own agent: run a sha-verified snapshot copy
    # (it imports nothing from its repo; provenance is off). The vote harness imports its own
    # repo, so it runs in place, pinned.
    (base / "pins").mkdir()
    shutil.copyfile(GRADER, base / "pins" / "e2e_grader.py")
    C.grader = str(base / "pins" / "e2e_grader.py")
    C.vote = str(snapshot_vote(base / "pins" / "vote"))
    C.vsha, C.gsha, C.csha = sha(C.vote), sha(C.grader), sha(VCFG)
    C.gsrc, C.vsrc = sha(GRADER), sha(VOTE)
    print(f"selftest dir {base}; pins vote {C.vsha} grader {C.gsha} (snapshot of {GRADER}) "
          f"config {C.csha}", flush=True)
    before = {r: (git_status(r), pycaches(r)) for r in (MAIN, VOTE.parents[2], GRADER.parents[2])}
    main_before = (git_status_all(MAIN), main_fingerprint(MAIN, MAIN_WRITE_TARGETS))

    fx = ST3.make_fixture(base / "fx", rows=80, n_train=200, n_hold=160)
    idx, _ = WF.load_dataset_index(Path(fx["dataset"]))

    if "W" in A.sections:
        rc = w_section(C, fx, base, A, idx)
        if rc:
            return rc
    if "G" in A.sections:
        g_section(C, fx, base, A)

    # ---------------------------------------------------------------- W7 no-write
    after = {r: (git_status(r), pycaches(r)) for r in before}
    main_after = (git_status_all(MAIN), main_fingerprint(MAIN, MAIN_WRITE_TARGETS))
    # Other agents edit the vote and grader worktrees concurrently, so their git status is
    # recorded, not gated. In the main tree every status line (ignored entries included) is gated
    # except those under docs/, which other sessions edit (recorded; MAIN_OTHER_SESSIONS); the
    # write targets are gated by content identity; every __pycache__ listing is gated.
    (g0, o0), (g1, o1) = status_split(main_before[0]), status_split(main_after[0])
    mdiff, odiff = sorted(g0 ^ g1), sorted(o0 ^ o1)
    tdiff = sorted(k for k in set(main_before[1]) | set(main_after[1])
                   if main_before[1].get(k) != main_after[1].get(k))
    gate("W7 main tree unchanged (git status with ignored entries, docs/ excepted; write targets by content); "
         "no new __pycache__ in the main tree, vote or grader worktree",
         not mdiff and not tdiff and all(after[r][1] == before[r][1] for r in before),
         f"main tree status lines that changed: {mdiff[:6]}; write targets changed: {tdiff[:6]}; "
         f"docs/ lines changed (other sessions, not gated): {odiff[:6]}; "
         f"sibling git status changed (other agents, not gated): "
         f"{[str(r) for r in before if r != MAIN and before[r][0] != after[r][0]]}")
    gate("W7 pinned snapshots unchanged (vote harness, grader, config)",
         (sha(C.vote), sha(C.grader), sha(VCFG)) == (C.vsha, C.gsha, C.csha),
         f"sources in their worktrees: vote {'unchanged' if sha(VOTE) == C.vsrc else 'CHANGED by its agent (snapshot used)'}, "
         f"grader {'unchanged' if sha(GRADER) == C.gsrc else 'CHANGED by its agent (snapshot used)'}")

    n_pass = sum(1 for _, ok in RESULTS if ok)
    summary = {"label": "DEVELOPMENT", "kind": "e2e_walk_forward_selftest", "dir": str(base),
               "pins": {"vote_snapshot": C.vsha, "vote_source_at_start": C.vsrc,
                        "grader_snapshot": C.gsha, "grader_source_at_start": C.gsrc,
                        "config": C.csha},
               "driver_sha256": sha(DRIVER), "shim_sha256": sha(SHIM), "selftest_sha256": sha(__file__),
               "g_hooks": A.g_hooks if "G" in A.sections else None,
               "gates": [{"name": n, "ok": o} for n, o in RESULTS], "passed": n_pass, "total": len(RESULTS),
               "wall_seconds": round(time.time() - t_all, 1)}
    (base / "selftest_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\n{n_pass} of {len(RESULTS)} gates pass; {summary['wall_seconds']} s; {base / 'selftest_summary.json'}")
    return 0 if n_pass == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
