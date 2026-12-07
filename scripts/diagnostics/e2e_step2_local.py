#!/usr/bin/env python3
"""
scripts/diagnostics/e2e_step2_local.py -- NON-CERTIFYING DIAGNOSTIC. Item 7 Lane 1, unit U4.

The local Step 2 route (plan v3 §Q10, OQ-5 (b); build brief §2.3). One fresh scorer study on
one survivor NPZ, run on THIS machine, every write under its own run folder:

  1. refuse unless --run-dir is new and outside the forbidden roots (main tree, every
     ~/skipsw_run_*, /dev/shm/prng, ~/miner_staging, ~/miner_ledger_archive);
  2. HOME and cwd of every child = the run folder, because the worker writes
     Path.home()/distributed_prng_analysis/scorer_trial_results (scorer_trial_worker.py
     save_local_result); refuse unless os.path.realpath of that resolved write path is under
     the run folder;
  3. bind the NPZ to its generation (provenance.json artifact_sha256) and compute the search
     horizon (utils.search_horizon, --horizon-source, default search_bounds);
  4. run generate_scorer_jobs.py (fresh study in <run>/study.db), then each job's
     scorer_trial_worker.py <npz> <train> <holdout> <i> --params-json J locally (CPU:
     CUDA_VISIBLE_DEVICES=""), and tell the study each result;
  5. copy the study DB to <run>/study_snapshot.db, pick the winner by the rule fixed before
     generation (best value, ties by lowest trial number), write the config and its pin with
     utils.step2_config.write_config_and_pin, and write the provenance record
     tfm.step2.provenance.v1 (<run>/step2_provenance.json).

It never calls run_scorer_meta_optimizer.sh (that script pushes to the rigs), never ssh,
never a GPU. Running it on real survivors is an owner go (brief §6 P5); building it is not.
"""
from __future__ import annotations

import sys as _sys
_sys.dont_write_bytecode = True

import argparse
import concurrent.futures as cf
import datetime as _dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

from e2e_build_run_copy import forbidden_roots, is_under, resolve_out  # noqa: E402

LABEL = "NON-CERTIFYING DIAGNOSTIC"
PROVENANCE_SCHEMA = "tfm.step2.provenance.v1"
SELECTION_RULE = "best_value_ties_lowest_trial"
WORKER_RESULT_REL = Path("distributed_prng_analysis") / "scorer_trial_results"


class Refused(SystemExit):
    def __init__(self, msg: str):
        super().__init__(2)
        self.msg = msg


def refuse(msg):
    raise Refused(msg)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def child_env(run_dir: Path) -> dict:
    env = dict(os.environ)
    env.update(HOME=str(run_dir), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=str(REPO_ROOT))
    return env


def check_run_dir(run_dir: Path, extra_forbidden) -> Path:
    if run_dir.exists() or run_dir.is_symlink():
        refuse(f"--run-dir already exists: {run_dir}")
    res = resolve_out(run_dir)
    for root in forbidden_roots(extra_forbidden):
        if is_under(res, root) or res == root:
            refuse(f"--run-dir is under forbidden root {root}")
    return res


def check_worker_write_path(run_dir: Path) -> Path:
    """The worker writes Path.home()/distributed_prng_analysis/scorer_trial_results; with
    HOME=run_dir that must resolve under run_dir. Checked after the folder exists."""
    w = Path(run_dir) / WORKER_RESULT_REL
    real = Path(os.path.realpath(w))
    if not is_under(real, Path(os.path.realpath(run_dir))):
        refuse(f"worker write path {w} resolves to {real}, outside the run folder")
    for root in forbidden_roots([]):
        if is_under(real, root):
            refuse(f"worker write path {real} is under forbidden root {root}")
    return real


def run_route(args) -> dict:
    from utils.search_horizon import horizon_exclusive, HorizonError
    from utils.step2_config import write_config_and_pin, file_identity, sha256_file as _s2sha
    from utils.step2_provenance import recompute_winner

    npz = Path(args.npz).expanduser()
    train = Path(args.train_history).expanduser()
    hold = Path(args.holdout_history).expanduser()
    gdir = Path(args.generation_dir).expanduser()
    ds = Path(args.dataset).expanduser()
    worker = Path(args.worker).expanduser()
    jobgen = Path(args.job_generator).expanduser()
    for p, what in ((npz, "--npz"), (train, "--train-history"), (hold, "--holdout-history"),
                    (ds, "--dataset"), (worker, "--worker"), (jobgen, "--job-generator")):
        if not p.is_file():
            refuse(f"{what} is not a file: {p}")
    if args.trials < 1:
        refuse("--trials must be >= 1")
    run_dir = check_run_dir(Path(args.run_dir).expanduser(), args.forbid_root)

    # ---- generation binding and horizon (before any write) -------------------------
    prov_g = gdir / "provenance.json"
    if not prov_g.is_file():
        refuse(f"--generation-dir has no provenance.json: {gdir}")
    gprov = json.loads(prov_g.read_bytes())
    npz_sha = sha256_file(npz.resolve())
    if gprov.get("artifact_sha256") != npz_sha:
        refuse(f"NPZ sha256 {npz_sha} != generation artifact_sha256 {gprov.get('artifact_sha256')}")
    try:
        hz = horizon_exclusive(gdir, source=args.horizon_source, dataset_path=ds)
    except HorizonError as e:
        refuse(f"horizon: {e}")

    run_dir.mkdir(parents=True)
    (run_dir / WORKER_RESULT_REL).mkdir(parents=True)
    results_dir = check_worker_write_path(run_dir)
    env = child_env(run_dir)
    log = open(run_dir / "route.log", "a")

    # ---- jobs: a fresh study, or the preregistered one of an earlier run ---------------
    # The trial params are fixed before any worker runs: <run>/study_prereg.db and
    # scorer_jobs.json are that preregistration. --prereg-from <earlier run dir> reuses them
    # byte for byte (G07c: params held fixed while history files change).
    study_db = run_dir / "study.db"
    jobs_path = run_dir / "scorer_jobs.json"
    prereg = run_dir / "study_prereg.db"
    if args.prereg_from:
        src = Path(args.prereg_from).expanduser()
        try:
            sprov = json.loads((src / "step2_provenance.json").read_bytes())
        except (OSError, ValueError) as e:
            refuse(f"--prereg-from {src}: no readable step2_provenance.json ({e})")
        pr = sprov.get("preregistration") or {}
        for name, want in (("study_prereg.db", pr.get("study_prereg_sha256")),
                           ("scorer_jobs.json", pr.get("jobs_sha256"))):
            if not (src / name).is_file() or sha256_file(src / name) != want:
                refuse(f"--prereg-from {src}: {name} missing or changed since its run")
        study_name = sprov["study"]["name"]
        shutil.copyfile(src / "study_prereg.db", study_db)
        shutil.copyfile(src / "scorer_jobs.json", jobs_path)
    else:
        study_name = args.study_name or f"step2_local_{npz_sha[:12]}"
        cmd = [args.python, str(jobgen), "--trials", str(args.trials), "--survivors", str(npz),
               "--train-history", str(train), "--holdout-history", str(hold),
               "--study-name", study_name, "--study-db", f"sqlite:///{study_db}",
               "--output", str(jobs_path), "--sample-size", str(args.sample_size)]
        r = subprocess.run(cmd, cwd=run_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode != 0 or not jobs_path.is_file():
            refuse(f"job generator exited {r.returncode} (see {run_dir / 'route.log'})")
    shutil.copyfile(study_db, prereg)
    preregistration = {"study_prereg_sha256": sha256_file(prereg),
                       "jobs_sha256": sha256_file(jobs_path),
                       "reused_from": str(Path(args.prereg_from).resolve()) if args.prereg_from else None}
    jobs = json.loads(jobs_path.read_bytes())

    def params_of(job):
        for a in job.get("args", []):
            if isinstance(a, str) and a.startswith("{") and a.endswith("}"):
                return json.loads(a)
        refuse(f"job {job.get('job_id')} carries no params JSON")

    def run_one(i_job):
        i, job = i_job
        p = params_of(job)
        c = [args.python, str(worker), str(npz), str(train), str(hold), str(i),
             "--params-json", json.dumps(p)]
        with open(run_dir / f"worker_{i:04d}.log", "w") as wl:
            rc = subprocess.run(c, cwd=run_dir, env=env, stdout=wl, stderr=subprocess.STDOUT).returncode
        res_p = results_dir / f"trial_{i:04d}.json"
        res = json.loads(res_p.read_bytes()) if res_p.is_file() else {"status": "missing"}
        return i, p, rc, res

    with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        outcomes = sorted(ex.map(run_one, list(enumerate(jobs))))

    import optuna
    from optuna.trial import TrialState
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.load_study(study_name=study_name, storage=f"sqlite:///{study_db}")
    trial_log = []
    for i, p, rc, res in outcomes:
        tn = int(p["optuna_trial_number"])
        st = res.get("status")
        acc = res.get("accuracy")
        if st == "success" and isinstance(acc, (int, float)) and acc == acc and abs(acc) != float("inf"):
            study.tell(tn, float(acc))
            state = "COMPLETE"
        elif st == "pruned":
            study.tell(tn, state=TrialState.PRUNED)
            state = "PRUNED"
        else:
            study.tell(tn, state=TrialState.FAIL)
            state = "FAIL"
        trial_log.append({"job": i, "trial_number": tn, "rc": rc, "status": st, "state": state})
    del study

    # ---- selection on a snapshot ----------------------------------------------------
    snap = run_dir / "study_snapshot.db"
    shutil.copyfile(study_db, snap)
    snap_sha = sha256_file(snap)
    win = recompute_winner(snap, study_name)
    cfg_path = run_dir / "optimal_scorer_config.json"
    pin = write_config_and_pin(
        win["params"], cfg_path,
        producer={"study_name": study_name, "best_trial_number": win["trial_number"],
                  "route": "scripts/diagnostics/e2e_step2_local.py",
                  "selection_rule": SELECTION_RULE},
        inputs={"survivors_npz": file_identity(npz), "train_history": file_identity(train),
                "holdout_history": file_identity(hold)})
    worker_sha = sha256_file(worker)
    sel_inputs = []
    for item in args.selection_input or []:
        d = json.loads(item)
        sel_inputs.append({"path": str(Path(d["path"]).resolve()), "sha256": sha256_file(d["path"]),
                           "derived_from_ranges": [list(map(int, r)) for r in d["derived_from_ranges"]]})
    prov = {
        "schema": PROVENANCE_SCHEMA,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "label": LABEL,
        "producer": {"worker_sha256": worker_sha, "worker_path": str(worker.resolve()),
                     "job_generator_sha256": sha256_file(jobgen),
                     "objective_version": args.objective_version or f"scorer_trial_worker@{worker_sha}"},
        "study": {"name": study_name, "db_path": str(snap), "db_sha256_at_selection": snap_sha,
                  "n_trials": win["n_trials"], "sampler": "optuna default (generate_scorer_jobs.py)",
                  "seed": None, "budget": args.trials,
                  "search_space_sha256": hashlib.sha256(canonical(pin["search_space"])).hexdigest()},
        "selection_rule": SELECTION_RULE,
        "preregistration": preregistration,
        "objective_inputs": {"npz_sha256": npz_sha, "generation_id": gprov.get("generation_id"),
                             "horizon_exclusive": hz["horizon_exclusive"],
                             "horizon": hz},
        "selection_inputs": sel_inputs,
        "config_sha256": pin["config_sha256"],
        "pin_digest": pin["digest"],
        "trials": trial_log,
        "worker_write_path": str(results_dir),
    }
    pp = run_dir / "step2_provenance.json"
    pp.write_bytes(canonical(prov))
    log.close()
    return {"run_dir": str(run_dir), "config": str(cfg_path), "provenance": str(pp),
            "provenance_sha256": sha256_file(pp), "config_sha256": pin["config_sha256"],
            "pin_digest": pin["digest"], "horizon_exclusive": hz["horizon_exclusive"],
            "winner_trial": win["trial_number"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=f"{LABEL}: local Step 2 route (item 7 U4).")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--train-history", required=True)
    ap.add_argument("--holdout-history", required=True)
    ap.add_argument("--generation-dir", required=True,
                    help="the NPZ's generation folder (provenance.json)")
    ap.add_argument("--dataset", required=True, help="dataset the producing search sieved")
    ap.add_argument("--run-dir", required=True, help="new folder; every write goes here")
    ap.add_argument("--trials", type=int, required=True)
    ap.add_argument("--sample-size", type=int, default=25000)
    ap.add_argument("--jobs", type=int, default=1, help="workers side by side (CPU)")
    ap.add_argument("--study-name", default=None)
    ap.add_argument("--horizon-source", default="search_bounds",
                    choices=("search_record", "search_bounds", "trial_table"))
    ap.add_argument("--selection-input", action="append", default=[],
                    help='JSON {"path":..., "derived_from_ranges": [[s, e], ...]} (repeatable)')
    ap.add_argument("--objective-version", default=None)
    ap.add_argument("--prereg-from", default=None,
                    help="earlier run dir: reuse its preregistered study and jobs (params fixed)")
    ap.add_argument("--worker", default=str(REPO_ROOT / "scorer_trial_worker.py"))
    ap.add_argument("--job-generator", default=str(REPO_ROOT / "generate_scorer_jobs.py"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--forbid-root", action="append", default=[])
    args = ap.parse_args(argv)
    try:
        out = run_route(args)
    except Refused as e:
        print(f"[{LABEL}] REFUSED: {e.msg}", file=sys.stderr)
        return 2
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
