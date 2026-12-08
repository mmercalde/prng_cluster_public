"""[R-22 LightGBM] Step 5's in-process LightGBM trainer applies the subsample Optuna chose (subsample_freq 1), and the
R-22 final_fit_settings record shows what the fitted booster was built with.

Defect (s113a, LightGBM 4.6.0): MultiModelTrainer._train_lightgbm passed Optuna's 'subsample' with no
'subsample_freq'. LightGBM uses subsample (bagging_fraction) only when subsample_freq > 0, and the default is 0, so
every trial and the final fit trained on all rows: subsample 0.6 and 1.0 gave identical predictions.
Owner ruling 2026-12-06 22:13 (logs/e2e_session/OWNER_RULING_lgbm_subsample_freq_20261206.txt): "Make it work: add
subsample_freq: 1".

Real Step 5 CLI, CPU only (S88_FORCE_LGBM_CPU=1), the learnable 240-row fixture of the R-22 CatBoost test, 2 folds,
each run in its own copied code tree (helpers of tests/test_r22_nn_final_fit_settings.py).
- 'base': a 2-trial study; the saved model, the record and the best trial must agree.
- 's06' / 's10': the same study name is pre-created in the run's own tree with an enqueued trial whose settings are
  identical except subsample 0.6 / 1.0, enqueued twice, and Step 5 runs --trials 2 (--trials 1 is single-shot mode,
  no Optuna), so the final fit uses exactly those settings.
  The two saved models must have seen the same training rows (L6) and predict differently on a fixed matrix (L5).
  Step 5's train/test split is np.random.permutation with no seed (_create_splits), so two runs would train on
  different rows and differ for that reason alone. Every run here therefore starts with numpy's global RNG seeded,
  through a sitecustomize.py on PYTHONPATH (test harness only; Step 5 code is not edited; it shadows the system
  sitecustomize, on Ubuntu the apport hook, in these children only).

Mutant credit is strict: the mutation text is replaced exactly once, the marker shows the mutated line ran in every
run of the job, every run exits 0, and the credited check is among the checks that fail.

[s127a Q7] The R-22 subsample_freq-0 mismatch flag (mpo:3136-3139) is bound here: the 'freq0' job runs the trainer
with subsample_freq 0 (the fault mutation), so a chosen subsample below 1 (pinned s06) has no effect and the record
must flag 'subsample_freq' in mismatched_keys (L7). The ML4 mutant deletes the flag branch on top of the same fault;
L7 then turns red. Deleting the branch alone cannot be observed (with subsample_freq 1 nothing is flagged), which is
why the mutant carries the fault — the differential against the 'freq0' job (same fault, branch intact, L7 green) is
what the deletion changes.
"""
import json
import math
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_r22_nn_final_fit_settings as nn  # noqa: E402  (tree builder)
import test_r22_catboost_final_fit_settings as cb  # noqa: E402  (learnable fixture)

HIT = nn.HIT
MPO = "meta_prediction_optimizer_anti_overfit.py"
PINNED = {"n_estimators": 150, "max_depth": 6, "learning_rate": 0.05, "colsample_bytree": 1.0}
SUBSAMPLES = {"s06": 0.6, "s10": 1.0}
SITECUSTOMIZE = "import numpy\nnumpy.random.seed(20261207)  # [R-22 LightGBM test] same split in every run\n"
# model-file name -> Optuna/sklearn name; the model file prints 6 significant digits
FILE_KEYS = {"num_iterations": "n_estimators", "max_depth": "max_depth", "learning_rate": "learning_rate",
             "bagging_fraction": "subsample", "bagging_freq": "subsample_freq", "feature_fraction": "colsample_bytree"}


def run_step5_lgb(tree: Path, s5: Path, lot: Path, trials: int):
    import subprocess
    (tree / "holdout_history.json").write_text(json.dumps(list(range(60))))
    mark = tree / "mutant.mark"
    (tree / "_r22_seed").mkdir()
    (tree / "_r22_seed" / "sitecustomize.py").write_text(SITECUSTOMIZE)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", S88_FORCE_LGBM_CPU="1", R22_MUTANT_MARK=str(mark),
               PYTHONPATH=str(tree / "_r22_seed"))
    argv = [sys.executable, "-B", str(tree / MPO),
            "--survivors", str(s5), "--lottery-data", str(lot), "--model-type", "lightgbm",
            "--trials", str(trials), "--k-folds", "2", "--holdout-draws", "60", "--device", "cpu",
            "--output-dir", str(tree / "models" / "reinforcement")]
    p = subprocess.run(argv, cwd=tree, env=env, capture_output=True, text=True, timeout=1800)
    (tree / "cli.log").write_text(f"argv {argv}\nrc {p.returncode}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}")
    return {"rc": p.returncode, "tree": tree, "marks": mark.read_text().count("hit") if mark.exists() else 0}


def study_db(tree: Path) -> Path:
    dbs = sorted((tree / "optuna_studies").glob("step5_lightgbm_*.db"))
    assert len(dbs) == 1, f"expected one Step 5 lightgbm study db in {tree / 'optuna_studies'}: {dbs}"
    return dbs[0]


def precreate_pinned_study(tree: Path, study_name: str, subsample: float):
    import optuna
    (tree / "optuna_studies").mkdir()
    st = optuna.create_study(study_name=study_name, direction="maximize",
                             storage=f"sqlite:///{tree / 'optuna_studies' / study_name}.db")
    for _ in range(2):  # --trials 1 is Step 5's single-shot mode (no Optuna), so two identical trials
        st.enqueue_trial({**PINNED, "subsample": subsample})


# ------------------------------------------------------------------------------------------- observations
def best_trial_params(tree: Path):
    con = sqlite3.connect(f"file:{study_db(tree)}?mode=ro&immutable=1", uri=True)
    try:
        rows = con.execute("SELECT t.trial_id, v.value FROM trials t JOIN trial_values v ON v.trial_id=t.trial_id "
                           "WHERE t.state='COMPLETE'").fetchall()
        tid = max(rows, key=lambda x: x[1])[0]  # Step 5 studies maximize
        params = {}
        for name, val, dist in con.execute("SELECT param_name, param_value, distribution_json FROM trial_params "
                                           "WHERE trial_id=?", (tid,)):
            params[name] = int(val) if json.loads(dist)["name"] == "IntDistribution" else val
        return params
    finally:
        con.close()


def saved_model(tree: Path):
    """What the saved booster file says it was built with, and its predictions on a fixed matrix."""
    import lightgbm as lgb
    import numpy as np
    path = tree / "models/reinforcement/best_model.txt"
    params = {}
    for line in path.read_text().splitlines():
        if line.startswith("[") and ": " in line:
            k, v = line[1:].rstrip("]").split(": ", 1)
            if k in FILE_KEYS:
                params[FILE_KEYS[k]] = float(v)
    infos = [l for l in path.read_text().splitlines() if l.startswith("feature_infos=")]
    b = lgb.Booster(model_file=str(path))
    X = np.random.RandomState(20261207).normal(size=(200, b.num_feature()))
    return {"params": params, "tree_count": int(b.num_trees()), "pred": b.predict(X), "feature_infos": infos}


def observe(run):
    tree = run["tree"]
    return {"best": best_trial_params(tree), "model": saved_model(tree),
            "meta": json.loads((tree / "models/reinforcement/best_model.meta.json").read_text())}


def _close6(a, b):
    # 6 significant digits round to within 5e-6 relative
    return a is not None and b is not None and math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-12)


def _l7(built, chosen, ffs):
    """[s127a Q7] When subsample_freq is not in effect (0) and the chosen subsample is below 1, the R-22 record
    must flag 'subsample_freq' in mismatched_keys. Vacuous-true when no such mismatch applies."""
    if float(built.get("subsample_freq") or 0) >= 1 or float(chosen.get("subsample", 1.0)) >= 1.0:
        return True, "no subsample_freq mismatch applies (freq>=1 or subsample>=1)"
    return "subsample_freq" in (ffs.get("mismatched_keys") or []), \
        f"mismatched_keys {ffs.get('mismatched_keys')}"


def checks_single(o, tag):
    best, mdl, ffs = o["best"], o["model"], o["meta"].get("final_fit_settings") or {}
    built, chosen = ffs.get("built_with") or {}, ffs.get("chosen") or {}
    return {
        f"L1_{tag}_saved_model_built_with_best_trial_and_freq_1": (
            all(_close6(mdl["params"].get(k), best[k]) for k in best)
            and mdl["params"].get("subsample_freq") == 1.0 and mdl["tree_count"] == best["n_estimators"],
            f"model {mdl['params']} trees {mdl['tree_count']} best {best}"),
        f"L2_{tag}_record_built_is_saved_model_and_matches_chosen": (
            all(_close6(built.get(k), v) for k, v in mdl["params"].items())
            and built.get("subsample_freq") == 1 and built.get("tree_count") == mdl["tree_count"]
            and ffs.get("match") is True and ffs.get("mismatched_keys") == [],
            f"built {built} model {mdl['params']} match {ffs.get('match')} mismatched {ffs.get('mismatched_keys')}"),
        f"L3_{tag}_record_chosen_equals_best_trial": (
            {k: chosen.get(k) for k in best} == best and o["meta"].get("hyperparameters") == best,
            f"chosen {chosen} best {best} hyperparameters {o['meta'].get('hyperparameters')}"),
        f"L7_{tag}_subsample_freq_0_mismatch_flagged": _l7(built, chosen, ffs),
    }


def checks(obs):
    res = {}
    for tag, o in obs.items():
        res.update(checks_single(o, tag))
    for tag, ss in SUBSAMPLES.items():
        o = obs[tag]
        res[f"L4_{tag}_pinned_trial_ran_with_subsample_{ss}"] = (
            o["best"] == {**PINNED, "subsample": ss}, f"best {o['best']}")
    fi6, fi10 = obs["s06"]["model"]["feature_infos"], obs["s10"]["model"]["feature_infos"]
    res["L6_s06_and_s10_trained_on_the_same_rows"] = (
        len(fi6) == 1 and fi6 == fi10, "feature_infos equal" if fi6 == fi10 else "feature_infos differ (split differs)")
    import numpy as np
    d = float(np.max(np.abs(obs["s06"]["model"]["pred"] - obs["s10"]["model"]["pred"])))
    res["L5_predictions_at_subsample_0.6_differ_from_1.0"] = (d > 1e-9, f"max |pred06 - pred10| = {d:.3e}")
    return res


# ------------------------------------------------------------------------------------------- mutants
_FREQ = "            'subsample_freq': 1,\n"
# [s127a Q7] the fault under the ML4 mutant (and the 'freq0' baseline job): subsample_freq 0 in the trainer, so a
# chosen subsample below 1 has no effect and the R-22 record must flag it (L7).
Q7_FREQ0 = (MPO, _FREQ, f"            'subsample_freq': 0 if {HIT} else 1,\n")
Q7_BRANCH_DEL = (
    MPO,
    "            # [R-22 LightGBM] a chosen subsample below 1 is in effect only with subsample_freq >= 1\n"
    "            if self.model_type == \"lightgbm\" and float(chosen.get(\"subsample\", 1.0)) < 1.0 \\\n"
    "                    and not (built.get(\"subsample_freq\") or 0) >= 1:\n"
    "                mismatched = sorted(mismatched + [\"subsample_freq\"])\n",
    "            # [ML4 mutant] subsample_freq-0 mismatch flag branch deleted\n")
Q7_CHECK = "L7_s06_subsample_freq_0_mismatch_flagged"
MUTANTS = {
    # the defect: the trainer passes no subsample_freq (LightGBM default 0)
    "ML1_subsample_freq_removed": (
        (MPO, _FREQ, f"            **({{}} if {HIT} else {{'subsample_freq': 1}}),\n"),
        "L5_predictions_at_subsample_0.6_differ_from_1.0"),
    "ML2_subsample_freq_0": (
        (MPO, _FREQ, f"            'subsample_freq': 0 if {HIT} else 1,\n"),
        "L5_predictions_at_subsample_0.6_differ_from_1.0"),
    # the record copies chosen into built instead of reading the fitted booster
    "ML3_record_copies_chosen": (
        (MPO, '        built = (result or {}).get("built_with")\n',
         f'        built = dict(chosen) if {HIT} else (result or {{}}).get("built_with")\n'),
        "L2_base_record_built_is_saved_model_and_matches_chosen"),
    # [s127a Q7] the mismatch-flag branch is deleted (on top of the Q7_FREQ0 fault): L7 turns red
    "ML4_subsample_freq_flag_branch_deleted": (
        Q7_BRANCH_DEL, Q7_CHECK),
}
# jobs whose mutation runs on top of a fault (the fault goes into the tree first, the mutant on top)
JOB_FAULTS = {"ML4_subsample_freq_flag_branch_deleted": Q7_FREQ0}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("r22lgb")
    s5, lot = cb.make_fixture(out)
    # job -> (mutation, fault); the fault goes into the tree first, the mutant on top
    jobs = {"base": (None, None)}
    if os.environ.get("R22_SKIP_MUTANTS") != "1":
        jobs.update({m: (spec[0], JOB_FAULTS.get(m)) for m, spec in MUTANTS.items()})
    jobs["freq0"] = (None, Q7_FREQ0)   # [s127a Q7] baseline: subsample_freq 0, flag branch intact
    workers = max(1, min(8, os.cpu_count() or 1))

    def go_base(item):
        name, (mutation, fault) = item
        return name, run_step5_lgb(nn.build_tree(out / name / "base", mutation, fault), s5, lot, trials=2)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        bases = dict(ex.map(go_base, jobs.items()))

    def go_pinned(item):
        (name, tag), (mutation, fault) = item
        tree = nn.build_tree(out / name / tag, mutation, fault)
        assert bases[name]["rc"] == 0, (bases[name]["tree"] / "cli.log").read_text()[-3000:]
        precreate_pinned_study(tree, study_db(bases[name]["tree"]).stem, SUBSAMPLES[tag])
        return (name, tag), run_step5_lgb(tree, s5, lot, trials=2)

    items = [((name, tag), jobs[name]) for name in jobs for tag in SUBSAMPLES]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        pinned = dict(ex.map(go_pinned, items))
    return {name: {"base": bases[name], **{tag: pinned[(name, tag)] for tag in SUBSAMPLES}} for name in jobs}


def _evaluate(job):
    for tag, run in job.items():
        assert run["rc"] == 0, f"{tag}: " + (run["tree"] / "cli.log").read_text()[-3000:]
    return checks({tag: observe(run) for tag, run in job.items()})


def test_base(runs):
    job = runs["base"]
    res = _evaluate(job)
    for name, (ok, detail) in res.items():
        print(f"[{'PASS' if ok else 'FAIL'}] base {name}: {detail}")
    assert all(run["marks"] == 0 for run in job.values())
    assert all(ok for ok, _ in res.values()), {k: d for k, (ok, d) in res.items() if not ok}


def test_q7_freq0_flag_fires(runs):
    """[s127a Q7] The freq0 job: trainer passes subsample_freq 0 (fault), the record's flag branch is intact, so
    the pinned s06 run (chosen subsample 0.6) must carry 'subsample_freq' in mismatched_keys (L7)."""
    job = runs["freq0"]
    res = _evaluate(job)
    print(f"[Q7] freq0: {Q7_CHECK} {res[Q7_CHECK]}")
    assert all(run["marks"] > 0 for run in job.values()), \
        f"fault line did not run in every run: { {t: run['marks'] for t, run in job.items()} }"
    assert res[Q7_CHECK][0], res[Q7_CHECK][1]


@pytest.mark.skipif(os.environ.get("R22_SKIP_MUTANTS") == "1", reason="R22_SKIP_MUTANTS=1")
@pytest.mark.parametrize("mutant", list(MUTANTS))
def test_mutant_killed_strict(runs, mutant):
    credited = MUTANTS[mutant][1]
    job = runs[mutant]
    res = _evaluate(job)
    failed = [k for k, (ok, _) in res.items() if not ok]
    marks = {tag: run["marks"] for tag, run in job.items()}
    print(f"[MUTANT] {mutant}: marks {marks} failed {failed} credited {credited}: {res[credited][1]}")
    assert all(m > 0 for m in marks.values()), f"mutated line did not run in every run: {marks}"
    assert credited in failed, f"credited check {credited} did not fire; failed={failed}"
