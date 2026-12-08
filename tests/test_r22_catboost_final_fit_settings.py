"""[R-22 CatBoost] The Step 5 CatBoost model (every trial and the final fit) uses the iterations and depth Optuna chose.

Defect (run06r2c, catboost): best_model.meta.json said iterations 362, best_model.cbm had iterations 200 (195 trees).
Cause: _sample_hyperparameters (catboost branch) samples CatBoost's own names 'iterations'/'depth', while
MultiModelTrainer._train_catboost read only 'n_estimators'/'max_depth', so every trial and the final fit used its
defaults 200/8. Only learning_rate was really tuned.

Real Step 5 CLI, CPU only, a 240-row fixture, a 2-trial study, 2 folds, each run in its own copied code tree (the
helpers of tests/test_r22_nn_final_fit_settings.py). The fixture target is a smooth function of two features, so
the validation loss keeps falling and CatBoost's best-iteration trim (use_best_model) keeps nearly every tree: the
saved model's 'iterations' is held equal to the best trial's, and its tree count to within 90% of it (with an
eval_set the tree count can be below 'iterations' by design; run06r2c kept 195 of 200).

Mutant credit is strict: the mutation text is replaced exactly once, the marker shows the mutated line ran, the
run exits 0, and the credited check is among the checks that fail.
"""
import json
import os
import random
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_r22_nn_final_fit_settings as nn  # noqa: E402  (tree builder, Step 5 runner)

REPO = nn.REPO
HIT = nn.HIT
MPO = "meta_prediction_optimizer_anti_overfit.py"


def make_fixture(out: Path):
    """As the NN fixture, but holdout_quality (the Step 5 target) is a smooth function of two features."""
    names = [l for l in (REPO / "tests/fixtures/runH_step3_feature_names.txt").read_text().splitlines()
             if l and not l.startswith("#")]
    a, b = names[0], names[1]
    r = random.Random(20261206)
    rows = []
    for _ in range(240):
        feats = {n: round(r.gauss(0.0, 1.0), 6) for n in names}
        feats["score"] = round(r.random(), 6)
        feats["confidence"] = round(r.random(), 6)
        q = round(0.5 + 0.2 * feats[a] - 0.1 * feats[b] + 0.05 * feats[a] * feats[b], 6)
        rows.append({"seed": r.randrange(2 ** 32), "features": feats, "score": feats["score"],
                     "holdout_hits": float(r.randrange(0, 4)), "holdout_quality": q})
    s5 = out / "fixture_survivors.json"
    s5.write_text(json.dumps(rows))
    lot = out / "fixture_lottery.json"
    lot.write_text(json.dumps([r.randrange(1000) for _ in range(300)]))
    return s5, lot


def run_step5_cb(tree: Path, s5: Path, lot: Path):
    """nn.run_step5 with --model-type catboost (the NN runner's argv is swapped in a copy, nothing else)."""
    import subprocess
    (tree / "holdout_history.json").write_text(json.dumps(list(range(60))))
    mark = tree / "mutant.mark"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", R22_MUTANT_MARK=str(mark))
    argv = [sys.executable, "-B", str(tree / MPO),
            "--survivors", str(s5), "--lottery-data", str(lot), "--model-type", "catboost",
            "--trials", "2", "--k-folds", "2", "--holdout-draws", "60", "--device", "cpu",
            "--output-dir", str(tree / "models" / "reinforcement")]
    p = subprocess.run(argv, cwd=tree, env=env, capture_output=True, text=True, timeout=1800)
    (tree / "cli.log").write_text(f"argv {argv}\nrc {p.returncode}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}")
    return {"rc": p.returncode, "tree": tree, "marks": mark.read_text().count("hit") if mark.exists() else 0}


# ------------------------------------------------------------------------------------------- observations
def best_trial_params(tree: Path):
    dbs = sorted((tree / "optuna_studies").glob("step5_catboost_*.db"))
    assert len(dbs) == 1, f"expected one Step 5 catboost study db in {tree / 'optuna_studies'}: {dbs}"
    con = sqlite3.connect(f"file:{dbs[0]}?mode=ro&immutable=1", uri=True)
    try:
        direction = con.execute("SELECT direction FROM study_directions").fetchone()[0]
        rows = con.execute("SELECT t.trial_id, v.value FROM trials t JOIN trial_values v ON v.trial_id=t.trial_id "
                           "WHERE t.state='COMPLETE'").fetchall()
        tid = (max if direction == "MAXIMIZE" else min)(rows, key=lambda x: x[1])[0]
        params = {}
        for name, val, dist in con.execute("SELECT param_name, param_value, distribution_json FROM trial_params "
                                           "WHERE trial_id=?", (tid,)):
            if json.loads(dist)["name"] == "IntDistribution":
                val = int(val)
            params[name] = val
        return params
    finally:
        con.close()


def saved_model(tree: Path):
    from catboost import CatBoostRegressor
    m = CatBoostRegressor()
    m.load_model(str(tree / "models/reinforcement/best_model.cbm"))
    p = m.get_all_params()
    leaves = [int(x) for x in m.get_tree_leaf_counts()]
    # oblivious trees: every tree of depth d has 2**d leaves, so the leaf counts give the depth actually built
    depths = sorted({n.bit_length() - 1 for n in leaves})
    return {"iterations": int(p["iterations"]), "depth_param": int(p["depth"]), "tree_depths": depths,
            "tree_count": int(m.tree_count_), "learning_rate": float(p["learning_rate"])}


def observe(run):
    tree = run["tree"]
    return {"best": best_trial_params(tree), "cbm": saved_model(tree),
            "meta": json.loads((tree / "models/reinforcement/best_model.meta.json").read_text())}


def checks(o):
    best, cbm, ffs = o["best"], o["cbm"], o["meta"].get("final_fit_settings") or {}
    built, chosen = ffs.get("built_with") or {}, ffs.get("chosen") or {}
    return {
        # use_best_model keeps the best iteration, so the tree count may sit a little under 'iterations' even
        # on this fixture (measured: 559 and 558 of 559 under different load); exact on 'iterations', 90% on trees
        "K1_saved_tree_count_equals_best_trial_iterations": (
            cbm["iterations"] == best["iterations"] and 0.9 * best["iterations"] <= cbm["tree_count"] <= best["iterations"],
            f"cbm trees {cbm['tree_count']} iterations {cbm['iterations']} best {best['iterations']}"),
        "K2_saved_tree_depth_equals_best_trial_depth": (
            cbm["tree_depths"] == [best["depth"]] and cbm["depth_param"] == best["depth"],
            f"cbm tree depths {cbm['tree_depths']} depth param {cbm['depth_param']} best {best['depth']}"),
        "K3_meta_record_built_is_saved_model_and_matches_chosen": (
            {k: built.get(k) for k in ("iterations", "depth", "tree_count")}
            == {"iterations": cbm["iterations"], "depth": cbm["depth_param"], "tree_count": cbm["tree_count"]}
            and ffs.get("match") is True and ffs.get("mismatched_keys") == [],
            f"built {built} cbm {cbm} match {ffs.get('match')} mismatched {ffs.get('mismatched_keys')}"),
        "K4_meta_chosen_equals_best_trial": (
            {k: chosen.get(k) for k in ("iterations", "depth", "learning_rate")}
            == {k: best[k] for k in ("iterations", "depth", "learning_rate")},
            f"chosen {chosen} best {best}"),
        "K5_meta_hyperparameters_unchanged_raw": (
            o["meta"].get("hyperparameters") == best and ffs.get("optuna_params") == best,
            f"hyperparameters {o['meta'].get('hyperparameters')}"),
    }


# ------------------------------------------------------------------------------------------- mutants
_IT = "            'iterations': params.get('iterations', params.get('n_estimators', 200)),\n"
_DP = "            'depth': params.get('depth', params.get('max_depth', 8)),\n"
MUTANTS = {
    # today's behaviour: the trainer reads only the generic names
    "MC1_restore_n_estimators_name": (
        (MPO, _IT, f"            'iterations': params.get('n_estimators', 200) if {HIT} else 0,\n"),
        "K1_saved_tree_count_equals_best_trial_iterations"),
    "MC2_restore_max_depth_name": (
        (MPO, _DP, f"            'depth': params.get('max_depth', 8) if {HIT} else 0,\n"),
        "K2_saved_tree_depth_equals_best_trial_depth"),
    # the final fit alone is handed other iterations: the record must show the mismatch
    "MC3_final_fit_iterations_differ": (
        (MPO, "                hyperparameters=self.best_fit_config\n            )\n            self.best_model = result",
         f"                hyperparameters=({{**self.best_fit_config, 'iterations': 123}} if {HIT} else None)\n"
         "            )\n            self.best_model = result"),
        "K3_meta_record_built_is_saved_model_and_matches_chosen"),
    # the record copies chosen into built instead of reading the fitted model
    "MC4_record_copies_chosen": (
        (MPO, '        built = (result or {}).get("built_with")\n',
         f'        built = dict(chosen) if {HIT} else (result or {{}}).get("built_with")\n'),
        "K3_meta_record_built_is_saved_model_and_matches_chosen"),
}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("r22cb")
    s5, lot = make_fixture(out)
    jobs = {"base": None}
    if os.environ.get("R22_SKIP_MUTANTS") != "1":
        jobs.update({m: spec[0] for m, spec in MUTANTS.items()})

    def go(item):
        name, mutation = item
        return name, run_step5_cb(nn.build_tree(out / name, mutation), s5, lot)

    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        return dict(ex.map(go, jobs.items()))


def _evaluate(run):
    assert run["rc"] == 0, (run["tree"] / "cli.log").read_text()[-3000:]
    return checks(observe(run))


def test_base(runs):
    run = runs["base"]
    res = _evaluate(run)
    for name, (ok, detail) in res.items():
        print(f"[{'PASS' if ok else 'FAIL'}] base {name}: {detail}")
    assert run["marks"] == 0
    assert all(ok for ok, _ in res.values()), {k: d for k, (ok, d) in res.items() if not ok}


@pytest.mark.skipif(os.environ.get("R22_SKIP_MUTANTS") == "1", reason="R22_SKIP_MUTANTS=1")
@pytest.mark.parametrize("mutant", list(MUTANTS))
def test_mutant_killed_strict(runs, mutant):
    credited = MUTANTS[mutant][1]
    run = runs[mutant]
    res = _evaluate(run)
    failed = [k for k, (ok, _) in res.items() if not ok]
    print(f"[MUTANT] {mutant}: marks {run['marks']} rc {run['rc']} failed {failed} "
          f"credited {credited}: {res[credited][1]}")
    assert run["marks"] > 0, "mutated line never ran"
    assert credited in failed, f"credited check {credited} did not fire; failed={failed}"
