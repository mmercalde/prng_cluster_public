"""[R-22] The Step 5 final NN fit uses every setting the Optuna best trial chose.

Defect (run06r2c, S88_20261207_015929/neural_net): best trial 15 = n_layers 3, layers 191/147/89, patience 19,
but best_model.pth was built [256,128,64] with patience 15. Cause: the final fit was handed
study.best_trial.params (Optuna's raw names n_layers/layer_i/patience) while the trainers read the sampled
config (hidden_layers/early_stopping_patience), so both fell back to their defaults. Keys whose raw and sampled
names agree (dropout, learning_rate, batch_size, epochs) did reach the fit.

Real Step 5 CLI, CPU only, a 240-row fixture, a 2-trial study, 2 folds. Every run is in its own copied code tree
(the two code files copied, everything else a symlink into this worktree); mutants are written into the copy,
never into the real source file.

Mutant credit is strict: the mutation text is replaced exactly once, the marker shows the mutated line ran, the
run exits 0, and the credited check is among the checks that fail.
"""
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CODE_FILES = ("meta_prediction_optimizer_anti_overfit.py", "train_single_trial.py")
OUTPUT_TOP = {".git", "data", "models", "diagnostics_outputs", "optuna_studies", "agents", "__pycache__",
              "logs", ".pytest_cache", "catboost_info"}
HIT = "__import__('r22_mutant_mark').hit()"
MARK_MODULE = 'import os\ndef hit():\n    open(os.environ["R22_MUTANT_MARK"], "a").write("hit\\n")\n    return True\n'
CLI_DROPOUT = 0.05
# [s129a Q1] an override above the worker clamp (train_single_trial.py clamps --dropout to [0.0, 0.9])
CLI_DROPOUT_HIGH = 0.95
CLAMPED_DROPOUT = 0.9


# ------------------------------------------------------------------------------------------- trees and runs
def _tracked(sub=""):
    args = ["git", "-C", str(REPO), "ls-tree", "--name-only", "HEAD"] + ([f"{sub}/"] if sub else [])
    return {n.rsplit("/", 1)[-1] for n in subprocess.run(args, capture_output=True, text=True,
                                                          check=True).stdout.split()}


def build_tree(dst: Path, mutation=None, fault=None):
    dst.mkdir(parents=True)
    top = _tracked()
    for e in REPO.iterdir():
        if e.name in OUTPUT_TOP or e.name in CODE_FILES or e.name not in top:
            continue
        os.symlink(e, dst / e.name)
    (dst / "models").mkdir()
    for e in (REPO / "models").iterdir():
        if e.name in _tracked("models") and (e.is_file() or e.name == "wrappers"):
            os.symlink(e, dst / "models" / e.name)
    shutil.copytree(REPO / "agents", dst / "agents", ignore=shutil.ignore_patterns("__pycache__"))
    for f in CODE_FILES:
        shutil.copyfile(REPO / f, dst / f)
    (dst / "r22_mutant_mark.py").write_text(MARK_MODULE)
    # [S115 R2] a scenario's fault (a defect the record must report) goes in first, then the mutant on top
    for change in (fault, mutation):
        if not change:
            continue
        rel, old, new = change
        s = (dst / rel).read_text()
        assert s.count(old) == 1, f"mutant text not found exactly once in {rel}: {old[:80]!r}"
        (dst / rel).write_text(s.replace(old, new))
        assert (dst / rel).read_text().count(new) == 1
    return dst


def make_fixture(out: Path):
    names = [l for l in (REPO / "tests/fixtures/runH_step3_feature_names.txt").read_text().splitlines()
             if l and not l.startswith("#")]
    r = random.Random(20261206)
    rows = []
    for _ in range(240):
        feats = {n: round(r.gauss(0.0, 1.0), 6) for n in names}
        feats["score"] = round(r.random(), 6)
        feats["confidence"] = round(r.random(), 6)
        rows.append({"seed": r.randrange(2 ** 32), "features": feats, "score": feats["score"],
                     "holdout_hits": float(r.randrange(0, 4)), "holdout_quality": round(r.random(), 6)})
    s5 = out / "fixture_survivors.json"
    s5.write_text(json.dumps(rows))
    lot = out / "fixture_lottery.json"
    lot.write_text(json.dumps([r.randrange(1000) for _ in range(300)]))
    return s5, lot


def run_step5(tree: Path, s5: Path, lot: Path, extra=()):
    (tree / "holdout_history.json").write_text(json.dumps(list(range(60))))
    mark = tree / "mutant.mark"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", R22_MUTANT_MARK=str(mark))
    argv = [sys.executable, "-B", str(tree / "meta_prediction_optimizer_anti_overfit.py"),
            "--survivors", str(s5), "--lottery-data", str(lot), "--model-type", "neural_net",
            "--trials", "2", "--k-folds", "2", "--holdout-draws", "60", "--device", "cpu",
            "--output-dir", str(tree / "models" / "reinforcement")] + list(extra)
    p = subprocess.run(argv, cwd=tree, env=env, capture_output=True, text=True, timeout=1800)
    (tree / "cli.log").write_text(f"argv {argv}\nrc {p.returncode}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}")
    return {"rc": p.returncode, "tree": tree, "marks": mark.read_text().count("hit") if mark.exists() else 0,
            "extra": list(extra)}


# ------------------------------------------------------------------------------------------- observations
def best_trial_params(tree: Path):
    """The study's best trial, read straight from the sqlite storage (minimise or maximise per the study)."""
    dbs = sorted((tree / "optuna_studies").glob("step5_neural_net_*.db"))   # Step 5 names its own study and db
    assert len(dbs) == 1, f"expected one Step 5 study db in {tree / 'optuna_studies'}: {dbs}"
    con = sqlite3.connect(f"file:{dbs[0]}?mode=ro&immutable=1", uri=True)
    try:
        direction = con.execute("SELECT direction FROM study_directions").fetchone()[0]
        rows = con.execute("SELECT t.trial_id, v.value FROM trials t JOIN trial_values v ON v.trial_id=t.trial_id "
                           "WHERE t.state='COMPLETE'").fetchall()
        tid = (max if direction == "MAXIMIZE" else min)(rows, key=lambda r: r[1])[0]
        params = {}
        for name, val, dist in con.execute("SELECT param_name, param_value, distribution_json FROM trial_params "
                                           "WHERE trial_id=?", (tid,)):
            d = json.loads(dist)
            if d["name"] == "IntDistribution":
                val = int(val)
            elif d["name"] == "CategoricalDistribution":
                val = d["attributes"]["choices"][int(val)]
            params[name] = val
        return params
    finally:
        con.close()


def checkpoint_layers(tree: Path):
    import torch
    ck = torch.load(tree / "models/reinforcement/best_model.pth", map_location="cpu", weights_only=False)
    lin = [tuple(v.shape) for k, v in ck["state_dict"].items() if k.endswith(".weight") and v.dim() == 2]
    return [s[0] for s in lin[:-1]], ck


def observe(run):
    tree = run["tree"]
    best = best_trial_params(tree)
    layers, ck = checkpoint_layers(tree)
    meta = json.loads((tree / "models/reinforcement/best_model.meta.json").read_text())
    return {"best": best, "best_layers": [best[f"layer_{i}"] for i in range(best["n_layers"])],
            "ck_layers": layers, "ck": ck, "meta": meta}


def checks_default(o):
    """Named checks for a run with no CLI override. Returns {name: (ok, detail)}."""
    best, ffs = o["best"], o["meta"].get("final_fit_settings") or {}
    built, chosen = ffs.get("built_with") or {}, ffs.get("chosen") or {}
    want = {"hidden_layers": o["best_layers"], "dropout": best["dropout"], "learning_rate": best["learning_rate"],
            "batch_size": best["batch_size"], "epochs": best["epochs"], "early_stopping_patience": best["patience"]}
    return {
        "C1_checkpoint_layers_equal_best_trial": (o["ck_layers"] == o["best_layers"],
                                                  f"ckpt {o['ck_layers']} best {o['best_layers']}"),
        "C2_checkpoint_dropout_equal_best_trial": (o["ck"]["dropout"] == best["dropout"],
                                                   f"ckpt {o['ck']['dropout']} best {best['dropout']}"),
        "C3_meta_built_with_equals_best_trial": ({k: built.get(k) for k in want} == want and ffs.get("match") is True
                                                 and ffs.get("mismatched_keys") == [],
                                                 f"built {built} want {want} match {ffs.get('match')}"),
        "C4_meta_chosen_equals_best_trial": ({k: chosen.get(k) for k in want} == want,
                                             f"chosen {chosen} want {want}"),
        "C6_meta_hyperparameters_unchanged_raw": (o["meta"].get("hyperparameters") == best
                                                  and ffs.get("optuna_params") == best,
                                                  f"hyperparameters {o['meta'].get('hyperparameters')}"),
    }


def checks_dropout_override(o):
    """[S115 R2] --dropout reaches every trial worker and the final fit, so the trial and the final model trained
    with the same dropout: the record shows the override on the chosen side and no mismatch."""
    best, ffs = o["best"], o["meta"].get("final_fit_settings") or {}
    chosen, built = ffs.get("chosen") or {}, ffs.get("built_with") or {}
    ov = (ffs.get("overrides") or {}).get("dropout") or {}
    return {
        "C1_checkpoint_layers_equal_best_trial": (o["ck_layers"] == o["best_layers"],
                                                  f"ckpt {o['ck_layers']} best {o['best_layers']}"),
        "C5_no_false_dropout_mismatch": (ffs.get("match") is True and ffs.get("mismatched_keys") == []
                                         and chosen.get("dropout") == CLI_DROPOUT
                                         and built.get("dropout") == CLI_DROPOUT and o["ck"]["dropout"] == CLI_DROPOUT,
                                         f"match {ffs.get('match')} mismatched {ffs.get('mismatched_keys')} chosen "
                                         f"dropout {chosen.get('dropout')} built {built.get('dropout')} "
                                         f"ckpt {o['ck']['dropout']}"),
        "C7_override_recorded_with_sampled_value": (ov == {"source": "cli --dropout", "requested": CLI_DROPOUT,
                                                           "trial_sampled": best["dropout"],
                                                           "in_force": CLI_DROPOUT, "clamped": False},
                                                    f"overrides.dropout {ov}"),
    }


def checks_dropout_clamped(o):
    """[s129a Q1] --dropout 0.95: the worker clamps it to 0.9 in every trial and in the final fit, so trial and
    final model used the same 0.9. The record's chosen side is the effective (clamped) value and match is true;
    the raw request and the sampled value stay as provenance."""
    best, ffs = o["best"], o["meta"].get("final_fit_settings") or {}
    chosen, built = ffs.get("chosen") or {}, ffs.get("built_with") or {}
    ov = (ffs.get("overrides") or {}).get("dropout") or {}
    return {
        "C9_clamped_override_matches": (ffs.get("match") is True and ffs.get("mismatched_keys") == []
                                        and chosen.get("dropout") == CLAMPED_DROPOUT
                                        and built.get("dropout") == CLAMPED_DROPOUT
                                        and o["ck"]["dropout"] == CLAMPED_DROPOUT,
                                        f"match {ffs.get('match')} mismatched {ffs.get('mismatched_keys')} chosen "
                                        f"dropout {chosen.get('dropout')} built {built.get('dropout')} "
                                        f"ckpt {o['ck']['dropout']}"),
        "C10_clamp_provenance_recorded": (ov == {"source": "cli --dropout", "requested": CLI_DROPOUT_HIGH,
                                                 "trial_sampled": best["dropout"], "in_force": CLAMPED_DROPOUT,
                                                 "clamped": True}, f"overrides.dropout {ov}"),
    }


def checks_dropout_real_mismatch(o):
    """[S115 R2] fault: the final worker ignores --dropout (the trials do not), so the final model really differs
    from the best trial. The record must still say so."""
    ffs = o["meta"].get("final_fit_settings") or {}
    best, built = o["best"], ffs.get("built_with") or {}
    return {
        "C8_real_dropout_mismatch_reported": (ffs.get("match") is False and ffs.get("mismatched_keys") == ["dropout"]
                                              and built.get("dropout") == best["dropout"]
                                              and o["ck"]["dropout"] == best["dropout"]
                                              and (ffs.get("chosen") or {}).get("dropout") == CLI_DROPOUT,
                                              f"match {ffs.get('match')} mismatched {ffs.get('mismatched_keys')} "
                                              f"built dropout {built.get('dropout')} ckpt {o['ck']['dropout']}"),
    }


# [S115 R2] the fault for scenario dropout_fault: the final fit (--save-model) ignores --dropout; trials keep it
FINAL_IGNORES_DROPOUT = ("train_single_trial.py", "    if dropout_override is not None:\n",
                         "    if dropout_override is not None and '--save-model' not in sys.argv:\n")


# ------------------------------------------------------------------------------------------- mutants
MUTANTS = {
    # today's behaviour: the final fit gets the raw Optuna params
    "M1_restore_raw_best_params": (
        ("meta_prediction_optimizer_anti_overfit.py",
         "        self.best_fit_config = {**self.best_config,\n",
         f"        self.best_fit_config = dict(self.best_config) if {HIT} else {{**self.best_config,\n"),
        "default", "C1_checkpoint_layers_equal_best_trial"),
    # the final worker ignores the tuned patience (final fit only, trials untouched)
    "M2_final_worker_drops_patience": (
        ("train_single_trial.py",
         "    patience = params.get('early_stopping_patience', 15)\n",
         f"    patience = 15 if ('--save-model' in sys.argv and {HIT}) else params.get('early_stopping_patience', 15)\n"),
        "default", "C3_meta_built_with_equals_best_trial"),
    # the record copies chosen into built, so a real mismatch is hidden
    "M3_record_hides_mismatch": (
        ("meta_prediction_optimizer_anti_overfit.py",
         '        built = (result or {}).get("built_with")\n',
         f'        built = dict(chosen) if {HIT} else (result or {{}}).get("built_with")\n'),
        "dropout_fault", "C8_real_dropout_mismatch_reported"),
    # [S115 R2] the chosen side keeps the trial's sampled dropout: the false mismatch is back
    "M4_chosen_ignores_override": (
        ("meta_prediction_optimizer_anti_overfit.py",
         '                chosen["dropout"] = _eff\n',
         f'                chosen["dropout"] = chosen["dropout"] if {HIT} else _eff\n'),
        "dropout", "C5_no_false_dropout_mismatch"),
    # [s129a Q1] the chosen side records the raw request, not the worker's clamp: the false 0.95-vs-0.9
    # mismatch Beta reproduced is back
    "M5_chosen_records_raw_request": (
        ("meta_prediction_optimizer_anti_overfit.py",
         "                _eff = max(0.0, min(0.9, _d))\n",
         f"                _eff = _d if {HIT} else max(0.0, min(0.9, _d))\n"),
        "dropout_clamp", "C9_clamped_override_matches"),
}
SCENARIOS = {"default": ((), checks_default, None),
             "dropout": (("--dropout", str(CLI_DROPOUT)), checks_dropout_override, None),
             "dropout_clamp": (("--dropout", str(CLI_DROPOUT_HIGH)), checks_dropout_clamped, None),
             "dropout_fault": (("--dropout", str(CLI_DROPOUT)), checks_dropout_real_mismatch, FINAL_IGNORES_DROPOUT)}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("r22")
    s5, lot = make_fixture(out)
    jobs = {f"base_{n}": (None, n) for n in SCENARIOS}
    if os.environ.get("R22_SKIP_MUTANTS") != "1":
        jobs.update({m: (spec[0], spec[1]) for m, spec in MUTANTS.items()})

    def go(item):
        name, (mutation, scen) = item
        tree = build_tree(out / name, mutation, SCENARIOS[scen][2])
        return name, run_step5(tree, s5, lot, SCENARIOS[scen][0])

    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        return dict(ex.map(go, jobs.items()))


def _evaluate(run, scen):
    assert run["rc"] == 0, (run["tree"] / "cli.log").read_text()[-3000:]
    return SCENARIOS[scen][1](observe(run))


@pytest.mark.parametrize("scen", list(SCENARIOS))
def test_base(runs, scen):
    run = runs[f"base_{scen}"]
    res = _evaluate(run, scen)
    for name, (ok, detail) in res.items():
        print(f"[{'PASS' if ok else 'FAIL'}] base_{scen} {name}: {detail}")
    assert run["marks"] == 0
    assert all(ok for ok, _ in res.values()), {k: d for k, (ok, d) in res.items() if not ok}


@pytest.mark.skipif(os.environ.get("R22_SKIP_MUTANTS") == "1", reason="R22_SKIP_MUTANTS=1")
@pytest.mark.parametrize("mutant", list(MUTANTS))
def test_mutant_killed_strict(runs, mutant):
    _, scen, credited = MUTANTS[mutant]
    run = runs[mutant]
    res = _evaluate(run, scen)
    failed = [k for k, (ok, _) in res.items() if not ok]
    print(f"[MUTANT] {mutant}: marks {run['marks']} rc {run['rc']} failed {failed} "
          f"credited {credited}: {res[credited][1]}")
    assert run["marks"] > 0, "mutated line never ran"
    assert credited in failed, f"credited check {credited} did not fire; failed={failed}"
