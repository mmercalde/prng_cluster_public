"""[S115] Shared harness for tests/test_s115_*.py (not a test module): a copied code tree per run, a fixture, and
one real Step 5 CLI call, CPU only. The same tree pattern as tests/test_r22_nn_final_fit_settings.py: the code files
are copied (mutants are written into the copy, never into the real source), everything else tracked is a symlink.

Mutant credit is strict in the tests that use this: the mutation text is replaced exactly once, the marker shows
the mutated line ran, and the credited check is among the checks that fail.
"""
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CODE_FILES = ("meta_prediction_optimizer_anti_overfit.py", "train_single_trial.py")
SHIM_REL = "scripts/diagnostics/e2e_step5_shim.py"
OUTPUT_TOP = {".git", "data", "models", "diagnostics_outputs", "optuna_studies", "agents", "__pycache__",
              "logs", ".pytest_cache", "catboost_info", "scripts"}
HIT = "__import__('s115_mutant_mark').hit()"
MARK_MODULE = 'import os\ndef hit():\n    open(os.environ["S115_MUTANT_MARK"], "a").write("hit\\n")\n    return True\n'


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _tracked(sub=""):
    args = ["git", "-C", str(REPO), "ls-tree", "--name-only", "HEAD"] + ([f"{sub}/"] if sub else [])
    return {n.rsplit("/", 1)[-1] for n in subprocess.run(args, capture_output=True, text=True,
                                                          check=True).stdout.split()}


def build_tree(dst: Path, mutations=()):
    """mutations: (rel, old, new) triples; rel is a CODE_FILES name or SHIM_REL."""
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
    (dst / "scripts" / "diagnostics").mkdir(parents=True)
    shutil.copyfile(REPO / SHIM_REL, dst / SHIM_REL)
    for f in CODE_FILES:
        shutil.copyfile(REPO / f, dst / f)
    (dst / "s115_mutant_mark.py").write_text(MARK_MODULE)
    for rel, old, new in mutations:
        s = (dst / rel).read_text()
        assert s.count(old) == 1, f"mutant text not found exactly once in {rel}: {old[:80]!r}"
        (dst / rel).write_text(s.replace(old, new))
        assert (dst / rel).read_text().count(new) == 1
    return dst


def make_fixture(out: Path, n=240, seed=20261207):
    names = [l for l in (REPO / "tests/fixtures/runH_step3_feature_names.txt").read_text().splitlines()
             if l and not l.startswith("#")]
    r = random.Random(seed)
    rows = []
    for _ in range(n):
        feats = {k: round(r.gauss(0.0, 1.0), 6) for k in names}
        feats["score"] = round(r.random(), 6)
        feats["confidence"] = round(r.random(), 6)
        rows.append({"seed": r.randrange(2 ** 32), "features": feats, "score": feats["score"],
                     "holdout_hits": float(r.randrange(0, 4)), "holdout_quality": round(r.random(), 6)})
    s5 = out / "fixture_survivors.json"
    s5.write_text(json.dumps(rows))
    lot = out / "fixture_lottery.json"
    lot.write_text(json.dumps([r.randrange(1000) for _ in range(300)]))
    return s5, lot


def env_for(tree: Path):
    # PYTHONPATH = tree: under the E2E shim (runpy) sys.path[0] is the shim's folder, not the module's
    return dict(os.environ, CUDA_VISIBLE_DEVICES="", S88_FORCE_LGBM_CPU="1", PYTHONDONTWRITEBYTECODE="1",
                PYTHONPATH=str(tree),
                OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", S115_MUTANT_MARK=str(tree / "mutant.mark"))


def marks(tree: Path) -> int:
    m = tree / "mutant.mark"
    return m.read_text().count("hit") if m.exists() else 0


def step5_argv(tree: Path, s5: Path, lot: Path, model="lightgbm", trials=2, extra=()):
    return ["--survivors", str(s5), "--lottery-data", str(lot), "--model-type", model,
            "--trials", str(trials), "--k-folds", "2", "--holdout-draws", "60", "--device", "cpu",
            "--output-dir", str(tree / "models" / "reinforcement")] + list(extra)


def run_step5(tree: Path, s5: Path, lot: Path, model="lightgbm", trials=2, extra=(), shim_seed=None, tag="cli"):
    """One Step 5 CLI call with cwd = tree (as production). shim_seed: run it through the tree's E2E shim."""
    (tree / "holdout_history.json").write_text(json.dumps(list(range(60))))
    meta_p = tree / "models/reinforcement/best_model.meta.json"
    if meta_p.exists():
        meta_p.unlink()   # never read an earlier run's sidecar
    mod = [str(tree / "meta_prediction_optimizer_anti_overfit.py")]
    if shim_seed is None:
        argv = [sys.executable, "-B"] + mod + step5_argv(tree, s5, lot, model, trials, extra)
    else:
        argv = [sys.executable, "-B", str(tree / SHIM_REL), "--split-seed", str(shim_seed),
                "--capture-dir", str(tree / f"shim_{tag}"), "--script", mod[0], "--"] + \
            step5_argv(tree, s5, lot, model, trials, extra)
    p = subprocess.run(argv, cwd=tree, env=env_for(tree), capture_output=True, text=True, timeout=1800)
    (tree / f"{tag}.log").write_text(f"argv {argv}\nrc {p.returncode}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}")
    meta_p = tree / "models/reinforcement/best_model.meta.json"
    return {"rc": p.returncode, "tree": tree, "log": p.stdout + p.stderr,
            "meta": json.loads(meta_p.read_text()) if meta_p.exists() else None}
