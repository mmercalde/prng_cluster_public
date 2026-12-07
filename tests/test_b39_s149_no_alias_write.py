"""B39 (2026-12-06): Step 1's per-trial callback must not write the finalizer-owned NPZ names.

TODO row B39: the [S149] per-trial checkpoint in window_optimizer_bayesian.py wrote
bidirectional_survivors_all.npz and bidirectional_survivors_binary.npz as regular files in the
process cwd when a trial ended with 1 to 9 unflushed bidirectional records. Since D3.5 those names
are compatibility symlinks owned by the finalizer, so utils/run_finalizer._bootstrap_root_aliases
raised PublicationError and Step 1 stopped (run06r2_20261206, 15:46).

Test shape follows Gemini X-B39-S149 R1 Q4 (owner 2026-12-06 16:37 "proceed"):
  * the callback runs inside the temp run root (chdir), because the old code wrote cwd-relative names;
  * a real Optuna study with one COMPLETE trial drives it (the write sat behind study.best_trial);
  * records carry the canonical keys, including 'seed' (a missing key was swallowed by try/except);
  * only the two alias names and the old '*.ckpt.tmp.npz' temps are checked (the callback also
    writes optimal_window_config.json, which is allowed);
  * a seam arm calls the finalizer's real _bootstrap_root_aliases on the root afterwards;
  * the same checks run against the code at 1af34ab and must FAIL there (non-vacuity).

Not covered here (stated, not claimed): a full finalize_run generation publish.
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

optuna = pytest.importorskip("optuna")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from utils import run_finalizer as RF  # noqa: E402

ALIASES = (RF.ALL_NPZ_NAME, RF.BINARY_NPZ_NAME)
BASE_REV = "1af34ab"   # last commit with the S149 write


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _records(n):
    return [{"seed": 1000 + i, "score": 0.5, "forward_match_rate": 0.5, "reverse_match_rate": 0.5,
             "window_size": 12, "offset": 1434, "skip_min": 0, "skip_max": 16, "skip_mode": "variable",
             "prng_type": "java_lcg_hybrid", "trial_number": 0} for i in range(n)]


def _make_root(root: Path):
    for name in ALIASES:
        os.symlink(f"{RF.ACCUMULATOR_DIRNAME}/{RF.CURRENT_POINTER_NAME}/{name}", root / name)


def _drive(mod, root: Path, n: int, monkeypatch):
    monkeypatch.chdir(root)
    acc = {"forward_count": 0, "reverse_count": 0, "bidirectional": _records(n)}
    cb = mod.create_incremental_save_callback(
        output_config_path="optimal_window_config.json",
        output_survivors_path="bidirectional_survivors.json",
        total_trials=1, survivor_accumulator=acc)
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda t: float(t.suggest_int("window_size", 12, 12)), n_trials=1, callbacks=[cb])
    assert study.trials[0].state.name == "COMPLETE"
    return acc


def _aliases_intact(root: Path):
    bad = []
    for name in ALIASES:
        p = root / name
        exp = f"{RF.ACCUMULATOR_DIRNAME}/{RF.CURRENT_POINTER_NAME}/{name}"
        if not os.path.islink(p):
            bad.append(f"{name}: not a symlink")
        elif os.readlink(p) != exp:
            bad.append(f"{name}: target {os.readlink(p)!r}")
    bad += [f"temp left: {p.name}" for p in root.glob("*.ckpt.tmp.npz")]
    return bad


@pytest.mark.parametrize("n", [1, 9])
def test_fixed_callback_leaves_aliases(tmp_path, monkeypatch, n):
    mod = _load(REPO / "window_optimizer_bayesian.py", f"wob_fixed_{n}")
    acc = _drive(mod, tmp_path, n, monkeypatch)
    assert _aliases_intact(tmp_path) == []
    assert len(acc["bidirectional"]) == n            # records untouched, still for the finalizer
    assert (tmp_path / "optimal_window_config.json").is_file()   # the allowed write happened
    RF._bootstrap_root_aliases(tmp_path)             # the finalizer seam: must not raise


@pytest.mark.parametrize("n", [1, 9])
def test_old_code_fails_the_same_checks(tmp_path, monkeypatch, n):
    """Non-vacuity: the checks above must catch the S149 write at BASE_REV."""
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_REV}:window_optimizer_bayesian.py"],
                         capture_output=True, text=True)
    if src.returncode != 0:
        pytest.skip(f"git show {BASE_REV} unavailable: {src.stderr[:200]}")
    old = tmp_path / "old_mod" / "window_optimizer_bayesian.py"
    old.parent.mkdir()
    old.write_text(src.stdout)
    root = tmp_path / "root"
    root.mkdir()
    _make_root(root)
    mod = _load(old, f"wob_old_{n}")
    _drive(mod, root, n, monkeypatch)
    bad = _aliases_intact(root)
    assert bad, "old code at BASE_REV left the aliases intact: the test would be vacuous"
    with pytest.raises(RF.PublicationError):
        RF._bootstrap_root_aliases(root)


@pytest.fixture(autouse=True)
def _root_with_aliases(request, tmp_path):
    if request.node.originalname == "test_fixed_callback_leaves_aliases":
        _make_root(tmp_path)
    yield
