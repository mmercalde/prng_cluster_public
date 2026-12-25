"""Exercise the compare CLI and child split on synthetic rows, with tiny CPU NN fits."""

from datetime import datetime
import importlib.util
import inspect
import json
import logging
from math import nextafter
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from train_single_trial import train_neural_net


CHECKPOINTS = {
    "neural_net": "best_model.pth",
    "lightgbm": "best_model.txt",
    "xgboost": "best_model.json",
    "catboost": "best_model.cbm",
}
PERMUTATION = np.random.RandomState(42).permutation(200)


@pytest.fixture
def optimizer(monkeypatch):
    # The CLI imports Optuna eagerly. Supply only the import names when it is absent.
    # A mistaken call into optimization fails since the stub provides no Optuna API.
    if importlib.util.find_spec("optuna") is None:
        optuna = ModuleType("optuna")
        optuna.trial = SimpleNamespace(FixedTrial=object)
        samplers = ModuleType("optuna.samplers")
        samplers.TPESampler = None
        monkeypatch.setitem(sys.modules, "optuna", optuna)
        monkeypatch.setitem(sys.modules, "optuna.samplers", samplers)
    path = Path(__file__).resolve().parents[1] / "meta_prediction_optimizer_anti_overfit.py"
    spec = importlib.util.spec_from_file_location("b196_optimizer", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 24, tzinfo=tz)

    monkeypatch.setattr(module, "datetime", FixedClock)
    monkeypatch.setattr(module, "_s88_now_utc", lambda: "20261224_000000")
    monkeypatch.setattr(module, "initialize_cuda_early", lambda: False)
    for key in os.environ.copy():
        if key.startswith("S88_"):
            monkeypatch.delenv(key)
    return module


def step5_argv(root, *, perturb=False):
    features = np.arange(200, dtype=float)
    features[PERMUTATION[100]] = np.nan
    if perturb:
        features[PERMUTATION[40:60]] = 9999
    rows = [{"seed": i, "features": {"a": features[i], "b": i % 7,
                                      "holdout_quality": (i % 17) / 20}}
            for i in range(200)]
    (root / "rows.json").write_text(json.dumps(rows))
    (root / "train.json").write_text("[1, 2, 3]")
    (root / "holdout.json").write_text("[4]")
    return ["optimizer.py", "--survivors", "rows.json", "--lottery-data", "train.json",
            "--holdout-history", "holdout.json", "--split-seed", "42", "--trials", "2",
            "--record-training-input", "off"]


@pytest.fixture
def compare(tmp_path, monkeypatch, optimizer):
    def run(label, fraction=None, *, perturb=False, fail_model=None, extra=()):
        root = tmp_path / label
        root.mkdir()
        monkeypatch.chdir(root)
        commands, children = [], {}

        def stop_at_fit(self, *, n_trials):
            assert n_trials == 2
            children[self.model_type] = self
            Path("models/reinforcement", CHECKPOINTS[self.model_type]).write_text(self.model_type)
            Path(os.environ["S88_COMPARE_CHILD_SIDECAR"]).write_text(json.dumps({
                "data_context": self.data_context,
                "training_metrics": {"r2": list(CHECKPOINTS).index(self.model_type) / 10},
            }))
            raise FitBoundary

        def child(cmd, *, env, **_):
            assert all(isinstance(token, str) for token in cmd)
            commands.append(cmd.copy())
            model = cmd[cmd.index("--model-type") + 1]
            if model == fail_model:
                return subprocess.CompletedProcess(cmd, 1)
            with monkeypatch.context() as patch:
                patch.setattr(sys, "argv", cmd[1:])
                for key, value in env.items():
                    patch.setenv(key, value)
                with pytest.raises(FitBoundary):
                    optimizer.main()
            return subprocess.CompletedProcess(cmd, 0)

        monkeypatch.setattr(optimizer.AntiOverfitMetaOptimizer, "run", stop_at_fit)
        monkeypatch.setattr(subprocess, "run", child)
        argv = [*step5_argv(root, perturb=perturb), "--compare-models", *extra]
        if fraction is not None:
            argv.extend(["--test-holdout", fraction])
        monkeypatch.setattr(sys, "argv", argv)
        try:
            rc = optimizer.main()
        except SystemExit as exc:
            rc = exc.code
        return SimpleNamespace(root=root, rc=rc, commands=commands, children=children)

    return run


class FitBoundary(Exception):
    pass


def summary(run):
    path, = (run.root / "diagnostics_outputs").glob("compare_models_summary_S88_*.json")
    return json.loads(path.read_text())


def test_every_family_splits_and_records_requested_fraction(compare):
    run = compare("requested", "0.30")
    assert run.rc == 0
    assert run.children.keys() == CHECKPOINTS.keys()
    assert {name: len(child.X_test) for name, child in run.children.items()} == dict.fromkeys(CHECKPOINTS, 60)
    for cmd, child in zip(run.commands, run.children.values(), strict=True):
        assert cmd.count("--test-holdout") == 1
        assert float(cmd[cmd.index("--test-holdout") + 1]) == 0.30
        assert child.test_holdout_pct == 0.30
        np.testing.assert_array_equal(child.test_indices, PERMUTATION[:60])
        assert child.split_record["n_test"] == 60
    record = {"passed": 0.30}
    report = summary(run)
    assert report["compare_test_holdout"] == record
    archived = run.root / "models/reinforcement/compare_models" / report["run_id"]
    for name in CHECKPOINTS:
        saved = json.loads((archived / name / "best_model.meta.json").read_text())
        assert saved["data_context"]["compare_test_holdout"] == record


def test_precise_fraction_and_study_identity(compare):
    baseline = compare("baseline")
    requested = compare("precise", "0.307")
    same_rows = compare("same_rows", "0.309")
    assert baseline.rc == requested.rc == same_rows.rc == 0
    assert requested.children.keys() == baseline.children.keys() == same_rows.children.keys() == CHECKPOINTS.keys()
    for model, current in requested.children.items():
        assert current.test_holdout_pct == 0.307
        assert current.study_name == baseline.children[model].study_name
        identity = current._s115_fit_identity()
        previous = baseline.children[model]._s115_fit_identity()
        trial = SimpleNamespace(params={"example": 1}, number=0,
                                user_attrs={current.S115_FIT_IDENTITY_ATTR: previous})
        study = SimpleNamespace(get_trials=lambda **_: [trial])
        problems, = current._s115_identity_problems(study, identity)
        assert "n_test 40 -> 61" in problems
        assert "train_val_sha256" in problems
        assert current._s115_identity_problems(study, previous) == []
        assert identity == same_rows.children[model]._s115_fit_identity()


def test_default_command_and_files(compare, capsys, monkeypatch):
    omitted = compare("default")
    omitted_output = capsys.readouterr()
    assert "compare_test_holdout" not in summary(omitted)
    files = {p.relative_to(omitted.root): p.read_bytes() for p in omitted.root.rglob("*") if p.is_file()}
    monkeypatch.chdir(omitted.root.parent)
    omitted.root.rename(omitted.root.with_name("first-run"))
    explicit = compare("default", "0.2")
    assert capsys.readouterr() == omitted_output
    for run in (omitted, explicit):
        assert run.rc == 0
        assert "compare_test_holdout" not in summary(run)
        for model, cmd in zip(CHECKPOINTS, run.commands, strict=True):
            expected = [
                sys.executable, str(run.root / "optimizer.py"), "--survivors", "rows.json",
                "--lottery-data", "train.json", "--model-type", model, "--trials", "2",
                "--holdout-history", str(run.root / "holdout.json"), "--split-seed", "42",
            ]
            if model == "neural_net":
                expected.extend(["--normalize-features", "--use-leaky-relu"])
            expected.extend(["--record-training-input", "off"])
            assert cmd == expected
            child = run.children[model]
            assert child.split_record["n_test"] == 40
            assert "compare_test_holdout" not in child.data_context
    assert [child.study_name for child in omitted.children.values()] == [
        child.study_name for child in explicit.children.values()]
    assert files == {
        p.relative_to(explicit.root): p.read_bytes() for p in explicit.root.rglob("*") if p.is_file()}


def fit_scalers(child, root):
    import torch

    assert not torch.cuda.is_available()
    X, y = child.X_train_val, child.y_train_val
    # Replay the production Optuna CV and final-fit slicing on the real child split.
    folds = list(KFold(n_splits=child._s115_effective_folds(), shuffle=True, random_state=42).split(X))
    n_val = int(len(X) * 0.2)
    folds.append((np.arange(len(X) - n_val), np.arange(len(X) - n_val, len(X))))
    scalers = []
    signature = inspect.signature(train_neural_net)
    for index, (train, val) in enumerate(folds):
        path = root / f"scaler_{index}.pth"
        bound = signature.bind(X[train], y[train], X[val], y[val],
                               params={"hidden_layers": [4], "epochs": 1}, save_path=str(path),
                               normalize_features=child._cli_normalize, use_leaky_relu=child._cli_leaky,
                               nan_fill="train_mean")
        train_neural_net(*bound.args, **bound.kwargs)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        scalers.append((checkpoint["scaler_mean"], checkpoint["scaler_scale"],
                        checkpoint["nan_fill_zero_columns"]))
    return scalers


def test_nn_boundary_perturbation_leaves_all_scalers_equal(compare):
    before = compare("plain", "0.30")
    after = compare("perturbed", "0.30", perturb=True)
    left = fit_scalers(before.children["neural_net"], before.root)
    right = fit_scalers(after.children["neural_net"], after.root)
    assert len(left) == len(right) == 6  # five CV folds plus final fit
    changed = [i for i, (a, b) in enumerate(zip(left, right, strict=True))
               if not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2])]
    assert changed == [], f"scalers changed at indices {changed} (index 5 is final)"


def test_invalid_parent_never_starts_child(compare, capsys):
    run = compare("invalid", "1.0")
    assert run.rc == 1
    assert run.commands == []
    assert not (run.root / "diagnostics_outputs").exists()
    assert "refused before any family ran" in capsys.readouterr().err


def test_failure_does_not_restart_a_child_and_later_families_get_fraction(compare):
    run = compare("failed", "0.30", fail_model="neural_net")
    assert run.rc == 0
    assert [cmd[cmd.index("--model-type") + 1] for cmd in run.commands] == list(CHECKPOINTS)
    assert all(cmd.count("--test-holdout") == 1 for cmd in run.commands)
    assert {child.split_record["n_test"] for child in run.children.values()} == {60}
    assert summary(run)["models"]["neural_net"]["returncode"] == 1


def test_requested_fraction_with_watcher_fold_and_diagnostics_defaults(compare):
    run = compare("watcher_options", "0.30",
                  extra=("--apply-compare-k-folds", "--k-folds", "20",
                         "--enable-diagnostics", "--diagnostics-level", "full"))
    assert run.rc == 0
    assert run.children.keys() == CHECKPOINTS.keys()
    for cmd, child in zip(run.commands, run.children.values(), strict=True):
        assert cmd.count("--test-holdout") == 1
        assert cmd[cmd.index("--test-holdout") + 1] == "0.3"
        assert cmd.count("--k-folds") == 1 and cmd[cmd.index("--k-folds") + 1] == "20"
        assert cmd.count("--enable-diagnostics") == 1
        assert child._cli_enable_diagnostics and child._cli_diagnostics_level == "full"
        assert child.data_context["compare_k_folds"]["effective"] == 20
        assert child.data_context["compare_test_holdout"] == {"passed": 0.30}
        np.testing.assert_array_equal(child.test_indices, PERMUTATION[:60])
    assert summary(run)["compare_test_holdout"] == {"passed": 0.30}


def test_requested_fraction_below_default(compare):
    run = compare("below_default", "0.1379")
    assert run.rc == 0
    assert run.children.keys() == CHECKPOINTS.keys()
    for cmd, child in zip(run.commands, run.children.values(), strict=True):
        assert cmd.count("--test-holdout") == 1
        assert cmd[cmd.index("--test-holdout") + 1] == "0.1379"
        assert child.test_holdout_pct == 0.1379
        assert child.split_record["n_test"] == 27
        np.testing.assert_array_equal(child.test_indices, PERMUTATION[:27])
        assert child.data_context["compare_test_holdout"] == {"passed": 0.1379}
    report = summary(run)
    assert report["compare_test_holdout"] == {"passed": 0.1379}
    archived = run.root / "models/reinforcement/compare_models" / report["run_id"]
    for name in CHECKPOINTS:
        saved = json.loads((archived / name / "best_model.meta.json").read_text())
        assert saved["data_context"]["compare_test_holdout"] == {"passed": 0.1379}


def test_single_model_record_has_split_without_compare_fraction(tmp_path, monkeypatch, optimizer):
    monkeypatch.chdir(tmp_path)
    argv = [*step5_argv(tmp_path), "--model-type", "neural_net",
            "--device", "cpu", "--test-holdout", "0.1379"]

    def save_synthetic_checkpoint(self, *, n_trials):
        assert n_trials == 2
        checkpoint = Path(self.output_dir) / CHECKPOINTS[self.model_type]
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"synthetic checkpoint")
        self.best_checkpoint_path = str(checkpoint)
        self.best_model_type = self.model_type
        self.best_metrics = self._compute_final_metrics({"r2": 0.3})
        self.save_best_model()
        return self.best_config, self.best_metrics

    monkeypatch.setattr(optimizer.AntiOverfitMetaOptimizer, "run", save_synthetic_checkpoint)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exited:
        optimizer.main()
    assert exited.value.code == 0
    saved = json.loads((tmp_path / "models/reinforcement/best_model.meta.json").read_text())
    assert saved["step5_split"]["n_test"] == 27
    assert "compare_test_holdout" not in saved["data_context"]


@pytest.mark.parametrize("mode", ["compare", "single"])
@pytest.mark.parametrize("rows,share,n_test,reason", [
    (10, nextafter(0.1, 0), 0, "empty test split"),
    (10, 0.1, 1, None),
    (10, nextafter(0.6, 0), 5, None),
    (10, 0.6, 6, "empty final training or validation split"),
    (200, 0.985, 197, "empty final training or validation split"),
    (200, 0.995, 199, "empty final training or validation split"),
    (50, 0.2, 10, None),
], ids=["lower-refuse", "lower-allow", "upper-allow", "upper-refuse",
        "three-left", "one-left", "watcher-share"])
def test_holdout_cut_before_any_family(tmp_path, monkeypatch, optimizer, capsys,
                                      mode, rows, share, n_test, reason):
    monkeypatch.chdir(tmp_path)
    argv = step5_argv(tmp_path)
    path = Path("rows.json")
    path.write_text(json.dumps(json.loads(path.read_text())[:rows]))
    assert int(rows * share) == n_test
    options = ["--compare-models"] if mode == "compare" else ["--model-type", "neural_net"]
    monkeypatch.setattr(sys, "argv", [*argv, *options, "--device", "cpu", "--test-holdout", str(share)])
    started = []

    def start_family(*_args, **_kwargs):
        started.append(mode)
        raise FitBoundary

    monkeypatch.setattr(optimizer, "_s88_run_compare_models", start_family)
    monkeypatch.setattr(optimizer.AntiOverfitMetaOptimizer, "run", start_family)
    if reason is None:
        with pytest.raises(FitBoundary):
            optimizer.main()
        assert started == [mode]
    else:
        with pytest.raises(SystemExit) as exited:
            optimizer.main()
        assert exited.value.code == 1
        assert started == []
        line, = [line for line in capsys.readouterr().err.splitlines() if "[B136]" in line]
        assert line.startswith(
            f"ERROR: [B136] Step 5 refused before any family ran: "
            f"--test-holdout {share!r} leaves an {reason} on {rows} survivor rows"
        )
        assert line.endswith(": a command fault, not a fit failure")


@pytest.mark.parametrize("rows,folds,singletons", [(17, 17, 17), (39, 20, 1), (40, 20, 0)])
def test_single_row_fold_warning(tmp_path, monkeypatch, optimizer, caplog, rows, folds, singletons):
    monkeypatch.chdir(tmp_path)
    cls = optimizer.AntiOverfitMetaOptimizer
    job = cls.__new__(cls)
    job.logger = logging.getLogger("b196.one_row")
    job.model_type = "xgboost"
    job.k_folds = 20
    job.X_train_val = np.arange(rows, dtype=float).reshape(-1, 1)
    job.y_train_val = job.X_train_val[:, 0] ** 2
    job.X = job.X_train_val
    job.device = "cpu"
    job.start_time = optimizer.datetime.now()
    job.survivors_file = "synthetic-rows.json"
    job.compare_models = False
    job.parent_run_id = None
    job.output_dir = "models"
    job.signal_quality = {"signal_status": "synthetic"}
    job.feature_schema = {"feature_schema_hash": "synthetic"}
    job.data_context = {"compare_k_folds": {"effective": folds}, "fingerprint_hash": "synthetic"}
    monkeypatch.setattr(job, "_sample_hyperparameters", lambda trial: {"synthetic": True})
    monkeypatch.setattr(job, "_ch14_emit_inline_tree_report", lambda *_: None)
    validation_sizes = []

    def train(_model, X_train, y_train, X_val, y_val, **_):
        fit = LinearRegression().fit(X_train, y_train)
        validation_sizes.append(len(y_val))
        score = fit.score(X_val, y_val) if len(y_val) > 1 else 0.0
        def save_model(path):
            Path(path).write_text(json.dumps({
                "coefficients": fit.coef_.tolist(),
                "intercept": fit.intercept_,
            }, sort_keys=True))

        return {"model": SimpleNamespace(save_model=save_model), "metrics": {"r2": score}}

    job.trainer = optimizer.MultiModelTrainer(device="cpu", logger=job.logger)
    monkeypatch.setattr(job.trainer, "train_model", train)

    def open_study(_optuna, _sampler, name, storage, label, _jobs):
        # Exercise the production objective twice with nonzero trial numbers, as on study reuse.
        job._s115_identity = job._s115_fit_identity()
        job.study_reuse_record = {"name": name, "reused": True}
        study = SimpleNamespace()

        def optimize(objective, *, n_trials, n_jobs):
            assert (n_trials, n_jobs) == (2, 1)
            trials = []
            for number in (7, 8):
                attrs = {}
                trial = SimpleNamespace(number=number, params={}, set_user_attr=attrs.__setitem__)
                trial.value = objective(trial)
                trials.append((trial, attrs))
            study.best_trial = max((trial for trial, _ in trials), key=lambda trial: trial.value)
            Path("optuna_studies", f"{name}.json").write_text(json.dumps([
                [trial.number, trial.value, attrs] for trial, attrs in trials
            ], sort_keys=True))

        study.optimize = optimize
        return study, name, storage, label

    monkeypatch.setattr(job, "_s115_open_study", open_study)
    monkeypatch.setattr(optimizer.optuna.trial, "FixedTrial", lambda params: params)

    job._run_optuna_optimization(2)

    assert validation_sizes[:-1].count(1) == 2 * singletons
    assert len(validation_sizes) == 2 * folds + 1
    warnings = [r.message for r in caplog.records if "one validation row" in r.message]
    expected = (
        f"[S124] {rows} training rows across {folds} folds leave some folds with "
        "one validation row. Each such fold scores 0."
    )
    assert warnings == ([expected] if singletons else [])
