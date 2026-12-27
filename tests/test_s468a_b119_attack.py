"""[s468a] Claude attack on B119 fix round 2 (cx-b119h): compare mode passes --k-folds to its children behind
apply_compare_k_folds and records the fold counts, with a reason whenever no CV produced the score (owner ruling A,
2026-12-20) and k_folds narrowed to 3-20 wherever WATCHER or the loop can set it (owner ruling N1).

Every fit is stubbed or stopped at its entry; no real data, no GPU. The round-three regression tests cover
the N1-a, D1 and G1 findings. The remaining N4 finding is an owner-accepted limit.
"""

import inspect
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

import pytest

import meta_prediction_optimizer_anti_overfit as optimizer
from tests.scored_rows_stub import write_scored_rows

REPO = Path(__file__).resolve().parent.parent
ROWS = {"neural_net": 4, "lightgbm": 16, "xgboost": 14, "catboost": 30}
SCORES = {model: index / 10 for index, model in enumerate(ROWS)}
CHECKPOINTS = {"neural_net": "best_model.pth", "lightgbm": "best_model.txt",
               "xgboost": "best_model.json", "catboost": "best_model.cbm"}


class FitStubbed(Exception):
    pass


def _base(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for var in ("S88_COMPARE_MODELS_CHILD", "S88_COMPARE_FOLD_RECORD", "S88_COMPARE_CHILD_SIDECAR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(optimizer, "_item4_row_stamp_check", lambda *_: None)
    monkeypatch.setattr(optimizer, "_b136_input_fault", lambda *_, **__: None)
    monkeypatch.setattr(optimizer, "r16_holdout_record", lambda *_: {"draw_count": 1})
    monkeypatch.setattr(optimizer, "initialize_cuda_early", lambda: False)
    Path("history.json").write_text("[1]")
    write_scored_rows()     # Step 5 opens the scored file itself (tests/scored_rows_stub.py)
    return ["optimizer.py", "--survivors", "stub.json", "--lottery-data", "history.json",
            "--record-training-input", "off"]


# --- Child level: the REAL run() / _run_single_model() decide whether CV runs ----------------------------------------

def _child(tmp_path, monkeypatch, trials, *, degenerate=False):
    """Constructor stubbed; the real run() and _run_single_model(). The single-shot trainer, the Optuna (KFold) entry
    and the degenerate sidecar writer are stubbed; each records the compare_k_folds receipt it would have written."""
    argv = _base(tmp_path, monkeypatch)
    cls = optimizer.AntiOverfitMetaOptimizer
    constructor = inspect.signature(cls.__init__)
    seen = {}

    class Trainer:
        def train_model(self_t, model_type, *a, **k):
            seen["path"] = "single-shot"
            raise FitStubbed

    def init(self, **kwargs):
        bound = constructor.bind(self, **kwargs)
        self.model_type = bound.arguments["model_type"]
        self.k_folds = bound.arguments["k_folds"]
        self.compare_models = False
        self.X_train_val = [[0.0]] * 30
        self.y_train_val = [0.0] * 30
        self.data_context = {"fingerprint_hash": "stub"}
        self.signal_quality = ({"prediction_allowed": False, "signal_status": "degenerate",
                                "unique_target_values": 1, "target_variance": 0.0,
                                "nonzero_ratio": 0.0} if degenerate else {"prediction_allowed": True})
        self.logger = logging.getLogger("s468a")
        self.trainer = Trainer()

    def optuna_path(self, n_trials):
        seen["path"] = f"optuna n_splits={self._s115_effective_folds()}"
        raise FitStubbed

    def degenerate_sidecar(self):
        seen["path"] = "degenerate"
        seen["sidecar_record"] = dict(self.data_context.get("compare_k_folds") or {})

    monkeypatch.setattr(cls, "__init__", init)
    monkeypatch.setattr(cls, "_run_optuna_optimization", optuna_path)
    monkeypatch.setattr(cls, "_save_degenerate_sidecar", degenerate_sidecar)
    monkeypatch.setenv("S88_COMPARE_MODELS_CHILD", "1")
    monkeypatch.setenv("S88_COMPARE_FOLD_RECORD", json.dumps({"forward_enabled": True, "requested": 9, "passed": 9}))
    monkeypatch.setattr(sys, "argv", [*argv, "--model-type", "catboost", "--trials", str(trials), "--k-folds", "9"])
    try:
        optimizer.main()
    except FitStubbed:
        seen["exit"] = "stubbed"
    except SystemExit as exc:
        seen["exit"] = exc.code
    return seen


@pytest.mark.parametrize("trials,path,effective,reason", [
    (0, "single-shot", None, "no_cv_single_shot"),
    (1, "single-shot", None, "no_cv_single_shot"),
    (-1, "single-shot", None, "no_cv_single_shot"),
    (2, "optuna n_splits=9", 9, None),
])
def test_receipt_matches_the_branch_taken(tmp_path, monkeypatch, trials, path, effective, reason):
    """Ruling A at --trials 0, 1, -1 (hand-run children; the compare parent refuses < 1) and 2: the receipt main()
    stamps (:4694-4702, gate args.trials > 1) agrees with the branch the real _run_single_model takes (:3922)."""
    cls = optimizer.AntiOverfitMetaOptimizer
    real_run = cls.run
    box = {}

    def run(self, *, n_trials):
        box["record"] = dict(self.data_context.get("compare_k_folds") or {})
        return real_run(self, n_trials=n_trials)

    monkeypatch.setattr(cls, "run", run)
    seen = _child(tmp_path, monkeypatch, trials)
    assert seen["path"] == path
    assert box["record"]["effective"] == effective
    assert box["record"].get("effective_reason") == reason


def test_degenerate_child_receipt_records_degenerate_signal(tmp_path, monkeypatch):
    """D1: the degenerate early exit takes precedence over the planned CV."""
    seen = _child(tmp_path, monkeypatch, 2, degenerate=True)
    assert seen["path"] == "degenerate"
    assert seen["exit"] == 2
    assert seen["sidecar_record"]["effective"] is None
    assert seen["sidecar_record"]["effective_reason"] == "degenerate_signal"


# --- Parent level: the real compare parent, children run main() in-process ------------------------------------------

@pytest.fixture
def cli(tmp_path, monkeypatch):
    argv = _base(tmp_path, monkeypatch) + ["--trials", "2"]
    cls = optimizer.AntiOverfitMetaOptimizer
    constructor = inspect.signature(cls.__init__)
    behaviour = {"degenerate": set(), "no_sidecar": set(), "receipt": {}}

    def init(self, **kwargs):
        bound = constructor.bind(self, **kwargs)
        self.model_type = bound.arguments["model_type"]
        self.k_folds = bound.arguments["k_folds"]
        self.X_train_val = [[0]] * ROWS[self.model_type]
        self.data_context = {"fingerprint_hash": "stub"}
        self.signal_quality = {"signal_status": "degenerate"}

    def run(self, *, n_trials):
        sidecar = os.environ.get("S88_COMPARE_CHILD_SIDECAR")
        if sidecar and self.model_type not in behaviour["no_sidecar"]:
            dc = dict(self.data_context)
            if self.model_type in behaviour["receipt"]:
                dc["compare_k_folds"] = behaviour["receipt"][self.model_type]
            Path(sidecar).write_text(json.dumps({"training_metrics": {"r2": SCORES[self.model_type]},
                                                 "data_context": dc}))
            if self.model_type in behaviour["degenerate"]:
                self.degenerate_exit = True
                return {}, None
            Path("models/reinforcement", CHECKPOINTS[self.model_type]).write_bytes(b"stub")
        raise FitStubbed

    monkeypatch.setattr(cls, "__init__", init)
    monkeypatch.setattr(cls, "run", run)
    return argv, behaviour


def compare(cli, monkeypatch, extra, *, rc_of=None, writes=None):
    argv, _ = cli

    def child(cmd, *, env, **_):
        model = cmd[cmd.index("--model-type") + 1]
        rc = 0
        with monkeypatch.context() as cp:
            cp.setattr(sys, "argv", cmd[1:])
            for key, value in env.items():
                cp.setenv(key, value)
            try:
                optimizer.main()
            except FitStubbed:
                rc = 0
            except SystemExit as exc:
                rc = exc.code if isinstance(exc.code, int) else 1
        if rc_of and model in rc_of:
            rc = rc_of[model]
        return subprocess.CompletedProcess(cmd, rc)

    if writes is not None:
        real_write = optimizer._b94_write_summary

        def spy(path, summary, *a, **k):
            writes.append((k.get("incomplete", a[0] if a else None), json.loads(json.dumps(summary["compare_k_folds"]))))
            return real_write(path, summary, *a, **k)

        monkeypatch.setattr(optimizer, "_b94_write_summary", spy)
    monkeypatch.setattr(subprocess, "run", child)
    monkeypatch.setattr(sys, "argv", [*argv, "--compare-models", "--enable-diagnostics",
                                      "--diagnostics-level", "full", *extra])
    rc = optimizer.main()
    path, = Path("diagnostics_outputs").glob("compare_models_summary_S88_*.json")
    return rc, json.loads(path.read_text())


def _family_sidecar(summary, model):
    return json.loads(Path("models/reinforcement/compare_models", summary["run_id"], model,
                           "best_model.meta.json").read_text())


def test_signal_killed_child_is_child_failed(cli, monkeypatch):
    rc, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"],
                          rc_of={"xgboost": -9})
    folds = summary["compare_k_folds"]
    assert folds["effective_by_model"]["xgboost"] is None
    assert folds["effective_reason_by_model"] == {"xgboost": "child_failed"}
    assert folds["effective_by_model"]["catboost"] == 9


def test_exit0_child_without_receipt_records_no_fold_receipt(cli, monkeypatch):
    """G1: a successful child without a fold receipt records why the fold count is null."""
    _, behaviour = cli
    behaviour["no_sidecar"].add("lightgbm")
    rc, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"])
    folds = summary["compare_k_folds"]
    assert summary["models"]["lightgbm"]["returncode"] == 0
    assert folds["effective_by_model"]["lightgbm"] is None
    assert folds["effective_reason_by_model"] == {"lightgbm": "no_fold_receipt"}


def test_degenerate_child_family_sidecar_vs_summary(cli, monkeypatch):
    """Pins D1 at parent level: summary null / degenerate_signal; the archived family sidecar of the same child keeps
    the child's receipt (here the stub writes main()'s receipt, effective 9 at --trials 2)."""
    _, behaviour = cli
    behaviour["degenerate"].add("lightgbm")
    rc, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"])
    folds = summary["compare_k_folds"]
    assert summary["models"]["lightgbm"]["returncode"] == 2
    assert folds["effective_by_model"]["lightgbm"] is None
    assert folds["effective_reason_by_model"] == {"lightgbm": "degenerate_signal"}
    assert _family_sidecar(summary, "lightgbm")["data_context"]["compare_k_folds"]["effective"] == 9


def test_summary_writes_before_and_after_each_child(cli, monkeypatch):
    """Every write of the summary: a family absent before its child ran; null at the post-exit write (with
    child_failed only for rc != 0); its final value only after the receipt is read."""
    writes = []
    rc, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"],
                          rc_of={"lightgbm": 1}, writes=writes)
    order = list(ROWS)
    for i, model in enumerate(order):
        exited = [w for w in writes if w[0] == f"after the {model} child exited"]
        assert len(exited) == 1, writes
        eff, why = exited[0][1]["effective_by_model"], exited[0][1]["effective_reason_by_model"]
        assert eff[model] is None
        assert why.get(model) == ("child_failed" if model == "lightgbm" else None)
        assert all(m not in eff for m in order[i + 1:])
        assert exited[0][0] is not None  # marked incomplete
    final = summary["compare_k_folds"]
    assert final["effective_by_model"] == {"neural_net": 4, "lightgbm": None, "xgboost": 9, "catboost": 9}
    assert final["effective_reason_by_model"] == {"lightgbm": "child_failed"}


@pytest.mark.xfail(strict=True, reason="N4: owner accepted the limit on external child receipts")
def test_finding_parent_trusts_a_number_at_trials_one(cli, monkeypatch):
    """NIT (fails on the package): the parent knows it ran every child with --trials 1 (single-shot, no CV), but
    copies any number an exit-0 child's receipt carries (:809-814). Only matters for a child that is not this
    main() (a wrapper or an older script)."""
    _, behaviour = cli
    behaviour["receipt"]["xgboost"] = {"forward_enabled": True, "requested": 9, "passed": 9, "effective": 9}
    rc, summary = compare(cli, monkeypatch, ["--trials", "1", "--k-folds", "9", "--apply-compare-k-folds"])
    assert summary["compare_k_folds"]["effective_by_model"]["xgboost"] is None


def test_child_null_receipt_without_reason_copied_as_no_reason(cli, monkeypatch):
    """Pins: an exit-0 receipt with effective null and no effective_reason leaves the reason map without the family
    (:813); a non-null receipt never copies a reason."""
    _, behaviour = cli
    behaviour["receipt"]["xgboost"] = {"forward_enabled": True, "requested": 9, "passed": 9, "effective": None}
    behaviour["receipt"]["catboost"] = {"forward_enabled": True, "requested": 9, "passed": 9, "effective": 9,
                                        "effective_reason": "no_cv_single_shot"}
    rc, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"])
    folds = summary["compare_k_folds"]
    assert folds["effective_by_model"]["xgboost"] is None and "xgboost" not in folds["effective_reason_by_model"]
    assert folds["effective_by_model"]["catboost"] == 9 and "catboost" not in folds["effective_reason_by_model"]


def test_trials_zero_refused_by_compare_parent(cli, monkeypatch):
    with pytest.raises(ValueError, match="--trials must be >= 1"):
        compare(cli, monkeypatch, ["--trials", "0", "--k-folds", "9", "--apply-compare-k-folds"])


# --- N1: k_folds 3-20 wherever WATCHER or the loop sets it ------------------------------------------------------------

def test_applied_types_range_is_exactly_3_to_20():
    """Kills applied-types mutants _i(3, 21), _i(2, 20), _i(4, 20), _i(3, 19): the shipped N04 test only probes 21."""
    from agents import watcher_applied_types as t
    spec = t.spec_for(5, "k_folds")
    assert spec == {"t": "int", "min": 3, "max": 20}


def test_applied_types_bounds_equal_registry_and_manifest():
    from agents import watcher_applied_types as t
    from agents.registry.parameter_registry import get_registry
    spec = t.spec_for(5, "k_folds")
    reg = get_registry("meta_prediction_optimizer_anti_overfit.py").get_param("k_folds")
    man = json.loads((REPO / "agent_manifests" / "reinforcement.json").read_text())["parameter_bounds"]["k_folds"]
    assert (spec["min"], spec["max"]) == (reg.min_value, reg.max_value) == (man["min"], man["max"]) == (3, 20)
    assert man["min"] <= json.loads((REPO / "agent_manifests" / "reinforcement.json").read_text())[
        "default_params"]["k_folds"] <= man["max"]


@pytest.mark.parametrize("retry_k_folds,expected", [(21, 20), (2, 20), (3, 3), (20, 20)])
def test_watcher_retry_dispatches_only_in_range_k_folds(tmp_path, retry_k_folds, expected):
    """N1-a: the retry inherits only an in-range override or the valid manifest default."""
    from tests.test_watcher_applied_record import drive, paths

    out = drive(tmp_path, "n04", paths(), extra={"retry_k_folds": retry_k_folds})
    assert len(out["children"]) == 3, out["children"]
    retry_argv = out["children"][1]["argv"]
    assert retry_argv[retry_argv.index("--k-folds") + 1] == str(expected)
