"""[s477a] Claude attack on B119 fix round 3 (cx-b119i): WATCHER bounds Step 5 k_folds to 3-20 at the run_step merge
(N1-a), a degenerate child's own receipt says degenerate_signal (D1), and an exit-0 child without a receipt gets
no_fold_receipt (G1). Owner block 2026-12-20 12:00 PM, item 2.

CPU only, synthetic values only. WATCHER runs the real run_step with a stub child (the test_watcher_applied_record
driver, one fresh interpreter per case); the optimizer runs main() with its fits stubbed (the s468a fixtures).
Tests named test_finding_* assert the ruled behaviour a finding of docs/drafts/b119_r3_attack_20261220/ATTACK_s477a.md
shows missing, and are strict expected failures under the owner's 2:05 PM limit. The test_pin_* cases cover
the G-R1 and G-R3 fixes approved in the same ruling. The others kill mutants the shipped tests miss.
"""

import json
import logging
from pathlib import Path

import pytest

import meta_prediction_optimizer_anti_overfit as optimizer
from tests.test_s468a_b119_attack import _child, cli, compare  # noqa: F401  (cli is a fixture)
from tests import test_watcher_applied_record as AR

ANCHOR = 'S = cfg["scenario"]\na = None\n'
assert AR.DRIVER.count(ANCHOR) == 1
DRIVER = AR.DRIVER.replace(ANCHOR, ANCHOR + (
    'if S == "s477a":\n'
    '    a = mk_agent(on=cfg.get("on", True))\n'
    '    import logging as _lg\n'
    '    _warn = []\n'
    '    class _H(_lg.Handler):\n'
    '        def emit(self, r):\n'
    '            _warn.append(r.getMessage())\n'
    '    _lg.getLogger().addHandler(_H(level=_lg.WARNING))\n'
    '    for _p in cfg["calls"]:\n'
    '        rs(a, 5, _p)\n'
    '    OUT["warnings"] = [w for w in _warn if "k_folds" in w]\n'
    '    S = "s477a_done"\n'))


def run_watcher(tmp_path, calls, mdir=None, tag=""):
    """Each element of calls is one run_step(5, params). Returns (argv of each child, k_folds record rows, warnings)."""
    real = AR.DRIVER
    AR.DRIVER = DRIVER
    try:
        out = AR.drive(tmp_path, "s477a", AR.paths(), mdir=mdir, extra={"calls": calls}, tag=tag)
    finally:
        AR.DRIVER = real
    rows = [r for r in AR.rows_of(out) if r.get("key") == "k_folds"]
    return [c["argv"] for c in out["children"]], rows, out.get("warnings", [])


def folds_arg(argv):
    return argv[argv.index("--k-folds") + 1] if "--k-folds" in argv else None


def default_manifest(value):
    def edit(m):
        r = json.loads((m / "reinforcement.json").read_text())
        r["default_params"]["k_folds"] = value
        (m / "reinforcement.json").write_text(json.dumps(r, indent=1))
    return edit


# --- 1. Merge bound: every value a caller, loop, retry or params file can hand WATCHER --------------------------------

# Real manifest default (20). 10**30 is a JSON integer; "9" a params-file string; 9.0 a float; True a bool.
MERGE_CASES = [
    (21, "20"), (2, "20"), (0, "20"), (-1, "20"), (3, "3"), (20, "20"), (4, "4"), (19, "19"),
    (10 ** 30, "20"), ("9", "20"), (9.0, "20"), (True, "20"), (False, "20"), (None, None),
]


def test_merge_bound_every_input_type_one_driver(tmp_path):
    """All MERGE_CASES through one interpreter: what reaches the child's argv. In-range ints pass; everything else is
    refused and the manifest default 20 is dispatched; None suppresses the flag (child CLI default 5)."""
    argvs, _, warns = run_watcher(tmp_path, [{"k_folds": v} for v, _ in MERGE_CASES])
    assert len(argvs) == len(MERGE_CASES)
    got = [folds_arg(a) for a in argvs]
    assert got == [want for _, want in MERGE_CASES]
    # one warning per refused override, worded by cause
    assert warns.count("Step 5: refusing k_folds (out_of_bounds)") == 5   # 21, 2, 0, -1, 10**30
    assert warns.count("Step 5: refusing k_folds (type_mismatch)") == 4   # "9", 9.0, True, False


@pytest.mark.parametrize("override,want", [(7, "7"), (None, None), (21, None), ("7", None), (2, None)])
def test_merge_with_invalid_manifest_default(tmp_path, override, want):
    """Manifest default 99999999 (out of range): a valid override is used; anything invalid omits the flag; None
    suppresses it. Never the invalid default."""
    mdir = AR.manifests(tmp_path / "m", default_manifest(99999999))
    argvs, _, _ = run_watcher(tmp_path, [{"k_folds": override}], mdir=mdir, tag=str(override))
    assert folds_arg(argvs[0]) == want


def test_merge_with_null_manifest_default(tmp_path):
    """Manifest default null: an invalid override falls to the null default and the flag is suppressed (child 5)."""
    mdir = AR.manifests(tmp_path / "m", default_manifest(None))
    argvs, _, _ = run_watcher(tmp_path, [{"k_folds": 21}, {}, {"k_folds": 8}], mdir=mdir)
    assert [folds_arg(a) for a in argvs] == [None, None, "8"]


def test_merge_keeps_argv_order(tmp_path):
    """The valid-key reinsertion keeps k_folds at the manifest's position in the command (READY note)."""
    argvs, _, _ = run_watcher(tmp_path, [{"k_folds": 7}, {"k_folds": 21}])
    strip = [[t for t in a if t not in ("7", "20") and not AR.W3_ID.fullmatch(t) and not AR.ISO.fullmatch(t)]
             for a in argvs]
    assert strip[0] == strip[1]


def test_merge_bound_equals_applied_types_bound():
    """The merge reads its range from the same table the record redacts with (spec_for): one source, one value."""
    import inspect
    from agents import watcher_agent, watcher_applied_types as T
    src = inspect.getsource(watcher_agent.WatcherAgent.run_step)
    assert 'spec_for(step, "k_folds")' in src and 'fold_spec["min"] <= folds <= fold_spec["max"]' in src
    assert (T.spec_for(5, "k_folds")["min"], T.spec_for(5, "k_folds")["max"]) == (3, 20)


def test_pin_refused_request_is_recorded_as_an_offer(tmp_path):
    """The refused request is redacted using the applied-record fold bounds."""
    argvs, rows, warns = run_watcher(tmp_path, [{"k_folds": 21}])
    assert folds_arg(argvs[0]) == "20"
    assert warns == ["Step 5: refusing k_folds (out_of_bounds)"]
    refused, = rows
    assert refused["offer_id"]
    assert refused["disposition"] == "bounds"
    assert refused["source"] == "operator"
    assert refused["applied"] is False
    assert refused["value"] is None
    assert refused["redactions"] == {"value": "out_of_bounds"}
    assert refused["manifest_default"] == 20


# --- 2. Reason words: each cause gets its own word, null always has one --------------------------------------------

def test_degenerate_child_at_trials_one_records_degenerate_signal(tmp_path, monkeypatch):
    """D1 precedence also over the single-shot stamp: main() first writes no_cv_single_shot (trials 1); the degenerate
    early exit must replace it."""
    seen = _child(tmp_path, monkeypatch, 1, degenerate=True)
    assert seen["path"] == "degenerate" and seen["exit"] == 2
    assert seen["sidecar_record"]["effective"] is None
    assert seen["sidecar_record"]["effective_reason"] == "degenerate_signal"


def test_degenerate_receipt_keeps_request_fields(tmp_path, monkeypatch):
    """D1 updates the receipt in place: forward_enabled / requested / passed survive (kills a replace-not-update)."""
    seen = _child(tmp_path, monkeypatch, 2, degenerate=True)
    assert seen["sidecar_record"] == {"forward_enabled": True, "requested": 9, "passed": 9,
                                      "effective": None, "effective_reason": "degenerate_signal"}


def test_degenerate_single_model_run_without_receipt(tmp_path, monkeypatch):
    """A non-compare degenerate run has no compare_k_folds; the D1 lines must not add one or crash (exit 3)."""
    monkeypatch.delenv("S88_COMPARE_FOLD_RECORD", raising=False)
    real_setenv = monkeypatch.setenv

    def setenv(name, value, *a, **k):
        if name in ("S88_COMPARE_MODELS_CHILD", "S88_COMPARE_FOLD_RECORD"):
            return None
        return real_setenv(name, value, *a, **k)

    monkeypatch.setattr(monkeypatch, "setenv", setenv)
    seen = _child(tmp_path, monkeypatch, 2, degenerate=True)
    assert seen["path"] == "degenerate"
    assert seen["exit"] == optimizer.STEP5_ALL_FAMILIES_FAILED_EXIT
    assert seen["sidecar_record"] == {}


@pytest.mark.parametrize("reason", ["child_failed", "degenerate_signal", "no_fold_receipt", "anything"])
def test_exit0_receipt_failure_reason_not_copied(cli, monkeypatch, reason):
    """Round 3 copies only no_cv_single_shot from an exit-0 receipt (kills the round-2 unguarded copy)."""
    _, behaviour = cli
    behaviour["receipt"]["xgboost"] = {"forward_enabled": True, "requested": 9, "passed": 9, "effective": None,
                                       "effective_reason": reason}
    _, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"])
    folds = summary["compare_k_folds"]
    assert folds["effective_by_model"]["xgboost"] is None
    assert folds["effective_reason_by_model"].get("xgboost") != reason


def test_exit0_single_shot_receipt_copied(cli, monkeypatch):
    """The real single-shot child receipt at --trials 1 reaches the summary as no_cv_single_shot for every family."""
    _, summary = compare(cli, monkeypatch, ["--trials", "1", "--k-folds", "9", "--apply-compare-k-folds"])
    folds = summary["compare_k_folds"]
    assert set(folds["effective_by_model"].values()) == {None}
    assert folds["effective_reason_by_model"] == dict.fromkeys(folds["effective_by_model"], "no_cv_single_shot")


@pytest.mark.parametrize("receipt", [[], "x", None, {"effective_reason": "no_cv_single_shot"}, {}])
def test_exit0_malformed_receipt_is_no_fold_receipt(cli, monkeypatch, receipt):
    """Every unreadable receipt shape (list, string, null, missing 'effective') gets null / no_fold_receipt."""
    _, behaviour = cli
    behaviour["receipt"]["catboost"] = receipt
    _, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"])
    folds = summary["compare_k_folds"]
    assert folds["effective_by_model"]["catboost"] is None
    assert folds["effective_reason_by_model"] == {"catboost": "no_fold_receipt"}


def test_normal_cv_run_has_numbers_and_no_reason(cli, monkeypatch):
    _, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"])
    folds = summary["compare_k_folds"]
    assert folds["effective_by_model"] == {"neural_net": 4, "lightgbm": 9, "xgboost": 9, "catboost": 9}
    assert folds["effective_reason_by_model"] == {}


@pytest.mark.xfail(strict=True, reason="limit, owner 2:05 PM block")
@pytest.mark.parametrize("reason", [None, "degenerate_signal", "child_failed"])
def test_finding_exit0_null_receipt_without_copyable_reason_has_no_reason(cli, monkeypatch, reason):
    """GAP R2: an exit-0 receipt with effective null and any reason other than no_cv_single_shot (or none) leaves the
    family null with NO reason in the summary. Ruling A: null always carries a reason. Not reachable from this
    main() (it never writes such a receipt and exits 0); reachable from an older or external child, as N4."""
    _, behaviour = cli
    rec = {"forward_enabled": True, "requested": 9, "passed": 9, "effective": None}
    if reason is not None:
        rec["effective_reason"] = reason
    behaviour["receipt"]["xgboost"] = rec
    _, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"])
    assert "xgboost" in summary["compare_k_folds"]["effective_reason_by_model"]


def test_pin_degenerate_and_crash_have_distinct_summary_reasons(cli, monkeypatch):
    """The parent uses the known degenerate outcome in both summary writes."""
    _, behaviour = cli
    behaviour["degenerate"].add("lightgbm")
    writes = []
    _, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"],
                         rc_of={"xgboost": 1}, writes=writes)
    folds = summary["compare_k_folds"]
    assert summary["models"]["lightgbm"]["returncode"] == 2 and summary["models"]["xgboost"]["returncode"] == 1
    assert folds["effective_reason_by_model"] == {"lightgbm": "degenerate_signal", "xgboost": "child_failed"}
    for family in ("lightgbm", "xgboost"):
        exited, = [record for marker, record in writes if marker == f"after the {family} child exited"]
        assert exited["effective_by_model"][family] is None
        assert exited["effective_reason_by_model"][family] == folds["effective_reason_by_model"][family]
