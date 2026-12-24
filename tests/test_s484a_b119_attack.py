"""[s484a] Claude attack on B119 fix round 4 (cx-b119j, Codex build), the last round. Owner block 2026-12-20 2:05 PM,
item 2: G-R1 (a refused k_folds request is recorded as an offer), G-R3 (degenerate_signal is its own word), B-R1.

CPU only, synthetic values only. WATCHER runs the real run_step with a stub child (the test_watcher_applied_record
driver, one fresh interpreter per case, through the s477a wrapper); the optimizer runs main() with its fits stubbed
(the s468a fixtures). The G4-1 and G4-2 finding tests assert the ruled fixes.
The other tests pin round 4 behavior.
"""

import json
from pathlib import Path

import pytest

import meta_prediction_optimizer_anti_overfit as optimizer
from tests.test_s468a_b119_attack import cli, compare  # noqa: F401  (cli is a fixture)
from tests import test_watcher_applied_record as AR
from tests import test_s477a_b119_attack as S477

ANCHOR = 'S = cfg["scenario"]\na = None\n'
assert AR.DRIVER.count(ANCHOR) == 1
DRIVER = AR.DRIVER.replace(ANCHOR, ANCHOR + (
    'if S == "s484a":\n'
    '    a = mk_agent()\n'
    '    if cfg.get("sources"):\n'
    '        a._n1_record.set_param_sources(cfg["sources"])\n'
    '    for _p in cfg["calls"]:\n'
    '        rs(a, 5, _p)\n'
    '    S = "s484a_done"\n'))


def run_watcher(tmp_path, calls, mdir=None, sources=None, tag=""):
    """One run_step(5, params) per element of calls. Returns (argv of each child, every k_folds record row)."""
    real = AR.DRIVER
    AR.DRIVER = DRIVER
    try:
        out = AR.drive(tmp_path, "s484a", AR.paths(), mdir=mdir, extra={"calls": calls, "sources": sources}, tag=tag)
    finally:
        AR.DRIVER = real
    rows = [r for r in AR.rows_of(out) if r.get("key") == "k_folds"]
    return [c["argv"] for c in out["children"]], rows


# --- G-R1: every refused request is one bounds offer, never applied ----------------------------------------------

# (request, argv value, redaction of the refused offer or None when nothing is refused)
REQUESTS = [
    (2, "20", "out_of_bounds"), (21, "20", "out_of_bounds"), (0, "20", "out_of_bounds"), (-1, "20", "out_of_bounds"),
    (-3, "20", "out_of_bounds"), (10 ** 30, "20", "out_of_bounds"),
    ("9", "20", "type_mismatch"), ("21", "20", "type_mismatch"), (9.0, "20", "type_mismatch"),
    (3.5, "20", "type_mismatch"), (True, "20", "type_mismatch"), (False, "20", "type_mismatch"),
    ([7], "20", "type_mismatch"), ({"k": 7}, "20", "type_mismatch"),
    (3, "3", None), (20, "20", None), (7, "7", None), (None, None, None),
]


def test_every_refused_request_is_one_bounds_offer(tmp_path):
    """Each call is its own dispatch (attempt n). A refused request: exactly one k_folds row, disposition bounds,
    applied false, value null, the recorder's redaction word, manifest default 20. An accepted request or None: no
    bounds row at all."""
    argvs, rows = run_watcher(tmp_path, [{"k_folds": v} for v, _, _ in REQUESTS])
    assert [S477.folds_arg(a) for a in argvs] == [want for _, want, _ in REQUESTS]
    attempts = sorted({r["attempt"] for r in rows} | set(range(len(REQUESTS))))
    assert attempts == list(range(len(REQUESTS)))
    for n, (req, _, red) in enumerate(REQUESTS):
        mine = [r for r in rows if r["attempt"] == n]
        bounds = [r for r in mine if r["disposition"] == "bounds"]
        if red is None:
            assert bounds == [], (req, mine)
            assert all(r["applied"] in (True, False) for r in mine)
            continue
        assert len(bounds) == 1 and len(mine) == 1, (req, mine)   # the fallback 20 is the default: no second row
        b, = bounds
        assert b["applied"] is False and b["value"] is None, (req, b)
        assert b["source"] == "operator" and b["offer_id"] == "operator:0", (req, b)
        assert b["redactions"]["value"] == red and b["reason"] == red, (req, b)
        assert b["manifest_default"] == 20 and b["value_redacted"] is True, (req, b)
    assert not any(r["applied"] for r in rows if r["disposition"] == "bounds")


def test_accepted_request_row_is_applied_with_its_value(tmp_path):
    """An in-range request (3 and 7) is recorded in_argv, applied, with its own value (kills a mutant that records
    every request as a bounds offer)."""
    _, rows = run_watcher(tmp_path, [{"k_folds": 3}, {"k_folds": 7}])
    got = sorted((r["attempt"], r["disposition"], r["applied"], r["value"]) for r in rows)
    assert got == [(0, "in_argv", True, 3), (1, "in_argv", True, 7)]


@pytest.mark.parametrize("default,want", [(2, None), (3, "3"), (20, "20"), (21, None)])
def test_manifest_default_edges_without_a_request(tmp_path, default, want):
    """Manifest default at the edges 2, 3, 20, 21 and no request: 3 and 20 reach argv, 2 and 21 drop the flag. A
    refused manifest default is not a request: no bounds offer is recorded for it (kills a mutant that drops the
    'k_folds in params' guard)."""
    mdir = AR.manifests(tmp_path / "m", S477.default_manifest(default))
    argvs, rows = run_watcher(tmp_path, [{}, {"trials": 5}], mdir=mdir, tag=str(default))
    assert [S477.folds_arg(a) for a in argvs] == [want, want]
    assert [r for r in rows if r["disposition"] == "bounds"] == []


@pytest.mark.parametrize("default", [2, 21])
def test_refused_request_and_refused_default_is_one_offer(tmp_path, default):
    """Both the request (25) and the manifest default refused: one offer (the request), the flag is dropped, and
    the offer's manifest_default is redacted, not written."""
    mdir = AR.manifests(tmp_path / "m", S477.default_manifest(default))
    argvs, rows = run_watcher(tmp_path, [{"k_folds": 25}], mdir=mdir, tag=str(default))
    assert S477.folds_arg(argvs[0]) is None
    b, = rows
    assert b["disposition"] == "bounds" and b["applied"] is False and b["value"] is None
    assert b["manifest_default"] is None and b["old_value"] is None
    assert b["redactions"] == {"value": "out_of_bounds", "old_value": "out_of_bounds",
                               "manifest_default": "out_of_bounds"}


def test_refused_request_from_loop_context_keeps_its_source(tmp_path):
    """The offer takes the key's source from set_param_sources (kills a hard-coded 'operator')."""
    _, rows = run_watcher(tmp_path, [{"k_folds": 21}], sources={"k_folds": "loop_context"})
    b, = rows
    assert b["source"] == "loop_context" and b["offer_id"] == "loop_context:0" and b["disposition"] == "bounds"


def test_gate_request_in_range_carries_its_source_ref(tmp_path):
    """Control for the finding below: an accepted gate request has source gate and its decision id."""
    _, rows = run_watcher(tmp_path, [{"k_folds": 7}], sources={"k_folds": "gate:wf-s484a-1"})
    r, = rows
    assert r["source"] == "gate" and r.get("source_ref") == "gate:wf-s484a-1" and r["applied"] is True


def test_finding_refused_gate_request_carries_its_source_ref(tmp_path):
    """The bounds row identifies the gate decision that asked for 21."""
    _, rows = run_watcher(tmp_path, [{"k_folds": 21}], sources={"k_folds": "gate:wf-s484a-1"})
    b, = rows
    assert b["source"] == "gate" and b["disposition"] == "bounds"
    assert b.get("source_ref") == "gate:wf-s484a-1"


# --- G-R3: one word per cause ------------------------------------------------------------------------------------

def _fit_failure(cli, monkeypatch, families):
    """Families in `families` raise the real Step5FitFailure inside run(): main() writes the real fit_failure outcome
    record and exits 3, as a real compare child does."""
    cls = optimizer.AntiOverfitMetaOptimizer
    real_run = cls.run

    def run(self, *, n_trials):
        if self.model_type in families:
            raise optimizer.Step5FitFailure(f"[s484a] synthetic fit failure in {self.model_type}")
        return real_run(self, n_trials=n_trials)

    monkeypatch.setattr(cls, "run", run)


def test_fit_failure_child_is_recorded_as_fit_failure_by_b136(cli, monkeypatch):
    """Control: the parent does know a fit failure from a crash (its B136 outcome check reads fit_failure), so the
    finding below is about the fold reason word only."""
    _fit_failure(cli, monkeypatch, {"catboost"})
    seen = {}
    real = optimizer._b136_read_child_outcome

    def spy(path, family, rc):
        seen[family] = real(path, family, rc)
        return seen[family]

    monkeypatch.setattr(optimizer, "_b136_read_child_outcome", spy)
    _, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"], rc_of={"xgboost": 1})
    assert summary["models"]["catboost"]["returncode"] == optimizer.STEP5_ALL_FAMILIES_FAILED_EXIT
    assert seen["catboost"][0] == "fit_failure" and seen["xgboost"][0] == "code_fault"
    assert summary["compare_k_folds"]["effective_reason_by_model"]["xgboost"] == "child_failed"


def test_finding_fit_failure_and_crash_have_distinct_reasons(cli, monkeypatch):
    """A validated fit failure and a crash have distinct reason words."""
    _fit_failure(cli, monkeypatch, {"catboost"})
    _, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"], rc_of={"xgboost": 1})
    reasons = summary["compare_k_folds"]["effective_reason_by_model"]
    assert reasons["catboost"] == "fit_failure"
    assert reasons["xgboost"] == "child_failed"


def test_pointer_file_carries_the_same_words_as_the_summary(cli, monkeypatch):
    """Level full also writes compare_models_summary_latest.json; it must carry the same distinct words."""
    _, behaviour = cli
    behaviour["degenerate"].add("lightgbm")
    _, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"], rc_of={"xgboost": 1})
    ptr = json.loads(Path("diagnostics_outputs", "compare_models_summary_latest.json").read_text())
    assert ptr["compare_k_folds"] == summary["compare_k_folds"]
    assert ptr["compare_k_folds"]["effective_reason_by_model"] == {"lightgbm": "degenerate_signal",
                                                                   "xgboost": "child_failed"}


def test_every_family_degenerate_all_say_degenerate_signal(cli, monkeypatch):
    """Every family degenerate (the B136 all-failed path, run exit 3): every family's word is degenerate_signal,
    in the per-family write and the final summary."""
    _, behaviour = cli
    behaviour["degenerate"].update({"neural_net", "lightgbm", "xgboost", "catboost"})
    writes = []
    rc, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"], writes=writes)
    reasons = summary["compare_k_folds"]["effective_reason_by_model"]
    assert reasons == dict.fromkeys(("neural_net", "lightgbm", "xgboost", "catboost"), "degenerate_signal")
    assert rc == optimizer.STEP5_ALL_FAMILIES_FAILED_EXIT
    for fam in reasons:
        exited, = [r for marker, r in writes if marker == f"after the {fam} child exited"]
        assert exited["effective_reason_by_model"][fam] == "degenerate_signal"


def test_degenerate_child_whose_record_write_failed_is_child_failed(cli, monkeypatch):
    """A degenerate child that could not write its outcome record exits 1 (by design) and is child_failed: the parent
    only uses degenerate_signal for a validated record (kills a mutant that trusts the exit code 2 alone)."""
    _, behaviour = cli
    behaviour["degenerate"].add("lightgbm")
    monkeypatch.setattr(optimizer, "_b136_write_child_outcome", lambda *a, **k: False)
    _, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"])
    assert summary["models"]["lightgbm"]["returncode"] == 1
    assert summary["compare_k_folds"]["effective_reason_by_model"] == {"lightgbm": "child_failed"}


def test_exit2_without_record_is_child_failed(cli, monkeypatch):
    """Exit 2 with no outcome record (an older child, or an argparse refusal) is not degenerate_signal."""
    _, summary = compare(cli, monkeypatch, ["--k-folds", "9", "--apply-compare-k-folds"], rc_of={"catboost": 2})
    assert summary["compare_k_folds"]["effective_reason_by_model"] == {"catboost": "child_failed"}
