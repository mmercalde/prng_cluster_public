"""[s548a] Claude attack on B119's refit (cx-b119k) after B143+B144. Ships as tests/test_s548a_b119_refit.py. CPU only, synthetic values only.

WATCHER runs the real run_step with a stub child through the test_watcher_applied_record driver. Here the
freshness check is set by the scenario, so a Step 5 whose output is fresh, or whose freshness check is a hard
failure, can be driven. B143 moved the params merge above the freshness check, and the refit put B119's block right
after the merge, so B119's refusal and its bounds offer now happen before a freshness skip.
"""

import pytest

from tests import test_watcher_applied_record as AR
from tests import test_s477a_b119_attack as S477

ANCHOR = 'S = cfg["scenario"]\na = None\n'
assert AR.DRIVER.count(ANCHOR) == 1
DRIVER = AR.DRIVER.replace(ANCHOR, ANCHOR + (
    'if S == "s548a":\n'
    '    _fr = cfg["fresh"]\n'
    '    W.check_output_freshness = lambda s: (tuple(_fr) if s == 5 else (False, "N1", False))\n'
    '    a = mk_agent()\n'
    '    if cfg.get("offer_raises"):\n'
    '        def _boom(*_a, **_k):\n'
    '            raise RuntimeError("s548a")\n'
    '        R._Offer = _boom\n'
    '    if cfg.get("sources"):\n'
    '        a._n1_record.set_param_sources(cfg["sources"])\n'
    '    for _p in cfg["calls"]:\n'
    '        rs(a, 5, _p)\n'
    '    S = "s548a_done"\n'))


def run_watcher(tmp_path, calls, fresh, sources=None, tag="", offer_raises=False):
    real = AR.DRIVER
    AR.DRIVER = DRIVER
    try:
        out = AR.drive(tmp_path, "s548a", AR.paths(), extra={"calls": calls, "sources": sources, "fresh": fresh, "offer_raises": offer_raises},
                       tag=tag)
    finally:
        AR.DRIVER = real
    rows = [r for r in AR.rows_of(out) if r.get("key") == "k_folds"]
    return out, rows


FRESH = [True, "Fresh: s548a", False]
HARD = [False, "HARD: s548a", True]


def test_stale_output_still_launches_with_bound(tmp_path):
    """Control: a stale Step 5 with request 21 launches with the fallback 20 and records one bounds row."""
    out, rows = run_watcher(tmp_path, [{"k_folds": 21}], [False, "stale", False])
    assert [S477.folds_arg(c["argv"]) for c in out["children"]] == ["20"]
    assert [r["disposition"] for r in rows] == ["bounds"]


def test_fresh_skip_result_is_unchanged(tmp_path):
    """A fresh Step 5 with a refused request is still a plain skip: no child, success, skipped."""
    out, _ = run_watcher(tmp_path, [{"k_folds": 21}], FRESH)
    assert out["children"] == []
    r, = out["results"]
    assert r["success"] is True and r["skipped"] is True and "applied_record_error" not in r


def test_hard_freshness_result_is_unchanged(tmp_path):
    out, _ = run_watcher(tmp_path, [{"k_folds": 21}], HARD)
    assert out["children"] == []
    r, = out["results"]
    assert r["success"] is False and r["blocked_by"] == "freshness_hard_failure"


def test_fresh_skip_in_range_request_writes_no_row(tmp_path):
    """An accepted request on a fresh skip makes no offer, so no row (as before B119)."""
    _, rows = run_watcher(tmp_path, [{"k_folds": 7}], FRESH)
    assert rows == []


def test_fresh_skip_refused_request_writes_no_row(tmp_path):
    """Round 4 ran its block after the freshness skip, so a skipped Step 5 wrote no k_folds row. The refit runs it
    before, so the refused request becomes a row whose bounds word is overwritten by blocked:freshness_skip."""
    _, rows = run_watcher(tmp_path, [{"k_folds": 21}], FRESH)
    assert rows == []


def test_fresh_skip_refused_request_leaves_record_empty(tmp_path):
    """Round 4 wrote no row on a fresh skip, as restored by the owner's 2026-12-22 2:40 PM G1 ruling."""
    out, _ = run_watcher(tmp_path, [{"k_folds": 21}], FRESH)
    assert AR.rows_of(out) == []


def test_fresh_skip_refused_gate_request_carries_source_ref(tmp_path):
    """A gate request refused on a fresh skip: if a row is written, it names the gate decision (G4-1's rule)."""
    _, rows = run_watcher(tmp_path, [{"k_folds": 21}], FRESH, sources={"k_folds": "gate:wf-s548a-1"})
    for r in rows:
        if r["source"] == "gate":
            assert r.get("source_ref") == "gate:wf-s548a-1"


def test_n4_1_guard_reports_an_offer_failure_and_still_launches(tmp_path):
    """N4-1: if making the bounds offer raises, the step still launches at the fallback 20 and the result carries
    the recorder's internal_error (kills: error swallowed with pass; the guard narrowed)."""
    out, _ = run_watcher(tmp_path, [{"k_folds": 21}], [False, "stale", False], offer_raises=True)
    assert [S477.folds_arg(c["argv"]) for c in out["children"]] == ["20"]
    r, = out["results"]
    err = r.get("applied_record_error")
    assert err and err["code"] == "internal_error" and err["errno"] == "RuntimeError", r


def test_explicit_null_request_is_recorded_not_dropped(tmp_path):
    """An explicit null request suppresses --k-folds and stays visible in the record as the operator's null (kills a
    mutant that deletes the key instead of keeping None: the argv is the same, the record loses the request)."""
    out, rows = run_watcher(tmp_path, [{"k_folds": None}], [False, "stale", False])
    assert [S477.folds_arg(c["argv"]) for c in out["children"]] == [None]
    r, = rows
    assert r["source"] == "operator" and r["value"] is None and r["applied"] is False
    assert r["disposition"] == "filtered:empty", r
