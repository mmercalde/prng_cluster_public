"""Attack area 6 (fail-open paths) on item 7 Lane 1, merged tree (task s97x).

Each test asserts the fail-closed behaviour; it FAILS while the defect is present.
Synthetic data only: datasets come from tests/fixtures/wf_gate/u4/u4_fixtures.py (an arithmetic
pattern, no real draw). No GPU, no fleet, no pipeline. State roots live under
attack_item7/fo_scratch/ (a state root under /tmp is refused by the code under test).

Run:  python -m pytest -q tests/test_walk_forward_gate_attack_failopen.py
[s99f] Ported from attack s97x (attack_item7/tests/test_attack_failopen.py); the tree under test is this repository.
"""
from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TREE = HERE.parent                      # [s99f] the repository this test file sits in
SCRATCH = TREE / "data" / "wf_gate_attack_failopen"   # not /tmp (the io module refuses it)
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u4"))

from agents import walk_forward_gate as G            # noqa: E402
from agents import walk_forward_gate_io as IO        # noqa: E402
import u4_fixtures as fx                              # noqa: E402
import importlib.util  # noqa: E402


def _real_unit(name, rel):
    """[s99f port plumbing] the real U4 module from this tree, even when U2's harness (loaded by
    another ported file in the same pytest process) has put its test double in sys.modules."""
    spec = importlib.util.spec_from_file_location(name, str(TREE / rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


GR = _real_unit("attack_failopen_gate_reservation", "utils/gate_reservation.py")
_SH = _real_unit("attack_failopen_search_horizon", "utils/search_horizon.py")
HorizonError, check_against_slice, horizon_exclusive = (_SH.HorizonError, _SH.check_against_slice,
                                                        _SH.horizon_exclusive)


@pytest.fixture
def box():
    d = SCRATCH / f"run_{uuid.uuid4().hex[:10]}"
    d.mkdir(parents=True)
    yield d
    import shutil
    shutil.rmtree(d, ignore_errors=True)


def _paths(box):
    return IO.gate_paths({"state_root": str(box / "gate_state")}, TREE)


# --------------------------------------------------------------------------- F-1
def test_F1_u2_intake_reads_u3_clear_line(box):
    """U3 write_stop/clear_stop write event SET / CLEAR. U2's _stop_intervals reads a clear only
    as event == 'clear' or a 'cleared_utc' key. A STOP set and cleared through the real io module
    must give U2 a CLOSED interval; else every later request is classed STOPPED."""
    p = _paths(box)
    IO.write_stop(p, reason="attack", who="attack")
    IO.clear_stop(p, reason="attack")
    u3 = IO.stop_intervals(p)
    assert u3 and u3[-1]["clear_utc"] is not None          # control: U3's own reader closes it
    u2 = G._stop_intervals(p)
    assert u2, "U2 saw no interval at all"
    assert u2[-1][1] is not None, ("U2 reads the cleared STOP as still open: every request "
                                   "created after the clear is classed STOPPED")


# --------------------------------------------------------------------------- F-2
def test_F2_stop_without_history_line_q9c(box):
    """A STOP file that exists without its SET history line (write_stop crashed between its two
    writes, or the file was placed by hand) stops the gate live (stop_present), but a request
    created during it and first read after the clear is not inside any recorded interval."""
    p = _paths(box)
    IO.ensure_root(p)
    IO.atomic_write_json(p.stop, {"schema": IO.SCHEMA_STOP, "set_utc": G.utc_now(),
                                  "who": "attack", "reason": "crash after first write", "epoch": 1})
    assert IO.stop_present(p, agent_halt="") is not None   # live: stopped
    t_req = G.utc_now()                                     # request made during the STOP
    IO.clear_stop(p, reason="attack")
    assert IO.stopped_at(p, t_req), "U3 stopped_at: request made during STOP is not STOPPED"
    created = G.parse_utc(t_req)
    assert any(created >= s and (e is None or created < e) for s, e in G._stop_intervals(p)), \
        "U2 classify_request: request made during STOP is not STOPPED (Q9c)"


# --------------------------------------------------------------------------- F-3
N, SLICE = 300, (200, 260)


def _comb(rows, sessions):
    return [i for i, r in enumerate(rows) if r["session"] in sessions]


def test_F3_trial_table_disagreement_is_not_acted_on(box):
    """The search record says a pinned window well before the slice; the trial table of the same
    run shows a trial that read inside the slice. horizon_exclusive reports cross_check.agrees ==
    False and nothing refuses: check_against_slice admits it, and no caller reads 'agrees'."""
    rows = fx.make_rows(N, first_evening_only=20)
    run = fx.make_run(box / "run", rows)
    mid = _comb(rows, ["midday"])
    deep = mid.index(next(i for i in mid if i >= SLICE[0] + 5))
    g = fx.add_generation(run, "gen-x", search_space=fx.pinned_space(10, 5, ["midday"]),
                          trial_rows=[{"offset": deep, "window_size": 3, "session": "midday"}])
    h = horizon_exclusive(g, source="search_bounds", dataset_path=run["dataset"])
    assert h["cross_check"]["agrees"] is False               # measured disagreement
    refused = False
    try:
        check_against_slice(h, *SLICE)
    except HorizonError:
        refused = True
    assert refused, (f"search record horizon {h['horizon_exclusive']} admitted while the trial "
                     f"table shows reads up to {h['cross_check']['trial_table']} (slice {SLICE})")


# --------------------------------------------------------------------------- F-4
def _write_arm(d, role, rows):
    out = d / role / "out"
    out.mkdir(parents=True)
    pd = out / "per_draw.jsonl"
    pd.write_bytes(b"".join(json.dumps(r, sort_keys=True).encode() + b"\n" for r in rows))
    sm = out / "summary.json"
    sm.write_text(json.dumps({"mode": "COUNTED", "controls_ok": True,
                              "outputs": {"per_draw.jsonl": {"sha256": G.sha256_file(pd)}}}))
    return {"out_dir": str(out), "summary_sha256": G.sha256_file(sm),
            "per_draw_sha256": G.sha256_file(pd), "config_id": f"cfg_{role}",
            "pools_sha256": f"pools_{role}"}


def _agg_case(box, drop_both=(), pending_both=()):
    b_i, b_next = 0, 60
    arms = [{"role": r, "arm_id": f"arm_{r}", "config_id": f"cfg_{r}", "pools_sha256": f"pools_{r}"}
            for r in ("challenger", "incumbent")]
    origins = [{"origin": 0, "b_i": b_i, "b_next": b_next, "arms": arms}]
    gi = {}
    for a in arms:
        rows = []
        for t in range(b_i, b_next):
            if t in drop_both:
                continue
            st = "pending" if t in pending_both else "graded"
            rows.append({"arm_id": a["arm_id"], "config_id": a["config_id"], "combined_index": t,
                         "k": 100, "hit": (t % 7 == 0) if a["role"] == "challenger" else (t % 9 == 0),
                         "status": st})
        for r in rows:
            r["hit"] = int(r["hit"])
        gi[(a["role"], 0)] = _write_arm(box, a["role"], rows)
    decl = {"primary_k": 100, "pass_test": "per_draw_exact", "node_alpha": 0.005, "n_min": 10,
            "draw_space": 1000, "supermartingale_lambda": {"rule": "fixed", "value": 0.5},
            "abstention": {"allow_abstention": False}}
    return G.aggregate({"block_signflip_max_blocks": 24}, decl, origins, gi)


def test_F4a_target_missing_from_both_arms_is_refused(box):
    with pytest.raises(G.GateError):
        v = _agg_case(box, drop_both={10, 11, 12})
        pytest.fail(f"aggregated {v['n_common']} of 60 declared targets without refusing")


def test_F4b_target_pending_in_both_arms_is_refused(box):
    with pytest.raises(G.GateError):
        v = _agg_case(box, pending_both={20, 21})
        pytest.fail(f"aggregated {v['n_common']} of 60 declared targets without refusing")


def test_F4_control_target_missing_from_one_arm_refused(box):
    """Control: the existing one-arm check holds."""
    b = box / "one"
    b.mkdir()
    arms = [{"role": r, "arm_id": f"arm_{r}", "config_id": f"cfg_{r}", "pools_sha256": f"pools_{r}"}
            for r in ("challenger", "incumbent")]
    origins = [{"origin": 0, "b_i": 0, "b_next": 20, "arms": arms}]
    gi = {}
    for a in arms:
        rows = [{"arm_id": a["arm_id"], "config_id": a["config_id"], "combined_index": t, "k": 100,
                 "hit": 0, "status": "graded"} for t in range(20)
                if not (a["role"] == "challenger" and t == 5)]
        gi[(a["role"], 0)] = _write_arm(b, a["role"], rows)
    decl = {"primary_k": 100, "pass_test": "per_draw_exact", "node_alpha": 0.005, "n_min": 1,
            "draw_space": 1000, "supermartingale_lambda": {"rule": "fixed", "value": 0.5},
            "abstention": {"allow_abstention": False}}
    with pytest.raises(G.GateError):
        G.aggregate({"block_signflip_max_blocks": 24}, decl, origins, gi)


# --------------------------------------------------------------------------- F-5
def test_F5_admit_disjoint_dates_compares_date_strings(box):
    """reservation_foreign_dataset = admit_disjoint_dates (U4's recommended setting, D1).
    Dates are compared as strings. A foreign copy of the same rows whose dates are written in
    another format (MM/DD/YYYY) never compares inside the slice's ISO date span, so the dataset
    is admitted and check_range returns without checking the slice at all."""
    rows = fx.make_rows(N)
    ds = box / "reserved.json"
    sha = fx.write_rows(ds, rows)
    cfg = fx.make_config(box / "cfg.json", rows, sha, fx.default_slices(rows=rows),
                         state_root=box / "gate_state",
                         reservation_foreign_dataset="admit_disjoint_dates")
    # control: an ISO-dated foreign copy reaching into slice A is refused
    iso = [dict(r) for r in rows] + [{"date": "2099-01-01", "session": "midday", "draw": 1}]
    iso = iso[1:]                                          # break the key prefix
    p_iso = box / "foreign_iso.json"
    fx.write_rows(p_iso, iso)
    with pytest.raises(GR.ReservationError):
        GR.check_range(80, 120, purpose="step1_screen", dataset_path=p_iso, config_path=cfg)
    # same records, US date format
    us = []
    for r in iso:
        y, m, d = r["date"].split("-")
        us.append(dict(r, date=f"{m}/{d}/{y}"))
    p_us = box / "foreign_us.json"
    fx.write_rows(p_us, us)
    with pytest.raises(GR.ReservationError):
        GR.check_range(80, 120, purpose="step1_screen", dataset_path=p_us, config_path=cfg)


# --------------------------------------------------------------------------- F-6
def test_F6a_gate_child_inherits_wf_selftest_switches(box, monkeypatch):
    """The gate starts wf and the grader with the service's whole environment. wf reads
    E2E_WF_MUTANT (self-test faults, e.g. 'low_k_accepted' turns off G08 b) and
    E2E_WF_GATE_HOOKS (a stub reservation/horizon module). A counted child must not see them."""
    p = _paths(box)
    IO.ensure_root(p)
    monkeypatch.setenv("E2E_WF_MUTANT", "low_k_accepted")
    monkeypatch.setenv("E2E_WF_GATE_HOOKS", str(box / "stub_hooks.py"))
    monkeypatch.setenv("E2E_SHIM_MUTANT", "x")
    if IO.stop_present(p) is not None:
        pytest.skip("a STOP or /tmp/agent_halt is present on this host")
    cfg = {"forbidden_child_tokens": ["--run-pipeline", "ssh"], "wf": {"child_timeout_s": 60}}
    log = box / "child.log"
    argv = [sys.executable, "-c",
            "import os;print([os.environ.get(k) for k in "
            "('E2E_WF_MUTANT','E2E_WF_GATE_HOOKS','E2E_SHIM_MUTANT')])"]
    rc = G._run_child(p, cfg, argv, log, [])
    assert rc == 0
    seen = log.read_text().strip()
    assert seen == "[None, None, None]", f"gate child saw self-test switches: {seen}"


def test_F6b_arms_result_with_selftest_markers_is_refused(box):
    """wf records a self-test stub or mutant in its outputs (producer.gate_hooks.test_stub,
    'mutant'). The gate's validate_arms_result does not look at either."""
    ds = "a" * 64
    decl = {"dataset": {"sha256": ds}, "device": "cpu", "span": [0, 60]}
    arm = lambda r: {"arm_id": r, "role": r, "config_id": r, "pool_size": 100, "pools_path": "x",  # noqa: E731
                     "pools_sha256": "b" * 64, "step2": {"ok": True}, "device_readback": {"ok": True},
                     "history_sha256": {}}
    res = {"run_record_sha256": "c" * 64, "dataset_sha256": ds, "gate_declaration_sha256": "d" * 64,
           "device_declared": "cpu",
           "origins": [{"origin": 0, "b_i": 0, "b_next": 60,
                        "arms": [arm("challenger"), arm("incumbent")]}],
           "mutant": "low_k_accepted",
           "producer": {"gate_hooks": {"test_stub": True}}}
    with pytest.raises(G.GateError):
        G.validate_arms_result(res, decl, "d" * 64)
        pytest.fail("ARMS_RESULT carrying a wf self-test mutant and stub hooks was accepted")


# --------------------------------------------------------------------------- F-7
def test_F7_calibration_record_of_another_stats_version_is_accepted(box):
    """calibration_for trusts the record's own 'passed' flag. It compares rule, replicates and
    the required list, but not stats_version (the decide() code that produced it) nor the
    geometry inside the record against the file name."""
    p = _paths(box)
    cfg = {"primary_k": 100, "draw_space": 1000, "pass_test": "per_draw_exact",
           "node_alpha": 0.005, "n_min": 1000, "supermartingale_lambda": {"rule": "fixed", "value": 0.5},
           "calibration_rule": "upper95_le_node_alpha", "calibration_replicates": 20000,
           "calibration_scenarios": {"required": ["N0"], "report_only": []}}
    blocks = [628] * 6 + [629] * 2
    g = G.gstats.geometry_record(blocks, 100, 1000, "per_draw_exact", 0.005, 1000, None)
    d = G.calibration_dir(p)
    d.mkdir(parents=True)
    other = dict(g, pass_test="test_supermartingale", block_lengths=[10])
    (d / f"{g['geometry_sha256']}.json").write_text(json.dumps(
        {"passed": True, "rule": "upper95_le_node_alpha", "replicates": 20000, "required": ["N0"],
         "stats_version": "walk_forward_gate_stats 0.0.1 (older decide)", "geometry": other,
         "geometry_sha256": "e" * 64, "scenarios": []}))
    c = G.calibration_for(p, cfg, blocks)
    assert c["passed"] is False, ("a calibration record from another stats version, whose own "
                                  "geometry is a different test, certifies this geometry")


@pytest.mark.parametrize("where", ["", "producer"])
@pytest.mark.parametrize("marker", ["mutant", "gate_hooks.test_stub", "gate_hooks_test_stub"])
def test_s99f4_T4_each_selftest_marker_alone_refused(where, marker):
    """[s99f4 T-4] Each self-test marker the wf driver can record (walk_forward_gate.py
    _selftest_markers), alone, at the top level and under `producer`, refuses ARMS_MISMATCH, so
    removing any one detection fails a test."""
    from agents import walk_forward_gate as G
    body = {"mutant": {"mutant": "synthetic"},
            "gate_hooks.test_stub": {"gate_hooks": {"test_stub": True}},
            "gate_hooks_test_stub": {"gate_hooks_test_stub": True}}[marker]
    res = {"producer": body} if where else dict(body)
    with pytest.raises(G.ArmsMismatch) as e:
        G.validate_arms_result(res, {}, "x" * 64)
    assert marker in str(e.value), e.value

