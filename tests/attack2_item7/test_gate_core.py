"""Attack 2 on item 7 Lane 1 (task s101x-item7-attack2, area GATE CORE, VERDICT, STATS,
CALIBRATION, CONFIG DEFAULTS). Targets: agents/walk_forward_gate.py,
agents/walk_forward_gate_stats.py, scripts/walk_forward_gate.py, configs/walk_forward_gate.json.

Each test asserts the CORRECT behaviour. test_X2_<n>_* FAIL while the defect is present;
test_X2_CONTROL_* show a property that holds. Synthetic data only (hit bits 0/1, no draw value).
All state is written under pytest's tmp_path (run with --basetemp outside /tmp).
"""
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, S = harness.load_gate()
REPO = harness.REPO
COMMITTED = TREE / "configs" / "walk_forward_gate.json"


# ------------------------------------------------------------------------ helpers --------
def write_cfg(tmp_path, name="cfg.json", **over):
    raw = json.loads(COMMITTED.read_bytes())
    raw["state_root"] = str(tmp_path / "gate_state")
    raw.update(over)
    p = tmp_path / name
    p.write_text(json.dumps(raw, indent=1))
    return p


def load(tmp_path, name="cfg.json", **over):
    return G.load_gate_config(write_cfg(tmp_path, name, **over))


def paths_of(cfg):
    return G._io().gate_paths(cfg, REPO)


def sha(p):
    return G.sha256_file(p)


def decl_of(pass_test="per_draw_exact", allow_abstention=False, k=100, n_min=1000,
            block_lengths=(600, 600)):
    return {"primary_k": k, "pass_test": pass_test, "node_alpha": 0.005, "n_min": n_min,
            "draw_space": 1000, "supermartingale_lambda": {"rule": "fixed", "value": 0.5},
            "abstention": {"allow_abstention": allow_abstention},
            "geometry": {"block_lengths": list(block_lengths)}}


def build(tmp_path, hits_c, hits_i, *, block=600, k_c=None, k_i=None, status_c=None,
          status_i=None, extra_c=None, drop_c=None):
    """Two origins of `block` targets; per-arm per_draw rows from the hit lists. Returns
    (origins, grade_index). k_c/k_i/status_c/status_i: dict target -> override."""
    origins, gidx = [], {}
    n = len(hits_c)
    nb = n // block
    for o in range(nb):
        b_i, b_n = o * block, (o + 1) * block
        arms = []
        for role, hits, kov, sov in (("challenger", hits_c, k_c, status_c),
                                     ("incumbent", hits_i, k_i, status_i)):
            arm = {"role": role, "arm_id": role, "config_id": f"cfg_{role}",
                   "pools_sha256": "a" * 64}
            arms.append(arm)
            rows = []
            for t in range(b_i, b_n):
                if role == "challenger" and drop_c and t in drop_c:
                    continue
                r = {"arm_id": role, "config_id": f"cfg_{role}", "combined_index": t,
                     "status": (sov or {}).get(t, "graded"), "k": (kov or {}).get(t, 100),
                     "hit": hits[t]}
                rows.append(r)
            if role == "challenger" and extra_c:
                rows += [dict(r, arm_id=role, config_id=f"cfg_{role}") for r in extra_c
                         if b_i <= r["combined_index"] < b_n]
            out = tmp_path / "grades" / role / f"o{o}" / "out"
            out.mkdir(parents=True)
            pd = out / "per_draw.jsonl"
            pd.write_bytes(b"\n".join(json.dumps(r).encode() for r in rows))
            psha = sha(pd)
            (out / "summary.json").write_text(json.dumps(
                {"mode": "COUNTED", "controls_ok": True,
                 "outputs": {"per_draw.jsonl": {"sha256": psha}}}))
            gidx[(role, o)] = {"out_dir": str(out), "summary_sha256": sha(out / "summary.json"),
                               "per_draw_sha256": psha, "config_id": f"cfg_{role}",
                               "pools_sha256": "a" * 64}
        origins.append({"origin": o, "b_i": b_i, "b_next": b_n, "arms": arms})
    return origins, gidx


def lift_hits(n=1200, seed=3):
    """Challenger hits ~0.20, incumbent ~0.10 (k=100 of 1000): a clear honest lift."""
    rng = np.random.default_rng(seed)
    return [int(x) for x in rng.random(n) < 0.20], [int(x) for x in rng.random(n) < 0.10]


CFG_MIN = {"block_signflip_max_blocks": 24}


def fake_calibrate(passed):
    """Stands in for gstats.calibrate (the harness's Monte Carlo is not the subject here): a
    record of the shape calibrate returns, for exactly the geometry it is asked about."""
    def _cal(*, block_lengths, k, draw_space, pass_test, node_alpha, n_min, lam_rule,
             replicates, seed, required, report_only, rule="upper95_le_node_alpha",
             real_pools=None, workers=None, max_blocks=24):
        geom = S.geometry_record(block_lengths, k, draw_space, pass_test, node_alpha, n_min,
                                 lam_rule)
        sc = [{"scenario": nm, "passed_rule": passed, "required": nm in required}
              for nm in list(required) + list(report_only)]
        return {"schema": S.CAL_SCHEMA, "stats_version": S.STATS_VERSION, "rule": rule,
                "geometry": geom, "geometry_sha256": geom["geometry_sha256"],
                "replicates": replicates, "seed": seed, "scenarios": sc,
                "required": list(required), "report_only": list(report_only), "passed": passed}
    return _cal


def real_apply_module():
    """The real U3 apply module (the harness installs a double under the package name)."""
    name = "x2_real_walk_forward_gate_apply"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(TREE / "agents" /
                                                            "walk_forward_gate_apply.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# ===================================================================== DEFECTS ============
def test_X2_1_calibration_hook_ignores_declared_k(tmp_path, monkeypatch):
    """X2-1. A PASS is certified at apply time by U3 `_calibration(cfg, decl)` ->
    walk_forward_gate_stats.calibration_status(cfg, pass_test=decl.pass_test,
    geometry=decl.geometry). Only pass_test and block lengths come from the declaration; k,
    n_min, node_alpha, draw_space and lambda come from the CURRENT config. A try graded at k=100
    with no calibration is then certified by a calibration made for k=20 once the config is
    edited to k=20 (the apply runs later, in the loop hook, with whatever config is loaded).
    Expected: the calibration must match the try's declared k (CalibrationMissing)."""
    monkeypatch.setattr(S, "calibrate", fake_calibrate(True))
    cfg100 = load(tmp_path, "c100.json")
    cfg20 = load(tmp_path, "c20.json", primary_k=20)
    paths = paths_of(cfg100)
    bl = [600, 600]
    G.run_calibration(paths, cfg20, block_lengths=bl)                 # calibrated at k=20 only
    decl = dict(decl_of(k=100, block_lengths=bl), geometry={"block_lengths": bl, "cuts": [0, 600, 1200]})
    with pytest.raises(G.CalibrationMissing):                         # U2's own check: refuses
        G.check_promotion_calibration(paths, cfg100, decl)
    ap = real_apply_module()
    with pytest.raises(Exception) as ei:
        ap._calibration(cfg20, decl, None)
    assert "CALIBRATION" in str(ei.value).upper()


def test_X2_2_calibration_reroll_by_raising_replicates(tmp_path, monkeypatch):
    """X2-2. F-7 fix: the FIRST full run for a geometry governs; a seed change is not a new
    chance (owner Q7: recalibrating needs a change of rule, scenario list or stats version).
    But _governing_run only considers runs with replicates >= the CURRENT
    calibration_replicates. A failed governing run at 20000 stops governing once the config
    says 20001, and a run with a new seed is then admitted and governs.
    Expected: the second run is refused CALIBRATION_EXISTS (or does not count)."""
    monkeypatch.setattr(S, "calibrate", fake_calibrate(False))
    cfg1 = load(tmp_path, "c1.json")
    paths = paths_of(cfg1)
    bl = [600, 600]
    r1 = G.run_calibration(paths, cfg1, block_lengths=bl)
    assert r1["passed"] is False
    with pytest.raises(G.TryRefused):                                 # control: a plain rerun refuses
        G.run_calibration(paths, cfg1, block_lengths=bl)
    cfg2 = load(tmp_path, "c2.json", calibration_replicates=cfg1["calibration_replicates"] + 1,
                calibration_seed=cfg1["calibration_seed"] + 1)
    monkeypatch.setattr(S, "calibrate", fake_calibrate(True))
    refused = False
    try:
        G.run_calibration(paths, cfg2, block_lengths=bl)
    except G.TryRefused:
        refused = True
    passed = G.calibration_for(paths, cfg2, bl)["passed"]
    assert refused or not passed, ("a failed governing calibration was replaced by raising "
                                   "calibration_replicates by 1 and changing the seed")


def test_X2_3a_loader_admits_empty_required_scenarios(tmp_path):
    """X2-3. calibration_scenarios.required may be [] (or drop N0): the loader accepts it.
    Expected: the loader refuses a required list that is not the brief's set (Q2 row :319)."""
    with pytest.raises(G.GateError):
        load(tmp_path, calibration_scenarios={"required": [], "report_only": []})


def test_X2_3b_calibration_with_no_required_scenario_passes(tmp_path):
    """X2-3 (consequence, real harness): with required [] the record passes with no scenario
    run, so promotion_requires_calibration: true certifies every PASS at that geometry.
    Expected: such a record is not a passing calibration."""
    cs = {"required": [], "report_only": []}
    raw = json.loads(COMMITTED.read_bytes())
    raw.update(state_root=str(tmp_path / "gate_state"), calibration_scenarios=cs)
    # bypass the loader (X2-3a) only if it refuses; else use it as an operator would
    p = tmp_path / "c.json"
    p.write_text(json.dumps(raw))
    try:
        cfg = G.load_gate_config(p)
    except G.GateError:
        pytest.skip("loader refuses (X2-3a repaired)")
    paths = paths_of(cfg)
    G.run_calibration(paths, cfg, block_lengths=[600, 600], workers=1)
    assert G.calibration_for(paths, cfg, [600, 600])["passed"] is False


def test_X2_4a_strip_prefixes_config_can_pass_E2E_switch_to_child(tmp_path, monkeypatch):
    """X2-4. child_env_strip_prefixes is a free list: an edit to ["ZZZ_"] lets E2E_WF_MUTANT
    (wf self-test switch, attack R-7/F-6) reach every counted child. Expected: the E2E_ and
    PYTHON* prefixes are always stripped (or the loader refuses a list without them)."""
    monkeypatch.setenv("E2E_WF_MUTANT", "x2_synthetic")
    try:
        cfg = load(tmp_path, child_env_strip_prefixes=["ZZZ_"])
    except G.GateError:
        return
    env, _ = G.child_env(cfg)
    assert "E2E_WF_MUTANT" not in env


def test_X2_4b_forbidden_tokens_config_can_admit_pipeline(tmp_path):
    """X2-4. forbidden_child_tokens is a free non-empty list: ["nothing"] admits a child argv
    with watcher_agent.py --run-pipeline / ssh (G31, fleet_route off). Expected: refused."""
    try:
        cfg = load(tmp_path, forbidden_child_tokens=["nothing"])
    except G.GateError:
        return
    with pytest.raises(G.ChildRefused):
        G._audit_argv(cfg, ["python", "agents/watcher_agent.py", "--run-pipeline"])


def test_X2_5_unrunnable_required_scenario_burns_geometry(tmp_path):
    """X2-5. Committed config: real_arm_regenerated is required and calibration_real_arm_pools
    is null. The first --calibrate then records a governing run that cannot pass (scenario
    MISSING); after the owner names the pools, a rerun refuses CALIBRATION_EXISTS forever (only
    a stats-version, rule or scenario-list change frees the geometry). Expected: a run whose
    required scenario cannot run is refused before it is journaled, or does not govern."""
    cs = {"required": list(G.gstats.REQUIRED_SCENARIOS), "report_only": []}   # [s104a owner F1]
    cfg = load(tmp_path, calibration_scenarios=cs, calibration_replicates=20)
    paths = paths_of(cfg)
    bl = [600, 600]
    try:
        r1 = G.run_calibration(paths, cfg, block_lengths=bl, workers=1)
        assert r1["passed"] is False
    except G.GateError:
        pass                                                         # refused before any run: fine
    pools = tmp_path / "real_pools.jsonl"
    pools.write_text("\n".join(json.dumps({"arm": a, "block": b,
                                           "pool": list(range(100 * (a == "incumbent"),
                                                              100 * (a == "incumbent") + 100))})
                               for a in ("challenger", "incumbent") for b in range(2)))
    harness.write_cal_pools_record(pools, cfg["reservation"]["dataset_sha256"])   # [s301a B5] with its record
    cfg2 = load(tmp_path, "c2.json", calibration_scenarios=cs, calibration_replicates=20,
                calibration_real_arm_pools=str(pools))
    G.run_calibration(paths, cfg2, block_lengths=bl, workers=1)       # must not be CALIBRATION_EXISTS


def test_X2_6a_supermartingale_without_possible_pass_is_charged(tmp_path):
    """X2-6. ST-2 fix refuses NO_POSSIBLE_PASS for n < n_min and block_signflip 2^-B > alpha only.
    test_supermartingale with lambda 0 (accepted by the loader, [0, 1]) can never reach
    1/node_alpha: even all-hit challenger vs all-miss incumbent is FAIL; the try is still
    charged. Expected: refused before a try is charged."""
    cfg = load(tmp_path, pass_test="test_supermartingale",
               supermartingale_lambda={"rule": "fixed", "value": 0.0})
    v = S.decide([1] * 1200, [0] * 1200, [0] * 600 + [1] * 600, k=100,
                 pass_test="test_supermartingale", node_alpha=0.005, n_min=1000,
                 lam_rule={"rule": "fixed", "value": 0.0})
    assert v["verdict"] == "FAIL"                                    # no data can pass
    with pytest.raises(G.TryRefused):
        G._refuse_impossible_pass(cfg, {"block_lengths": [600, 600]})


def test_X2_6b_primary_k_equal_draw_space_is_charged(tmp_path):
    """X2-6. primary_k == draw_space (loader accepts; k <= draw_space is not checked): the chance
    leg p is 1 for any data, so no PASS is possible; the try is charged. Expected: refused."""
    try:
        cfg = load(tmp_path, primary_k=1000)
    except G.GateError:
        return
    with pytest.raises(G.TryRefused):
        G._refuse_impossible_pass(cfg, {"block_lengths": [600, 600]})


def test_X2_7_driver_not_ok_flags_are_accepted(tmp_path):
    """X2-7. ARMS_RESULT arms carry the driver's own G07/G29 verdicts (step2.ok,
    device_readback.ok; e2e_walk_forward.py write_gate_result). validate_arms_result checks
    step2.apply and config sha but not these flags: an arm reporting device_readback.ok false
    and step2.ok false is accepted. Expected: ARMS_MISMATCH / WF_RESULT_INCOMPLETE."""
    settings = {"step2_apply": "off", "step2_config": None}
    chs = {"step2_apply": "on", "step2_config": None}
    decl = {"span": [0, 1200], "dataset": {"sha256": "d" * 64}, "device": "cpu",
            "incumbent": {"settings": settings}, "challenger_settings": chs,
            "geometry": {"cuts": [0, 600, 1200]}}

    def arm(role, s):
        return {"arm_id": role, "role": role, "config_id": f"c_{role}", "pool_size": 100,
                "pools_path": "/nonexistent", "pools_sha256": "a" * 64,
                "step2": {"apply": s["step2_apply"], "config_blob_sha256": None, "ok": False},
                "device_readback": {"step3": {"ok": False}, "ok": False},
                "history_sha256": {"train": "t", "labels": "l"}}
    res = {"run_record_sha256": "r" * 64, "dataset_sha256": "d" * 64,
           "gate_declaration_sha256": "x" * 64, "device_declared": "cpu",
           "origins": [{"origin": o, "b_i": o * 600, "b_next": (o + 1) * 600,
                        "arms": [arm("challenger", chs), arm("incumbent", settings)]}
                       for o in range(2)]}
    with pytest.raises(G.GateError):
        G.validate_arms_result(res, decl, "x" * 64)


def test_X2_8_signflip_p_of_nan_is_zero():
    """X2-8 (latent; aggregate admits only 0/1 hits, so unreachable from a try today).
    block_signflip_p returns p = 0.0 (maximally significant) for NaN block values, because
    every comparison with NaN is False. Expected: not significant (or an error)."""
    try:
        p = S.block_signflip_p([float("nan")] * 10)
    except Exception:
        return
    assert not (p <= 0.005)


def test_X2_9_beta_block_case_ignores_declared_geometry():
    """X2-9 (report-only scenario; CLAUDE.md rule 4). run_scenario replaces the geometry it is
    asked about with the literal [500]*10 for beta_block_case (no brief or config source; the
    adaptive composite's 6x628+2x629 is the brief's fixture, Q2 :319). Expected: the scenario
    runs at the geometry under calibration (or the value comes from config)."""
    r = S.run_scenario("beta_block_case", block_lengths=[600, 600], k=100, draw_space=1000,
                       pass_test="per_draw_exact", node_alpha=0.005, n_min=1000,
                       lam_rule=None, replicates=2, seed=1)
    assert r["block_lengths"] == [600, 600]


# ===================================================================== CONTROLS ===========
@pytest.fixture
def lift(tmp_path):
    return lift_hits()


def test_X2_CONTROL_aggregate_honest_lift_is_PASS(tmp_path, lift):
    hc, hi = lift
    o, g = build(tmp_path, hc, hi)
    v = G.aggregate(CFG_MIN, decl_of(), o, g)
    assert v["verdict"] == "PASS" and v["n_common"] == 1200 and v["block_lengths"] == [600, 600]


def test_X2_CONTROL_abstained_row_refused_by_default(tmp_path, lift):
    hc, hi = lift
    st = {t: "abstained" for t in range(1200) if hc[t] == 0}
    o, g = build(tmp_path, hc, hi, status_c=st)
    with pytest.raises(G.AggregateRefused):
        G.aggregate(CFG_MIN, decl_of(), o, g)


def test_X2_CONTROL_selective_abstention_changes_block_lengths(tmp_path):
    """allow_abstention on, challenger abstains exactly on its misses: aggregate drops those
    pairs and reports PASS stats, but its block_lengths differ from the declared geometry, so
    run_try (walk_forward_gate.py, G18 guard after aggregate) ends ERROR, never PASS."""
    rng = np.random.default_rng(5)
    hc = [int(x) for x in rng.random(2400) < 0.10]
    hi = [int(x) for x in rng.random(2400) < 0.10]
    st = {t: "abstained" for t in range(2400) if hc[t] == 0}
    o, g = build(tmp_path, hc, hi, block=1200, status_c=st)
    d = decl_of(allow_abstention=True, n_min=100, block_lengths=(1200, 1200))
    v = G.aggregate(CFG_MIN, d, o, g)
    assert v["block_lengths"] != G._declared_block_lengths(d)
    assert v["verdict"] in ("PASS", "INSUFFICIENT", "FAIL")


def test_X2_CONTROL_distinct_k_shortfall_refused(tmp_path, lift):
    hc, hi = lift
    o, g = build(tmp_path, hc, hi, k_c={5: 99}, k_i={5: 99})
    with pytest.raises(G.AggregateRefused):
        G.aggregate(CFG_MIN, decl_of(), o, g)


def test_X2_CONTROL_unequal_k_refused(tmp_path, lift):
    hc, hi = lift
    o, g = build(tmp_path, hc, hi, k_i={7: 99})
    with pytest.raises(G.AggregateRefused):
        G.aggregate(CFG_MIN, decl_of(), o, g)


def test_X2_CONTROL_duplicate_target_refused(tmp_path, lift):
    hc, hi = lift
    dup = [{"combined_index": 3, "status": "graded", "k": 100, "hit": 1}]
    o, g = build(tmp_path, hc, hi, extra_c=dup)
    with pytest.raises(G.AggregateRefused):
        G.aggregate(CFG_MIN, decl_of(), o, g)


def test_X2_CONTROL_missing_target_refused(tmp_path, lift):
    hc, hi = lift
    o, g = build(tmp_path, hc, hi, drop_c={10, 11})
    with pytest.raises(G.AggregateRefused):
        G.aggregate(CFG_MIN, decl_of(), o, g)


def test_X2_CONTROL_per_draw_changed_after_grading_refused(tmp_path, lift):
    hc, hi = lift
    o, g = build(tmp_path, hc, hi)
    pd = Path(g[("incumbent", 0)]["out_dir"]) / "per_draw.jsonl"
    rows = [json.loads(x) for x in pd.read_bytes().splitlines()]
    for r in rows:
        r["hit"] = 0
    pd.write_bytes(b"\n".join(json.dumps(r).encode() for r in rows))
    with pytest.raises(G.AggregateRefused):
        G.aggregate(CFG_MIN, decl_of(), o, g)


@pytest.mark.parametrize("bad", [float("nan"), 2, "1", None, -1])
def test_X2_CONTROL_non_binary_hit_refused(tmp_path, lift, bad):
    hc, hi = lift
    hc = list(hc)
    hc[0] = bad
    o, g = build(tmp_path, hc, hi)
    with pytest.raises(G.AggregateRefused):
        G.aggregate(CFG_MIN, decl_of(), o, g)


def test_X2_CONTROL_malformed_rows_fail_closed(tmp_path, lift):
    """A row with combined_index null raises (TypeError); run_try catches every Exception and
    ends ERROR (walk_forward_gate.py run_try `except Exception`)."""
    hc, hi = lift
    extra = [{"combined_index": None, "status": "graded", "k": 100, "hit": 1}]
    o, g = build(tmp_path, hc, hi)
    pd = Path(g[("challenger", 0)]["out_dir"]) / "per_draw.jsonl"
    pd.write_bytes(pd.read_bytes() + b"\n" + json.dumps(
        dict(extra[0], arm_id="challenger", config_id="cfg_challenger")).encode())
    with pytest.raises(Exception):
        G.aggregate(CFG_MIN, decl_of(), o, g)


@pytest.mark.parametrize("pt", list(S.PASS_TESTS))
def test_X2_CONTROL_all_ties_never_pass(pt):
    """Ties: identical hit vectors (every draw concordant) never PASS under any pass_test."""
    h = [1] * 400 + [0] * 800
    bid = [b for b in range(8) for _ in range(150)]
    v = S.decide(h, h, bid, k=100, pass_test=pt, node_alpha=0.005, n_min=1000,
                 lam_rule={"rule": "fixed", "value": 0.5})
    assert v["verdict"] != "PASS"


def test_X2_CONTROL_decide_rejects_nan_hits():
    with pytest.raises(Exception):
        S.decide([float("nan")] * 1200, [0] * 1200, [0] * 1200, k=100,
                 pass_test="per_draw_exact", node_alpha=0.005, n_min=1000)


def test_X2_CONTROL_insufficient_below_n_min():
    v = S.decide([1] * 999, [0] * 999, [0] * 999, k=100, pass_test="per_draw_exact",
                 node_alpha=0.005, n_min=1000)
    assert v["verdict"] == "INSUFFICIENT"


def test_X2_CONTROL_selftest_marker_refused():
    with pytest.raises(G.ArmsMismatch):
        G.validate_arms_result({"producer": {"mutant": "x"}}, {}, "x" * 64)


def test_X2_CONTROL_node_alpha_derived(tmp_path):
    with pytest.raises(G.ConfigBadValue):
        load(tmp_path, node_alpha=0.05)


def test_X2_CONTROL_impossible_pass_signflip_7_origins(tmp_path):
    cfg = load(tmp_path, pass_test="block_signflip")
    with pytest.raises(G.TryRefused):
        G._refuse_impossible_pass(cfg, {"block_lengths": [700] * 7})


def test_X2_CONTROL_calibration_seed_change_not_passed(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "calibrate", fake_calibrate(True))
    cfg = load(tmp_path)
    paths = paths_of(cfg)
    G.run_calibration(paths, cfg, block_lengths=[600, 600])
    assert G.calibration_for(paths, cfg, [600, 600])["passed"] is True
    cfg2 = load(tmp_path, "c2.json", calibration_seed=cfg["calibration_seed"] + 7)
    assert G.calibration_for(paths, cfg2, [600, 600])["passed"] is False
    assert G.calibration_for(paths, cfg, [600, 601])["passed"] is False      # other geometry


def test_X2_CONTROL_low_replicate_run_does_not_govern(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "calibrate", fake_calibrate(True))
    cfg = load(tmp_path)
    paths = paths_of(cfg)
    G.run_calibration(paths, cfg, block_lengths=[600, 600], replicates=10)
    assert G.calibration_for(paths, cfg, [600, 600])["passed"] is False


def test_X2_CONTROL_release_masked_and_published(tmp_path):
    cfg = load(tmp_path, journal_verdict_shape="continue_only_masked")
    for v in ("FAIL", "INSUFFICIENT", "ERROR"):
        assert G._journal_verdict(cfg, v) == "CONTINUE"
        assert G._published(cfg, v) == "CONTINUE"
    assert G._journal_verdict(cfg, "PASS") == "PASS"


def test_X2_CONTROL_committed_switches_off(tmp_path):
    cfg = load(tmp_path)
    assert cfg["apply"] == "off" and cfg["c13_requests"] == "off" and cfg["fleet_route"] == "off"
    assert cfg["grader"]["abstention"]["allow_abstention"] is False
    assert cfg["promotion_requires_calibration"] is True
    assert cfg["verdict_release"] == "continue_only"
    assert cfg["node_alpha"] == cfg["alpha"] / cfg["try_budget"]


def test_X2_CONTROL_missing_safety_key_refused(tmp_path):
    raw = json.loads(COMMITTED.read_bytes())
    for key in ("promotion_requires_calibration", "apply", "n_min", "alpha", "try_budget"):
        r = dict(raw, state_root=str(tmp_path / "gs"))
        r.pop(key)
        p = tmp_path / f"m_{key}.json"
        p.write_text(json.dumps(r))
        with pytest.raises(G.GateError):
            G.load_gate_config(p)


def test_X2_CONTROL_cli_calibrate_without_geometry_refuses(tmp_path):
    sys.path.insert(0, str(TREE / "scripts"))
    spec = importlib.util.spec_from_file_location("x2_cli", str(TREE / "scripts" /
                                                                 "walk_forward_gate.py"))
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    cfg = load(tmp_path)

    class A:
        blocks = None
    with pytest.raises(G.GateError):
        cli._calibration_blocks(A, cfg)
    A.blocks = "600,0"
    with pytest.raises(G.GateError):
        cli._calibration_blocks(A, cfg)
