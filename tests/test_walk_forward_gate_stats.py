#!/usr/bin/env python3
"""Gates of unit U2, statistics: G16 (node alpha), G17 (AND bar), G18 (n_min), G19 (exact
recompute), G19b (calibration harness on synthetic nulls; Beta R2 Q2 composite fixture),
promotion_requires_calibration. CPU, synthetic only; it makes no claim about TFM.

Run: python -m pytest tests/test_walk_forward_gate_stats.py
"""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom, norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, S = harness.load_gate()
REPO = harness.REPO
GEOM = [628] * 6 + [629] * 2
LAM = {"rule": "fixed", "value": 0.5}


# [s104a owner F1] the loader requires all 8 brief scenarios. A record that must PASS uses
# block_signflip: at GEOM, 3000 replicates and the committed seed all 8 meet upper95 <= node
# alpha there, while per_draw_exact's one-true-leg scenarios sit at the boundary (rate ~0.0047,
# READY_ITEM7_U2_20261201.md :97-115, ALREADY RECORDED) and cannot pass at a test budget.
FULL_CS = {"required": list(S.REQUIRED_SCENARIOS), "report_only": []}


def _real_arm_pools(root, n_blocks=len(GEOM)):
    p = Path(root) / "real_arm_pools.jsonl"
    p.write_text("\n".join(json.dumps({"arm": a, "block": b,
                                       "pool": list(range(100 * (a == "incumbent"),
                                                          100 * (a == "incumbent") + 100))})
                           for a in ("challenger", "incumbent") for b in range(n_blocks)))
    return str(p)


def arrays(n, disc_c, disc_i, both, n_blocks=2):
    """n draws: disc_c challenger-only hits, disc_i incumbent-only, both common hits."""
    hc = [1] * disc_c + [0] * disc_i + [1] * both + [0] * (n - disc_c - disc_i - both)
    hi = [0] * disc_c + [1] * disc_i + [1] * both + [0] * (n - disc_c - disc_i - both)
    rng = random.Random(1)
    idx = list(range(n))
    rng.shuffle(idx)
    hc = [hc[i] for i in idx]
    hi = [hi[i] for i in idx]
    bid = [min(t * n_blocks // n, n_blocks - 1) for t in range(n)]
    return hc, hi, bid


def dec(hc, hi, bid, **kw):
    a = dict(k=100, pass_test="per_draw_exact", node_alpha=0.005, n_min=1000, draw_space=1000,
             lam_rule=LAM)
    a.update(kw)
    return S.decide(hc, hi, bid, **a)


def test_G16_node_alpha_not_family_alpha():
    # chance: 2000 draws, k 100 -> mean 200; 225 hits gives p between 0.005 and 0.05
    hc, hi, bid = arrays(2000, 68, 45, 157)
    v = dec(hc, hi, bid)
    assert 0.005 < v["p_chance"] < 0.05 and 0.005 < v["p_paired"] < 0.05, v
    assert v["verdict"] == "FAIL", "[G16] decided at alpha, not node alpha"
    assert dec(hc, hi, bid, node_alpha=0.05)["verdict"] == "PASS"


def test_G17_and_bar_four_fixtures():
    cases = {
        "PASS": arrays(5026, 260, 160, 400),           # both legs strong
        "FAIL_chance_only": arrays(5026, 150, 150, 600),   # both arms elevated equally
        "FAIL_paired_only": arrays(5026, 300, 100, 180),   # challenger at chance, incumbent low
        "INSUFFICIENT": arrays(900, 120, 20, 60),
    }
    want = {"PASS": "PASS", "FAIL_chance_only": "FAIL", "FAIL_paired_only": "FAIL",
            "INSUFFICIENT": "INSUFFICIENT"}
    for name, (hc, hi, bid) in cases.items():
        v = dec(hc, hi, bid)
        assert v["verdict"] == want[name], f"[G17 {name}] {v}"
    v = dec(*cases["FAIL_chance_only"])
    assert v["p_chance"] <= 0.005 and v["p_paired"] > 0.005
    v = dec(*cases["FAIL_paired_only"])
    assert v["p_chance"] > 0.005 and v["p_paired"] <= 0.005


def test_G18_n_min_on_common_draws():
    hc, hi, bid = arrays(999, 150, 20, 60)
    assert dec(hc, hi, bid)["verdict"] == "INSUFFICIENT", "[G18]"
    hc, hi, bid = arrays(1000, 150, 20, 60)
    assert dec(hc, hi, bid)["verdict"] == "PASS", "[G18] n_min off by one"


def test_G19_recompute_agrees_to_1e12_and_normal_approx_does_not():
    rng = random.Random(19)
    worst = 0.0
    for _ in range(40):
        n = rng.randrange(1000, 5027)
        h = rng.randrange(int(0.08 * n), int(0.13 * n))
        dc, di = rng.randrange(0, 300), rng.randrange(0, 300)
        r = S.recompute_exact(h, n, 100, dc, di)
        worst = max(worst, abs(r["p_chance"] - S.chance_leg_p(h, n, 100)),
                    abs(r["p_paired"] - S.paired_leg_p(dc, di)))
    assert worst <= 1e-12, f"[G19] worst {worst}"
    # the normal approximation (mutant) differs by far more than the tolerance
    n, h = 5026, 560
    approx = float(norm.sf((h - 0.5 - n * 0.1) / (n * 0.1 * 0.9) ** 0.5))
    assert abs(approx - S.recompute_exact(h, n, 100, 0, 0)["p_chance"]) > 1e-12


def test_G19_aggregate_refuses_when_recompute_disagrees(monkeypatch):
    sb = harness.Sandbox("g19_agg")
    rng = random.Random(5)
    hc = [int(rng.random() < 0.12) for _ in range(1200)]
    hi = [int(rng.random() < 0.1) for _ in range(1200)]
    sys.path.insert(0, str(HERE))
    import test_walk_forward_gate_core as core
    cfg, decl, origins, gidx = core._agg_fixture(sb, hc, hi)
    G.aggregate(cfg, decl, origins, gidx)
    monkeypatch.setattr(S, "chance_leg_p", lambda h, n, k, ds=1000:
                        float(norm.sf((h - 0.5 - n * k / ds) / (n * k / ds * (1 - k / ds)) ** 0.5)))
    with pytest.raises(G.GateError) as e:
        G.aggregate(cfg, decl, origins, gidx)
    assert "recompute disagrees" in str(e.value), "[G19] normal approximation accepted"
    sb.cleanup()


def test_block_signflip_and_supermartingale_paths():
    hc, hi, bid = arrays(5026, 400, 100, 300, n_blocks=8)
    v = dec(hc, hi, bid, pass_test="block_signflip")
    assert v["n_blocks"] == 8 and v["p_paired"] == pytest.approx(1 / 256), v
    assert v["verdict"] == "PASS"
    v = dec(hc, hi, bid, pass_test="test_supermartingale")
    assert v["supermartingale"]["reject"] and v["verdict"] == "PASS"
    hc, hi, bid = arrays(5026, 150, 150, 600)
    assert dec(hc, hi, bid, pass_test="test_supermartingale")["verdict"] == "FAIL"
    with pytest.raises(S.StatsError):
        S.lambda_sequence({"rule": "adaptive"}, 3)


# ------------------------------------------------------------------- G19b --------------
def _run(name, pass_test="per_draw_exact", reps=2000, decide_fn=None, seed=11):
    return S.run_scenario(name, block_lengths=GEOM, k=100, draw_space=1000, pass_test=pass_test,
                          node_alpha=0.005, n_min=1000, lam_rule=LAM, replicates=reps, seed=seed,
                          decide_fn=decide_fn)


def test_G19b_composite_reproduces_beta_rate_and_supermartingale_holds():
    r = _run("adaptive_overlap_composite", reps=20000)
    assert 0.016 <= r["rate"] <= 0.0225, f"[G19b] composite {r['rate']} (s36d: 1.90-1.92 %)"
    assert not r["passed_rule"], "[G19b] composite must fail the rule for per_draw_exact"
    m = _run("adaptive_overlap_composite", pass_test="test_supermartingale", reps=20000)
    assert m["upper95"] <= 0.005, f"[G19b] supermartingale {m}"


def test_G19b_anti_conservative_mutant_fails_calibration():
    def two_alpha(*a, **kw):
        kw["node_alpha"] = 2 * kw["node_alpha"]
        return S.decide(*a, **kw)
    m = _run("one_true_leg_chance", reps=20000, decide_fn=two_alpha, seed=3)
    assert not m["passed_rule"], f"[G19b mutant] one-sided at 2 alpha passed: {m}"
    ok = _run("N0", reps=2000)
    assert ok["passed_rule"], f"[G19b] N0 at node alpha fails: {ok}"
    calls = {"n": 0}

    def every_200th(*a, **kw):            # a test whose false-pass rate is exactly 0.005
        calls["n"] += 1
        return {"verdict": "PASS" if calls["n"] % 200 == 0 else "FAIL"}
    edge = _run("N0", reps=2000, decide_fn=every_200th)
    assert edge["rate"] == 0.005 and not edge["passed_rule"], f"[G19b rule] rate at alpha passed: {edge}"
    for r in (m, ok, edge):               # the declared rule, exactly: upper95 <= node alpha
        assert r["upper95"] == S.clopper_pearson_upper95(r["false_pass"], r["replicates"])
        assert r["passed_rule"] == (r["upper95"] <= 0.005), f"[G19b rule] {r}"


def test_G19b_record_promotion_and_missing_real_arms():
    sb = harness.Sandbox("g19b_rec")
    sb.write_cfg(calibration_replicates=3000, pass_test="block_signflip",
                 calibration_real_arm_pools=harness.write_cal_pools_record(    # [s301a B5] with its record
                     _real_arm_pools(sb.root), sb.cfg_raw["reservation"]["dataset_sha256"]),
                 calibration_scenarios=dict(FULL_CS, report_only=["beta_block_case"]))
    cfg = G.load_gate_config(sb.cfg_path)
    io = G._io()
    paths = io.gate_paths(cfg, REPO)
    gr = {"geometry": {"block_lengths": GEOM}}          # [s99f] the try's DECLARED geometry
    with pytest.raises(G.GateError) as e:
        G.check_promotion_calibration(paths, cfg, gr)
    assert e.value.code == "CALIBRATION_MISSING", "[§4.1 promotion] no record accepted"
    rec = G.run_calibration(paths, cfg, block_lengths=GEOM, workers=9)
    assert rec["passed"], rec
    assert G.check_promotion_calibration(paths, cfg, gr)["passed"]
    # [s99f F-7] the record is write-once and the run journaled; a rerun cannot replace it, and a
    # seed changed after the first run is not a new chance
    with pytest.raises(G.GateError) as e:
        G.run_calibration(paths, cfg, block_lengths=GEOM, workers=9)
    assert "CALIBRATION_EXISTS" in str(e.value)
    runs = (G.calibration_dir(paths) / "runs.jsonl").read_bytes().splitlines()
    assert len(runs) == 1 and oct((G.calibration_dir(paths) / "records" /
                                   f"{rec['_sha256']}.json").stat().st_mode & 0o777) == "0o444"
    sb.write_cfg(calibration_seed=cfg["calibration_seed"] + 1)
    with pytest.raises(G.GateError):
        G.check_promotion_calibration(paths, G.load_gate_config(sb.cfg_path), gr)
    sb.write_cfg(calibration_seed=cfg["calibration_seed"])
    # the same record does not serve another geometry or a larger replicate requirement
    with pytest.raises(G.GateError):
        G.check_promotion_calibration(paths, cfg, {"geometry": {"block_lengths": [600] * 8}})
    sb.write_cfg(calibration_replicates=3001)
    cfg = G.load_gate_config(sb.cfg_path)
    with pytest.raises(G.GateError):
        G.check_promotion_calibration(paths, cfg, gr)
    # real_arm_regenerated without the real arms' pools: never a pass, and [s99f4 X2-5] refused
    # before any line is journaled (a journaled run would govern and burn the geometry)
    sb.write_cfg(calibration_replicates=3000, calibration_real_arm_pools=None,
                 calibration_scenarios=FULL_CS)
    cfg = G.load_gate_config(sb.cfg_path)
    # [s104a owner F1] the X2-5 runs use another geometry: the full list is the same list, so
    # the first record above governs GEOM (CALIBRATION_EXISTS would come first)
    geom2 = [600] * len(GEOM)
    with pytest.raises(G.GateError) as e:
        G.run_calibration(paths, cfg, block_lengths=geom2, workers=9)
    assert "CALIBRATION_MISSING" in str(e.value), e.value
    with pytest.raises(S.StatsError):
        S.calibrate(block_lengths=GEOM, k=100, draw_space=1000, pass_test="per_draw_exact",
                    node_alpha=0.005, n_min=1000, lam_rule=LAM, replicates=10, seed=1,
                    required=["N0", "real_arm_regenerated"], report_only=[])
    # pools that name a block the geometry lacks: the scenario is MISSING after the run; refused
    pools = sb.root / "pools_bad.jsonl"
    pools.write_text(json.dumps({"arm": "challenger", "block": 99, "pool": list(range(100))}))
    sb.write_cfg(calibration_replicates=3000, calibration_real_arm_pools=str(pools),
                 calibration_scenarios=FULL_CS)
    with pytest.raises(G.GateError) as e:
        G.run_calibration(paths, G.load_gate_config(sb.cfg_path), block_lengths=geom2, workers=9,
                          replicates=10)
    # [s301a B5] the gate now refuses such a file at its record (a hand-made file has none; with one,
    # its (arm, block) pairs are not the record's blocks 0..n-1 of two arms) before the stats layer
    assert "CAL_POOLS_UNRECORDED" in str(e.value), e.value
    harness.write_cal_pools_record(pools, sb.cfg_raw["reservation"]["dataset_sha256"])
    with pytest.raises(G.GateError) as e:
        G.run_calibration(paths, G.load_gate_config(sb.cfg_path), block_lengths=geom2, workers=9,
                          replicates=10)
    assert "CAL_POOLS_UNRECORDED" in str(e.value), e.value
    assert (G.calibration_dir(paths) / "runs.jsonl").read_bytes().splitlines() == runs, \
        "[X2-5] a run whose required scenario could not run was journaled"
    sb.cleanup()


def test_s99f4_calibration_status_uses_the_declared_basis():
    """[s99f4 X2-1] At apply time the calibration is looked up with the k, draw space, node
    alpha, n_min and lambda the try DECLARED (geometry.calibration_basis), not the config's now;
    a declared geometry without that basis is not passed. [X2-3] calibrate refuses an empty
    required list. [X2-6] an honest supermartingale lambda is not refused NO_POSSIBLE_PASS."""
    sb = harness.Sandbox("s99f4_basis")
    sb.write_cfg(calibration_replicates=3000, pass_test="block_signflip",
                 calibration_real_arm_pools=harness.write_cal_pools_record(    # [s301a B5] with its record
                     _real_arm_pools(sb.root), sb.cfg_raw["reservation"]["dataset_sha256"]),
                 calibration_scenarios=FULL_CS)
    cfg = G.load_gate_config(sb.cfg_path)
    paths = G._io().gate_paths(cfg, REPO)
    bl = GEOM
    assert G.run_calibration(paths, cfg, block_lengths=bl, workers=9)["passed"]
    basis = {k: cfg[k] for k in S.CAL_BASIS_KEYS}
    geo = {"block_lengths": bl, "pass_test": cfg["pass_test"], "calibration_basis": basis}
    assert S.calibration_status(cfg, pass_test=cfg["pass_test"], geometry=geo)["passed"] is True
    cfg20 = dict(cfg, primary_k=20)                     # config edited after the try was declared
    assert S.calibration_status(cfg20, pass_test=cfg["pass_test"], geometry=geo)["passed"] is True
    geo20 = dict(geo, calibration_basis=dict(basis, primary_k=20))
    assert S.calibration_status(cfg, pass_test=cfg["pass_test"], geometry=geo20)["passed"] is False
    assert S.calibration_status(cfg, pass_test=cfg["pass_test"],
                                geometry={"block_lengths": bl})["passed"] is False
    assert S.calibration_status(cfg, pass_test="per_draw_exact", geometry=geo)["passed"] is False
    with pytest.raises(S.StatsError):
        S.calibrate(block_lengths=bl, k=100, draw_space=1000, pass_test="per_draw_exact",
                    node_alpha=0.005, n_min=1000, lam_rule=LAM, replicates=10, seed=1,
                    required=[], report_only=["beta_block_case"])
    G._refuse_impossible_pass(dict(cfg, pass_test="test_supermartingale",
                                   supermartingale_lambda=LAM), {"block_lengths": bl})
    sb.cleanup()


@pytest.mark.parametrize("drop", list(S.REQUIRED_SCENARIOS))
def test_s104a_F1_loader_refuses_a_required_list_short_of_the_eight(drop):
    """[s104a owner F1] all 8 brief scenarios are required: a config whose required list lacks
    any one of them (moved to report_only or dropped) is refused by the loader."""
    sb = harness.Sandbox(f"s104a_f1_{drop}")
    for where in ("report_only", None):
        req = [x for x in S.REQUIRED_SCENARIOS if x != drop]
        sb.write_cfg(calibration_scenarios={"required": req,
                                            "report_only": [drop] if where else []})
        with pytest.raises(G.GateError) as e:
            G.load_gate_config(sb.cfg_path)
        assert drop in str(e.value), e.value
    sb.write_cfg(calibration_scenarios=FULL_CS)                          # control
    assert G.load_gate_config(sb.cfg_path)["calibration_scenarios"]["required"] == FULL_CS["required"]
    sb.cleanup()


def test_s104a_F1_record_of_a_short_list_does_not_count():
    """[s104a owner F1] a calibration record whose run required fewer than the 8 (a config
    dict that never passed the loader) is not a passing calibration, though its own scenarios
    all passed."""
    sb = harness.Sandbox("s104a_f1_rec")
    sb.write_cfg(calibration_replicates=3000)
    cfg = G.load_gate_config(sb.cfg_path)
    short = dict(cfg, calibration_scenarios={"required": ["N0"], "report_only": []})
    paths = G._io().gate_paths(cfg, REPO)
    # [s109p root fix] such a dict is now refused before any work: run_calibration reads every
    # value from the committed file as loaded (only the seed may come from the dict), so a
    # short-list record is never made, journaled or counted
    with pytest.raises(G.GateError) as e:
        G.run_calibration(paths, short, block_lengths=GEOM, workers=2)
    assert "CONFIG_NOT_AS_LOADED" in str(e.value) and "calibration_scenarios" in str(e.value), e.value
    assert not (G.calibration_dir(paths) / "runs.jsonl").exists()
    c = G.calibration_for(paths, short, GEOM)
    assert c["record_sha256"] is None and c["passed"] is False, c
    sb.cleanup()
