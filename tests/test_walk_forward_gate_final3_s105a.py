"""Item 7 Lane 1: tests for the owner's answers to s104a's three questions (task s105a).
Ruling: logs/e2e_session/OWNER_RULING_item7_3q_20261205.txt (question 1 here; question 2's tests
sit beside s104a's R8 tests in tests/test_walk_forward_gate_blind.py, test_s105a_3q2_*).

3q-1: the committed pass test is block_signflip; all 8 calibration scenarios stay required;
per_draw_exact stays selectable. The calibration tests run the real harness at the COMMITTED
geometry (configs/walk_forward_gate.json wf.base_args on slice A), the committed replicate count,
seed, rule, node alpha and scenario lists. The only values not taken from the committed config are
the sandbox state root and the real-arm pools: the committed config names none
(calibration_real_arm_pools null; they come from a real try), so synthetic pools are supplied, as
in tests/test_walk_forward_gate_stats.py. Synthetic data only; no draw value is read or printed.

Set S105A_CAL_OUT to a directory to keep each run's per-scenario table (rate, upper95, replicates).
"""
import datetime as dt
import json
import os
import sys
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, S = harness.load_gate()
COMMITTED = TREE / "configs" / "walk_forward_gate.json"
# every config key a calibration record or its lookup reads (run_calibration, calibration_for,
# check_promotion_calibration); each is taken from the committed config unchanged
CAL_KEYS = ("alpha", "try_budget", "node_alpha", "primary_k", "draw_space", "n_min", "pass_test",
            "supermartingale_lambda", "block_signflip_max_blocks", "calibration_replicates",
            "calibration_rule", "calibration_scenarios", "calibration_seed",
            "promotion_requires_calibration")


def _committed_cfg():
    return G.load_gate_config(COMMITTED)


def _committed_geometry(cfg):
    """The committed try geometry: planned_geometry on slice A with the committed wf.base_args,
    over synthetic keys of the real shape (two sessions a date), as the e2e suite's
    test_committed_geometry_gives_eight_origins_on_a does."""
    a = cfg["slices"]["A"]
    keys = [((dt.date(2000, 1, 1) + dt.timedelta(days=i // 2)).isoformat(),
             ("evening", "midday")[i % 2]) for i in range(a["end"] + 10)]
    return G.planned_geometry(cfg, [a["start"], a["end"]], keys)["block_lengths"]


def _real_arm_pools(root, n_blocks):
    p = Path(root) / "real_arm_pools.jsonl"
    p.write_text("\n".join(json.dumps({"arm": a, "block": b,
                                       "pool": list(range(100 * (a == "incumbent"),
                                                          100 * (a == "incumbent") + 100))})
                           for a in ("challenger", "incumbent") for b in range(n_blocks)))
    return str(p)


def test_s105a_3q1_committed_pass_test_is_block_signflip_and_per_draw_exact_stays_selectable():
    """[owner 3q-1] the committed config names block_signflip; all 8 brief scenarios are
    required; calibration is still required for promotion; per_draw_exact is still a registered
    value that a config may name (loader and U3 both admit it). Kills: committed pass_test left at
    per_draw_exact; per_draw_exact dropped from the registered values."""
    cfg = _committed_cfg()
    assert cfg["pass_test"] == "block_signflip"
    assert set(S.REQUIRED_SCENARIOS) <= set(cfg["calibration_scenarios"]["required"])
    assert cfg["promotion_requires_calibration"] is True
    assert "per_draw_exact" in S.PASS_TESTS and "per_draw_exact" in G.ENUMS["pass_test"]
    import importlib.util                     # the real U3 file (the harness may install doubles)
    spec = importlib.util.spec_from_file_location("s105a_real_u3",
                                                  TREE / "agents" / "walk_forward_gate_apply.py")
    GA = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(GA)
    assert GA.setting({}, "pass_test") == cfg["pass_test"], "U3's fallback equals the committed value"
    assert GA.setting({"pass_test": "per_draw_exact"}, "pass_test") == "per_draw_exact"
    sb = harness.Sandbox("s105a_3q1_select")
    try:
        sb.write_cfg(pass_test="per_draw_exact")
        assert G.load_gate_config(sb.cfg_path)["pass_test"] == "per_draw_exact"
    finally:
        sb.cleanup()


def test_s105a_3q1_committed_geometry_admits_a_block_signflip_pass():
    """[owner 3q-1] the committed geometry has enough origins for block_signflip to pass at the
    node alpha (2^-B <= node alpha, B <= block_signflip_max_blocks), so a try under the committed
    config is not refused NO_POSSIBLE_PASS. Kills: a committed geometry where the committed test
    can never pass."""
    cfg = _committed_cfg()
    bl = _committed_geometry(cfg)
    assert len(bl) == 8 and sum(bl) == cfg["slices"]["A"]["end"] - cfg["slices"]["A"]["start"]
    G._refuse_impossible_pass(cfg, {"block_lengths": bl})              # no refusal
    assert S.signflip_reject_count(len(bl), cfg["node_alpha"]) >= 1


@pytest.mark.parametrize("pass_test,expect_pass", [("block_signflip", True),
                                                   ("per_draw_exact", False)])
def test_s105a_3q1_calibration_at_the_committed_settings(pass_test, expect_pass):
    """[owner 3q-1] the real calibration harness at the committed geometry, replicate count,
    seed, rule and the full required list: block_signflip passes all 8 required scenarios and the
    promotion check finds the record; per_draw_exact under the same 8 does not pass, and the
    promotion check refuses (CalibrationMissing). Each record is the committed replicate count
    (replicates_meet_config). Kills: a committed config whose calibration cannot pass; a
    per_draw_exact record passed without all 8."""
    committed = json.loads(COMMITTED.read_bytes())
    cfg0 = _committed_cfg()
    bl = _committed_geometry(cfg0)
    sb = harness.Sandbox(f"s105a_3q1_cal_{pass_test}")
    try:
        over = {k: committed[k] for k in CAL_KEYS}
        over.update(pass_test=pass_test,
                    calibration_real_arm_pools=harness.write_cal_pools_record(    # [s301a B5] with its record
                        _real_arm_pools(sb.root, len(bl)), sb.cfg_raw["reservation"]["dataset_sha256"]))
        sb.write_cfg(**over)
        cfg = G.load_gate_config(sb.cfg_path)
        for k in CAL_KEYS:
            if k != "pass_test":
                assert cfg[k] == cfg0[k], k
        paths = G._io().gate_paths(cfg, harness.REPO)
        rec = G.run_calibration(paths, cfg, block_lengths=bl, workers=os.cpu_count())
        assert rec["replicates"] == cfg0["calibration_replicates"] and rec["replicates_meet_config"]
        assert rec["seed"] == cfg0["calibration_seed"]
        req = {x["scenario"]: x for x in rec["scenarios"] if x.get("required")}
        assert set(req) == set(S.REQUIRED_SCENARIOS), sorted(req)
        out = os.environ.get("S105A_CAL_OUT")
        if out:
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / f"calibration_{pass_test}.json").write_text(json.dumps({
                "pass_test": pass_test, "block_lengths": bl, "replicates": rec["replicates"],
                "seed": rec["seed"], "rule": rec["rule"], "passed": rec["passed"],
                "geometry_sha256": rec["geometry_sha256"],
                "scenarios": [{k: x.get(k) for k in ("scenario", "required", "replicates",
                                                     "false_pass", "rate", "upper95",
                                                     "passed_rule", "status")}
                              for x in rec["scenarios"]]}, indent=1))
        decl = {"geometry": {"block_lengths": bl}}
        if expect_pass:
            assert rec["passed"] is True
            assert all(x["passed_rule"] is True for x in req.values()), \
                {n: (x.get("rate"), x.get("upper95")) for n, x in req.items()}
            assert G.check_promotion_calibration(paths, cfg, decl)["passed"] is True
        else:
            assert rec["passed"] is False
            assert [n for n, x in req.items() if x["passed_rule"] is not True]
            with pytest.raises(G.CalibrationMissing):
                G.check_promotion_calibration(paths, cfg, decl)
    finally:
        sb.cleanup()
