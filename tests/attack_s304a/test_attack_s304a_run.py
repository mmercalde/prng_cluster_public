"""[s304a] Re-attack, full case R tries through the gate and the blind suite's wf double (fake_wf.py).
Kept apart from test_attack_s304a.py because the u2 harness there installs module doubles.
test_C* FAIL on the package as built (s302a); test_ctrl_* PASS.
CPU, synthetic only; roots under the blind suite's run base, removed after.
Run: python -m pytest tests/attack_s304a/test_attack_s304a_run.py --basetemp <worktree>/data/...
"""
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import test_walk_forward_gate_blind as B  # noqa: E402

root = B.root
scen = B.scen
NOCAL = {"promotion_requires_calibration": False}


def _pass_try(s):
    """Declare and run a case R try that PASSes (per_draw_exact, challenger hits more)."""
    s.plant_hits(set(range(0, 1200, 3)), set(range(0, 1200, 2)))
    s.write_plan()
    g = B.wfg()
    decl = g.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    return g, decl


def _arms_result_path(s):
    return B.REPO / s.cfg["wf"]["out_root"] / s.slice / "try_1" / s.cfg["wf"]["result_file"]


def _rewrite_cfg(s, L):
    raw = json.loads(Path(s.cfg_path).read_text())
    a = list(raw["wf"]["base_args"])
    a[a.index("--block-length") + 1] = str(L)
    raw["wf"]["base_args"] = a
    raw["retrain_cadence_draws"] = L
    Path(s.cfg_path).write_text(json.dumps(raw, indent=1, sort_keys=True))
    return B.wfg().load_gate_config(s.cfg_path)


# ---------------------------------------------------------------------- C2 (LOW) ---------
def _entitlement_after(scen, new_L):
    s = scen(overrides=NOCAL)
    g, decl = _pass_try(s)
    res = g.run_try(s.paths, s.cfg, decl)
    assert res["_verdict"] == "PASS", res
    tested = decl["retrain"]["cadence_draws"]
    cfg2 = _rewrite_cfg(s, new_L) if new_L is not None else s.cfg
    try:
        g.after_try(s.paths, cfg2, res, decl)
    except B.io().GateError as e:
        return tested, None, e
    ent = [r for r in B.journal(s.paths) if r.get("type") == "ENTITLEMENT"]
    return tested, ent[-1], None


def test_C2_entitlement_cadence_is_the_tested_cadence(scen):
    """after_try (agents/walk_forward_gate.py:2960-2969) names cfg["retrain_cadence_draws"] of the
    config as loaded at after_try, not the declaration's retrain.cadence_draws; nothing compares the
    two or the config sha256 with the declaration's (run_try does, :2535-2539). A committed config
    changed between the try and after_try gives a standing ENTITLEMENT for an untested cadence,
    carried beside the block lengths that were tested."""
    tested, ent, err = _entitlement_after(scen, 300)
    if err is not None:
        return                                    # refused: the fix holds
    assert ent["cadence_draws"] == tested, \
        f"ENTITLEMENT cadence {ent['cadence_draws']} (state {ent['state']}), tested {tested}, " \
        f"block_lengths_tested {ent.get('block_lengths_tested')}"


def test_ctrl_C2_unchanged_config_entitles_the_tested_cadence(scen):
    tested, ent, err = _entitlement_after(scen, None)
    assert err is None, err
    assert ent["state"] == "standing" and ent["cadence_draws"] == tested


# ---------------------------------------------------------------------- C4 (LOW) ---------
def _crashed_pass(scen, monkeypatch, plant=None):
    """A case R try that PASSes and crashes after gate_result.json is written, before TRY_ENDED
    (run_try :2621-2622). `plant` edits the ARMS_RESULT the sealed PASS names and rebinds its sha."""
    s = scen()
    g, decl = _pass_try(s)
    real_end = g._end_try

    class Crash(Exception):
        pass

    def boom(*a, **k):
        raise Crash()
    monkeypatch.setattr(g, "_end_try", boom)
    with pytest.raises(Crash):
        g.run_try(s.paths, s.cfg, decl)
    monkeypatch.setattr(g, "_end_try", real_end)
    td = Path(s.paths.tries) / s.slice / "1"
    grp = td / "gate_result.json"
    gr = json.loads(grp.read_bytes())
    assert gr["verdict"] == "PASS", gr.get("error")
    if plant:
        rp = _arms_result_path(s)
        os.chmod(rp, 0o644)
        ar = json.loads(rp.read_bytes())
        plant(ar)
        rp.write_text(json.dumps(ar))
        gr["arms_result_sha256"] = B.sha(rp.read_bytes())
        os.chmod(grp, 0o644)
        grp.write_text(json.dumps(gr))
    g.reconcile_open_tries(s.paths, s.cfg)
    ended = [r for r in B.journal(s.paths) if r.get("type") == "TRY_ENDED" and r.get("slice") == s.slice]
    assert len(ended) == 1
    return ended[0]["verdict"]


def _arm_off(ar):
    ar["retrain_arms"] = {"requested": "off", "effective": "off"}
    for o in ar.get("origins") or []:
        for a in o.get("arms") or []:
            a.pop("model_origin", None)


def _warmup_moved(ar):
    w = ar["retrain_arms"]["warmup"]
    w["start_index"] = int(w["start_index"]) + 1


@pytest.mark.parametrize("plant", [_arm_off, _warmup_moved], ids=["older_model_arm_off", "warmup_moved"])
def test_C4_reconcile_rechecks_the_case_R_arm(scen, monkeypatch, plant):
    """_reverify_sealed_pass (:2628-2677) re-derives a sealed PASS from the ARMS_RESULT it names
    (validate_arms_result, aggregate, declared geometry, calibration) but never runs
    _check_retrain_effective (s284a, s296a F3/F4/F5, s301a B6) or _retrain_tested (s296a F1, s301a
    B1). A sealed case R PASS whose ARMS_RESULT says the older-model arm did not run, or names
    another warm-up block, is counted PASS at restart. run_try refuses both (ERROR)."""
    v = _crashed_pass(scen, monkeypatch, plant)
    assert v != "PASS", f"reconcile counted the planted case R result {v}"


def test_ctrl_C4_genuine_crashed_pass_is_kept(scen, monkeypatch):
    assert _crashed_pass(scen, monkeypatch) == "PASS"
