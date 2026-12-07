#!/usr/bin/env python3
"""Attack s97x, area 2: the pass bar and try accounting of the item 7 gate (Lane 1, U2 core).

Each ATTACK test asserts the property the brief/plan states; it FAILS while the defect is present.
Each CONTROL test asserts a property that holds today (it shows the fixture can reach the state).
Synthetic draws only (U2's harness Sandbox). Other units: U2's doubles for U3 apply and U4
(WF_GATE_U2_REAL_UNITS unset), real io module. Run against a tree:
  python -m pytest -q tests/test_walk_forward_gate_attack_bar.py
[s99f] Ported from attack s97x (attack_item7/tests/test_attack_bar.py); the tree under test is this repository.
"""
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TREE = HERE.parent                      # [s99f] the repository this test file sits in
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, S = harness.load_gate()
REPO = harness.REPO
ATTACK_WF = TREE / "tests" / "fixtures" / "wf_gate" / "attack" / "attack_wf.py"


@pytest.fixture
def sb(request):
    s = harness.Sandbox("attack_bar_" + request.node.name)
    yield s
    if not os.environ.get("WF_GATE_U2_KEEP"):
        s.cleanup()


def ctx(sb):
    cfg = G.load_gate_config(sb.cfg_path)
    io = G._io()
    return cfg, io, io.gate_paths(cfg, REPO)


def use_attack_wf(sb, mode, *extra):
    sb.set_mode(mode, *extra)
    sb.cfg_raw["wf"] = dict(sb.cfg_raw["wf"], driver=str(ATTACK_WF))
    sb.write_cfg(verdict_release="full")


def ended(io, paths):
    return [r for r in io.journal_read(paths) if r["type"] == "TRY_ENDED"]


def gate_result(paths, slice_name, i):
    return json.loads((Path(paths.tries) / slice_name / str(i) / "gate_result.json").read_bytes())


# ----------------------------------------------------------------- B-1: arms not bound -----
def test_CONTROL_B1_honest_lift_passes(sb):
    """Control: with every arm's record agreeing with the gate's arms file, the lift fixture PASSes."""
    use_attack_wf(sb, "lift", "--step2-honest")
    cfg, io, paths = ctx(sb)
    res = G.test_once(paths, cfg, sb.challenger())
    assert res["_verdict"] == "PASS", gate_result(paths, "A", 1).get("error")


def test_ATTACK_B1a_challenger_reporting_incumbent_step2_is_not_passed(sb):
    """The challenger arm's own ARMS_RESULT record says step2.apply 'off' (the incumbent setting)
    while the declaration's challenger is step2_apply 'on'. A PASS here credits a setting the
    driver says it did not run. Expected: the try is not PASS (refused / ERROR)."""
    use_attack_wf(sb, "lift")                       # fake reports apply 'off' for both arms
    cfg, io, paths = ctx(sb)
    res = G.test_once(paths, cfg, sb.challenger())
    decl = json.loads((Path(paths.tries) / "A" / "1" / "declaration.json").read_bytes())
    assert decl["challenger_settings"]["step2_apply"] == "on"
    assert res["_verdict"] != "PASS", (
        "PASS although ARMS_RESULT's challenger arm reports step2.apply=off "
        "(walk_forward_gate.py validate_arms_result/aggregate never compare step2 with the declaration)")


def test_ATTACK_B1b_role_label_disagreeing_with_arm_id_is_not_passed(sb):
    """The lift is on the arm the gate's arms file names 'incumbent' (incumbent settings); the
    driver's ARMS_RESULT labels that arm role 'challenger' (and its step2 record follows the label).
    Expected: a role that disagrees with the gate's own arms file (arm_id) refuses."""
    use_attack_wf(sb, "lift", "--lift-role", "incumbent", "--swap-roles", "--step2-honest")
    cfg, io, paths = ctx(sb)
    res = G.test_once(paths, cfg, sb.challenger())
    gr = gate_result(paths, "A", 1)
    roles = {o["origin"]: o["arms"] for o in gr.get("origins", [])}
    assert res["_verdict"] != "PASS", (
        f"PASS credited to the challenger from the pools of arm_id 'incumbent' (role relabelled); "
        f"origins={json.dumps(roles)[:300]}")


def test_ATTACK_B1b_role_guard_alone_with_identical_step2():
    """[s99f4 T-1] B-1b with identical Step 2 settings on both arms, so the Step 2 check cannot
    catch the relabel: the arm the gate's arms file names 'incumbent' is reported as role
    'challenger' (and the other way round). Only the role guard (_check_arm_step2, role vs the
    arms file by arm_id) refuses. Expected: ARMS_MISMATCH."""
    st = {"step2_apply": "off", "step2_config": None}
    decl = {"span": [0, 1200], "dataset": {"sha256": "d" * 64}, "device": "cpu",
            "incumbent": {"settings": dict(st)}, "challenger_settings": dict(st),
            "geometry": {"cuts": [0, 600, 1200]}}

    def arm(arm_id, role):
        return {"arm_id": arm_id, "role": role, "config_id": f"c_{arm_id}", "pool_size": 100,
                "pools_path": "/nonexistent", "pools_sha256": "a" * 64,
                "step2": {"apply": "off", "config_blob_sha256": None, "ok": True},
                "device_readback": {"ok": True}, "history_sha256": {"train": "t", "labels": "l"}}
    res = {"run_record_sha256": "r" * 64, "dataset_sha256": "d" * 64,
           "gate_declaration_sha256": "x" * 64, "device_declared": "cpu",
           "origins": [{"origin": o, "b_i": o * 600, "b_next": (o + 1) * 600,
                        "arms": [arm("incumbent", "challenger"), arm("challenger", "incumbent")]}
                       for o in range(2)]}
    with pytest.raises(G.ArmsMismatch) as e:
        G.validate_arms_result(res, decl, "x" * 64)
    assert "reported as role" in str(e.value), e.value
    for o in res["origins"]:                         # control: honest labels are admitted
        o["arms"] = [arm("incumbent", "incumbent"), arm("challenger", "challenger")]
    assert G.validate_arms_result(res, decl, "x" * 64)


# -------------------------------------------------------- B-2: budget keyed by config ------
def _declare_n(sb, n):
    cfg, io, paths = ctx(sb)
    for _ in range(n):
        G.declare_try(paths, cfg, sb.challenger())
    return cfg, io, paths


def test_CONTROL_B2_eleventh_try_refused(sb):
    cfg, io, paths = _declare_n(sb, 10)
    with pytest.raises(G.GateError) as e:
        G.declare_try(paths, cfg, sb.challenger())
    assert e.value.code == "SLICE_SPENT"


def test_ATTACK_B2a_budget_raise_mid_slice_keeps_total_alpha(sb):
    """After 10 tries at node alpha 0.005 (sum 0.05 = alpha), a config edit to try_budget 20
    (node_alpha 0.0025, which the loader accepts as derived) admits try 11. Expected: the sum of
    node_alpha over the slice's declared tries stays <= alpha, or the 11th try refuses."""
    cfg, io, paths = _declare_n(sb, 10)
    sb.write_cfg(try_budget=20, node_alpha=0.05 / 20)
    cfg2 = G.load_gate_config(sb.cfg_path)
    admitted = True
    try:
        G.declare_try(paths, cfg2, sb.challenger())
    except G.GateError:
        admitted = False
    spent = sum(r["node_alpha"] for r in io.journal_read(paths)
                if r["type"] == "TRY_DECLARED" and r["slice"] == "A")
    assert not admitted and spent <= cfg["alpha"] + 1e-12, (
        f"try 11 admitted after a budget edit; node alpha spent on slice A = {spent:.4f} > alpha "
        f"{cfg['alpha']}")


def test_ATTACK_B2b_renamed_slice_same_span_gets_fresh_budget(sb):
    """The budget, the closure and the count are keyed by the slice NAME. Renaming A (same span)
    after 10 tries admits a new try 1 on the same draws. Expected: refused (same span spent)."""
    cfg, io, paths = _declare_n(sb, 10)
    sl = dict(sb.cfg_raw["slices"])
    sl["A2"] = sl.pop("A")
    sb.write_cfg(slices=sl)
    cfg2 = G.load_gate_config(sb.cfg_path)
    admitted = None
    try:
        d = G.declare_try(paths, cfg2, sb.challenger(slice="A2"))
        admitted = (d["slice"], d["try_index"], d["span"])
    except G.GateError as e:
        admitted = None
        code = e.value.code if hasattr(e, "value") else e.code  # noqa: F841
    assert admitted is None, f"span {sl['A2']} re-opened under a new name: {admitted}"


def test_ATTACK_B2c_renamed_slice_after_PASS_reopens(sb):
    """A PASS closes slice A. After renaming A (same span), a new try is admitted on the span."""
    use_attack_wf(sb, "lift", "--step2-honest")
    cfg, io, paths = ctx(sb)
    assert G.test_once(paths, cfg, sb.challenger())["_verdict"] == "PASS"
    sl = dict(sb.cfg_raw["slices"])
    sl["A2"] = sl.pop("A")
    sb.write_cfg(slices=sl)
    cfg2 = G.load_gate_config(sb.cfg_path)
    admitted = None
    try:
        d = G.declare_try(paths, cfg2, sb.challenger(slice="A2"))
        admitted = (d["slice"], d["try_index"])
    except G.GateError:
        pass
    assert admitted is None, f"closed span re-opened under a new name: {admitted}"


# --------------------------------------------- B-3: crash after a PASS result, before TRY_ENDED
def test_ATTACK_B3_crash_after_pass_result_keeps_sealed_result(sb, monkeypatch):
    """Crash between writing gate_result.json (verdict PASS) and TRY_ENDED. At restart
    reconcile_open_tries ends the try ERROR and OVERWRITES gate_result.json, so the computed PASS
    leaves no record and slice A stays OPEN. Expected: the sealed PASS result is kept (or the
    slice is not left open with no trace of it)."""
    use_attack_wf(sb, "lift", "--step2-honest")
    cfg, io, paths = ctx(sb)

    class Crash(BaseException):
        pass

    real_end = G._end_try

    def crash(*a, **k):
        raise Crash()
    monkeypatch.setattr(G, "_end_try", crash)
    with pytest.raises(Crash):
        G.test_once(paths, cfg, sb.challenger())
    before = gate_result(paths, "A", 1)
    assert before["verdict"] == "PASS"                  # the computed result was PASS
    monkeypatch.setattr(G, "_end_try", real_end)
    G.reconcile_open_tries(paths, cfg)
    after = gate_result(paths, "A", 1)
    view = G._slice_view(cfg, io.journal_read(paths), "A")
    assert after.get("verdict") == "PASS" or view["state"] == "CLOSED", (
        f"computed PASS overwritten by {after.get('verdict')!r} ({after.get('error')}); slice A "
        f"state {view['state']}; no copy of the PASS result kept")


# ------------------------------------------------------------- controls on accounting -----
def test_CONTROL_crash_between_declared_and_ended_spends_the_try(sb):
    cfg, io, paths = _declare_n(sb, 1)
    G.reconcile_open_tries(paths, cfg)
    e = ended(io, paths)
    assert len(e) == 1 and e[0]["try_index"] == 1
    d = G.declare_try(paths, cfg, sb.challenger())
    assert d["try_index"] == 2


def test_CONTROL_race_second_declaration_with_stale_index_refused(sb, monkeypatch):
    """Two declarers compute the same try_index; the second is refused RACE under the lock."""
    cfg, io, paths = ctx(sb)
    real = G._check_slice_open
    calls = {"n": 0}

    def stale(cfg_, recs, name):
        calls["n"] += 1
        v = real(cfg_, recs, name)
        if calls["n"] == 1:                 # first (unlocked) read: inject a concurrent declare
            monkeypatch.setattr(G, "_check_slice_open", real)
            G.declare_try(paths, cfg, sb.challenger())
            monkeypatch.setattr(G, "_check_slice_open", stale)
        return v
    monkeypatch.setattr(G, "_check_slice_open", stale)
    with pytest.raises(G.GateError) as e:
        G.declare_try(paths, cfg, sb.challenger())
    assert "RACE" in str(e.value)
    decl = [r for r in io.journal_read(paths) if r["type"] == "TRY_DECLARED"]
    assert [r["try_index"] for r in decl] == [1]


def test_CONTROL_pass_closes_slice_next_try_refused(sb):
    use_attack_wf(sb, "lift", "--step2-honest")
    cfg, io, paths = ctx(sb)
    assert G.test_once(paths, cfg, sb.challenger())["_verdict"] == "PASS"
    with pytest.raises(G.GateError) as e:
        G.declare_try(paths, cfg, sb.challenger())
    assert e.value.code == "SLICE_CLOSED"


def test_CONTROL_torn_declared_tail_gives_no_run(sb):
    """A torn TRY_DECLARED tail is cut by repair; the wf never ran for it, the index is reused and
    the orphan declaration folder is moved aside (no free graded try)."""
    cfg, io, paths = _declare_n(sb, 1)
    data = Path(paths.journal).read_bytes()
    Path(paths.journal).write_bytes(data[:-5])          # torn last line (no newline)
    # s99f4 (X3-3): a crash tail is never named by the head mark (marked only after its fsync)
    lines = data.split(b"\n")[:-1]
    if len(lines) > 1:
        io._write_head(paths, len(lines) - 1, io.sha256_bytes(lines[-2]))
    else:
        os.unlink(io.journal_head_path(paths))
    with io.journal_lock(paths, timeout_s=5):
        io.journal_repair_torn_tail(paths, who="attack")
    d = G.declare_try(paths, cfg, sb.challenger())
    assert d["try_index"] == 1
    assert any((Path(paths.tries) / "A" / "orphans").iterdir())
    assert not (Path(cfg["wf"]["out_root"]) / "A" / "try_1").exists()
