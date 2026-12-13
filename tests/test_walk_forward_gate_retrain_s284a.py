"""[s284a] Gate side of the older-model arm (U1b) and the cadence tie (PLAN_s193c §6 items 2, 6).

Run: python -m pytest tests/test_walk_forward_gate_retrain_s284a.py   (CPU, synthetic only)
Sandboxes come from tests/fixtures/wf_gate/u2/harness.py (under <repo>/data/, never /tmp).
Each test fails on the code before s284a (no _retrain_declared, no case argument to _wf_argv,
no _check_retrain_effective, no `retrain` in the declaration).
"""
import copy
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, S = harness.load_gate()
REPO = harness.REPO
R_CH = {"schema": "tfm.gate.challenger.v1", "case": "R", "slice": "A", "changes": {}}


@pytest.fixture
def sb(request, monkeypatch):
    s = harness.Sandbox(request.node.name)
    harness.stand_in_committed(monkeypatch, s.cfg_path)
    yield s
    if not os.environ.get("WF_GATE_U2_KEEP"):
        s.cleanup()


def ctx(sb):
    cfg = G.load_gate_config(sb.cfg_path)
    io = G._io()
    return cfg, io, io.gate_paths(cfg, REPO)


def jtypes(io, paths):
    return [r["type"] for r in io.journal_read(paths)]


def code_of(fn):
    """The refusal reason: _refuse raises TRY_REFUSED and names the reason first in its text."""
    with pytest.raises(G.GateError) as e:
        fn()
    for reason in ("CADENCE_MISMATCH", "RETRAIN_ARMS_REFUSED"):
        if reason in str(e.value):
            return reason
    return e.value.code


def _cfg(base_args, cadence):
    return {"retrain_cadence_draws": cadence, "retrain_block_tolerance_draws": 5,     # [s296a F1]
            "wf": {"base_args": list(base_args)}}


# ------------------------------------------------------------------ cadence tie (item 2) ----
def test_cadence_must_equal_block_length():
    assert code_of(lambda: G._retrain_declared(_cfg(["--block-length", "600"], 300))) == "CADENCE_MISMATCH"
    assert code_of(lambda: G._retrain_declared(_cfg(["--blocks", "17"], 300))) == "CADENCE_MISMATCH"
    assert code_of(lambda: G._retrain_declared(_cfg(["--blocks", "17", "--block-length", "300"], 300))) \
        == "CADENCE_MISMATCH"
    assert code_of(lambda: G._retrain_declared(_cfg([], 300))) == "CADENCE_MISMATCH"
    geo = {"block_lengths": [298, 300, 302]}           # [s296a F1] the cut lengths are required
    wu = {"start_index": 1, "end_index": 301, "rows": 300}    # [s301a B1] the planned warm-up is required too
    r = G._retrain_declared(_cfg(["--block-length", "300"], 300), geo, wu)
    assert r["cadence_draws"] == 300 and r["block_length"] == 300
    assert r["older_model_arm"]["requested"] == "fresh_vs_stale" and r["older_model_arm"]["lag_origins"] == 1
    assert G._retrain_declared(_cfg(["--blocks", "0", "--block-length=300"], 300), geo, wu)["block_length"] == 300


def test_case_R_cadence_mismatch_refused_before_any_line(sb):
    sb.write_cfg(retrain_cadence_draws=300)                   # sandbox geometry: --block-length 600
    cfg, io, paths = ctx(sb)
    assert code_of(lambda: G.declare_try(paths, cfg, R_CH)) == "CADENCE_MISMATCH"
    assert jtypes(io, paths) == []
    sb.write_cfg(retrain_cadence_draws=600)
    cfg, io, paths = ctx(sb)
    d = G.declare_try(paths, cfg, R_CH)
    assert jtypes(io, paths) == ["TRY_DECLARED"]
    disk = (Path(paths.tries) / "A" / "1" / "declaration.json").read_bytes()
    assert b'"cadence_draws"' in disk and d["retrain"]["block_length"] == 600


def test_case_S_declaration_retrain_is_null(sb):
    cfg, io, paths = ctx(sb)
    d = G.declare_try(paths, cfg, sb.challenger())
    assert d["case"] == "S" and d["retrain"] is None


# ------------------------------------------------------------------ the wf child argv -------
def test_wf_argv_sets_retrain_flag_for_case_R_only(sb):
    cfg, io, paths = ctx(sb)
    a = (Path("/a.json"), Path("/o"), Path("/d.json"))
    s_argv = G._wf_argv(cfg, *a, span=[4402, 9428])
    assert "--retrain-arms" not in s_argv
    assert G._wf_argv(cfg, *a, span=[4402, 9428], case="S") == s_argv      # case S unchanged
    r_argv = G._wf_argv(cfg, *a, span=[4402, 9428], case="R")
    assert r_argv[:len(s_argv)] == s_argv and r_argv[len(s_argv):] == ["--retrain-arms", "fresh_vs_stale"]
    for extra in (["--retrain-arms", "fresh_vs_stale"], ["--retrain-arms=off"]):
        c2 = copy.deepcopy(cfg)
        c2["wf"]["base_args"] = list(c2["wf"]["base_args"]) + extra
        for case in ("S", "R"):
            assert code_of(lambda: G._wf_argv(c2, *a, span=[4402, 9428], case=case)) == "RETRAIN_ARMS_REFUSED"


def test_base_args_naming_retrain_flag_refused_before_any_line(sb):
    sb.write_cfg(retrain_cadence_draws=600)
    sb.cfg_raw["wf"]["base_args"] = list(sb.cfg_raw["wf"]["base_args"]) + ["--retrain-arms", "fresh_vs_stale"]
    sb.write_cfg()
    cfg, io, paths = ctx(sb)
    assert code_of(lambda: G.declare_try(paths, cfg, R_CH)) == "RETRAIN_ARMS_REFUSED"
    assert jtypes(io, paths) == []


# ------------------------------------------------------------------ after the child ---------
def test_check_retrain_effective():
    R, S_ = {"case": "R"}, {"case": "S"}
    for res in ({}, {"retrain_arms": None}, {"retrain_arms": {"effective": "off", "lag_origins": None}},
                {"retrain_arms": {"effective": "fresh_vs_stale", "lag_origins": 2}}):
        with pytest.raises(G.ArmsMismatch):
            G._check_retrain_effective(R, res)
    # [s296a F3] case R also names, per origin, which origin's model each arm voted with
    og = [{"origin": 1, "arms": [{"arm_id": "incumbent", "model_origin": "warmup"},
                                 {"arm_id": "challenger", "model_origin": 1}]},
          {"origin": 2, "arms": [{"arm_id": "incumbent", "model_origin": 1},
                                 {"arm_id": "challenger", "model_origin": 2}]}]
    ok = G._check_retrain_effective(R, {"retrain_arms": {"effective": "fresh_vs_stale", "lag_origins": 1},
                                        "origins": og})
    assert ok == {"requested": "fresh_vs_stale", "effective": "fresh_vs_stale", "lag_origins": 1,
                  "model_origins": [[1, "warmup", 1], [2, 1, 2]]}
    with pytest.raises(G.ArmsMismatch):
        G._check_retrain_effective(S_, {"retrain_arms": {"effective": "fresh_vs_stale", "lag_origins": 1}})
    assert G._check_retrain_effective(S_, {})["effective"] == "off"            # a pre-U1b driver
    assert G._check_retrain_effective(S_, {"retrain_arms": {"effective": "off"}})["requested"] == "off"


def test_gate_arms_file_names_retrain_for_case_R_only():
    base = {"_declaration_sha256": "0" * 64, "device": "cpu", "primary_k": 100,
            "incumbent": {"settings": {}}, "challenger_settings": {}}
    assert G._arms_file(dict(base, case="R"))["retrain_arms"] == "fresh_vs_stale"
    assert G._arms_file(dict(base, case="S"))["retrain_arms"] is None
