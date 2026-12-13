"""[s306a] Full case R tries through the gate and the blind suite's wf double (fake_wf.py).
Kept apart from test_gate_fix_s306a.py because the u2 harness there installs module doubles
(as s304a's two files).

  R-run  a case R try runs its wf child with case R's own block length (wf.retrain_block_length),
         not case S's (wf.base_args), and the pass record names it and the setting.
  C4     the crash re-check counts a sealed case R PASS only after the case R checks (more plants
         than s304a's two: sealed record doctored, lag broken, setting removed).
  K5/K6  run-level mutants (source mutant / monkeypatch), each killed.

CPU, synthetic only; roots under the blind suite's run base, removed after.
Run: python -m pytest tests/test_gate_fix_s306a_run.py --basetemp <worktree>/data/...
"""
import json
import os
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_walk_forward_gate_blind as B  # noqa: E402

root = B.root
scen = B.scen
GATE_PY = B.REPO / "agents" / "walk_forward_gate.py"


def _set_case_S_block_length(s, L):
    """Case S's geometry (wf.base_args --block-length) moved to L; case R's own setting kept."""
    raw = json.loads(Path(s.cfg_path).read_text())
    a = list(raw["wf"]["base_args"])
    a[a.index("--block-length") + 1] = str(L)
    raw["wf"]["base_args"] = a
    Path(s.cfg_path).write_text(json.dumps(raw, indent=1, sort_keys=True))
    s.cfg = B.wfg().load_gate_config(s.cfg_path)
    return raw


def _wf_argv_logged(s):
    calls = s.calls("wf_calls.jsonl")
    assert len(calls) == 1, calls
    return calls[0]["argv"]


def _run_case_R(s, g):
    s.plant_hits(set(range(0, 1200, 3)), set(range(0, 1200, 2)))
    s.write_plan()
    decl = g.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    res = g.run_try(s.paths, s.cfg, decl)
    gr = json.loads((Path(s.paths.tries) / s.slice / "1" / "gate_result.json").read_text())
    return decl, res, gr


def check_run_uses_case_R_setting(s, g):
    raw = _set_case_S_block_length(s, 1200)          # case S: one block; case R: 600 (two blocks)
    assert raw["wf"]["retrain_block_length"] == 600 and raw["retrain_cadence_draws"] == 600
    decl, res, gr = _run_case_R(s, g)
    argv = _wf_argv_logged(s)
    assert argv.count("--block-length") == 1 and argv[argv.index("--block-length") + 1] == "600", argv
    assert argv[argv.index("--retrain-arms") + 1] == "fresh_vs_stale"
    assert res["_verdict"] == "PASS", gr.get("error")
    assert decl["geometry"]["block_lengths"] == [600, 600]
    ra = gr["retrain_arms"]
    assert ra["block_length"] == 600 and ra["block_length_setting"]["key"] == "wf.retrain_block_length"
    assert ra["block_length_setting"]["value"] == 600 and ra["block_lengths_tested"] == [600, 600]
    return gr


def test_case_R_run_uses_its_own_block_length(scen):
    check_run_uses_case_R_setting(scen(), B.wfg())


def test_mutant_K5_run_argv_from_case_S_is_killed(scen):
    """K5: run_try builds the wf argv from case S's base_args. The child then gets --block-length 1200."""
    needle = '        rc = _run_child(paths, cfg, _wf_argv(case_cfg(cfg, decl["case"]), arms_p, out_dir,   # [s306a]\n'
    src = GATE_PY.read_text()
    assert src.count(needle) == 1
    name = "wfg_s306a_K5"
    m = types.ModuleType(name)
    m.__file__ = str(GATE_PY)
    sys.modules[name] = m
    try:
        exec(compile(src.replace(needle, needle.replace('case_cfg(cfg, decl["case"])', "cfg")), str(GATE_PY),
                     "exec"), m.__dict__)
        with pytest.raises((AssertionError, KeyError)):
            check_run_uses_case_R_setting(scen(), m)
    finally:
        sys.modules.pop(name, None)


# ---------------------------------------------------------------------------- C4 ------------
def _arms_result_path(s):
    return B.REPO / s.cfg["wf"]["out_root"] / s.slice / "try_1" / s.cfg["wf"]["result_file"]


def _crashed_pass(scen, monkeypatch, plant_ar=None, plant_gr=None, recheck=None):
    """As s304a's helper: a case R try PASSes and crashes after gate_result.json, before TRY_ENDED;
    `plant_ar` edits the ARMS_RESULT (its sha rebound in the result), `plant_gr` the sealed result;
    then reconcile_open_tries. `recheck` replaces _recheck_retrain (the K6 mutant)."""
    s = scen()
    g = B.wfg()
    s.plant_hits(set(range(0, 1200, 3)), set(range(0, 1200, 2)))
    s.write_plan()
    decl = g.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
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
    if plant_ar:
        rp = _arms_result_path(s)
        os.chmod(rp, 0o644)
        ar = json.loads(rp.read_bytes())
        plant_ar(ar)
        rp.write_text(json.dumps(ar))
        gr["arms_result_sha256"] = B.sha(rp.read_bytes())
    if plant_gr:
        plant_gr(gr)
    if plant_ar or plant_gr:
        os.chmod(grp, 0o644)
        grp.write_text(json.dumps(gr))
    if recheck is not None:
        monkeypatch.setattr(g, "_recheck_retrain", recheck)
    g.reconcile_open_tries(s.paths, s.cfg)
    ended = [r for r in B.journal(s.paths) if r.get("type") == "TRY_ENDED" and r.get("slice") == s.slice]
    assert len(ended) == 1
    after = json.loads(grp.read_bytes())
    return ended[0]["verdict"], after


def _lag_broken(ar):
    o = ar["origins"][1]
    for a in o["arms"]:
        if a.get("arm_id") == "incumbent":
            a["model_origin"] = "warmup"


def _sealed_stray(gr):
    gr["retrain_arms"]["max_stray_draws"] = 0
    gr["retrain_arms"]["block_lengths_tested"] = [600, 599]


def _sealed_setting_removed(gr):
    gr["retrain_arms"].pop("block_length_setting", None)


PLANTS = [("lag_broken", _lag_broken, None), ("sealed_record_doctored", None, _sealed_stray),
          ("sealed_setting_removed", None, _sealed_setting_removed)]


@pytest.mark.parametrize("name,par,pgr", PLANTS, ids=[p[0] for p in PLANTS])
def test_C4_reconcile_refuses_planted_case_R_pass(scen, monkeypatch, name, par, pgr):
    v, after = _crashed_pass(scen, monkeypatch, par, pgr)
    assert v != "PASS", name
    assert "did not re-verify" in after.get("error", ""), after.get("error")


def test_C4_control_genuine_crashed_pass_is_kept(scen, monkeypatch):
    v, after = _crashed_pass(scen, monkeypatch)
    assert v == "PASS" and after["retrain_arms"]["block_length_setting"]["key"] == "wf.retrain_block_length"


@pytest.mark.parametrize("name,par,pgr", PLANTS, ids=[p[0] for p in PLANTS])
def test_mutant_K6_reverify_without_recheck_is_killed(scen, monkeypatch, name, par, pgr):
    """K6: _reverify_sealed_pass without _recheck_retrain counts each plant PASS (so the C4 tests
    above, and s304a's C4, catch the mutant)."""
    v, _ = _crashed_pass(scen, monkeypatch, par, pgr, recheck=lambda *a, **k: None)
    assert v == "PASS", f"{name}: without the re-check the plant is not counted PASS; the C4 test does not lean on it"
