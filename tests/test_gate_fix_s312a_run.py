"""[s312a] Beta X-WF-GATE-RETRAIN R1 Q9 (owner 2026-12-12 08:00: "Gate Q9: yes, add the
block_signflip recovery regression first, then the full fresh-copy proof").

Beta Q9 verbatim: "The C4 run tests use the blind suite's `per_draw_exact` default. Add a recovery
regression using the shipped `block_signflip` setting so a change in the sealed cross-check record
is visible."

The blind suite's make_cfg sets pass_test per_draw_exact (tests/test_walk_forward_gate_blind.py:455-458)
because its 2-origin scenarios can never pass block_signflip (NO_POSSIBLE_PASS). Under per_draw_exact
the sealed cross-check record is only {"run": false, "reason": ...}. Here the try runs with the
shipped pass test (block_signflip) and the shipped cross-check settings
(signflip_crosscheck_max_blocks, signflip_crosscheck_tolerance), on 8 origin blocks of 150 draws
(2^-8 <= node_alpha 0.005; 8 <= the cross-check limit, so the exact cross-check runs).

  SF-shipped   the scenario really runs the shipped settings: pass_test, max blocks and tolerance
               equal configs/walk_forward_gate.json; the sealed cross-check record has run: true.
  SF-control   a case R try PASSes, crashes after gate_result.json is sealed and before TRY_ENDED;
               at restart the sealed PASS re-verifies and is counted PASS.
  SF-plant     the same, but the sealed cross-check record is changed before the restart (several
               plants); each ends ERROR with "the sealed PASS did not re-verify".

CPU, synthetic only; roots under the blind suite's run base, removed after.
Run: python -m pytest tests/test_gate_fix_s312a_run.py --basetemp <worktree>/data/...
"""
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_walk_forward_gate_blind as B  # noqa: E402

root = B.root
scen = B.scen

N_BLOCKS, BLOCK = 8, 150
SHIPPED = json.loads((B.REPO / "configs" / "walk_forward_gate.json").read_text())


def _signflip_scen(scen):
    """A case R scenario under the shipped pass test and cross-check settings (only the pass test
    differs from the blind default; the cross-check keys are the shipped ones, not overridden)."""
    s = scen(n_per_origin=(BLOCK,) * N_BLOCKS, overrides={"pass_test": SHIPPED["pass_test"]})
    for k in ("pass_test", "signflip_crosscheck_max_blocks", "signflip_crosscheck_tolerance",
              "block_signflip_max_blocks", "node_alpha"):
        assert s.cfg[k] == SHIPPED[k], k
    assert s.cfg["pass_test"] == "block_signflip"
    return s


def _crashed_pass(scen, monkeypatch, plant=None):
    """A case R try PASSes under block_signflip and crashes after gate_result.json is sealed,
    before TRY_ENDED; `plant` edits the sealed result; then reconcile_open_tries (the restart).
    Returns (verdict of the one TRY_ENDED line, the sealed result before the plant, after restart)."""
    s = _signflip_scen(scen)
    g = B.wfg()
    # challenger hits every 2nd draw, incumbent every 3rd: the challenger wins in every block
    s.plant_hits(set(range(0, s.n, 3)), set(range(0, s.n, 2)))
    s.write_plan()
    decl = g.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    assert decl["pass_test"] == "block_signflip"
    assert decl["geometry"]["block_lengths"] == [BLOCK] * N_BLOCKS
    real_end = g._end_try

    class Crash(Exception):
        pass

    def boom(*a, **k):
        raise Crash()
    monkeypatch.setattr(g, "_end_try", boom)
    with pytest.raises(Crash):
        g.run_try(s.paths, s.cfg, decl)
    monkeypatch.setattr(g, "_end_try", real_end)
    assert not [r for r in B.journal(s.paths) if r.get("type") == "TRY_ENDED"]
    grp = Path(s.paths.tries) / s.slice / "1" / "gate_result.json"
    sealed = json.loads(grp.read_bytes())
    assert sealed["verdict"] == "PASS", sealed.get("error")
    if plant:
        gr = json.loads(grp.read_bytes())
        plant(gr)
        assert gr != sealed, "the plant changed nothing"
        os.chmod(grp, 0o644)
        grp.write_text(json.dumps(gr))
    g.reconcile_open_tries(s.paths, s.cfg)
    ended = [r for r in B.journal(s.paths) if r.get("type") == "TRY_ENDED" and r.get("slice") == s.slice]
    assert len(ended) == 1
    after = json.loads(grp.read_bytes())
    return ended[0]["verdict"], sealed, after


def _xc(gr):
    return gr["statistics"]["signflip_crosscheck"]


def test_SF_shipped_crosscheck_runs_and_genuine_crashed_pass_reverifies(scen, monkeypatch):
    v, sealed, after = _crashed_pass(scen, monkeypatch)
    x = _xc(sealed)
    assert x["run"] is True and x["n_blocks"] == N_BLOCKS, x
    assert x["tolerance"] == SHIPPED["signflip_crosscheck_tolerance"]
    st = sealed["statistics"]
    for key in ("p_paired", "p_chance_signflip"):
        assert abs(x[key] - st[key]) <= SHIPPED["signflip_crosscheck_tolerance"], key
    assert v == "PASS", after.get("error")
    assert after == sealed, "a counted PASS keeps its sealed result unchanged"


def _flip_run(gr):
    _xc(gr)["run"] = False
    _xc(gr)["reason"] = "planted"


def _tolerance(gr):
    _xc(gr)["tolerance"] = 0.5


def _p_paired_exact(gr):
    x = _xc(gr)
    x["p_paired"] = x["p_paired"] * 0.5


def _n_blocks(gr):
    _xc(gr)["n_blocks"] = _xc(gr)["n_blocks"] + 1


def _dropped(gr):
    gr["statistics"].pop("signflip_crosscheck")


def _swap_to_not_run_record(gr):
    """the record a per_draw_exact try seals, put in place of the block_signflip one"""
    gr["statistics"]["signflip_crosscheck"] = {"run": False,
                                               "reason": "pass_test per_draw_exact: no sign-flip p-value"}


PLANTS = [("run_false", _flip_run), ("tolerance", _tolerance), ("p_paired_halved", _p_paired_exact),
          ("n_blocks", _n_blocks), ("record_dropped", _dropped), ("per_draw_record", _swap_to_not_run_record)]


@pytest.mark.parametrize("name,plant", PLANTS, ids=[p[0] for p in PLANTS])
def test_SF_changed_sealed_crosscheck_record_ends_error(scen, monkeypatch, name, plant):
    v, sealed, after = _crashed_pass(scen, monkeypatch, plant)
    assert v == "ERROR", name
    err = after.get("error", "")
    assert "did not re-verify" in err and "statistics recomputed" in err, err
