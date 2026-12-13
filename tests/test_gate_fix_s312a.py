"""[s312a] Beta X-WF-GATE-RETRAIN R1 Q9, case S (owner 2026-12-12 08:00: "Gate Q9: yes, add the
block_signflip recovery regression first, then the full fresh-copy proof").

The same recovery regression as tests/test_gate_fix_s312a_run.py (case R, blind doubles), here for a
case S try in the u2 harness (tests/fixtures/wf_gate/u2/harness.py), which runs case S tries with its
Step 2 doubles and the real grader. The u2 sandbox names pass_test per_draw_exact
(harness.py, "[s105a owner 3q-1]"); here it is set back to the shipped value (block_signflip) and the
sandbox's one slice (1200 draws) is cut into 8 blocks of 150, so block_signflip can pass and the
exact cross-check (shipped limit and tolerance) runs.

  SFS-control  a case S try PASSes, crashes after gate_result.json is sealed, before TRY_ENDED; at
               restart the sealed PASS re-verifies and is counted PASS.
  SFS-plant    the sealed cross-check record changed before the restart ends ERROR.

Kept apart from the blind file: the u2 harness installs module doubles (as s304a and s306a split).
Run: python -m pytest tests/test_gate_fix_s312a.py --basetemp <worktree>/data/...  (CPU, synthetic)
"""
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, S = harness.load_gate()
SHIPPED = json.loads((REPO / "configs" / "walk_forward_gate.json").read_text())
N_BLOCKS, BLOCK = 8, 150


@pytest.fixture
def sb(request, monkeypatch):
    s = harness.Sandbox(request.node.name)
    harness.stand_in_committed(monkeypatch, s.cfg_path)        # [s104a owner F5]
    yield s
    if not os.environ.get("WF_GATE_U2_KEEP"):
        s.cleanup()


def _signflip_sandbox(sb):
    sb.set_mode("lift")
    a = list(sb.cfg_raw["wf"]["base_args"])
    a[a.index("--block-length") + 1] = str(BLOCK)
    sb.cfg_raw["wf"] = dict(sb.cfg_raw["wf"], base_args=a)
    sb.write_cfg(pass_test=SHIPPED["pass_test"])
    cfg = G.load_gate_config(sb.cfg_path)
    for k in ("pass_test", "signflip_crosscheck_max_blocks", "signflip_crosscheck_tolerance",
              "block_signflip_max_blocks", "node_alpha"):
        assert cfg[k] == SHIPPED[k], k
    assert cfg["pass_test"] == "block_signflip"
    io = G._io()
    return cfg, io, io.gate_paths(cfg, REPO)


def _crashed_pass(sb, monkeypatch, plant=None):
    cfg, io, paths = _signflip_sandbox(sb)
    decl = G.declare_try(paths, cfg, sb.challenger({"step2_apply": "on", "step2_config": sb.step2_files()}))
    assert decl["case"] == "S" and decl["retrain"] is None
    assert decl["pass_test"] == "block_signflip"
    assert decl["geometry"]["block_lengths"] == [BLOCK] * N_BLOCKS, decl["geometry"]
    real_end = G._end_try

    class Crash(Exception):
        pass

    def boom(*a, **k):
        raise Crash()
    monkeypatch.setattr(G, "_end_try", boom)
    with pytest.raises(Crash):
        G.run_try(paths, cfg, decl)
    monkeypatch.setattr(G, "_end_try", real_end)
    assert "TRY_ENDED" not in [r["type"] for r in io.journal_read(paths)]
    grp = Path(paths.tries) / "A" / "1" / "gate_result.json"
    sealed = json.loads(grp.read_bytes())
    assert sealed["verdict"] == "PASS", sealed.get("error")
    if plant:
        gr = json.loads(grp.read_bytes())
        plant(gr)
        assert gr != sealed, "the plant changed nothing"
        os.chmod(grp, 0o644)
        grp.write_text(json.dumps(gr))
    G.reconcile_open_tries(paths, cfg)
    ended = [r for r in io.journal_read(paths) if r.get("type") == "TRY_ENDED"]
    assert len(ended) == 1
    return ended[0]["verdict"], sealed, json.loads(grp.read_bytes())


def _xc(gr):
    return gr["statistics"]["signflip_crosscheck"]


def test_SFS_shipped_crosscheck_runs_and_genuine_crashed_case_S_pass_reverifies(sb, monkeypatch):
    v, sealed, after = _crashed_pass(sb, monkeypatch)
    x = _xc(sealed)
    assert x["run"] is True and x["n_blocks"] == N_BLOCKS, x
    assert x["tolerance"] == SHIPPED["signflip_crosscheck_tolerance"]
    assert v == "PASS", after.get("error")
    assert after == sealed


def _flip_run(gr):
    _xc(gr)["run"] = False
    _xc(gr)["reason"] = "planted"


def _p_chance_signflip(gr):
    x = _xc(gr)
    x["p_chance_signflip"] = x["p_chance_signflip"] * 0.5


def _dropped(gr):
    gr["statistics"].pop("signflip_crosscheck")


PLANTS = [("run_false", _flip_run), ("p_chance_signflip_halved", _p_chance_signflip),
          ("record_dropped", _dropped)]


@pytest.mark.parametrize("name,plant", PLANTS, ids=[p[0] for p in PLANTS])
def test_SFS_changed_sealed_crosscheck_record_ends_error(sb, monkeypatch, name, plant):
    v, sealed, after = _crashed_pass(sb, monkeypatch, plant)
    assert v == "ERROR", name
    err = after.get("error", "")
    assert "did not re-verify" in err and "statistics recomputed" in err, err
