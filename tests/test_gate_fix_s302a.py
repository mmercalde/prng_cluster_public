"""[s302a] Gate test: the retrain cadence and the block length set to 300.

Owner 2026-12-11 20:52 verbatim: "Tolerance: 6 draws, with cadence 300."
Owner 2026-12-11 23:14 verbatim: "Gate: yes, a short round sets retrain_cadence_draws to 300 and the
block length to 300, as ruled at 20:52, then the re-attack."
[s306a] Owner 2026-12-12 01:11 verbatim: "Gate: raise signflip_crosscheck_max_blocks to 17. Case S stays
at block length 600; case R uses 300." The block length checked here is case R's own setting,
wf.retrain_block_length; case S's wf.base_args --block-length is 600 again, as on main c832b4f.

Run: python -m pytest tests/test_gate_fix_s302a.py --basetemp <worktree>/data/...  (CPU, synthetic only)
No real draw is read. The sandbox is the u2 harness's (synthetic dates, two sessions a day).

Each check is a function of a config dict (and the gate module), so the mutant tests can hand it a
changed config or a changed gate and see it fail.
"""
import copy
import json
import os
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, _S = harness.load_gate()
CFG_PATH = REPO / "configs" / "walk_forward_gate.json"
GATE_PY = REPO / "agents" / "walk_forward_gate.py"
RULING = "owner 2026-12-11 20:52 and 23:14: cadence 300"


def _committed():
    return json.loads(CFG_PATH.read_text())


def _block_length(raw):
    """[s306a] case R's block length: its own setting (owner 2026-12-12 01:11)."""
    return int(raw["wf"]["retrain_block_length"])


def _case_s_block_length(raw):
    a = list(raw["wf"]["base_args"])
    return int(a[a.index("--block-length") + 1])


def _flat(raw):
    """The keys _retrain_declared reads, from a raw config, as a case R try reads them
    ([s306a] G.case_cfg: --block-length from wf.retrain_block_length)."""
    return G.case_cfg({"retrain_cadence_draws": raw["retrain_cadence_draws"],
                       "retrain_block_tolerance_draws": raw["retrain_block_tolerance_draws"],
                       "wf": dict(raw["wf"])}, "R")


def _wu(rows, end=1200):
    return {"start_index": end - rows, "end_index": end, "rows": rows}


# ------------------------------------------------------------------------------ checks -------
def check_shipped(raw):
    """The committed values and their provenance."""
    assert raw["retrain_cadence_draws"] == 300, raw["retrain_cadence_draws"]
    assert _block_length(raw) == 300, raw["wf"]
    assert _case_s_block_length(raw) == 600, raw["wf"]["base_args"]       # [s306a] case S as on main
    assert raw["retrain_block_tolerance_draws"] == 6
    assert raw["apply"] == "off"
    assert RULING in raw["description"]


def check_declares(raw, sb, gate=G):
    """A case R try declared through declare_try with the committed cadence and block length (the
    sandbox supplies only the dataset, slices and doubles) is not refused for cadence or block
    length: TRY_DECLARED, cadence 300 tested on blocks within the tolerance."""
    sb.pin_retrain_block_length(raw["wf"]["retrain_block_length"])      # [s306a] case R's own setting
    sb.write_cfg(retrain_cadence_draws=raw["retrain_cadence_draws"],
                 retrain_block_tolerance_draws=raw["retrain_block_tolerance_draws"])
    cfg = gate.load_gate_config(sb.cfg_path)
    io = gate._io()
    paths = io.gate_paths(cfg, REPO)
    ch = {"schema": "tfm.gate.challenger.v1", "case": "R", "slice": "A", "changes": {}}
    try:
        d = gate.declare_try(paths, cfg, ch)
    except gate.GateError as e:
        raise AssertionError(f"case R refused: {getattr(e, 'code', '')} {getattr(e, 'reason', '')} {e}")
    assert [r["type"] for r in io.journal_read(paths)] == ["TRY_DECLARED"]
    r = d["retrain"]
    assert r["cadence_draws"] == 300 and r["block_length"] == 300, r
    assert r["max_stray_draws"] <= raw["retrain_block_tolerance_draws"], r
    return d


def check_tolerance_edge(raw, gate=G):
    """With the committed config: blocks of 300 + 6 (and 300 - 6) are recorded; 300 + 7 and
    300 - 7, in a graded block or in the warm-up, refuse BLOCK_LENGTH_STRAYS."""
    c = _flat(raw)
    r = gate._retrain_declared(c, {"block_lengths": [306, 294, 300]}, _wu(306))
    assert r["max_stray_draws"] == 6 and r["tolerance_draws"] == 6, r
    for geo, wu in (({"block_lengths": [300, 307]}, _wu(300)),
                    ({"block_lengths": [293, 300]}, _wu(300)),
                    ({"block_lengths": [300, 300]}, _wu(307))):
        with pytest.raises(gate.GateError) as e:
            gate._retrain_declared(c, geo, wu)
        assert getattr(e.value, "reason", None) == "BLOCK_LENGTH_STRAYS", (geo, wu, e.value)
        assert "300" in str(e.value) and "more than retrain_block_tolerance_draws 6" in str(e.value)


# ------------------------------------------------------------------------------ tests --------
@pytest.fixture
def sb(request, monkeypatch):
    s = harness.Sandbox(request.node.name)
    harness.stand_in_committed(monkeypatch, s.cfg_path)        # [s104a owner F5]
    yield s
    if not os.environ.get("WF_GATE_U2_KEEP"):
        s.cleanup()


def test_shipped_cadence_and_block_length_are_300():
    check_shipped(_committed())
    cfg = G.load_gate_config(CFG_PATH)                 # the loader accepts the shipped values
    assert cfg["retrain_cadence_draws"] == 300 and G._wf_arg(G.case_cfg(cfg, "R"), "--block-length") == "300"
    assert G._wf_arg(cfg, "--block-length") == "600"                     # [s306a] case S


def test_retrain_try_with_committed_config_is_not_refused(sb):
    d = check_declares(_committed(), sb)
    # sandbox slice A [1200, 2400), two sessions a day: four blocks of 300, a warm-up of 300
    assert d["retrain"]["block_lengths_tested"] == [300, 300, 300, 300]
    assert d["retrain"]["warmup_block"] == {"start_index": 900, "end_index": 1200, "rows": 300}


def test_block_length_300_plus_7_is_refused_with_tolerance_6():
    check_tolerance_edge(_committed())


def test_cadence_and_block_length_must_move_together():
    """The pair is checked: the committed cadence with the old 600 block length refuses."""
    raw = copy.deepcopy(_committed())
    raw["wf"]["retrain_block_length"] = 600                              # [s306a] case R's setting
    with pytest.raises(G.GateError) as e:
        G._retrain_declared(_flat(raw), {"block_lengths": [600]}, _wu(600))
    assert getattr(e.value, "reason", None) == "CADENCE_MISMATCH"


# ------------------------------------------------------------------------------ mutants ------
def _mutant_gate(needle, repl, name):
    src = GATE_PY.read_text()
    assert src.count(needle) == 1, f"mutant {name}: needle not found once"
    m = types.ModuleType(name)
    m.__file__ = str(GATE_PY)
    sys.modules[name] = m
    exec(compile(src.replace(needle, repl), str(GATE_PY), "exec"), m.__dict__)
    return m


def _set_block(raw, v):
    raw["wf"]["retrain_block_length"] = int(v)                          # [s306a] case R's setting


CONFIG_MUTANTS = [
    ("M1_cadence_null", lambda r: r.update(retrain_cadence_draws=None)),
    ("M2_cadence_600", lambda r: r.update(retrain_cadence_draws=600)),
    ("M3_block_length_600", lambda r: _set_block(r, "600")),
    ("M4_block_length_307", lambda r: _set_block(r, "307")),
    ("M5_tolerance_7", lambda r: r.update(retrain_block_tolerance_draws=7)),
    ("M6_provenance_dropped", lambda r: r.update(description=r["description"].replace(RULING, ""))),
    # [s306a] case S moved off 600
    ("M7_case_S_block_length_300", lambda r: r["wf"].update(base_args=["--block-length", "300"])),
]


@pytest.mark.parametrize("name,mut", CONFIG_MUTANTS, ids=[m[0] for m in CONFIG_MUTANTS])
def test_config_mutant_killed(name, mut, sb):
    """Each change to the shipped config fails at least one of the three checks."""
    raw = copy.deepcopy(_committed())
    mut(raw)
    killed = []
    for nm, fn in (("shipped", lambda: check_shipped(raw)),
                   ("declares", lambda: check_declares(raw, sb)),
                   ("edge", lambda: check_tolerance_edge(raw))):
        try:
            fn()
        except (AssertionError, G.GateError, pytest.fail.Exception):
            killed.append(nm)
    assert killed, f"{name} survived every check"


GATE_MUTANTS = [
    ("G1_tolerance_off_by_one", "    if stray > tol:\n", "    if stray > tol + 1:\n"),
    ("G2_cadence_pair_unchecked", "    if blen != cad:\n", "    if False:\n"),
]


@pytest.mark.parametrize("name,needle,repl", GATE_MUTANTS, ids=[m[0] for m in GATE_MUTANTS])
def test_gate_mutant_killed(name, needle, repl):
    """The gate checks the new tests lean on: the 300 + 7 refusal and the cadence/block-length pair."""
    m = _mutant_gate(needle, repl, f"wfg_s302a_{name}")
    raw = copy.deepcopy(_committed())
    survived = True
    try:
        if name.startswith("G1"):
            check_tolerance_edge(raw, gate=m)
        else:
            _set_block(raw, "600")
            with pytest.raises(m.GateError) as e:
                m._retrain_declared(_flat(raw), {"block_lengths": [600]}, _wu(600))
            assert getattr(e.value, "reason", None) == "CADENCE_MISMATCH", e.value
    except (AssertionError, pytest.fail.Exception):
        survived = False
    finally:
        sys.modules.pop(f"wfg_s302a_{name}", None)
    assert not survived, f"{name} survived"
