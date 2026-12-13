"""[s307a] Re-attack of the gate-test package after fix round s306a (package sha256 123f0df0...).

Tests named test_L* are breaks: each FAILS on the package as built. Tests named test_ctrl_* are
controls and PASS. Synthetic keys only (two sessions a day, a date change forced at every slice
edge); no draw is read. Nothing here measures hit rate.
Run: python -m pytest tests/attack_s307a/test_attack_s307a.py --basetemp <worktree>/data/...
"""
import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "tests" / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, S = harness.load_gate()
CFG_PATH = REPO / "configs" / "walk_forward_gate.json"


def _loaded():
    return G.load_gate_config(CFG_PATH)


def _keys(cfg):
    edges = set()
    for s in cfg["slices"].values():
        edges.update((int(s["start"]), int(s["end"])))
    n = max(edges) + 10
    keys, d, run = [], 0, 0
    for i in range(n):
        if i and (run == 2 or i in edges):
            d, run = d + 1, 0
        keys.append((f"D{d:06d}", "evening" if run == 0 else "midday"))
        run += 1
    return keys


def _with_case_R(cfg, L):
    c = copy.deepcopy(cfg)
    c["retrain_cadence_draws"] = L
    c["wf"]["retrain_block_length"] = L
    return c


def _declare_case_R(cfg, name, keys):
    """The three steps declare_try makes for case R (agents/walk_forward_gate.py:849-853)."""
    s = cfg["slices"][name]
    span = [int(s["start"]), int(s["end"])]
    geo = G.planned_geometry(G.case_cfg(cfg, "R"), span, keys)
    G._refuse_impossible_pass(cfg, geo)
    return geo, G._retrain_declared_for(cfg, geo, G.planned_warmup(geo, keys))


def _hits(block_lengths, seed=1):
    rng = np.random.default_rng(seed)
    n = int(sum(block_lengths))
    return rng.integers(0, 2, n), rng.integers(0, 2, n), np.repeat(np.arange(len(block_lengths)), block_lengths)


def _crosscheck(cfg, bl):
    h_c, h_i, bid = _hits(bl)
    v = S.decide(h_c, h_i, bid, k=cfg["primary_k"], pass_test="block_signflip", node_alpha=cfg["node_alpha"],
                 n_min=cfg["n_min"], draw_space=cfg["draw_space"], lam_rule=cfg["supermartingale_lambda"],
                 max_blocks=cfg["block_signflip_max_blocks"])
    return G._signflip_crosscheck(cfg, {"pass_test": "block_signflip", "draw_space": cfg["draw_space"]},
                                  v, h_c, h_i, bid, cfg["primary_k"])


# ------------------------------------------------------------- L1 (LOW): 18 blocks ---------
def test_L1_case_R_geometry_above_the_crosscheck_limit_is_refused_at_declaration():
    """Owner ruling 1 (2026-12-05) asks for an exact cross-check; 01:11 raised the limit to 17 so
    that case R's 17 blocks are cross-checked. Nothing at declaration ties case R's block count to
    signflip_crosscheck_max_blocks: a case R block length of 280 (cadence 280, tolerance 6 holds:
    blocks of about 279) cuts 18 blocks on slice A, the try is declared, and at aggregate the
    cross-check records run: false and the try goes on (agents/walk_forward_gate_stats.py:333-338)."""
    cfg = _with_case_R(_loaded(), 280)
    geo, r = _declare_case_R(cfg, "A", _keys(cfg))
    assert len(geo["block_lengths"]) == 18 and r["max_stray_draws"] <= 6, (geo["block_lengths"], r)
    assert _crosscheck(cfg, geo["block_lengths"])["run"] is False
    pytest.fail("a case R try of 18 blocks is declared; its block_signflip p-values will have no exact "
                "cross-check (run: false), and nothing refuses it before a slice try is spent")


def test_ctrl_L1_committed_case_R_is_cross_checked_on_both_slices():
    """s304a C1 re-stated through case R's view (s304a's own C1 now reads case S's 600 and passes
    without testing case R): both slices cut 17 case R blocks and the exact check runs on them."""
    cfg = _loaded()
    keys = _keys(cfg)
    for name in ("A", "B"):
        geo, _ = _declare_case_R(cfg, name, keys)
        assert len(geo["block_lengths"]) == 17
        x = _crosscheck(cfg, geo["block_lengths"])
        assert x["run"] is True and x["flips"] == 2 ** 17, x


# ----------------------------------------------- L2 (LOW): --calibrate default geometry ------
def _script():
    spec = importlib.util.spec_from_file_location("wfg_cli_s307a", REPO / "scripts" / "walk_forward_gate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _cfg_with_dataset(tmp_path):
    cfg = _loaded()
    keys = _keys(cfg)
    ds = tmp_path / "synthetic_keys.json"
    ds.write_text(json.dumps([{"date": d, "session": s} for d, s in keys]))
    cfg["wf"]["base_args"] = list(cfg["wf"]["base_args"]) + ["--dataset", str(ds)]
    return cfg, keys


def test_L2_calibrate_default_geometry_is_not_only_case_S(tmp_path):
    """scripts/walk_forward_gate.py:115-133 `--calibrate` without `--blocks` calibrates "the
    geometry a try on the active slice declares" from wf.base_args, i.e. case S's 8 x ~628. Since
    s306a a case R try declares 17 x ~296 (wf.retrain_block_length), so the default command can no
    longer make the record a case R PASS needs (promotion_requires_calibration true); it silently
    makes case S's. Expected: refuse without --blocks (two geometries), or name the case."""
    cli = _script()
    cfg, keys = _cfg_with_dataset(tmp_path)
    got = cli._calibration_blocks(argparse.Namespace(blocks=None), cfg)
    s = cfg["slices"]["A"]
    want_r = G.planned_geometry(G.case_cfg(cfg, "R"), [s["start"], s["end"]], keys)["block_lengths"]
    assert got == want_r, f"default --calibrate geometry has {len(got)} blocks; case R declares {len(want_r)}"


def test_ctrl_L2_calibrate_with_explicit_blocks_takes_case_R(tmp_path):
    cli = _script()
    cfg, keys = _cfg_with_dataset(tmp_path)
    s = cfg["slices"]["A"]
    want_r = G.planned_geometry(G.case_cfg(cfg, "R"), [s["start"], s["end"]], keys)["block_lengths"]
    got = cli._calibration_blocks(argparse.Namespace(blocks=",".join(map(str, want_r))), cfg)
    assert got == want_r


# ------------------------------------------------------------- held: controls ---------------
@pytest.mark.parametrize("L,want", [(300, None), (306, None), (307, "BLOCK_LENGTH_STRAYS"),
                                    (293, "BLOCK_LENGTH_STRAYS")])
def test_ctrl_tolerance_through_case_R_view(L, want):
    """s304a's tolerance control re-stated through case R's own setting (_retrain_declared_for).
    s306a's claim checked: s304a's control hands _retrain_declared the committed wf whose base_args
    are case S's 600 (s304a test :127-134), so [300] and [600] get the same input and expect opposite
    results; it cannot pass under the 01:11 ruling. The same checks hold here."""
    cfg = _loaded()
    geo = {"block_lengths": [300, 300, L]}
    wu = {"start_index": 900, "end_index": 1200, "rows": 300}
    if want is None:
        assert G._retrain_declared_for(cfg, geo, wu)["max_stray_draws"] == abs(L - 300)
    else:
        with pytest.raises(G.GateError) as e:
            G._retrain_declared_for(cfg, geo, wu)
        assert want in str(e.value)


def test_ctrl_case_R_cadence_must_equal_its_setting():
    cfg = _loaded()
    cfg["wf"]["retrain_block_length"] = 600                 # cadence stays 300
    with pytest.raises(G.GateError) as e:
        G._retrain_declared_for(cfg, {"block_lengths": [600, 600]},
                                {"start_index": 600, "end_index": 1200, "rows": 600})
    assert "CADENCE_MISMATCH" in str(e.value)


@pytest.mark.parametrize("base", [
    ["--block-length", "600"], ["--block-length=600"], ["--blocks", "8"], ["--blocks=8"],
    ["--blocks", "0", "--block-length", "600"], ["--block-length", "300"]])
def test_ctrl_case_R_child_argv_names_only_its_own_block_length(base):
    """Attack 2: whatever base_args say (flag, = form, --blocks, --blocks 0), case R's child argv
    names --block-length exactly once, with wf.retrain_block_length, and no --blocks."""
    cfg = _loaded()
    cfg["wf"]["base_args"] = base
    cfg["wf"]["retrain_block_length"] = 300
    argv = G._wf_argv(G.case_cfg(cfg, "R"), Path("/x/a.json"), Path("/x/o"), Path("/x/d.json"),
                      span=[4402, 9428], case="R")
    names = [G._opt_name(t) for t in argv]
    assert names.count("--block-length") == 1 and argv[argv.index("--block-length") + 1] == "300", argv
    assert "--blocks" not in names, argv
    assert argv[argv.index("--retrain-arms") + 1] == "fresh_vs_stale"


@pytest.mark.parametrize("base", [["--block-len", "600"], ["--block-length", "600", "--block-length", "300"],
                                  ["--blocks", "8", "--blocks", "9"]])
def test_ctrl_case_R_refuses_ambiguous_base_args(base):
    cfg = _loaded()
    cfg["wf"]["base_args"] = base
    with pytest.raises(G.GateError) as e:
        G.case_cfg(cfg, "R")
    assert "CADENCE_MISMATCH" in str(e.value)


@pytest.mark.parametrize("bad", [None, 0, -300, "300", True, 300.0])
def test_ctrl_case_cfg_never_falls_back_to_case_S(bad):
    cfg = _loaded()
    cfg["wf"]["retrain_block_length"] = bad
    with pytest.raises(G.GateError) as e:
        G.case_cfg(cfg, "R")
    assert "CADENCE_MISMATCH" in str(e.value)


def test_ctrl_case_S_view_is_the_config_itself():
    cfg = _loaded()
    assert G.case_cfg(cfg, "S") is cfg and G.case_cfg(cfg, "G") is cfg
    assert cfg["wf"]["base_args"] == ["--block-length", "600"]
    argv = G._wf_argv(cfg, Path("/x/a.json"), Path("/x/o"), Path("/x/d.json"), span=[4402, 9428], case="S")
    assert "--retrain-arms" not in argv and argv[argv.index("--block-length") + 1] == "600"


def test_ctrl_recheck_refuses_after_a_tolerance_change():
    """C4 held, fail closed: a sealed case R declaration re-derived under a config whose tolerance
    changed after the crash does not re-verify (the try ends ERROR, not PASS)."""
    cfg = _loaded()
    geo = {"block_lengths": [300, 296, 300]}
    wu = {"start_index": 900, "end_index": 1200, "rows": 300}
    rd = G._retrain_declared_for(cfg, geo, wu)
    decl = {"case": "R", "retrain": rd}
    cfg2 = copy.deepcopy(cfg)
    cfg2["retrain_block_tolerance_draws"] = 10
    why = G._recheck_retrain(cfg2, decl, [], {"retrain_arms": None, "origins": []}, {})
    assert why and "differs from the committed config" in why, why
