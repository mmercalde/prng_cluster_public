"""[s306a] Gate-test fix round after re-attack s304a (C1, C4) and the owner's block-length ruling.

Owner 2026-12-12 01:11 verbatim: "Gate: raise signflip_crosscheck_max_blocks to 17. Case S stays at
block length 600; case R uses 300. C4 goes in the same fix round, then re-attack."

  C1  configs/walk_forward_gate.json signflip_crosscheck_max_blocks 17: the exact cross-check (owner
      ruling 1, 2026-12-05) runs on a 17-block try and is still not run above 17, as before.
  S/R case S reads wf.base_args (--block-length 600, as on main c832b4f); case R reads its own
      committed setting wf.retrain_block_length (300) through G.case_cfg.
  C4  the crash re-check (_reverify_sealed_pass -> _recheck_retrain) re-runs every case R check.

Run: python -m pytest tests/test_gate_fix_s306a.py --basetemp <worktree>/data/...  (CPU, synthetic only)
No real draw is read. Sandboxes are the u2 harness's (synthetic dates, two sessions a day).
The full-try checks (blind doubles) are in tests/test_gate_fix_s306a_run.py.
"""
import copy
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, S = harness.load_gate()
CFG_PATH = REPO / "configs" / "walk_forward_gate.json"
GATE_PY = REPO / "agents" / "walk_forward_gate.py"
RULING_17 = "signflip_crosscheck_max_blocks 17: owner 2026-12-12 01:11: 17"
RULING_SR = "owner 2026-12-12 01:11: \"Case S stays at block length 600; case R uses 300.\""
R_CH = {"schema": "tfm.gate.challenger.v1", "case": "R", "slice": "A", "changes": {}}


def _committed():
    return json.loads(CFG_PATH.read_text())


def _loaded():
    return G.load_gate_config(CFG_PATH)


def _ba_block_length(cfg):
    a = list(cfg["wf"]["base_args"])
    assert a.count("--block-length") == 1, a
    return int(a[a.index("--block-length") + 1])


@pytest.fixture
def sb(request, monkeypatch):
    s = harness.Sandbox(request.node.name)
    harness.stand_in_committed(monkeypatch, s.cfg_path)        # [s104a owner F5]
    yield s
    if not os.environ.get("WF_GATE_U2_KEEP"):
        s.cleanup()


def ctx(sb, gate=G):
    cfg = gate.load_gate_config(sb.cfg_path)
    io = gate._io()
    return cfg, io, io.gate_paths(cfg, REPO)


def _keys(raw):
    """(date, session) keys, two per date, a date change forced at every slice edge (as s304a)."""
    edges = set()
    for s in raw["slices"].values():
        edges.update((int(s["start"]), int(s["end"])))
    n = max(edges) + 10
    keys, d, run = [], 0, 0
    for i in range(n):
        if i and (run == 2 or i in edges):
            d, run = d + 1, 0
        keys.append((f"D{d:06d}", "evening" if run == 0 else "midday"))
        run += 1
    return keys


# ------------------------------------------------------------------------------ checks -------
def check_shipped(raw):
    assert raw["signflip_crosscheck_max_blocks"] == 17, raw["signflip_crosscheck_max_blocks"]
    assert RULING_17 in raw["description"]
    assert raw["wf"]["base_args"] == ["--block-length", "600"], raw["wf"]["base_args"]   # main c832b4f
    assert raw["wf"]["retrain_block_length"] == 300, raw["wf"]
    assert RULING_SR in raw["description"]
    assert raw["retrain_cadence_draws"] == 300 and raw["retrain_block_tolerance_draws"] == 6
    assert raw["apply"] == "off"


def check_case_view(gate=G):
    """case_cfg: S and G read base_args as committed; R reads --block-length from its own setting,
    with every other --blocks / --block-length taken out; the given dict is not changed."""
    cfg = gate.load_gate_config(CFG_PATH)
    before = json.dumps(cfg["wf"], sort_keys=True)
    assert gate.case_cfg(cfg, "S") is cfg and gate.case_cfg(cfg, "G") is cfg
    r = gate.case_cfg(cfg, "R")
    assert r["wf"]["base_args"] == ["--block-length", "300"], r["wf"]["base_args"]
    assert gate._wf_arg(r, "--block-length") == "300" and gate._wf_arg(cfg, "--block-length") == "600"
    assert json.dumps(cfg["wf"], sort_keys=True) == before
    for base in (["--blocks", "8", "--dataset", "x.json"], ["--dataset", "x.json", "--block-length=600"],
                 ["--block-length", "600", "--dataset", "x.json"]):
        c = copy.deepcopy(cfg)
        c["wf"]["base_args"] = base
        assert gate.case_cfg(c, "R")["wf"]["base_args"] == ["--dataset", "x.json", "--block-length", "300"], base


def check_declares_both(sb, gate=G):
    """One sandbox (base_args --block-length 600, slice A [1200, 2400)) with case R's own setting
    300 and cadence 300: case R declares four blocks of 300, records the setting; the planned case S
    geometry of the same config is two blocks of 600."""
    sb.pin_retrain_block_length(300)
    sb.write_cfg(retrain_cadence_draws=300, retrain_block_tolerance_draws=6)
    cfg, io, paths = ctx(sb, gate)
    assert _ba_block_length(cfg) == 600
    d = gate.declare_try(paths, cfg, R_CH)
    assert [r["type"] for r in io.journal_read(paths)] == ["TRY_DECLARED"]
    assert d["geometry"]["block_lengths"] == [300, 300, 300, 300], d["geometry"]
    assert d["geometry"]["rule"] == "--block-length 300"
    r = d["retrain"]
    assert r["cadence_draws"] == 300 and r["block_length"] == 300 and r["max_stray_draws"] == 0, r
    assert r["block_length_setting"]["key"] == "wf.retrain_block_length" and r["block_length_setting"]["value"] == 300
    disk = json.loads((Path(paths.tries) / "A" / "1" / "declaration.json").read_bytes())
    assert disk["retrain"]["block_length_setting"] == r["block_length_setting"]
    keys = gate.dataset_keys(sb.dataset)
    geo_s = gate.planned_geometry(gate.case_cfg(cfg, "S"), [1200, 2400], keys)
    assert geo_s["block_lengths"] == [600, 600], geo_s
    argv_r = gate._wf_argv(gate.case_cfg(cfg, "R"), Path("/a"), Path("/o"), Path("/d"), span=[1200, 2400], case="R")
    argv_s = gate._wf_argv(gate.case_cfg(cfg, "S"), Path("/a"), Path("/o"), Path("/d"), span=[1200, 2400], case="S")
    assert argv_r.count("--block-length") == 1 and argv_r[argv_r.index("--block-length") + 1] == "300"
    assert argv_r[argv_r.index("--retrain-arms") + 1] == "fresh_vs_stale"
    assert argv_s.count("--block-length") == 1 and argv_s[argv_s.index("--block-length") + 1] == "600"
    assert "--retrain-arms" not in argv_s
    assert argv_s == gate._wf_argv(cfg, Path("/a"), Path("/o"), Path("/d"), span=[1200, 2400])   # as main
    return d


def check_loader(sb, gate=G):
    """The loader requires wf.retrain_block_length, a positive integer."""
    for bad in ("MISSING", 0, -300, "300", True, 300.0, None):
        raw = copy.deepcopy(sb.cfg_raw)
        if bad == "MISSING":
            del raw["wf"]["retrain_block_length"]
        else:
            raw["wf"]["retrain_block_length"] = bad
        p = sb.root / "bad_rbl.json"
        p.write_text(json.dumps(raw))
        with pytest.raises(gate.ConfigBadValue) as e:
            gate.load_gate_config(p)
        assert "wf" in str(e.value), (bad, e.value)


def _hits(block_lengths, seed=1):
    rng = np.random.default_rng(seed)
    n = int(sum(block_lengths))
    bid = np.repeat(np.arange(len(block_lengths)), block_lengths)
    return rng.integers(0, 2, n), rng.integers(0, 2, n), bid


def check_crosscheck(raw, gate=G):
    """At the committed settings both slices cut 17 case R blocks (300) and 8 case S blocks (600);
    the exact cross-check runs on 17 blocks (2^17 flips, agrees with the gate's p-values) and is not
    run on 18 (run false, with the reason), as above any limit before."""
    cfg = copy.deepcopy(raw)
    keys = _keys(cfg)
    mx = cfg["signflip_crosscheck_max_blocks"]
    for name, s in cfg["slices"].items():
        span = [int(s["start"]), int(s["end"])]
        geo_r = gate.planned_geometry(gate.case_cfg(cfg, "R"), span, keys)
        geo_s = gate.planned_geometry(gate.case_cfg(cfg, "S"), span, keys)
        assert len(geo_r["block_lengths"]) == 17 and len(geo_s["block_lengths"]) == 8, (name, geo_r, geo_s)
        assert len(geo_r["block_lengths"]) <= mx, (name, mx)
        bl = geo_r["block_lengths"]
        h_c, h_i, bid = _hits(bl)
        v = S.decide(h_c, h_i, bid, k=cfg["primary_k"], pass_test="block_signflip",
                     node_alpha=cfg["node_alpha"], n_min=cfg["n_min"], draw_space=cfg["draw_space"],
                     lam_rule=cfg["supermartingale_lambda"], max_blocks=cfg["block_signflip_max_blocks"])
        decl = {"pass_test": "block_signflip", "draw_space": cfg["draw_space"]}
        x = gate._signflip_crosscheck(cfg, decl, v, h_c, h_i, bid, cfg["primary_k"])
        assert x["run"] is True and x["n_blocks"] == 17 and x["flips"] == 2 ** 17, x
    h_c, h_i, bid = _hits([296] * 18)
    v = S.decide(h_c, h_i, bid, k=cfg["primary_k"], pass_test="block_signflip", node_alpha=cfg["node_alpha"],
                 n_min=cfg["n_min"], draw_space=cfg["draw_space"], lam_rule=cfg["supermartingale_lambda"],
                 max_blocks=cfg["block_signflip_max_blocks"])
    x = gate._signflip_crosscheck(cfg, {"pass_test": "block_signflip", "draw_space": cfg["draw_space"]},
                                  v, h_c, h_i, bid, cfg["primary_k"])
    assert x["run"] is False and "18 blocks > signflip_crosscheck_max_blocks 17" in x["reason"], x


# ---- C4 unit fixture: a consistent case R declaration, ARMS_RESULT and sealed retrain_arms -------
def _c4_fixture(gate, cfg, lengths=(300, 300, 300), stray_decl=None):
    b0 = 1200
    wu = {"start_index": b0 - 300, "end_index": b0, "rows": 300}
    cuts = [b0]
    for x in lengths:
        cuts.append(cuts[-1] + x)
    geo = {"block_lengths": list(lengths)}
    if stray_decl is None:
        rd = gate._retrain_declared_for(cfg, geo, wu)
    else:                     # a declaration that the committed config would refuse (doctored)
        rd = gate._retrain_declared_for(dict(cfg, retrain_block_tolerance_draws=1000), geo, wu)
    decl = {"case": "R", "retrain": rd}
    origins, prev = [], "warmup"
    for j in range(len(lengths)):
        origins.append({"origin": j, "b_i": cuts[j], "b_next": cuts[j + 1],
                        "arms": [{"arm_id": "incumbent", "model_origin": prev},
                                 {"arm_id": "challenger", "model_origin": j}]})
        prev = j
    ar = {"retrain_arms": {"requested": "fresh_vs_stale", "effective": "fresh_vs_stale", "lag_origins": 1,
                           "warmup": {"start_index": wu["start_index"], "end_index": wu["end_index"]}},
          "origins": copy.deepcopy(origins)}
    ra = gate._retrain_record(decl, origins, ar)
    prior = {"retrain_arms": json.loads(json.dumps(ra))}
    return decl, origins, ar, prior


def check_recheck(gate=G):
    """_recheck_retrain (the crash re-check's case R part): holds on a consistent sealed try; refuses
    a declaration whose cut blocks stray beyond the committed tolerance, a sealed retrain_arms that
    differs from the recomputed one, an older-model arm that voted with the wrong origin, and a case R
    declaration with no retrain record."""
    cfg = gate.load_gate_config(CFG_PATH)
    decl, origins, ar, prior = _c4_fixture(gate, cfg)
    assert gate._recheck_retrain(cfg, decl, origins, ar, prior) is None
    assert prior["retrain_arms"]["block_length"] == 300
    assert prior["retrain_arms"]["block_length_setting"]["key"] == "wf.retrain_block_length"
    # (a) the declaration's blocks stray 20 from cadence 300 (tolerance 6): refused
    d2, o2, a2, p2 = _c4_fixture(gate, cfg, lengths=(300, 320, 300), stray_decl=True)
    why = gate._recheck_retrain(cfg, d2, o2, a2, p2)
    assert why and "BLOCK_LENGTH_STRAYS" in why or "differs" in (why or ""), why
    # (b) the sealed record doctored (max_stray_draws), the files consistent otherwise
    p3 = copy.deepcopy(prior)
    p3["retrain_arms"]["block_length_setting"]["value"] = 299
    assert "sealed retrain_arms differ" in (gate._recheck_retrain(cfg, decl, origins, ar, p3) or "")
    # (c) the incumbent of origin 1 voted with the warm-up's model (lag 2)
    o4 = copy.deepcopy(origins)
    o4[1]["arms"][0]["model_origin"] = "warmup"
    a4 = dict(ar, origins=copy.deepcopy(o4))
    assert gate._recheck_retrain(cfg, decl, o4, a4, prior)
    # (d) case R with no retrain record
    assert "no retrain block" in gate._recheck_retrain(cfg, {"case": "R", "retrain": None}, origins, ar, prior)


# ------------------------------------------------------------------------------ tests --------
def test_shipped_values_and_rulings():
    check_shipped(_committed())
    cfg = _loaded()
    assert cfg["signflip_crosscheck_max_blocks"] == 17 and cfg["wf"]["retrain_block_length"] == 300


def test_case_S_base_args_equal_main():
    """Case S's geometry setting is byte-for-byte main c832b4f's (["--block-length", "600"])."""
    assert _committed()["wf"]["base_args"] == ["--block-length", "600"]


def test_loader_requires_retrain_block_length(sb):
    check_loader(sb)


def test_case_cfg_view():
    check_case_view()


def test_case_cfg_refuses_without_setting_or_with_doubled_flag():
    cfg = _loaded()
    c = copy.deepcopy(cfg)
    del c["wf"]["retrain_block_length"]
    with pytest.raises(G.GateError) as e:
        G.case_cfg(c, "R")
    assert getattr(e.value, "reason", None) == "CADENCE_MISMATCH"
    assert G.case_cfg(c, "S") is c                              # case S never reads it
    c2 = copy.deepcopy(cfg)
    c2["wf"]["base_args"] = ["--block-length", "600", "--block-length", "300"]
    with pytest.raises(G.GateError) as e:
        G.case_cfg(c2, "R")
    assert getattr(e.value, "reason", None) == "CADENCE_MISMATCH"


def test_C1_crosscheck_runs_on_17_blocks_and_not_above():
    check_crosscheck(_committed())


def test_case_R_300_and_case_S_600_in_one_config(sb):
    check_declares_both(sb)


def test_case_S_declares_600_blocks(sb):
    """A case S try in the sandbox (base_args --block-length 600) declares two blocks of 600 and no
    retrain record, whatever case R's setting is."""
    sb.pin_retrain_block_length(300)
    sb.write_cfg(retrain_cadence_draws=300)
    cfg, io, paths = ctx(sb)
    d = G.declare_try(paths, cfg, sb.challenger({"step2_apply": "on", "step2_config": sb.step2_files()}))
    assert d["geometry"]["block_lengths"] == [600, 600] and d["retrain"] is None, d["geometry"]
    assert d["geometry"]["rule"] == "--block-length 600"


def test_case_R_cadence_must_equal_its_own_block_length(sb):
    sb.pin_retrain_block_length(600)
    sb.write_cfg(retrain_cadence_draws=300)
    cfg, io, paths = ctx(sb)
    with pytest.raises(G.GateError) as e:
        G.declare_try(paths, cfg, R_CH)
    assert getattr(e.value, "reason", None) == "CADENCE_MISMATCH"
    assert io.journal_read(paths) == []


def test_C4_recheck_retrain_unit():
    check_recheck()


# ------------------------------------------------------------------------------ mutants ------
def _mutant_gate(needle, repl, name):
    src = GATE_PY.read_text()
    assert src.count(needle) == 1, f"mutant {name}: needle not found once"
    m = types.ModuleType(name)
    m.__file__ = str(GATE_PY)
    sys.modules[name] = m
    exec(compile(src.replace(needle, repl), str(GATE_PY), "exec"), m.__dict__)
    return m


GATE_MUTANTS = [
    ("K1_case_R_reads_base_args", '    if case != "R":\n        return cfg\n    wf = cfg["wf"]\n',
     '    if True:\n        return cfg\n    wf = cfg["wf"]\n', "view"),
    ("K2_view_keeps_old_block_length", '        if n in ("--blocks", "--block-length"):\n',
     '        if False:\n', "view"),
    ("K3_loader_check_dropped", '    if not _is_int(wf["retrain_block_length"]) or wf["retrain_block_length"] < 1:\n',
     '    if False:\n', "loader"),
    ("K4_declare_geometry_from_case_S", "    geometry = planned_geometry(ccfg, span, keys)\n",
     "    geometry = planned_geometry(cfg, span, keys)\n", "declare"),
    # (not listed: the declare-time _audit_argv built from case S's argv is an equivalent mutant: the
    # audit scans for forbidden tokens, and the view changes only the --block-length number)
    ("K7_recheck_skips_declared_rederivation",
     '            again = _retrain_declared_for(cfg, {"block_lengths": rd.get("block_lengths_tested")},\n'
     '                                          rd.get("warmup_block"))\n',
     '            again = rd\n', "recheck"),
    ("K8_recheck_skips_sealed_compare",
     '    if canon(json.loads(canon(ra))) != canon(prior.get("retrain_arms")):\n', '    if False:\n', "recheck"),
    ("K9_recheck_skips_arm_checks", "        ra = _retrain_record(decl, origins, arms_result)\n    except GateError",
     "        ra = prior.get('retrain_arms')\n    except GateError", "recheck"),
]


@pytest.mark.parametrize("name,needle,repl,check", GATE_MUTANTS, ids=[m[0] for m in GATE_MUTANTS])
def test_gate_mutant_killed(name, needle, repl, check, sb):
    m = _mutant_gate(needle, repl, f"wfg_s306a_{name}")
    survived = True
    try:
        if check == "view":
            check_case_view(m)
        elif check == "loader":
            check_loader(sb, m)
        elif check == "declare":
            check_declares_both(sb, m)
        else:
            check_recheck(m)
    except (AssertionError, pytest.fail.Exception, G.GateError, m.GateError, KeyError, TypeError):
        survived = False
    finally:
        sys.modules.pop(f"wfg_s306a_{name}", None)
    assert not survived, f"{name} survived"


CONFIG_MUTANTS = [
    ("C1_max_blocks_16", lambda r: r.update(signflip_crosscheck_max_blocks=16)),
    ("C1_ruling_text_dropped", lambda r: r.update(description=r["description"].replace(RULING_17, ""))),
    ("S_base_args_300", lambda r: r["wf"].update(base_args=["--block-length", "300"])),
    ("R_block_length_600", lambda r: r["wf"].update(retrain_block_length=600)),
    ("R_block_length_301", lambda r: r["wf"].update(retrain_block_length=301)),
]


@pytest.mark.parametrize("name,mut", CONFIG_MUTANTS, ids=[m[0] for m in CONFIG_MUTANTS])
def test_config_mutant_killed(name, mut):
    raw = copy.deepcopy(_committed())
    mut(raw)
    killed = []
    for nm, fn in (("shipped", lambda: check_shipped(raw)), ("crosscheck", lambda: check_crosscheck(raw))):
        try:
            fn()
        except (AssertionError, G.GateError):
            killed.append(nm)
    assert killed, f"{name} survived"
    if name == "C1_max_blocks_16":
        assert "crosscheck" in killed            # the 17-block cross-check itself catches it
