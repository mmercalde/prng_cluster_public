"""[s296a] Gate-test fix round after attack s294a: F1 to F6, with mutants for F1 and F2.

Run: python -m pytest tests/test_gate_fix_s296a.py --basetemp <worktree>/data/...  (CPU, synthetic only)
Sandboxes come from tests/fixtures/wf_gate/u2/harness.py (under <repo>/data/, never /tmp).
No real draw is read. Each non-mutant test fails on the s284a package.
"""
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, _S = harness.load_gate()
REPO = harness.REPO
R_CH = {"schema": "tfm.gate.challenger.v1", "case": "R", "slice": "A", "changes": {}}


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


WF = _load(REPO / "scripts" / "diagnostics" / "e2e_walk_forward.py", "wf_s296a")
POOLS = _load(REPO / "scripts" / "diagnostics" / "wf_arm_pools.py", "wf_arm_pools_s296a")
WF_REQUIRED = ["--dataset", "d.json", "--dataset-sha256", "0" * 64, "--npz", "n.npz",
               "--generation-digest", "0" * 64, "--sieve-window-end-index", "10",
               "--vote-harness-sha256", "0" * 64, "--vote-config-sha256", "0" * 64,
               "--grader-sha256", "0" * 64, "--out-dir", "o"]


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


def reason(fn, mod=G):
    with pytest.raises(mod.GateError) as e:
        fn()
    return getattr(e.value, "reason", None) or e.value.code


def _wu(rows, end=1000):
    """[s301a B1] a planned warm-up block of `rows` draws ending at `end` (the first origin)."""
    return {"start_index": end - rows, "end_index": end, "rows": rows}


def _cfg(base_args, cadence, tol=5):
    return {"retrain_cadence_draws": cadence, "retrain_block_tolerance_draws": tol,
            "wf": {"base_args": list(base_args)}}


# ------------------------------------------------------------------------------ F1 ----------
def test_F1_tolerance_refuses_strays_and_records_lengths():
    c = _cfg(["--block-length", "300"], 300)
    r = G._retrain_declared(c, {"block_lengths": [295, 296, 305]}, _wu(300))
    assert r["block_lengths_tested"] == [295, 296, 305] and r["tolerance_draws"] == 5 and r["max_stray_draws"] == 5
    # slice A on the real keys (measured s296a): cadence 300 cuts 294/296, 600 cuts 628/630
    assert reason(lambda: G._retrain_declared(c, {"block_lengths": [294, 296]}, _wu(300))) == "BLOCK_LENGTH_STRAYS"
    c6 = _cfg(["--block-length", "600"], 600)
    assert reason(lambda: G._retrain_declared(c6, {"block_lengths": [628, 630]}, _wu(600))) == "BLOCK_LENGTH_STRAYS"
    assert reason(lambda: G._retrain_declared(c)) == "CADENCE_UNCHECKED"          # lengths unknown
    assert G._retrain_declared(_cfg(["--block-length", "300"], 300, tol=6),
                               {"block_lengths": [294, 296]}, _wu(300))["max_stray_draws"] == 6


def test_F1_tolerance_is_required_with_no_default(sb):
    raw = json.loads(sb.cfg_path.read_text())
    for bad in ("absent", True, -1, None, 2.5, "5"):
        r2 = copy.deepcopy(raw)
        if bad == "absent":
            r2.pop("retrain_block_tolerance_draws")
        else:
            r2["retrain_block_tolerance_draws"] = bad
        sb.cfg_path.write_text(json.dumps(r2))
        with pytest.raises(G.ConfigBadValue) as e:
            G.load_gate_config(sb.cfg_path)
        assert "retrain_block_tolerance_draws" in str(e.value)
    shipped = json.loads((REPO / "configs" / "walk_forward_gate.json").read_text())
    # [s301a] owner 2026-12-11 20:52 verbatim: "Tolerance: 6 draws, with cadence 300." (replaces 20:29's 5)
    assert shipped["retrain_block_tolerance_draws"] == 6 and shipped["apply"] == "off"
    assert "owner 2026-12-11 20:52: 6 draws, with cadence 300" in shipped["description"]
    assert "proposed starting value, awaiting owner" not in shipped["description"]


def test_F1_declare_refuses_before_any_line_and_records_lengths(sb):
    # the sandbox cuts 600-draw blocks; a cadence of 590 then cuts the same blocks, 10 draws away
    sb.cfg_raw["wf"]["base_args"] = [("590" if x == "600" else x) for x in sb.cfg_raw["wf"]["base_args"]]
    sb.write_cfg(retrain_cadence_draws=590, retrain_block_tolerance_draws=5)
    cfg, io, paths = ctx(sb)
    geo = G.planned_geometry(cfg, [cfg["slices"]["A"]["start"], cfg["slices"]["A"]["end"]],
                             G.dataset_keys(sb.dataset))
    assert max(abs(x - 590) for x in geo["block_lengths"]) > 5, geo["block_lengths"]
    assert reason(lambda: G.declare_try(paths, cfg, R_CH)) == "BLOCK_LENGTH_STRAYS"
    assert jtypes(io, paths) == []                                             # nothing charged
    sb.write_cfg(retrain_block_tolerance_draws=1000)
    cfg, io, paths = ctx(sb)
    d = G.declare_try(paths, cfg, R_CH)
    disk = json.loads((Path(paths.tries) / "A" / "1" / "declaration.json").read_bytes())
    assert disk["retrain"]["block_lengths_tested"] == geo["block_lengths"] == d["retrain"]["block_lengths_tested"]
    assert disk["retrain"]["tolerance_draws"] == 1000


def test_F1_pass_record_names_the_lengths_tested(sb):
    decl = {"case": "R", "retrain": {"cadence_draws": 300, "block_lengths_tested": [296, 295],
                                     "tolerance_draws": 5, "max_stray_draws": 5,
                                     "warmup_block": _wu(96, end=100)}}             # [s301a B1]
    og = [{"b_i": 100, "b_next": 396}, {"b_i": 396, "b_next": 691}]
    res = {"retrain_arms": {"warmup": _wu(96, end=100)}}
    assert G._retrain_tested(decl, og, res) == {"cadence_draws": 300, "block_lengths_tested": [296, 295],
                                                "warmup_block_length": 96,
                                                "tolerance_draws": 5, "max_stray_draws": 5}
    with pytest.raises(G.ArmsMismatch):
        G._retrain_tested(decl, [{"b_i": 100, "b_next": 400}, {"b_i": 400, "b_next": 691}], res)
    assert G._retrain_tested({"case": "S"}, og) == {}
    # the ENTITLEMENT line (what Chapter 13's cadence is set from) carries the lengths
    cfg, io, paths = ctx(sb)
    G._apply_module().record_entitlement(paths, cfg, cadence_draws=300, trigger_policy="counter",
                                         due_rule="counter", state="standing", slice="A", try_index=1,
                                         block_lengths_tested=[296, 295])
    ent = [r for r in io.journal_read(paths) if r["type"] == "ENTITLEMENT"]
    assert ent[-1]["block_lengths_tested"] == [296, 295] and ent[-1]["cadence_draws"] == 300


# ------------------------------------------------------------------------------ F2 ----------
def test_F2_gate_refuses_doubled_or_abbreviated_before_any_line(sb):
    cfg, io, paths = ctx(sb)
    base = list(cfg["wf"]["base_args"])
    for extra, code in ((["--block-length", "300"], "WF_ARG_DOUBLED"),
                        (["--block-len", "300"], "WF_ARG_ABBREVIATED"),
                        (["--dataset-sha", "0" * 64], "WF_ARG_ABBREVIATED")):
        sb.cfg_raw["wf"]["base_args"] = base + extra
        sb.write_cfg(retrain_cadence_draws=600)
        cfg, io, paths = ctx(sb)
        for ch in (R_CH, sb.challenger()):
            assert reason(lambda: G.declare_try(paths, cfg, ch)) == code
        assert jtypes(io, paths) == []                                         # no slice try spent


def test_F2_gate_argv_names_each_setting_once(sb):
    cfg, io, paths = ctx(sb)
    c2 = copy.deepcopy(cfg)
    c2["wf"]["base_args"] = list(c2["wf"]["base_args"]) + ["--block-cut", "date", "--range-start=4402"]
    argv = G._wf_argv(c2, Path("/a.json"), Path("/o"), Path("/d.json"), span=[4402, 9428], case="R")
    names = [x.split("=", 1)[0] for x in argv if x.startswith("--")]
    assert len(names) == len(set(names)), names
    c3 = copy.deepcopy(cfg)
    c3["wf"]["base_args"] = list(c3["wf"]["base_args"]) + ["--out-dir", "x"]
    assert reason(lambda: G._wf_argv(c3, Path("/a.json"), Path("/o"), Path("/d.json"), span=[4402, 9428])) \
        == "WF_ARG_DOUBLED"


def test_F2_driver_refuses_abbreviation_and_doubles(capsys):
    for extra in (["--retrain", "fresh_vs_stale"], ["--block-length", "600", "--block-length", "300"],
                  ["--block-length", "600", "--block-len", "300"], ["--block-length=600", "--block-length", "6"]):
        assert WF.main(WF_REQUIRED + extra) == 2
        err = capsys.readouterr().err
        assert "REFUSED" in err and ("abbreviation" in err or "times" in err), err
    WF.check_argv_settings(WF_REQUIRED + ["--scorer-config", "a", "--scorer-config", "b"])   # append: allowed
    WF.check_argv_settings(WF_REQUIRED + ["--retrain-arms", "fresh_vs_stale"])


# --------------------------------------------------------------------------- F3 F4 F5 -------
def _og(*pairs):
    return [{"origin": o, "arms": [{"arm_id": "incumbent", "model_origin": inc},
                                   {"arm_id": "challenger", "model_origin": ch}]} for o, inc, ch in pairs]


def test_F3_gate_reads_model_origin_per_arm():
    R = {"case": "R"}
    rt = {"effective": "fresh_vs_stale", "lag_origins": 1}
    ok = G._check_retrain_effective(R, {"retrain_arms": rt, "origins": _og((3, "warmup", 3), (4, 3, 4))})
    assert ok["model_origins"] == [[3, "warmup", 3], [4, 3, 4]]
    for bad in (_og((3, 3, 3)), _og((3, "warmup", 3), (4, 4, 4)), _og((3, "warmup", 3), (4, "warmup", 4)),
                _og((3, "warmup", 2)), [], None):
        with pytest.raises(G.ArmsMismatch):
            G._check_retrain_effective(R, {"retrain_arms": rt, "origins": bad})
    with pytest.raises(G.ArmsMismatch):                                        # case S: own origin only
        G._check_retrain_effective({"case": "S"}, {"retrain_arms": {"effective": "off"},
                                                   "origins": _og((3, 2, 3))})


def test_F4_lag_must_be_the_integer_one():
    for lag in (True, 1.0, "1", 2, None):
        with pytest.raises(G.ArmsMismatch):
            G._check_retrain_effective({"case": "R"}, {"retrain_arms": {"effective": "fresh_vs_stale",
                                                                        "lag_origins": lag},
                                                       "origins": _og((3, "warmup", 3))})
    run = {"arms": {"retrain_arms": {"effective": "fresh_vs_stale"}}}
    with pytest.raises(WF.ArmsResultError):                                    # the driver's verifier too
        WF._verify_retrain({"retrain_arms": {"effective": "fresh_vs_stale", "lag_origins": True},
                            "partitions": []}, run, [3])


def test_F5_text_where_a_record_is_expected():
    for case in ("S", "R"):
        for res in ({"retrain_arms": "fresh_vs_stale"}, {"retrain_arms": "off"}, {"retrain_arms": ["x"]},
                    "ARMS", ["x"], {"retrain_arms": {"effective": "off"}, "origins": "x"}):
            with pytest.raises(G.ArmsMismatch):
                G._check_retrain_effective({"case": case}, res)


# ------------------------------------------------------------------------------ F6 ----------
@pytest.fixture
def box(request):
    d = REPO / "data" / f"s296a_{request.node.name}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _rows(n, year=2000, off=0):
    return [{"date": f"{year}-01-{i // 2 + 1:02d}", "session": ("midday", "evening")[i % 2],
             "draw": [(i + off) % 10, 1, 2]} for i in range(n)]


def _arms(d: Path, ds: Path, k=5):
    parts = []
    for o in (7, 8):
        for arm in ("incumbent", "challenger"):
            pf = d / f"pools_{arm}_{o}.jsonl"
            pf.write_text(json.dumps({"target": {"combined_index": 100 * o}, "pool": list(range(o, o + k))}) + "\n")
            parts.append({"arm": arm, "origin": o, "pools": {"path": str(pf), "sha256": POOLS.sha256_file(pf)}})
    R = {"schema": "tfm.wf_arms_result.v1", "primary_k": k, "origins": [7, 8],
         "dataset": {"path": str(ds), "sha256": POOLS.sha256_file(ds)}, "partitions": parts}
    R["result_sha256"] = POOLS._canon_sha(R)
    rp = d / f"arms_{ds.stem}.json"
    rp.write_text(json.dumps(R))
    return rp


def test_F6_calibration_pools_binds_like_the_gate(box, monkeypatch):
    """A synthetic gate config reserves X (20 rows). An arms result on X plus one row (key_prefix),
    on the first 10 rows of X (key_prefix_short), or naming no dataset path is refused; one on an
    unrelated synthetic file is accepted and its record names the binding."""
    sys.path.insert(0, str(REPO))
    from utils import gate_reservation as res
    X = box / "X.json"
    X.write_text(json.dumps(_rows(20)))
    gc = json.loads((REPO / "configs" / "walk_forward_gate.json").read_bytes())
    gc["reservation"].update(dataset_sha256=POOLS.sha256_file(X), record_count=20, dataset_path=str(X),
                             date_session_map_sha256=res.date_session_map_sha256(_rows(20)))
    gc["reservation"].pop("verified_prefixes", None)
    gc["slices"] = {"A": {"start": 4, "end": 12, "state": "active", "dates": ["2000-01-03", "2000-01-06"]}}
    gcp = box / "gate_cfg.json"
    gcp.write_text(json.dumps(gc))
    monkeypatch.setattr(POOLS, "COMMITTED_GATE_CONFIG", gcp)      # [s301a B4] the tool binds only to this
    cases = {"grown": _rows(21), "prefix": _rows(10), "other": _rows(20, year=1991, off=3)}
    for name, rows in cases.items():
        f = box / f"{name}.json"
        f.write_text(json.dumps(rows))
        out = box / f"cal_{name}.jsonl"
        rc = POOLS.main(["calibration-pools", "--arms-result", str(_arms(box, f)), "--per-block-pool",
                         "first_target", "--gate-config", str(gcp), "--out", str(out)])
        if name == "other":
            assert rc == 0 and out.exists()
            rec = json.loads(Path(str(out) + ".record.json").read_text())
            assert rec["dataset_binding"]["offset_valid"] is False
        else:
            assert rc == 2 and not out.exists(), name
    nopath = _arms(box, box / "other.json")
    R = json.loads(nopath.read_bytes())
    R["dataset"].pop("path")
    R.pop("result_sha256")
    R["result_sha256"] = POOLS._canon_sha(R)
    nopath.write_text(json.dumps(R))
    assert POOLS.main(["calibration-pools", "--arms-result", str(nopath), "--per-block-pool", "first_target",
                       "--gate-config", str(gcp), "--out", str(box / "cal_np.jsonl")]) == 2


# --------------------------------------------------------------------------- mutants --------
def _mutant(module, path, needle, repl, name):
    src = Path(path).read_text()
    assert src.count(needle) == 1, f"mutant {name}: needle not found once"
    m = types.ModuleType(name)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(needle, repl), str(path), "exec"), m.__dict__)
    return m


GATE_PY = REPO / "agents" / "walk_forward_gate.py"
WF_PY = REPO / "scripts" / "diagnostics" / "e2e_walk_forward.py"


def _caught_F1_no_tolerance(m):
    try:
        m._retrain_declared(_cfg(["--block-length", "600"], 600), {"block_lengths": [628, 630]}, _wu(600))
        return False
    except m.GateError:
        return True


def _caught_F1_boundary(m):
    try:
        m._retrain_declared(_cfg(["--block-length", "300"], 300), {"block_lengths": [294, 296]}, _wu(300))
        return False
    except m.GateError:
        return True


def _caught_F1_unchecked(m):
    try:
        m._retrain_declared(_cfg(["--block-length", "300"], 300), None, _wu(300))
        return False
    except m.GateError:
        return True


def _caught_F1_run_lengths(m):
    decl = {"case": "R", "retrain": {"cadence_draws": 300, "block_lengths_tested": [296],
                                     "tolerance_draws": 5, "max_stray_draws": 4,
                                     "warmup_block": _wu(296, end=400)}}            # [s301a B1]
    try:
        m._retrain_tested(decl, [{"b_i": 400, "b_next": 800}], {"retrain_arms": {"warmup": _wu(296, end=400)}})
        return False
    except m.ArmsMismatch:
        return True


def _caught_F2_double(m):
    try:
        m._retrain_declared(_cfg(["--block-length", "600", "--block-length", "300"], 600),
                            {"block_lengths": [600]}, _wu(600))
        return False
    except m.GateError:
        return True


def _caught_F2_abbrev(m):
    try:
        m._check_wf_base_args({"wf": {"base_args": ["--block-len", "300"], "driver": str(WF_PY),
                                      "arms_file_flag": "--arms-file", "declaration_flag": "--gate-declaration"}})
        return False
    except m.GateError:
        return True


def _caught_F2_driver_double(m):
    try:
        m.check_argv_settings(WF_REQUIRED + ["--block-length", "600", "--block-length", "300"])
        return False
    except m.Refused:
        return True


def _caught_F2_driver_abbrev(m):
    try:
        m.check_argv_settings(WF_REQUIRED + ["--retrain", "fresh_vs_stale"])
        return False
    except m.Refused:
        return True


MUTANTS = [
    ("F1_tolerance_check_removed", GATE_PY, "    if stray > tol:\n", "    if False:\n", _caught_F1_no_tolerance),
    ("F1_tolerance_off_by_one", GATE_PY, "    if stray > tol:\n", "    if stray > tol + 1:\n", _caught_F1_boundary),
    ("F1_unchecked_lengths_assumed", GATE_PY,
     '    if not isinstance(geometry, dict) or not geometry.get("block_lengths"):\n',
     '    if geometry is None:\n        geometry = {"block_lengths": [cad]}\n'
     '    if not isinstance(geometry, dict) or not geometry.get("block_lengths"):\n', _caught_F1_unchecked),
    ("F1_run_lengths_not_compared", GATE_PY, '    if tested != rd.get("block_lengths_tested"):\n',
     "    if False:\n", _caught_F1_run_lengths),
    ("F2_gate_double_read_first", GATE_PY, "    if flag not in app and names.count(flag) > 1:\n",
     "    if False:\n", _caught_F2_double),
    ("F2_gate_abbrev_allowed", GATE_PY, "        if n not in opts and any(o.startswith(n) for o in opts):\n",
     "        if False:\n", _caught_F2_abbrev),
    ("F2_driver_double_allowed", WF_PY, "        if n not in app and names.count(n) > 1:\n",
     "        if False:\n", _caught_F2_driver_double),
    ("F2_driver_abbrev_allowed", WF_PY, "            if full:\n", "            if False:\n",
     _caught_F2_driver_abbrev),
]


@pytest.mark.parametrize("name,path,needle,repl,caught", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutant_is_caught(name, path, needle, repl, caught):
    """The kill probe catches the real code and misses the mutant: each test above would go red."""
    real = G if path == GATE_PY else WF
    assert caught(real), f"{name}: the probe does not hold on the real code"
    m = _mutant(real, path, needle, repl, f"mut_{name}")
    assert not caught(m), f"{name}: the mutant was not killed"
