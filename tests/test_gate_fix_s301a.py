"""[s301a] Gate-test fix round after re-attack s298a (B1-B6), with tests and mutants for B1 and B3.

Run: python -m pytest tests/test_gate_fix_s301a.py --basetemp <worktree>/data/...  (CPU, synthetic only)
No real draw is read. Scratch folders go under <repo>/data/s301a_<test> and are removed. The full
case R runs are in tests/test_gate_fix_s301a_run.py (the blind suite's doubles, its own process).
"""
import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE / "fixtures" / "wf_gate" / "u2"))
sys.path.insert(0, str(HERE))
import harness  # noqa: E402

G, _S = harness.load_gate()


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


GATE_PY = REPO / "agents" / "walk_forward_gate.py"
POOLS_PY = REPO / "scripts" / "diagnostics" / "wf_arm_pools.py"
WF = _load(REPO / "scripts" / "diagnostics" / "e2e_walk_forward.py", "wf_s301a")
POOLS = _load(POOLS_PY, "wf_arm_pools_s301a")
DRIVER = "scripts/diagnostics/e2e_walk_forward.py"


def _cfg(base_args, cad=300, tol=5):
    return {"retrain_cadence_draws": cad, "retrain_block_tolerance_draws": tol,
            "wf": {"driver": DRIVER, "base_args": list(base_args), "arms_file_flag": "--arms-file",
                   "declaration_flag": "--gate-declaration"}}


def _mutant(path, needle, repl, name):
    src = Path(path).read_text()
    assert src.count(needle) == 1, f"mutant {name}: needle not found once"
    m = types.ModuleType(name)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(needle, repl), str(path), "exec"), m.__dict__)
    return m


# ------------------------------------------------------------------------------ tolerance ----
def test_owner_tolerance_is_six_with_cadence_300():
    """Owner 2026-12-11 20:52 verbatim: "Tolerance: 6 draws, with cadence 300." The committed
    config carries 6 and names the ruling; apply stays off."""
    c = json.loads((REPO / "configs" / "walk_forward_gate.json").read_text())
    assert c["retrain_block_tolerance_draws"] == 6 and c["apply"] == "off"
    assert "owner 2026-12-11 20:52: 6 draws, with cadence 300" in c["description"]
    tol = c["retrain_block_tolerance_draws"]
    # slice A at cadence 300 cuts 294/296 (s296a's measurement): within the owner's tolerance
    r = G._retrain_declared(_cfg(["--block-length", "300"], 300, tol), {"block_lengths": [294, 296]},
                            {"start_index": 4108, "end_index": 4402, "rows": 294})
    assert r["max_stray_draws"] == 6 <= tol


# ------------------------------------------------------------------------------ B1 -----------
def _keys_with_single_session_date(n, single_at):
    keys, i, d = [], 0, 0
    while i < n:
        for s in ("midday", "evening")[:1 if i == single_at else 2]:
            if i < n:
                keys.append((f"d{d:05d}", s))
                i += 1
        d += 1
    return keys


def _driver_warmup(keys, b0, rows0):
    a = types.SimpleNamespace(arms_file="x", retrain_arms="fresh_vs_stale", block_cut="date",
                              min_train_draws=1, labels_after_sieve="off")
    return WF.retrain_warmup(a, {"label_window": "fixed", "label_draws": 10}, keys,
                             {0: {"start_index": b0, "rows": rows0}}, [0], 0)


@pytest.mark.parametrize("single_at", [None, 700, 650, 899])
def test_B1_gate_plans_the_drivers_warmup_block(single_at):
    """planned_warmup cuts the same warm-up block as the driver's retrain_warmup on the same keys."""
    keys = _keys_with_single_session_date(1200, -1 if single_at is None else single_at)
    b0 = 600
    rows0 = 295 if single_at else 296
    while keys[b0 + rows0][0] == keys[b0 + rows0 - 1][0]:
        rows0 += 1
    geo = {"cuts": [b0, b0 + rows0], "block_lengths": [rows0]}
    w = G.planned_warmup(geo, keys)
    d = _driver_warmup(keys, b0, rows0)
    assert (w["start_index"], w["end_index"], w["rows"]) == (d["start_index"], d["end_index"], d["rows"])


def test_B1_warmup_is_held_to_the_tolerance_and_recorded():
    keys = _keys_with_single_session_date(1200, single_at=700)
    geo = {"cuts": [600, 895], "block_lengths": [295]}
    w = G.planned_warmup(geo, keys)
    assert w["rows"] == 294                                    # 6 from cadence 300
    with pytest.raises(G.GateError) as e:
        G._retrain_declared(_cfg(["--block-length", "300"], tol=5), geo, w)
    assert getattr(e.value, "reason", None) == "BLOCK_LENGTH_STRAYS" and "warm-up block of 294" in str(e.value)
    r = G._retrain_declared(_cfg(["--block-length", "300"], tol=6), geo, w)
    assert r["warmup_block"] == {"start_index": 306, "end_index": 600, "rows": 294} and r["max_stray_draws"] == 6
    with pytest.raises(G.GateError) as e:                      # not given: the first lag is unknown
        G._retrain_declared(_cfg(["--block-length", "300"], tol=6), geo)
    assert e.value.reason == "CADENCE_UNCHECKED"


def test_B1_after_the_run_the_cut_warmup_must_be_the_declared_one():
    decl = {"case": "R", "retrain": {"cadence_draws": 300, "block_lengths_tested": [296],
                                     "tolerance_draws": 6, "max_stray_draws": 4,
                                     "warmup_block": {"start_index": 304, "end_index": 600, "rows": 296}}}
    og = [{"b_i": 600, "b_next": 896}]
    ok = G._retrain_tested(decl, og, {"retrain_arms": {"warmup": {"start_index": 304, "end_index": 600}}})
    assert ok["warmup_block_length"] == 296
    for wg in (None, {"start_index": 305, "end_index": 600}, {"start_index": "304", "end_index": 600}):
        with pytest.raises(G.ArmsMismatch):
            G._retrain_tested(decl, og, {"retrain_arms": {"warmup": wg}})
    d0 = json.loads(json.dumps(decl))
    d0["retrain"].pop("warmup_block")
    with pytest.raises(G.ArmsMismatch):                        # a declaration from before s301a
        G._retrain_tested(d0, og, {"retrain_arms": {"warmup": {"start_index": 304, "end_index": 600}}})


def _b1_probe(m):
    keys = _keys_with_single_session_date(1200, single_at=700)
    geo = {"cuts": [600, 895], "block_lengths": [295]}
    try:
        m._retrain_declared(_cfg(["--block-length", "300"], tol=5), geo, G.planned_warmup(geo, keys))
        return False
    except m.GateError:
        return True


def _b1_after_probe(m):
    decl = {"case": "R", "retrain": {"cadence_draws": 300, "block_lengths_tested": [296], "tolerance_draws": 6,
                                     "max_stray_draws": 4,
                                     "warmup_block": {"start_index": 304, "end_index": 600, "rows": 296}}}
    try:
        m._retrain_tested(decl, [{"b_i": 600, "b_next": 896}],
                          {"retrain_arms": {"warmup": {"start_index": 310, "end_index": 600}}})
        return False
    except m.ArmsMismatch:
        return True


# ------------------------------------------------------------------------------ B3 / B4 ------
def _rows(n, year=2000, off=0):
    return [{"date": f"{year}-01-{i // 2 + 1:02d}", "session": ("midday", "evening")[i % 2],
             "draw": [(i + off) % 10, 1, 2]} for i in range(n)]


def _arms(d: Path, ds: Path, k=5):
    parts = []
    for o in (7, 8):
        for arm in ("incumbent", "challenger"):
            pf = d / f"pools_{arm}_{o}_{ds.stem}.jsonl"
            pf.write_text(json.dumps({"target": {"combined_index": 100 * o}, "pool": list(range(o, o + k))}) + "\n")
            parts.append({"arm": arm, "origin": o, "pools": {"path": str(pf), "sha256": POOLS.sha256_file(pf)}})
    R = {"schema": "tfm.wf_arms_result.v1", "primary_k": k, "origins": [7, 8],
         "dataset": {"path": str(ds), "sha256": POOLS.sha256_file(ds)}, "partitions": parts}
    R["result_sha256"] = POOLS._canon_sha(R)
    rp = d / f"arms_{ds.stem}.json"
    rp.write_text(json.dumps(R))
    return rp


@pytest.fixture
def box(request):
    d = REPO / "data" / f"s301a_{request.node.name.replace('[', '_').replace(']', '')}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _committed_stand_in(box, monkeypatch, mod=POOLS):
    """A synthetic gate config reserving X (20 rows, slice A = 2000-01-03..2000-01-06) stands in as
    the committed one for the tool in this process (COMMITTED_GATE_CONFIG)."""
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
    monkeypatch.setattr(mod, "COMMITTED_GATE_CONFIG", gcp)
    return X, gcp


R20 = _rows(20)
HOLDS_SLICE = {
    "reordered": R20[::-1],
    "two_rows_swapped": [R20[1], R20[0]] + R20[2:],
    "middle_draw_removed": R20[:9] + R20[10:],
    "first_draw_removed": R20[1:],
    "session_respelled": [dict(r, session=r["session"].title()) for r in R20],
    "only_one_slice_draw": [R20[6]],
    "slice_draw_among_foreign": _rows(10, year=1991) + [R20[7]],
}


def _cal(box, f, *extra):
    out = box / f"cal_{f.stem}.jsonl"
    rc = POOLS.main(["calibration-pools", "--arms-result", str(_arms(box, f)), "--per-block-pool",
                     "first_target", "--out", str(out)] + list(extra))
    return rc, out


@pytest.mark.parametrize("name", sorted(HOLDS_SLICE))
def test_B3_dataset_holding_slice_draws_in_any_order_or_spelling_is_refused(box, monkeypatch, capsys, name):
    _committed_stand_in(box, monkeypatch)
    f = box / f"{name}.json"
    f.write_text(json.dumps(HOLDS_SLICE[name]))
    rc, out = _cal(box, f)
    err = capsys.readouterr().err
    assert rc == 2 and not out.exists(), name
    assert "inside protected slice A" in err and "2000-01" not in err      # names no date, no draw


def test_B3_unrelated_synthetic_dataset_is_accepted_and_non_iso_dates_refused(box, monkeypatch, capsys):
    _committed_stand_in(box, monkeypatch)
    f = box / "other.json"
    f.write_text(json.dumps(_rows(20, year=1991, off=3)))
    rc, out = _cal(box, f)
    assert rc == 0 and out.exists()
    rec = json.loads(Path(str(out) + ".record.json").read_text())
    assert rec["dataset_binding"]["offset_valid"] is False and rec["dataset_binding"]["slice_dates_held"] == 0
    for name, rows in (("us_dates", [dict(r, date="01/03/2000") for r in R20]),
                       ("no_date", [{"session": "midday", "draw": [1, 2, 3]}])):
        g = box / f"{name}.json"
        g.write_text(json.dumps(rows))
        rc, out = _cal(box, g)
        assert rc == 2 and not out.exists(), name
        assert "ISO" in capsys.readouterr().err


def test_B4_only_the_committed_gate_config_is_used(box, monkeypatch, capsys):
    X, gcp = _committed_stand_in(box, monkeypatch)
    f = box / "other.json"
    f.write_text(json.dumps(_rows(20, year=1991, off=3)))
    other = box / "other_cfg.json"
    other.write_text(gcp.read_text())                          # same content, another file
    rc, out = _cal(box, f, "--gate-config", str(other))
    assert rc == 2 and not out.exists() and "not the committed gate config" in capsys.readouterr().err
    rc, out = _cal(box, f, "--gate-config", str(gcp))          # naming the committed one is fine
    assert rc == 0 and out.exists()
    rec = json.loads(Path(str(out) + ".record.json").read_text())
    assert rec["gate_config"]["path"] == str(gcp.resolve())
    # outside the test the committed config is the tree's own, the one the reservation module uses
    assert Path(_load(POOLS_PY, "pools_fresh_s301a").COMMITTED_GATE_CONFIG).resolve() == \
        (REPO / "configs" / "walk_forward_gate.json").resolve()


def _b3_probe(m, box):
    f = box / "probe_reordered.json"
    f.write_text(json.dumps(R20[::-1]))
    out = box / "probe_out.jsonl"
    rc = m.main(["calibration-pools", "--arms-result", str(_arms(box, f)), "--per-block-pool", "first_target",
                 "--out", str(out)])
    return rc == 2 and not out.exists()


def _b4_probe(m, box):
    f = box / "probe_other.json"
    f.write_text(json.dumps(_rows(20, year=1991, off=3)))
    other = box / "probe_cfg.json"
    other.write_text((box / "gate_cfg.json").read_text())
    out = box / "probe_out4.jsonl"
    rc = m.main(["calibration-pools", "--arms-result", str(_arms(box, f)), "--per-block-pool", "first_target",
                 "--gate-config", str(other), "--out", str(out)])
    return rc == 2


# ------------------------------------------------------------------------------ B2 -----------
@pytest.mark.parametrize("tok", ["-h", "--help", "--hel", "--he", "--h", "--help=1", "-hv"])
def test_B2_help_and_its_prefixes_refused(tok):
    with pytest.raises(G.GateError) as e:
        G._check_wf_base_args(_cfg(["--block-length", "300", tok]))
    assert e.value.reason == "WF_ARG_HELP"


def test_B2_real_options_still_pass():
    G._check_wf_base_args(_cfg(["--block-length", "300", "--block-cut", "date"]))


# ------------------------------------------------------------------------------ B5 -----------
def test_B5_gate_reads_calibration_pools_only_with_its_record(box, monkeypatch):
    _committed_stand_in(box, monkeypatch)
    f = box / "other.json"
    f.write_text(json.dumps(_rows(20, year=1991, off=3)))
    rc, out = _cal(box, f)
    assert rc == 0
    real = json.loads((box / "gate_cfg.json").read_text())["reservation"]["dataset_sha256"]
    cfg = {"calibration_real_arm_pools": str(out), "reservation": {"dataset_sha256": real}}
    assert set(G._real_pools(cfg)) == {("challenger", 0), ("incumbent", 0), ("challenger", 1), ("incumbent", 1)}
    with pytest.raises(G.GateError):                           # checked against another reservation
        G._real_pools(dict(cfg, reservation={"dataset_sha256": "0" * 64}))
    rec_p = Path(str(out) + ".record.json")
    rec = rec_p.read_text()
    out.write_bytes(out.read_bytes().replace(b'"block":1', b'"block":0'))      # a line edited
    with pytest.raises(G.GateError) as e:
        G._real_pools(cfg)
    assert e.value.reason == "CAL_POOLS_UNRECORDED"
    rec_p.unlink()                                              # record gone
    with pytest.raises(G.GateError):
        G._real_pools(cfg)
    r = json.loads(rec)
    r["dataset_binding"]["offset_valid"] = True
    rec_p.write_text(json.dumps(r))
    with pytest.raises(G.GateError):
        G._real_pools(cfg)


# ------------------------------------------------------------------------------ B6 -----------
def _og(*pairs):
    return [{"origin": o, "arms": [{"arm_id": "incumbent", "model_origin": inc},
                                   {"arm_id": "challenger", "model_origin": ch}]} for o, inc, ch in pairs]


def test_B6_origin_labels_distinct_integers():
    rt = {"effective": "fresh_vs_stale", "lag_origins": 1}
    G._check_retrain_effective({"case": "R"}, {"retrain_arms": rt, "origins": _og((3, "warmup", 3), (4, 3, 4))})
    for bad in (_og((3, "warmup", 3), (3, 3, 3)), _og((True, "warmup", True)), _og(("3", "warmup", "3"))):
        with pytest.raises(G.ArmsMismatch):
            G._check_retrain_effective({"case": "R"}, {"retrain_arms": rt, "origins": bad})


# ------------------------------------------------------------------------------ mutants ------
GATE_MUTANTS = [
    ("B1_warmup_not_held_to_tolerance", "    stray = max(abs(x - cad) for x in lengths + [wrows])\n",
     "    stray = max(abs(x - cad) for x in lengths)\n", _b1_probe),
    ("B1_warmup_not_compared_after_run",
     '    if got != [wd["start_index"], wd["end_index"]] or got[1] != int(origins[0]["b_i"]):\n',
     "    if False:\n", _b1_after_probe),
]


@pytest.mark.parametrize("name,needle,repl,caught", GATE_MUTANTS, ids=[m[0] for m in GATE_MUTANTS])
def test_mutant_gate_is_caught(name, needle, repl, caught):
    assert caught(G), f"{name}: the probe does not hold on the real code"
    assert not caught(_mutant(GATE_PY, needle, repl, f"mut_{name}")), f"{name}: the mutant was not killed"


POOLS_MUTANTS = [
    ("B3_slice_dates_not_checked",
     "    keys = slice_dates_held(q, gate_config, res)      # [s301a B3] before any binding is accepted\n",
     '    keys = {"slice_dates_held": 0}\n', _b3_probe),
    ("B3_slice_span_check_skipped", "            if d0 <= d <= d1:\n", "            if False:\n", _b3_probe),
    ("B4_caller_config_accepted", "    if named is not None and Path(named).resolve() != c:\n",
     "    if False:\n", _b4_probe),
]


@pytest.mark.parametrize("name,needle,repl,caught", POOLS_MUTANTS, ids=[m[0] for m in POOLS_MUTANTS])
def test_mutant_pools_is_caught(box, monkeypatch, name, needle, repl, caught):
    _committed_stand_in(box, monkeypatch)
    assert caught(POOLS, box), f"{name}: the probe does not hold on the real code"
    m = _mutant(POOLS_PY, needle, repl, f"mut_{name}")
    _committed_stand_in(box, monkeypatch, m)
    assert not caught(m, box), f"{name}: the mutant was not killed"
