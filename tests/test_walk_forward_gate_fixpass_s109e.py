"""[s109e] Item 7 Lane 1 fix pass: the four attack-3 findings (s106x, ATTACK3_ITEM7_LANE1_20261205.md).

A3-1 F5: the gate declares a try only under the committed config, every key compared (not only the
     reservation part); utils/gate_reservation.require_committed_config, called by declare_try.
A3-2 R7: the first calibration run of ANY replicate count fixes the geometry's seed
     (_seed_fixing_run); a full run with another seed is refused, and calibration_for never counts one.
A3-3 3q-3: the R1 backup block (patch v2) saves a published-only view of journal.jsonl while a
     slice is OPEN; the block is taken from the patch file itself.
A3-4 R12: in a gate try the builder's dataset stops at the origin (DATASET_PAST_ORIGIN otherwise),
     and the reservation binding parses only the first n reserved records.

Synthetic data only; no real draw value is read or printed. Every test points the WATCHER halt file
at an absent per-test path (as several gate suites do), so a host /tmp/agent_halt does not refuse.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
from test_walk_forward_gate_blind import root, scen  # noqa: F401,E402  fixtures only
import test_walk_forward_gate_blind as B  # noqa: E402
import test_gate_reservation as TR  # noqa: E402
from test_gate_reservation import env  # noqa: F401,E402  fixture only

G = B.wfg()
IO = B.io()
S = G.gstats
GR = sys.modules["utils.gate_reservation"]
PATCH = REPO / "docs" / "drafts" / "item7_v1" / "fixpass_s109e" / "R1_tfm_state_backup_gate_state_v2.patch"
SLICE_A_BLOCKS = [628, 628, 630, 628, 628, 628, 628, 628]


@pytest.fixture(autouse=True)
def _no_host_halt(monkeypatch, tmp_path):
    monkeypatch.setattr(IO, "AGENT_HALT_PATH", str(tmp_path / "no_agent_halt"))


def _declared(paths):
    return [r for r in B.journal(paths) if r.get("type") == "TRY_DECLARED"]


def _named(root, raw, name="named.json", **over):
    r = json.loads(json.dumps(raw))
    r.update(over)
    p = root / name
    p.write_text(json.dumps(r, indent=1, sort_keys=True))
    return p


# ============================================================================ A3-1 (F5)
@pytest.mark.parametrize("key,value", [("description", "another text"),
                                       ("promotion_requires_calibration", False),
                                       ("apply", "on"),
                                       ("calibration_replicates", 19999)])
def test_A3_1_any_key_outside_the_reservation_refuses_before_any_journal_line(scen, root, key, value):
    """Each single changed key (text, a calibration switch, apply, a count) refuses
    CONFIG_NOT_COMMITTED naming the key, and no TRY_DECLARED is written (no try spent).
    Kills: comparing only RESERVATION_FIELDS; calling only require_committed_reservation."""
    s = scen()
    raw = json.loads(s.cfg_path.read_text())
    assert raw[key] != value
    cfg2 = G.load_gate_config(_named(root, raw, **{key: value}))
    with pytest.raises(IO.GateError) as e:
        G.declare_try(s.paths, cfg2, B.challenger_retrain(s.slice))
    assert "CONFIG_NOT_COMMITTED" in str(e.value) and key in str(e.value), e.value
    assert not _declared(s.paths)


def test_A3_1_same_content_at_another_path_declares(scen, root):
    """Control: the file's location is not compared; identical content elsewhere declares."""
    s = scen()
    raw = json.loads(s.cfg_path.read_text())
    cfg2 = G.load_gate_config(_named(root, raw, "copy_elsewhere.json"))
    d = G.declare_try(s.paths, cfg2, B.challenger_retrain(s.slice))
    assert isinstance(d, dict) and len(_declared(s.paths)) == 1


def test_A3_1_free_keys_are_the_committed_list_only(scen, root):
    """named_config_free_keys of the COMMITTED file frees a key; a named file cannot free one
    itself (the list is compared like any key)."""
    s = scen()
    raw = json.loads(s.cfg_path.read_text())
    assert raw["named_config_free_keys"] == []
    # the named file lists description as free: still refused (its list differs from committed)
    cfg2 = G.load_gate_config(_named(root, raw, "self_freed.json", description="x",
                                     named_config_free_keys=["description"]))
    with pytest.raises(IO.GateError) as e:
        G.declare_try(s.paths, cfg2, B.challenger_retrain(s.slice))
    assert "CONFIG_NOT_COMMITTED" in str(e.value)
    assert "named_config_free_keys" in str(e.value) and "description" in str(e.value)
    # the committed file frees description: a named file differing only there declares
    committed = dict(raw, named_config_free_keys=["description"])
    s.cfg_path.write_text(json.dumps(committed, indent=1, sort_keys=True))
    cfg3 = G.load_gate_config(_named(root, committed, "desc.json", description="x"))
    assert isinstance(G.declare_try(s.paths, cfg3, B.challenger_retrain(s.slice)), dict)


def test_A3_1_never_free_keys_refused_by_loader_and_reservation(root):
    """The loader refuses a free list naming a never-free key, an unknown key, a duplicate or a
    non-list; require_committed_config refuses such a committed list RESERVATION_INVALID; both
    modules hold the same never-free list."""
    assert tuple(G.NAMED_CONFIG_NEVER_FREE) == tuple(GR.NAMED_CONFIG_NEVER_FREE)
    for bad in (["slices"], ["alpha", "alpha"], ["no_such_key"], "alpha", [1], ["horizon_source"],
                ["named_config_free_keys"]):
        with pytest.raises(IO.GateError) as e:
            B.make_cfg(root, {"named_config_free_keys": bad})
        assert "named_config_free_keys" in str(e.value), (bad, e.value)
    for bad in (["reservation"], None, ["a", "a"]):
        with pytest.raises(GR.ReservationError) as e:
            GR.named_config_free_keys({"named_config_free_keys": bad})
        assert e.value.code == "RESERVATION_INVALID"
    with pytest.raises(GR.ReservationError):
        GR.named_config_free_keys({})                    # absent: no code default


def test_A3_1_values_compare_as_canonical_json(root, monkeypatch):
    """1 vs 1.0 vs true are different values; key order and whitespace are not."""
    base = {"schema": "s", "slices": {}, "named_config_free_keys": [], "x": 1, "y": {"a": 1, "b": 2}}
    committed = root / "committed.json"
    committed.write_text(json.dumps(base))
    monkeypatch.setattr(GR, "default_config_path", lambda: committed)
    monkeypatch.setattr(GR, "require_committed_reservation", lambda p: {"stub": True})
    same = root / "same.json"
    same.write_text(json.dumps({"y": {"b": 2, "a": 1}, "x": 1, "named_config_free_keys": [],
                                "slices": {}, "schema": "s"}, indent=3))
    assert GR.require_committed_config(same)["free_keys"] == []
    for x in (1.0, True, "1"):
        p = root / "diff.json"
        p.write_text(json.dumps(dict(base, x=x)))
        with pytest.raises(GR.ReservationError) as e:
            GR.require_committed_config(p)
        assert e.value.code == "CONFIG_NOT_COMMITTED" and "['x']" in str(e.value), (x, e.value)
    # the named file's own free list is never read, only compared: a malformed one is simply a
    # difference (CONFIG_NOT_COMMITTED), not a reason to trust or parse it
    selflist = root / "selflist.json"
    selflist.write_text(json.dumps(dict(base, named_config_free_keys=["slices"])))
    with pytest.raises(GR.ReservationError) as e:
        GR.require_committed_config(selflist)
    assert e.value.code == "CONFIG_NOT_COMMITTED" and "named_config_free_keys" in str(e.value), e.value
    extra = root / "extra.json"
    extra.write_text(json.dumps(dict(base, z=0)))
    with pytest.raises(GR.ReservationError) as e:            # a key only in the named file
        GR.require_committed_config(extra)
    assert "['z']" in str(e.value)


def test_A3_1_reservation_rule_still_runs_first(scen, root, monkeypatch):
    """The whole-config check keeps the reservation check (RESERVATION_INVALID for a reservation
    change, as s104a's F5 test and s101x X1-3 expect)."""
    s = scen()
    raw = json.loads(s.cfg_path.read_text())
    cfg2 = G.load_gate_config(_named(root, raw, "hs.json",
                                     horizon_source=next(x for x in G.ENUMS["horizon_source"]
                                                         if x != raw["horizon_source"])))
    with pytest.raises(IO.GateError) as e:
        G.declare_try(s.paths, cfg2, B.challenger_retrain(s.slice))
    assert "RESERVATION_INVALID" in str(e.value)
    assert not _declared(s.paths)


# ============================================================================ A3-2 (R7)
def _fake_calibrate(passing_seeds):
    def fake(**kw):
        passed = kw["seed"] in passing_seeds
        geom = S.geometry_record(kw["block_lengths"], kw["k"], kw["draw_space"], kw["pass_test"],
                                 kw["node_alpha"], kw["n_min"], kw["lam_rule"])
        sc = [{"scenario": n, "required": n in kw["required"], "status": "OK",
               "replicates": kw["replicates"], "false_pass": 0, "rate": 0.0, "upper95": 0.0002,
               "passed_rule": passed if n in kw["required"] else None}
              for n in list(kw["required"]) + list(kw["report_only"])]
        return {"schema": S.CAL_SCHEMA, "stats_version": S.STATS_VERSION, "rule": kw["rule"],
                "geometry": geom, "geometry_sha256": geom["geometry_sha256"],
                "replicates": kw["replicates"], "seed": kw["seed"], "scenarios": sc,
                "required": list(kw["required"]), "report_only": list(kw["report_only"]),
                "passed": passed}
    return fake


def _cal_env(root, monkeypatch, passing=(5, 20261201, 777)):
    _, cfg = B.make_cfg(root, {"pass_test": "block_signflip"})
    paths = B.gpaths(cfg)
    monkeypatch.setattr(S, "calibrate", _fake_calibrate(set(passing)))
    return cfg, paths


def _runs(paths):
    p = Path(paths.root) / "calibration" / "runs.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []


def test_A3_2_short_first_run_fixes_the_seed_for_the_full_run(root, monkeypatch):
    """A first run one replicate short with seed 5 fixes 5: the config's own seed then refuses
    CALIBRATION_SEED_FIXED before any work (nothing journaled), and a full run with seed 5
    governs and passes. Kills: judging the seed only against full runs."""
    cfg, paths = _cal_env(root, monkeypatch)
    full = cfg["calibration_replicates"]
    G.run_calibration(paths, dict(cfg, calibration_seed=5), block_lengths=SLICE_A_BLOCKS,
                      replicates=full - 1)
    with pytest.raises(IO.GateError) as e:
        G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)
    assert "CALIBRATION_SEED_FIXED" in str(e.value) and "seed 5" in str(e.value), e.value
    assert len(_runs(paths)) == 1
    assert G.calibration_for(paths, cfg, SLICE_A_BLOCKS)["passed"] is False
    c5 = dict(cfg, calibration_seed=5)
    r = G.run_calibration(paths, c5, block_lengths=SLICE_A_BLOCKS)
    assert r["replicates_meet_config"] is True
    assert G.calibration_for(paths, c5, SLICE_A_BLOCKS)["passed"] is True


def test_A3_2_shorter_runs_with_other_seeds_never_count(root, monkeypatch):
    """Runs below full with other seeds are allowed and journaled (evidence), but a full run with
    one of those seeds is refused, and a journaled full line with it (written by hand) is not
    counted by calibration_for. Kills: dropping the calibration_for check."""
    cfg, paths = _cal_env(root, monkeypatch)
    full = cfg["calibration_replicates"]
    for seed in (cfg["calibration_seed"], 6, 777):
        G.run_calibration(paths, dict(cfg, calibration_seed=seed), block_lengths=SLICE_A_BLOCKS,
                          replicates=full - 1)
    assert [x["seed"] for x in _runs(paths)] == [cfg["calibration_seed"], 6, 777]
    c777 = dict(cfg, calibration_seed=777)
    with pytest.raises(IO.GateError) as e:
        G.run_calibration(paths, c777, block_lengths=SLICE_A_BLOCKS)
    assert "CALIBRATION_SEED_FIXED" in str(e.value)
    rec = G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)       # the fixed seed: fine
    assert rec["seed"] == cfg["calibration_seed"]
    assert G.calibration_for(paths, cfg, SLICE_A_BLOCKS)["passed"] is True
    # a genuine full seed-777 record and run line, made in another state root and copied in
    # BEFORE the honest full line (so it is the first full run and would govern)
    paths2 = B.gpaths(dict(cfg, state_root=str(root / "gs2")))
    # [s109r] owner ruling 2026-12-06 (A4-2d): a second state folder for the committed config is
    # now refused before any work; the copied-in run is made with that check off (as a forger
    # with another tree would), and must still never count here
    with pytest.raises(IO.GateError) as e:
        G.run_calibration(paths2, c777, block_lengths=SLICE_A_BLOCKS)
    assert "STATE_FOLDER_NOT_CONFIGURED" in str(e.value)
    assert not (Path(paths2.root) / "calibration").exists()
    with monkeypatch.context() as m:
        m.setattr(G, "require_config_state_folder", lambda *a, **k: None)
        r777 = G.run_calibration(paths2, c777, block_lengths=SLICE_A_BLOCKS)
    cal1, cal2 = Path(paths.root) / "calibration", Path(paths2.root) / "calibration"
    shutil.copy2(cal2 / "records" / f"{r777['_sha256']}.json", cal1 / "records")
    lines = (cal1 / "runs.jsonl").read_text().splitlines()
    line777 = (cal2 / "runs.jsonl").read_text().splitlines()[0]
    (cal1 / "runs.jsonl").write_text("\n".join(lines[:-1] + [line777, lines[-1]]) + "\n")
    c = G.calibration_for(paths, c777, SLICE_A_BLOCKS)
    assert c["passed"] is False and "seed" in c["why"], c


def test_A3_2_first_run_without_an_integer_seed_fixes_nothing_usable(root, monkeypatch):
    """Fail closed: a first line with no integer seed makes every later seed a mismatch."""
    cfg, paths = _cal_env(root, monkeypatch)
    g = S.geometry_record(SLICE_A_BLOCKS, cfg["primary_k"], cfg["draw_space"], cfg["pass_test"],
                          cfg["node_alpha"], cfg["n_min"], cfg["supermartingale_lambda"])
    d = Path(paths.root) / "calibration"
    d.mkdir(parents=True, exist_ok=True)
    (d / "runs.jsonl").write_text(json.dumps({"schema": G.CAL_RUN_SCHEMA,
                                              "geometry_sha256": g["geometry_sha256"],
                                              "seed": None, "replicates": 10}) + "\n")
    with pytest.raises(IO.GateError) as e:
        G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)
    assert "CALIBRATION_SEED_FIXED" in str(e.value)


def test_A3_2_other_geometry_is_free(root, monkeypatch):
    """[s109r] Was "the seed is fixed per geometry: another block layout's first run may use the
    config seed". Owner ruling 2026-12-06 (A4-2d, option (a)) reverses it: the first run in the
    state folder, of any geometry, fixes the seed for every later geometry. (Name kept.)"""
    cfg, paths = _cal_env(root, monkeypatch)
    G.run_calibration(paths, dict(cfg, calibration_seed=6), block_lengths=SLICE_A_BLOCKS,
                      replicates=cfg["calibration_replicates"] - 1)
    other = SLICE_A_BLOCKS[:-1] + [629]
    with pytest.raises(IO.GateError) as e:
        G.run_calibration(paths, cfg, block_lengths=other)
    assert "CALIBRATION_SEED_FIXED" in str(e.value)
    assert G.calibration_for(paths, cfg, other)["passed"] is False


# ============================================================================ A3-3 (3q-3)
def _block_from_patch():
    """The 2b block as the v2 patch adds it ('+' lines of the first hunk, from '# 2b.')."""
    lines = PATCH.read_text().splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("+# 2b. ~/tfm_gate_state"))
    out = []
    for ln in lines[i:]:
        if not ln.startswith("+"):
            break
        out.append(ln[1:])
    return "\n".join(out) + "\n"


def _run_block(home):
    inc, exc = [], []
    g = {"os": os, "HOME": str(home), "EXCLUDED": exc, "WORK": str(home / ".cache" / "work"),
         "add_file": lambda src, dest: inc.append((src, dest))}
    exec(compile(_block_from_patch(), "patch_v2_block_2b", "exec"), g)
    return inc, exc


def _home_from(s, root, tag):
    home = root / f"home_{tag}"
    shutil.copytree(s.paths.root, home / "tfm_gate_state", symlinks=True)
    return home


def _journal_saved(inc):
    js = [(src, d) for src, d in inc if d == os.path.join("gate_state", "journal.jsonl")]
    assert len(js) == 1, inc
    return Path(js[0][0])


@pytest.mark.parametrize("case", ["error", "insufficient"])
def test_A3_3_open_slice_view_has_only_published_values(scen, root, case):
    """Brief shape, ERROR and INSUFFICIENT tries on an OPEN slice: the saved journal's TRY_ENDED
    lines carry verdict == published and no skipped_draws; every other line is byte-identical;
    the view lives under WORK (not the gate folder) and a MANIFEST_EXCLUDED line names it.
    Kills: copying journal.jsonl whole; keeping skipped_draws; rewriting other lines."""
    if True:
        s, _ = B._skip_case(scen, case)
        s.run()
        home = _home_from(s, root, case)
        inc, exc = _run_block(home)
        src = _journal_saved(inc)
        assert str(src).startswith(str(home / ".cache" / "work" / "gate_journal_view")), src
        orig = (home / "tfm_gate_state" / "journal.jsonl").read_bytes().splitlines()
        view = src.read_bytes().splitlines()
        assert len(orig) == len(view)
        ended = 0
        for a, b in zip(orig, view):
            oa, ob = json.loads(a), json.loads(b)
            if oa.get("type") == "TRY_ENDED":
                ended += 1
                assert oa["verdict"] in ("ERROR", "INSUFFICIENT") and "skipped_draws" in oa
                assert ob["verdict"] == oa["published"] == "CONTINUE" and "skipped_draws" not in ob
                assert {k: v for k, v in oa.items() if k not in ("verdict", "skipped_draws")} == \
                       {k: v for k, v in ob.items() if k not in ("verdict",)}
            else:
                assert a == b
        assert ended == 1
        assert any("published-only view" in x[2] for x in exc), exc
        assert not any("tries" in d and d.endswith("gate_result.json") for _, d in inc)


def test_A3_3_closed_slice_saves_the_journal_unchanged(scen, root):
    """A slice closed by a PASS (its subtype is released) needs no change: the gate folder's
    journal itself is saved, byte for byte, with no view note. Kills: always writing a view (the
    chain would never verify)."""
    s, _ = B._skip_case(scen, "clean")
    s.run()
    ended = [r for r in B.journal(s.paths) if r.get("type") == "TRY_ENDED"]
    assert ended and ended[-1]["slice_state"] == "CLOSED", ended
    home = _home_from(s, root, "closed")
    inc, exc = _run_block(home)
    assert _journal_saved(inc) == home / "tfm_gate_state" / "journal.jsonl"
    assert not any("published-only" in x[2] for x in exc)


def test_A3_3_masked_shape_saves_the_journal_unchanged(scen, root):
    """The masked shape writes no subtype and no counter into the journal: saved unchanged."""
    s2, _ = B._skip_case(scen, "error", B.MASKED)
    s2.run()
    home2 = _home_from(s2, root, "masked")
    inc2, exc2 = _run_block(home2)
    assert _journal_saved(inc2) == home2 / "tfm_gate_state" / "journal.jsonl"
    assert not any("published-only" in x[2] for x in exc2)


def test_A3_3_unparseable_journal_is_withheld(root):
    """A journal line that does not parse: the journal is not saved at all, with a reason."""
    gs = root / "home_bad" / "tfm_gate_state"
    gs.mkdir(parents=True)
    (gs / "journal.jsonl").write_text(json.dumps({"type": "TRY_ENDED", "slice": "A", "verdict": "FAIL",
                                                  "published": "CONTINUE"}) + "\n{torn")
    inc, exc = _run_block(root / "home_bad")
    assert not [d for _, d in inc if d.endswith("journal.jsonl")]
    assert any("does not parse" in x[2] for x in exc), exc


def test_A3_3_patch_v2_applies_to_the_block_s106x_tested():
    """The v2 patch still carries the 3q-3 keep-list unchanged (declaration.json, arms_file.json)."""
    blk = _block_from_patch()
    assert 'GATE_TRY_KEEP = {"declaration.json", "arms_file.json"}' in blk
    assert "def gate_state_sealed(rel):" in blk and "gate_add_journal(src" in blk


# ============================================================================ A3-4 (R12)
def _r12_setup(env, monkeypatch):
    sys.path.insert(0, str(REPO / "scripts" / "diagnostics"))
    import e2e_build_run_copy as bl
    tok = "e" * 64
    A0, A1 = TR.A
    origin = A0 + 20
    gt = TR.fx.plant_declaration(env["state"], "A", 1, journal=True, child_token=tok,
                                 cuts=[A0, origin, A1])
    monkeypatch.setenv("WF_GATE_HOOK_CONTEXT", json.dumps({"gate_try": dict(gt, child_token=tok)}))
    return bl, gt, origin, A0 - 10


def test_A3_4_full_dataset_in_a_gate_try_is_refused(env, monkeypatch, tmp_path):
    """The builder in a gate try refuses a --dataset longer than the origin (DATASET_PAST_ORIGIN)
    and writes nothing. Kills: dropping the builder's length check."""
    bl, gt, origin, T = _r12_setup(env, monkeypatch)
    data_root = REPO / "data" / f"s109e_r12_{os.getpid()}"
    try:
        b = TR._builder_fixture(env, tmp_path, T, hold_end=origin)
        b_full = dict(b)
        b_full.pop("ds")                                  # the whole reserved dataset
        out = data_root / "full"
        rc, e = TR._run_builder(env, b_full, origin - T, out, "--gate-try", json.dumps(gt),
                                "--holdout-end-index", str(origin))
        assert rc == 2 and "DATASET_PAST_ORIGIN" in e and not out.exists(), e
        out2 = data_root / "prefix"                        # control: the prefix builds
        rc, e = TR._run_builder(env, b, origin - T, out2, "--gate-try", json.dumps(gt),
                                "--holdout-end-index", str(origin))
        assert rc == 0, e
        rec = json.loads((out2 / "run_record.json").read_text())
        assert rec["inputs"]["dataset"]["sha256"] == TR.fx.sha256_file(b["ds"])
        assert rec["inputs"]["dataset"]["count"] == origin
    finally:
        shutil.rmtree(data_root, ignore_errors=True)


def test_A3_4_binding_parses_no_reserved_record_at_or_after_the_origin(env, monkeypatch, tmp_path):
    """In the accepted shape the builder parses only the prefix file (load_dataset: origin rows)
    and the reservation binds it through the reserved file's first `origin` records only
    (_load_key_prefix n == origin); the reserved file is never parsed whole (_load_rows is never
    called on it). Kills: _prefix_binding using _load_rows(reserved)[:n]."""
    bl, gt, origin, T = _r12_setup(env, monkeypatch)
    GR._BINDING_CACHE.clear()
    loaded, whole, keyed = [], [], []
    real_ld, real_lr, real_kp = bl.load_dataset, GR._load_rows, GR._load_key_prefix
    monkeypatch.setattr(bl, "load_dataset", lambda p: (loaded.append(len(r := real_ld(p))), r)[1])
    monkeypatch.setattr(GR, "_load_rows", lambda p: (whole.append(Path(p).resolve()), real_lr(p))[1])
    monkeypatch.setattr(GR, "_load_key_prefix", lambda p, n, keys_only=True:
                        (keyed.append((Path(p).resolve(), n)), real_kp(p, n, keys_only))[1])
    data_root = REPO / "data" / f"s109e_r12b_{os.getpid()}"
    try:
        b = TR._builder_fixture(env, tmp_path, T, hold_end=origin)
        rc, e = TR._run_builder(env, b, origin - T, data_root / "c", "--gate-try", json.dumps(gt),
                                "--holdout-end-index", str(origin))
        assert rc == 0, e
    finally:
        shutil.rmtree(data_root, ignore_errors=True)
    reserved = Path(env["ds"]).resolve()
    assert loaded and max(loaded) == origin, loaded
    assert reserved not in whole, "the reserved file was parsed whole"
    assert keyed and all(p == reserved and n == origin for p, n in keyed), keyed


def _prefix_of_args(env, digest=None):
    return ("--dataset-prefix-of", str(env["ds"]), "--dataset-prefix-of-digest", digest or env["sha"])


def test_A3_4_prefix_of_binds_the_declared_dataset_by_sha(env, monkeypatch, tmp_path):
    """What wf passes: --dataset (the prefix) and --dataset-prefix-of (the declared dataset). The
    reservation binds the declared dataset by sha256 with no record parsed for it (_load_rows never
    called); the prefix is checked against its first `origin` records only. This works with no
    reserved file to look up (as in a tree without daily3.json). Kills: binding the prefix itself."""
    bl, gt, origin, T = _r12_setup(env, monkeypatch)
    GR._BINDING_CACHE.clear()
    monkeypatch.setattr(GR, "_reserved_file", lambda res: None)
    whole, heads = [], []
    real_lr, real_kp = GR._load_rows, GR._load_key_prefix
    monkeypatch.setattr(GR, "_load_rows", lambda p: (whole.append(Path(p).resolve()), real_lr(p))[1])
    monkeypatch.setattr(GR, "_load_key_prefix", lambda p, n, keys_only=True:
                        (heads.append((Path(p).resolve(), n, keys_only)), real_kp(p, n, keys_only))[1])
    data_root = REPO / "data" / f"s109e_r12c_{os.getpid()}"
    try:
        b = TR._builder_fixture(env, tmp_path, T, hold_end=origin)
        rc, e = TR._run_builder(env, b, origin - T, data_root / "c", "--gate-try", json.dumps(gt),
                                "--holdout-end-index", str(origin), *_prefix_of_args(env))
        assert rc == 0, e
        rec = json.loads((data_root / "c" / "run_record.json").read_text())
    finally:
        shutil.rmtree(data_root, ignore_errors=True)
    full = Path(env["ds"]).resolve()
    assert rec["inputs"]["dataset"]["prefix_of"]["sha256"] == env["sha"]
    assert rec["inputs"]["dataset"]["prefix_of"]["records_compared"] == origin
    assert whole == [], whole
    assert heads == [(full, origin, False)], heads


@pytest.mark.parametrize("bad", ["record", "digest", "no_digest", "short_full"])
def test_A3_4_prefix_of_mismatch_is_refused(env, monkeypatch, tmp_path, bad):
    """A prefix that is not exactly the declared dataset's first rows (one date changed), a wrong
    or missing digest, or a declared file shorter than the prefix: refused, nothing written.
    Kills: dropping the record comparison or the digest check."""
    bl, gt, origin, T = _r12_setup(env, monkeypatch)
    data_root = REPO / "data" / f"s109e_r12d_{os.getpid()}_{bad}"
    try:
        b = TR._builder_fixture(env, tmp_path, T, hold_end=origin)
        args = list(_prefix_of_args(env))
        if bad == "record":
            rows = json.loads(Path(b["ds"]).read_text())
            rows[3] = dict(rows[3], date="1999-01-01")
            Path(b["ds"]).write_text(json.dumps(rows))
        elif bad == "digest":
            args[-1] = "0" * 64
        elif bad == "no_digest":
            args = args[:2]
        else:
            short = tmp_path / "short_full.json"
            short.write_text(json.dumps(env["rows"][:origin - 1]))
            args = ["--dataset-prefix-of", str(short), "--dataset-prefix-of-digest",
                    TR.fx.sha256_file(short)]
        out = data_root / "x"
        rc, e = TR._run_builder(env, b, origin - T, out, "--gate-try", json.dumps(gt),
                                "--holdout-end-index", str(origin), *args)
        assert rc == 2 and not out.exists(), e
        assert ("DATASET_PREFIX_MISMATCH" if bad != "no_digest" else "needs --dataset-prefix-of-digest") in e, e
    finally:
        shutil.rmtree(data_root, ignore_errors=True)


def test_A3_4_key_prefix_reader_stops_after_n_records(tmp_path, monkeypatch):
    """_load_key_prefix parses records one at a time and keeps only (date, session): the record
    after n is never decoded (a broken record there is not noticed). Small chunks, split UTF-8."""
    monkeypatch.setattr(GR, "KEY_PREFIX_CHUNK", 5)
    rows = [{"date": f"2001-02-{i % 28 + 1:02d}", "session": "midé" if i % 2 else "evening",
             "draw": i} for i in range(40)]
    p = tmp_path / "d.json"
    text = json.dumps(rows, ensure_ascii=False, indent=1)
    p.write_text(text, encoding="utf-8")
    for n in (1, 7, 40, 41):
        assert GR._load_key_prefix(p, n) == [{"date": r["date"], "session": r["session"]} for r in rows[:n]]
    cut = text.index(json.dumps(rows[10]["date"]))          # break record 10 onwards
    p.write_text(text[:cut] + "{{{ not json", encoding="utf-8")
    assert len(GR._load_key_prefix(p, 9)) == 9              # never reads into record 10
    with pytest.raises(GR.ReservationError):
        GR._load_key_prefix(p, 11)
