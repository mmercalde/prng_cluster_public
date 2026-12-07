"""[s109p] Item 7 Lane 1, fix pass 3: s109z's attack-5 findings, fixed at the root.

ROOT (A4-1b/c, A5-1, A5-2a, A5-2b came back through the caller's in-memory dict): inside the gate
every governed value is read from the committed file AS LOADED (agents/walk_forward_gate.py
governed_config) or from declaration.json as the journal binds it (_bound_declaration), never from
a dict the caller passes. The only key a caller may still name through the dict is the calibration
seed (owner R7; DICT_FREE_KEYS), in run_calibration and calibration_for. One test per closed
dict-reading site (test_SITE_*), so a mutant that reopens one site is killed by its own test.

A5-2c: each calibration run is bound into the gate journal (CALIBRATION_RUN line with the
record's sha256); the first run and the governing run are read from it.
A5-3a: backup patch v4 (fixpass3_s109p/R1_tfm_state_backup_gate_state_v4.patch; block 2b taken
from its '+' lines): requests.jsonl is cut like the journal, and no other saved gate file names
the hash of a journal line past the cut.
A5-4b: the builder refuses DATASET_PAST_ORIGIN before it hashes --dataset.
A5-4c: in a gate try --dataset is always bound by sha256 through --dataset-prefix-of, which
defaults to the reserved dataset file.

Synthetic data only; no real draw value is read or printed. Every test points the WATCHER halt
file at an absent per-test path, so a host /tmp/agent_halt does not refuse.
"""
import hashlib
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
PATCH = REPO / "docs" / "drafts" / "item7_v1" / "fixpass3_s109p" / "R1_tfm_state_backup_gate_state_v4.patch"
SLICE_A_BLOCKS = [628, 628, 630, 628, 628, 628, 628, 628]


@pytest.fixture(autouse=True)
def _no_host_halt(monkeypatch, tmp_path):
    monkeypatch.setattr(IO, "AGENT_HALT_PATH", str(tmp_path / "no_agent_halt"))


def _jt(paths, t):
    return [r for r in B.journal(paths) if r.get("type") == t]


def _refused(fn, *a, **k):
    with pytest.raises(IO.GateError) as e:
        fn(*a, **k)
    return str(e.value)


def _not_as_loaded(msg, key=None):
    assert "CONFIG_NOT_AS_LOADED" in msg, msg
    if key is not None:
        assert key in msg, msg


def _planted(scen, kind="between_alphas"):
    s = scen()
    inc, ch = B._scenario_sets(kind, s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    return s


def _gate_result(s, decl):
    return json.loads((Path(s.paths.tries) / decl["slice"] / str(decl["try_index"]) /
                       "gate_result.json").read_text())


# ============================================================================ the root helper
def test_governed_config_returns_the_file_as_loaded_never_the_dict(scen):
    """governed_config refuses any key difference (named, value not shown), allows only
    DICT_FREE_KEYS through `keep`, and returns a dict loaded from the file."""
    s = scen()
    out = G.governed_config(s.cfg, where="t")
    assert out == G.load_gate_config(s.cfg_path) and out is not s.cfg
    msg = _refused(G.governed_config, dict(s.cfg, n_min=999), where="t")
    _not_as_loaded(msg, "n_min")
    assert "999" not in msg
    kept = G.governed_config(dict(s.cfg, calibration_seed=5), where="t",
                             keep=G.DICT_FREE_KEYS)
    assert kept["calibration_seed"] == 5
    _not_as_loaded(_refused(G.governed_config, dict(s.cfg, calibration_seed="5"),
                            where="t", keep=G.DICT_FREE_KEYS))
    _not_as_loaded(_refused(G.governed_config, s.cfg, where="t", keep=("n_min",)))
    assert G.DICT_FREE_KEYS == ("calibration_seed",)


# ============================================================================ declare_try / run_try
def test_SITE_declare_try_dict_refused(scen):
    s = scen()
    _not_as_loaded(_refused(G.declare_try, s.paths, dict(s.cfg, description="x"),
                            B.challenger_retrain(s.slice)), "description")
    assert not _jt(s.paths, "TRY_DECLARED")


def test_SITE_run_try_config_a_lax_named_config_ends_error(scen, root):
    """A5-1 route 2, config half: a lax NAMED config (equal to its own file) with the
    declaration as written: ERROR CONFIG_NOT_COMMITTED before any child; the sealed node alpha
    is the declared one."""
    s = _planted(scen)
    decl = G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    raw = json.loads(s.cfg_path.read_text())
    named = root / "named_lax.json"
    named.write_text(json.dumps(dict(raw, alpha=0.5, node_alpha=0.05), indent=1, sort_keys=True))
    lax = G.load_gate_config(named)
    res = G.run_try(s.paths, lax, decl)
    assert res["_verdict"] == "ERROR", res
    gr = _gate_result(s, decl)
    assert "CONFIG_NOT_COMMITTED" in gr["error"] and gr["children"] == [], gr
    assert gr["node_alpha"] == s.cfg["node_alpha"] != 0.05


def test_A5_1_lax_named_config_and_decl_dict_ends_error(scen, root):
    """s109z's exact route 2: lax named config plus dict(decl, config_sha256=<lax>, node 0.05)."""
    s = _planted(scen)
    decl = G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    raw = json.loads(s.cfg_path.read_text())
    named = root / "named_lax.json"
    named.write_text(json.dumps(dict(raw, alpha=0.5, node_alpha=0.05), indent=1, sort_keys=True))
    lax = G.load_gate_config(named)
    res = G.run_try(s.paths, lax, dict(decl, config_sha256=lax["_config_sha256"], node_alpha=0.05))
    assert res["_verdict"] == "ERROR" and _gate_result(s, decl)["children"] == [], res


@pytest.mark.parametrize("key,value,code", [("node_alpha", 0.05, "CONFIG_NOT_AS_LOADED"),
                                            ("note_x", 1, "DECLARATION_NOT_AS_WRITTEN"),
                                            ("challenger_settings", {}, "DECLARATION_NOT_AS_WRITTEN")])
def test_SITE_run_try_declaration_dict_must_be_the_bound_file(scen, key, value, code):
    """A5-1 route 1: dict(decl, node_alpha=0.05) under the committed config, or any other key
    changed: the caller's declaration dict differs from declaration.json as written; ERROR before
    any child, the key named and never its value; the sealed node alpha is the declared one."""
    s = _planted(scen)
    decl = G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    res = G.run_try(s.paths, s.cfg, dict(decl, **{key: value}))
    assert res["_verdict"] == "ERROR", res
    gr = _gate_result(s, decl)
    assert code in gr["error"] and key in gr["error"] and gr["children"] == [], gr
    assert "0.05" not in gr["error"]
    assert gr["node_alpha"] == s.cfg["node_alpha"] != 0.05


def test_C_run_try_secrets_come_from_the_caller(scen):
    """Control: the in-memory keys (_declaration_sha256, _child_token, _journal_seq) are the
    caller's and do not count as a difference; the try runs to a real verdict."""
    s = _planted(scen)
    decl = G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    assert {"_declaration_sha256", "_child_token", "_journal_seq"} <= set(decl)
    assert G.run_try(s.paths, s.cfg, decl)["_verdict"] != "ERROR"


def test_SITE_run_try_declaration_sha_must_be_the_journal_one(scen):
    """A declaration file rewritten after TRY_DECLARED, with the caller's _declaration_sha256 set
    to the new file's sha256: the journal's TRY_DECLARED line does not bind it; ERROR, no child."""
    s = _planted(scen)
    decl = G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    p = Path(s.paths.tries) / decl["slice"] / str(decl["try_index"]) / "declaration.json"
    body = json.loads(p.read_bytes())
    body["node_alpha"] = 0.05
    os.chmod(p, 0o644)
    new_sha = IO.atomic_write_json(p, body)
    res = G.run_try(s.paths, s.cfg, dict(decl, node_alpha=0.05, _declaration_sha256=new_sha))
    assert res["_verdict"] == "ERROR", res
    gr = _gate_result(s, decl)
    assert "journal's TRY_DECLARED line binds" in gr["error"] and gr["children"] == [], gr


def test_C_run_try_committed_runs(scen):
    """Control: the committed config and the declaration as returned run to a real verdict."""
    s = _planted(scen)
    decl = G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    assert G.run_try(s.paths, s.cfg, decl)["_verdict"] != "ERROR"


# ============================================================================ calibration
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
                "passed": passed, "_real_pools": kw.get("real_pools")}
    return fake


def _cal_env(root, monkeypatch, passing=(5, 6, 20261201, 777)):
    cpath, cfg = B.make_cfg(root, {"pass_test": "block_signflip"})
    paths = B.gpaths(cfg)
    monkeypatch.setattr(S, "calibrate", _fake_calibrate(set(passing)))
    return cpath, cfg, paths


def _cal_files(paths):
    d = Path(paths.root) / "calibration"
    return (sorted((d / "records").glob("*.json")) if (d / "records").is_dir() else [],
            (d / "runs.jsonl").is_file())


@pytest.mark.parametrize("key,value", [("calibration_real_arm_pools", "POOLS"),
                                       ("calibration_replicates", 10),
                                       ("calibration_scenarios", "SHORT"),
                                       ("node_alpha", 0.05)])
def test_SITE_run_calibration_dict_refused_and_nothing_journaled(root, monkeypatch, key, value):
    """A5-2a/A5-2b: pools, replicates, scenarios or a geometry key named through the dict on the
    committed file: CONFIG_NOT_AS_LOADED before any work, record, runs.jsonl line or journal line.
    The committed run then governs and passes."""
    cpath, cfg, paths = _cal_env(root, monkeypatch)
    if value == "POOLS":
        value = str(root / "my_pools.jsonl")
        Path(value).write_text(json.dumps({"arm": "incumbent", "block": 0, "pool": [1]}) + "\n")
    elif value == "SHORT":
        value = {"required": ["N0"], "report_only": []}
    _not_as_loaded(_refused(G.run_calibration, paths, dict(cfg, **{key: value}),
                            block_lengths=SLICE_A_BLOCKS), key)
    assert _cal_files(paths) == ([], False) and not _jt(paths, "CALIBRATION_RUN")
    rec = G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)
    assert rec.get("_real_pools") is None              # the pools are the file's (null)
    assert G.calibration_for(paths, cfg, SLICE_A_BLOCKS)["passed"] is True


def test_SITE_run_calibration_short_run_is_the_kwarg_and_judged_against_the_file(root, monkeypatch):
    """A shorter run is asked for with replicates= (CLI --replicates) and is never full; the
    committed full run is not then refused CALIBRATION_EXISTS (A5-2b: no burn)."""
    _, cfg, paths = _cal_env(root, monkeypatch)
    G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS, replicates=10)
    assert [r["full"] for r in _jt(paths, "CALIBRATION_RUN")] == [False]
    G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)
    assert [r["full"] for r in _jt(paths, "CALIBRATION_RUN")] == [False, True]
    assert G.calibration_for(paths, cfg, SLICE_A_BLOCKS)["passed"] is True
    _not_as_loaded(_refused(G.run_calibration, paths, cfg, block_lengths=[600] * 8, replicates=0))


def test_C_run_calibration_seed_through_the_dict_is_allowed(root, monkeypatch):
    """Control (owner R7): the seed may be named through the dict; it is fixed by the first run."""
    _, cfg, paths = _cal_env(root, monkeypatch)
    rec = G.run_calibration(paths, dict(cfg, calibration_seed=5), block_lengths=SLICE_A_BLOCKS)
    assert rec["seed"] == 5 and _jt(paths, "CALIBRATION_RUN")[0]["seed"] == 5


@pytest.mark.parametrize("key,value", [("calibration_replicates", 1),
                                       ("calibration_rule", "__other__"),
                                       ("description", "x")])
def test_SITE_calibration_for_dict_is_not_passed(root, monkeypatch, key, value):
    """A passing committed run; calibration_for under a dict that differs from the file in any
    key but the seed is not passed (fail closed), naming CONFIG_NOT_AS_LOADED."""
    _, cfg, paths = _cal_env(root, monkeypatch)
    G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)
    assert G.calibration_for(paths, cfg, SLICE_A_BLOCKS)["passed"] is True
    c = G.calibration_for(paths, dict(cfg, **{key: value}), SLICE_A_BLOCKS)
    assert c["passed"] is False and "CONFIG_NOT_AS_LOADED" in c["why"], c


def test_SITE_calibration_status_reads_the_basis_not_the_dict(root, monkeypatch):
    """U3's hook: the declared basis (k, draw space, node alpha, n_min, lambda) and pass_test are
    read from the declaration's geometry; a config dict that differs only in a basis key still
    counts (s99f4 X2-1), one that differs in another key does not."""
    _, cfg, paths = _cal_env(root, monkeypatch)
    G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)
    basis = {k: cfg[k] for k in S.CAL_BASIS_KEYS}
    geo = {"block_lengths": SLICE_A_BLOCKS, "pass_test": cfg["pass_test"], "calibration_basis": basis}
    ok = S.calibration_status(dict(cfg, primary_k=20), pass_test=cfg["pass_test"], geometry=geo)
    assert ok["passed"] is True, ok
    bad = S.calibration_status(dict(cfg, calibration_replicates=1), pass_test=cfg["pass_test"],
                               geometry=geo)
    assert bad["passed"] is False and "CONFIG_NOT_AS_LOADED" in bad["why"], bad


def test_SITE_calibration_for_basis_must_be_exactly_the_declared_keys(root, monkeypatch):
    _, cfg, paths = _cal_env(root, monkeypatch)
    G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)
    full = dict({k: cfg[k] for k in S.CAL_BASIS_KEYS}, pass_test=cfg["pass_test"])
    assert G.calibration_for(paths, cfg, SLICE_A_BLOCKS, basis=full)["passed"] is True
    c = G.calibration_for(paths, cfg, SLICE_A_BLOCKS, basis=dict(full, calibration_rule="x"))
    assert c["passed"] is False and "CONFIG_NOT_AS_LOADED" in c["why"], c


def test_SITE_calibration_status_declared_basis_after_a_config_edit(root, monkeypatch):
    """s99f4 X2-1 with a real file edit: calibrated at k=100, then the committed file is edited to
    k=20 and reloaded. The try's declared basis (k=100) still finds its record; the basis is never
    merged into the config dict (which would now be refused as not the file)."""
    cpath, cfg, paths = _cal_env(root, monkeypatch)
    G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)
    geo = {"block_lengths": SLICE_A_BLOCKS, "pass_test": cfg["pass_test"],
           "calibration_basis": {k: cfg[k] for k in S.CAL_BASIS_KEYS}}
    raw = json.loads(Path(cpath).read_text())
    Path(cpath).write_text(json.dumps(dict(raw, primary_k=20), indent=1, sort_keys=True))
    cfg20 = G.load_gate_config(cpath)
    ok = S.calibration_status(cfg20, pass_test=cfg["pass_test"], geometry=geo)
    assert ok["passed"] is True, ok


def test_SITE_check_promotion_calibration_dict_refused(root, monkeypatch):
    """promotion_requires_calibration named false through the dict does not skip the check."""
    _, cfg, paths = _cal_env(root, monkeypatch)
    assert cfg["promotion_requires_calibration"] is True
    decl = {"geometry": {"block_lengths": SLICE_A_BLOCKS}}
    msg = _refused(G.check_promotion_calibration, paths,
                   dict(cfg, promotion_requires_calibration=False), decl)
    _not_as_loaded(msg, "promotion_requires_calibration")


# ---------------------------------------------------------------------------- A5-2c
def _peeks(paths, cfg, seeds):
    for seed in seeds:
        G.run_calibration(paths, dict(cfg, calibration_seed=seed), block_lengths=SLICE_A_BLOCKS,
                          replicates=cfg["calibration_replicates"] - 1)


def _try_full(paths, c):
    try:
        G.run_calibration(paths, c, block_lengths=SLICE_A_BLOCKS)
        return None
    except IO.GateError as e:
        return str(e)


def test_A5_2c_each_run_is_a_journal_line_with_its_record_sha(root, monkeypatch):
    _, cfg, paths = _cal_env(root, monkeypatch)
    _peeks(paths, cfg, (cfg["calibration_seed"], 6))
    rec = G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)
    lines = _jt(paths, "CALIBRATION_RUN")
    assert [r["seed"] for r in lines] == [cfg["calibration_seed"], 6, cfg["calibration_seed"]]
    assert lines[-1]["record_sha256"] == rec["_sha256"] and lines[-1]["full"] is True
    recs = Path(paths.root) / "calibration" / "records"
    for r in lines:
        assert hashlib.sha256((recs / f"{r['record_sha256']}.json").read_bytes()).hexdigest() \
            == r["record_sha256"]


@pytest.mark.parametrize("tamper", ["delete_runs_jsonl", "move_777_line_first"])
def test_A5_2c_a_forged_earlier_record_never_lets_the_shopped_seed_count(root, monkeypatch, tamper):
    """s109z's route: peeks (config seed, 5, 6, 777), a forged copy of 777's record dated 2000
    and named by its own sha256, then runs.jsonl deleted or its 777 line moved first. The gate
    journal's first CALIBRATION_RUN names the config seed: 777 is refused and never counts."""
    _, cfg, paths = _cal_env(root, monkeypatch, passing=(777,))
    _peeks(paths, cfg, (cfg["calibration_seed"], 5, 6, 777))
    recs = Path(paths.root) / "calibration" / "records"
    r777 = next(json.loads(p.read_bytes()) for p in recs.glob("*.json")
                if json.loads(p.read_bytes()).get("seed") == 777)
    data = IO.canonical_bytes(dict(r777, created_utc="2000-01-01T00:00:00.000000Z"))
    (recs / f"{hashlib.sha256(data).hexdigest()}.json").write_bytes(data)
    rp = Path(paths.root) / "calibration" / "runs.jsonl"
    lines = rp.read_bytes().splitlines()
    if tamper == "delete_runs_jsonl":
        rp.unlink()
    else:
        rp.write_bytes(b"\n".join([lines[3]] + lines[:3]) + b"\n")
    c777 = dict(cfg, calibration_seed=777)
    why = _try_full(paths, c777)
    assert why is not None and "CALIBRATION_SEED_FIXED" in why and "gate journal" in why, why
    assert G.calibration_for(paths, c777, SLICE_A_BLOCKS)["passed"] is False


def test_A5_2c_journal_seed_governs_with_runs_and_records_agreeing(root, monkeypatch):
    """With nothing tampered, a seed other than the journal's first is refused, naming the gate
    journal; the journal's seed runs. Kills: not reading the seed from the journal."""
    _, cfg, paths = _cal_env(root, monkeypatch)
    _peeks(paths, cfg, (6,))
    why = _try_full(paths, cfg)
    assert why is not None and "gate journal seq" in why, why
    assert _try_full(paths, dict(cfg, calibration_seed=6)) is None


def test_A5_2c_runs_jsonl_moved_against_the_journal_fails_closed(root, monkeypatch):
    """runs.jsonl's first line no longer names the journal's first seed (777 moved first, no
    forged record): no seed counts, the honest one included, naming the change."""
    _, cfg, paths = _cal_env(root, monkeypatch)
    _peeks(paths, cfg, (cfg["calibration_seed"], 777))
    rp = Path(paths.root) / "calibration" / "runs.jsonl"
    lines = rp.read_bytes().splitlines()
    rp.write_bytes(b"\n".join([lines[1], lines[0]]) + b"\n")
    why = _try_full(paths, cfg)
    assert why is not None and "runs.jsonl was changed or a record was added" in why, why


def test_A5_2c_governing_run_survives_runs_jsonl_deletion(root, monkeypatch):
    """The governing run is the journal's: with runs.jsonl deleted after the full run, a rerun is
    still refused CALIBRATION_EXISTS and the run still counts."""
    _, cfg, paths = _cal_env(root, monkeypatch)
    G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)
    (Path(paths.root) / "calibration" / "runs.jsonl").unlink()
    why = _try_full(paths, cfg)
    assert why is not None and "CALIBRATION_EXISTS" in why, why
    assert G.calibration_for(paths, cfg, SLICE_A_BLOCKS)["passed"] is True


def test_A5_2c_a_run_not_bound_in_the_journal_never_counts(root, monkeypatch):
    """A full passing record and runs.jsonl line with NO CALIBRATION_RUN journal line (a run
    made elsewhere and copied in, or a hand-written line): calibration_for does not pass it."""
    _, cfg, paths = _cal_env(root, monkeypatch)
    real = IO.journal_append

    def drop_cal(p, rec):
        if rec.get("type") == "CALIBRATION_RUN":
            return rec
        return real(p, rec)
    monkeypatch.setattr(IO, "journal_append", drop_cal)
    G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)
    monkeypatch.setattr(IO, "journal_append", real)
    assert not _jt(paths, "CALIBRATION_RUN")
    c = G.calibration_for(paths, cfg, SLICE_A_BLOCKS)
    assert c["passed"] is False and "not bound in the gate journal" in c["why"], c


# ============================================================================ the other public writers
def test_SITE_sync_closed_slices_dict_refused(scen):
    s = scen()
    _not_as_loaded(_refused(G.sync_closed_slices, s.paths, dict(s.cfg, description="x")))


def test_SITE_seed_inspected_dict_refused(scen):
    s = scen()
    c = dict(s.cfg, inspected_seed={"source": "forged", "spans": [[0, 1]]})
    _not_as_loaded(_refused(G.seed_inspected, s.paths, c), "inspected_seed")
    assert not Path(s.paths.inspected).exists()


def test_SITE_reconcile_open_tries_dict_refused(scen):
    s = scen()
    _not_as_loaded(_refused(G.reconcile_open_tries, s.paths,
                            dict(s.cfg, journal_verdict_shape="continue_only_masked")),
                   "journal_verdict_shape")


def test_SITE_read_sealed_dict_refused_before_any_line(scen):
    s = scen()
    sl = dict(s.cfg["slices"])
    name = next(iter(sl))
    c = dict(s.cfg, slices=dict(sl, **{name: dict(sl[name], end=sl[name]["end"] + 1)}))
    _not_as_loaded(_refused(G.read_sealed, s.paths, c, name, reason="t"), "slices")
    assert not _jt(s.paths, "SLICE_EXPOSURE_READ")


def test_SITE_set_intake_state_dict_refused(scen):
    s = scen()
    c = dict(s.cfg, consumer=dict(s.cfg["consumer"], workspace_id="forged"))
    _not_as_loaded(_refused(G.set_intake_state, s.paths, c, "LIVE_INTAKE"), "consumer")
    assert not _jt(s.paths, "INTAKE_STATE")


def test_SITE_intake_poll_dict_refused(scen):
    s = scen()
    c = dict(s.cfg, intake_counted_labels=["forged"])
    _not_as_loaded(_refused(G.intake_poll, s.paths, c, B.loop_runs(s.cfg)), "intake_counted_labels")


def test_SITE_after_try_config_dict_refused(scen):
    s = _planted(scen)
    decl = G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    res = G.run_try(s.paths, s.cfg, decl)
    _not_as_loaded(_refused(G.after_try, s.paths, dict(s.cfg, retrain_cadence_draws=7), res, decl),
                   "retrain_cadence_draws")


def test_SITE_after_try_declaration_is_the_bound_file(scen):
    """A case R try handed to after_try as case S (the dict differs from declaration.json):
    refused DECLARATION_NOT_BOUND, nothing applied."""
    s = _planted(scen)
    decl = G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    res = G.run_try(s.paths, s.cfg, decl)
    msg = _refused(G.after_try, s.paths, s.cfg, res, dict(decl, case="S"))
    assert "DECLARATION_NOT_BOUND" in msg and "case" in msg, msg


def test_SITE_after_try_result_is_the_sealed_one(scen):
    """A try that did not PASS, handed to after_try with a result dict saying PASS: refused
    RESULT_NOT_BOUND (the verdict is read from TRY_ENDED + gate_result.json)."""
    s = _planted(scen)
    decl = G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    res = G.run_try(s.paths, s.cfg, decl)
    assert res["_verdict"] != "PASS"
    msg = _refused(G.after_try, s.paths, s.cfg, dict(res, _verdict="PASS"), decl)
    assert "RESULT_NOT_BOUND" in msg, msg
    assert not _jt(s.paths, "ENTITLEMENT") or all(
        r.get("state") != "standing" for r in _jt(s.paths, "ENTITLEMENT"))


def test_SITE_serve_dict_refused(scen, monkeypatch):
    """Refused before the instance lock and before U3's reconcile ever sees the dict."""
    s = scen()
    seen = []
    monkeypatch.setattr(IO, "instance_lock", lambda *a, **k: seen.append("lock"))
    _not_as_loaded(_refused(G.serve, s.paths, dict(s.cfg, c13_requests="on"), poll_seconds=0,
                            max_cycles=1), "c13_requests")
    assert seen == []


def test_SITE_test_once_dict_refused(scen, monkeypatch):
    """Refused before the instance lock is taken."""
    s = scen()
    seen = []
    monkeypatch.setattr(IO, "instance_lock", lambda *a, **k: seen.append("lock"))
    _not_as_loaded(_refused(G.test_once, s.paths, dict(s.cfg, description="x"),
                            B.challenger_retrain(s.slice)), "description")
    assert seen == [] and not _jt(s.paths, "TRY_DECLARED")


# ============================================================================ A5-3a (backup v4)
def _block_from_patch():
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
    exec(compile(_block_from_patch(), "patch_v4_block_2b", "exec"), g)
    return inc, exc


def _home(src_root, root, tag):
    home = root / f"home_{tag}"
    shutil.copytree(src_root, home / "tfm_gate_state", symlinks=True)
    return home


def _request_seen(paths, rid):
    with IO.journal_lock(paths, timeout_s=5):
        rec = IO.journal_append(paths, {"type": "REQUEST_SEEN", "request_id": rid,
                                        "request_sha256": hashlib.sha256(rid.encode()).hexdigest(),
                                        "class": "REPLAY", "kind": "retrain", "path": "/x",
                                        "created_at": None})
        IO.append_jsonl_fsync(paths.requests, rec)       # as intake_poll mirrors it
    return rec


@pytest.mark.parametrize("case", ["error", "insufficient"])
def test_A5_3a_requests_mirror_is_cut_like_the_journal(scen, root, case):
    """A REQUEST_SEEN before the try and one after its sealed TRY_ENDED (span OPEN). The saved
    requests.jsonl holds the first record only; no saved byte names the hash of any journal line
    from the cut on. Kills: saving requests.jsonl whole; an off-by-one in the kept seq."""
    s, _ = B._skip_case(scen, case)
    early = _request_seen(s.paths, "r_before")
    s.run()
    _request_seen(s.paths, "r_after")
    home = _home(s.paths.root, root, case)
    inc, exc = _run_block(home)
    live = (home / "tfm_gate_state" / "journal.jsonl").read_bytes().splitlines()
    k = next(i for i, ln in enumerate(live) if "skipped_draws" in json.loads(ln) or
             json.loads(ln).get("verdict", "x") != json.loads(ln).get("published", "x"))
    by = {d: Path(src) for src, d in inc}
    req = [json.loads(x) for x in by["gate_state/requests.jsonl"].read_bytes().splitlines()]
    assert [r["request_id"] for r in req] == ["r_before"] and req[0]["seq"] == early["seq"]
    secret = {hashlib.sha256(x).hexdigest().encode() for x in live[k:]}
    for d, src in by.items():
        b = src.read_bytes()
        assert not [h for h in secret if h in b], d
    assert any("requests mirror" in x[2] for x in exc), exc


def test_A5_3a_requests_view_drops_late_seq_and_cut_hashes(scen, root):
    """Each filter of the requests view on its own: a hand-written record past the cut with no
    hash in it, and a record inside the saved range that holds a cut hash, are both dropped."""
    s, _ = B._skip_case(scen, "error")
    s.run()
    live = Path(s.paths.journal).read_bytes().splitlines()
    k = next(i for i, ln in enumerate(live) if "skipped_draws" in json.loads(ln) or
             json.loads(ln).get("verdict", "x") != json.loads(ln).get("published", "x"))
    cut_sha = hashlib.sha256(live[k]).hexdigest()
    rq = Path(s.paths.requests)
    rq.write_text("\n".join(json.dumps(x) for x in (
        {"seq": 1, "request_id": "ok"},
        {"seq": k + 5, "request_id": "late_no_hash"},
        {"seq": 1, "request_id": "inside_with_hash", "note": cut_sha})) + "\n")
    inc, _ = _run_block(_home(s.paths.root, root, "craft"))
    by = {d: Path(src) for src, d in inc}
    ids = [json.loads(x)["request_id"] for x in by["gate_state/requests.jsonl"].read_bytes().splitlines()]
    assert ids == ["ok"], ids


def test_A5_3a_any_other_file_naming_a_cut_hash_is_withheld(scen, root):
    s, _ = B._skip_case(scen, "error")
    s.run()
    live = Path(s.paths.journal).read_bytes().splitlines()
    (Path(s.paths.root) / "notes.json").write_text(json.dumps(
        {"last_line": hashlib.sha256(live[-1]).hexdigest()}))
    (Path(s.paths.root) / "plain.json").write_text(json.dumps({"x": "0" * 64}))
    inc, exc = _run_block(_home(s.paths.root, root, "other"))
    dests = {d for _, d in inc}
    assert "gate_state/notes.json" not in dests and "gate_state/plain.json" in dests, dests
    assert any("names the hash of a journal line past the cut" in x[2] for x in exc), exc


def test_A5_3a_unparseable_journal_saves_no_request_record(root):
    st = root / "home_bad" / "tfm_gate_state"
    st.mkdir(parents=True)
    line = b'{"seq": 1, "type": "TRY_ENDED", "verdict": "FAIL"}'
    (st / "journal.jsonl").write_bytes(line + b"\n{not json\n")
    (st / "requests.jsonl").write_text(json.dumps({"seq": 2, "prev_sha256":
                                                   hashlib.sha256(line).hexdigest()}) + "\n")
    inc, exc = _run_block(root / "home_bad")
    by = {d: Path(src) for src, d in inc}
    assert "gate_state/journal.jsonl" not in by
    assert by.get("gate_state/requests.jsonl") is None or \
        by["gate_state/requests.jsonl"].read_bytes() == b"", by


def test_C_A5_3a_not_cut_saves_requests_unchanged(scen, root):
    """Control: closed span (PASS closes it) or no sealed line: requests.jsonl saved as it is."""
    s, _ = B._skip_case(scen, "clean")
    _request_seen(s.paths, "r1")
    home = _home(s.paths.root, root, "clean")
    live_journal = (home / "tfm_gate_state" / "journal.jsonl").read_bytes().splitlines()
    assert not [x for x in live_journal if "skipped_draws" in json.loads(x)]
    inc, _ = _run_block(home)
    by = {d: src for src, d in inc}
    assert by["gate_state/requests.jsonl"] == str(home / "tfm_gate_state" / "requests.jsonl")


# ============================================================================ A5-4b / A5-4c (builder)
def _bl():
    sys.path.insert(0, str(REPO / "scripts" / "diagnostics"))
    import e2e_build_run_copy as bl
    return bl


def _gate_try(env, monkeypatch, origin):
    A0, A1 = TR.A
    tok = "e" * 64
    gt = TR.fx.plant_declaration(env["state"], "A", 1, journal=True, child_token=tok,
                                 cuts=[A0, origin, A1])
    monkeypatch.setenv("WF_GATE_HOOK_CONTEXT", json.dumps({"gate_try": dict(gt, child_token=tok)}))
    return gt


def test_A5_4b_longer_dataset_refused_before_it_is_hashed(env, monkeypatch, tmp_path):
    A0, _ = TR.A
    origin = A0 + 20
    bl = _bl()
    gt = _gate_try(env, monkeypatch, origin)
    T = A0 - 10
    b = TR._builder_fixture(env, tmp_path, T, hold_end=origin)
    full = tmp_path / "ds_full.json"
    full.write_text(json.dumps(env["rows"]))
    b["ds"] = full
    hashed = []
    real = bl.sha256_file
    monkeypatch.setattr(bl, "sha256_file", lambda p: (hashed.append(str(p)), real(p))[1])
    data_root = REPO / "data" / f"s109p_4b_{os.getpid()}"
    try:
        rc, e = TR._run_builder(env, b, origin - T, data_root / "c", "--gate-try", json.dumps(gt),
                                "--holdout-end-index", str(origin))
    finally:
        shutil.rmtree(data_root, ignore_errors=True)
    assert rc != 0 and "DATASET_PAST_ORIGIN" in e and "file not hashed" in e, e
    assert str(full) not in hashed, hashed


def _forged_case(env, monkeypatch, tmp_path, change_draw, *extra):
    A0, _ = TR.A
    origin = A0 + 20
    gt = _gate_try(env, monkeypatch, origin)
    T = A0 - 10
    b = TR._builder_fixture(env, tmp_path, T, hold_end=origin)
    rows = [dict(r) for r in env["rows"][:origin]]
    if change_draw:
        rows[3] = dict(rows[3], draw=(rows[3]["draw"] + 1) % 1000)   # synthetic fixture rows
    p = tmp_path / "prefix.json"
    p.write_text(json.dumps(rows))
    draws = [r["draw"] for r in rows]
    (tmp_path / "ftrain.json").write_text(json.dumps(draws[:T]))
    (tmp_path / "fhold.json").write_text(json.dumps(draws[T:origin]))
    b = dict(b, ds=p, train=tmp_path / "ftrain.json", hold=tmp_path / "fhold.json")
    data_root = REPO / "data" / f"s109p_4c_{os.getpid()}_{int(change_draw)}"
    try:
        return TR._run_builder(env, b, origin - T, data_root / "c", "--gate-try", json.dumps(gt),
                               "--holdout-end-index", str(origin), *extra)
    finally:
        shutil.rmtree(data_root, ignore_errors=True)


def test_A5_4c_without_prefix_of_the_reserved_file_binds_by_sha(env, monkeypatch, tmp_path):
    """No --dataset-prefix-of in a gate try: --dataset is compared record by record with the
    reserved dataset file (bound by sha256); one changed draw is refused."""
    _bl()
    rc, e = _forged_case(env, monkeypatch, tmp_path, True)
    assert rc != 0 and "DATASET_PREFIX_MISMATCH" in e, e


def test_C_A5_4c_honest_prefix_without_prefix_of_builds(env, monkeypatch, tmp_path):
    _bl()
    rc, e = _forged_case(env, monkeypatch, tmp_path, False)
    assert rc == 0, e


def test_A5_4c_no_reserved_file_to_default_to_is_refused(env, monkeypatch, tmp_path):
    """With no reserved dataset file (reservation.dataset_path unset or not that sha256) the gate
    try's --dataset cannot be bound by sha256: DATASET_PREFIX_REQUIRED."""
    _bl()
    GRm = sys.modules["utils.gate_reservation"]
    monkeypatch.setattr(GRm, "_reserved_file", lambda res: None)
    rc, e = _forged_case(env, monkeypatch, tmp_path, False)
    assert rc != 0 and "DATASET_PREFIX_REQUIRED" in e, e
