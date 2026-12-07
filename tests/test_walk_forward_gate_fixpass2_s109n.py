"""[s109n] Item 7 Lane 1 fix pass 2: s109y's attack-4 findings
(docs/drafts/item7_v1/ATTACK4_ITEM7_FIXPASS_20261205.md in s109y's folder).

A4-1b/c F5: declare_try and run_try use the config DICT; F5 checks the FILE. Now the file's bytes
     must be the bytes the dict was loaded from (the same bytes require_committed_config compared),
     and the dict must equal that file as loaded (agents/walk_forward_gate._require_config_in_use,
     _require_dict_is_file).
A4-2a/b F5: run_calibration runs only under the committed config file (and the bytes it was
     loaded from); a named config is refused before any work or journal line.
A4-2c R7: the seed-fixing first run is also read from the write-once calibration/records/ (the
     earliest record per geometry); runs.jsonl and records must agree, else no seed counts.
A4-3a/b 3q-3: backup patch v3 (fixpass2_s109n/R1_..._v3.patch, block 2b taken from its '+'
     lines): while a try's SPAN is open with a sealed verdict, the journal is saved only up to
     the line before it, journal.head* is not saved, journal_torn/ is never saved; closure is
     keyed by span, as the gate keys it.
A4-4b R12: in a gate try the builder decodes at most `origin` records of --dataset
     (gate_reservation.load_records_capped) and refuses a longer file without parsing past it.
A4-4c: --dataset-prefix-of is bound by sha256 only (the try's declared dataset or the reserved
     one), never by (date, session) keys.
A4-2d (seed shopping on outcome-equal geometries): was NOT fixed (owner choice) and recorded by a
     strict xfail; [s109r] owner ruling 2026-12-06 (a) is now built and that test passes.

Synthetic data only; no real draw value is read or printed. Every test points the WATCHER halt file
at an absent per-test path, so a host /tmp/agent_halt does not refuse.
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
GR = sys.modules["utils.gate_reservation"]
PATCH = REPO / "docs" / "drafts" / "item7_v1" / "fixpass2_s109n" / "R1_tfm_state_backup_gate_state_v3.patch"
SLICE_A_BLOCKS = [628, 628, 630, 628, 628, 628, 628, 628]


@pytest.fixture(autouse=True)
def _no_host_halt(monkeypatch, tmp_path):
    monkeypatch.setattr(IO, "AGENT_HALT_PATH", str(tmp_path / "no_agent_halt"))


def _declared(paths):
    return [r for r in B.journal(paths) if r.get("type") == "TRY_DECLARED"]


def _write(p, raw):
    p.write_text(json.dumps(raw, indent=1, sort_keys=True))
    return p


# ============================================================================ A4-1b/c (F5)
def _lax(raw):
    return dict(raw, alpha=0.5, node_alpha=0.05)       # loader rule node_alpha = alpha / try_budget


def test_A4_1b_file_made_committed_after_a_lax_load_refuses_before_any_journal_line(scen, root):
    """A process loaded a lax named file; the file is then given the committed bytes. The F5
    file check passes, but the dict in use is not that file: CONFIG_NOT_AS_LOADED, nothing
    journaled. Reloading the (now committed) file declares. Kills: no sha check of the loaded
    bytes."""
    s = scen()
    raw = json.loads(s.cfg_path.read_text())
    named = _write(root / "lax.json", _lax(raw))
    cfg2 = G.load_gate_config(named)
    assert cfg2["node_alpha"] == 0.05
    named.write_bytes(s.cfg_path.read_bytes())
    with pytest.raises(IO.GateError) as e:
        G.declare_try(s.paths, cfg2, B.challenger_retrain(s.slice))
    assert "CONFIG_NOT_AS_LOADED" in str(e.value) and "sha256" in str(e.value), e.value
    assert not _declared(s.paths)
    cfg3 = G.load_gate_config(named)                         # control: reloaded, declares
    assert isinstance(G.declare_try(s.paths, cfg3, B.challenger_retrain(s.slice)), dict)


@pytest.mark.parametrize("change", ["alpha", "int_as_float", "text", "extra_key", "missing_key"])
def test_A4_1c_dict_other_than_its_file_refuses_before_any_journal_line(scen, root, change):
    """A dict that keeps the committed _config_path / _config_sha256 but differs in any key (a
    value, a type, an added or a missing key) is refused CONFIG_NOT_AS_LOADED naming the key,
    never its value. Kills: comparing only the file; plain == instead of canonical JSON."""
    s = scen()
    c = dict(s.cfg)
    key = {"alpha": "node_alpha", "int_as_float": "calibration_replicates", "text": "description",
           "extra_key": "zz_extra", "missing_key": "apply"}[change]
    if change == "alpha":
        c.update(_lax({}))
    elif change == "int_as_float":
        c[key] = float(c[key])
        assert c[key] == s.cfg[key]                        # equal under ==, not as JSON
    elif change == "text":
        c[key] = str(c[key]) + "x"
    elif change == "extra_key":
        c[key] = 1
    else:
        del c[key]
    with pytest.raises(IO.GateError) as e:
        G.declare_try(s.paths, c, B.challenger_retrain(s.slice))
    msg = str(e.value)
    assert "CONFIG_NOT_AS_LOADED" in msg and key in msg, msg
    assert "0.05" not in msg
    assert not _declared(s.paths)


def test_A4_1_checked_bytes_must_be_the_bytes_the_dict_was_loaded_from(scen, monkeypatch):
    """require_committed_config returns the sha256 of the bytes it compared (one read); when that
    is not the dict's _config_sha256 (the file changed between load and check), declare_try
    refuses even if a later read matches. Kills: ignoring the checked sha256."""
    s = scen()
    real = GR.require_committed_config
    monkeypatch.setattr(GR, "require_committed_config",
                        lambda p: dict(real(p), config_sha256="0" * 64))
    with pytest.raises(IO.GateError) as e:
        G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    assert "CONFIG_NOT_AS_LOADED" in str(e.value) and "000000000000" in str(e.value), e.value
    assert not _declared(s.paths)


def test_A4_1_returned_sha256_is_of_the_bytes_compared(scen, monkeypatch):
    """require_committed_config returns the sha256 of the very bytes whose keys it compared (the
    named file is read once and parsed from those bytes). Kills: hashing another read, or
    returning a fixed value."""
    s = scen()
    seen = []
    real = GR._raw_config_object

    def spy(p, data=None):
        if data is not None:
            seen.append(hashlib.sha256(data).hexdigest())
        return real(p, data)
    monkeypatch.setattr(GR, "_raw_config_object", spy)
    r = GR.require_committed_config(Path(s.cfg_path))
    assert seen == [r["config_sha256"]] == [G.sha256_file(s.cfg_path)], (seen, r["config_sha256"])


def _planted(scen):
    s = scen()
    inc, ch = B._scenario_sets("between_alphas", s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    return s


@pytest.mark.parametrize("how", ["dict", "file_rewritten", "declared_under_other"])
def test_A4_1_run_try_under_a_config_other_than_declared_ends_error_before_any_child(scen, root, how):
    """run_try checks again: the try's declared config_sha256 is the dict's, the file is still
    those bytes, and the dict is the file as loaded. Otherwise the try ends ERROR before any child
    runs (gate_result children []). Kills: no check in run_try."""
    s = _planted(scen)
    decl = G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    c = s.cfg
    if how == "dict":
        c = dict(s.cfg, **_lax({}))
    elif how == "file_rewritten":
        s.cfg_path.write_text(json.dumps(json.loads(s.cfg_path.read_text()), indent=3))
    else:
        decl = dict(decl, config_sha256="1" * 64)
    res = G.run_try(s.paths, c, decl)
    assert res["_verdict"] == "ERROR", res
    gr = json.loads((Path(s.paths.tries) / decl["slice"] / str(decl["try_index"]) /
                     "gate_result.json").read_text())
    assert "CONFIG_NOT_AS_LOADED" in gr["error"] and gr["children"] == [], gr


def test_A4_1_control_committed_config_runs(scen):
    """Control: the committed config as loaded declares and runs to a real verdict (between_alphas
    data FAIL at the committed node alpha)."""
    s = _planted(scen)
    decl = G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    res = G.run_try(s.paths, s.cfg, decl)
    assert res["_verdict"] != "ERROR", res


# ============================================================================ A4-2a/b (F5 in calibration)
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


def _cal_env(root, monkeypatch, passing=(5, 6, 20261201, 777)):
    cpath, cfg = B.make_cfg(root, {"pass_test": "block_signflip"})
    paths = B.gpaths(cfg)
    monkeypatch.setattr(S, "calibrate", _fake_calibrate(set(passing)))
    return cpath, cfg, paths


def _cal(paths):
    d = Path(paths.root) / "calibration"
    runs = d / "runs.jsonl"
    return ([json.loads(x) for x in runs.read_text().splitlines()] if runs.is_file() else [],
            sorted((d / "records").glob("*.json")) if (d / "records").is_dir() else [])


@pytest.mark.parametrize("key,value", [("calibration_real_arm_pools", "POOLS"),
                                       ("calibration_replicates", 10),
                                       ("n_min", 999),
                                       ("description", "another text")])
def test_A4_2ab_named_config_calibration_is_refused_and_journals_nothing(root, monkeypatch, key, value):
    """A calibration under a named config (another pools file, fewer replicates, an outcome-equal
    n_min twin, even another description) is refused CONFIG_NOT_COMMITTED before any work: no
    runs.jsonl line, no record. The committed config then calibrates and governs (not
    CALIBRATION_EXISTS). Kills: no F5 check in run_calibration."""
    cpath, cfg, paths = _cal_env(root, monkeypatch)
    if value == "POOLS":
        value = str(root / "my_pools.jsonl")
        Path(value).write_text(json.dumps({"arm": "incumbent", "block": 0, "pool": list(range(100))}) + "\n")
    raw = json.loads(Path(cpath).read_text())
    named = G.load_gate_config(_write(root / f"named_{key}.json", dict(raw, **{key: value})))
    with pytest.raises(IO.GateError) as e:
        G.run_calibration(paths, named, block_lengths=SLICE_A_BLOCKS)
    assert "CONFIG_NOT_COMMITTED" in str(e.value) and key in str(e.value), e.value
    assert _cal(paths) == ([], [])
    rec = G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)
    assert rec["config_sha256"] == cfg["_config_sha256"]
    assert G.calibration_for(paths, cfg, SLICE_A_BLOCKS)["passed"] is True


def test_A4_2_calibration_file_made_committed_after_load_is_refused(root, monkeypatch):
    """The A4-1b swap in calibration: a named file with 10 replicates loaded, then given the
    committed bytes. Refused CONFIG_NOT_AS_LOADED; nothing journaled. Kills: F5 on the file only."""
    cpath, cfg, paths = _cal_env(root, monkeypatch)
    raw = json.loads(Path(cpath).read_text())
    named = _write(root / "named10.json", dict(raw, calibration_replicates=10))
    c10 = G.load_gate_config(named)
    named.write_bytes(Path(cpath).read_bytes())
    with pytest.raises(IO.GateError) as e:
        G.run_calibration(paths, c10, block_lengths=SLICE_A_BLOCKS)
    assert "CONFIG_NOT_AS_LOADED" in str(e.value), e.value
    assert _cal(paths) == ([], [])


def test_A4_2_control_committed_file_with_a_seed_named_in_the_dict_still_runs(root, monkeypatch):
    """Control (owner R7 evidence route): the committed file, with a seed or replicate count named
    through the dict / argument, still runs a short calibration; it fixes the seed."""
    _, cfg, paths = _cal_env(root, monkeypatch)
    G.run_calibration(paths, dict(cfg, calibration_seed=5), block_lengths=SLICE_A_BLOCKS,
                      replicates=cfg["calibration_replicates"] - 1)
    runs, recs = _cal(paths)
    assert [r["seed"] for r in runs] == [5] and len(recs) == 1


def _reason(e):
    return getattr(e, "reason", None) or getattr(e, "code", None)


def test_A4_2d_open_twin_geometry_through_the_dict_is_not_seed_fixing(root, monkeypatch):
    """[s109r] Was a strict xfail (A4-2d an owner choice). OWNER RULING 2026-12-06 07:17, option
    (a): the first calibration run in a state folder, of any geometry, fixes calibration_seed for
    every later geometry there. The dict route (`dict(cfg, n_min=999)`) is refused
    CONFIG_NOT_AS_LOADED with nothing written (s109p root rule). An owner commit of another n_min
    (the committed file rewritten: a twin geometry) is now seed-fixing: its first run fixes the
    folder seed, later twins with other seeds are refused CALIBRATION_SEED_FIXED, and back under
    the committed n_min the shopped seed 777 is refused and never counts."""
    cpath, cfg, paths = _cal_env(root, monkeypatch, passing=(777,))
    with pytest.raises(IO.GateError) as e:
        G.run_calibration(paths, dict(cfg, n_min=999, calibration_seed=777),
                          block_lengths=SLICE_A_BLOCKS)
    assert _reason(e.value) == "CONFIG_NOT_AS_LOADED" and _cal(paths) == ([], [])
    raw = json.loads(cpath.read_text())
    codes = []
    for n_min, seed in ((999, 20261201), (998, 5), (997, 6), (996, 777)):
        twin = G.load_gate_config(_write(cpath, dict(raw, n_min=n_min)))     # owner commit
        try:
            G.run_calibration(paths, dict(twin, calibration_seed=seed), block_lengths=SLICE_A_BLOCKS)
            codes.append(None)
        except IO.GateError as e:
            codes.append(_reason(e))
    assert codes == [None] + ["CALIBRATION_SEED_FIXED"] * 3
    cfg = G.load_gate_config(_write(cpath, raw))                               # committed again
    c777 = dict(cfg, calibration_seed=777)
    with pytest.raises(IO.GateError) as e:
        G.run_calibration(paths, c777, block_lengths=SLICE_A_BLOCKS)
    assert _reason(e.value) == "CALIBRATION_SEED_FIXED"
    assert G.calibration_for(paths, c777, SLICE_A_BLOCKS)["passed"] is False
    assert [r["seed"] for r in _cal(paths)[0]] == [20261201]


# ============================================================================ A4-2c (R7, records)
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


@pytest.mark.parametrize("tamper", ["delete_runs_jsonl", "second_runs_file", "move_777_line_first",
                                    "drop_first_line"])
def test_A4_2c_runs_jsonl_tamper_does_not_choose_the_first_run(root, monkeypatch, tamper):
    """Short peeks with the config seed, 6 and 777 (each leaves a write-once record). Whatever
    is done to runs.jsonl, seed 777 never governs: deleting it or starting a new file leaves the
    earliest record (the config seed) fixing the seed; moving or dropping a line makes runs.jsonl
    and the records disagree, and then no seed counts (fail closed). Kills: fixing the seed from
    runs.jsonl only; ignoring a disagreement."""
    _, cfg, paths = _cal_env(root, monkeypatch)
    _peeks(paths, cfg, (cfg["calibration_seed"], 6, 777))
    rp = Path(paths.root) / "calibration" / "runs.jsonl"
    lines = rp.read_bytes().splitlines()
    if tamper == "delete_runs_jsonl":
        rp.unlink()
    elif tamper == "second_runs_file":
        os.replace(rp, rp.with_name("runs.jsonl.old"))
    elif tamper == "move_777_line_first":
        rp.write_bytes(b"\n".join([lines[2]] + lines[:2]) + b"\n")
    else:
        rp.write_bytes(b"\n".join(lines[1:]) + b"\n")
    c777 = dict(cfg, calibration_seed=777)
    why = _try_full(paths, c777)
    assert why is not None and "CALIBRATION_SEED_FIXED" in why, why
    assert G.calibration_for(paths, c777, SLICE_A_BLOCKS)["passed"] is False
    honest = _try_full(paths, cfg)
    if tamper in ("delete_runs_jsonl", "second_runs_file"):
        assert honest is None, honest                     # the earliest record's seed still runs
        assert G.calibration_for(paths, cfg, SLICE_A_BLOCKS)["passed"] is True
    else:
        assert honest is not None and "runs.jsonl was changed" in honest, honest


def test_A4_2c_a_record_not_named_by_its_sha256_lets_no_seed_through(root, monkeypatch):
    """A file in calibration/records/ whose bytes do not hash to its name (or do not parse) is a
    problem: no seed counts until the owner resolves it. Kills: skipping bad record files."""
    _, cfg, paths = _cal_env(root, monkeypatch)
    _peeks(paths, cfg, (cfg["calibration_seed"],))
    d = Path(paths.root) / "calibration" / "records"
    (d / ("a" * 64 + ".json")).write_text("{}")
    why = _try_full(paths, cfg)
    assert why is not None and "not named by its own sha256" in why, why
    (d / ("a" * 64 + ".json")).unlink()
    (d / "torn.json").write_text("{not json")
    why = _try_full(paths, cfg)
    assert why is not None and "does not read as JSON" in why, why


def test_A4_2c_two_records_at_the_same_earliest_time_with_two_seeds_fail_closed(root, monkeypatch):
    """Two records for the geometry with the same created_utc and different seeds: which run was
    first cannot be told, so no seed counts. Kills: picking one of the tied records."""
    _, cfg, paths = _cal_env(root, monkeypatch)
    monkeypatch.setattr(G, "utc_now", lambda: "2026-12-06T00:00:00.000000Z")
    _peeks(paths, cfg, (cfg["calibration_seed"], 6))
    (Path(paths.root) / "calibration" / "runs.jsonl").unlink()
    why = _try_full(paths, cfg)
    assert why is not None and "share the earliest time" in why, why


def test_A4_2c_control_other_geometry_and_empty_state_are_free(root, monkeypatch):
    """Control: with no run and no record a geometry takes the config seed. [s109r] Was also "a
    record of another geometry fixes nothing here"; owner ruling 2026-12-06 (a) reverses that:
    the first run in the state folder, of any geometry, fixes the seed for every geometry."""
    _, cfg, paths = _cal_env(root, monkeypatch)
    assert G._seed_fixed_mismatch(paths, "0" * 64, cfg["calibration_seed"]) is None   # empty
    other = SLICE_A_BLOCKS[:-1] + [629]
    G.run_calibration(paths, dict(cfg, calibration_seed=6), block_lengths=other,
                      replicates=cfg["calibration_replicates"] - 1)
    assert "CALIBRATION_SEED_FIXED" in _try_full(paths, cfg)
    assert G.calibration_for(paths, cfg, SLICE_A_BLOCKS)["passed"] is False
    assert _try_full(paths, dict(cfg, calibration_seed=6)) is None
    assert G.calibration_for(paths, dict(cfg, calibration_seed=6), SLICE_A_BLOCKS)["passed"] is True


# ============================================================================ A4-3a/b (backup v3)
def _block_from_patch():
    """The 2b block as the v3 patch adds it ('+' lines of the first hunk, from '# 2b.')."""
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
    exec(compile(_block_from_patch(), "patch_v3_block_2b", "exec"), g)
    return inc, exc


def _home(src_root, root, tag):
    home = root / f"home_{tag}"
    shutil.copytree(src_root, home / "tfm_gate_state", symlinks=True)
    return home


def _dests(inc):
    return sorted(d for _, d in inc)


def _journal_src(inc):
    js = [Path(s) for s, d in inc if d == os.path.join("gate_state", "journal.jsonl")]
    assert len(js) == 1, inc
    return js[0]


def _first_sealed(lines):
    for i, ln in enumerate(lines):
        o = json.loads(ln)
        if "skipped_draws" in o or ("verdict" in o and o["verdict"] != o.get("published", "WITHHELD")):
            return i
    return None


@pytest.mark.parametrize("case", ["error", "insufficient"])
def test_A4_3a_saved_files_name_no_hash_of_a_sealed_line(scen, root, case):
    """Brief shape, try ended ERROR / INSUFFICIENT, span OPEN. The saved journal is exactly the
    live lines before the first sealed line; no journal.head file is saved; and no saved byte
    holds the sha256 of the sealed line or of any later line (the chain and head cannot be used
    to test guesses). Kills: saving journal.head; keeping lines after the cut; rewriting the
    sealed line in place."""
    s, _ = B._skip_case(scen, case)
    s.run()
    home = _home(s.paths.root, root, case)
    inc, exc = _run_block(home)
    live = (home / "tfm_gate_state" / "journal.jsonl").read_bytes().splitlines()
    k = _first_sealed(live)
    assert k is not None and json.loads(live[k])["type"] == "TRY_ENDED"
    src = _journal_src(inc)
    assert str(src).startswith(str(home / ".cache" / "work" / "gate_journal_view")), src
    assert src.read_bytes() == b"".join(x + b"\n" for x in live[:k])
    assert not [d for d in _dests(inc) if os.path.basename(d).startswith("journal.head")], _dests(inc)
    secret = {hashlib.sha256(x).hexdigest().encode() for x in live[k:]}
    for sp, d in inc:
        b = Path(sp).read_bytes()
        assert not [h for h in secret if h in b], d
    assert any("saved only up to" in x[2] for x in exc), exc


def test_A4_3a_closed_span_saves_journal_and_head_unchanged(scen, root):
    """Control: a span closed by a PASS releases its lines; the live journal and its head are
    saved as they are (the chain verifies). Kills: always cutting."""
    s, _ = B._skip_case(scen, "clean")
    s.run()
    home = _home(s.paths.root, root, "closed")
    inc, exc = _run_block(home)
    assert _journal_src(inc) == home / "tfm_gate_state" / "journal.jsonl"
    assert "gate_state/journal.head.json" in _dests(inc)
    assert not any("saved only up to" in x[2] for x in exc)


def test_A4_3a_masked_shape_saves_journal_and_head_unchanged(scen, root):
    """Control: the masked shape journals published verdicts only; nothing is cut."""
    s, _ = B._skip_case(scen, "error", B.MASKED)
    s.run()
    home = _home(s.paths.root, root, "masked")
    inc, exc = _run_block(home)
    assert _journal_src(inc) == home / "tfm_gate_state" / "journal.jsonl"
    assert "gate_state/journal.head.json" in _dests(inc)


def _plant_lines(root, lines):
    _, cfg = B.make_cfg(root, {})
    paths = B.gpaths(cfg)
    for rec in lines:
        with IO.journal_lock(paths, timeout_s=5):
            IO.journal_append(paths, rec)
    return paths


def _decl(sl, i, span, tag):
    return {"type": "TRY_DECLARED", "slice": sl, "try_index": i, "span": span,
            "declaration_sha256": tag * 64, "reuse_node_id": f"n{tag}", "node_alpha": 0.005,
            "request_id": None}


def _ended(sl, i, verdict, published, state, span=None, count=1):
    r = {"type": "TRY_ENDED", "slice": sl, "try_index": i, "verdict": verdict, "published": published,
         "gate_result_sha256": "9" * 64, "slice_state": state, "decision_id": None,
         "skipped_draws": {"count": count, "blocks": []}}
    if span is not None:
        r["span"] = span
    return r


def test_A4_3b_a_slice_name_reused_for_a_new_span_is_open(root):
    """Name A closed by a PASS on span X; name A given to span Y, where a try ends ERROR (OPEN in
    the gate). The backup keys closure by span: the Y line is sealed and the journal is cut
    before it. Kills: closure by slice name."""
    X, Y = [4402, 5602], [5602, 6802]
    paths = _plant_lines(root, [_decl("A", 1, X, "1"), _ended("A", 1, "PASS", "PASS", "CLOSED", X, 0),
                                _decl("A", 1, Y, "3"), _ended("A", 1, "ERROR", "CONTINUE", "OPEN", Y)])
    home = _home(paths.root, root, "reuse")
    inc, _ = _run_block(home)
    live = (home / "tfm_gate_state" / "journal.jsonl").read_bytes().splitlines()
    assert _journal_src(inc).read_bytes() == b"".join(x + b"\n" for x in live[:3])
    assert "gate_state/journal.head.json" not in _dests(inc)


def test_A4_3a_lines_after_the_sealed_line_are_not_saved(root):
    """A sealed ERROR on an open span, followed by more lines (a next try declared; its line
    carries the sealed line's sha256 as prev_sha256). The view is the lines BEFORE the sealed one
    only: no later line, and no saved byte holds the sealed line's sha256. Kills: dropping only
    the sealed line and keeping the rest."""
    X = [4402, 5602]
    paths = _plant_lines(root, [_decl("A", 1, X, "1"), _ended("A", 1, "ERROR", "CONTINUE", "OPEN", X),
                                _decl("A", 2, X, "2")])
    home = _home(paths.root, root, "after")
    inc, _ = _run_block(home)
    live = (home / "tfm_gate_state" / "journal.jsonl").read_bytes().splitlines()
    assert len(live) == 3
    assert _journal_src(inc).read_bytes() == live[0] + b"\n"
    h1 = hashlib.sha256(live[1]).hexdigest().encode()
    assert h1 in live[2]                                   # the chain names the sealed line
    for sp, d in inc:
        assert h1 not in Path(sp).read_bytes(), d


def test_A4_3b_span_from_the_latest_declaration_and_unknown_span_is_open(root):
    """A TRY_ENDED without its own span takes the span of the latest TRY_DECLARED before it for
    the same (slice, try): here X (closed) for try 1 -> released and kept. A TRY_ENDED whose
    span cannot be found is open (fail closed): cut there."""
    X = [4402, 5602]
    paths = _plant_lines(root, [_decl("A", 1, X, "1"), _ended("A", 1, "FAIL", "CONTINUE", "OPEN"),
                                _decl("A", 2, X, "2"), _ended("A", 2, "PASS", "PASS", "CLOSED", X, 0),
                                _ended("Z", 9, "ERROR", "CONTINUE", "OPEN")])
    home = _home(paths.root, root, "spans")
    inc, _ = _run_block(home)
    live = (home / "tfm_gate_state" / "journal.jsonl").read_bytes().splitlines()
    assert _journal_src(inc).read_bytes() == b"".join(x + b"\n" for x in live[:4])


def test_A4_3_torn_bytes_and_refused_heads_are_not_saved(scen, root):
    """journal_torn/ (bytes of a crashed append; can be a sealed TRY_ENDED) is never saved, open
    or closed; journal.head.json.refused.<time> is withheld with the head while the journal is
    cut. Kills: saving journal_torn; withholding only journal.head.json."""
    s, _ = B._skip_case(scen, "error")
    s.run()
    home = _home(s.paths.root, root, "torn")
    gs = home / "tfm_gate_state"
    (gs / "journal_torn").mkdir()
    (gs / "journal_torn" / "20261206T000000Z.bin").write_bytes(b'{"type":"TRY_ENDED","verdict":"ERROR"')
    shutil.copy2(gs / "journal.head.json", gs / "journal.head.json.refused.20261206T000000Z")
    inc, exc = _run_block(home)
    d = _dests(inc)
    assert not [x for x in d if "journal_torn" in x or "journal.head" in x], d


def test_A4_3_torn_bytes_not_saved_when_closed(scen, root):
    """journal_torn/ is withheld also when every span is closed."""
    s2, _ = B._skip_case(scen, "clean")
    s2.run()
    home2 = _home(s2.paths.root, root, "torn_closed")
    (home2 / "tfm_gate_state" / "journal_torn").mkdir()
    (home2 / "tfm_gate_state" / "journal_torn" / "x.bin").write_bytes(b"{}")
    inc2, _ = _run_block(home2)
    assert not [x for x in _dests(inc2) if "journal_torn" in x]
    assert "gate_state/journal.head.json" in _dests(inc2)


def test_A4_3_unparseable_journal_withholds_journal_and_head(root):
    """A journal that does not parse: neither it nor its head is saved."""
    gs = root / "home_bad" / "tfm_gate_state"
    gs.mkdir(parents=True)
    (gs / "journal.jsonl").write_text(json.dumps({"type": "TRY_DECLARED"}) + "\n{torn")
    (gs / "journal.head.json").write_text(json.dumps({"line_sha256": "a" * 64, "seq": 1}))
    inc, exc = _run_block(root / "home_bad")
    assert not [d for d in _dests(inc) if "journal" in d], _dests(inc)
    assert any("does not parse" in x[2] for x in exc), exc


# ============================================================================ A4-4b (R12)
def _rows_file(p, rows, tail=b""):
    p.write_bytes(json.dumps(rows).encode()[:-1] + tail if tail else json.dumps(rows).encode())
    return p


def test_A4_4b_capped_reader_never_decodes_record_n(tmp_path):
    """load_records_capped(p, n) decodes records 0..n-1 and looks only at the next character:
    a malformed record n (bytes that would not parse) is never decoded. Kills: decoding one record
    more; reading a non-list whole."""
    rows = [{"date": "2001-01-01", "session": "evening", "draw": 1},
            {"date": "2001-01-01", "session": "midday", "draw": 2}]
    p = _rows_file(tmp_path / "bad_tail.json", rows, b', {"date": NOT JSON ...')
    got, more = GR.load_records_capped(p, 2)
    assert got == rows and more is True
    assert GR.load_records_capped(_rows_file(tmp_path / "exact.json", rows), 2) == (rows, False)
    assert GR.load_records_capped(tmp_path / "exact.json", 3) == (rows, False)
    assert GR.load_records_capped(_rows_file(tmp_path / "e.json", []), 0) == ([], False)
    assert GR.load_records_capped(tmp_path / "exact.json", 0) == ([], True)
    (tmp_path / "obj.json").write_text(json.dumps({"draws": rows}))
    with pytest.raises(GR.ReservationError) as e:
        GR.load_records_capped(tmp_path / "obj.json", 1)
    assert e.value.code == "KEY_MAP_UNVERIFIED"


def _bl():
    sys.path.insert(0, str(REPO / "scripts" / "diagnostics"))
    import e2e_build_run_copy as bl
    return bl


def _gate_try(env, monkeypatch, decl_dataset_sha=None):
    """A journal-declared gate try on slice A (origin A0+20), its token in the hook context. With
    decl_dataset_sha the declaration also names a dataset {sha256} (what the gate writes)."""
    tok = "e" * 64
    A0, A1 = TR.A
    origin = A0 + 20
    if decl_dataset_sha is None:
        gt = TR.fx.plant_declaration(env["state"], "A", 1, journal=True, child_token=tok,
                                     cuts=[A0, origin, A1])
    else:
        d = env["state"] / "tries" / "A" / "1"
        d.mkdir(parents=True, exist_ok=True)
        p = d / "declaration.json"
        p.write_text(json.dumps({"schema": "tfm.gate.declaration.v1", "slice": "A", "try_index": 1,
                                 "span": [A0, A1], "geometry": {"cuts": [A0, origin, A1]},
                                 "dataset": {"path": "x", "sha256": decl_dataset_sha}},
                                sort_keys=True))
        gt = {"slice": "A", "try_index": 1, "declaration_sha256": TR.fx.sha256_file(p)}
        TR.fx.journal_append(env["state"], {
            "type": "TRY_DECLARED", "slice": "A", "try_index": 1,
            "declaration_sha256": gt["declaration_sha256"], "reuse_node_id": "A/try1",
            "node_alpha": 0.005, "request_id": None,
            "child_token_sha256": hashlib.sha256(tok.encode("ascii")).hexdigest()})
    monkeypatch.setenv("WF_GATE_HOOK_CONTEXT", json.dumps({"gate_try": dict(gt, child_token=tok)}))
    return gt, origin, A0 - 10


def _build(env, tmp_path, gt, origin, T, tag, *extra, ds=None, hold_flag=True):
    b = TR._builder_fixture(env, tmp_path, T, hold_end=origin)
    if ds is not None:
        b["ds"] = ds
    data_root = REPO / "data" / f"s109n_{tag}_{os.getpid()}"
    args = ["--gate-try", json.dumps(gt)] + (["--holdout-end-index", str(origin)] if hold_flag else [])
    try:
        return TR._run_builder(env, b, origin - T, data_root / "c", *args, *extra)
    finally:
        shutil.rmtree(data_root, ignore_errors=True)


def test_A4_4b_longer_dataset_refused_without_parsing_past_the_origin(env, monkeypatch, tmp_path):
    """Handed the whole reserved file in a gate try, the builder refuses DATASET_PAST_ORIGIN and
    no reader decoded a record at or after the origin (load_dataset returned <= origin rows; the
    capped reader was asked for <= origin). Kills: load_dataset reading the file whole first."""
    bl, GRm = _bl(), GR
    gt, origin, T = _gate_try(env, monkeypatch)
    loaded, capped = [], []
    real_ld, real_rp = bl.load_dataset, GRm._records_prefix
    monkeypatch.setattr(bl, "load_dataset", lambda p: (loaded.append(len(r := real_ld(p))), r)[1])
    monkeypatch.setattr(GRm, "_records_prefix", lambda p, n, keys_only=True, probe_more=False:
                        (capped.append(n), real_rp(p, n, keys_only, probe_more))[1])
    rc, e = _build(env, tmp_path, gt, origin, T, "r12b", ds=env["ds"])
    assert rc != 0 and "DATASET_PAST_ORIGIN" in e and "were not read" in e, e
    assert loaded and max(loaded) <= origin and capped and max(capped) <= origin, (loaded, capped)


def test_A4_4b_gate_try_without_origin_is_refused_before_reading(env, monkeypatch, tmp_path):
    """A gate try with no --holdout-end-index is refused before --dataset is read at all."""
    bl = _bl()
    gt, origin, T = _gate_try(env, monkeypatch)
    loaded = []
    real_ld = bl.load_dataset
    monkeypatch.setattr(bl, "load_dataset", lambda p: (loaded.append(1), real_ld(p))[1])
    rc, e = _build(env, tmp_path, gt, origin, T, "r12c", ds=env["ds"], hold_flag=False)
    assert rc != 0 and "needs --holdout-end-index" in e and not loaded, e


def test_A4_4b_control_prefix_builds_and_cap_is_reset(env, monkeypatch, tmp_path):
    """Control: the prefix file (origin rows) builds in a gate try; afterwards load_dataset reads
    a whole file again (the cap is per call of main)."""
    bl = _bl()
    gt, origin, T = _gate_try(env, monkeypatch)
    rc, e = _build(env, tmp_path, gt, origin, T, "r12d")
    assert rc == 0, e
    assert bl._GATE_ROW_CAP is None and len(bl.load_dataset(env["ds"])) == len(env["rows"])


# ============================================================================ A4-4c (sha256 only)
def _prefix_of(path):
    return ("--dataset-prefix-of", str(path), "--dataset-prefix-of-digest",
            hashlib.sha256(Path(path).read_bytes()).hexdigest())


def test_A4_4c_same_keys_other_draw_is_refused(env, monkeypatch, tmp_path):
    """A --dataset-prefix-of with the reserved keys and first rows but one other draw value in
    the tail binds as key_prefix under sha_or_key_prefix; the builder refuses it: bound by
    sha256 only. Kills: binding --dataset-prefix-of through check_dataset alone."""
    gt, origin, T = _gate_try(env, monkeypatch)
    rows = [dict(r) for r in env["rows"]]
    rows[-1]["draw"] = (rows[-1]["draw"] + 1) % 1000          # synthetic fixture rows only
    forged = tmp_path / "forged.json"
    forged.write_text(json.dumps(rows))
    rc, e = _build(env, tmp_path, gt, origin, T, "r12e", *_prefix_of(forged))
    assert rc != 0 and "DATASET_PREFIX_MISMATCH" in e and "sha256 only" in e, e
    rc, e = _build(env, tmp_path, gt, origin, T, "r12f", *_prefix_of(env["ds"]))
    assert rc == 0, e                                          # control: the reserved file


def test_A4_4c_the_declared_dataset_is_admitted_by_its_sha256(env, monkeypatch, tmp_path):
    """The gate may declare a newer dataset (the reserved one plus later records; it binds as
    key_prefix). Its sha256, named by the declaration, admits it; a file with the same keys and
    another draw value is still refused. Kills: admitting only the reserved sha256 (a declared
    append would be refused) or not reading the declaration."""
    rows2 = TR.fx.make_rows(len(env["rows"]) + 4)
    assert rows2[:len(env["rows"])] == env["rows"]
    newer = tmp_path / "newer.json"
    newer.write_text(json.dumps(rows2))
    nsha = hashlib.sha256(newer.read_bytes()).hexdigest()
    gt, origin, T = _gate_try(env, monkeypatch, decl_dataset_sha=nsha)
    rc, e = _build(env, tmp_path, gt, origin, T, "r12g", *_prefix_of(newer))
    assert rc == 0, e
    rows3 = [dict(r) for r in rows2]
    rows3[-1]["draw"] = (rows3[-1]["draw"] + 1) % 1000
    forged = tmp_path / "newer_forged.json"
    forged.write_text(json.dumps(rows3))
    rc, e = _build(env, tmp_path, gt, origin, T, "r12h", *_prefix_of(forged))
    assert rc != 0 and "sha256 only" in e, e
