"""s109y attack 4 on item 7 Lane 1: narrow re-attack of the s109e fix pass (A3-1..A3-4).

Each test named test_A4_* asserts the CORRECT behaviour, so it FAILS when the fix has a gap
(that failure is the finding). test_C4_* are controls: they assert what holds and PASS.

Run from the tree root with (all paths inside the tree):
  WF_GATE_BLIND_ROOT=<tree>/tmp/blind TMPDIR=<tree>/tmp/tt \
  S106X_PATCHED_BACKUP=<tree>/tmp/r1v2/bin/tfm_state_backup.sh \
  python -m pytest -p no:cacheprovider --basetemp=<tree>/tmp/pt tests/attack4_item7/test_attack4.py

Real gate code with the blind suite's child doubles and synthetic data. No real draw value is read
or printed.
"""
import copy
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "tests" / "attack3_item7"))
from test_walk_forward_gate_blind import root, scen  # noqa: F401,E402  fixtures only
import test_walk_forward_gate_blind as B  # noqa: E402
import test_attack3 as A3  # noqa: E402

G = B.wfg()
IO = B.io()
S = G.gstats
SLICE_A_BLOCKS = A3.SLICE_A_BLOCKS


def _code(e):
    return getattr(e, "code", None) or getattr(e, "reason", None) or type(e).__name__


def _declared(paths):
    return [r for r in B.journal(paths) if r.get("type") == "TRY_DECLARED"]


# ============================================================================ A3-1 variants (F5)
def _mutations(v):
    """Changes of one value that a named config could carry (type changes included)."""
    out = []
    if isinstance(v, bool):
        out += [("flip", not v), ("as_int", int(v)), ("as_str", str(v).lower())]
    elif isinstance(v, int):
        out += [("plus1", v + 1), ("as_float", float(v)), ("as_str", str(v))]
    elif isinstance(v, float):
        out += [("times2", v * 2), ("as_str", repr(v)), ("nudge", v + 1e-15)]
    elif isinstance(v, str):
        out += [("append", v + "x"), ("as_list", [v])]
    elif v is None:
        out += [("as_str", "x"), ("as_false", False), ("as_zero", 0)]
    elif isinstance(v, list):
        out += [("extra", v + [v[0]] if v else ["x"]), ("as_dict", {"x": v})]
        if len(v) > 1:
            out.append(("reversed", list(reversed(v))))
        elif v:
            out.append(("emptied", []))
        if v and isinstance(v[0], list):
            inner = copy.deepcopy(v)
            inner[0] = inner[0] + [0]
            out.append(("nested_list", inner))
    elif isinstance(v, dict):
        if v:
            k0 = sorted(v)[0]
            for name, nv in _mutations(v[k0])[:2]:
                d = copy.deepcopy(v)
                d[k0] = nv
                out.append((f"nested_{k0}_{name}", d))
        d = copy.deepcopy(v)
        d["zz_extra"] = 1
        out.append(("extra_key", d))
    return out


def _shipped_keys():
    return sorted(json.loads((REPO / "configs" / "walk_forward_gate.json").read_text()))


@pytest.mark.parametrize("key", _shipped_keys())
def test_A4_1a_every_committed_key_and_type_change_refuses_before_declaring(scen, root, key):
    """Owner F5. For EVERY top-level key of the committed config, every value change (nested
    leaves, extra keys, 1000 vs 1000.0 vs '1000', 0.5 vs '0.5', true vs 1, null vs 0/false) in a
    named config must be refused before any TRY_DECLARED line (by the loader or by declare_try)."""
    s = scen()
    raw0 = json.loads(s.cfg_path.read_text())
    if key not in raw0:
        pytest.skip(f"{key} not in the scenario config")
    declared, codes, reached = [], set(), 0
    for name, nv in _mutations(raw0[key]):
        raw = copy.deepcopy(raw0)
        raw[key] = nv
        named = root / f"named_{key}_{name}.json"
        named.write_text(json.dumps(raw, indent=1, sort_keys=True))
        try:
            cfg2 = G.load_gate_config(named)
        except Exception:                                    # noqa: BLE001  loader refused: fine
            codes.add("loader")
            continue
        reached += 1
        before = len(_declared(s.paths))
        try:
            G.declare_try(s.paths, cfg2, B.challenger_retrain(s.slice))
            declared.append((name, "DECLARED"))
        except Exception as e:                               # noqa: BLE001
            if len(_declared(s.paths)) != before:
                declared.append((name, f"journal line then {_code(e)}"))
            else:
                codes.add(_code(e))
    print(f"\nKEY {key}: {reached} reached declare_try; refusals {sorted(codes)}")
    assert not declared, f"key {key!r}: {declared}"


def _lax_named(s, root):
    raw = json.loads(s.cfg_path.read_text())
    raw["alpha"], raw["node_alpha"] = 0.5, 0.05      # loader rule node_alpha = alpha / try_budget
    named = root / "named_lax.json"
    named.write_text(json.dumps(raw, indent=1, sort_keys=True))
    return named


def test_A4_1b_config_file_swapped_back_after_load_runs_a_lax_try(scen, root):
    """Owner F5 / s109e A3-1. declare_try compares the FILE at cfg['_config_path'] with the
    committed file (agents/walk_forward_gate.py:644-648), but every other line of declare_try and
    run_try uses the in-memory cfg. A gate process that loaded a lax named config (alpha 0.5,
    node_alpha 0.05), e.g. a long-running `--serve --config named.json`, whose file is later made
    equal to the committed bytes, declares and runs lax tries: the check reads the file, the try
    uses the dict. The blind G16 'between_alphas' data FAIL at the committed node alpha."""
    s = scen()
    inc, ch = B._scenario_sets("between_alphas", s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    named = _lax_named(s, root)
    cfg2 = G.load_gate_config(named)                  # the process loads the lax file
    assert cfg2["node_alpha"] == 0.05
    named.write_bytes(s.cfg_path.read_bytes())        # later: the file now equals the committed one
    try:
        decl = G.declare_try(s.paths, cfg2, B.challenger_retrain(s.slice))
    except IO.GateError:
        return
    res = G.run_try(s.paths, cfg2, decl)
    pytest.fail(f"in-memory lax config (node_alpha {cfg2['node_alpha']}, _config_sha256 "
                f"{cfg2['_config_sha256'][:12]} != file now {G.sha256_file(named)[:12]}) declared "
                f"and ran try {decl['try_index']}: TRY_DECLARED node_alpha {decl['node_alpha']}, verdict "
                f"{res['_verdict']}, published {res['published']}")


def test_A4_1c_in_memory_dict_with_committed_path_runs_a_lax_try(scen, root):
    """Same root cause as A4-1b, API form: a cfg dict that names the committed path but carries
    another alpha is never compared (only the file is)."""
    s = scen()
    inc, ch = B._scenario_sets("between_alphas", s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    cfg3 = dict(s.cfg, alpha=0.5, node_alpha=0.05)
    try:
        decl = G.declare_try(s.paths, cfg3, B.challenger_retrain(s.slice))
    except IO.GateError:
        return
    res = G.run_try(s.paths, cfg3, decl)
    pytest.fail(f"cfg dict (committed _config_path, node_alpha 0.05) declared and ran try "
                f"{decl['try_index']}: verdict {res['_verdict']}, published {res['published']}")


# ============================================================================ calibration under a named config
def _named_cfg(root, cfg_path, **changes):
    raw = json.loads(Path(cfg_path).read_text())
    raw.update(changes)
    p = root / f"named_cal_{'_'.join(sorted(changes))}.json"
    p.write_text(json.dumps(raw, indent=1, sort_keys=True))
    return G.load_gate_config(p)


def test_A4_2a_calibration_made_under_a_named_config_counts_for_the_committed_one(root, monkeypatch):
    """Owner F5/F1/R7. `--calibrate --config named.json` (scripts/walk_forward_gate.py:146, :193)
    is not checked against the committed config (run_calibration has no require_committed_config,
    agents/walk_forward_gate.py:1580-1643). The committed config names calibration_real_arm_pools
    null, so under it a calibration cannot run at all (real_arm_regenerated required:
    CALIBRATION_MISSING). A named config that names a pools file of its own runs, is journaled
    in the shared state's calibration/runs.jsonl with the committed seed and replicates, governs
    the geometry, and calibration_for under the COMMITTED config counts it (it never compares the
    record's config_sha256). Statistics stubbed (all pass) as in s106x's A3-2 test."""
    cpath, cfg = B.make_cfg(root, {"pass_test": "block_signflip"})
    paths = B.gpaths(cfg)
    monkeypatch.setattr(S, "calibrate", A3._fake_calibrate_factory(cfg["calibration_seed"]))
    pools = root / "my_pools.jsonl"
    pools.write_text(json.dumps({"arm": "incumbent", "block": 0, "pool": list(range(100))}) + "\n")
    named = _named_cfg(root, cpath, calibration_real_arm_pools=str(pools))
    assert named["_config_sha256"] != cfg["_config_sha256"]
    try:
        G.run_calibration(paths, named, block_lengths=SLICE_A_BLOCKS)
    except IO.GateError:
        return
    cal = G.calibration_for(paths, cfg, SLICE_A_BLOCKS)
    assert cal["passed"] is not True, (
        f"a calibration run under a non-committed config (calibration_real_arm_pools changed, "
        f"config_sha256 {named['_config_sha256'][:12]} != committed {cfg['_config_sha256'][:12]}) "
        f"governs and counts under the committed config: calibration_for = {cal}")


def test_A4_2b_named_config_with_few_replicates_burns_the_geometry(root, monkeypatch):
    """A named config with calibration_replicates 10 makes a 10-replicate run journaled `full: true`
    (judged against the named config, :1622, :1638). It governs the committed geometry for good:
    the committed full run is refused CALIBRATION_EXISTS and calibration_for never passes."""
    cpath, cfg = B.make_cfg(root, {"pass_test": "block_signflip"})
    paths = B.gpaths(cfg)
    monkeypatch.setattr(S, "calibrate", A3._fake_calibrate_factory(cfg["calibration_seed"]))
    named = _named_cfg(root, cpath, calibration_replicates=10)
    try:
        G.run_calibration(paths, named, block_lengths=SLICE_A_BLOCKS)
    except IO.GateError:
        return
    code = None
    try:
        G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)
    except IO.GateError as e:
        code = _code(e)
    cal = G.calibration_for(paths, cfg, SLICE_A_BLOCKS)
    pytest.fail(f"a 10-replicate run under a named config governs the committed geometry: the "
                f"committed 20000-replicate run then gives {code}, calibration_for passed "
                f"{cal['passed']} ({cal.get('why')})")


# ============================================================================ A3-2 variants (R7)
def _peek(paths, cfg, seeds, reps):
    for seed in seeds:
        G.run_calibration(paths, dict(cfg, calibration_seed=seed), block_lengths=SLICE_A_BLOCKS,
                          replicates=reps)


def _runs_path(paths):
    return Path(paths.root) / "calibration" / "runs.jsonl"


def _shopped_counts(paths, cfg):
    shopped = dict(cfg, calibration_seed=777)
    refused = None
    try:
        G.run_calibration(paths, shopped, block_lengths=SLICE_A_BLOCKS)
    except IO.GateError as e:
        refused = _code(e)
    return refused, G.calibration_for(paths, shopped, SLICE_A_BLOCKS)


@pytest.mark.parametrize("tamper", ["delete_runs_jsonl", "move_777_line_first", "second_runs_file"])
def test_A4_2c_seed_fixing_lives_only_in_runs_jsonl(root, monkeypatch, tamper):
    """s109e A3-2 fixes the seed from the FIRST line of calibration/runs.jsonl. That file has no
    hash chain or head mark (unlike journal.jsonl), and the write-once records in
    calibration/records/ are not consulted. Deleting it, or moving one line, after cheap short
    peeks (seeds 20261201, 5, 6, 777; only 777 passes) lets the shopped seed 777 govern and pass."""
    _, cfg = B.make_cfg(root, {"pass_test": "block_signflip"})
    paths = B.gpaths(cfg)
    monkeypatch.setattr(S, "calibrate", A3._fake_calibrate_factory(777))
    _peek(paths, cfg, (20261201, 5, 6, 777), cfg["calibration_replicates"] - 1)
    rp = _runs_path(paths)
    lines = rp.read_bytes().splitlines()
    recs_dir = rp.parent / "records"
    n_records = len(list(recs_dir.glob("*.json")))
    if tamper == "delete_runs_jsonl":
        rp.unlink()
    elif tamper == "move_777_line_first":
        rp.write_bytes(b"\n".join([lines[3]] + lines[:3]) + b"\n")
    else:                                   # the old file kept aside, a new one started
        os.replace(rp, rp.with_name("runs.jsonl.old"))
    refused, cal = _shopped_counts(paths, cfg)
    assert refused is not None or cal["passed"] is False, (
        f"after 4 short peeks ({n_records} write-once records kept in calibration/records/) and "
        f"tamper '{tamper}' of calibration/runs.jsonl, the shopped seed 777 governs and passes: "
        f"{cal}")


def test_A4_2d_peek_on_an_outcome_equal_geometry_is_not_seed_fixing(root, monkeypatch):
    """s109e A3-2 keys the fixed seed by geometry_sha256, which includes n_min
    (agents/walk_forward_gate_stats.py:356-363). For block_signflip at slice A (5026 draws) n_min
    enters decide only as `n < n_min` (:251), so n_min 999 and 1000 give the same verdict on
    every replicate of a seed (control C4-2d below, real statistics). Seeds peeked at FULL
    replicates under n_min 999 (a named config: calibrate is not F5-checked) are journaled in the
    same runs.jsonl but fix nothing for the n_min-1000 geometry; the shopped seed then governs."""
    cpath, cfg = B.make_cfg(root, {"pass_test": "block_signflip"})
    paths = B.gpaths(cfg)
    monkeypatch.setattr(S, "calibrate", A3._fake_calibrate_factory(777))
    for n_min, seed in ((999, 20261201), (998, 5), (997, 6), (996, 777)):   # one twin per peek
        twin = _named_cfg(root, cpath, n_min=n_min)
        G.run_calibration(paths, dict(twin, calibration_seed=seed), block_lengths=SLICE_A_BLOCKS)
    runs = [json.loads(x) for x in _runs_path(paths).read_text().splitlines()]
    refused, cal = _shopped_counts(paths, cfg)
    assert refused is not None or cal["passed"] is False, (
        f"{len(runs)} full runs with seeds {[r['seed'] for r in runs]} on the n_min-999 twin "
        f"geometry (same verdicts per seed) are in runs.jsonl; the shopped seed 777 still governs "
        f"and passes on the committed geometry: {cal}")


def test_C4_2d_n_min_999_and_1000_give_the_same_verdict_per_replicate():
    """Control for A4-2d, real statistics (no stub): same seed, 60 replicates of N0 and
    one_true_leg_paired at slice A geometry; per-replicate verdicts equal for n_min 996..1000."""
    for name in ("N0", "one_true_leg_paired"):
        got = {}
        for n_min in (996, 997, 998, 999, 1000):
            vs = []

            def dfn(*a, **kw):
                v = S.decide(*a, **kw)
                vs.append((v["verdict"], v.get("p_paired"), v.get("p_chance_signflip")))
                return v
            r = S.run_scenario(name, block_lengths=SLICE_A_BLOCKS, k=100, draw_space=1000,
                               pass_test="block_signflip", node_alpha=0.005, n_min=n_min,
                               lam_rule={"rule": "fixed", "value": 0.5}, replicates=60, seed=4242,
                               decide_fn=dfn)
            got[n_min] = (vs, r["false_pass"])
        assert all(got[m] == got[1000] for m in (996, 997, 998, 999)), name


# ============================================================================ A3-3 variants (3q-3)
def _block_run(home):
    inc, exc = A3._run_block(home)
    return inc, exc


def _home_from(paths, root, tag):
    home = root / f"home_{tag}"
    shutil.copytree(paths.root, home / "tfm_gate_state", symlinks=True)
    return home


def _saved(inc, home):
    by = {d: s for s, d in inc}
    view = Path(by["gate_state/journal.jsonl"]).read_bytes().splitlines()
    head_key = [d for d in by if d.startswith("gate_state/journal.head")]
    head = json.loads(Path(by[head_key[0]]).read_bytes()) if head_key else None
    return by, view, head


def _attach_blocks(view, s):
    """What the attacker reads from the SAVED declaration.json files: the declared origins."""
    out = []
    for ln in view:
        o = json.loads(ln)
        if o.get("type") == "TRY_ENDED":
            o["_blocks"] = [(x["origin"], [x["b_i"], x["b_next"]]) for x in s.origins]
        out.append(o)
    return out


@pytest.mark.skipif(not A3.PATCHED, reason="S106X_PATCHED_BACKUP not set")
@pytest.mark.parametrize("case", ["error", "insufficient"])
def test_A4_3a_saved_view_lets_the_sealed_verdict_be_recovered_from_the_hash_chain(scen, root, case):
    """Owner 3q-3; v2 patch block 2b. The view replaces verdict by published and drops
    skipped_draws, but keeps every other line byte for byte and saves journal.head. Each journal
    line carries prev_sha256 = sha256 of the previous line (agents/walk_forward_gate_io.py:649-650)
    and journal.head the last line's sha256 (:586-588), so the original TRY_ENDED line's hash is in
    the backup. Lines are canonical (sorted keys, no spaces), so the three sealed verdicts can be
    tried: the FAIL guess is ruled out, and for ERROR the exact verdict and counter are found."""
    s, _ = B._skip_case(scen, case)
    s.run()
    home = _home_from(s.paths, root, case)
    inc, _ = _block_run(home)
    by, view, head = _saved(inc, home)
    assert by["gate_state/journal.jsonl"] != str(home / "tfm_gate_state" / "journal.jsonl"), \
        "precondition: the view (not the live journal) was saved"
    recs = _attach_blocks(view, s)
    got = []
    for i, o in enumerate(recs):
        if o.get("type") != "TRY_ENDED" or "skipped_draws" in o:
            continue                          # a rewritten line has no counter under "brief"
        target = json.loads(view[i + 1])["prev_sha256"] if i + 1 < len(view) else head["line_sha256"]
        o2 = {k: v for k, v in o.items() if k != "_blocks"}
        not_fail = not any(hashlib.sha256(IO.canonical_bytes(dict(o2, verdict="FAIL", skipped_draws=sk))
                                          ).hexdigest() == target
                           for sk in (None, {"count": 0, "blocks": []}))
        got.append({"try_index": o2.get("try_index"), "saved_verdict": o2.get("verdict"),
                    "not_FAIL_proven": not_fail,
                    "recovered": _recover_with_blocks(dict(o2, _blocks=o["_blocks"]), target)})
    files = sorted(by)
    leaked = [g for g in got if g["not_FAIL_proven"] or g["recovered"]]
    assert not leaked, (f"case {case}, slice OPEN: from the backup alone (files saved: {files}) "
                        f"{leaked}")


def _recover_with_blocks(o, target):
    blocks = o.pop("_blocks")
    for v in ("FAIL", "INSUFFICIENT", "ERROR"):
        for sk in (None, {"count": 0, "blocks": []}):
            if hashlib.sha256(IO.canonical_bytes(dict(o, verdict=v, skipped_draws=sk))).hexdigest() == target:
                return (v, sk)
        for oi, blk in blocks:
            for c in range(1, 701):
                sk = {"count": c, "blocks": [{"origin": oi, "block": blk, "count": c}]}
                if hashlib.sha256(IO.canonical_bytes(dict(o, verdict=v, skipped_draws=sk))).hexdigest() == target:
                    return (v, sk)
    return None


@pytest.mark.skipif(not A3.PATCHED, reason="S106X_PATCHED_BACKUP not set")
def test_C4_3a_control_a_FAIL_is_confirmed_by_the_same_hash(scen, root):
    """Control for A4-3a: on a real FAIL try (blind 'null' data) the FAIL guess with the zero
    counter matches the chained hash, so the backup tells a FAIL apart from an ERROR."""
    s = scen()
    inc, ch = B._scenario_sets("null", s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    err, ended, gr = s.run()
    assert err is None and ended[-1]["verdict"] == "FAIL" and ended[-1]["slice_state"] == "OPEN"
    home = _home_from(s.paths, root, "fail")
    inc_, _ = _block_run(home)
    by, view, head = _saved(inc_, home)
    idx = [i for i, ln in enumerate(view) if json.loads(ln).get("type") == "TRY_ENDED"][-1]
    o = json.loads(view[idx])
    assert o["verdict"] == "CONTINUE" and "skipped_draws" not in o      # the view did mask it
    target = json.loads(view[idx + 1])["prev_sha256"] if idx + 1 < len(view) else head["line_sha256"]
    o["_blocks"] = []
    assert _recover_with_blocks(o, target) is not None and \
        _recover_with_blocks(dict(o, _blocks=[]), target)[0] == "FAIL"


@pytest.mark.skipif(not A3.PATCHED, reason="S106X_PATCHED_BACKUP not set")
def test_A4_3b_reused_slice_name_is_treated_as_closed_by_the_backup(root):
    """The gate keys closure by SPAN (agents/walk_forward_gate.py:425-470, _slice_view); the v2
    block keys it by slice NAME (`closed = {o.get('slice') ...}`). Slice 'A' closed by a PASS on
    span X; the owner later gives the name 'A' to a new, disjoint span Y (the gate allows it: a new
    span has no first declaration, _check_slice_open :536-572). Tries on Y end ERROR / INSUFFICIENT
    with the slice OPEN in the gate, but the backup sees 'A' as closed and saves the subtype."""
    _, cfg = B.make_cfg(root, {})
    paths = B.gpaths(cfg)
    X, Y = [4402, 5602], [5602, 6802]

    def plant(rec):
        with IO.journal_lock(paths, timeout_s=5):
            return IO.journal_append(paths, rec)
    plant({"type": "TRY_DECLARED", "slice": "A", "try_index": 1, "span": X,
           "declaration_sha256": "1" * 64, "reuse_node_id": "n1", "node_alpha": cfg["node_alpha"],
           "request_id": None})
    plant({"type": "TRY_ENDED", "slice": "A", "try_index": 1, "verdict": "PASS", "published": "PASS",
           "gate_result_sha256": "2" * 64, "slice_state": "CLOSED", "span": X, "decision_id": "d1",
           "skipped_draws": {"count": 0, "blocks": []}})
    plant({"type": "TRY_DECLARED", "slice": "A", "try_index": 1, "span": Y,
           "declaration_sha256": "3" * 64, "reuse_node_id": "n2", "node_alpha": cfg["node_alpha"],
           "request_id": None})
    plant({"type": "TRY_ENDED", "slice": "A", "try_index": 1, "verdict": "ERROR",
           "published": "CONTINUE", "gate_result_sha256": "4" * 64, "slice_state": "OPEN", "span": Y,
           "decision_id": None, "skipped_draws": {"count": 1, "blocks": []}})
    cfg_y = dict(cfg, slices=dict(cfg["slices"], A={"start": Y[0], "end": Y[1], "state": "active"}))
    v = G._check_slice_open(cfg_y, B.journal(paths), "A")          # the gate: span Y open, no refusal
    assert v["state"] == "OPEN", v["state"]
    home = _home_from(paths, root, "reuse")
    inc, _ = _block_run(home)
    leaked = A3._saved_subtype(home, inc)
    leaked = [x for x in leaked if x[2] in ("ERROR", "INSUFFICIENT", "FAIL")]
    assert not leaked, f"slice A span {Y} OPEN in the gate; the backup saved {leaked}"


@pytest.mark.skipif(not A3.PATCHED, reason="S106X_PATCHED_BACKUP not set")
@pytest.mark.parametrize("case", ["error", "insufficient"])
def test_C4_3c_saved_file_list_and_other_files_carry_no_subtype(scen, root, case):
    """Control: the backup's actual file list (names only) under the committed shape; no saved
    file other than through the chain (A4-3a) carries the subtype words or the counter."""
    s, _ = B._skip_case(scen, case)
    s.run()
    home = _home_from(s.paths, root, case + "_list")
    inc, exc = _block_run(home)
    dests = sorted(d for _, d in inc)
    print(f"\nSAVED_FILES[{case}]: {dests}")
    print(f"EXCLUDED[{case}]: {[x[2][:60] for x in exc]}")
    for src, d in inc:
        b = Path(src).read_bytes()
        for w in (b'"ERROR"', b'"INSUFFICIENT"', b'"FAIL"', b"skipped_draws", b"ERROR", b"INSUFFICIENT"):
            assert w not in b, (d, w)
    assert not any("gate_result" in d or "grade" in d or "wf.log" in d for d in dests)


# ============================================================================ A3-4 variants (R12)
import test_gate_reservation as TR  # noqa: E402
from test_gate_reservation import env  # noqa: F401,E402  fixture only


def _builder_case(env, monkeypatch, tmp_path, origin, cuts, ds_rows=None, extra=(), hold_end_flag=True):
    sys.path.insert(0, str(REPO / "scripts" / "diagnostics"))
    import e2e_build_run_copy as bl
    data_root = REPO / "data" / f"a4_r12_{os.getpid()}_{origin}_{ds_rows}"
    tok = "e" * 64
    gt = TR.fx.plant_declaration(env["state"], "A", 1, journal=True, child_token=tok, cuts=cuts)
    monkeypatch.setenv("WF_GATE_HOOK_CONTEXT", json.dumps({"gate_try": dict(gt, child_token=tok)}))
    T = TR.A[0] - 10
    loaded = []
    real = bl.load_dataset

    def spy(p):
        rows = real(p)
        loaded.append(len(rows))
        return rows
    monkeypatch.setattr(bl, "load_dataset", spy)
    b = TR._builder_fixture(env, tmp_path, T, hold_end=origin)
    if ds_rows is not None:
        p = tmp_path / f"ds_{ds_rows}.json"
        p.write_text(json.dumps(env["rows"][:ds_rows]))
        b["ds"] = p
    args = ["--gate-try", json.dumps(gt)]
    if hold_end_flag:
        args += ["--holdout-end-index", str(origin)]
    try:
        rc, e = TR._run_builder(env, b, origin - T, data_root / "c", *args, *extra)
    finally:
        shutil.rmtree(data_root, ignore_errors=True)
    return rc, e, loaded


@pytest.mark.parametrize("where", ["first_row_of_A_plus_1", "last_row_of_A", "mid"])
def test_C4_4a_origin_at_slice_edges_builds_and_reads_no_row_at_or_after_it(env, monkeypatch, tmp_path, where):
    A0, A1 = TR.A
    origin = {"first_row_of_A_plus_1": A0 + 1, "last_row_of_A": A1 - 1, "mid": A0 + 20}[where]
    rc, e, loaded = _builder_case(env, monkeypatch, tmp_path, origin, [A0, origin, A1])
    assert rc == 0, e
    assert loaded and max(loaded) <= origin, (origin, loaded)


def test_A4_4b_a_refused_longer_dataset_is_read_whole_before_the_refusal(env, monkeypatch, tmp_path):
    """R12 'never reads at or after the origin'. The builder loads --dataset (load_dataset,
    scripts/diagnostics/e2e_build_run_copy.py:264) BEFORE the DATASET_PAST_ORIGIN check (:281).
    Handed the whole reserved file (what s109e's mutant M19 does), it reads every row, including
    sealed slice B, and only then refuses."""
    A0, A1 = TR.A
    origin = A0 + 20
    rc, e, loaded = _builder_case(env, monkeypatch, tmp_path, origin, [A0, origin, A1],
                                  ds_rows=len(env["rows"]))
    assert rc != 0 and "DATASET_PAST_ORIGIN" in e, e
    assert max(loaded) <= origin, (f"refused DATASET_PAST_ORIGIN, but only after loading "
                                   f"{max(loaded)} rows (origin {origin}; sealed B {list(TR.B)})")


def test_C4_4c_one_row_past_the_origin_is_refused(env, monkeypatch, tmp_path):
    A0, A1 = TR.A
    origin = A1 - 1
    rc, e, _ = _builder_case(env, monkeypatch, tmp_path, origin, [A0, origin, A1], ds_rows=origin + 1)
    assert rc != 0 and "DATASET_PAST_ORIGIN" in e, e


def test_A4_4c_forged_prefix_of_with_the_same_keys_is_refused(env, monkeypatch, tmp_path):
    """s109e READY §2 A3-4: the builder "binds the declared file to the reservation, by sha256".
    --dataset-prefix-of names a forged file: the same (date, session) keys, the same first rows,
    one other draw value in the tail (so another sha256, given as its digest). Under the
    committed reservation_dataset_match sha_or_key_prefix it binds as 'key_prefix' (keys only),
    and the builder builds; the run record names the forged file as prefix_of."""
    A0, A1 = TR.A
    origin = A0 + 20
    rows = copy.deepcopy(env["rows"])
    rows[-1] = dict(rows[-1], draw=(rows[-1]["draw"] + 1) % 1000)   # synthetic fixture rows only
    forged = tmp_path / "forged.json"
    forged.write_text(json.dumps(rows))
    dg = hashlib.sha256(forged.read_bytes()).hexdigest()
    rc, e, _ = _builder_case(env, monkeypatch, tmp_path, origin, [A0, origin, A1],
                             extra=("--dataset-prefix-of", str(forged), "--dataset-prefix-of-digest", dg))
    TR.gr._BINDING_CACHE.clear()
    b = TR.gr.check_dataset(forged, purpose="gate_try", config_path=env["cfg"])
    print(f"\nFORGED binding: match={b.get('match')!r} offset_valid={b.get('offset_valid')!r}; "
          f"reserved sha {env['sha'][:12]} forged sha {dg[:12]}")
    assert rc != 0, f"forged --dataset-prefix-of (another sha256) was accepted; it binds as {b.get('match')!r}"


def test_C4_4e_gate_try_without_holdout_end_and_whole_file_is_refused(env, monkeypatch, tmp_path):
    A0, A1 = TR.A
    origin = A0 + 20
    rc, e, _ = _builder_case(env, monkeypatch, tmp_path, origin, [A0, origin, A1],
                             ds_rows=len(env["rows"]), hold_end_flag=False)
    assert rc != 0, "a gate try with no --holdout-end-index and the whole dataset built"
