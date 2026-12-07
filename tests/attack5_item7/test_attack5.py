"""s109z attack 5 on item 7 Lane 1: narrow re-attack of s109n's fix pass 2 (A4-1..A4-4).

Each test named test_A5_* asserts the CORRECT behaviour, so it FAILS when a fix has a gap (that
failure is the finding). test_C5_* are controls: they assert what holds and PASS.

Run from the tree root (all paths inside the tree), with the same lane environment as
s109y's attack 4 (an absent AGENT_HALT_PATH via tmp/site/sitecustomize.py) and the v3 backup:
  WF_GATE_BLIND_ROOT=<tree>/tmp/blind TMPDIR=<tree>/tmp/tt \
  S106X_PATCHED_BACKUP=<tree>/tmp/r1v3/bin/tfm_state_backup.sh \
  PYTHONPATH=<tree>/tmp/site S109Z_LANE_HALT=<tree>/tmp/no_halt \
  python3 -B -m pytest -p no:cacheprovider --basetemp=<tree>/tmp/pt tests/attack5_item7/test_attack5.py

Real gate code with the blind suite's child doubles and synthetic data. Statistics are stubbed in
the calibration tests (as in s106x A3-2 and s109y A4-2); the governance code is real. No real draw
value is read or printed.
"""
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
sys.path.insert(0, str(REPO / "tests" / "attack4_item7"))
from test_walk_forward_gate_blind import root, scen  # noqa: F401,E402  fixtures only
import test_walk_forward_gate_blind as B  # noqa: E402
import test_attack3 as A3  # noqa: E402
import test_attack4 as A4  # noqa: E402

G = B.wfg()
IO = B.io()
S = G.gstats
SLICE_A_BLOCKS = A3.SLICE_A_BLOCKS


def _code(e):
    return getattr(e, "code", None) or getattr(e, "reason", None) or type(e).__name__


# ============================================================================ A4-1 (F5) in run_try
@pytest.mark.parametrize("how", ["decl_node_alpha_only", "lax_named_cfg_and_decl_sha"])
def test_A5_1_run_try_trusts_the_in_memory_declaration(scen, root, how):
    """s109n's run_try check (agents/walk_forward_gate.py:1934-1939) compares the try's declared
    config_sha256 read from the IN-MEMORY `decl` dict with cfg['_config_sha256'], and checks that
    cfg is its own file as loaded. It never re-runs F5 (require_committed_config) and never reads
    config_sha256 / node_alpha from declaration.json (only that file's sha256 is compared with
    decl['_declaration_sha256'], :1929). The verdict uses decl['node_alpha'] (:1999).
      - decl_node_alpha_only: declared under the committed config; run_try is handed
        dict(decl, node_alpha=0.05). No config check can see it.
      - lax_named_cfg_and_decl_sha: run_try is handed a lax NAMED config (alpha 0.5, node_alpha
        0.05, loaded from its own file, so it equals its file) and dict(decl, config_sha256=<the
        lax file's sha>, node_alpha=0.05). The same root cause as A4-1c (the check reads one
        object, the try uses another), one level down.
    Blind 'between_alphas' data FAIL at the committed node alpha and PASS at 0.05."""
    s = scen()
    inc, ch = B._scenario_sets("between_alphas", s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    decl = G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    on_disk = json.loads((Path(s.paths.tries) / str(decl["slice"]) / str(decl["try_index"])
                          / "declaration.json").read_bytes())
    assert on_disk["node_alpha"] == s.cfg["node_alpha"] != 0.05
    if how == "decl_node_alpha_only":
        cfg_run, decl_run = s.cfg, dict(decl, node_alpha=0.05)
    else:
        named = A4._lax_named(s, root)
        cfg_run = G.load_gate_config(named)
        decl_run = dict(decl, config_sha256=cfg_run["_config_sha256"], node_alpha=0.05)
    res = G.run_try(s.paths, cfg_run, decl_run)
    assert res["_verdict"] == "ERROR" or res["_verdict"] != "PASS", (
        f"{how}: declaration.json says node_alpha {on_disk['node_alpha']} and config "
        f"{str(on_disk.get('config_sha256'))[:12]}; run_try ran with the in-memory decl "
        f"(node_alpha 0.05) and gave verdict {res['_verdict']}, published {res['published']}")


def test_C5_1_control_committed_run_fails_on_between_alphas(scen, root):
    """Control: the same data under the declaration as written FAIL (or at least not PASS)."""
    s = scen()
    inc, ch = B._scenario_sets("between_alphas", s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    decl = G.declare_try(s.paths, s.cfg, B.challenger_retrain(s.slice))
    res = G.run_try(s.paths, s.cfg, decl)
    assert res["_verdict"] != "PASS", res["_verdict"]


# ============================================================================ A4-2a/b through the dict
def test_A5_2a_calibration_pools_named_through_the_dict_count_for_the_committed_config(root, monkeypatch):
    """Owner F5/F1. s109n refuses a NAMED config file in run_calibration (:1689-1702) but on purpose
    does not compare the dict (:1683-1688 comment, READY §2.2). So the committed FILE with
    dict(cfg, calibration_real_arm_pools=<my pools>) runs; the record is stamped with the
    COMMITTED config_sha256 (:1739) and the runs.jsonl line too, it governs, and calibration_for
    under the committed config counts it (it checks rule, replicates, seed and scenarios, never
    the pools used). The committed config names pools null, under which the calibration cannot
    run at all. A4-2a's route, moved from the file to the dict."""
    cpath, cfg = B.make_cfg(root, {"pass_test": "block_signflip"})
    paths = B.gpaths(cfg)
    monkeypatch.setattr(S, "calibrate", A3._fake_calibrate_factory(cfg["calibration_seed"]))
    pools = root / "my_pools.jsonl"
    pools.write_text(json.dumps({"arm": "incumbent", "block": 0, "pool": list(range(100))}) + "\n")
    mine = dict(cfg, calibration_real_arm_pools=str(pools))
    try:
        rec = G.run_calibration(paths, mine, block_lengths=SLICE_A_BLOCKS)
    except IO.GateError as e:
        print(f"\nrefused {_code(e)}")
        return
    cal = G.calibration_for(paths, cfg, SLICE_A_BLOCKS)
    assert cal["passed"] is not True, (
        f"calibration with calibration_real_arm_pools named through the dict (committed file, "
        f"committed config_sha256 {rec['config_sha256'][:12]} stamped on the record) governs and "
        f"counts under the committed config: calibration_for = {cal}")


def test_A5_2b_few_replicates_named_through_the_dict_burn_the_committed_geometry(root, monkeypatch):
    """A4-2b's route through the dict: dict(cfg, calibration_replicates=10) on the committed file.
    The 10-replicate run is judged `full` against the dict (:1740) and journaled with the
    committed config_sha256; it governs the committed geometry for good: the committed full run
    is then refused CALIBRATION_EXISTS and calibration_for never passes."""
    cpath, cfg = B.make_cfg(root, {"pass_test": "block_signflip"})
    paths = B.gpaths(cfg)
    monkeypatch.setattr(S, "calibrate", A3._fake_calibrate_factory(cfg["calibration_seed"]))
    try:
        G.run_calibration(paths, dict(cfg, calibration_replicates=10), block_lengths=SLICE_A_BLOCKS)
    except IO.GateError as e:
        print(f"\nrefused {_code(e)}")
        return
    code = None
    try:
        G.run_calibration(paths, cfg, block_lengths=SLICE_A_BLOCKS)
    except IO.GateError as e:
        code = str(e)[:60]
    cal = G.calibration_for(paths, cfg, SLICE_A_BLOCKS)
    pytest.fail(f"a 10-replicate run named through the dict governs the committed geometry: the "
                f"committed {cfg['calibration_replicates']}-replicate run then gives {code}, "
                f"calibration_for passed {cal['passed']} ({cal.get('why')})")


# ============================================================================ A4-2c: forged record
@pytest.mark.parametrize("tamper", ["delete_runs_jsonl", "move_777_line_first"])
def test_A5_2c_a_forged_earlier_record_lets_the_shopped_seed_govern(root, monkeypatch, tamper):
    """s109n's _seed_fixing_record (:1617-1651) trusts any *.json file in calibration/records/ that
    is named by its own sha256 and has a created_utc. Anyone who can delete runs.jsonl (A4-2c's
    attacker) can also ADD a file: a copy of the shopped seed's short-run record with an earlier
    created_utc, named by the sha256 of its new bytes. Nothing is deleted from records/ (the 0444
    records stay). Then the earliest record names 777; with runs.jsonl deleted (or its 777 line
    moved first) the two sources agree, and the full run with 777 governs and passes."""
    _, cfg = B.make_cfg(root, {"pass_test": "block_signflip"})
    paths = B.gpaths(cfg)
    monkeypatch.setattr(S, "calibrate", A3._fake_calibrate_factory(777))
    A4._peek(paths, cfg, (cfg["calibration_seed"], 5, 6, 777), cfg["calibration_replicates"] - 1)
    rp = A4._runs_path(paths)
    lines = rp.read_bytes().splitlines()
    recs = rp.parent / "records"
    before = sorted(p.name for p in recs.glob("*.json"))
    r777 = next(json.loads(p.read_bytes()) for p in recs.glob("*.json")
                if json.loads(p.read_bytes()).get("seed") == 777)
    forged = dict(r777, created_utc="2000-01-01T00:00:00.000000Z")
    data = IO.canonical_bytes(forged)
    (recs / f"{hashlib.sha256(data).hexdigest()}.json").write_bytes(data)
    if tamper == "delete_runs_jsonl":
        rp.unlink()
    else:
        rp.write_bytes(b"\n".join([lines[3]] + lines[:3]) + b"\n")
    assert set(before) <= {p.name for p in recs.glob("*.json")}     # nothing removed from records/
    refused, cal = A4._shopped_counts(paths, cfg)
    assert refused is not None or cal["passed"] is False, (
        f"{tamper} + one forged record (no record deleted): the shopped seed 777 governs and "
        f"passes: calibration_for = {cal}")


def test_C5_2c_control_without_the_forged_record_the_fix_holds(root, monkeypatch):
    """Control: s109n's A4-2c fix holds when only runs.jsonl is deleted (no forged record)."""
    _, cfg = B.make_cfg(root, {"pass_test": "block_signflip"})
    paths = B.gpaths(cfg)
    monkeypatch.setattr(S, "calibrate", A3._fake_calibrate_factory(777))
    A4._peek(paths, cfg, (cfg["calibration_seed"], 5, 6, 777), cfg["calibration_replicates"] - 1)
    A4._runs_path(paths).unlink()
    refused, cal = A4._shopped_counts(paths, cfg)
    assert refused is not None and cal["passed"] is False


# ============================================================================ A4-3a: other copies of the chain
@pytest.mark.skipif(not A3.PATCHED, reason="S106X_PATCHED_BACKUP not set")
@pytest.mark.parametrize("case", ["error", "insufficient"])
def test_A5_3a_no_saved_file_names_the_hash_of_a_cut_line(scen, root, case):
    """v3 patch comment: 'Nothing saved then names a hash of a sealed line.' The gate copies every
    REQUEST_SEEN journal record, prev_sha256 and seq included, into <state>/requests.jsonl
    (agents/walk_forward_gate.py:2276-2277), and the backup saves that file like any other
    (only tries/, journal_torn/, journal.jsonl and journal.head* are special). A REQUEST_SEEN
    line appended after a sealed TRY_ENDED therefore carries that line's sha256 into the backup.
    The REQUEST_SEEN append below mirrors :2276-2277 exactly (journal_append under the lock, then
    the returned record appended to paths.requests); the try itself is real."""
    s, _ = B._skip_case(scen, case)
    s.run()
    with IO.journal_lock(s.paths, timeout_s=5):
        rec = IO.journal_append(s.paths, {"type": "REQUEST_SEEN", "request_id": "r1",
                                          "request_sha256": "a" * 64, "class": "REPLAY",
                                          "kind": "settings", "path": "/x", "created_at": None})
        IO.append_jsonl_fsync(s.paths.requests, rec)
    live = Path(s.paths.journal).read_bytes().splitlines()
    sealed = [hashlib.sha256(ln).hexdigest() for ln in live
              if json.loads(ln).get("type") == "TRY_ENDED"]
    home = A4._home_from(s.paths, root, f"req_{case}")
    inc, _ = A4._block_run(home)
    by = {d: src for src, d in inc}
    assert by["gate_state/journal.jsonl"] != str(home / "tfm_gate_state" / "journal.jsonl"), \
        "precondition: the journal was cut (the view, not the live journal, was saved)"
    hits = []
    for d, src in sorted(by.items()):
        if not d.startswith("gate_state/"):
            continue
        b = Path(src).read_bytes()
        for h in sealed:
            if h.encode() in b:
                hits.append((d, h[:12]))
    assert not hits, (f"case {case}, slice OPEN: saved files name the sha256 of a cut TRY_ENDED "
                      f"line: {hits}")


# ============================================================================ A4-4b: bytes past the origin
from test_gate_reservation import env  # noqa: F401,E402  fixture only


def test_A5_4b_whole_file_is_hashed_before_the_past_origin_refusal(env, monkeypatch, tmp_path):
    """R12 'never reads at or after the origin'; s109y fix idea 'check the file length before
    parsing it'. s109n decodes at most `origin` records (load_records_capped), but main() then
    hashes the WHOLE --dataset (sha256_file(data_p), scripts/diagnostics/e2e_build_run_copy.py:320)
    BEFORE the DATASET_PAST_ORIGIN refusal (:336): every byte of the sealed rows is read into this
    process before it refuses. (Not decoded as JSON; read.)"""
    A0, A1 = A4.TR.A
    origin = A0 + 20
    sys.path.insert(0, str(REPO / "scripts" / "diagnostics"))
    import e2e_build_run_copy as bl
    full = tmp_path / f"ds_{len(env['rows'])}.json"      # the file _builder_case writes
    hashed = []
    real_sha = bl.sha256_file

    def sha_spy(p):
        if os.path.realpath(str(p)) == os.path.realpath(str(full)):
            hashed.append(os.path.getsize(p))
        return real_sha(p)
    monkeypatch.setattr(bl, "sha256_file", sha_spy)
    rc, e, loaded = A4._builder_case(env, monkeypatch, tmp_path, origin, [A0, origin, A1],
                                     ds_rows=len(env["rows"]))
    assert rc != 0 and "DATASET_PAST_ORIGIN" in e, e
    assert not hashed, (f"refused DATASET_PAST_ORIGIN, but the whole --dataset ({hashed} bytes, "
                        f"rows past origin {origin} included) was read and hashed first; "
                        f"records decoded {loaded}")




# ============================================================================ A4-4c: keys-only binding without --dataset-prefix-of
def test_A5_4c_forged_prefix_without_prefix_of_binds_by_keys(env, monkeypatch, tmp_path):
    """s109n bound --dataset-prefix-of by sha256 only (:438-454). Without --dataset-prefix-of the
    builder binds --dataset itself (bind_p = data_p) through check_range, which under the
    committed reservation_dataset_match accepts a key prefix ((date, session) keys only). A
    --dataset that is the reserved rows [0, origin) with one draw value changed (and train /
    holdout files made from it, as the same caller writes them) builds in a gate try."""
    A0, A1 = A4.TR.A
    origin = A0 + 20
    sys.path.insert(0, str(REPO / "scripts" / "diagnostics"))
    tok = "e" * 64
    gt = A4.TR.fx.plant_declaration(env["state"], "A", 1, journal=True, child_token=tok,
                                    cuts=[A0, origin, A1])
    monkeypatch.setenv("WF_GATE_HOOK_CONTEXT", json.dumps({"gate_try": dict(gt, child_token=tok)}))
    T = A0 - 10
    b = A4.TR._builder_fixture(env, tmp_path, T, hold_end=origin)
    rows = [dict(r) for r in env["rows"][:origin]]
    rows[3] = dict(rows[3], draw=(rows[3]["draw"] + 1) % 1000)       # synthetic fixture rows only
    forged = tmp_path / "forged_prefix.json"
    forged.write_text(json.dumps(rows))
    draws = [r["draw"] for r in rows]
    (tmp_path / "ftrain.json").write_text(json.dumps(draws[:T]))
    (tmp_path / "fhold.json").write_text(json.dumps(draws[T:origin]))
    b = dict(b, ds=forged, train=tmp_path / "ftrain.json", hold=tmp_path / "fhold.json")
    data_root = REPO / "data" / f"a5_k_{os.getpid()}"
    try:
        rc, e = A4.TR._run_builder(env, b, origin - T, data_root / "c", "--gate-try", json.dumps(gt),
                                   "--holdout-end-index", str(origin))
    finally:
        shutil.rmtree(data_root, ignore_errors=True)
    assert rc != 0, ("a --dataset whose draw values differ from the reserved/declared dataset "
                     "(same keys, other sha256) built in a gate try without --dataset-prefix-of")
