"""s106x attack 3 on item 7 Lane 1 (walk-forward gate v1, CPU), as built by s104a + s105a.

Each test named test_A3_<id>_* asserts the CORRECT behaviour, so it FAILS on the tree under attack
(that failure is the finding). Tests named test_C3_* are controls: they assert what holds today
and PASS.

Run from the tree root with:
  WF_GATE_BLIND_ROOT=<folder>/tmp/blind TMPDIR=<folder>/tmp \
  S106X_PATCHED_BACKUP=<folder>/tmp/r1/bin/tfm_state_backup.sh \
  python -m pytest -p no:cacheprovider --basetemp=<folder>/tmp/pt tests/attack3_item7/test_attack3.py

Real gate code (agents/walk_forward_gate*.py, utils/gate_reservation.py) with the blind suite's child
doubles and synthetic data. No real draw value is read or printed.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests"))
from test_walk_forward_gate_blind import root, scen  # noqa: F401,E402  fixtures only
import test_walk_forward_gate_blind as B  # noqa: E402

G = B.wfg()
IO = B.io()
S = G.gstats

# The committed geometry on slice A (s105a READY §2 3q-1: planned_geometry with --block-length 600)
SLICE_A_BLOCKS = [628, 628, 630, 628, 628, 628, 628, 628]


# ============================================================================ finding A3-1 (F5)
def test_A3_1_F5_named_config_differing_outside_the_reservation_is_refused(scen, root):
    """Owner F5 (OWNER_RULING_item7_19q_20261205.txt): "gate under a non-committed config: refuse
    before declaring the try". declare_try only compares the RESERVATION part of the named config
    with the committed one (utils/gate_reservation.py:301 RESERVATION_FIELDS, :311). A config that
    keeps the reservation and changes alpha 0.05 -> 0.5 (so node_alpha 0.005 -> 0.05, the loader's
    derived rule, agents/walk_forward_gate.py:309-311) declares and runs a try on the shared
    slice; data that FAIL at the committed node alpha (blind G16 'between_alphas' -> FAIL) PASS and
    close the slice (one_pass_closes_slice)."""
    s = scen()
    inc, ch = B._scenario_sets("between_alphas", s.n)
    s.plant_hits(inc, ch)
    s.write_plan()
    raw = json.loads(s.cfg_path.read_text())
    assert raw["node_alpha"] == 0.005
    raw["alpha"], raw["node_alpha"] = 0.5, 0.05  # loader rule node_alpha = alpha / try_budget (10)
    named = root / "named_not_committed.json"
    named.write_text(json.dumps(raw, indent=1, sort_keys=True))
    cfg2 = G.load_gate_config(named)
    assert cfg2["_config_sha256"] != s.cfg["_config_sha256"]
    try:
        decl = G.declare_try(s.paths, cfg2, B.challenger_retrain(s.slice))
    except IO.GateError:
        return                                   # the ruling's behaviour
    res = G.run_try(s.paths, cfg2, decl)
    ended = [r for r in B.journal(s.paths) if r.get("type") == "TRY_ENDED"]
    pytest.fail(f"a non-committed config (alpha 0.5, node_alpha 0.05, reservation equal) declared and ran try "
                f"{decl['try_index']} on slice {s.slice}: verdict {res['_verdict']}, published "
                f"{res['published']}, slice_state {ended[-1].get('slice_state')}, node_alpha in "
                f"TRY_DECLARED {decl['node_alpha']}")


# ============================================================================ finding A3-2 (R7/F1)
def _fake_calibrate_factory(good_seed):
    def fake(**kw):
        passed = kw["seed"] == good_seed
        geom = S.geometry_record(kw["block_lengths"], kw["k"], kw["draw_space"], kw["pass_test"],
                                 kw["node_alpha"], kw["n_min"], kw["lam_rule"])
        sc = [{"scenario": n, "required": n in kw["required"], "status": "OK",
               "replicates": kw["replicates"], "false_pass": 0 if passed else 120,
               "rate": 0.0 if passed else 0.006, "upper95": 0.0002 if passed else 0.0069,
               "passed_rule": passed if n in kw["required"] else None}
              for n in list(kw["required"]) + list(kw["report_only"])]
        return {"schema": S.CAL_SCHEMA, "stats_version": S.STATS_VERSION, "rule": kw["rule"],
                "geometry": geom, "geometry_sha256": geom["geometry_sha256"],
                "replicates": kw["replicates"], "seed": kw["seed"], "scenarios": sc,
                "required": list(kw["required"]), "report_only": list(kw["report_only"]),
                "passed": passed}
    return fake


def test_A3_2_R7_sub_full_runs_let_the_seed_be_shopped(root, monkeypatch):
    """Owner R7 ("the first full calibration counts; reruns with a new seed do not") and F1. A run
    with replicates = calibration_replicates - 1 (CLI --replicates) is journaled `full: false`
    (agents/walk_forward_gate.py:1529, :1545) and is skipped by _governing_run (:1481-1489), so it
    never governs, and calibration_for compares the config seed only with the governing run's
    (:1562). Any number of 19,999-replicate runs, one per seed, can be made and read; the owner then
    names the seed that passed and the first full run with it governs and passes.
    The statistics are stubbed (gstats.calibrate: seed 777 passes, others fail) so the test is fast;
    every governance line (run_calibration, _governing_run, calibration_for) is the real code."""
    _, cfg = B.make_cfg(root, {"pass_test": "block_signflip"})
    paths = B.gpaths(cfg)
    monkeypatch.setattr(S, "calibrate", _fake_calibrate_factory(777))
    full = cfg["calibration_replicates"]
    assert full == 20000 and cfg["calibration_seed"] == 20261201
    seen = []
    for seed in (20261201, 5, 6, 777):           # peek: each one replicate short of "full"
        c = dict(cfg, calibration_seed=seed)
        r = G.run_calibration(paths, c, block_lengths=SLICE_A_BLOCKS, replicates=full - 1)
        seen.append((seed, r["passed"], r["replicates_meet_config"]))
    assert seen == [(20261201, False, False), (5, False, False), (6, False, False), (777, True, False)]
    shopped = dict(cfg, calibration_seed=777)    # the owner config edit that follows the peek
    refused = None
    try:
        G.run_calibration(paths, shopped, block_lengths=SLICE_A_BLOCKS)
    except IO.GateError as e:
        refused = getattr(e, "code", str(e))
    cal = G.calibration_for(paths, shopped, SLICE_A_BLOCKS)
    runs = [json.loads(x) for x in (Path(paths.root) / "calibration" / "runs.jsonl").read_text().splitlines()]
    assert refused is not None or cal["passed"] is False, (
        f"after {len(runs) - 1} journaled sub-full runs with seeds {[x['seed'] for x in runs[:-1]]} "
        f"(all full=false), the first full run with the shopped seed 777 governs and passes: "
        f"calibration_for = {cal}")


# ============================================================================ finding A3-3 (3q-3)
PATCHED = os.environ.get("S106X_PATCHED_BACKUP")


def _block():
    s = Path(PATCHED).read_text()
    return s[s.index("# 2b. ~/tfm_gate_state"):s.index("# 3. main-tree git-ignored config/state")]


def _run_block(home):
    inc, exc = [], []
    g = {"os": os, "HOME": str(home), "EXCLUDED": exc,
         "add_file": lambda src, dest: inc.append((src, dest)),
         "fsize": lambda p: os.lstat(p).st_size}
    exec(compile(_block(), "patch_block_2b", "exec"), g)
    return inc, exc


def _saved_subtype(home, inc):
    """Every saved file's JSON lines that carry a non-published verdict or the skip counter."""
    out = []
    for src, dest in inc:
        for line in Path(src).read_bytes().splitlines():
            try:
                o = json.loads(line)
            except ValueError:
                continue
            if not isinstance(o, dict):
                continue
            if o.get("verdict") in ("FAIL", "INSUFFICIENT", "ERROR") or "skipped_draws" in o:
                out.append((dest, o.get("type"), o.get("verdict"), o.get("published"),
                            o.get("skipped_draws")))
    return out


def _backup_case(scen, root, case, overrides=None):
    s, _ = B._skip_case(scen, case, overrides)
    s.run()
    home = root / f"home_{case}"
    shutil.copytree(s.paths.root, home / "tfm_gate_state", symlinks=True)
    inc, exc = _run_block(home)
    assert any(d.endswith("gate_state/journal.jsonl") for _, d in inc)
    assert not any("gate_result" in d for _, d in inc)            # the keep-list itself holds
    return s, _saved_subtype(home, inc), exc


@pytest.mark.skipif(not PATCHED, reason="S106X_PATCHED_BACKUP not set")
@pytest.mark.parametrize("case", ["error", "insufficient"])
def test_A3_3_backup_saves_no_sealed_verdict_under_the_committed_shape(scen, root, case):
    """Owner 3q-3: back up ~/tfm_gate_state "except the sealed per-try results"; brief :313 Q1:
    "subtype, p-values, rows, views and child stdout stay sealed until the slice closes". The patch
    withholds tries/ and even the withheld files' names, sizes and count, because "a size or a file
    count can tell a FAIL from an ERROR" (patch hunk 1, comment). It saves journal.jsonl whole
    (patch: everything outside tries/). Under the committed journal_verdict_shape "brief"
    (configs/walk_forward_gate.json:91) each TRY_ENDED line carries the four-valued verdict and
    skipped_draws (agents/walk_forward_gate.py:1647-1653), so the subtype reaches both backup
    copies while the slice is still OPEN."""
    s, leaked, _ = _backup_case(scen, root, case)
    assert s.cfg["journal_verdict_shape"] == "brief"
    assert not leaked, f"sealed subtype saved by the backup block (slice still OPEN): {leaked}"


@pytest.mark.skipif(not PATCHED, reason="S106X_PATCHED_BACKUP not set")
@pytest.mark.parametrize("case", ["error", "insufficient"])
def test_C3_3_backup_control_masked_shape_saves_no_subtype(scen, root, case):
    """Control: under continue_only_masked the same backup block saves no subtype and no counter."""
    s, leaked, _ = _backup_case(scen, root, case, B.MASKED)
    assert s.cfg["journal_verdict_shape"] == "continue_only_masked"
    assert not leaked, leaked


# ============================================================================ (c) controls
def _arrays(per_block_c, per_block_i, lengths=SLICE_A_BLOCKS):
    hc, hi, bid = [], [], []
    for j, (L, c, i) in enumerate(zip(lengths, per_block_c, per_block_i)):
        a = np.zeros(L, dtype=np.int64)
        a[:c] = 1
        b = np.zeros(L, dtype=np.int64)
        b[L - i:] = 1                                 # different draws: discordant pairs
        hc += a.tolist()
        hi += b.tolist()
        bid += [j] * L
    return hc, hi, bid


def _decide(hc, hi, bid):
    return S.decide(hc, hi, bid, k=100, pass_test="block_signflip", node_alpha=0.005, n_min=1000,
                    draw_space=1000, max_blocks=24)


def test_C3_c_block_signflip_at_slice_A_geometry():
    """(c) held. At the 8 blocks slice A gives, a PASS needs every block to favour the challenger on
    both legs; one tied block, or one block at exactly its expected hits, makes PASS impossible."""
    assert S.signflip_reject_count(8, 0.005) == 1 and S.signflip_reject_count(7, 0.005) == 0
    good = _decide(*_arrays([75] * 8, [62] * 8))
    assert good["verdict"] == "PASS" and good["p_paired"] == 1 / 256, good
    tie = _decide(*_arrays([75] * 2 + [62] + [75] * 5, [62] * 8))      # block 2: d = 0
    assert tie["p_paired"] == 2 / 256 and tie["verdict"] == "FAIL", tie
    at_exp = _decide(*_arrays([75] * 2 + [63] + [75] * 5, [50] * 8))   # block 2 (L=630): r = 0
    assert at_exp["p_chance_signflip"] == 2 / 256 and at_exp["verdict"] == "FAIL", at_exp
    seven = _decide(*_arrays([75] * 7, [62] * 7, SLICE_A_BLOCKS[:7]))
    assert seven["verdict"] == "INSUFFICIENT" and "refused_geometry" in seven, seven


# ============================================================================ finding A3-4 (R12, f)
import test_gate_reservation as TR  # noqa: E402
from test_gate_reservation import env  # noqa: F401,E402  fixture only


def test_A3_4_R12_builder_in_a_gate_try_loads_no_row_at_or_after_the_origin(env, monkeypatch, tmp_path):
    """Owner R12: a Step 3 label block may read slice A in a try "if it never reads at or after the
    origin". s104a's proof (tests/test_gate_reservation.py:703) checks what the run-copy builder
    WRITES. The builder still loads the whole --dataset file into memory (e2e_build_run_copy.py:264
    load_dataset; the gate try's wf passes the full reserved dataset, e2e_walk_forward.py:2004), i.e.
    every draw at and after the origin and the whole sealed slice B, and only then slices it
    (:270 dataset[:E]). Shape (c) of the s104a test (the accepted, correct shape), with a spy."""
    sys.path.insert(0, str(REPO / "scripts" / "diagnostics"))
    import e2e_build_run_copy as bl
    data_root = REPO / "data" / f"a3_r12_{os.getpid()}"
    tok = "d" * 64
    A0, A1 = TR.A
    origin = A0 + 20
    gt = TR.fx.plant_declaration(env["state"], "A", 1, journal=True, child_token=tok,
                                 cuts=[A0, origin, A1])
    monkeypatch.setenv("WF_GATE_HOOK_CONTEXT", json.dumps({"gate_try": dict(gt, child_token=tok)}))
    T = A0 - 10
    loaded = []
    real = bl.load_dataset

    def spy(p):
        rows = real(p)
        loaded.append(len(rows))                 # row count only; no value is kept or printed
        return rows
    monkeypatch.setattr(bl, "load_dataset", spy)
    try:
        b = TR._builder_fixture(env, tmp_path, T, hold_end=origin)
        rc, e = TR._run_builder(env, b, origin - T, data_root / "c", "--gate-try", json.dumps(gt),
                                "--holdout-end-index", str(origin))
        assert rc == 0, e                         # the accepted shape builds
        assert loaded and max(loaded) <= origin, (
            f"gate try {gt['slice']}/{gt['try_index']}, origin {origin}: the builder loaded "
            f"{max(loaded)} dataset rows, i.e. rows [{origin}, {max(loaded)}) at or after the "
            f"origin, including sealed slice B {list(TR.B)}")
    finally:
        shutil.rmtree(data_root, ignore_errors=True)
