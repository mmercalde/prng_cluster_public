"""[s294a] Attack on the s284a package (older-model arm U1b, cadence tie, wf_arm_pools).

Each test states what SHOULD happen. A test that FAILS on the s284a package is a break.
CPU only, synthetic data only, no real draw read (the real gate config is read for its slice
numbers and its reservation sha256 only). Sandboxes under <repo>/data/.

Run: python -m pytest tests/attack_s294a/test_attack_s294a.py --basetemp <worktree>/data/...
"""
import copy
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests" / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, _S = harness.load_gate()
GATE_CFG = REPO / "configs" / "walk_forward_gate.json"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


WF = _load(REPO / "scripts" / "diagnostics" / "e2e_walk_forward.py", "wf_s294a")
POOLS = _load(REPO / "scripts" / "diagnostics" / "wf_arm_pools.py", "wf_arm_pools_s294a")

WF_REQUIRED = ["--dataset", "d.json", "--dataset-sha256", "0" * 64, "--npz", "n.npz",
               "--generation-digest", "0" * 64, "--sieve-window-end-index", "10",
               "--vote-harness-sha256", "0" * 64, "--vote-config-sha256", "0" * 64,
               "--grader-sha256", "0" * 64, "--out-dir", "o"]


def real_cfg(base_args, cadence):
    cfg = G.load_gate_config(GATE_CFG)
    c = copy.deepcopy(cfg)
    c["retrain_cadence_draws"] = cadence
    c["wf"]["base_args"] = list(base_args)
    return c


def gate_refuses(fn, reason):
    with pytest.raises(G.GateError) as e:
        fn()
    assert reason in str(e.value) or getattr(e.value, "code", None) == reason


# ---------------------------------------------------------------- A1 cadence vs real blocks ----
@pytest.mark.parametrize("cadence", [300, 600, 900])
def test_A1_entitled_cadence_equals_tested_block_length(cadence):
    """Ruling d2: a pass entitles only the cadence that was tested. _retrain_declared checks the
    --block-length FLAG equals retrain_cadence_draws, but planned_geometry cuts B = round(n / L)
    equal blocks of n / B rows. On the committed slice A ([4402, 9428), n = 5026) the blocks the
    try tests are not the cadence the declaration entitles (300 -> 295/296, 600 -> 628/629,
    900 -> 837/838; synthetic keys, one row per date, so no date shift is added).
    SHOULD: refuse CADENCE_MISMATCH, or declare the realized length as the entitled cadence."""
    cfg = real_cfg(["--block-length", str(cadence)], cadence)
    sl = cfg["slices"]["A"]
    keys = [(f"d{i:05d}", "m") for i in range(sl["end"])]
    try:
        r = G._retrain_declared(cfg)
    except G.GateError:
        return                                   # refused: not a break
    geo = G.planned_geometry(cfg, [sl["start"], sl["end"]], keys)
    tested = sorted(set(geo["block_lengths"]))
    assert tested == [r["cadence_draws"]], (
        f"declaration entitles cadence {r['cadence_draws']} but the try tests blocks of {tested} draws")


# ---------------------------------------------------------------- A2 text checks vs argparse ----
def test_A2a_retrain_flag_abbreviation_passes_the_refusal():
    """RETRAIN_ARMS_REFUSED reads base_args as text (exact token or 'flag='). The driver's parser
    keeps argparse's allow_abbrev (e2e_walk_forward.py:408), so '--retrain fresh_vs_stale' IS
    --retrain-arms to the driver. The project fixed this class in the Step 3 harness and the
    Step 5 shim (allow_abbrev=False, ADDENDUM_4 Fix 2), not here.
    SHOULD: a case S argv that turns the older-model arm on is refused before any line."""
    parsed = WF.parse_args(WF_REQUIRED + ["--retrain", "fresh_vs_stale"])
    assert parsed.retrain_arms == "fresh_vs_stale"            # the driver reads the abbreviation
    cfg = real_cfg(["--block-length", "600", "--retrain", "fresh_vs_stale"], 600)
    a = (Path("/a.json"), Path("/o"), Path("/d.json"))
    gate_refuses(lambda: G._wf_argv(cfg, *a, span=[4402, 9428], case="S"), "RETRAIN_ARMS_REFUSED")


def test_A2b_block_length_named_twice_cadence_check_reads_the_wrong_one():
    """_wf_arg returns the FIRST occurrence; argparse keeps the LAST. With
    '--block-length 600 --block-length 300' and cadence 600 the cadence check and the planned
    geometry read 600, the driver cuts 300-draw blocks. The post-run cut check then ends the try
    as ERROR, after TRY_DECLARED has charged it. Same with '--block-len 300' (abbreviation).
    SHOULD: refused before any line (CADENCE_MISMATCH or GEOMETRY_REFUSED)."""
    for extra in (["--block-length", "300"], ["--block-len", "300"]):
        args = ["--block-length", "600"] + extra
        assert WF.parse_args(WF_REQUIRED + args).block_length == 300
        cfg = real_cfg(args, 600)
        gate_refuses(lambda: G._retrain_declared(cfg), "CADENCE_MISMATCH")


# ---------------------------------------------------------------- A3 post-run check ----------
def _res(rt, model_origin_of_incumbent=None):
    arms = [{"arm_id": "incumbent", "model_origin": model_origin_of_incumbent},
            {"arm_id": "challenger", "model_origin": 5}]
    return {"retrain_arms": rt, "origins": [{"origin": 5, "arms": arms}]}


def test_A3a_case_R_gate_does_not_check_model_origin():
    """The gate's view ARMS_RESULT carries model_origin per arm (s284a), but the gate reads only the
    self-reported mode. A case R result whose incumbent voted with THIS origin's model (the
    fresh one) passes _check_retrain_effective. The driver's own verifier would catch it; the
    gate re-checks cuts and pools itself but not this.
    SHOULD: ArmsMismatch when the incumbent's model_origin is not the previous origin."""
    rt = {"requested": "fresh_vs_stale", "effective": "fresh_vs_stale", "lag_origins": 1}
    with pytest.raises(G.ArmsMismatch):
        G._check_retrain_effective({"case": "R"}, _res(rt, model_origin_of_incumbent=5))


def test_A3b_lag_true_is_accepted_as_one():
    """`rt.get("lag_origins") != 1` lets True through (True == 1 in Python).
    SHOULD: lag must be the integer 1."""
    rt = {"effective": "fresh_vs_stale", "lag_origins": True}
    with pytest.raises(G.ArmsMismatch):
        G._check_retrain_effective({"case": "R"}, _res(rt, model_origin_of_incumbent=4))


def test_A3c_non_dict_retrain_arms_crashes_instead_of_refusing():
    """Case S with retrain_arms = "fresh_vs_stale" (a string): eff reads None (accepted as off), then
    the return line calls str.get -> AttributeError, not ArmsMismatch.
    SHOULD: ArmsMismatch with a named reason."""
    with pytest.raises(G.ArmsMismatch):
        G._check_retrain_effective({"case": "S"}, {"retrain_arms": "fresh_vs_stale"})


# ---------------------------------------------------------------- A4 calibration-pools --------
@pytest.fixture
def box(request):
    d = REPO / "data" / f"attack_s294a_{request.node.name}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _arms_result(d: Path, dataset_sha, k=5):
    parts = []
    for o in (7, 8):
        for arm in ("incumbent", "challenger"):
            pf = d / f"pools_{arm}_{o}.jsonl"
            pf.write_text(json.dumps({"target": {"combined_index": 100 * o},
                                      "pool": list(range(o, o + k))}) + "\n")
            parts.append({"arm": arm, "origin": o, "pools": {"path": str(pf), "sha256": POOLS.sha256_file(pf)}})
    R = {"schema": "tfm.wf_arms_result.v1", "primary_k": k, "origins": [7, 8],
         "dataset": {"sha256": dataset_sha}, "partitions": parts}
    R["result_sha256"] = POOLS._canon_sha(R)
    rp = d / "arms_result.json"
    rp.write_text(json.dumps(R))
    return rp


def test_A4_appended_copy_of_reserved_dataset_is_accepted(box):
    """The gate treats a verified copy/append/prefix of the reserved dataset as the reserved
    dataset (reservation_dataset_match sha_or_key_prefix, walk_forward_gate.py:784-797: such a
    file is what a counted try reads). calibration-pools refuses only the exact reserved sha256
    (wf_arm_pools.py:93-97), so the arms result of a counted try on daily3.json after one new
    draw (a different sha256) is accepted, and its real slice-A pools become calibration pools.
    Stand-in here: a synthetic gate config whose reserved file is X, and an arms result on X plus
    one appended row. SHOULD: refused (bind the dataset as the gate does, or require a synthetic
    marker)."""
    base_rows = [{"date": f"2000-01-{i + 1:02d}", "session": "m", "draw": [1, 2, 3]} for i in range(5)]
    grown = base_rows + [{"date": "2000-01-06", "session": "m", "draw": [4, 5, 6]}]
    x = json.dumps(base_rows).encode()
    y = json.dumps(grown).encode()
    gc = json.loads(GATE_CFG.read_bytes())
    gc["reservation"]["dataset_sha256"] = hashlib.sha256(x).hexdigest()
    gcp = box / "gate_cfg.json"
    gcp.write_text(json.dumps(gc))
    rp = _arms_result(box, hashlib.sha256(y).hexdigest())
    out = box / "cal.jsonl"
    rc = POOLS.main(["calibration-pools", "--arms-result", str(rp), "--per-block-pool", "first_target",
                     "--gate-config", str(gcp), "--out", str(out)])
    assert rc == 2 and not out.exists(), "an arms result on an append of the reserved dataset was accepted"
