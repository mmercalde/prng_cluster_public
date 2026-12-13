"""[s298a] Attack on fix round s296a (gate-test older-model arm). Each test is a break: it FAILS on the
s296a package and passes once the break is closed. CPU, synthetic only, no real draw read.

Run: python -m pytest tests/attack_s298a/test_attack_s298a.py --basetemp <worktree>/data/pt_s298a
Scratch files go under <repo>/data/s298a_<test> and are removed.
"""
import copy
import gzip  # noqa: F401  (gzip case is a "holds" probe in the report, not a break)
import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tests" / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, _S = harness.load_gate()


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


WF = _load(REPO / "scripts" / "diagnostics" / "e2e_walk_forward.py", "wf_s298a")
POOLS = _load(REPO / "scripts" / "diagnostics" / "wf_arm_pools.py", "wf_arm_pools_s298a")
DRIVER = "scripts/diagnostics/e2e_walk_forward.py"
WF_REQUIRED = ["--dataset", "d.json", "--dataset-sha256", "0" * 64, "--npz", "n.npz",
               "--generation-digest", "0" * 64, "--sieve-window-end-index", "10",
               "--vote-harness-sha256", "0" * 64, "--vote-config-sha256", "0" * 64,
               "--grader-sha256", "0" * 64, "--out-dir", "o"]


def _cfg(base_args, cad=300, tol=5):
    return {"retrain_cadence_draws": cad, "retrain_block_tolerance_draws": tol,
            "wf": {"driver": DRIVER, "base_args": list(base_args), "arms_file_flag": "--arms-file",
                   "declaration_flag": "--gate-declaration"}}


# ------------------------------------------------------------------ F1: the warm-up block ----------
def _keys_with_single_session_date(n, single_at):
    """(date, session) keys: two sessions per date, except one date at `single_at` with one."""
    keys, i, d = [], 0, 0
    while i < n:
        per = 1 if i == single_at else 2
        for s in ("midday", "evening")[:per]:
            if i < n:
                keys.append((f"d{d:05d}", s))
                i += 1
        d += 1
    return keys


def test_B1_warmup_block_is_cut_but_not_recorded_or_held_to_the_tolerance():
    """The driver cuts a warm-up block before the first origin (e2e_walk_forward.py:695-698); its
    length is the age of the older model the incumbent votes with at the first origin (the first
    lag tested). The gate's declaration records and checks only the graded blocks
    (walk_forward_gate.py:957-972), and after the run reads only b_i/b_next (:1042). With a
    one-session date in the first block (slice B has one, keys counted by s298a), block 0 is 295
    (5 from cadence 300: declared) and the warm-up is 294 (6 from it: beyond tolerance 5)."""
    idx = _keys_with_single_session_date(1200, single_at=700)
    b0, rows0 = 600, 295
    assert idx[b0][0] != idx[b0 - 1][0] and idx[b0 + rows0][0] != idx[b0 + rows0 - 1][0]   # date changes
    a = types.SimpleNamespace(arms_file="x", retrain_arms="fresh_vs_stale", block_cut="date",
                              min_train_draws=1, labels_after_sieve="off")
    fr = {"label_window": "fixed", "label_draws": 10}
    wu = WF.retrain_warmup(a, fr, idx, {0: {"start_index": b0, "rows": rows0}}, [0], 0)
    assert wu["rows"] == 294                                       # the driver's real warm-up rule
    try:
        decl = G._retrain_declared(_cfg(["--block-length", "300"]), {"block_lengths": [rows0]})
    except G.GateError:
        return                                                     # refused: the break is closed
    # the break: the 294-draw lag the try tests is neither named nor checked
    assert wu["rows"] in decl["block_lengths_tested"] or decl["max_stray_draws"] >= abs(wu["rows"] - 300), \
        "warm-up block (the first lag tested) is not in the declaration's lengths nor held to the tolerance"


# ------------------------------------------------------------------ F2: options argparse adds ------
@pytest.mark.parametrize("tok", ["--hel", "--help"])
def test_B2_gate_misses_help_abbreviation_so_the_try_is_spent(tok):
    """argparse adds --help; the gate reads the driver's options from add_argument calls only
    (walk_forward_gate.py:1159-1172), so `--hel` / `--help` in wf.base_args pass the before-any-line
    check (:1213) and the driver then refuses (check_argv_settings) or prints help and exits 0 with
    no result: in both cases after TRY_DECLARED, a slice try spent as ERROR (s294a F2's harm)."""
    if tok == "--hel":
        with pytest.raises(WF.Refused):
            WF.check_argv_settings(WF_REQUIRED + [tok])            # the driver refuses it
    with pytest.raises(G.GateError):
        G._check_wf_base_args(_cfg(["--block-length", "300", tok]))


# ------------------------------------------------------------------ F6: copies that are not copies -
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
    d = REPO / "data" / f"s298a_{request.node.name.replace('[', '_').replace(']', '')}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _gate_cfg(box):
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
    return X, gcp


R20 = _rows(20)
COPIES = {
    "reordered": R20[::-1],
    "two_rows_swapped": [R20[1], R20[0]] + R20[2:],
    "middle_draw_removed": R20[:9] + R20[10:],
    "first_draw_removed": R20[1:],
    "session_respelled": [dict(r, session=r["session"].title()) for r in R20],
}


@pytest.mark.parametrize("name", sorted(COPIES))
def test_B3_calibration_pools_accepts_an_edited_copy_of_the_reserved_dataset(box, name):
    """bind_like_gate (wf_arm_pools.py:117-121) takes the reservation's DATASET_MISMATCH as
    "unrelated" and accepts. But _bind raises DATASET_MISMATCH also for a file that holds the
    slice's dates (gate_reservation.py:620-625: "record N has a date inside slice A's span"). A
    reordered copy, a copy with one draw removed, or with a session label re-spelled holds every
    slice draw and is accepted; its pools become calibration pools."""
    X, gcp = _gate_cfg(box)
    f = box / f"{name}.json"
    f.write_text(json.dumps(COPIES[name]))
    out = box / f"cal_{name}.jsonl"
    rc = POOLS.main(["calibration-pools", "--arms-result", str(_arms(box, f)), "--per-block-pool",
                     "first_target", "--gate-config", str(gcp), "--out", str(out)])
    assert rc == 2 and not out.exists(), f"{name}: an edited copy of the reserved dataset was accepted"


def test_B4_calibration_pools_binds_to_any_gate_config_the_caller_names(box):
    """The tool binds against the --gate-config the caller gives (wf_arm_pools.py:117), with no
    require_committed_reservation; the gate itself binds only under the committed config
    (walk_forward_gate.py:764 governed_config). A config copy whose reservation names another file
    lets the reserved file X itself through as 'unrelated'."""
    X, gcp = _gate_cfg(box)
    gc = json.loads(gcp.read_bytes())
    Y = box / "Y.json"
    Y.write_text(json.dumps(_rows(20, year=1991, off=3)))
    sys.path.insert(0, str(REPO))
    from utils import gate_reservation as res
    gc["reservation"].update(dataset_sha256=POOLS.sha256_file(Y), dataset_path=str(Y),
                             date_session_map_sha256=res.date_session_map_sha256(_rows(20, year=1991)))
    other = box / "other_cfg.json"
    other.write_text(json.dumps(gc))
    out = box / "cal_X.jsonl"
    rc = POOLS.main(["calibration-pools", "--arms-result", str(_arms(box, X)), "--per-block-pool",
                     "first_target", "--gate-config", str(other), "--out", str(out)])
    assert rc == 2 and not out.exists(), "the reserved file passed under a caller-chosen gate config"


def test_B5_gate_reads_calibration_pools_with_no_record_check(box):
    """The gate's _real_pools (walk_forward_gate.py:1873-1881) reads calibration_real_arm_pools as
    bare JSONL: no OUT.record.json, no producer, no dataset binding is checked. So the F6 refusal
    binds only an operator who runs wf_arm_pools.py; a hand-written file is read the same way."""
    p = box / "hand.jsonl"
    p.write_text("".join(json.dumps({"arm": a, "block": b, "pool": list(range(5))}) + "\n"
                         for b in (0, 1) for a in ("incumbent", "challenger")))
    cfg = {"calibration_real_arm_pools": str(p)}
    with pytest.raises(Exception):
        G._real_pools(cfg)


# ------------------------------------------------------------------ F3: origin labels -------------
def _og(*pairs):
    return [{"origin": o, "arms": [{"arm_id": "incumbent", "model_origin": inc},
                                   {"arm_id": "challenger", "model_origin": ch}]} for o, inc, ch in pairs]


@pytest.mark.parametrize("origins", [
    _og((5, "warmup", 5), (5, 5, 5)),                   # a repeated origin label: both arms on model 5
    _og(("warmup", "warmup", "warmup"), (6, "warmup", 6)),   # the first origin named "warmup"
])
def test_B6_model_origin_check_accepts_labels_that_do_not_name_one_model(origins):
    """_check_retrain_effective (walk_forward_gate.py:1010-1021) compares labels only. validate_arms_result
    (:1550-1560) checks b_i/b_next continuity, not that origin labels are distinct or are not the
    warm-up's. With a repeated label the second block's incumbent and challenger name the same
    model, yet the case R check passes. Defence in depth (the driver's own verifier and its sha in
    the declaration stand in front), same class as s294a F3."""
    with pytest.raises(G.ArmsMismatch):
        G._check_retrain_effective({"case": "R"}, {"retrain_arms": {"effective": "fresh_vs_stale",
                                                                    "lag_origins": 1}, "origins": origins})
