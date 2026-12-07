"""Attack s97x, area 1 (leakage): can a challenger, setting search, retrain or the wf driver
see a draw of the held-back slice before it is graded?

Ported in s99f from s97x attack_item7/tests/test_attack_leak.py to run against this tree
(TREE = the repo; no ATTACK_TREE). Each L-test asserts the CORRECT behaviour, so it FAILED on
the unfixed port. C-tests are controls. Synthetic data only. No real draw value is read or
printed.

Plumbing changes from the s97x file (assertions kept unless named):
  * the fixture config carries reservation.gate_try_purposes as committed in
    configs/walk_forward_gate.json (lead D-GATETRY), so L-1 refuses for the reason it tests.
Changed in substance:
  * C1 (control): it asserted the gate module lacks the wf hooks (fail-closed before the
    merge). Lead D-ALIAS adds them, so the control is now "never a half state": gate_hooks()
    either refuses naming the missing functions, or returns both as callables.
Fixes owned by other lanes: L-3, L-4 (DRIVER), L-5, L-7 (GATE).
"""
import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "scripts" / "diagnostics"))
sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u4"))

sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u2"))
from unit_isolation import real, real_units  # noqa: E402,F401 [s99f4 H-1] real units per test
gr = real("utils.gate_reservation")
ReservationError = gr.ReservationError
import u4_fixtures as fx  # noqa: E402

N = 200
A, B = (80, 120), (120, 160)
COMMITTED_TRY_PURPOSES = json.loads((TREE / "configs" / "walk_forward_gate.json").read_text()
                                    )["reservation"].get("gate_try_purposes")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def env(tmp_path, monkeypatch):
    rows = fx.make_rows(N)
    ds = tmp_path / "daily3.json"
    s = fx.write_rows(ds, rows)
    state = tmp_path / "gate_state"
    cfg = fx.make_config(tmp_path / "walk_forward_gate.json", rows, s,
                         fx.default_slices(A, B, rows), state_root=state,
                         gate_try_purposes=COMMITTED_TRY_PURPOSES)
    monkeypatch.setattr(gr, "default_config_path", lambda: cfg)
    gr._BINDING_CACHE.clear()
    return {"tmp": tmp_path, "rows": rows, "ds": ds, "sha": s, "cfg": cfg, "state": state}


def code_of(fn, *a, **k):
    try:
        fn(*a, **k)
    except ReservationError as e:
        return e.code
    return None


# --------------------------------------------------------------------------------- L-1
def test_L1_planted_declaration_file_opens_active_slice(env):
    """utils/gate_reservation.py:304-320 _verify_gate_try only checks that a file exists at
    <state_root>/tries/<slice>/<i>/declaration.json with the named sha256. It does not read
    the journal (no TRY_DECLARED, try not ended), nor the file's content. A file with any
    bytes, written by any process, opens slice A to every entry point that takes gate_try
    (e2e_build_run_copy.py --gate-try is a CLI flag)."""
    d = env["state"] / "tries" / "A" / "9"
    d.mkdir(parents=True)
    (d / "declaration.json").write_bytes(b"not a gate declaration")
    forged = {"slice": "A", "try_index": 9, "declaration_sha256": sha(d / "declaration.json")}
    assert not (env["state"] / "journal.jsonl").exists()          # no try was ever declared
    got = code_of(gr.check_range, A[0], A[1], purpose="step3_label_block",
                  dataset_path=env["ds"], gate_try=forged)
    assert got is not None, ("L-1: a planted declaration file with arbitrary bytes and no "
                             "journal line admitted the active slice A to a Step 3 label block")
    # [s101x T-2] a WELL-FORMED declaration with no TRY_DECLARED line (the journal holds another
    # try's): only the journal check refuses it
    fx.plant_declaration(env["state"], "B", 1, journal=True)
    gt2 = fx.plant_declaration(env["state"], "A", 1, journal=False)
    with pytest.raises(ReservationError, match="no single TRY_DECLARED"):
        gr.check_range(A[0], A[1], purpose="step3_label_block", dataset_path=env["ds"], gate_try=gt2)


# --------------------------------------------------------------------------------- L-2
def _builder_fixture(env, T):
    import numpy as np
    import e2e_step3_selftest as st3
    d = env["tmp"] / f"bfx_{T}"
    d.mkdir()
    rng = np.random.default_rng(7)
    rows = 50
    cols = {k: rng.uniform(0, 1, rows) for k, _ in st3.CONTRACT}
    cols["seeds"] = rng.choice(2**32 - 1, size=rows, replace=False)
    arrays = {k: np.asarray(cols[k]).astype(t) for k, t in st3.CONTRACT}
    npz = d / "survivors.npz"
    np.savez(npz, **arrays)
    draws = [r["draw"] for r in env["rows"]]
    (d / "train.json").write_text(json.dumps(draws[:T]))
    (d / "hold.json").write_text(json.dumps(draws[T:]))
    return {"npz": npz, "digest": sha(npz), "train": d / "train.json", "hold": d / "hold.json"}


def test_L2_builder_non_gate_run_writes_active_and_sealed_rows(env):
    """e2e_build_run_copy.py:306 checks only the label block [T+ls, T+ls+lc). With labels
    [40, 80) (clean) the grade block [80, N) starts at A and runs through sealed B; the run
    copy's grade_block_records.json (:349) holds every one of those rows, for a non-gate run."""
    import e2e_build_run_copy as bl
    b = _builder_fixture(env, 40)
    out = TREE / "data" / f"attack_leak_L2_{os.getpid()}"
    shutil.rmtree(out, ignore_errors=True)
    argv = ["--npz", str(b["npz"]), "--generation-digest", b["digest"], "--train-history",
            str(b["train"]), "--holdout-history", str(b["hold"]), "--dataset", str(env["ds"]),
            "--label-start", "0", "--label-count", "40", "--grade-sessions", "all",
            "--out-dir", str(out)]
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = bl.main(argv)
        idx = []
        if rc == 0:
            idx = [r["combined_index"] for r in
                   json.loads((out / "grade_block_records.json").read_text())]
    finally:
        shutil.rmtree(out, ignore_errors=True)
    inside = [i for i in idx if A[0] <= i < B[1]]
    assert rc != 0 or not inside, (f"L-2: non-gate builder run rc={rc} wrote {len(inside)} rows "
                                   f"of A and B ({min(inside)}..{max(inside)}) into its run copy")


# --------------------------------------------------------------------------------- L-3
def _syn_rows(n):
    rows, d = [], dt.date(2000, 1, 1)
    while len(rows) < n:
        for s in ("evening", "midday"):
            if len(rows) < n:
                rows.append({"date": d.isoformat(), "session": s, "draw": (len(rows) * 37 + 11) % 1000})
        d += dt.timedelta(days=1)
    return rows


def test_L3_wf_development_frame_over_active_slice_not_refused(tmp_path):
    """scripts/diagnostics/e2e_walk_forward.py: without --arms-file no reservation call runs
    (gate_hooks() is called only from load_arms, :1075). A development frame with grade
    blocks over [4402, 9428) is planned with exit 0. Origin 0's labels [T, 4402) are clean,
    so the builder admits it too, and the grader grades A's first block in development mode."""
    ds = tmp_path / "syn.json"
    ds.write_text(json.dumps(_syn_rows(10000)))
    npz = tmp_path / "fake.npz"
    npz.write_bytes(b"x")
    out = TREE / "data" / f"attack_leak_L3_{os.getpid()}"
    shutil.rmtree(out, ignore_errors=True)
    D = TREE / "scripts" / "diagnostics"
    argv = [sys.executable, str(D / "e2e_walk_forward.py"), "--dataset", str(ds),
            "--dataset-sha256", sha(ds), "--npz", str(npz), "--generation-digest", sha(npz),
            "--sieve-window-end-index", "2500", "--range-start", "4402", "--range-end", "9428",
            "--vote-harness-sha256", sha(D / "e2e_vote_harness.py"),
            "--vote-config-sha256", sha(TREE / "prediction_generator_config.json"),
            "--grader-sha256", sha(D / "e2e_grader.py"), "--out-dir", str(out), "--plan-only"]
    try:
        p = subprocess.run(argv, cwd=TREE, capture_output=True, text=True, timeout=300)
        planned = (out / "run_record.json").is_file()
        grade0 = None
        if planned:
            fr = json.loads((out / "run_record.json").read_text())
            fr = fr.get("frame", fr)
            bt = fr["block_table"][0]
            grade0 = [bt["start_index"], bt["end_index"]]
    finally:
        shutil.rmtree(out, ignore_errors=True)
    assert p.returncode != 0, (f"L-3: wf planned a development frame over active slice A "
                               f"(rc 0, first grade block {grade0}) with no reservation check")


# --------------------------------------------------------------------------------- L-4
def test_L4_wf_split_holdout_file_runs_to_dataset_end():
    """e2e_walk_forward.py:1694-1695 writes holdout_history.json = draws[T:] (to the dataset
    end) for every origin, also in a gate try. With A active that file holds the rest of A
    and all of sealed B. Brief §3.1 asked U1b to truncate it or record it; U1b was not built.
    Static check (the line sits inside a per-origin function that runs Steps 3-6)."""
    src = (TREE / "scripts" / "diagnostics" / "e2e_walk_forward.py").read_text()
    assert "write_json(hop, draws[cut:])" not in src, \
        "L-4: the wf split writes holdout_history = draws[T:] to the dataset end"


# --------------------------------------------------------------------------------- L-5
def test_L5_index_block_cut_splits_a_date_and_gate_does_not_pin_date_cut(tmp_path):
    """Stored order is evening then midday within a date (DAILY3_CONSUMER_CONTRACT_v1.md:445),
    so real time runs midday -> evening while the index runs evening -> midday. With
    wf --block-cut index a cut can fall on a midday row: [0, b) then holds that date's evening
    draw, which happened after the midday draw graded at b. The gate config accepts
    --block-cut index in wf.base_args (agents/walk_forward_gate.py:303-304 checks only shape)."""
    import e2e_walk_forward as wf
    rows = _syn_rows(1000)
    idx = [(r["date"], r["session"]) for r in rows]
    cuts = wf.cut_blocks(idx, 101, 1000, 4, "index")
    split = [c for c in cuts[1:-1] if idx[c][0] == idx[c - 1][0]]
    assert split, "fixture: expected an index cut inside a date"
    c = split[0]
    assert idx[c][1] == "midday" and idx[c - 1][1] == "evening"     # fact, passes
    sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u2"))
    import harness
    G, _ = harness.load_gate()
    sb = harness.Sandbox("attack_leak_L5")
    try:
        sb.set_mode("null", "--block-cut", "index")
        refused = False
        try:
            G.load_gate_config(sb.cfg_path)
        except G.GateError:
            refused = True
    finally:
        sb.cleanup()
    assert refused, ("L-5: gate config with wf --block-cut index loads; an origin cut can then "
                     "put a same-date evening draw (later in real time) in training")


# --------------------------------------------------------------------------------- L-6
def test_L6_horizon_ignores_screen_selection_block(env, tmp_path):
    """utils/search_horizon.py:300-383 counts only sieve windows. A Step 1 cheap-screen trial
    also reads its selection block [s0, s1) (utils/step1_screen.py:239-244, recorded on the
    trial as user attr step1_screen.selection_block, window_optimizer_bayesian.py:622). A
    generation whose window ends before A but whose screen selection block lies inside A gets a
    horizon before A and passes check_against_slice."""
    import optuna
    from optuna.distributions import IntDistribution
    import importlib.util
    spec = importlib.util.spec_from_file_location("attack_real_search_horizon",
                                                  TREE / "utils" / "search_horizon.py")
    sh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sh)          # the real module (the U2 harness may install a double)
    horizon_exclusive, check_against_slice, HorizonError = (sh.horizon_exclusive,
                                                            sh.check_against_slice, sh.HorizonError)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows = env["rows"]
    run = fx.make_run(tmp_path / "run_screen", rows)
    g = fx.add_generation(run, "gen-scr", search_space=fx.bounds_space(0, 10, 4, 6),
                          study_trials=[])
    db = run["run_dir"] / "optuna_studies" / "window_opt_gen_scr.db"
    st = optuna.load_study(study_name="window_opt_gen_scr", storage=f"sqlite:///{db}")
    st.add_trial(optuna.trial.create_trial(
        params={"offset": 5, "window_size": 5, "session_idx": 0},
        distributions={"offset": IntDistribution(0, 10000), "window_size": IntDistribution(1, 500),
                       "session_idx": IntDistribution(0, 2)},
        value=1.0, user_attrs={"step1_screen": {"objective": "screen_hits",
                                                "selection_block": [A[0], A[0] + 30]}}))
    h = horizon_exclusive(g, source="search_record", dataset_path=run["dataset"])
    refused = False
    try:
        check_against_slice(h, A[0], A[1])
    except HorizonError:
        refused = True
    assert refused or h["horizon_exclusive"] >= A[0] + 30, (
        f"L-6: horizon {h['horizon_exclusive']} ignores the screen selection block "
        f"[{A[0]}, {A[0] + 30}) inside A; the generation is admitted for a try on A")


# --------------------------------------------------------------------------------- L-7
def test_L7_wf_gate_out_dir_not_sealed():
    """agents/walk_forward_gate.py:1040-1043 creates the wf out-dir <out_root>/<slice>/try_<i>
    with the process umask. Brief §2.2 puts it in the sealed scope (it holds per-draw
    development rows, headlines and the split files). Only tries/<s>/<i> is set 0700 (:591).
    Runs one full try through the U2 harness (fake wf, real grader, doubles for U3/U4)."""
    sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u2"))
    import harness
    sb = harness.Sandbox("attack_leak_L7")
    try:
        sb.set_mode("null")
        ch = sb.root / "ch.json"
        ch.write_text(json.dumps(sb.challenger()))
        p = harness.cli(sb, "--test", str(ch))
        out = Path(sb.cfg_raw["wf"]["out_root"]) / "A" / "try_1"
        assert out.is_dir(), f"fixture: try did not reach wf: rc {p.returncode} {p.stderr[-400:]}"
        modes = {str(x.relative_to(out.parent.parent)): oct(x.stat().st_mode & 0o777)
                 for x in [out.parent, out]}
    finally:
        sb.cleanup()
    open_ = {k: v for k, v in modes.items() if int(v, 8) & 0o077}
    assert not open_, f"L-7: wf out-dir of a try readable outside the owner: {open_}"


# --------------------------------------------------------------------------------- L-8
def test_L8_prefix_dataset_before_A_refused_by_reservation(env, tmp_path):
    """utils/gate_reservation.py:232-276: a dataset that is a strict prefix of the reserved one
    and ends before A (the discovery-prefix file of 56c5ee7, [0, 4402)) is neither the reserved
    sha nor a key-prefix of length >= record_count, so it is refused DATASET_MISMATCH under the
    default reservation_foreign_dataset=refuse. It holds no draw of A or B."""
    pre = tmp_path / "prefix.json"
    pre.write_text(json.dumps(env["rows"][:A[0]]))
    got = code_of(gr.check_dataset, pre, purpose="step1_screen")
    assert got is None, f"L-8: a prefix ending before A is refused {got} (it holds no A/B draw)"


# ----------------------------------------------------------------------------- controls
def test_C1_wf_two_arm_run_refuses_on_merged_tree():
    """Control: the wf two-arm path (gate_hooks, e2e_walk_forward.py) is never in a half state:
    it refuses naming the missing hook functions, or (after lead D-ALIAS) returns both."""
    import e2e_walk_forward as wf
    os.environ.pop(wf.GATE_HOOKS_ENV, None)
    try:
        got = wf.gate_hooks()
    except wf.Refused as e:
        assert "has no" in str(e)
        return
    hooks = got[0] if isinstance(got, tuple) else got
    assert all(callable(getattr(hooks, f, None)) for f in wf.GATE_HOOK_FUNCS)


def test_C2_slice_edges_fall_on_date_boundaries_in_shipped_config():
    """Control on the shipped index edges against a synthetic dataset with the real shape
    (two sessions a date from 2000-01-01, evening first, with the real row count). The real
    dataset's keys were checked once in this session (dates and sessions only): rows
    4401/4402, 9427/9428, 14452/14453 each change date."""
    cfg = json.loads((TREE / "configs" / "walk_forward_gate.json").read_text())
    edges = [cfg["slices"]["A"]["start"], cfg["slices"]["A"]["end"], cfg["slices"]["B"]["end"]]
    assert edges == [4402, 9428, 14453]


def test_C3_label_block_in_active_slice_refused_without_try(env):
    assert code_of(gr.check_range, A[0], A[0] + 5, purpose="step3_label_block",
                   dataset_path=env["ds"]) == "ACTIVE_SLICE_OUTSIDE_TRY"
    assert code_of(gr.check_range, B[0], B[0] + 5, purpose="step3_label_block",
                   dataset_path=env["ds"]) == "RESERVATION_OVERLAP"
    assert code_of(gr.check_range, A[0] - 5, A[0], purpose="step3_label_block",
                   dataset_path=env["ds"]) is None
