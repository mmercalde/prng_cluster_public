"""Attack s101x item 7, sub-agent X1: RESERVATION and LEAKAGE (second attack, after the s99f fix).

Each test asserts the CORRECT behaviour. A test named test_X1_<n>_* that FAILS on the tree shows
a defect; test_X1_CONTROL_* tests are things that held. Synthetic data only: every dataset here
is made by tests/fixtures/wf_gate/u4/u4_fixtures.py (arithmetic draws). The one control that
touches the real dataset reads only its (date, session) keys and its sha256, as the reservation
module itself does, and prints nothing.

Helpers reused: tests/fixtures/wf_gate/u4/u4_fixtures.py (configs, journals, declarations, runs,
generations), the pattern of tests/test_walk_forward_gate_attack_res.py / _attack_leak.py.
"""
import contextlib
import datetime as dt
import io
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "scripts" / "diagnostics"))
sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u4"))

import u4_fixtures as fx                                     # noqa: E402
sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u2"))
from unit_isolation import real, real_units  # noqa: E402,F401 [s99f4 H-1] real units per test
GR = real("utils.gate_reservation")
SH = real("utils.search_horizon")

N = 200
A = (80, 120)
B = (120, 160)
COMMITTED = json.loads((TREE / "configs" / "walk_forward_gate.json").read_text())
COMMITTED_PURPOSES = COMMITTED["reservation"]["gate_try_purposes"]
COMMITTED_FOREIGN = COMMITTED["reservation_foreign_dataset"]


def code(fn, *a, **k):
    try:
        fn(*a, **k)
    except Exception as e:                                   # noqa: BLE001
        return getattr(e, "code", type(e).__name__)
    return None


@pytest.fixture
def sb(tmp_path, monkeypatch):
    rows = fx.make_rows(N)
    ds = tmp_path / "daily3.json"
    sha = fx.write_rows(ds, rows)
    state = tmp_path / "gate_state"
    cfg = fx.make_config(tmp_path / "walk_forward_gate.json", rows, sha,
                         fx.default_slices(A, B, rows), state_root=state,
                         gate_try_purposes=COMMITTED_PURPOSES,
                         reservation_foreign_dataset=COMMITTED_FOREIGN)
    monkeypatch.setattr(GR, "default_config_path", lambda: cfg)
    GR._BINDING_CACHE.clear()
    yield {"dir": tmp_path, "rows": rows, "ds": ds, "sha": sha, "state": state, "cfg": cfg}
    GR._BINDING_CACHE.clear()


def _midday_anchor_inside_A(rows, off=2):
    mid = [i for i, r in enumerate(rows) if r["session"] == "midday"]
    return next(k for k, i in enumerate(mid) if i >= A[0] + off)


# =========================================================================== X1-1
def _gate_cfg(tmp, *, dataset, rows_reserved, reserved_path):
    """A gate config built from the committed one (as tests/fixtures/wf_gate/u2/harness.py
    does), with the committed reservation settings, slices with dates, and wf.base_args naming
    `dataset` (the try's dataset)."""
    cfg = json.loads(json.dumps(COMMITTED))
    rsha = fx.sha256_file(reserved_path)
    n = len(rows_reserved)
    a, b = (n // 5 * 2, n // 5 * 4), (n // 5 * 4, n)
    cfg.update({
        "state_root": str(tmp / "gate_state"),
        "slices": {"A": {"start": a[0], "end": a[1], "state": "active",
                         "dates": [rows_reserved[a[0]]["date"], rows_reserved[a[1] - 1]["date"]]},
                   "B": {"start": b[0], "end": b[1], "state": "sealed",
                         "dates": [rows_reserved[b[0]]["date"], rows_reserved[b[1] - 1]["date"]]}},
        "reservation": dict(COMMITTED["reservation"], dataset_path=str(reserved_path),
                            dataset_sha256=rsha, record_count=n,
                            date_session_map_sha256=fx.key_map_sha(rows_reserved)),
        "inspected_seed": {"source": "x1 fixture", "spans": [[0, 10]]},
    })
    cfg["reservation"].pop("verified_prefixes", None)
    cfg["wf"] = dict(cfg["wf"], base_args=["--dataset", str(dataset), "--dataset-sha256",
                                           fx.sha256_file(dataset), "--block-length", "600"])
    p = tmp / "gate_cfg.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p, a


def test_X1_1_gate_try_declared_on_foreign_dataset_is_not_refused(tmp_path, monkeypatch):
    """Committed config: reservation_foreign_dataset admit_disjoint_dates. declare_try binds
    wf's --dataset with check_dataset(purpose="gate_try") (agents/walk_forward_gate.py:635) and
    never reads binding["offset_valid"]. A dataset whose dates all lie outside the slices'
    dates binds as foreign_disjoint_dates (offset_valid False), and run_try's own
    check_range(purpose="gate_try") then returns at gate_reservation.py:575-580 BEFORE any slice
    or gate_try check. So the try would grade positions [A) of a dataset that is not the
    reserved one (no draw of A is in it), and a PASS would close A.
    Expected: a gate try is refused at the dataset binding (offset_valid False / foreign)."""
    sys.path.insert(0, str(TREE))
    from agents import walk_forward_gate as G
    reserved_rows = fx.make_rows(3000)
    reserved = tmp_path / "reserved.json"
    fx.write_rows(reserved, reserved_rows)
    foreign_rows = fx.make_rows(3000, start=dt.date(2040, 1, 1))       # dates after every slice
    foreign = tmp_path / "foreign.json"
    fx.write_rows(foreign, foreign_rows)
    cp, a = _gate_cfg(tmp_path, dataset=foreign, rows_reserved=reserved_rows,
                      reserved_path=reserved)
    GR._BINDING_CACHE.clear()
    # [s104a owner F5] this test's config stands in for the committed one (declare_try now
    # refuses a non-committed reservation first, which would hide the binding check)
    monkeypatch.setattr(GR, "default_config_path", lambda: cp)
    # unit-level fact 1: the binding the gate takes is foreign, offsets not valid
    b = GR.check_dataset(foreign, purpose="gate_try", config_path=cp)
    assert b["match"] == "foreign_disjoint_dates" and b["offset_valid"] is False
    # unit-level fact 2: run_try's check of the span with an unverifiable gate_try returns
    bogus = {"slice": "A", "try_index": 1, "declaration_sha256": "0" * 64}
    unit = code(GR.check_range, a[0], a[1], purpose="gate_try", dataset_path=foreign,
                gate_try=bogus, config_path=cp)
    # the gate itself
    cfg = G.load_gate_config(cp)
    iom = G._io()
    paths = iom.gate_paths(cfg, TREE)
    ch = {"schema": "tfm.gate.challenger.v1", "case": "S", "slice": "A",
          "changes": {"step2_apply": "on"}}
    try:
        G.declare_try(paths, cfg, ch)
        got = None
    except Exception as e:                                   # noqa: BLE001
        got = (getattr(e, "code", type(e).__name__), str(e)[:300])
    at_binding = got is not None and any(w in got[1] for w in (
        "DATASET_MISMATCH", "offset_valid", "foreign", "not the reserved dataset"))
    assert at_binding and unit is not None, (
        f"X1-1: a gate try on a dataset that is not the reserved one passed the dataset binding "
        f"(binding {b['match']}, offset_valid {b['offset_valid']}); declare_try went on and "
        f"stopped at {got}; check_range(purpose=gate_try) over A {a} with a never-declared "
        f"gate_try returned {unit!r} (None = admitted)")


def test_X1_CONTROL_gate_try_on_key_altered_reserved_dataset_refused(tmp_path):
    """Control: the reserved dataset with one session label altered (dates inside the slices)
    is refused DATASET_MISMATCH even under admit_disjoint_dates."""
    reserved_rows = fx.make_rows(3000)
    reserved = tmp_path / "reserved.json"
    fx.write_rows(reserved, reserved_rows)
    alt = [dict(r) for r in reserved_rows]
    alt[5]["session"] = "Midday"
    altp = tmp_path / "alt.json"
    fx.write_rows(altp, alt)
    cp, a = _gate_cfg(tmp_path, dataset=altp, rows_reserved=reserved_rows, reserved_path=reserved)
    GR._BINDING_CACHE.clear()
    assert code(GR.check_dataset, altp, purpose="gate_try", config_path=cp) == "DATASET_MISMATCH"


# =========================================================================== builder helpers
def _builder(sb, monkeypatch, T):
    """A builder fixture (as test_walk_forward_gate_attack_leak.py _builder_fixture) whose
    out-dir stays under pytest's basetemp: check_out_dir (the data/ rule, not under test here)
    is replaced by a function that returns the tmp out-dir, so nothing is written in the tree."""
    import numpy as np
    import e2e_step3_selftest as st3
    import e2e_build_run_copy as bl
    d = sb["dir"] / f"bfx_{T}"
    d.mkdir()
    rng = np.random.default_rng(7)
    rows = 50
    cols = {k: rng.uniform(0, 1, rows) for k, _ in st3.CONTRACT}
    cols["seeds"] = rng.choice(2**32 - 1, size=rows, replace=False)
    arrays = {k: np.asarray(cols[k]).astype(t) for k, t in st3.CONTRACT}
    npz = d / "survivors.npz"
    np.savez(npz, **arrays)
    draws = [r["draw"] for r in sb["rows"]]
    (d / "train.json").write_text(json.dumps(draws[:T]))
    (d / "hold.json").write_text(json.dumps(draws[T:]))
    monkeypatch.setattr(bl, "check_out_dir", lambda out, extra: Path(out).resolve())
    return bl, {"npz": npz, "digest": fx.sha256_file(npz), "train": d / "train.json",
                "hold": d / "hold.json", "out": d / "out"}


def _run_builder(bl, b, sb, label_count, extra=()):
    argv = ["--npz", str(b["npz"]), "--generation-digest", b["digest"], "--train-history",
            str(b["train"]), "--holdout-history", str(b["hold"]), "--dataset", str(sb["ds"]),
            "--label-start", "0", "--label-count", str(label_count), "--grade-sessions", "all",
            "--out-dir", str(b["out"])] + list(extra)
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        rc = bl.main(argv)
    lab = None
    if rc == 0 and (b["out"] / "run_record.json").is_file():
        lab = json.loads((b["out"] / "run_record.json").read_text())["blocks"]["label_block"]
    return rc, lab, err.getvalue()[-400:]


# =========================================================================== X1-2
def test_X1_2a_open_try_gate_try_is_a_bearer_token_for_hand_run_builder(sb, monkeypatch):
    """While a try on A is open (TRY_DECLARED, no TRY_ENDED), ANY process that names its
    {slice, try_index, declaration_sha256} reads A: e2e_build_run_copy.py takes the gate_try
    as a plain CLI argument (--gate-try, :311-316) and step3_label_block is a committed gate
    purpose. A hand-run builder (no gate, no gate child context) labels rows of A before the
    try is graded. e2e_walk_forward.py:1299-1302 states the design: the gate try 'is NOT an
    argument ... so a hand-run wf can not name one'. The builder breaks that rule.
    Expected: a gate_try reaching the builder from anything but the gate's own child channel
    is refused."""
    gt = fx.plant_declaration(sb["state"], "A", 1, journal=True)        # the gate's open try
    gt.pop("child_token", None)          # [s104a] the attacker knows the try, not its token
    bl, b = _builder(sb, monkeypatch, A[0])
    monkeypatch.delenv("WF_GATE_HOOK_CONTEXT", raising=False)
    rc, lab, err = _run_builder(bl, b, sb, 20, ["--gate-try", json.dumps(gt)])
    assert rc != 0, (f"X1-2a: a hand-run builder (no gate context) with an open try's gate_try "
                     f"wrote a Step 3 label block {lab and lab['combined_index']} inside active "
                     f"slice A {A}")


def test_X1_2b_open_try_gate_try_reaches_wf_hook_from_hand_set_env(sb, monkeypatch):
    """agents/walk_forward_gate.check_reservation (the wf hook) takes the gate_try from the
    environment variable WF_GATE_HOOK_CONTEXT. Nothing ties that variable to the gate: a
    hand-run wf (or any process) that sets it to an open try's gate_try has A admitted
    (purpose wf_arms). The comment at e2e_walk_forward.py:1300-1302 says a hand-run wf can
    not name one. Expected: refused outside the gate's own child."""
    from agents import walk_forward_gate as G
    gt = fx.plant_declaration(sb["state"], "A", 1, journal=True)
    gt.pop("child_token", None)          # [s104a] the attacker knows the try, not its token
    monkeypatch.setenv("WF_GATE_HOOK_CONTEXT", json.dumps({"config_path": str(sb["cfg"]),
                                                           "gate_try": gt}))
    ranges = [{"origin": 0, "train": [0, A[0]], "labels": [A[0], A[0] + 10],
               "grade": [A[0] + 10, A[1]]}]
    c = code(G.check_reservation, str(sb["ds"]), sb["sha"], ranges, "wf_arms")
    assert c is not None, ("X1-2b: a process that set WF_GATE_HOOK_CONTEXT by hand to an open "
                           "try's gate_try had labels and grade rows of active slice A admitted")


def test_X1_CONTROL_builder_without_gate_try_refuses_label_in_A(sb, monkeypatch):
    bl, b = _builder(sb, monkeypatch, A[0])
    rc, lab, err = _run_builder(bl, b, sb, 20)
    assert rc == 2 and "ACTIVE_SLICE_OUTSIDE_TRY" in err


def test_X1_CONTROL_builder_ended_try_refuses(sb, monkeypatch):
    gt = fx.plant_declaration(sb["state"], "A", 1, journal=True)
    fx.end_try(sb["state"], "A", 1)
    bl, b = _builder(sb, monkeypatch, A[0])
    rc, lab, err = _run_builder(bl, b, sb, 20, ["--gate-try", json.dumps(gt)])
    assert rc == 2 and "GATE_TRY_UNVERIFIED" in err


# =========================================================================== X1-3
def _released_copy(sb):
    c = json.loads(sb["cfg"].read_text())
    for s in c["slices"].values():
        s["state"] = "released"
    p = sb["dir"] / "my_own_gate_config.json"
    p.write_text(json.dumps(c))
    return p


def test_X1_3a_builder_gate_config_flag_replaces_the_reservation(sb, monkeypatch):
    """e2e_build_run_copy.py --gate-config (s99f3, :305-308) reads the reservation from any
    file the caller names; it is only checked to be a file. A config with A and B 'released'
    turns the reservation off for that run: the label block inside A is admitted with no
    gate try, and A/B grade rows are written. The module promise is 'NO flag and NO off
    switch' (utils/gate_reservation.py:8-9). Expected: refused (only the committed config, or
    the config the gate's own child context names)."""
    bl, b = _builder(sb, monkeypatch, A[0])
    rc, lab, err = _run_builder(bl, b, sb, 20, ["--gate-config", str(_released_copy(sb))])
    assert rc != 0, (f"X1-3a: --gate-config naming a hand-written config released A: label "
                     f"block {lab and lab['combined_index']} inside A {A} written, no gate try")


def test_X1_3b_wf_hook_config_path_from_env_replaces_the_reservation(sb, monkeypatch):
    """The wf hook check_reservation reads config_path from WF_GATE_HOOK_CONTEXT; a hand-set
    value naming a config with A released admits every A range with no gate try (purpose
    wf_arms). Expected: refused."""
    from agents import walk_forward_gate as G
    monkeypatch.setenv("WF_GATE_HOOK_CONTEXT", json.dumps({"config_path": str(_released_copy(sb))}))
    ranges = [{"origin": 0, "train": [0, A[0]], "labels": [A[0], A[0] + 10],
               "grade": [A[0] + 10, B[1]]}]
    c = code(G.check_reservation, str(sb["ds"]), sb["sha"], ranges, "wf_arms")
    assert c is not None, ("X1-3b: WF_GATE_HOOK_CONTEXT config_path naming a hand-written "
                           "config admitted A and B to wf_arms with no gate try")


# =========================================================================== X1-4 / X1-5 horizon
def test_X1_4_one_null_offset_trial_row_silences_the_trial_table_cross_check(sb):
    """utils/search_horizon.py:372-376: the trial-table cross-check (s99f R-9) is computed in
    try/except HorizonError -> tt = None. _trial_table_span raises HORIZON_UNKNOWN on ANY row
    with a NULL offset/window_size (:327-328), so one such row (database_system.py
    write_step1_trial writes params.get('offset'), NULL for a trial with no params) drops
    every row of the run, including one that read inside A. cross_check.agrees becomes None
    and check_against_slice admits. The same table without the NULL row refuses
    HORIZON_CROSS_CHECK_DISAGREES. Expected: refused (a malformed row is not 'no telemetry')."""
    run = fx.make_run(sb["dir"] / "run", sb["rows"])
    k = _midday_anchor_inside_A(sb["rows"])
    inside = {"offset": k, "window_size": 3, "session": "midday"}
    g_ctrl = fx.add_generation(run, "gen-ctrl", run_id="run-ctrl",
                               search_space=fx.pinned_space(1, 3, ["midday"]), trial_rows=[inside])
    h0 = SH.horizon_exclusive(g_ctrl, source="search_bounds", dataset_path=run["dataset"])
    assert code(SH.check_against_slice, h0, *A) == "HORIZON_CROSS_CHECK_DISAGREES"   # control
    g = fx.add_generation(run, "gen-x", run_id="run-x",
                          search_space=fx.pinned_space(1, 3, ["midday"]),
                          trial_rows=[{"offset": None, "window_size": 3, "session": "midday"},
                                      inside])
    h = SH.horizon_exclusive(g, source="search_bounds", dataset_path=run["dataset"])
    c = code(SH.check_against_slice, h, *A)
    assert c is not None, (f"X1-4: one NULL-offset telemetry row hid a trial-table read inside A "
                           f"(cross_check {h['cross_check']}, horizon {h['horizon_exclusive']} "
                           f"admitted for A {A})")


def test_X1_5_trial_row_session_unknown_takes_the_least_reaching_option(sb):
    """search_horizon.py:329-332: a trial-table row whose session is not 'midday'/'evening'
    is mapped to the union [['midday','evening']]; a NULL session takes the worst case over
    every option. window_optimizer_integration_final.py:3525-3527 writes the literal
    'unknown' when session_idx cannot be mapped. For a given anchor the union window ends at
    the EARLIEST combined index, so an 'unknown' row whose single-session window reads into
    A is counted as clean. Expected: an unmapped session is the worst case (as NULL is)."""
    run = fx.make_run(sb["dir"] / "run", sb["rows"])
    k, w = 50, 3                       # union [50, 53) is clean; midday/evening reach ~105 (in A)
    keys = SH._Keys(run["dataset"])
    assert keys.window(k, w, ["midday", "evening"])[1] <= A[0]
    assert keys.window(k, w, ["midday"])[1] > A[0] + 1
    auth = fx.pinned_space(45, 10, ["midday", "evening"])   # authority [45, 55): covers the union
    g_null = fx.add_generation(run, "gen-null", run_id="run-null", search_space=auth,
                               trial_rows=[{"offset": k, "window_size": w, "session": None}])
    h0 = SH.horizon_exclusive(g_null, source="search_bounds", dataset_path=run["dataset"])
    assert code(SH.check_against_slice, h0, *A) is not None                    # NULL: refused
    g = fx.add_generation(run, "gen-unk", run_id="run-unk", search_space=auth,
                          trial_rows=[{"offset": k, "window_size": w, "session": "unknown"}])
    h = SH.horizon_exclusive(g, source="search_bounds", dataset_path=run["dataset"])
    c = code(SH.check_against_slice, h, *A)
    assert c is not None, (f"X1-5: a trial row with session 'unknown' was read as the union "
                           f"(trial_table {h['cross_check']['trial_table']}), admitted for A {A}; "
                           f"the same row with NULL session is refused")


def test_X1_6_partial_null_parent_reference_is_read_as_a_root(sb):
    """generation_chain stops when parent_generation_id is null/absent (search_horizon.py:163)
    and never reads parent_artifact_sha256. utils/run_finalizer.py:1188-1199 refuses a
    partially null parent reference (parent_generation_id null, parent_artifact_sha256 set).
    A child whose provenance keeps the parent's artifact sha but lost its id is taken as a
    root, so its parent's reads inside A are dropped. Expected: PARENT_CHAIN_BROKEN."""
    run = fx.make_run(sb["dir"] / "run", sb["rows"])
    k = _midday_anchor_inside_A(sb["rows"])
    gp = fx.add_generation(run, "gen-parent", search_space=fx.pinned_space(k, 3, ["midday"]))
    ch = fx.add_generation(run, "gen-child", parent="gen-parent",
                           search_space=fx.pinned_space(1, 3, ["midday"]))
    honest = SH.horizon_exclusive(ch, source="search_bounds", dataset_path=run["dataset"])
    assert code(SH.check_against_slice, honest, *A) == "HORIZON_INSIDE_SLICE"   # control
    pv = json.loads((ch / "provenance.json").read_text())
    pv["parent_artifact_sha256"] = json.loads((gp / "provenance.json").read_text())["artifact_sha256"]
    pv["parent_generation_id"] = None
    (ch / "provenance.json").write_text(json.dumps(pv, sort_keys=True))
    c = code(SH.horizon_exclusive, ch, source="search_bounds", dataset_path=run["dataset"])
    if c is None:
        c = code(SH.check_against_slice,
                 SH.horizon_exclusive(ch, source="search_bounds", dataset_path=run["dataset"]), *A)
    assert c is not None, ("X1-6: parent_generation_id null with parent_artifact_sha256 set was "
                           "read as a root; the parent's read inside A was dropped")


# =========================================================================== X1-7 / X1-8 selfplay
def _selfplay_setup(sb):
    run = fx.make_run(sb["dir"] / "run", sb["rows"])
    k = _midday_anchor_inside_A(sb["rows"])
    dirty = fx.add_generation(run, "gen-dirty", search_space=fx.pinned_space(k, 3, ["midday"]))
    clean = fx.add_generation(run, "gen-clean", search_space=fx.pinned_space(1, 3, ["midday"]))
    sp = sb["dir"] / "selfplay_in"
    sp.mkdir()
    surv = sp / "survivors_with_scores.json"
    surv.write_text("[]")
    return run, dirty, clean, sp, surv


def _orch(SO, gdir=None, ds=None):
    o = SO.SelfplayOrchestrator.__new__(SO.SelfplayOrchestrator)
    c = SO.SelfplayConfig()
    c.survivors_generation_dir = None if gdir is None else str(gdir)
    c.survivors_dataset = None if ds is None else str(ds)
    o.config = c
    return o


def test_X1_7_selfplay_generation_dir_not_bound_to_the_survivors_input(sb):
    """selfplay_orchestrator.py:897-906: survivors_generation_dir (config or
    --survivors-generation-dir) is used as given; nothing ties it to the survivors input. The
    survivors sit beside an NPZ of a generation whose search read inside A (the auto-resolved
    generation, refused - control); naming a clean generation instead admits them.
    Expected: a named generation that differs from the survivors' own NPZ generation refuses."""
    import selfplay_orchestrator as SO
    run, dirty, clean, sp, surv = _selfplay_setup(sb)
    (sp / "bidirectional_survivors_binary.npz").symlink_to(dirty / "bidirectional_survivors_binary.npz")
    assert code(_orch(SO)._check_survivors_reservation, str(surv)) is not None     # control
    c = code(_orch(SO, gdir=clean, ds=run["dataset"])._check_survivors_reservation, str(surv))
    assert c is not None, ("X1-7: survivors whose NPZ is a generation that read inside A were "
                           "admitted because survivors_generation_dir named a clean generation")


def test_X1_8_selfplay_reservation_cache_keyed_by_path_only(sb):
    """selfplay_orchestrator.py:893-896 caches the check by the survivors PATH. Every episode
    reuses config.survivors_input (:845). When the survivors at that path are replaced
    between episodes (here: the NPZ link now names a generation that read inside A), the
    cached admission is returned and the new survivors are not checked.
    Expected: the second check refuses."""
    import selfplay_orchestrator as SO
    run, dirty, clean, sp, surv = _selfplay_setup(sb)
    link = sp / "bidirectional_survivors_binary.npz"
    link.symlink_to(clean / "bidirectional_survivors_binary.npz")
    o = _orch(SO)
    assert code(o._check_survivors_reservation, str(surv)) is None                  # clean
    link.unlink()
    link.symlink_to(dirty / "bidirectional_survivors_binary.npz")
    surv.write_text('[{"seed": 1}]')                                   # new survivors file
    assert code(_orch(SO)._check_survivors_reservation, str(surv)) is not None     # fresh: refused
    c = code(o._check_survivors_reservation, str(surv))
    assert c is not None, ("X1-8: the replaced survivors (NPZ of a generation that read inside "
                           "A) were admitted from the per-path cache of the first episode")


# =========================================================================== controls
REAL_DATASET = Path("/home/michael/distributed_prng_analysis/daily3.json")


@pytest.mark.skipif(not REAL_DATASET.is_file(), reason="reserved dataset not on this host")
def test_X1_CONTROL_committed_reservation_values_match_the_live_dataset_keys():
    """CLAUDE.md rule 4: the committed values are checked live here (sha256, record count,
    key map, the 4402-row prefix key map, and every slice's index span against its dates).
    Only (date, session) keys and the file's sha256 are read; nothing is printed."""
    import hashlib
    raw = REAL_DATASET.read_bytes()
    res = COMMITTED["reservation"]
    assert hashlib.sha256(raw).hexdigest() == res["dataset_sha256"]
    rows = json.loads(raw)
    keys = [{"date": r["date"], "session": r["session"]} for r in rows]
    del rows, raw
    assert len(keys) == res["record_count"]
    assert GR.date_session_map_sha256(keys) == res["date_session_map_sha256"]
    for n, km in res["verified_prefixes"]["key_maps"].items():
        assert GR.date_session_map_sha256(keys[:int(n)]) == km
    for name, s in COMMITTED["slices"].items():
        d0, d1 = (GR.iso_date(x) for x in s["dates"])
        inside = [i for i, k in enumerate(keys) if d0 <= GR.iso_date(k["date"]) <= d1]
        assert inside == list(range(s["start"], s["end"])), name


def test_X1_CONTROL_committed_geometry_half_open_edges():
    cp = TREE / "configs" / "walk_forward_gate.json"
    a, b = COMMITTED["slices"]["A"], COMMITTED["slices"]["B"]
    ok = dict(purpose="step1_screen", config_path=cp)
    assert code(GR.check_range, 0, a["start"], **ok) is None
    assert code(GR.check_range, 0, a["start"] + 1, **ok) == "ACTIVE_SLICE_OUTSIDE_TRY"
    assert code(GR.check_range, a["end"] - 1, a["end"], **ok) == "ACTIVE_SLICE_OUTSIDE_TRY"
    assert code(GR.check_range, b["start"], b["start"] + 1, **ok) == "RESERVATION_OVERLAP"
    assert code(GR.check_range, b["end"] - 1, b["end"] + 5, **ok) == "RESERVATION_OVERLAP"
    assert code(GR.check_range, b["end"], COMMITTED["reservation"]["record_count"], **ok) is None
    # no declaration file under the committed state root: no gate try can verify (A14; [s104a
    # owner R1] the committed state_root is now the shared folder, which this never creates)
    gt = {"slice": "A", "try_index": 1, "declaration_sha256": "a" * 64}
    assert code(GR.check_range, a["start"], a["start"] + 5, purpose="gate_try", gate_try=gt,
                config_path=cp) == "GATE_TRY_UNVERIFIED"


def test_X1_CONTROL_gate_try_replay_and_span_tricks_refused(sb):
    st, ds, cp = sb["state"], sb["ds"], sb["cfg"]
    kw = dict(purpose="gate_try", dataset_path=ds, config_path=cp)
    gt1 = fx.plant_declaration(st, "A", 1, span=(80, 100), journal=True)
    assert code(GR.check_range, 80, 100, gate_try=gt1, **kw) is None          # the honest try
    assert code(GR.check_range, 90, 110, gate_try=gt1, **kw) == "ACTIVE_SLICE_OUTSIDE_TRY"
    # declaration sha of try 1 presented as try 2 (no TRY_DECLARED for 2)
    assert code(GR.check_range, 80, 90, gate_try=dict(gt1, try_index=2), **kw) == "GATE_TRY_UNVERIFIED"
    # a B try's declaration presented for A
    gtb = fx.plant_declaration(st, "B", 1, journal=True)
    assert code(GR.check_range, 80, 90, gate_try=dict(gtb, slice="A"), **kw) == "GATE_TRY_UNVERIFIED"
    assert code(GR.check_range, 80, 90, gate_try=gtb, **kw) is not None
    # purpose not in gate_try_purposes
    assert code(GR.check_range, 80, 90, purpose="step1_screen", dataset_path=ds,
                gate_try=gt1, config_path=cp) == "ACTIVE_SLICE_OUTSIDE_TRY"
    assert code(GR.check_range, 80, 90, purpose="no_such", dataset_path=ds,
                gate_try=gt1, config_path=cp) == "PURPOSE_UNKNOWN"
    # A and B in one range with a valid A try
    assert code(GR.check_range, 100, 130, gate_try=dict(gt1), **kw) is not None
    # a second TRY_DECLARED line for the same (slice, try) refuses
    fx.journal_append(st, {"type": "TRY_DECLARED", "slice": "A", "try_index": 1,
                           "declaration_sha256": gt1["declaration_sha256"]})
    assert code(GR.check_range, 80, 90, gate_try=gt1, **kw) == "GATE_TRY_UNVERIFIED"


def test_X1_CONTROL_journal_span_differs_from_declaration_refused(sb):
    st = sb["state"]
    d = st / "tries" / "A" / "1"
    d.mkdir(parents=True)
    p = d / "declaration.json"
    p.write_text(json.dumps({"slice": "A", "try_index": 1, "span": [80, 120]}, sort_keys=True))
    gt = {"slice": "A", "try_index": 1, "declaration_sha256": fx.sha256_file(p)}
    fx.journal_append(st, {"type": "TRY_DECLARED", "slice": "A", "try_index": 1,
                           "declaration_sha256": gt["declaration_sha256"], "span": [80, 90]})
    assert code(GR.check_range, 80, 100, purpose="gate_try", dataset_path=sb["ds"],
                gate_try=gt, config_path=sb["cfg"]) == "GATE_TRY_UNVERIFIED"


def test_X1_CONTROL_foreign_dates_must_be_iso(sb):
    for bad in ("06/13/2001", "2001-6-13", "2001-06-13T00:00", "２００１-06-13"):
        rows = fx.make_rows(30, start=dt.date(2040, 1, 1))
        rows[3]["date"] = bad
        p = sb["dir"] / "f.json"
        fx.write_rows(p, rows)
        GR._BINDING_CACHE.clear()
        c = code(GR.check_range, A[0], A[1], purpose="step1_screen", dataset_path=p,
                 config_path=sb["cfg"])
        assert c is not None, bad
    rows = fx.make_rows(30, start=dt.date(2040, 1, 1))
    rows[3]["date"] = sb["rows"][A[0] + 1]["date"]              # one row on an A date
    fx.write_rows(sb["dir"] / "g.json", rows)
    assert code(GR.check_dataset, sb["dir"] / "g.json", purpose="step1_screen",
                config_path=sb["cfg"]) == "DATASET_MISMATCH"


def test_X1_CONTROL_short_verified_prefix_keeps_range_checks(sb):
    p = sb["dir"] / "prefix.json"
    fx.write_rows(p, sb["rows"][:100])
    b = GR.check_dataset(p, purpose="step1_screen", config_path=sb["cfg"])
    assert b["match"] == "key_prefix_short" and b["offset_valid"] is True
    assert code(GR.check_range, 0, 100, purpose="step1_screen", dataset_path=p,
                config_path=sb["cfg"]) == "ACTIVE_SLICE_OUTSIDE_TRY"
    q = sb["dir"] / "prefix_bad.json"
    rr = [dict(r) for r in sb["rows"][:100]]
    rr[0]["session"] = "midday"
    fx.write_rows(q, rr)
    assert code(GR.check_dataset, q, purpose="step1_screen", config_path=sb["cfg"]) == "DATASET_MISMATCH"


def test_X1_CONTROL_selfplay_sieve_params_coordinator_window_refused(sb):
    for params in ({}, {"window_size": 100}, {"--offset": 5}, {"window_anchor": 3}):
        c = code(GR.check_sieve_params, params, coordinator_script="coordinator.py",
                 config_path=sb["cfg"])
        assert c == "KEY_MAP_UNVERIFIED", (params, c)


def test_X1_CONTROL_step1_split_checked_before_history_files_written():
    src = (TREE / "window_optimizer.py").read_text()
    i = src.index('purpose="step1_split"')
    j = src.index('("train_history.json", train_data)')
    assert i < j
