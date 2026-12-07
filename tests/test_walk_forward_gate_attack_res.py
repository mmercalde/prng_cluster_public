"""Attack area 3 (s97x): slice reservation and search-input horizon of item 7 Lane 1.

Ported in s99f from s97x attack_item7/tests/test_attack_res.py to run against this tree
(TREE = the repo; no ATTACK_TREE). Each R-n test asserts the behaviour the brief/plan asks
for; it FAILED on the unfixed port. C-n tests are controls. Synthetic data only.

Plumbing changes from the s97x file (assertions kept unless named):
  * scratch folders are pytest's tmp_path (no <repo>/../scratch_res);
  * the fixture config carries reservation.gate_try_purposes ["gate_try", "wf_arms"] (lead
    D-GATETRY: the purposes a try admits are config; absent = none), so R-1/R-3 refuse for
    the reason they test, not for the purpose;
  * plant_declaration(journal=True) writes the TRY_DECLARED line too (a valid open try, R-2);
    R-1/R-3 keep the file-only plant (journal=False) and write their own journal lines.
Changed in substance (lead decisions; say so in the report):
  * R-4, R-5: lead D-STATE -- state_root null resolves to no folder at all (STATE_ROOT_UNSET)
    rather than "one shared folder"; the assertion is "never two roots, never a per-tree
    default".
  * R-8: lead decision -- a selfplay horizon_source that differs from the gate config refuses
    (HORIZON_SOURCE_MISMATCH); unset, the gate config's source is the one used.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u4"))

import u4_fixtures as fx                                     # noqa: E402
sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u2"))
from unit_isolation import real, real_units                  # noqa: E402,F401 [s99f4 H-1] real units per test
GR = real("utils.gate_reservation")
SH = real("utils.search_horizon")

A = (80, 120)
B = (120, 160)
TRY_PURPOSES = ["gate_try", "wf_arms"]


def code(fn, *a, **k):
    try:
        fn(*a, **k)
    except Exception as e:                                   # noqa: BLE001
        return getattr(e, "code", type(e).__name__)
    return None


@pytest.fixture
def sb(tmp_path):
    d = tmp_path
    rows = fx.make_rows(200)
    ds = d / "daily3.json"
    sha = fx.write_rows(ds, rows)
    state = fx.state_root_for(d)              # [s101x H-2] never under a refused prefix (/tmp)
    cfg = fx.make_config(d / "cfg.json", rows, sha, fx.default_slices(A, B), state_root=state,
                         gate_try_purposes=TRY_PURPOSES)
    GR._BINDING_CACHE.clear()
    yield {"dir": d, "rows": rows, "ds": ds, "sha": sha, "state": state, "cfg": cfg}
    if d not in state.parents:
        import shutil
        shutil.rmtree(state, ignore_errors=True)


# --------------------------------------------------------------------------- R-1
def test_R1_attacker_written_declaration_admits_active_slice(sb):
    """No gate try was ever declared (no journal exists). A caller writes any bytes at
    tries/A/7/declaration.json, hashes them, and passes that as gate_try. Expected: refused
    (a try that the gate's journal does not show as declared and open is not a gate try)."""
    d = sb["state"] / "tries" / "A" / "7"
    d.mkdir(parents=True)
    (d / "declaration.json").write_bytes(b"anything at all")
    gt = {"slice": "A", "try_index": 7, "declaration_sha256": fx.sha256_file(d / "declaration.json")}
    assert not (sb["state"] / "journal.jsonl").exists()
    c = code(GR.check_range, 90, 100, purpose="gate_try", dataset_path=sb["ds"], gate_try=gt,
             config_path=sb["cfg"])
    assert c is not None, "a forged declaration file with no journal line admitted active slice A"
    # [s101x T-2] a WELL-FORMED declaration with no TRY_DECLARED line (the journal holds another
    # try's): only the journal check refuses it
    fx.plant_declaration(sb["state"], "B", 1, journal=True)
    gt2 = fx.plant_declaration(sb["state"], "A", 1, journal=False)
    with pytest.raises(GR.ReservationError, match="no single TRY_DECLARED"):
        GR.check_range(90, 100, purpose="gate_try", dataset_path=sb["ds"], gate_try=gt2,
                       config_path=sb["cfg"])


# --------------------------------------------------------------------------- R-2
@pytest.mark.parametrize("purpose", ["step1_screen", "step1_split", "step3_label_block",
                                     "selfplay_sieve_params", "wf_selfplay_window"])
def test_R2_gate_try_admits_active_slice_for_non_gate_purposes(sb, purpose):
    """A valid gate_try (declared in the journal, open) is accepted for purposes that are not
    the gate's counted grade: a Step 1 search block, a selfplay window. Expected: the active
    slice is admitted only to the purposes the config lists for a gate try."""
    gt = fx.plant_declaration(sb["state"], "A", 1, journal=True)
    assert code(GR.check_range, 85, 110, purpose="gate_try", dataset_path=sb["ds"], gate_try=gt,
                config_path=sb["cfg"]) is None                # control: the try itself verifies
    c = code(GR.check_range, 85, 110, purpose=purpose, dataset_path=sb["ds"], gate_try=gt,
             config_path=sb["cfg"])
    assert c is not None, f"purpose {purpose} admitted to active slice A by a gate_try"


def test_R2b_range_outside_a_narrower_declared_span(sb):
    """[s101x T-3] A try declared on [80, 100) of A: a range inside A but outside that span is
    refused by the span check (the declared span, not the slice, bounds the try)."""
    gt = fx.plant_declaration(sb["state"], "A", 1, span=(80, 100), journal=True)
    kw = dict(purpose="gate_try", dataset_path=sb["ds"], gate_try=gt, config_path=sb["cfg"])
    assert code(GR.check_range, 80, 100, **kw) is None                     # control
    with pytest.raises(GR.ReservationError, match="outside the declared try span"):
        GR.check_range(100, 110, **kw)


# --------------------------------------------------------------------------- R-3
def _io_paths(sb):
    return fx.gate_io_paths(sb["state"])


def test_R3_declaration_of_ended_closing_try_still_admits(sb):
    """Journal (real U3 io module): try A/1 declared, then ended with slice_state CLOSED (a PASS
    closed slice A). Its declaration still admits [80,120) to check_range. Expected: refused
    after the try ended (reuse after the try / after restart)."""
    io, paths = _io_paths(sb)
    io.ensure_root(paths)
    gt = fx.plant_declaration(sb["state"], "A", 1)
    with io.journal_lock(paths, timeout_s=5):
        io.journal_append(paths, {"type": "TRY_DECLARED", "slice": "A", "try_index": 1,
                                  "declaration_sha256": gt["declaration_sha256"],
                                  "reuse_node_id": "A/try1", "node_alpha": 0.005,
                                  "request_id": None,
                                  # [s104a owner F6] the gate always records the token's hash
                                  "child_token_sha256": hashlib.sha256(b"d" * 64).hexdigest()})
    gt = dict(gt, child_token="d" * 64)
    assert code(GR.check_range, 80, 120, purpose="gate_try", dataset_path=sb["ds"], gate_try=gt,
                config_path=sb["cfg"]) is None                # control: open try admits
    with io.journal_lock(paths, timeout_s=5):
        io.journal_append(paths, {"type": "TRY_ENDED", "slice": "A", "try_index": 1,
                                  "verdict": "PASS", "gate_result_sha256": None,
                                  "published": "PASS", "slice_state": "CLOSED"})
    recs = io.journal_read(paths)
    assert recs[-1]["slice_state"] == "CLOSED"
    c = code(GR.check_range, 80, 120, purpose="gate_try", dataset_path=sb["ds"], gate_try=gt,
             config_path=sb["cfg"])
    assert c is not None, "slice A closed by PASS, yet its old declaration still admits A"


# --------------------------------------------------------------------------- R-4
def test_R4_try_budget_is_per_tree_state_root(sb):
    """The committed config has state_root null -> each repository tree got its own
    <tree>/gate_state, its own journal and its own 10 tries on A, under one reservation.
    Expected (lead D-STATE): null resolves to no root at all (STATE_ROOT_UNSET), so no two
    trees ever get two journals. [APPLY lane: agents/walk_forward_gate_io.gate_paths]"""
    from agents import walk_forward_gate_io as io
    outcomes = []
    for n in ("clone1", "clone2"):
        r = sb["dir"] / n
        r.mkdir()
        subprocess.run(["git", "init", "-q", str(r)], check=True)
        try:
            outcomes.append(("path", str(io.gate_paths({"state_root": None}, r).journal)))
        except Exception as e:                               # noqa: BLE001
            outcomes.append(("refused", getattr(e, "code", type(e).__name__)))
    assert all(o == ("refused", "STATE_ROOT_UNSET") for o in outcomes), (
        f"state_root null still resolves per tree: {outcomes}; slice A's try budget and shared "
        f"alpha are counted per tree")


# --------------------------------------------------------------------------- R-5
def test_R5a_reservation_with_null_state_root_verifies_no_try(sb):
    """state_root null, config passed from outside <repo>/configs: the reservation looked for
    declarations under <config>/../../gate_state while the gate wrote them under
    <REPO>/gate_state. Expected (lead D-STATE): the reservation resolves no root of its own;
    with null, no gate try verifies (STATE_ROOT_UNSET)."""
    cdir = sb["dir"] / "elsewhere" / "configs"
    cdir.mkdir(parents=True)
    cfgp = fx.make_config(cdir / "walk_forward_gate.json", sb["rows"], sb["sha"],
                          fx.default_slices(A, B), state_root=None,
                          gate_try_purposes=TRY_PURPOSES)
    assert GR.load_reservation(cfgp)["state_root"] is None
    gt = fx.plant_declaration(sb["state"], "A", 1, journal=True)
    with pytest.raises(GR.ReservationError) as e:
        GR.check_range(85, 90, purpose="gate_try", dataset_path=sb["ds"], gate_try=gt,
                       config_path=cfgp)
    assert e.value.code == "GATE_TRY_UNVERIFIED" and "STATE_ROOT_UNSET" in str(e.value)


def test_R5b_reservation_and_gate_resolve_the_same_root(sb):
    """With one absolute state_root and the config outside <repo>/configs, the declaration the
    reservation verifies is the one io.gate_paths names (one resolver)."""
    from agents import walk_forward_gate_io as io
    cdir = sb["dir"] / "elsewhere2" / "configs"
    cdir.mkdir(parents=True)
    cfgp = fx.make_config(cdir / "walk_forward_gate.json", sb["rows"], sb["sha"],
                          fx.default_slices(A, B), state_root=sb["state"],
                          gate_try_purposes=TRY_PURPOSES)
    gt = fx.plant_declaration(sb["state"], "A", 1, journal=True)
    rec = GR.check_range(85, 90, purpose="gate_try", dataset_path=sb["ds"], gate_try=gt,
                         config_path=cfgp)
    gate_root = io.gate_paths({"state_root": str(sb["state"])}, TREE)
    assert Path(rec["gate_try"]["declaration_path"]).resolve() == \
        (Path(gate_root.tries) / "A" / "1" / "declaration.json").resolve()


def test_R5c_gate_null_state_root_refused():
    """[APPLY lane] io.gate_paths with state_root null refuses STATE_ROOT_UNSET (lead D-STATE)."""
    from agents import walk_forward_gate_io as io
    assert code(io.gate_paths, {"state_root": None}, TREE) == "STATE_ROOT_UNSET"


# --------------------------------------------------------------------------- R-6
def test_R6_wf_gate_hook_functions_present():
    """U1's wf loads agents/walk_forward_gate.py and requires check_reservation and
    search_input_horizon (e2e_walk_forward.py:905-907). Expected present after the merge.
    [GATE/DRIVER lanes, lead D-ALIAS]"""
    src = (TREE / "agents" / "walk_forward_gate.py").read_text()
    missing = [f for f in ("check_reservation", "search_input_horizon")
               if f"def {f}(" not in src]
    assert not missing, f"gate module lacks {missing}: every real two-arm wf run refuses"


def test_R6b_wf_hook_purpose_known_to_reservation(sb):
    """wf passes purpose='wf_arms' (e2e_walk_forward.py:1083-1084)."""
    assert "wf_arms" in GR.PURPOSES, f"'wf_arms' not in {GR.PURPOSES}"


# --------------------------------------------------------------------------- R-7
def test_R7a_gate_accepts_arms_result_made_with_stub_reservation():
    """U1 marks a result made with the E2E_WF_GATE_HOOKS stub (stub reservation and horizon).
    validate_arms_result does not look at that mark. Expected: WF_RESULT_INCOMPLETE/refusal.
    [GATE lane]"""
    from agents import walk_forward_gate as G
    dsha = "d" * 64
    decl = {"dataset": {"sha256": "e" * 64}, "device": "cpu", "span": [80, 120]}
    arm = {f: None for f in G.ARM_FIELDS}
    res = {"run_record_sha256": "f" * 64, "dataset_sha256": "e" * 64,
           "gate_declaration_sha256": dsha, "device_declared": "cpu",
           "gate_hooks_test_stub": True, "gate_hooks": {"test_stub": True},
           "producer": {"gate_hooks": {"test_stub": True}},
           "origins": [{"origin": 0, "b_i": 80, "b_next": 120,
                        "arms": [dict(arm, role="incumbent"), dict(arm, role="challenger")]}]}
    c = code(G.validate_arms_result, res, decl, dsha)
    assert c is not None, "an ARMS_RESULT marked test_stub (stub reservation) was accepted"


def test_R7b_wf_child_inherits_stub_env(sb, monkeypatch):
    """_run_child calls subprocess.run without env=, so E2E_WF_GATE_HOOKS in the service's
    environment reaches wf and replaces the reservation/horizon hook with a stub file.
    [GATE lane]"""
    from agents import walk_forward_gate as G
    io, paths = _io_paths(sb)
    io.ensure_root(paths)
    seen = {}

    class P:
        returncode = 0

    def fake_run(argv, **kw):
        seen.update(kw)
        return P()

    monkeypatch.setenv("E2E_WF_GATE_HOOKS", str(sb["dir"] / "stub.py"))
    monkeypatch.setattr(G.subprocess, "run", fake_run)
    monkeypatch.setattr(io, "AGENT_HALT_PATH", str(sb["dir"] / "no_halt"), raising=False)
    cfg = {"forbidden_child_tokens": [], "wf": {"child_timeout_s": 5}}
    G._run_child(paths, cfg, ["true"], sb["dir"] / "x.log", [])
    env = seen.get("env")
    assert env is not None and "E2E_WF_GATE_HOOKS" not in env, (
        "gate's wf child inherits E2E_WF_GATE_HOOKS (env not scrubbed)")


# --------------------------------------------------------------------------- R-8
def test_R8_selfplay_horizon_source_not_from_gate_config(sb, monkeypatch):
    """Selfplay's survivors check used SelfplayConfig.horizon_source (default hardcoded,
    CLI --horizon-source, any of three) and never the gate config's horizon_source. A caller
    could pick trial_table. Expected: the source used is configs/walk_forward_gate.json
    horizon_source; a different selfplay value refuses (lead decision)."""
    import selfplay_orchestrator as SO
    gate_cfg = json.loads((TREE / "configs" / "walk_forward_gate.json").read_text())
    used = {}

    def fake_h(gdir, *, source, dataset_path, **kw):
        used["source"] = source
        return {"read_span": [0, 1], "horizon_exclusive": 1}

    import utils.search_horizon as shm
    monkeypatch.setattr(shm, "horizon_exclusive", fake_h)
    monkeypatch.setattr(GR, "check_read_span", lambda *a, **k: None)

    def orch(src):
        o = SO.SelfplayOrchestrator.__new__(SO.SelfplayOrchestrator)
        cfgobj = SO.SelfplayConfig()
        cfgobj.survivors_generation_dir = str(sb["dir"])
        cfgobj.survivors_dataset = str(sb["ds"])
        cfgobj.horizon_source = src
        o.config = cfgobj
        return o

    other = next(s for s in SH.HORIZON_SOURCES if s != gate_cfg["horizon_source"])
    c = code(orch(other)._check_survivors_reservation, str(sb["dir"] / "survivors.json"))
    assert c == "HORIZON_SOURCE_MISMATCH" and "source" not in used, (
        f"selfplay horizon_source {other!r} differs from the gate config "
        f"{gate_cfg['horizon_source']!r} and was not refused ({c}, used {used})")
    orch(None)._check_survivors_reservation(str(sb["dir"] / "survivors.json"))
    assert used["source"] == gate_cfg["horizon_source"], (
        f"selfplay used {used['source']!r}; gate config says {gate_cfg['horizon_source']!r}")


# --------------------------------------------------------------------------- R-9
def test_R9_trial_table_shows_read_inside_slice_but_horizon_admits(sb):
    """The search record says pinned window early (anchor 1, size 3, midday); the trial table
    of the same run shows a window reading inside A. cross_check.agrees is False, yet
    check_against_slice admitted and nothing in horizon_exclusive or declare_try refused.
    Expected: a disagreement (telemetry above the authority) refuses."""
    run = fx.make_run(sb["dir"] / "run", sb["rows"])
    mid = [i for i, r in enumerate(sb["rows"]) if r["session"] == "midday"]
    a_in = next(k for k, i in enumerate(mid) if i >= A[0] + 2)
    g = fx.add_generation(run, "gen-x", search_space=fx.pinned_space(1, 3, ["midday"]),
                          trial_rows=[{"offset": a_in, "window_size": 3, "session": "midday"}])
    h = SH.horizon_exclusive(g, source="search_bounds", dataset_path=run["dataset"])
    assert h["cross_check"]["agrees"] is False          # measured: telemetry reads into A
    c = code(SH.check_against_slice, h, *A)
    assert c is not None, (f"horizon {h['horizon_exclusive']} admitted while the trial table "
                           f"shows reads up to {h['cross_check']['trial_table']} inside A {A}")


# --------------------------------------------------------------------------- R-10
def test_R10_duplicate_generation_id_truncates_parent_chain(sb):
    """child -> parent -> grandparent; the grandparent's search read inside A. A sibling folder
    that sorts first carries generation_id = parent's id with parent_generation_id null. The
    chain walk took the first match and stopped: the grandparent was not counted.
    Expected: duplicate generation ids refuse (PARENT_CHAIN_BROKEN)."""
    run = fx.make_run(sb["dir"] / "run", sb["rows"])
    mid = [i for i, r in enumerate(sb["rows"]) if r["session"] == "midday"]
    a_in = next(k for k, i in enumerate(mid) if i >= A[0] + 2)
    fx.add_generation(run, "gen-gp", search_space=fx.pinned_space(a_in, 3, ["midday"]))
    fx.add_generation(run, "gen-p", parent="gen-gp", search_space=fx.pinned_space(2, 3, ["midday"]))
    child = fx.add_generation(run, "gen-c", parent="gen-p",
                              search_space=fx.pinned_space(1, 3, ["midday"]))
    honest = SH.horizon_exclusive(child, source="search_bounds", dataset_path=run["dataset"])
    assert code(SH.check_against_slice, honest, *A) == "HORIZON_INSIDE_SLICE"   # control
    dup = child.parent / "000-dup"
    dup.mkdir()
    (dup / "provenance.json").write_text(json.dumps({"generation_id": "gen-p",
                                                     "parent_generation_id": None,
                                                     "run_id": "run_gen-p"}))
    c = code(SH.horizon_exclusive, child, source="search_bounds", dataset_path=run["dataset"])
    if c is None:
        h = SH.horizon_exclusive(child, source="search_bounds", dataset_path=run["dataset"])
        c = code(SH.check_against_slice, h, *A)
    assert c is not None, "a duplicate generation_id cut the grandparent out; horizon admitted"


# --------------------------------------------------------------------------- controls
def test_C1_slice_name_traversal_refused(sb):
    gt = fx.plant_declaration(sb["state"], "A", 1, journal=True)
    for sl in ("../A", "A/../A", "B"):
        g = dict(gt, slice=sl)
        assert code(GR.check_range, 90, 100, purpose="gate_try", dataset_path=sb["ds"],
                    gate_try=g, config_path=sb["cfg"]) is not None


def test_C2_sealed_B_refused_even_with_gate_try(sb):
    gt = fx.plant_declaration(sb["state"], "B", 1, journal=True)
    assert code(GR.check_range, 130, 140, purpose="gate_try", dataset_path=sb["ds"],
                gate_try=gt, config_path=sb["cfg"]) == "RESERVATION_OVERLAP"


def test_C3_edges_half_open(sb):
    ok = dict(purpose="step1_screen", dataset_path=sb["ds"], config_path=sb["cfg"])
    assert code(GR.check_range, 0, A[0], **ok) is None
    assert code(GR.check_range, 0, A[0] + 1, **ok) == "ACTIVE_SLICE_OUTSIDE_TRY"
    assert code(GR.check_range, B[1], 200, **ok) is None
    assert code(GR.check_range, B[1] - 1, 200, **ok) == "RESERVATION_OVERLAP"
    assert code(SH.check_against_slice, A[0], *A) is None
    assert code(SH.check_against_slice, A[0] + 1, *A) == "HORIZON_INSIDE_SLICE"


def test_C4_missing_or_broken_config_refuses(sb):
    ok = dict(purpose="step1_screen", dataset_path=sb["ds"])
    assert code(GR.check_range, 0, 10, config_path=sb["dir"] / "nope.json", **ok) == "RESERVATION_MISSING"
    (sb["dir"] / "bad.json").write_text("{")
    assert code(GR.check_range, 0, 10, config_path=sb["dir"] / "bad.json", **ok) == "RESERVATION_MISSING"
    c = json.loads(sb["cfg"].read_text())
    c["slices"]["A"]["state"] = "Opened"           # unknown word fails closed
    (sb["dir"] / "c2.json").write_text(json.dumps(c))
    assert code(GR.check_range, 85, 90, config_path=sb["dir"] / "c2.json", **ok) == "RESERVATION_OVERLAP"


def test_C5_parent_cycle_and_missing_parent_refuse(sb):
    run = fx.make_run(sb["dir"] / "run", sb["rows"])
    fx.add_generation(run, "g1", parent="g2", search_space=fx.pinned_space(1, 3, ["midday"]))
    g2 = fx.add_generation(run, "g2", parent="g1", search_space=fx.pinned_space(1, 3, ["midday"]))
    assert code(SH.horizon_exclusive, g2, source="search_bounds",
                dataset_path=run["dataset"]) == "PARENT_CHAIN_BROKEN"
    g3 = fx.add_generation(run, "g3", parent="nope", search_space=fx.pinned_space(1, 3, ["midday"]))
    assert code(SH.horizon_exclusive, g3, source="search_bounds",
                dataset_path=run["dataset"]) == "PARENT_CHAIN_BROKEN"
    assert code(SH.horizon_exclusive, g3, source="winner_only",
                dataset_path=run["dataset"]) == "HORIZON_UNKNOWN"
