"""Attack s97x, area 4: apply path, rollback, stop (item 7 Lane 1). Ported into the gate's suites
by s99f (lane APPLY) from s97x attack_item7/tests/test_attack_apply.py; repo root from __file__.

Each test asserts the INTENDED behaviour, so it FAILS when the defect is present.
Tests named test_control_* are controls that should pass on the code as built.
Synthetic files only; state under /var/tmp (the gate refuses /tmp).
Run: ~/venvs/torch/bin/python -m pytest -q tests/test_walk_forward_gate_attack_apply.py
(U3_TEST_TMP names the scratch folder; default /var/tmp, as the U3 suites.)

s99f changes to the s97x text, each marked "s99f:": P-7 also accepts the lead's second remedy
(the cycle marked uncounted, plan v3 B.10 "the loop keeps predicting"); the U2-shape status test
carries the two fields U2's declaration must add for G34 (allowlist, consumer survivor sha); new
tests at the end for R-4 (io part), F-2 (io part), the journal schema field and the workspace type.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE))
os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u2"))
from unit_isolation import real, real_units          # noqa: E402,F401 [s99f4 H-1] real units per test
GIO = real("agents.walk_forward_gate_io")
GA = real("agents.walk_forward_gate_apply")

_spec = importlib.util.spec_from_file_location(
    "u3_doubles", TREE / "tests" / "fixtures" / "wf_gate" / "u3" / "u3_doubles.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

BASE_TMP = os.environ.get("U3_TEST_TMP", "/var/tmp")
ALLOW = ["step2_apply", "step2_config"]


@pytest.fixture(autouse=True)
def _private_halt(monkeypatch):
    p = Path(tempfile.mkdtemp(prefix="s97x_halt_", dir=BASE_TMP)) / "agent_halt"
    monkeypatch.setattr(GIO, "AGENT_HALT_PATH", str(p))
    yield p
    shutil.rmtree(p.parent, ignore_errors=True)


@pytest.fixture
def env():
    base = Path(tempfile.mkdtemp(prefix="s97x_apply_", dir=BASE_TMP))
    repo = base / "repo"
    repo.mkdir()
    cfg = {"state_root": str(base / "gate_state"), "apply": "on", "allowlist": list(ALLOW),
           "lock_timeout_s": 5.0}
    paths = GIO.gate_paths(cfg, repo)
    wsr = base / "ws"
    runs = wsr / "loop_runs"
    runs.mkdir(parents=True)
    ck = D.make_checkpoint(wsr / "ckpt" / "a", "a")
    pointer = runs / "training_checkpoint.json"
    D.write_pointer(pointer, ck)
    ws = SimpleNamespace(root=str(wsr), runs_dir=str(runs), checkpoint_path=str(pointer),
                         stream_id="stream-s97x")
    e = SimpleNamespace(base=base, repo=repo, cfg=cfg, paths=paths, ws=ws, pointer=pointer,
                        ck=dict(ck, checkpoint_sha256=GIO.sha256_file(pointer)))
    e.cooldown = wsr / ".chapter13_cooldown_state.json"
    yield e
    shutil.rmtree(base, ignore_errors=True)


# ---------------------------------------------------------------- helpers (as U3's suite) --
def reload_ck(e):
    e.ck = dict(json.loads(e.pointer.read_text()), checkpoint_sha256=GIO.sha256_file(e.pointer))


def loop_info(e, n1_on=True):
    return {"n1_on": n1_on, "workspace": e.ws.root, "loop_identity": GA.loop_identity(e.ws),
            "survivor_npz_sha256": None, "pointer": e.ws.checkpoint_path,
            "checkpoint": e.ck, "planned_argv_sha256": []}


def challenger(e, tag=b"cfg-1"):
    c = GIO.put_blob(e.paths, b'{"synthetic_step2_config":"' + tag + b'"}')
    p = GIO.put_blob(e.paths, b'{"synthetic_pin":"' + tag + b'"}')
    return {"step2_apply": "on", "step2_config": {"config_sha256": c, "pin_sha256": p}}


def plant_pass(e, try_index=1, chal=None, incumbent_sha=None, verdict="PASS"):
    chal = chal if chal is not None else challenger(e)
    inc = incumbent_sha or GIO.sha256_obj(GA.GENESIS_SETTINGS)
    te = D.plant_try(GIO, e.paths, try_index=try_index, verdict=verdict, incumbent_sha=inc,
                     challenger=chal, allowlist=ALLOW, workspace=e.ws.root,
                     loop_identity=GA.loop_identity(e.ws))
    return te, chal


def types_(e):
    return [r["type"] for r in GIO.journal_read(e.paths)]


def argv_sha(argv):
    return GIO.sha256_obj([str(a) for a in argv])


def dispatch(g, step, argv, cycle):
    with open(g["children_path"], "a") as f:
        f.write(json.dumps({"event": "intent", "kind": "step", "step": step,
                            "argv": argv, "argv_sha256": argv_sha(argv)}) + "\n")
    with open(g["n1_path"], "a") as f:
        f.write(json.dumps({"disposition": "launch_intent", "cycle_id": cycle, "step": step,
                            "source": "gate", "source_ref": f"gate:{g['decision_id']}",
                            "argv_sha256": argv_sha(argv)}) + "\n")


def rebuild(e, did, cfg=None, cycle="cyc_00002", step5_rc=0, step2_sha=None):
    """Drive loop_after_step for (3, 5) as the loop does; children are file writes."""
    cfg = cfg if cfg is not None else e.cfg
    g = {"decision_id": did, "cycle_id": cycle, "checkpoint": e.ck, "workspace": e.ws.root,
         "children_path": str(e.base / f"ch_{cycle}.jsonl"), "n1_path": str(e.base / "n1.jsonl"),
         "histories": {"mode": "step1"}, "cooldown_reset": None}
    GA.loop_after_step(e.ws, e.paths, cfg, g, 0, {"rc": 0})
    dispatch(g, 3, ["bash", "step3", cycle], cycle)
    Path(e.ws.root, "survivors_with_scores.json").write_text(
        json.dumps([{"seed": 7000 + i, "c": cycle} for i in range(9)]))
    GA.loop_after_step(e.ws, e.paths, cfg, g, 3, {"rc": 0})
    upd = g["params_update"]
    dispatch(g, 5, ["python3", "step5", cycle], cycle)
    md = Path(upd["output_dir"])
    md.mkdir(parents=True, exist_ok=True)
    sc = Path(upd["survivors"])
    dc = {"training_input": {"file": sc.name, "file_sha256": GIO.sha256_file(sc), "rows": 9}}
    if step2_sha:
        dc["step2"] = {"config_sha256": step2_sha}
    (md / "best_model.meta.json").write_text(json.dumps({"data_context": dc}))
    (md / "best_model.cbm").write_bytes(b"rebuilt-" + did.encode())
    if step5_rc:
        with pytest.raises(GIO.GateError):
            GA.loop_after_step(e.ws, e.paths, cfg, g, 5, {"rc": step5_rc})
        return g
    GA.loop_after_step(e.ws, e.paths, cfg, g, 5, {"rc": 0})
    return g


def seal(sidecar, scored, cfgsha):
    return {"k20": [{"record_sha256": "f" * 64, "w2_input": {
        "sidecar_sha256": sidecar, "training_input_binding": {"scored_file_sha256": scored},
        "model_step2_config_sha256": cfgsha}}]}


def commit_change(e, try_index=1, tag=b"cfg-1", confirm=True, cycle="cyc_00002"):
    """PASS -> INTENT -> rebuild -> COMMITTED (-> CONFIRMED). Returns (did, chal)."""
    act = GIO.read_active(e.paths)
    inc = act["settings_blob_sha256"] if act else None
    te, chal = plant_pass(e, try_index=try_index, chal=challenger(e, tag), incumbent_sha=inc)
    it = GA.apply_pass(e.paths, e.cfg, te, loop=loop_info(e), calibration=D.calibration_ok)
    assert it["type"] == "INTENT", it
    cs = chal["step2_config"]["config_sha256"]
    rebuild(e, it["decision_id"], cycle=cycle, step2_sha=cs)
    if confirm:
        st = [r for r in GIO.journal_read(e.paths) if r["type"] == "STAGED"][-1]
        r = GA.loop_readback(e.ws, e.paths, e.cfg, {"confirm": it["decision_id"],
                                                    "cycle_id": cycle + "c"},
                             seal(st["sidecar_sha256"], st["scored_sha256"], cs))
        assert r["state"] == "CONFIRMED"
    reload_ck(e)
    return it["decision_id"], chal


# ============================================================= P-1 apply switched off =====
def test_P1_apply_off_after_intent_is_not_applied(env):
    """A PASS reached INTENT while apply was on; the owner then sets apply off before the next
    cycle. Intended: no change reaches COMMITTED with apply off (the switch is the gate)."""
    te, chal = plant_pass(env)
    it = GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    assert it["type"] == "INTENT"
    off = dict(env.cfg, apply="off")
    h = GA.loop_cycle_hook(env.ws, env.paths, off, {"n1_on": True, "checkpoint": env.ck})
    committed = False
    if h["rebuild"]:
        try:
            rebuild(env, h["decision_id"], cfg=off,
                    step2_sha=chal["step2_config"]["config_sha256"])
        except GIO.GateError:
            pass
        committed = "COMMITTED" in types_(env)
    assert not h["rebuild"] and not committed, (
        f"apply=off: hook rebuild={h['rebuild']}, journal={types_(env)[-4:]}, "
        f"active settings={(GIO.read_active(env.paths) or {}).get('settings')}")


# ============================================================= P-2 retrain w/o calibration =
def test_P2_retrain_intent_requires_calibration_like_a_settings_pass(env):
    """promotion_requires_calibration=true (default) and no calibration record anywhere.
    A standing retrain entitlement (written from a case R PASS) that is due must not reach an
    INTENT without a calibration record (brief 4.1: no INTENT from a PASS without one)."""
    cfg = dict(env.cfg, promotion_requires_calibration=True)
    GA.record_entitlement(env.paths, cfg, state="standing", cadence_draws=3)
    env.cooldown.write_text(json.dumps({"runs_since_retrain": 3}))

    def no_calib(cfg, *, pass_test, geometry):
        return {"passed": False, "record_sha256": None}
    h = GA.loop_cycle_hook(env.ws, env.paths, cfg, {"n1_on": True, "checkpoint": env.ck,
                                                    "calibration": no_calib})
    intents = [r for r in GIO.journal_read(env.paths) if r["type"] == "INTENT"]
    assert not h["rebuild"] and not intents, (
        f"retrain INTENT written without calibration: kind={h.get('kind')} "
        f"calibration field={intents and intents[-1].get('calibration')}")


def test_P2b_u2_after_try_case_R_skips_calibration_check(env, monkeypatch):
    """U2 after_try: a case R PASS writes a standing entitlement without
    check_promotion_calibration (the settings PASS path calls it first)."""
    from agents import walk_forward_gate as G
    calls = []
    monkeypatch.setattr(G, "check_promotion_calibration",
                        lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(
                            G.CalibrationMissing("no record")))

    class FakeAp:
        @staticmethod
        def record_entitlement(paths, cfg, **kw):
            return dict(kw, type="ENTITLEMENT")

        @staticmethod
        def apply_pass(*a, **k):
            return {"type": "INTENT"}
    monkeypatch.setattr(G, "_apply_module", lambda: FakeAp)
    cfg = {"retrain_cadence_draws": 5, "entitlement_due_rule": "counter",
           "verdict_release": "continue_only", "consumer": {"lineage_id": "L"},
           "promotion_requires_calibration": True}
    decl = {"case": "R", "slice": "A", "try_index": 1}
    try:
        out = G.after_try(env.paths, cfg, {"_verdict": "PASS", "try_ended": {}}, decl)
    except G.GateError:
        out = None
    assert calls or out is None or (out.get("entitlement") or {}).get("state") != "standing", (
        f"case R PASS -> {out} with no calibration check")


# ============================================================= P-3 active.json integrity ==
def test_P3a_deleted_active_json_not_read_as_genesis(env):
    """The journal holds a committed generation; active.json is removed. Intended: the loop does
    not run on genesis settings with the gate checkpoint in the pointer (refuse or redo)."""
    did, chal = commit_change(env)
    os.unlink(env.paths.active)
    try:
        h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    except GIO.GateError:
        return
    restored = GIO.read_active(env.paths)
    assert restored is not None and h["params_merge"] == chal, (
        f"active.json gone: hook ran with params_merge={h['params_merge']} generation="
        f"{h['generation']} decision={h['decision_id']} while pointer is generation 1's checkpoint")


def test_P3b_edited_active_json_settings_not_applied(env):
    """active.json rewritten with other allowlisted settings (no journal line). Intended: the
    hook refuses because active.json does not hash to the last COMMITTED active_sha256."""
    did, chal = commit_change(env)
    act = GIO.read_active(env.paths)
    forged = challenger(env, b"forged-no-pass")
    act2 = dict(act, settings=forged, settings_blob_sha256=GIO.sha256_obj(forged))
    GIO.atomic_write_json(env.paths.active, act2)
    try:
        h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    except GIO.GateError:
        return
    assert h["params_merge"] != forged, (
        "forged active.json settings reached params_merge/step_params with no journal record: "
        f"config sha {forged['step2_config']['config_sha256'][:12]} "
        f"step3 config={h['step_params'][3].get('config')}")


# ============================================================= P-4 reconcile undoes rollback
def test_P4_reconcile_does_not_reapply_a_rolled_back_change(env):
    """d1 COMMITTED (readback not yet in, e.g. abstaining cycles). Owner rolls back (restore).
    The rollback's own readback FAILS. Intended: reconcile does not re-install d1's settings."""
    did, chal = commit_change(env, confirm=False)
    r = GA.rollback(env.paths, env.cfg, reason="owner undo")
    assert r["state"] == "ROLLBACK_COMMITTED"
    after_rb = GIO.read_active(env.paths)
    assert after_rb["settings"] == GA.GENESIS_SETTINGS
    GA.loop_readback(env.ws, env.paths, env.cfg, {"confirm": r["decision_id"], "cycle_id": "cX"},
                     seal("0" * 64, "0" * 64, None))         # mismatching seal -> FAILED
    GA.reconcile(env.paths, env.cfg)
    now = GIO.read_active(env.paths)
    assert now["settings"] == GA.GENESIS_SETTINGS, (
        f"reconcile re-installed the rolled-back change {did}: generation {now['generation']} "
        f"decision {now['decision_id']} settings step2_apply={now['settings'].get('step2_apply')}")


# ============================================================= P-5 failed rollback counted =
def test_P5_failed_rebuild_rollback_does_not_make_next_rollback_skip(env):
    """d1, d2 committed. d2's kept previous checkpoint is damaged, so rollback writes a rebuild
    ROLLBACK_INTENT; the rebuild fails (FAILED before commit; d2 still live). A second rollback
    must target d2 again, not d1 (which would undo two changes)."""
    d1, c1 = commit_change(env, try_index=1, tag=b"cfg-1", cycle="cyc_00002")
    d2, c2 = commit_change(env, try_index=2, tag=b"cfg-2", cycle="cyc_00004")
    it2 = [r for r in GIO.journal_read(env.paths)
           if r["type"] == "INTENT" and r["decision_id"] == d2][0]
    kept = env.paths.checkpoints / it2["prev_checkpoint_id"] / "files"
    f = next(kept.iterdir())
    os.chmod(f, 0o644)
    f.write_bytes(b"damaged")
    r1 = GA.rollback(env.paths, env.cfg, reason="undo d2")
    assert r1["rebuild"] is True
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert h["rebuild"] and h["decision_id"] == r1["decision_id"]
    rebuild(env, r1["decision_id"], cycle="cyc_00006", step5_rc=1)    # rebuild fails
    assert GIO.read_active(env.paths)["decision_id"] == d2             # d2 still live
    try:
        r2 = GA.rollback(env.paths, env.cfg, reason="undo d2 again")
    except GIO.GateError as e:
        r2 = {"rolls_back": None, "code": e.code}
    assert r2.get("rolls_back") == d2, (
        f"second rollback targets {r2.get('rolls_back')} (d1={d1}); d2={d2} is still live; "
        f"active after: settings tag={GIO.read_active(env.paths)['settings']}")


# ============================================================= P-6 rollback blocked =======
def test_P6_rollback_available_while_a_change_is_only_queued(env):
    """d1 committed and confirmed; a retrain INTENT is queued (no loop cycle has run it). STOP is
    set. Intended: the owner's rollback of d1 is available (or the queued INTENT is cancelled)."""
    d1, c1 = commit_change(env)
    GA.record_entitlement(env.paths, env.cfg, state="standing", cadence_draws=1)
    # s99f: after the P-2 fix a retrain INTENT needs a calibration record; this test is about a
    # queued change, so the queued retrain is made with the calibration requirement off
    GA.retrain_intent(env.paths, dict(env.cfg, promotion_requires_calibration=False),
                      loop_info(env))
    GIO.write_stop(env.paths, reason="owner", who="owner")
    try:
        r = GA.rollback(env.paths, env.cfg, reason="undo while queued")
    except GIO.GateError as e:
        pytest.fail(f"rollback refused {e.code}: {e}")
    assert r["rolls_back"] == d1


# ============================================================= P-7 later seals after FAILED =
def test_P7_failed_readback_generation_not_used_by_next_routine_cycle(env):
    """Readback FAILED after COMMITTED: STOP set, that seal not counted. Intended (plan v3 B.10
    reading): the next routine cycle does not keep running the FAILED generation's settings as
    if applied (refuse, or run genesis/previous)."""
    did, chal = commit_change(env, confirm=False)
    st = [r for r in GIO.journal_read(env.paths) if r["type"] == "STAGED"][-1]
    r = GA.loop_readback(env.ws, env.paths, env.cfg, {"confirm": did, "cycle_id": "c3"},
                         seal("0" * 64, st["scored_sha256"], None))
    assert r["state"] == "FAILED"
    try:
        h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    except GIO.GateError:
        return
    if h.get("uncounted"):          # s99f: the lead's second remedy (cycle not counted)
        return
    assert h["params_merge"] != chal, (
        f"next cycle runs the FAILED generation: decision={h['decision_id']} "
        f"n1_source={h['n1_source']} confirm={h['confirm']}")


# ============================================================= P-8 --stop needs config =====
def test_P8_cli_stop_works_when_config_does_not_load(env):
    """The one stop switch: `--stop` must set STOP even if the gate config fails to load."""
    cfgp = env.base / "gate_cfg.json"
    cfgp.write_text(json.dumps({"schema": "tfm.gate.config.v1",
                                "state_root": str(env.paths.root), "not_a_key": 1}))
    p = subprocess.run([sys.executable, str(TREE / "scripts" / "walk_forward_gate.py"),
                        "--config", str(cfgp), "--stop", "--reason", "x", "--who", "owner"],
                       capture_output=True, text=True, timeout=120, cwd=str(TREE))
    assert p.returncode == 0 and Path(env.paths.stop).exists(), (
        f"rc={p.returncode}; STOP exists={Path(env.paths.stop).exists()}; "
        f"stderr={p.stderr.strip()[-200:]}")


def test_control_cli_stop_with_valid_config(env):
    cfg = json.loads((TREE / "configs" / "walk_forward_gate.json").read_text())
    cfg["state_root"] = str(env.paths.root)
    cfgp = env.base / "gate_cfg_ok.json"
    cfgp.write_text(json.dumps(cfg))
    p = subprocess.run([sys.executable, str(TREE / "scripts" / "walk_forward_gate.py"),
                        "--config", str(cfgp), "--stop", "--reason", "x", "--who", "owner"],
                       capture_output=True, text=True, timeout=120, cwd=str(TREE))
    assert p.returncode == 0 and Path(env.paths.stop).exists(), p.stderr[-300:]


# ============================================================= controls ====================
def test_control_apply_pass_twice_is_one_intent(env):
    te, chal = plant_pass(env)
    a = GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    b = GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    assert a["decision_id"] == b["decision_id"] and types_(env).count("INTENT") == 1


def test_control_pass_reapplied_after_restart_no(env):
    did, chal = commit_change(env)
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck,
                                                        "calibration": D.calibration_ok})
    assert not h["rebuild"] and types_(env).count("INTENT") == 1


@pytest.mark.parametrize("key", ["STEP2_APPLY", "step2_apply ", "learning_rate", "step2"])
def test_control_allowlist_exact(env, key):
    with pytest.raises(GIO.GateError) as ei:
        GA.validate_settings({key: "on", "step2_apply": "off"}, ALLOW)
    assert ei.value.code == "ALLOWLIST_REFUSED"


def test_control_nested_step2_config_extra_key_refused(env):
    c = challenger(env)
    c["step2_config"]["extra"] = "x"
    with pytest.raises(GIO.GateError):
        GA.validate_settings(c, ALLOW)


def test_control_switches_off_refuse_without_lines(env):
    te, _ = plant_pass(env)
    n = len(types_(env))
    with pytest.raises(GA.ApplyOff):
        GA.apply_pass(env.paths, dict(env.cfg, apply="off"), te, loop=loop_info(env),
                      calibration=D.calibration_ok)
    with pytest.raises(GA.N1Off):
        GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env, n1_on=False),
                      calibration=D.calibration_ok)
    with pytest.raises(GIO.GateError):
        GA.apply_pass(env.paths, dict(env.cfg, promotion_requires_calibration=True), te,
                      loop=loop_info(env),
                      calibration=lambda c, **k: {"passed": False, "record_sha256": None})
    GIO.write_stop(env.paths, reason="t", who="t")
    with pytest.raises(GIO.StopPresent):
        GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    assert len(types_(env)) == n


def test_control_agent_halt_blocks_apply(env, _private_halt):
    te, _ = plant_pass(env)
    _private_halt.write_text("halt")
    with pytest.raises(GIO.StopPresent):
        GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)


def test_control_stop_survives_restart_and_dequeue_aborts(env):
    te, _ = plant_pass(env)
    it = GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    GIO.write_stop(env.paths, reason="t", who="owner")
    # a "restart": no module state holds STOP; only the durable file is read again
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    g = {"decision_id": h["decision_id"], "cycle_id": "c", "checkpoint": env.ck,
         "workspace": env.ws.root, "children_path": "x", "n1_path": "y"}
    with pytest.raises(GIO.GateError):
        GA.loop_after_step(env.ws, env.paths, env.cfg, g, 0, {"rc": 0})
    assert types_(env)[-1] == "ABORTED" and GIO.read_active(env.paths) is None


def test_control_rollback_restores_settings_and_checkpoint_files(env):
    """Rollback to genesis: settings equal; scored, sidecar and model sha equal to the original
    pointer's. (Pointer bytes are measured separately, see findings P-9.)"""
    orig = json.loads(env.pointer.read_text())
    orig_bytes = env.pointer.read_bytes()
    commit_change(env)
    GA.rollback(env.paths, env.cfg, reason="undo")
    a = GIO.read_active(env.paths)
    ck = json.loads(env.pointer.read_text())
    assert a["settings"] == GA.GENESIS_SETTINGS
    for role in ("scored", "sidecar", "model"):
        assert ck[role]["sha256"] == orig[role]["sha256"], role
    env._pointer_bytes_equal = (env.pointer.read_bytes() == orig_bytes)
    with pytest.raises(GIO.GateError) as ei:
        GA.rollback(env.paths, env.cfg, reason="again")
    assert ei.value.code == "NOTHING_TO_ROLL_BACK"


@pytest.mark.xfail(strict=True, reason="P-9 ALREADY RECORDED (U3 READY D5): the pointer's file shas "
                   "are restored, its bytes are not; kept as a measurement (s99f)")
def test_P9_measure_pointer_bytes_after_rollback(env):
    """Measurement: loop pointer bytes after rollback vs before the change."""
    orig_bytes = env.pointer.read_bytes()
    commit_change(env)
    GA.rollback(env.paths, env.cfg, reason="undo")
    assert env.pointer.read_bytes() == orig_bytes, (
        "pointer bytes differ after rollback (paths now under loop_runs/gate_generations, extra "
        f"keys {sorted(set(json.loads(env.pointer.read_text())) - set(json.loads(orig_bytes)))})")


def test_control_rollback_with_nothing_committed(env):
    with pytest.raises(GIO.GateError) as ei:
        GA.rollback(env.paths, env.cfg, reason="none")
    assert ei.value.code == "NOTHING_TO_ROLL_BACK"


def test_control_pass_stale_not_applied_later(env):
    te, chal = plant_pass(env, incumbent_sha="e" * 64)
    r = GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    assert r["type"] == "PASS_STALE"
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck,
                                                        "calibration": D.calibration_ok})
    assert not h["rebuild"] and "INTENT" not in types_(env)


def test_P10_pass_after_slice_exposure_read_not_applied(env):
    """A PASS whose slice had a SLICE_EXPOSURE_READ (owner read sealed detail) BEFORE the try was
    declared. apply_pass does not read exposure lines; intended: such a PASS is not appliable."""
    with GIO.journal_lock(env.paths, timeout_s=5):
        GIO.journal_append(env.paths, {"type": "SLICE_EXPOSURE_READ", "slice": "A",
                                       "who": "owner", "reason": "look"})
    te, chal = plant_pass(env)
    try:
        r = GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env),
                          calibration=D.calibration_ok)
    except GIO.GateError:
        return
    assert r["type"] != "INTENT", "PASS on an exposed slice reached INTENT"


def _plant_decl(env, try_index, decl):
    base = Path(env.paths.tries) / "A" / str(try_index)
    base.mkdir(parents=True)
    dsha = GIO.atomic_write_json(base / "declaration.json", decl)
    rsha = GIO.atomic_write_json(base / "gate_result.json",
                                 {"verdict": "PASS", "declaration_sha256": dsha})
    with GIO.journal_lock(env.paths, timeout_s=5):
        GIO.journal_append(env.paths, {"type": "TRY_DECLARED", "slice": "A", "try_index": try_index,
                                       "declaration_sha256": dsha})
        return GIO.journal_append(env.paths, {"type": "TRY_ENDED", "slice": "A",
                                              "try_index": try_index, "verdict": "PASS",
                                              "published": "PASS", "gate_result_sha256": rsha,
                                              "slice_state": "CLOSED"})


def test_status_real_u2_declaration_shape_reaches_intent(env):
    """Integration measurement: a declaration in U2's real shape (challenger_settings at top
    level, consumer from config without survivor_npz_sha256, no allowlist/geometry keys).
    s99f (changed in substance, lead decision "the GATE lane aligns U2's outputs to U3's inputs"):
    U3's input contract stays as it is. (a) the measured U2 shape still refuses
    DECLARATION_FIELD_MISSING and writes nothing (fails closed); (b) the same declaration carrying
    U3's contract fields (incumbent.settings_sha256, challenger.settings, allowlist,
    consumer.survivor_npz_sha256, geometry) reaches INTENT. U2's declare_try must write (b)."""
    chal = challenger(env)
    decl = {"schema": "tfm.gate.declaration.v1", "slice": "A", "try_index": 1, "case": "S",
            "incumbent": {"settings": GA.GENESIS_SETTINGS},
            "challenger": {"changes": {"step2_apply": "on"}, "note": None},
            "challenger_settings": chal, "pass_test": "per_draw_exact",
            "consumer": {"workspace": env.ws.root, "loop_identity": "operator-set",
                         "survivor_npz": "/x.npz"}}
    te = _plant_decl(env, 1, decl)
    n = len(types_(env))
    with pytest.raises(GIO.GateError) as ei:
        GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    assert ei.value.code == "DECLARATION_FIELD_MISSING" and len(types_(env)) == n
    aligned = json.loads(json.dumps(decl))
    aligned["incumbent"]["settings_sha256"] = GIO.sha256_obj(GA.GENESIS_SETTINGS)
    aligned["challenger"]["settings"] = chal
    aligned["allowlist"] = list(ALLOW)
    aligned["consumer"].update(loop_identity=GA.loop_identity(env.ws), survivor_npz_sha256=None)
    aligned["geometry"] = {"block_lengths": [628] * 2}
    aligned["try_index"] = 2
    te2 = _plant_decl(env, 2, aligned)
    r = GA.apply_pass(env.paths, env.cfg, te2, loop=loop_info(env), calibration=D.calibration_ok)
    assert r["type"] == "INTENT", r


# ============================================================= s99f additions ===============
def test_s99f_R4_state_root_null_or_relative_refused(env):
    """R-4 (io part): a null, empty or relative state_root, or a relative stop_file, is refused
    STATE_ROOT_UNSET: every tree must name the one shared absolute folder."""
    for bad in ({"state_root": None}, {}, {"state_root": ""}, {"state_root": "gate_state"},
                {"state_root": str(env.paths.root), "stop_file": "STOP"}):
        with pytest.raises(GIO.StateRootRefused) as ei:
            GIO.gate_paths(bad, env.repo)
        assert ei.value.code == "STATE_ROOT_UNSET", (bad, ei.value.code)


def test_s99f_R4_two_trees_one_absolute_root_share_one_journal(env):
    roots = []
    for n in ("clone1", "clone2"):
        r = env.base / n
        r.mkdir()
        subprocess.run(["git", "init", "-q", str(r)], check=True)
        roots.append(GIO.gate_paths({"state_root": str(env.paths.root)}, r))
    assert roots[0].journal == roots[1].journal == env.paths.journal


def test_s99f_F2_stop_file_without_history_line_is_an_interval(env):
    """F-2 (io part): a STOP file made by hand (no stop_history line) is a live interval, and a
    request created during it is STOPPED after the clear (Q9c)."""
    GIO.ensure_root(env.paths)
    GIO.atomic_write_json(env.paths.stop, {"schema": GIO.SCHEMA_STOP, "set_utc": GIO.utc_now(),
                                           "who": "hand", "reason": "hand-made", "epoch": 1})
    t_req = GIO.utc_now()
    assert any(iv["clear_utc"] is None for iv in GIO.stop_intervals(env.paths))
    GIO.clear_stop(env.paths, reason="t")
    assert GIO.stopped_at(env.paths, t_req)
    ivs = GIO.stop_intervals(env.paths)
    assert ivs and all(iv["clear_utc"] is not None for iv in ivs), ivs


def test_s99f_F2_crash_between_write_stop_writes_fails_closed(env, monkeypatch):
    """F-2: write_stop writes the history line first. A crash before the STOP file leaves an open
    interval (requests then are STOPPED), and clear_stop closes it."""
    def boom(*a, **k):
        raise OSError("crash between the two writes")
    monkeypatch.setattr(GIO, "atomic_write_json", boom)
    with pytest.raises(OSError):
        GIO.write_stop(env.paths, reason="t", who="owner")
    monkeypatch.undo()
    t_req = GIO.utc_now()
    assert GIO.stopped_at(env.paths, t_req)
    GIO.clear_stop(env.paths, reason="close the dangling interval")
    assert all(iv["clear_utc"] is not None for iv in GIO.stop_intervals(env.paths))


def test_s99f_journal_schema_field_caller_supplied(env):
    """Brief 2.1 :129 and :138: schema is a common field; a caller may name the journal schema.
    Another schema, or a caller-supplied seq/time_utc/prev_sha256, is refused."""
    with GIO.journal_lock(env.paths, timeout_s=5):
        r = GIO.journal_append(env.paths, {"type": "SLICE_EXPOSURE_READ", "slice": "A",
                                           "schema": GIO.SCHEMA_JOURNAL})
        assert r["schema"] == GIO.SCHEMA_JOURNAL and r["seq"] == 1
        for k, v in (("schema", "tfm.other.v1"), ("seq", 9), ("time_utc", "x"),
                     ("prev_sha256", "0" * 64)):
            with pytest.raises(GIO.GateError) as ei:
                GIO.journal_append(env.paths, {"type": "SLICE_EXPOSURE_READ", k: v})
            assert ei.value.code == "JOURNAL_FIELD_RESERVED"


def test_s99f_hooks_refuse_a_bare_path_as_workspace(env):
    """pathlib.Path has .root == "/": a path given as the workspace read the cooldown counter from
    "/" (blind G28c). The hooks take the loop's Workspace object and refuse a path."""
    GA.record_entitlement(env.paths, env.cfg, state="standing", cadence_draws=3)
    for fn in (lambda: GA.entitlement_due(Path(env.ws.root), env.paths, env.cfg, {}),
               lambda: GA.loop_cycle_hook(Path(env.ws.root), env.paths, env.cfg,
                                          {"n1_on": True, "checkpoint": env.ck})):
        with pytest.raises(GIO.GateError) as ei:
            fn()
        assert ei.value.code == "WS_INVALID"


def test_s99f_R4_reader_helper_returns_none_when_unset(env):
    """D-STATE: readers (utils/gate_reservation.py) resolve the root through io; unset -> None (the
    reader then verifies no gate_try), set -> exactly the writer's GatePaths."""
    for bad in ({"state_root": None}, {}, {"state_root": "rel"}):
        assert GIO.gate_paths_if_set(bad, env.repo) is None
    assert GIO.gate_paths_if_set(env.cfg, env.repo) == env.paths
    with pytest.raises(GIO.StateRootRefused):
        GIO.gate_paths_if_set({"state_root": "/tmp/x"}, env.repo)


def test_s99f_P1_n1_off_at_dequeue_aborts_with_a_line(env):
    te, _ = plant_pass(env)
    it = GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    g = {"decision_id": it["decision_id"], "cycle_id": "c", "checkpoint": env.ck,
         "workspace": env.ws.root, "children_path": "x", "n1_path": None}
    with pytest.raises(GA.N1Off):
        GA.loop_after_step(env.ws, env.paths, env.cfg, g, 0, {"rc": 0})
    last = GIO.journal_read(env.paths)[-1]
    assert last["type"] == "ABORTED" and last["reason"] == "n1_off" and g["state"] == "ABORTED"


def test_s99f_P1_apply_off_at_the_commit_point(env, monkeypatch):
    """apply on at dequeue, set off while Steps 3/5 run: the commit re-reads it -> ABORTED (stage
    STAGED), active.json not written, the loop pointer unchanged."""
    te, chal = plant_pass(env)
    it = GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    ptr = env.pointer.read_bytes()
    cfg = dict(env.cfg)
    real = dispatch

    def flip(g, step, argv, cycle):
        if step == 5:
            cfg["apply"] = "off"
        return real(g, step, argv, cycle)
    monkeypatch.setitem(globals(), "dispatch", flip)
    with pytest.raises(GA.ApplyOff):
        rebuild(env, it["decision_id"], cfg=cfg, step2_sha=chal["step2_config"]["config_sha256"])
    last = GIO.journal_read(env.paths)[-1]
    assert last["type"] == "ABORTED" and last["reason"] == "apply_off" and last["stage"] == "STAGED"
    assert "COMMITTED" not in types_(env) and GIO.read_active(env.paths) is None
    assert env.pointer.read_bytes() == ptr


def test_s99f_P3_refusal_journaled_once_and_owner_restore(env):
    did, chal = commit_change(env)
    good = GIO.read_active(env.paths)
    os.unlink(env.paths.active)
    for _ in range(2):
        with pytest.raises(GIO.GateError) as ei:
            GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
        assert ei.value.code == "ACTIVE_MISSING"
    assert types_(env).count("ACTIVE_REFUSED") == 1
    with pytest.raises(GIO.GateError):
        GA.restore_active(env.paths, env.cfg, reason="t", who="gate")
    r = GA.restore_active(env.paths, env.cfg, reason="owner restores")
    assert r["type"] == "ACTIVE_RESTORED" and GIO.read_active(env.paths) == good
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert h["params_merge"] == chal
    # P-3b: a hand-edited file is refused (journaled), then set aside by the owner's restore
    forged = challenger(env, b"forged")
    GIO.atomic_write_json(env.paths.active, dict(good, settings=forged,
                                                 settings_blob_sha256=GIO.sha256_obj(forged)))
    with pytest.raises(GIO.GateError) as ei:
        GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert ei.value.code == "ACTIVE_MISMATCH" and types_(env)[-1] == "ACTIVE_REFUSED"
    r = GA.restore_active(env.paths, env.cfg, reason="owner restores")
    assert Path(r["set_aside"]).is_file() and GIO.read_active(env.paths) == good
    assert GA.restore_active(env.paths, env.cfg, reason="again") == {"state": "consistent"}


def test_s99f_P6_cancel_queued_intent_command(env):
    te, _ = plant_pass(env)
    it = GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    with pytest.raises(GIO.GateError) as ei:
        GA.cancel_intent(env.paths, env.cfg, it["decision_id"], reason="x", who="gate")
    assert ei.value.code == "CANCEL_REFUSED"
    r = GA.cancel_intent(env.paths, env.cfg, it["decision_id"], reason="owner changed mind")
    assert r["type"] == "ABORTED" and r["stage"] == "INTENT"
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert not h["rebuild"] and "STAGING_CLAIM" not in types_(env)
    with pytest.raises(GIO.GateError) as ei:
        GA.cancel_intent(env.paths, env.cfg, it["decision_id"], reason="again")
    assert ei.value.code == "NOT_QUEUED"


def test_s99f_P6_rollback_cancels_a_queued_change_with_a_line(env):
    d1, _ = commit_change(env)
    GA.record_entitlement(env.paths, env.cfg, state="standing", cadence_draws=1)
    q = GA.retrain_intent(env.paths, dict(env.cfg, promotion_requires_calibration=False),
                          loop_info(env))
    r = GA.rollback(env.paths, env.cfg, reason="undo")
    ab = [x for x in GIO.journal_read(env.paths) if x["type"] == "ABORTED"]
    assert r["rolls_back"] == d1 and ab and ab[-1]["decision_id"] == q["decision_id"]
    assert ab[-1]["reason"] == "cancelled_by_rollback"


def test_s99f_P2_retrain_with_its_case_R_calibration_reaches_intent(env):
    """The apply side of P-2: the ENTITLEMENT names its case R try; that try's calibration record
    is checked; the case R PASS itself is never applied as a settings change."""
    plant_pass(env)
    GA.record_entitlement(env.paths, env.cfg, state="standing", cadence_draws=3, slice="A",
                          try_index=1)
    env.cooldown.write_text(json.dumps({"runs_since_retrain": 3}))
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck,
                                                        "calibration": D.calibration_ok})
    it = [r for r in GIO.journal_read(env.paths) if r["type"] == "INTENT"]
    assert h["rebuild"] and h["kind"] == "retrain" and len(it) == 1
    assert it[0]["calibration"] == {"required": True, "record_sha256": "c" * 64}


def test_s99f_F2_dangling_set_line_is_a_present_stop(env, monkeypatch):
    """write_stop crashed after its history line: stop_present reports it (fail closed), apply
    refuses, a second write_stop writes the file, clear_stop ends it."""
    real = GIO.atomic_write_json
    monkeypatch.setattr(GIO, "atomic_write_json", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    with pytest.raises(OSError):
        GIO.write_stop(env.paths, reason="t", who="owner")
    monkeypatch.setattr(GIO, "atomic_write_json", real)
    s = GIO.stop_present(env.paths)
    assert s and s["source"] == "gate_stop" and s["no_stop_file"]
    te, _ = plant_pass(env)
    with pytest.raises(GIO.StopPresent):
        GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    GIO.write_stop(env.paths, reason="again", who="owner")
    assert Path(env.paths.stop).is_file() and not GIO.stop_present(env.paths).get("no_stop_file")
    GIO.clear_stop(env.paths, reason="done")
    assert GIO.stop_present(env.paths) is None
    assert all(iv["clear_utc"] for iv in GIO.stop_intervals(env.paths))


# ============================================ s99f4 (task s99f4-item7-fix2, lane X3) ==========
def test_s99f4_T5_apply_off_at_claim_aborts_before_staging(env):
    """Attack2 T-5 (probe work/mut2/tests/probe_mut2_p1s2.py): apply set off between the hook's
    INTENT and the claim. The claim-time check (_claim_staging) aborts at INTENT; no STAGING_CLAIM
    is written and Steps 3/5 never run for the change."""
    te, chal = plant_pass(env)
    it = GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    off = dict(env.cfg, apply="off")
    with pytest.raises(GA.ApplyOff):
        rebuild(env, it["decision_id"], cfg=off, step2_sha=chal["step2_config"]["config_sha256"])
    last = GIO.journal_read(env.paths)[-1]
    assert last["type"] == "ABORTED" and last["stage"] == "INTENT", (last["stage"], types_(env))
    assert "STAGING_CLAIM" not in types_(env), types_(env)


def test_s99f4_T6_P4_rolled_back_state_checked_before_read_active(env):
    """Attack2 T-6: P-4 again, asserting the journal's own view before read_active is called (so
    the P-4 defect is caught by this test's assertion, not by P-3b's ACTIVE_MISMATCH): after the
    rollback's readback FAILED, d1 is ROLLED_BACK and reconcile finishes nothing for it."""
    did, chal = commit_change(env, confirm=False)
    r = GA.rollback(env.paths, env.cfg, reason="owner undo")
    GA.loop_readback(env.ws, env.paths, env.cfg, {"confirm": r["decision_id"], "cycle_id": "cX"},
                     seal("0" * 64, "0" * 64, None))         # mismatching seal -> FAILED
    ds = GA.decisions(GIO.journal_read(env.paths))
    assert ds[r["decision_id"]]["state"] == "FAILED"
    assert ds[did]["state"] == "ROLLED_BACK", ds[did]["state"]
    rec = GA.reconcile(env.paths, env.cfg)
    assert did not in rec["finished"] and did not in rec["cooldown_due"], rec
    assert GIO.read_active(env.paths)["settings"] == GA.GENESIS_SETTINGS


def test_s99f4_T7_P2_case_R_entitlement_with_failing_calibration_record(env):
    """Attack2 T-7: a valid case R entitlement (its slice and try name a TRY_DECLARED/TRY_ENDED
    PASS with its declaration), due, and a calibration record that does not pass: no retrain
    INTENT (the record check itself refuses, past the entitlement guards). Control: the same state
    with a passing record reaches the retrain INTENT."""
    plant_pass(env)
    GA.record_entitlement(env.paths, env.cfg, state="standing", cadence_draws=3, slice="A",
                          try_index=1)
    env.cooldown.write_text(json.dumps({"runs_since_retrain": 3}))

    def calib_fails(cfg, *, pass_test, geometry):
        return {"passed": False, "record_sha256": "d" * 64}
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck,
                                                        "calibration": calib_fails})
    assert not h["rebuild"] and "retrain_refused:CALIBRATION_MISSING" in h["notes"], h["notes"]
    assert "INTENT" not in types_(env)
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck,
                                                        "calibration": D.calibration_ok})
    assert h["rebuild"] and h["kind"] == "retrain"


def test_s99f4_X3_1_rollback_crash_with_kept_copy_broken_aborts_then_rebuilds(env, monkeypatch):
    """X3-1, the other branch: a rollback crashed at ROLLBACK_STAGED and its kept previous copy no
    longer verifies. reconcile ABORTs the rollback (named), the change stays in force, and the
    owner's next rollback takes the rebuild route."""
    did, chal = commit_change(env)
    monkeypatch.setattr(GA, "install_generation",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("killed")))
    with pytest.raises(RuntimeError):
        GA.rollback(env.paths, env.cfg, reason="x3")
    monkeypatch.undo()
    it = [r for r in GIO.journal_read(env.paths) if r["type"] == "INTENT"][-1]
    f = next((Path(env.paths.checkpoints) / it["prev_checkpoint_id"] / "files").iterdir())
    os.chmod(f, 0o644)
    f.write_bytes(b"damaged")
    rec = GA.reconcile(env.paths, env.cfg)
    last = GIO.journal_read(env.paths)[-1]
    assert rec["aborted"] and last["type"] == "ABORTED" and \
        last["reason"].startswith("rollback_restore_unavailable"), last
    assert GIO.read_active(env.paths)["decision_id"] == did
    r2 = GA.rollback(env.paths, env.cfg, reason="x3 again")
    assert r2["rebuild"] is True and r2["rolls_back"] == did


def test_s99f4_X3_1_non_gate_error_in_reconcile_fails_closed_named(env, monkeypatch):
    """The loop's _gate_hook turns only GateError into a refusal: any other failure inside the
    hook's reconcile comes out as GateError RECONCILE_FAILED."""
    monkeypatch.setattr(GIO, "journal_repair_torn_tail",
                        lambda *a, **k: (_ for _ in ()).throw(AttributeError("x")))
    with pytest.raises(GIO.GateError) as ei:
        GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert ei.value.code == "RECONCILE_FAILED" and "AttributeError" in str(ei.value)


def test_s99f4_X3_3_head_mark_refusals_and_owner_adopt(env):
    """X3-3: a marked (durable) last line is never cut as a torn tail; a journal with no head mark
    is refused until the owner adopts it (one JOURNAL_HEAD_ADOPTED line); a cut journal is refused
    even after adopt is offered to someone other than the owner."""
    with GIO.journal_lock(env.paths, timeout_s=5):
        GIO.journal_append(env.paths, {"type": "INTENT", "decision_id": "d1"})
        GIO.journal_append(env.paths, {"type": "ABORTED", "decision_id": "d1"})
    data = Path(env.paths.journal).read_bytes()
    Path(env.paths.journal).write_bytes(data[:-5])              # a durable line damaged
    with GIO.journal_lock(env.paths, timeout_s=5):
        with pytest.raises(GIO.JournalHeadMismatch):
            GIO.journal_repair_torn_tail(env.paths, who="t")
    assert Path(env.paths.journal).read_bytes() == data[:-5], "nothing cut"
    Path(env.paths.journal).write_bytes(data)
    os.unlink(GIO.journal_head_path(env.paths))                 # mark removed
    with pytest.raises(GIO.JournalHeadMismatch):
        GIO.journal_read(env.paths)
    with GIO.journal_lock(env.paths, timeout_s=5):
        with pytest.raises(GIO.GateError):
            GIO.journal_head_adopt(env.paths, reason="x", who="gate_loop")
        a = GIO.journal_head_adopt(env.paths, reason="checked by hand", who="owner")
    recs = GIO.journal_read(env.paths)
    assert recs[-1]["type"] == "JOURNAL_HEAD_ADOPTED" and recs[-1]["adopted_lines"] == 2 == a["seq"] - 1


def test_s99f4_X3_5_lock_timeout_key(env):
    """X3-5: the wait is cfg lock_timeout_s; absent, invalid or the retired U3 name: CONFIG_VALUE."""
    assert GA.lock_timeout(env.cfg) == 5.0
    for bad in ({}, {"lock_timeout_s": 0}, {"lock_timeout_s": True},
                {"lock_timeout_s": 5, "journal_lock_timeout_s": 5}):
        with pytest.raises(GIO.GateError) as ei:
            GA.lock_timeout(bad)
        assert ei.value.code == "CONFIG_VALUE", bad
