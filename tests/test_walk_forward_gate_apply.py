#!/usr/bin/env python3
"""[ITEM7 Lane 1, U3] Gates for the gate's state I/O (M0) and apply path.

Brief: docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md sections 2.1, 2.4, 4.2, 5 (U3 rows:
G21, G22, G23, G24, G25 incl. (f)-(i), G28 (b)-(d), G33, G34). The loop-level parts (merge into a
cycle, the (3, 5, 6) route, the seal readback) are in tests/test_walk_forward_gate_loop_hook.py.

CPU only, synthetic files only, no draw value, no child that touches the GPU. State lives under
/var/tmp (the gate refuses /tmp and /dev/shm by design). Each test names its gate in its id; the
mutant it kills is named in its docstring ("Mutant:"), and test_mutants_* run those mutants against
the code and require the gate to go red.

Run:  ~/venvs/torch/bin/python -m pytest -q tests/test_walk_forward_gate_apply.py -n 4   (or no -n)
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from agents import walk_forward_gate_io as GIO          # noqa: E402
from agents import walk_forward_gate_apply as GA        # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "u3_doubles", REPO / "tests" / "fixtures" / "wf_gate" / "u3" / "u3_doubles.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

BASE_TMP = os.environ.get("U3_TEST_TMP", "/var/tmp")
ALLOW = ["step2_apply", "step2_config"]


# ============================================================================ fixtures ====
@pytest.fixture(autouse=True)
def _private_halt(monkeypatch, tmp_path_factory):
    """/tmp/agent_halt on the host must not decide these tests: point the module at a private path."""
    p = Path(tempfile.mkdtemp(prefix="s38u3_halt_", dir=BASE_TMP)) / "agent_halt"
    monkeypatch.setattr(GIO, "AGENT_HALT_PATH", str(p))
    yield p
    shutil.rmtree(p.parent, ignore_errors=True)


class Env(SimpleNamespace):
    pass


@pytest.fixture
def env():
    base = Path(tempfile.mkdtemp(prefix="s38u3_", dir=BASE_TMP))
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
    ck_loaded = dict(ck, checkpoint_sha256=GIO.sha256_file(pointer))
    ws = SimpleNamespace(root=str(wsr), runs_dir=str(runs), checkpoint_path=str(pointer),
                         stream_id="stream-u3")
    e = Env(base=base, repo=repo, cfg=cfg, paths=paths, ws=ws, ck=ck_loaded, pointer=pointer)
    e.cooldown = wsr / ".chapter13_cooldown_state.json"
    yield e
    shutil.rmtree(base, ignore_errors=True)


def loop_info(e, n1_on=True, ck=None):
    return {"n1_on": n1_on, "workspace": e.ws.root, "loop_identity": GA.loop_identity(e.ws),
            "survivor_npz_sha256": None, "pointer": e.ws.checkpoint_path,
            "checkpoint": ck or e.ck, "planned_argv_sha256": []}


def challenger(e, tag=b"cfg-1"):
    c = GIO.put_blob(e.paths, b'{"synthetic_step2_config":"' + tag + b'"}')
    p = GIO.put_blob(e.paths, b'{"synthetic_pin":"' + tag + b'"}')
    return {"step2_apply": "on", "step2_config": {"config_sha256": c, "pin_sha256": p}}


def plant_pass(e, verdict="PASS", try_index=1, chal=None, **over):
    chal = chal if chal is not None else challenger(e)
    kw = dict(incumbent_sha=GIO.sha256_obj(GA.GENESIS_SETTINGS), challenger=chal,
              allowlist=ALLOW, workspace=e.ws.root, loop_identity=GA.loop_identity(e.ws))
    kw.update(over)
    return D.plant_try(GIO, e.paths, try_index=try_index, verdict=verdict, **kw), chal


def journal_types(e):
    return [r["type"] for r in GIO.journal_read(e.paths)]


def argv_sha(argv):
    return GIO.sha256_obj([str(a) for a in argv])


def dispatch_evidence(e, g, step, argv, n1_argv=None, cycle="cyc_00002"):
    """What the loop's child journal and N1 write for a gate-applied launch (both before Popen)."""
    with open(g["children_path"], "a") as f:
        f.write(json.dumps({"schema": "tfm.loop.child.v1", "event": "intent", "kind": "step",
                            "step": step, "argv": [str(a) for a in argv],
                            "argv_sha256": argv_sha(argv)}) + "\n")
    with open(g["n1_path"], "a") as f:
        f.write(json.dumps({"schema": "tfm.watcher.applied.v2", "record_id": f"r{step}{time.time_ns()}",
                            "disposition": "launch_intent", "cycle_id": cycle, "step": step,
                            "source": "gate", "source_ref": f"gate:{g['decision_id']}",
                            "argv_sha256": argv_sha(n1_argv or argv)}) + "\n")


def gctx_for(e, did, cycle="cyc_00002", reset=None):
    return {"decision_id": did, "cycle_id": cycle, "checkpoint": e.ck, "workspace": e.ws.root,
            "children_path": str(e.base / f"children_{cycle}.jsonl"),
            "n1_path": str(e.base / "n1.jsonl"), "histories": {"mode": "step1"},
            "cooldown_reset": reset}


def simulate_rebuild(e, did, *, stop_before_commit=False, step5_rc=0, mismatch_n1=False,
                     reset=None, step2_sha=None, cycle="cyc_00002", step3_rc=0):
    """Drive loop_after_step as the loop would for (3, 5): the 'children' are file writes.
    Step 3 writes survivors_with_scores.json in the workspace root (as run_step3_full_scoring.sh,
    output_file is dropped by WATCHER); Step 5 writes into the output_dir param it is given."""
    g = gctx_for(e, did, cycle=cycle, reset=reset)
    GA.loop_after_step(e.ws, e.paths, e.cfg, g, 0, {"rc": 0})
    argv3 = ["bash", "run_step3_full_scoring.sh", "--step2-apply", "on"]
    dispatch_evidence(e, g, 3, argv3, n1_argv=(argv3 + ["x"]) if mismatch_n1 else None, cycle=cycle)
    Path(e.ws.root, "survivors_with_scores.json").write_text(
        json.dumps([{"seed": 7000 + i} for i in range(9)]))
    if step3_rc:
        GA.loop_after_step(e.ws, e.paths, e.cfg, g, 3, {"rc": step3_rc})
        return g
    GA.loop_after_step(e.ws, e.paths, e.cfg, g, 3, {"rc": 0})
    upd = g["params_update"]
    argv5 = ["python3", "meta_prediction_optimizer_anti_overfit.py", "--survivors", upd["survivors"]]
    dispatch_evidence(e, g, 5, argv5, cycle=cycle)
    md = Path(upd["output_dir"])
    md.mkdir(parents=True, exist_ok=True)
    sc = Path(upd["survivors"])
    dc = {"training_input": {"file": sc.name, "file_sha256": GIO.sha256_file(sc), "rows": 9}}
    if step2_sha:
        dc["step2"] = {"config_sha256": step2_sha}
    (md / "best_model.meta.json").write_text(json.dumps({"data_context": dc}))
    (md / "best_model.cbm").write_bytes(b"rebuilt-" + did.encode())
    if stop_before_commit:
        GIO.write_stop(e.paths, reason="test", who="t")
    GA.loop_after_step(e.ws, e.paths, e.cfg, g, 5, {"rc": step5_rc})
    return g


def intent_for(e, **kw):
    te, chal = plant_pass(e, **kw)
    r = GA.apply_pass(e.paths, e.cfg, te, loop=loop_info(e), calibration=D.calibration_ok)
    return te, chal, r


def seal_arms(sidecar_sha, scored_sha, cfg_sha):
    return {"step6_k20": [{"record_sha256": "f" * 64, "w2_input": {
        "sidecar_sha256": sidecar_sha, "training_input_binding": {"scored_file_sha256": scored_sha},
        "model_step2_config_sha256": cfg_sha}}]}


# ============================================================================ M0: io ======
def test_m0_paths_refused_under_tmp_and_shm(env):
    """STATE_ROOT_REFUSED: state root or stop file under /tmp or /dev/shm."""
    for k, v in (("state_root", "/tmp/gate_state_x"), ("state_root", "/dev/shm/gs"),
                 ("stop_file", "/tmp/STOP")):
        with pytest.raises(GIO.StateRootRefused) as ei:
            GIO.gate_paths(dict(env.cfg, **{k: v}), env.repo)
        assert ei.value.code == "STATE_ROOT_REFUSED"


def test_m0_paths_refused_inside_main_tree_from_a_worktree():
    """A worktree's gate config pointing into the main tree is refused (the optuna-leak pattern).
    Path check only; nothing is written in the main tree."""
    main = GIO.main_tree_of(REPO)
    if main is None or os.path.realpath(main) == os.path.realpath(REPO):
        pytest.skip("this checkout is the main tree (or not a git worktree)")
    with pytest.raises(GIO.StateRootRefused):
        GIO.gate_paths({"state_root": str(Path(main) / "gate_state")}, REPO)


def test_m0_defaults(env):
    # s99f D-STATE (R-4): no per-tree default; an unset state_root refuses STATE_ROOT_UNSET for a
    # writer, and a reader gets None from gate_paths_if_set
    for bad in ({}, {"state_root": None}, {"state_root": "gate_state"}):
        with pytest.raises(GIO.StateRootUnset) as ei:
            GIO.gate_paths(bad, env.repo)
        assert ei.value.code == "STATE_ROOT_UNSET"
        assert GIO.gate_paths_if_set(bad, env.repo) is None
    assert GIO.gate_paths_if_set(env.cfg, env.repo) == env.paths
    p = GIO.gate_paths({"state_root": str(env.paths.root)}, env.repo)
    assert p.root == Path(os.path.realpath(env.paths.root))
    assert p.stop == p.root / "STOP" and p.journal.name == "journal.jsonl"
    assert {f for f in GIO.GatePaths.__dataclass_fields__} == {
        "root", "journal", "journal_lock", "instance_lock", "stop", "stop_history", "active",
        "blobs", "checkpoints", "staging", "tries", "exposures", "inspected", "requests"}


def test_m0_errors_shape():
    e = GIO.LockBusy("held")
    assert e.code == "LOCK_BUSY" and str(e) == "LOCK_BUSY: held" and isinstance(e, GIO.GateError)
    b = GIO.GateError("BLOB_MISMATCH", "x")
    assert b.code == "BLOB_MISMATCH" and str(b) == "BLOB_MISMATCH: x"
    for cls, code in ((GIO.StopPresent, "STOP_PRESENT"), (GIO.JournalCorrupt, "JOURNAL_CORRUPT"),
                      (GIO.StateRootRefused, "STATE_ROOT_REFUSED"), (GA.ApplyOff, "APPLY_OFF"),
                      (GA.N1Off, "N1_OFF"), (GA.PassStale, "PASS_STALE"), (GA.NotPass, "NOT_PASS"),
                      (GA.CheckpointMissing, "CHECKPOINT_MISSING"),
                      (GA.RebuildFailed, "REBUILD_FAILED"), (GA.ReadbackMismatch, "READBACK_MISMATCH"),
                      (GA.N1LockTimeout, "N1_LOCK_TIMEOUT")):
        assert cls().code == code and isinstance(cls(), GIO.GateError)


def test_m0_atomic_write_and_append(env):
    p = env.paths.root / "x.json"
    sha = GIO.atomic_write_json(p, {"b": 1, "a": [1, 2]})
    assert p.read_bytes() == b'{"a":[1,2],"b":1}' and sha == D.sha(p.read_bytes())
    lsha = GIO.append_jsonl_fsync(env.paths.root / "y.jsonl", {"z": 1})
    assert (env.paths.root / "y.jsonl").read_bytes() == b'{"z":1}\n' and lsha == D.sha(b'{"z":1}')
    assert not [q for q in env.paths.root.iterdir() if ".tmp." in q.name]


def test_m0_blob_write_once(env):
    sha = GIO.put_blob(env.paths, b"abc")
    p = env.paths.blobs / sha
    assert oct(p.stat().st_mode & 0o777) == "0o444" and GIO.read_blob(env.paths, sha) == b"abc"
    assert GIO.put_blob(env.paths, b"abc") == sha
    os.chmod(p, 0o644)
    p.write_bytes(b"tampered")
    with pytest.raises(GIO.GateError) as ei:
        GIO.read_blob(env.paths, sha)
    assert ei.value.code == "BLOB_MISMATCH"
    with pytest.raises(GIO.GateError) as ei:
        GIO.put_blob(env.paths, b"abc")
    assert ei.value.code == "BLOB_MISMATCH"
    with pytest.raises(GIO.GateError) as ei:
        GIO.read_blob(env.paths, "0" * 64)
    assert ei.value.code == "BLOB_MISSING"


def test_m0_journal_chain(env):
    with pytest.raises(GIO.GateError) as ei:
        GIO.journal_append(env.paths, {"type": "INTENT"})
    assert ei.value.code == "JOURNAL_LOCK_NOT_HELD"
    with GIO.journal_lock(env.paths, timeout_s=1):
        a = GIO.journal_append(env.paths, {"type": "INTENT", "decision_id": "d1"})
        b = GIO.journal_append(env.paths, {"type": "ABORTED", "decision_id": "d1"})
        with pytest.raises(GIO.GateError) as ei:
            GIO.journal_append(env.paths, {"type": "NOT_A_TYPE"})
        assert ei.value.code == "JOURNAL_TYPE_UNKNOWN"
    assert a["seq"] == 1 and a["prev_sha256"] == "0" * 64 and b["seq"] == 2
    assert a["schema"] == "tfm.gate.journal.v1" and a["slice"] is None and a["try_index"] is None
    # s99f F5 (brief 2.1 :129/:138): schema is a common field a caller may name (the journal's own);
    # seq, time_utc and prev_sha256 are only ever added by journal_append
    with GIO.journal_lock(env.paths, timeout_s=1):
        c = GIO.journal_append(env.paths, {"type": "ABORTED", "decision_id": "d2",
                                           "schema": "tfm.gate.journal.v1"})
        assert c["seq"] == 3 and c["schema"] == "tfm.gate.journal.v1"
        for k, v in (("schema", "tfm.gate.other.v1"), ("seq", 7), ("time_utc", "x"),
                     ("prev_sha256", "0" * 64)):
            with pytest.raises(GIO.GateError) as ei:
                GIO.journal_append(env.paths, {"type": "ABORTED", k: v})
            assert ei.value.code == "JOURNAL_FIELD_RESERVED", k
    recs = GIO.journal_read(env.paths)
    assert [r["seq"] for r in recs] == [1, 2, 3]
    lines = env.paths.journal.read_bytes().split(b"\n")
    assert b["prev_sha256"] == D.sha(lines[0])
    # an edited line breaks the chain
    env.paths.journal.write_bytes(lines[0].replace(b'"d1"', b'"d9"') + b"\n" + lines[1] + b"\n"
                                  + lines[2] + b"\n")
    with pytest.raises(GIO.JournalCorrupt):
        GIO.journal_read(env.paths)


def test_m0_journal_torn_tail_repaired_only_under_lock(env):
    with GIO.journal_lock(env.paths, timeout_s=1):
        GIO.journal_append(env.paths, {"type": "INTENT", "decision_id": "d1"})
    with open(env.paths.journal, "ab") as f:
        f.write(b'{"type":"COMMI')
    with pytest.raises(GIO.JournalCorrupt):
        GIO.journal_read(env.paths)
    with pytest.raises(GIO.GateError):
        GIO.journal_repair_torn_tail(env.paths, who="t")
    with GIO.journal_lock(env.paths, timeout_s=1):
        side = GIO.journal_repair_torn_tail(env.paths, who="t")
    assert side and Path(side).read_bytes().endswith(b'{"type":"COMMI')
    assert [r["type"] for r in GIO.journal_read(env.paths)] == ["INTENT"]


def test_g25i_lock_order(env):
    """G25 (i): lock order violated. Mutant: a later lock held while an earlier one is taken."""
    with GIO.journal_lock(env.paths, timeout_s=1):
        with pytest.raises(GIO.GateError) as ei:
            with GIO.instance_lock(env.paths, role="t"):
                pass
        assert ei.value.code == "LOCK_ORDER"
        with pytest.raises(GIO.GateError) as ei:
            with GIO.note_workspace_claim():
                pass
        assert ei.value.code == "LOCK_ORDER"
        with pytest.raises(GIO.GateError) as ei:
            with GIO.journal_lock(env.paths, timeout_s=0.1):
                pass
        assert ei.value.code == "LOCK_REENTRY"
        with pytest.raises(GIO.GateError) as ei:
            GIO.assert_no_journal_lock("a child")
        assert ei.value.code == "JOURNAL_LOCK_ACROSS_CHILD"
    with GIO.instance_lock(env.paths, role="t"):
        with GIO.note_workspace_claim():
            with GIO.journal_lock(env.paths, timeout_s=1):
                assert GIO.held_locks() == ["instance_lock", "workspace_claim", "journal_lock"]
    assert GIO.held_locks() == []


def _holder(env, lock, seconds=20):
    ready = env.base / f"ready_{lock.name}"
    src = D.hold_lock_script(lock, seconds, ready)
    p = subprocess.Popen([sys.executable, "-c", src], start_new_session=True)
    assert D.wait_file(ready), "holder did not start"
    return p


def test_m0_instance_and_journal_lock_busy(env):
    GIO.ensure_root(env.paths)
    p = _holder(env, env.paths.instance_lock)
    try:
        with pytest.raises(GIO.LockBusy):
            with GIO.instance_lock(env.paths, role="second --test"):
                pass
    finally:
        p.kill()
        p.wait()
    p = _holder(env, env.paths.journal_lock)
    try:
        t = time.monotonic()
        with pytest.raises(GIO.LockBusy):
            with GIO.journal_lock(env.paths, timeout_s=0.3):
                pass
        assert time.monotonic() - t < 3
    finally:
        p.kill()
        p.wait()


def test_g25f_stop_while_service_and_journal_busy(env):
    """G25 (f): --stop during a blocked child completes before the child is released: write_stop
    takes no lock, so a service holding the instance lock AND (mutant) the journal lock does not
    delay it. Mutant: write_stop takes the journal lock -> it would wait/raise here."""
    GIO.ensure_root(env.paths)
    p1 = _holder(env, env.paths.instance_lock, 30)
    p2 = _holder(env, env.paths.journal_lock, 30)
    try:
        t = time.monotonic()
        s = GIO.write_stop(env.paths, reason="owner stop during staging", who="owner")
        assert time.monotonic() - t < 2.0
        assert s["epoch"] == 1 and GIO.stop_present(env.paths)["source"] == "gate_stop"
        assert p1.poll() is None and p2.poll() is None          # the "child" is still blocked
    finally:
        for p in (p1, p2):
            p.kill()
            p.wait()


def test_m0_stop_file_history_epochs(env, _private_halt):
    assert GIO.stop_present(env.paths) is None
    s1 = GIO.write_stop(env.paths, reason="r1", who="anyone")
    GIO.write_stop(env.paths, reason="again", who="x")
    with pytest.raises(GIO.GateError) as ei:
        GIO.clear_stop(env.paths, reason="c", who="agent")
    assert ei.value.code == "STOP_CLEAR_REFUSED"
    c = GIO.clear_stop(env.paths, reason="owner clears", who="owner")
    assert c["epoch"] == s1["epoch"] == 1 and GIO.stop_present(env.paths) is None
    s2 = GIO.write_stop(env.paths, reason="r2", who="x")
    assert s2["epoch"] == 2
    ev = [e["event"] for e in GIO.read_stop_history(env.paths)]
    assert ev == ["SET", "SET_REPEAT", "CLEAR", "SET"]
    iv = GIO.stop_intervals(env.paths)
    assert iv[0]["clear_utc"] is not None and iv[1]["clear_utc"] is None
    assert GIO.stopped_at(env.paths, iv[0]["set_utc"]) and GIO.stopped_at(env.paths, "9999")
    # agent_halt honoured
    GIO.clear_stop(env.paths, reason="c2")
    _private_halt.write_text("halt")
    assert GIO.stop_present(env.paths)["source"] == "agent_halt"
    # a malformed STOP is still a stop (fail closed)
    _private_halt.unlink()
    env.paths.stop.write_text("not json")
    assert GIO.stop_present(env.paths)["unreadable"]


def test_m0_agent_halt_path_matches_kill_switch():
    """The /tmp/agent_halt value is the landed kill switch's default (kill_switch.py:60)."""
    src = (REPO / "agents" / "safety" / "kill_switch.py").read_text()
    assert 'halt_file_path: str = "/tmp/agent_halt"' in src
    gsrc = (REPO / "agents" / "walk_forward_gate_io.py").read_text()
    assert 'AGENT_HALT_PATH = "/tmp/agent_halt"' in gsrc     # (module constant; patched per test)


# ============================================================================ G21 / G34 =====
def test_g21a_only_pass_reaches_intent(env):
    """G21 (a). Mutant: apply on FAIL."""
    te, _ = plant_pass(env, verdict="FAIL")
    with pytest.raises(GA.NotPass):
        GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    assert journal_types(env) == ["TRY_DECLARED", "TRY_ENDED"]


def test_g21_apply_off_and_n1_off_write_nothing(env):
    te, _ = plant_pass(env)
    with pytest.raises(GA.ApplyOff):
        GA.apply_pass(env.paths, dict(env.cfg, apply="off"), te, loop=loop_info(env),
                      calibration=D.calibration_ok)
    with pytest.raises(GA.N1Off):
        GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env, n1_on=False),
                      calibration=D.calibration_ok)
    with pytest.raises(GA.N1Off):
        GA.apply_pass(env.paths, env.cfg, te, loop=None, calibration=D.calibration_ok)
    assert journal_types(env) == ["TRY_DECLARED", "TRY_ENDED"]


def test_g21c_apply_without_calibration_refused(env, monkeypatch):
    """G21 (c). Mutant: apply without calibration record."""
    te, _ = plant_pass(env)
    with pytest.raises(GA.CalibrationMissing):           # U2 module absent or no record
        monkeypatch.setitem(sys.modules, "agents.walk_forward_gate_stats", None)
        GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env))
    monkeypatch.setitem(sys.modules, "agents.walk_forward_gate_stats", D.fake_stats_module(False))
    with pytest.raises(GA.CalibrationMissing):
        GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env))
    assert journal_types(env) == ["TRY_DECLARED", "TRY_ENDED"]
    st = D.fake_stats_module(True)
    monkeypatch.setitem(sys.modules, "agents.walk_forward_gate_stats", st)
    import agents
    monkeypatch.setattr(agents, "walk_forward_gate_stats", st, raising=False)
    r = GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env))
    assert r["type"] == "INTENT" and r["calibration"]["record_sha256"] == "c" * 64
    assert st.calls and st.calls[0][0] == "per_draw_exact"
    # the setting off: no calibration needed (a registered setting, owner P7)
    assert GA._calibration(dict(env.cfg, promotion_requires_calibration=False), {}, None) == \
        {"required": False}


def test_g21b_retrain_order_blocked_by_apply_off_n1_off_stop(env):
    """G21 (b). Mutant: retrain order consumed with apply off."""
    for cfg, n1, stop, err in ((dict(env.cfg, apply="off"), True, False, GA.ApplyOff),
                               (env.cfg, False, False, GA.N1Off),
                               (env.cfg, True, True, GIO.StopPresent)):
        if stop:
            GIO.write_stop(env.paths, reason="t", who="t")
        with pytest.raises(err):
            GA.retrain_intent(env.paths, cfg, loop_info(env, n1_on=n1))
    assert "INTENT" not in journal_types(env)


def test_g34_intent_when_fresh(env):
    te, chal, r = intent_for(env)
    assert r["type"] == "INTENT" and r["kind"] == "settings"
    assert json.loads(GIO.read_blob(env.paths, r["target_settings_blob"])) == chal
    assert json.loads(GIO.read_blob(env.paths, r["prev_settings_blob"])) == GA.GENESIS_SETTINGS
    GA.verify_kept(env.paths, r["prev_checkpoint_id"])
    # idempotent: the same PASS twice gives the same line, no second INTENT
    r2 = GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    assert r2["seq"] == r["seq"] and journal_types(env).count("INTENT") == 1


@pytest.mark.parametrize("what", ["incumbent", "allowlist", "blob", "survivor_generation",
                                  "loop_identity", "workspace", "no_op"])
def test_g34_stale_pass_not_applied(env, what):
    """G34. Mutant: stale pass applied."""
    over, chal = {}, challenger(env)
    if what == "incumbent":
        over["incumbent_sha"] = "1" * 64
    elif what == "allowlist":
        over["allowlist"] = ["step2_apply"]
    elif what == "blob":
        b = chal["step2_config"]["config_sha256"]
        p = env.paths.blobs / b
        os.chmod(p, 0o644)
        p.unlink()
    elif what == "survivor_generation":
        over["survivor_npz_sha256"] = "2" * 64
    elif what == "loop_identity":
        over["loop_identity"] = "3" * 64
    elif what == "workspace":
        over["workspace"] = "/var/tmp/other_ws"
    elif what == "no_op":
        chal = dict(GA.GENESIS_SETTINGS)
    te, _ = plant_pass(env, chal=chal, **over)
    r = GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    assert r["type"] == "PASS_STALE", r
    assert "INTENT" not in journal_types(env)
    assert GA.pending_passes(GIO.journal_read(env.paths)) == []


def test_g25_stop_at_intent(env):
    """STOP rechecked at INTENT: nothing written, the PASS stays pending."""
    te, _ = plant_pass(env)
    GIO.write_stop(env.paths, reason="t", who="t")
    with pytest.raises(GIO.StopPresent):
        GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    assert journal_types(env) == ["TRY_DECLARED", "TRY_ENDED"]
    assert len(GA.pending_passes(GIO.journal_read(env.paths))) == 1


def test_g34_try_record_changed_after_verdict(env):
    te, _ = plant_pass(env)
    p = env.paths.tries / "A" / "1" / "declaration.json"
    p.write_text(p.read_text().replace("per_draw_exact", "block_signflip"))
    with pytest.raises(GIO.GateError) as ei:
        GA.apply_pass(env.paths, env.cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    assert ei.value.code == "TRY_RECORD_CHANGED"


# ============================================================================ commit / G33 ==
def test_g33_full_commit_one_point(env):
    """INTENT -> STAGING_CLAIM -> STAGED -> COMMITTED; active.json names both the settings and
    the checkpoint; the loop pointer's sha equals active.checkpoint_sha256; live files untouched
    until the switch; COOLDOWN_RESET once."""
    env.cooldown.write_text(json.dumps({"runs_since_retrain": 13, "other": 1}))
    te, chal, it = intent_for(env)
    live_before = GIO.sha256_file(env.ck["scored"]["path"])
    resets = []

    def reset():
        resets.append(1)
        env.cooldown.write_text(json.dumps({"runs_since_retrain": 0, "other": 1}))

    g = simulate_rebuild(env, it["decision_id"], reset=reset,
                         step2_sha=chal["step2_config"]["config_sha256"])
    t = journal_types(env)
    assert t[-5:] == ["INTENT", "STAGING_CLAIM", "STAGED", "COMMITTED", "COOLDOWN_RESET"]
    assert t.count("COMMITTED") == 1
    act = GIO.read_active(env.paths)
    assert act["generation"] == 1 and act["settings"] == chal
    assert act["settings_blob_sha256"] == GIO.sha256_obj(chal)
    assert GIO.sha256_file(env.pointer) == act["checkpoint_sha256"]
    ck = json.loads(env.pointer.read_text())
    assert ck["gate_checkpoint_id"] == act["checkpoint_id"]
    assert Path(ck["scored"]["path"]).is_relative_to(Path(env.ws.runs_dir) / GA.GEN_DIR)
    GA.verify_kept(env.paths, act["checkpoint_id"])
    assert GIO.sha256_file(env.ck["scored"]["path"]) == live_before     # old gen kept intact
    assert resets == [1] and json.loads(env.cooldown.read_text())["runs_since_retrain"] == 0
    assert g["state"] == "COMMITTED" and g["params_update"]["models_dir"].startswith(env.ws.runs_dir)
    assert not Path(g["staging_dir"]).exists()
    assert GA.applied_status(env.paths, it["decision_id"]) == "committed"     # not "applied" yet


def test_g33_live_restored_after_step3(env):
    """Step 3 rewrites <ws>/survivors_with_scores.json; when that is the live scored file it is
    restored from the kept copy right after Step 3 (live untouched at every durable state)."""
    live = Path(env.ws.root) / "survivors_with_scores.json"
    ck = D.make_checkpoint(Path(env.ws.root) / "tmpck", "live")
    shutil.copyfile(ck["scored"]["path"], live)
    ck["scored"]["path"] = str(live)
    D.write_pointer(env.pointer, ck)
    env.ck = dict(ck, checkpoint_sha256=GIO.sha256_file(env.pointer))
    before = live.read_bytes()
    te, chal, it = intent_for(env)
    g = simulate_rebuild(env, it["decision_id"])
    assert g["restored_after_step3"] == ["scored"]
    assert live.read_bytes() == before


def test_g25_stop_between_staged_and_committed(env):
    """G25: STOP set between STAGED and COMMITTED aborts; live untouched; active unchanged.
    Mutant: STOP not rechecked before COMMITTED."""
    te, chal, it = intent_for(env)
    ptr = env.pointer.read_bytes()
    with pytest.raises(GIO.StopPresent):
        simulate_rebuild(env, it["decision_id"], stop_before_commit=True)
    assert journal_types(env)[-1] == "ABORTED" and "COMMITTED" not in journal_types(env)
    assert env.pointer.read_bytes() == ptr and GIO.read_active(env.paths) is None
    assert not (env.paths.staging / it["decision_id"]).exists()


def test_g25_stop_at_dequeue(env):
    te, chal, it = intent_for(env)
    GIO.write_stop(env.paths, reason="t", who="t")
    g = gctx_for(env, it["decision_id"])
    with pytest.raises(GIO.StopPresent):
        GA.loop_after_step(env.ws, env.paths, env.cfg, g, 0, {"rc": 0})
    assert journal_types(env)[-1] == "ABORTED" and "STAGING_CLAIM" not in journal_types(env)


def test_g32b_rebuild_failure_leaves_live_and_settings(env):
    """G32 (b) at U3 level: a failed Step 5 -> FAILED before commit; settings not switched.
    Mutant: rebuild failure leaves settings switched."""
    te, chal, it = intent_for(env)
    ptr = env.pointer.read_bytes()
    with pytest.raises(GA.RebuildFailed):
        simulate_rebuild(env, it["decision_id"], step5_rc=1)
    assert journal_types(env)[-1] == "FAILED" and "COMMITTED" not in journal_types(env)
    assert GIO.read_active(env.paths) is None and env.pointer.read_bytes() == ptr


def test_g23d_dispatch_evidence_compared(env):
    """G23 (d): the child argv must match the N1 gate intent row. Mutant: not compared."""
    te, chal, it = intent_for(env)
    with pytest.raises(GA.RebuildFailed):
        simulate_rebuild(env, it["decision_id"], mismatch_n1=True)
    assert journal_types(env)[-1] == "FAILED"
    assert "dispatch evidence" in GIO.journal_read(env.paths)[-1]["reason"]


class _Crash(BaseException):
    pass


@pytest.mark.parametrize("point", ["before_pointer", "before_active", "before_cooldown"])
def test_g33_crash_after_commit_finished_forward(env, monkeypatch, point):
    """G33: a crash between COMMITTED and each later write; reconcile reaches one consistent state.
    G25 (h): a reader in between sees a coherent pair, because it reconciles first and checks the
    pointer against active.json. Mutant: two-file switch with no reference (reader skips both)."""
    te, chal, it = intent_for(env)
    real_ptr, real_aw = GA._write_pointer, GIO.atomic_write_json
    if point == "before_pointer":
        monkeypatch.setattr(GA, "_write_pointer", lambda *a: (_ for _ in ()).throw(_Crash()))
    elif point == "before_active":
        def aw(path, obj):
            if Path(path) == env.paths.active:
                raise _Crash()
            return real_aw(path, obj)
        monkeypatch.setattr(GIO, "atomic_write_json", aw)
    resets = []
    reset = (lambda: (_ for _ in ()).throw(_Crash())) if point == "before_cooldown" else \
        (lambda: resets.append(1))
    with pytest.raises(_Crash):
        simulate_rebuild(env, it["decision_id"], reset=reset)
    monkeypatch.setattr(GA, "_write_pointer", real_ptr)
    monkeypatch.setattr(GIO, "atomic_write_json", real_aw)
    assert journal_types(env).count("COMMITTED") == 1
    # mid-state: a reader that trusted either file alone would be wrong
    # s99f P-3a: active.json absent while a COMMITTED line exists is refused, never read as genesis
    try:
        act = GIO.read_active(env.paths)
    except GIO.GateError as e:
        assert e.code == "ACTIVE_MISSING" and point != "before_cooldown", e
        act = None
    ptr_sha = GIO.sha256_file(env.pointer)
    if point != "before_cooldown":
        assert act is None or act["checkpoint_sha256"] != ptr_sha
    out = GA.reconcile(env.paths, env.cfg)
    assert it["decision_id"] in out["finished"]
    act = GIO.read_active(env.paths)
    assert act["generation"] == 1 and GIO.sha256_file(env.pointer) == act["checkpoint_sha256"]
    # the hook (a reader) after a crash: reconciles, then the pair is coherent; it also performs
    # the cooldown reset the crash skipped, once, keyed by (decision, commit cycle)
    env.cooldown.write_text(json.dumps({"runs_since_retrain": 4}))
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg,
                           {"n1_on": True, "checkpoint": env.ck,
                            "cooldown_reset": lambda: env.cooldown.write_text(
                                json.dumps({"runs_since_retrain": 0}))})
    assert h["confirm"] == it["decision_id"] and not h["rebuild"]
    assert json.loads(env.cooldown.read_text())["runs_since_retrain"] == 0
    assert journal_types(env).count("COOLDOWN_RESET") == 1


def test_g25h_reader_refuses_mixed_pair(env, monkeypatch):
    """G25 (h) mutant kill: with reconcile disabled the hook must refuse a pointer that is not
    active.json's checkpoint (it never runs on a mixed pair)."""
    te, chal, it = intent_for(env)
    simulate_rebuild(env, it["decision_id"])
    D.write_pointer(env.pointer, env.ck)            # an old pointer next to the new active.json
    monkeypatch.setattr(GA, "reconcile", lambda *a, **k: {"in_progress": [], "cooldown_due": []})
    with pytest.raises(GIO.GateError) as ei:
        GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert ei.value.code == "GENERATION_MISMATCH"


def test_g33_crash_before_commit_aborted_and_restored(env):
    """A pre-commit crash (owner gone): ABORTED, staging deleted, live files restored."""
    live = Path(env.ws.root) / "survivors_with_scores.json"
    ck = D.make_checkpoint(Path(env.ws.root) / "tmpck", "live")
    shutil.copyfile(ck["scored"]["path"], live)
    ck["scored"]["path"] = str(live)
    D.write_pointer(env.pointer, ck)
    env.ck = dict(ck, checkpoint_sha256=GIO.sha256_file(env.pointer))
    before = live.read_bytes()
    te, chal, it = intent_for(env)
    g = gctx_for(env, it["decision_id"])
    GA.loop_after_step(env.ws, env.paths, env.cfg, g, 0, {"rc": 0})
    live.write_text("[]")                                # Step 3 overwrote it, then the crash
    # the claim names this (live) process; make the owner look gone
    with GIO.journal_lock(env.paths, timeout_s=1):
        pass
    lines = env.paths.journal.read_bytes().split(b"\n")[:-1]
    claim = json.loads(lines[-1])
    assert claim["type"] == "STAGING_CLAIM"
    out = GA.reconcile(env.paths, env.cfg)
    assert out["in_progress"] == [it["decision_id"]]     # owner alive: left alone
    orig = GA.owner_alive
    try:
        GA.owner_alive = lambda rec: False
        out = GA.reconcile(env.paths, env.cfg)
    finally:
        GA.owner_alive = orig
    assert out["aborted"] == [it["decision_id"]] and live.read_bytes() == before
    assert not Path(g["staging_dir"]).exists() and journal_types(env)[-1] == "ABORTED"


def test_g33_completion_idempotent(env):
    """G33 (b) / G28 (d): completion keyed (decision, cycle). Mutant: applied twice."""
    env.cooldown.write_text(json.dumps({"runs_since_retrain": 0}))
    n = []

    def reset():
        n.append(1)
        env.cooldown.write_text(json.dumps({"runs_since_retrain": 0}))

    assert GA.cooldown_reset_once(env.paths, env.cfg, "d_x", "cyc_1", reset) is True
    env.cooldown.write_text(json.dumps({"runs_since_retrain": 2}))   # counted after the reset
    assert GA.cooldown_reset_once(env.paths, env.cfg, "d_x", "cyc_1", reset) is False
    assert n == [1] and json.loads(env.cooldown.read_text())["runs_since_retrain"] == 2
    assert GA.cooldown_reset_once(env.paths, env.cfg, "d_x", "cyc_2", reset) is True


def test_g33_torn_journal_tail(env):
    te, chal, it = intent_for(env)
    with open(env.paths.journal, "ab") as f:
        f.write(b'{"type":"STAGING_CL')
    out = GA.reconcile(env.paths, env.cfg)
    assert out["torn"] and out["queued"] == [it["decision_id"]]


# ============================================================================ readback G32 ==
def _committed(env):
    te, chal, it = intent_for(env)
    cfgsha = chal["step2_config"]["config_sha256"]
    simulate_rebuild(env, it["decision_id"], step2_sha=cfgsha)
    st = [r for r in GIO.journal_read(env.paths) if r["type"] == "STAGED"][-1]
    return it["decision_id"], st, cfgsha


def test_g32_readback_confirmed(env):
    did, st, cfgsha = _committed(env)
    r = GA.loop_readback(env.ws, env.paths, env.cfg, {"confirm": did, "cycle_id": "c3"},
                         seal_arms(st["sidecar_sha256"], st["scored_sha256"], cfgsha))
    assert r["state"] == "CONFIRMED" and journal_types(env)[-1] == "CONFIRMED"
    assert GA.applied_status(env.paths, did) == "applied"
    assert GIO.stop_present(env.paths) is None


@pytest.mark.parametrize("bad", ["old_checkpoint", "old_scored", "config"])
def test_g32a_decisive_old_checkpoint_fails(env, bad):
    """G32 (a), decisive: settings switched but the seal names the old checkpoint (or another
    config) -> FAILED, the seal is not counted, STOP is set, status is not "applied"."""
    did, st, cfgsha = _committed(env)
    arms = seal_arms(env.ck["sidecar"]["sha256"] if bad == "old_checkpoint" else st["sidecar_sha256"],
                     env.ck["scored"]["sha256"] if bad == "old_scored" else st["scored_sha256"],
                     None if bad == "config" else cfgsha)
    r = GA.loop_readback(env.ws, env.paths, env.cfg, {"confirm": did, "cycle_id": "c3"}, arms)
    assert r["state"] == "FAILED" and journal_types(env)[-1] == "FAILED"
    assert GIO.stop_present(env.paths)["source"] == "gate_stop"
    assert GA.applied_status(env.paths, did) == "failed"


# ============================================================================ rollback G24 ==
def test_g24_rollback_restores_settings_and_checkpoint_twice(env):
    """G24. Mutants: (a) settings only; (b) restore read from the current file."""
    old_ptr_ck = json.loads(env.pointer.read_text())
    d1, st1, c1 = _committed(env)
    GA.loop_readback(env.ws, env.paths, env.cfg, {"confirm": d1, "cycle_id": "c3"},
                     seal_arms(st1["sidecar_sha256"], st1["scored_sha256"], c1))
    gen1 = GIO.read_active(env.paths)
    env.ck = dict(json.loads(env.pointer.read_text()), checkpoint_sha256=GIO.sha256_file(env.pointer))
    te2, _ = plant_pass(env, try_index=2, chal=challenger(env, b"cfg-2"),
                        incumbent_sha=gen1["settings_blob_sha256"])
    it2 = GA.apply_pass(env.paths, env.cfg, te2, loop=loop_info(env), calibration=D.calibration_ok)
    assert it2["type"] == "INTENT"
    simulate_rebuild(env, it2["decision_id"], cycle="cyc_00004")
    gen2 = GIO.read_active(env.paths)
    assert gen2["generation"] == 2
    # rollback 1: back to generation 1's settings and checkpoint
    r1 = GA.rollback(env.paths, env.cfg, reason="owner test")
    a = GIO.read_active(env.paths)
    assert r1["rolls_back"] == it2["decision_id"] and a["settings"] == gen1["settings"]
    assert a["checkpoint_id"] == gen1["checkpoint_id"] and a["generation"] == 3
    assert GIO.sha256_file(env.pointer) == a["checkpoint_sha256"]
    # rollback 2: walks back one more, to the genesis settings and the original checkpoint
    r2 = GA.rollback(env.paths, env.cfg, reason="owner test 2")
    a = GIO.read_active(env.paths)
    assert r2["rolls_back"] == d1 and a["settings"] == GA.GENESIS_SETTINGS
    ck = json.loads(env.pointer.read_text())
    assert ck["scored"]["sha256"] == old_ptr_ck["scored"]["sha256"]
    assert ck["sidecar"]["sha256"] == old_ptr_ck["sidecar"]["sha256"]
    with pytest.raises(GIO.GateError) as ei:
        GA.rollback(env.paths, env.cfg, reason="third")
    assert ei.value.code == "NOTHING_TO_ROLL_BACK"


def test_g24c_missing_checkpoint_rebuilds_not_skipped(env):
    """G24 (c). Mutant: missing checkpoint silently skipped."""
    d1, st1, c1 = _committed(env)
    it = [r for r in GIO.journal_read(env.paths) if r["type"] == "INTENT"][-1]
    kept = env.paths.checkpoints / it["prev_checkpoint_id"] / "files"
    f = next(kept.iterdir())
    os.chmod(f, 0o644)
    f.write_bytes(b"damaged")
    before = GIO.read_active(env.paths)
    r = GA.rollback(env.paths, env.cfg, reason="kept copy damaged")
    assert r["rebuild"] is True and r["state"] == "ROLLBACK_INTENT"
    assert GIO.read_active(env.paths) == before            # nothing switched from bad bytes
    assert journal_types(env)[-1] == "ROLLBACK_INTENT"
    # the loop picks it up as a queued rebuild of the restored settings
    env.ck = dict(json.loads(env.pointer.read_text()), checkpoint_sha256=GIO.sha256_file(env.pointer))
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert h["rebuild"] and h["decision_id"] == r["decision_id"]
    assert h["params_merge"] == GA.GENESIS_SETTINGS


def test_g25g_rollback_during_stop_and_entitlement_off(env):
    d1, st1, c1 = _committed(env)
    GA.record_entitlement(env.paths, dict(env.cfg, retrain_cadence_draws=10), state="standing",
                          trigger_policy="n_draws", checkpoint_lineage="x")
    GIO.write_stop(env.paths, reason="owner", who="owner")
    r = GA.rollback(env.paths, env.cfg, reason="during stop")
    assert r["state"] == "ROLLBACK_COMMITTED" and r["entitlement_off"]
    assert GA.current_entitlement(GIO.journal_read(env.paths))["state"] == "off"
    assert GIO.read_active(env.paths)["entitlement"]["state"] == "off"
    # the unconfirmed change it undid no longer waits for a readback; the rollback does
    ds = GA.decisions(GIO.journal_read(env.paths))
    assert ds[d1]["state"] == "ROLLED_BACK"
    GIO.clear_stop(env.paths, reason="t")
    env.ck = dict(json.loads(env.pointer.read_text()), checkpoint_sha256=GIO.sha256_file(env.pointer))
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert h["confirm"] == r["decision_id"] and h["params_merge"] == GA.GENESIS_SETTINGS


def _rollback_lines(env):
    return [r for r in GIO.journal_read(env.paths) if str(r["type"]).startswith("ROLLBACK_")]


def test_s99f3_g24_every_rollback_line_names_rolls_back(env):
    """Brief :155: ROLLBACK_INTENT ... ROLLBACK_CONFIRMED carry `rolls_back` = the decision id, on
    both rollback paths: the kept checkpoint intact (INTENT, STAGED, COMMITTED at once, CONFIRMED
    from the next seal) and the kept copy damaged (INTENT, then the loop's rebuild writes
    STAGING_CLAIM, STAGED, COMMITTED). Unfixed: STAGED/COMMITTED/STAGING_CLAIM/CONFIRMED lack it."""
    d1, st1, c1 = _committed(env)
    r = GA.rollback(env.paths, env.cfg, reason="undo")
    assert r["state"] == "ROLLBACK_COMMITTED"
    env.ck = dict(json.loads(env.pointer.read_text()), checkpoint_sha256=GIO.sha256_file(env.pointer))
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert h["confirm"] == r["decision_id"]
    rst = [x for x in _rollback_lines(env) if x["type"] == "ROLLBACK_STAGED"][-1]
    rb = GA.loop_readback(env.ws, env.paths, env.cfg, {"confirm": r["decision_id"], "cycle_id": "c5"},
                          seal_arms(rst["sidecar_sha256"], rst["scored_sha256"], None))
    assert rb["state"] == "CONFIRMED", rb
    lines = _rollback_lines(env)
    assert [x["type"] for x in lines] == ["ROLLBACK_INTENT", "ROLLBACK_STAGED",
                                          "ROLLBACK_COMMITTED", "ROLLBACK_CONFIRMED"], lines
    assert all(x.get("rolls_back") == d1 for x in lines), [(x["type"], x.get("rolls_back"))
                                                           for x in lines]


def test_s99f3_g24c_rebuild_rollback_lines_name_rolls_back(env):
    d1, st1, c1 = _committed(env)
    it = [r for r in GIO.journal_read(env.paths) if r["type"] == "INTENT"][-1]
    f = next((env.paths.checkpoints / it["prev_checkpoint_id"] / "files").iterdir())
    os.chmod(f, 0o644)
    f.write_bytes(b"damaged")
    r = GA.rollback(env.paths, env.cfg, reason="kept copy damaged")
    assert r["rebuild"] is True
    env.ck = dict(json.loads(env.pointer.read_text()), checkpoint_sha256=GIO.sha256_file(env.pointer))
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert h["rebuild"] and h["decision_id"] == r["decision_id"]
    simulate_rebuild(env, r["decision_id"], cycle="cyc_00005")
    lines = _rollback_lines(env)
    assert [x["type"] for x in lines] == ["ROLLBACK_INTENT", "ROLLBACK_STAGING_CLAIM",
                                          "ROLLBACK_STAGED", "ROLLBACK_COMMITTED"], lines
    assert all(x.get("rolls_back") == d1 for x in lines), [(x["type"], x.get("rolls_back"))
                                                           for x in lines]


# ======================================================= s99f3 incumbent_defaults (U2 key) ==
def test_s99f3_genesis_incumbent_is_config_incumbent_defaults(env):
    """The incumbent before any commit is the config's incumbent_defaults (U2's key; U2's
    declare_try records it as the try's incumbent). U3 read "incumbent_settings", which no config
    names, so a PASS declared against changed defaults was refused stale and one declared against
    the built-in default was applied against the wrong incumbent."""
    inc = challenger(env, b"defaults")
    cfg = dict(env.cfg, incumbent_defaults=inc)
    assert GA.incumbent_genesis(cfg) == inc
    s, s_sha, act = GA.active_settings(env.paths, cfg)
    assert s == inc and s_sha == GIO.sha256_obj(inc) and act is None
    # a PASS declared against the built-in default is stale under these defaults
    te, _ = plant_pass(env, chal=challenger(env, b"c1"))
    r = GA.apply_pass(env.paths, cfg, te, loop=loop_info(env), calibration=D.calibration_ok)
    assert r["type"] == "PASS_STALE" and "incumbent" in json.dumps(r), r
    # one declared against incumbent_defaults reaches INTENT, and INTENT's prev is those defaults
    te2, _ = plant_pass(env, try_index=2, chal=challenger(env, b"c2"),
                        incumbent_sha=GIO.sha256_obj(inc))
    it = GA.apply_pass(env.paths, cfg, te2, loop=loop_info(env), calibration=D.calibration_ok)
    assert it["type"] == "INTENT", it
    assert json.loads(GIO.read_blob(env.paths, it["prev_settings_blob"])) == inc
    # the retired key is refused, never silently ignored
    with pytest.raises(GIO.GateError) as ei:
        GA.incumbent_genesis(dict(env.cfg, incumbent_settings=inc))
    assert ei.value.code == "CONFIG_VALUE"
    # absent: Step 2 off (plan v3 D9)
    assert GA.incumbent_genesis(env.cfg) == GA.GENESIS_SETTINGS


# ============================================ s99f3 CLI: owner restore_active / cancel_intent ==
CLI = REPO / "scripts" / "walk_forward_gate.py"


def _cli_cfg(env, state_root="set"):
    """The committed config with this test's state root (D-STATE) and apply on."""
    raw = json.loads((REPO / "configs" / "walk_forward_gate.json").read_text())
    raw["state_root"] = str(env.paths.root) if state_root == "set" else state_root
    if raw.get("stop_file") is not None:
        raw["stop_file"] = str(Path(env.paths.root) / "STOP")
    raw["apply"] = "on"
    p = env.base / f"cli_cfg_{state_root is None}.json"
    p.write_text(json.dumps(raw))
    return p


def _cli(cfgp, *args):
    # [s109t A6] the CLI runs F5 first; this test's config stands in for the committed one
    sys.path.insert(0, str(REPO / "tests" / "fixtures" / "wf_gate"))
    from cli_as_committed import as_committed
    return subprocess.run(as_committed([sys.executable, str(CLI), "--config", str(cfgp), *args],
                                       cfgp),
                          capture_output=True, text=True, timeout=120, cwd=str(REPO),
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES=""))


def test_s99f3_cli_restore_active(env):
    """--restore-active --reason R calls restore_active(who="owner"): a hand-edited active.json is
    set aside and rewritten from the last commit line (P-3b). No --reason, or no state root, is
    refused (exit 2) with nothing written."""
    d1, st1, c1 = _committed(env)
    good = GIO.read_active(env.paths)
    forged = challenger(env, b"forged")
    GIO.atomic_write_json(env.paths.active, dict(good, settings=forged,
                                                 settings_blob_sha256=GIO.sha256_obj(forged)))
    n0 = len(GIO.journal_read(env.paths))
    unset = _cli(_cli_cfg(env, state_root=None), "--restore-active", "--reason", "x")
    assert unset.returncode == 2 and "STATE_ROOT_UNSET" in unset.stderr, unset.stderr[-300:]
    noreason = _cli(_cli_cfg(env), "--restore-active")
    assert noreason.returncode == 2 and "--reason" in noreason.stderr, noreason.stderr[-300:]
    assert len(GIO.journal_read(env.paths)) == n0
    with pytest.raises(GIO.GateError):
        GIO.read_active(env.paths)
    p = _cli(_cli_cfg(env), "--restore-active", "--reason", "owner repair")
    assert p.returncode == 0, p.stderr[-400:]
    out = json.loads(p.stdout)
    assert out["type"] == "ACTIVE_RESTORED" and out["who"] == "owner"
    assert Path(out["set_aside"]).is_file() and GIO.read_active(env.paths) == good
    p2 = _cli(_cli_cfg(env), "--restore-active", "--reason", "again")
    assert p2.returncode == 0 and json.loads(p2.stdout) == {"state": "consistent"}


def test_s99f3_cli_cancel_intent(env):
    """--cancel-intent DID --reason R calls cancel_intent(who="owner"): one ABORTED line, stage
    INTENT; a second call refuses NOT_QUEUED (exit 2). No --reason, or no state root: exit 2,
    nothing written."""
    te, chal, it = intent_for(env)
    did = it["decision_id"]
    n0 = len(GIO.journal_read(env.paths))
    unset = _cli(_cli_cfg(env, state_root=None), "--cancel-intent", did, "--reason", "x")
    assert unset.returncode == 2 and "STATE_ROOT_UNSET" in unset.stderr, unset.stderr[-300:]
    noreason = _cli(_cli_cfg(env), "--cancel-intent", did)
    assert noreason.returncode == 2 and "--reason" in noreason.stderr, noreason.stderr[-300:]
    assert len(GIO.journal_read(env.paths)) == n0
    p = _cli(_cli_cfg(env), "--cancel-intent", did, "--reason", "owner changed mind")
    assert p.returncode == 0, p.stderr[-400:]
    out = json.loads(p.stdout)
    assert out["type"] == "ABORTED" and out["stage"] == "INTENT" and out["who"] == "owner"
    assert out["decision_id"] == did and out["reason"] == "cancelled:owner changed mind"
    assert GA.decisions(GIO.journal_read(env.paths))[did]["state"] == "ABORTED"
    again = _cli(_cli_cfg(env), "--cancel-intent", did, "--reason", "again")
    assert again.returncode == 2 and "NOT_QUEUED" in again.stderr, again.stderr[-300:]


# ============================================================================ G28 =========
def test_g27c_g28_entitlement_cadence_and_due_rule(env):
    """G27 (c) cadence null refuses; G28 (c) the due rule never reads the primary trigger.
    Mutant: due rule reads primary type."""
    with pytest.raises(GIO.GateError) as ei:
        GA.record_entitlement(env.paths, env.cfg, state="standing")
    assert ei.value.code == "CADENCE_UNSET"
    GA.record_entitlement(env.paths, env.cfg, state="standing", cadence_draws=5,
                          due_rule="all_triggers")
    primary_misses = {"evaluation": {"trigger_type": "consecutive_misses", "metrics": {
        "all_triggers": ["consecutive_misses", "n_draws_accumulated"]}}}
    env.cooldown.write_text(json.dumps({"runs_since_retrain": 1}))
    assert GA.entitlement_due(env.ws, env.paths, env.cfg, {"last_c13_result": primary_misses})
    no_ndraws = {"evaluation": {"trigger_type": "n_draws_accumulated",
                                "metrics": {"all_triggers": ["consecutive_misses"]}}}
    assert not GA.entitlement_due(env.ws, env.paths, env.cfg, {"last_c13_result": no_ndraws})
    GA.record_entitlement(env.paths, env.cfg, state="standing", cadence_draws=5, due_rule="counter")
    assert not GA.entitlement_due(env.ws, env.paths, env.cfg, {"last_c13_result": primary_misses})
    env.cooldown.write_text(json.dumps({"runs_since_retrain": 5}))
    assert GA.entitlement_due(env.ws, env.paths, env.cfg, {"last_c13_result": None})   # no-grade draw
    GA.record_entitlement(env.paths, env.cfg, state="off")
    assert not GA.entitlement_due(env.ws, env.paths, env.cfg, {})


def test_g28b_retrain_resets_counter(env):
    """G28 (b): the gate retrain path resets the cooldown counter. Mutant: counter not reset."""
    # s99f P-2: the entitlement names its case R try, whose calibration record is checked
    plant_pass(env)
    GA.record_entitlement(env.paths, env.cfg, state="standing", cadence_draws=3, slice="A",
                          try_index=1)
    env.cooldown.write_text(json.dumps({"runs_since_retrain": 3}))
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck,
                                                        "calibration": D.calibration_ok})
    assert h["rebuild"] and h["kind"] == "retrain" and h["params_merge"] == GA.GENESIS_SETTINGS

    def reset():
        env.cooldown.write_text(json.dumps({"runs_since_retrain": 0}))

    simulate_rebuild(env, h["decision_id"], reset=reset)
    assert json.loads(env.cooldown.read_text())["runs_since_retrain"] == 0
    assert [r for r in GIO.journal_read(env.paths) if r["type"] == "COOLDOWN_RESET"][0][
        "decision_id"] == h["decision_id"]


# ============================================================================ hook =========
def test_g22_hook_merges_and_names_gate_source(env):
    te, chal, it = intent_for(env)
    with GIO.journal_lock(env.paths, timeout_s=1):
        pass
    # queued INTENT -> rebuild cycle; per-step overlay; N1 source gate:<d>
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert h["rebuild"] and h["decision_id"] == it["decision_id"]
    assert h["params_merge"] == {k: chal[k] for k in ALLOW}
    assert h["n1_source"] == f"gate:{it['decision_id']}"
    s3, s5 = h["step_params"][3], h["step_params"][5]
    assert s3["step2_apply"] == "on" and s5["step2_apply"] == "on" and h["step_params"][6] == {}
    assert GIO.sha256_file(s3["config"]) == chal["step2_config"]["config_sha256"]
    assert s5["step2_config"] == s3["config"]
    pin = Path(s3["config"]).with_name("optimal_scorer_config.pin.json")
    assert GIO.sha256_file(pin) == chal["step2_config"]["pin_sha256"]


def test_g22_hook_n1_off_refused_with_settings_in_force(env):
    d1, st1, c1 = _committed(env)
    env.ck = dict(json.loads(env.pointer.read_text()), checkpoint_sha256=GIO.sha256_file(env.pointer))
    with pytest.raises(GA.N1Off):
        GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": False, "checkpoint": env.ck})


def test_g21_hook_apply_off_routine(env):
    plant_pass(env)
    h = GA.loop_cycle_hook(env.ws, env.paths, dict(env.cfg, apply="off"),
                           {"n1_on": True, "checkpoint": env.ck, "calibration": D.calibration_ok})
    assert not h["rebuild"] and h["params_merge"] == {} and "apply_refused:APPLY_OFF" in h["notes"]
    assert "INTENT" not in journal_types(env)


def test_g25_hook_in_progress_elsewhere_refuses(env):
    te, chal, it = intent_for(env)
    g = gctx_for(env, it["decision_id"])
    GA.loop_after_step(env.ws, env.paths, env.cfg, g, 0, {"rc": 0})     # this process owns it
    with pytest.raises(GIO.GateError) as ei:
        GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert ei.value.code == "DECISION_IN_PROGRESS"


# ============================================================================ N1 (G22/G23) ==
def _n1_module():
    from agents import watcher_applied_record as R
    return R


def test_g22b_n1_records_gate_not_operator(env):
    """G22 (b): today set_param_sources drops an unknown source and the key reads 'operator'.
    Mutant: gate recorded as operator."""
    R = _n1_module()
    rec = R.AppliedRecorder(str(env.base / "n1"), 1.0, run_id="wr-test")
    rec.set_cycle("cyc_1")
    rec.set_param_sources({"step2_apply": "gate:d_abc", "seal_k": "loop_context",
                           "bogus": "not_a_source"})
    assert rec.param_sources == {"step2_apply": "gate", "seal_k": "loop_context"}
    assert rec.param_source_refs == {"step2_apply": "gate:d_abc"}

    class Agent:
        pass

    def fn(agent, step, params, **kw):
        rec.build_rows(step, {"step2_apply": None}, dict(params), dict(params),
                       ["python3", "x.py", "--step2-apply", "on"], {}, {})
        rec.arm_launch(step)
        rec.launched(step, 4242)
        return {"success": True}

    rec.dispatch(fn, Agent(), 5, {"step2_apply": "on"})
    rows, _ = R.read_records(rec.path)
    sa = [r for r in rows if r["key"] == "step2_apply"]
    assert sa and sa[0]["source"] == "gate" and sa[0]["source_ref"] == "gate:d_abc"
    # value: agents/watcher_applied_types.py:121,133 type step2_apply as bool while Steps 3/5 take
    # off|on, so N1 writes it null with redaction type_mismatch (pre-existing; U3 report, open point)
    assert sa[0]["value"] in ("on", None)
    assert not any(r.get("disposition") == "launch_intent" for r in rows)


def test_g23_n1_intent_before_popen_and_refuse_on_timeout(env):
    """G23 (a) N1 row before Popen; (b) timeout refuses a gate-applied launch (non-gate launches
    unchanged). Mutants: (a) row after Popen; (b) timeout skips the record and the child runs."""
    R = _n1_module()
    rec = R.AppliedRecorder(str(env.base / "n1"), 0.3, run_id="wr-test")
    rec.set_cycle("cyc_1")
    rec.set_param_sources({"step2_apply": "gate:d_abc"})
    rec.set_gate_launch("d_abc")
    seen = {}

    def fn(agent, step, params, **kw):
        rec.build_rows(step, {"step2_apply": None}, dict(params), dict(params),
                       ["python3", "x.py", "--step2-apply", "on"], {}, {})
        rec.arm_launch(step)
        seen["rows_at_popen"] = R.read_records(rec.path)[0]
        rec.launched(step, 1)
        return {"success": True}

    rec.dispatch(fn, object(), 3, {"step2_apply": "on"})
    intents = [r for r in seen["rows_at_popen"] if r["disposition"] == "launch_intent"]
    assert intents and all(r["source_ref"] == "gate:d_abc" for r in intents if r["source"] == "gate")
    assert any(r["key"] == "step2_apply" for r in intents)
    assert all(r["child_pid"] is None and r["argv_sha256"] for r in intents)
    # lock held by another process: the gate launch is refused before Popen
    rec.path.parent.mkdir(parents=True, exist_ok=True)
    p = _holder(env, R.lock_path(rec.path), 30)
    try:
        launched = []

        def fn2(agent, step, params, **kw):
            rec.build_rows(step, {}, dict(params), dict(params), ["python3", "y.py"], {}, {})
            rec.arm_launch(step)
            launched.append(step)
            return {"success": True}

        with pytest.raises(R.N1GateLaunchRefused) as ei:
            rec.dispatch(fn2, object(), 5, {"step2_apply": "on"})
        assert ei.value.code == "N1_LOCK_TIMEOUT" and launched == []
        # the same timeout on a NON-gate launch: logged, the child runs (today's behaviour kept)
        rec.set_gate_launch(None)
        rec.dispatch(fn2, object(), 5, {"step2_apply": "on"})
        assert launched == [5] and rec.errors[-1]["code"] == "lock_timeout"
    finally:
        p.kill()
        p.wait()


def test_g23_watcher_agent_refuses_child_on_gate_intent_failure(env):
    """G23 (b) at the WATCHER launch site (agents/watcher_agent.py _run_step_streaming): the
    gate intent failure starts no child, the loop's child journal says launch_failed and the
    loop hook carries the refusal (N1_LOCK_TIMEOUT)."""
    from agents import watcher_agent as WA
    from agents import watcher_loop as WL
    R = _n1_module()
    rec = R.AppliedRecorder(str(env.base / "n1"), 0.2, run_id="wr-test")
    rec.set_cycle("cyc_1")
    rec.set_gate_launch("d_abc")
    marker = env.base / "child_ran"
    cmd = [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('ran')"]

    class Ctx:
        pass

    ctx = R._Dispatch(5, 0, "ln-x", [], "cyc_1")
    ctx.items = []
    ctx.argv_sha256 = argv_sha(cmd)
    rec._ctx = ctx
    hook = WL.StepHook(WL.ChildJournal(str(env.base / "children.jsonl")))
    fake = SimpleNamespace(_loop_ctx=hook, _n1_record=rec)
    rec.path.parent.mkdir(parents=True, exist_ok=True)
    p = _holder(env, R.lock_path(rec.path), 30)
    try:
        with pytest.raises(R.N1GateLaunchRefused):
            WA.WatcherAgent._run_step_streaming(fake, cmd, 5, 30)
    finally:
        p.kill()
        p.wait()
    time.sleep(0.3)
    assert not marker.exists()
    ev = [json.loads(x) for x in (env.base / "children.jsonl").read_text().splitlines()]
    assert [e["event"] for e in ev] == ["intent", "launch_failed"]
    assert hook.refusal is not None and hook.refusal.code == "N1_LOCK_TIMEOUT"


# ============================================================================ mutants ======
# Each mutant weakens the code under test; its gate must go red. Run in a subprocess on a copy of
# the module (the source here is never written as .py into the repository).
MUTANTS = {
    "G21a_apply_on_fail": ("agents/walk_forward_gate_apply.py",
                           [('try_ended.get("verdict") != "PASS" or try_ended.get("published") != "PASS":',
                             'False:'),
                            ('    if result.get("verdict") != "PASS":\n', '    if False:\n')],
                           None, "test_g21a_only_pass_reaches_intent"),
    "G21c_no_calibration": ("agents/walk_forward_gate_apply.py",
                            "    calib = _calibration(cfg, decl, calibration)\n",
                            "    calib = {'required': False}\n", "test_g21c_apply_without_calibration_refused"),
    "G34_stale_applied": ("agents/walk_forward_gate_apply.py", "        if stale:\n",
                          "        if False:\n", "test_g34_stale_pass_not_applied"),
    "G25_no_stop_recheck_commit": ("agents/walk_forward_gate_apply.py",
                                   '        claim = d["records"].get("STAGING_CLAIM")\n        s = GIO.stop_present(paths)\n',
                                   '        claim = d["records"].get("STAGING_CLAIM")\n        s = None\n',
                                   "test_g25_stop_between_staged_and_committed"),
    "G25f_stop_takes_journal_lock": ("agents/walk_forward_gate_io.py",
                                     "    ensure_root(paths)\n    cur = stop_present(paths, agent_halt=\"\")\n",
                                     "    ensure_root(paths)\n    _l = journal_lock(paths, timeout_s=10); _l.__enter__()\n"
                                     "    cur = stop_present(paths, agent_halt=\"\")\n",
                                     "test_g25f_stop_while_service_and_journal_busy"),
    "G25i_no_lock_order": ("agents/walk_forward_gate_io.py", "    later = [r for r in held if r > rank]\n",
                           "    later = []\n", "test_g25i_lock_order"),
    "G24a_settings_only": ("agents/walk_forward_gate_apply.py",
                           # s99f4 X3-1: the rollback's commit line is built in _rollback_commit
                           "    act = build_active(gen, did, target, cid, ck_sha, _ent_view(ent))\n",
                           "    act = build_active(gen, did, target, tcom['checkpoint_id'], "
                           "tcom['active']['checkpoint_sha256'], _ent_view(ent))\n",
                           "test_g24_rollback_restores_settings_and_checkpoint_twice"),
    "G24c_missing_skipped": ("agents/walk_forward_gate_apply.py", "        except CheckpointMissing:\n            man = None\n",
                             "        except CheckpointMissing:\n            raise GateError('NOTHING_TO_ROLL_BACK', 'skip')\n",
                             "test_g24c_missing_checkpoint_rebuilds_not_skipped"),
    "G33_two_commit_points": ("agents/walk_forward_gate_apply.py",
                              "    _finish_commit(paths, com)\n    ctx[\"state\"] = \"COMMITTED\"\n",
                              "    GIO.atomic_write_json(paths.active, com['active'])\n    ctx[\"state\"] = \"COMMITTED\"\n",
                              "test_g33_full_commit_one_point"),
    "G33_completion_twice": ("agents/walk_forward_gate_apply.py",
                             '        if any(r.get("type") == "COOLDOWN_RESET" and r.get("decision_id") == did\n'
                             '               and r.get("cycle_id") == cycle_id for r in recs):\n            return False\n    reset_fn()',
                             "        pass\n    reset_fn()", "test_g33_completion_idempotent"),
    "G32a_readback_skipped": ("agents/walk_forward_gate_apply.py", "    if not arms:\n        bad.append(\"no seal records\")\n",
                              "    arms = {}\n", "test_g32a_decisive_old_checkpoint_fails"),
    "G23d_not_compared": ("agents/walk_forward_gate_apply.py",
                          '    if not ran or not intents or ran[-1].get("argv_sha256") != intents[-1].get("argv_sha256"):\n',
                          "    if not ran:\n", "test_g23d_dispatch_evidence_compared"),
    "G22b_gate_as_operator": ("agents/watcher_applied_record.py",
                              '        self.param_source_refs = {k: v for k, v in m.items()\n',
                              '        self.param_source_refs = {k: v for k, v in {}.items()\n',
                              "test_g22b_n1_records_gate_not_operator"),
    "G23b_timeout_skips": ("agents/watcher_applied_record.py", "            raise N1GateLaunchRefused(gerr.code, step)\n",
                           "            return\n", "test_g23_n1_intent_before_popen_and_refuse_on_timeout"),
    "G23a_row_after_popen": ("agents/watcher_applied_record.py",
                             "        if self.gate_decision:\n            self._gate_intent(ctx, step)\n",
                             "        pass\n", "test_g23_n1_intent_before_popen_and_refuse_on_timeout"),
    "G28c_primary_type": ("agents/walk_forward_gate_apply.py",
                          "    return bool(N_DRAWS_TRIGGER in (metrics.get(\"all_triggers\") or [])) or counter_due\n",
                          "    return ((res := (ctx or {}).get('last_c13_result') or {}).get('evaluation') or {}).get("
                          "'trigger_type') == N_DRAWS_TRIGGER or counter_due\n",
                          "test_g27c_g28_entitlement_cadence_and_due_rule"),
    "G25h_no_reader_check": ("agents/walk_forward_gate_apply.py",
                             "                GIO.sha256_file(ws.checkpoint_path) != act[\"checkpoint_sha256\"]:\n",
                             "                False:\n", "test_g25h_reader_refuses_mixed_pair"),
}

MUTANT_ENV = "U3_MUTANT_ROOT"


def _mutant_tree(name, tmp):
    rel, old, new, _gate = MUTANTS[name]
    root = Path(tmp) / "code"
    shutil.copytree(REPO / "agents", root / "agents",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (root / "tests" / "fixtures" / "wf_gate").mkdir(parents=True)
    shutil.copy(Path(__file__), root / "tests" / Path(__file__).name)
    shutil.copytree(REPO / "tests" / "fixtures" / "wf_gate" / "u3",
                    root / "tests" / "fixtures" / "wf_gate" / "u3",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    src = (root / rel).read_text()
    for o, n in (old if isinstance(old, list) else [(old, new)]):
        assert src.count(o) == 1, f"{name}: anchor found {src.count(o)} times in {rel}"
        src = src.replace(o, n)
    (root / rel).write_text(src)
    return root


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutants_killed(name):
    """Each mutant applied to a copy of the code; its gate must fail there."""
    if os.environ.get(MUTANT_ENV):
        pytest.skip("inside a mutant run")
    tmp = tempfile.mkdtemp(prefix="s38u3_mut_", dir=BASE_TMP)
    try:
        root = _mutant_tree(name, tmp)
        gate = MUTANTS[name][3]
        env = dict(os.environ, **{MUTANT_ENV: "1", "PYTHONDONTWRITEBYTECODE": "1",
                                  "PYTHONPATH": str(REPO)})       # root modules from the tree
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                            "-p", "no:xdist", str(root / "tests" / "test_walk_forward_gate_apply.py"),
                            "-k", gate], cwd=str(root), env=env, capture_output=True, text=True,
                           timeout=600)
        assert r.returncode != 0, f"mutant {name} SURVIVED gate {gate}:\n{r.stdout[-1500:]}"
        assert "failed" in r.stdout or "error" in r.stdout.lower(), r.stdout[-800:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
