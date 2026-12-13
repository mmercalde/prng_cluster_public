"""Attack s101x item 7, task s101x-item7-attack2, area STATE / JOURNAL / STOP / ACTIVE / APPLY /
LOCKS / LOOP HOOK (agent X3).

Each test asserts the CORRECT behaviour, so a FAILING test shows a defect.
  test_X3_<n>_*       : a defect (fails on the tree as built)
  test_X3_CONTROL_*   : an attack that held (passes)
Synthetic files only; no draw value. State under U3_TEST_TMP (the gate refuses /tmp).
Helpers and the `env` fixture are reused from tests/test_walk_forward_gate_attack_apply.py
(loaded by path so its own tests are not collected here).
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TREE))
os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, str(TREE / "tests" / "fixtures" / "wf_gate" / "u2"))
from unit_isolation import real, real_units  # noqa: E402,F401 [s99f4 H-1] real units per test
GIO = real("agents.walk_forward_gate_io")
GA = real("agents.walk_forward_gate_apply")

_spec = importlib.util.spec_from_file_location(
    "x3_attack_apply_helpers", TREE / "tests" / "test_walk_forward_gate_attack_apply.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
D = M.D

# fixtures reused by name
env = M.env
_private_halt = M._private_halt


def _gen_settings():
    return dict(GA.GENESIS_SETTINGS)


def _loaded_gate_cfg(e, **over):
    """U2's loader on the committed config, with this test's absolute state root."""
    from agents import walk_forward_gate as G
    raw = json.loads((TREE / "configs" / "walk_forward_gate.json").read_text())
    raw["state_root"] = e.cfg["state_root"]
    raw.update(over)
    p = e.base / "gate_cfg.json"
    p.write_text(json.dumps(raw))
    return G, G.load_gate_config(p)


def _rechain(paths, lines_objs):
    """Rewrite the journal from objects, recomputing seq and prev_sha256 (what any editor can do)."""
    prev = GIO.GENESIS_PREV_SHA256
    out = b""
    for i, o in enumerate(lines_objs):
        o = dict(o, seq=i + 1, prev_sha256=prev)
        b = GIO.canonical_bytes(o)
        out += b + b"\n"
        prev = GIO.sha256_bytes(b)
    Path(paths.journal).write_bytes(out)
    GIO._write_head(paths, len(lines_objs), prev)   # s99f4: the editor rewrites the X3-3 mark too


# =========================================================================== defects ======
def test_X3_1_reconcile_after_crash_inside_rollback_between_staged_and_committed(env, monkeypatch):
    """rollback() writes ROLLBACK_INTENT, ROLLBACK_STAGED, ROLLBACK_COMMITTED in one lock section.
    A crash after ROLLBACK_STAGED (simulated: install_generation dies) leaves the rollback at
    STAGED with no STAGING_CLAIM. Correct: reconcile finishes or aborts it, and the owner can
    roll back to the previous settings."""
    did, chal = M.commit_change(env)
    real = GA.install_generation

    def die(*a, **k):
        raise RuntimeError("simulated kill between ROLLBACK_STAGED and ROLLBACK_COMMITTED")
    monkeypatch.setattr(GA, "install_generation", die)
    with pytest.raises(RuntimeError):
        GA.rollback(env.paths, env.cfg, reason="x3 test")
    monkeypatch.setattr(GA, "install_generation", real)
    assert M.types_(env)[-1] == "ROLLBACK_STAGED"
    errs = []
    try:
        GA.reconcile(env.paths, env.cfg)
    except Exception as e:                                         # noqa: BLE001
        errs.append(f"reconcile: {type(e).__name__}: {e}")
    try:
        GA.rollback(env.paths, env.cfg, reason="x3 retry")
    except Exception as e:                                         # noqa: BLE001
        errs.append(f"rollback retry: {type(e).__name__}: {e}")
    act = None
    try:
        act = GIO.read_active(env.paths)
    except Exception as e:                                         # noqa: BLE001
        errs.append(f"read_active: {e}")
    assert act is not None and act["settings"] == _gen_settings(), (
        f"rollback stuck after crash: {errs}; active settings "
        f"{(act or {}).get('settings')}; journal tail {M.types_(env)[-4:]}")


def test_X3_2_reconcile_open_try_trusts_unverified_gate_result_pass(env):
    """A TRY_DECLARED with no TRY_ENDED (crash or kill during run_try). gate_result.json in the try
    folder is written by hand: verdict PASS, the journal's declaration sha, statistics {verdict:
    PASS} and nothing else (no p values, no origins, no arms_result sha). Correct: reconcile does
    not end the try PASS on a file whose evidence it has not re-checked."""
    G, gcfg = _loaded_gate_cfg(env)
    paths = GIO.gate_paths(gcfg, env.repo)
    td = Path(paths.tries) / "A" / "1"
    td.mkdir(parents=True)
    dsha = GIO.atomic_write_json(td / "declaration.json",
                                 {"schema": "tfm.gate.declaration.v1", "slice": "A",
                                  "try_index": 1, "span": [4402, 9428]})
    with GIO.journal_lock(paths, timeout_s=5):
        GIO.journal_append(paths, {"type": "TRY_DECLARED", "slice": "A", "try_index": 1,
                                   "declaration_sha256": dsha, "span": [4402, 9428],
                                   "try_budget": 10, "alpha": 0.05, "node_alpha": 0.005})
    GIO.atomic_write_json(td / "gate_result.json",
                          {"verdict": "PASS", "declaration_sha256": dsha,
                           "statistics": {"verdict": "PASS"}})
    G.reconcile_open_tries(paths, gcfg)
    ended = [r for r in GIO.journal_read(paths) if r["type"] == "TRY_ENDED"]
    assert ended and ended[-1]["verdict"] != "PASS" and ended[-1]["published"] != "PASS", (
        f"hand-written gate_result.json counted: TRY_ENDED verdict={ended[-1]['verdict']} "
        f"published={ended[-1]['published']} slice_state={ended[-1]['slice_state']}; "
        f"pending passes for U3: {len(GA.pending_passes(GIO.journal_read(paths)))}")


def test_X3_3_journal_tail_truncated_with_older_active_restores_old_generation(env):
    """Generation 1 (d1) then generation 2 (d2), both CONFIRMED. The journal is cut back to its
    bytes after d1 (whole lines: the chain still verifies) and the d1 active.json and pointer are
    put back. Correct: the gate notices that durable history disappeared (d2's kept checkpoint and
    blobs are still there) and the loop does not run silently on generation 1."""
    d1, chal1 = M.commit_change(env, try_index=1, tag=b"cfg-1", cycle="cyc_00002")
    j1 = Path(env.paths.journal).read_bytes()
    a1 = Path(env.paths.active).read_bytes()
    p1 = env.pointer.read_bytes()
    d2, chal2 = M.commit_change(env, try_index=2, tag=b"cfg-2", cycle="cyc_00003")
    assert GIO.read_active(env.paths)["decision_id"] == d2
    Path(env.paths.journal).write_bytes(j1)
    Path(env.paths.active).write_bytes(a1)
    env.pointer.write_bytes(p1)
    M.reload_ck(env)
    try:
        h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    except GIO.GateError:
        return
    assert False, (f"truncated journal accepted: hook ran generation {h['generation']} "
                   f"decision {h['decision_id'] == d1 and 'd1'} params_merge==chal1 "
                   f"{h['params_merge'] == chal1}; d2 ({d2}) gone without a ROLLBACK line")


def test_X3_4_commit_line_settings_not_bound_to_intent_target_or_pass(env):
    """The COMMITTED line's active.settings is edited to other allowlisted settings, the chain is
    recomputed from that line on, and active.json is written to match. Correct: the generation in
    force must equal the INTENT's target_settings_blob (the PASS's challenger); otherwise refuse."""
    did, chal = M.commit_change(env)
    forged = {"step2_apply": "on", "step2_config": {
        "config_sha256": GIO.put_blob(env.paths, b'{"synthetic_step2_config":"forged"}'),
        "pin_sha256": None}}
    recs = GIO.journal_read(env.paths)
    out = []
    new_act = None
    for r in recs:
        r = dict(r)
        if r["type"] == "COMMITTED" and r["decision_id"] == did:
            new_act = dict(r["active"], settings=forged,
                           settings_blob_sha256=GIO.sha256_obj(forged))
            r["active"] = new_act
            r["active_sha256"] = GIO.sha256_obj(new_act)
        out.append(r)
    _rechain(env.paths, out)
    GIO.atomic_write_json(env.paths.active, new_act)
    GIO.journal_read(env.paths)                                    # verifies
    try:
        h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    except GIO.GateError:
        return
    assert h["params_merge"] != forged, (
        f"forged settings in force with no PASS for them: params_merge={h['params_merge']}, "
        f"step 3 params={h['step_params'][3]}")


def test_X3_5_u3_journal_lock_timeout_ignores_config_lock_timeout_s(env, monkeypatch):
    """Amendment A8: every value the code reads is config; the committed config names
    lock_timeout_s (30). U3 reads journal_lock_timeout_s, a key the config loader refuses as
    unknown, so U3 always uses its built-in 10.0 s."""
    G, gcfg = _loaded_gate_cfg(env)
    seen = []
    real = GIO.journal_lock

    def spy(paths, *, timeout_s):
        seen.append(timeout_s)
        return real(paths, timeout_s=timeout_s)
    monkeypatch.setattr(GIO, "journal_lock", spy)
    with GA._jl(GIO.gate_paths(gcfg, env.repo), gcfg):
        pass
    try:
        _loaded_gate_cfg(env, journal_lock_timeout_s=30)
        settable = True
    except G.GateError as e:
        settable = f"refused {getattr(e, 'code', '')}"
    assert seen == [float(gcfg["lock_timeout_s"])], (
        f"U3 journal lock timeout {seen} s; config lock_timeout_s={gcfg['lock_timeout_s']}; "
        f"journal_lock_timeout_s in the config: {settable}")


def test_X3_6_concurrent_write_stop_leaves_an_interval_open_after_clear(env, monkeypatch):
    """write_stop takes no lock (by design). Two writers at once (owner CLI and the loop's
    readback FAILED) both compute epoch 1 and both write SET epoch 1. After the owner's
    clear_stop no STOP interval may stay open (an open interval classes every later Chapter 13
    request STOPPED, forever)."""
    bar = threading.Barrier(2, timeout=10)
    real = GIO.append_jsonl_fsync
    waited = threading.local()

    def gated(path, obj):
        if str(path) == str(env.paths.stop_history) and obj.get("event") == "SET" and \
                not getattr(waited, "done", False):
            waited.done = True
            bar.wait()
        return real(path, obj)
    monkeypatch.setattr(GIO, "append_jsonl_fsync", gated)
    errs = []

    def w(who):
        try:
            GIO.write_stop(env.paths, reason="race", who=who)
        except Exception as e:                                     # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=w, args=(n,)) for n in ("owner_cli", "gate_loop")]
    for t in ts:
        t.start()
    for t in ts:
        t.join(20)
    monkeypatch.setattr(GIO, "append_jsonl_fsync", real)
    assert not errs, errs
    GIO.clear_stop(env.paths, reason="done")
    assert GIO.stop_present(env.paths, agent_halt="") is None
    later = "2999-01-01T00:00:00.000000Z"
    ivs = GIO.stop_intervals(env.paths)
    assert all(iv["clear_utc"] is not None for iv in ivs) and not GIO.stopped_at(env.paths, later), (
        f"after clear_stop: intervals {ivs}; stopped_at({later}) = "
        f"{GIO.stopped_at(env.paths, later)}")


def test_X3_7_hand_stop_with_non_iso_set_utc_misses_its_interval(env):
    """A STOP made by hand (F-2 case) whose set_utc is not ISO-8601 ("now"). _file_set_utc takes
    the field as it is. Correct: a time while the STOP stood is inside the interval (fall back to
    the file mtime when set_utc does not parse)."""
    GIO.ensure_root(env.paths)
    Path(env.paths.stop).write_text(json.dumps({"set_utc": "now", "who": "owner",
                                                "reason": "hand"}))
    during = GIO.utc_now()
    time.sleep(0.01)
    GIO.clear_stop(env.paths, reason="done")
    from agents import walk_forward_gate as G
    u2 = G._stop_intervals(env.paths)
    assert GIO.stopped_at(env.paths, during) and u2, (
        f"request at {during} during a hand STOP: io stopped_at="
        f"{GIO.stopped_at(env.paths, during)}; io intervals {GIO.stop_intervals(env.paths)}; "
        f"U2 intervals {u2}")


def test_X3_8_applied_status_after_rollback_is_not_applied(env):
    """G22: "applied" only at CONFIRMED. A confirmed change that the owner rolled back is no
    longer applied; applied_status must not report it so."""
    did, chal = M.commit_change(env)
    r = GA.rollback(env.paths, env.cfg, reason="x3")
    assert r["state"] == "ROLLBACK_COMMITTED"
    assert GA.applied_status(env.paths, did) != "applied", (
        f"rolled back {did}: applied_status={GA.applied_status(env.paths, did)!r}; active "
        f"settings {GIO.read_active(env.paths)['settings']}")


# =========================================================================== controls =====
def test_X3_CONTROL_duplicate_reordered_foreign_lines_refused(env):
    te, chal = M.plant_pass(env)
    data = Path(env.paths.journal).read_bytes()
    lines = data.split(b"\n")[:-1]
    for bad in (data + lines[-1] + b"\n",                          # replayed last line
                lines[1] + b"\n" + lines[0] + b"\n",               # reordered
                lines[1] + b"\n"):                                  # head cut (seq gap)
        Path(env.paths.journal).write_bytes(bad)
        with pytest.raises(GIO.JournalCorrupt):
            GIO.journal_read(env.paths)
    Path(env.paths.journal).write_bytes(data)
    # a line copied from another state root
    other = GIO.gate_paths(dict(env.cfg, state_root=str(env.base / "other_root")), env.repo)
    with GIO.journal_lock(other, timeout_s=5):
        GIO.journal_append(other, {"type": "INTENT", "decision_id": "d_x"})
        GIO.journal_append(other, {"type": "ABORTED", "decision_id": "d_x"})
    foreign = Path(other.journal).read_bytes().split(b"\n")[1]
    Path(env.paths.journal).write_bytes(data + foreign + b"\n")
    with pytest.raises(GIO.JournalCorrupt):
        GIO.journal_read(env.paths)


def test_X3_CONTROL_older_genuine_active_swap_and_blob_edit_refused(env):
    d1, chal1 = M.commit_change(env, try_index=1, tag=b"cfg-1", cycle="cyc_00002")
    a1 = Path(env.paths.active).read_bytes()
    d2, chal2 = M.commit_change(env, try_index=2, tag=b"cfg-2", cycle="cyc_00003")
    a2 = Path(env.paths.active).read_bytes()
    Path(env.paths.active).write_bytes(a1)
    with pytest.raises(GIO.GateError) as ei:
        GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert ei.value.code == "ACTIVE_MISMATCH"
    assert "ACTIVE_REFUSED" in M.types_(env)
    Path(env.paths.active).write_bytes(a2)
    bp = Path(env.paths.blobs) / chal2["step2_config"]["config_sha256"]
    os.chmod(bp, 0o644)
    bp.write_bytes(b'{"synthetic_step2_config":"edited"}')
    gdir = Path(env.ws.runs_dir) / GA.GEN_DIR / "settings"
    shutil.rmtree(gdir, ignore_errors=True)
    with pytest.raises(GIO.GateError) as ei:
        GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert ei.value.code == "BLOB_MISMATCH"


def test_X3_CONTROL_symlinked_state_root_shares_the_journal_lock(env):
    real_root = env.paths.root
    GIO.ensure_root(env.paths)
    link = env.base / "root_link"
    os.symlink(real_root, link)
    p_link = GIO.gate_paths(dict(env.cfg, state_root=str(link)), env.repo)
    ready = env.base / "ready"
    code = D.hold_lock_script(p_link.journal_lock, 6, ready)
    proc = subprocess.Popen([sys.executable, "-c", code])
    try:
        assert D.wait_file(ready, 20)
        with pytest.raises(GIO.LockBusy):
            with GIO.journal_lock(env.paths, timeout_s=0.3):
                pass
    finally:
        proc.kill()
        proc.wait(10)


def test_X3_CONTROL_second_instance_lock_refused(env):
    GIO.ensure_root(env.paths)
    ready = env.base / "ready_i"
    code = D.hold_lock_script(env.paths.instance_lock, 6, ready)
    proc = subprocess.Popen([sys.executable, "-c", code])
    try:
        assert D.wait_file(ready, 20)
        with pytest.raises(GIO.LockBusy):
            with GIO.instance_lock(env.paths, role="x3"):
                pass
    finally:
        proc.kill()
        proc.wait(10)


def test_X3_CONTROL_concurrent_apply_pass_one_intent(env):
    te, chal = M.plant_pass(env)
    te2, _ = M.plant_pass(env, try_index=2, chal=M.challenger(env, b"cfg-2"))
    res, errs = [], []

    def go(t):
        try:
            res.append(GA.apply_pass(env.paths, env.cfg, t, loop=M.loop_info(env),
                                     calibration=D.calibration_ok))
        except GIO.GateError as e:
            errs.append(e.code)
    ts = [threading.Thread(target=go, args=(x,)) for x in (te, te, te2, te)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    intents = [r for r in GIO.journal_read(env.paths) if r["type"] == "INTENT"]
    assert len(intents) == 1, (intents, errs)
    assert set(errs) <= {"DECISION_OPEN"}


def test_X3_CONTROL_stop_file_removed_by_hand_or_old_clear_replayed(env):
    GIO.write_stop(env.paths, reason="t", who="owner")
    GIO.clear_stop(env.paths, reason="first")
    old_clear = [l for l in Path(env.paths.stop_history).read_bytes().split(b"\n")
                 if b'"CLEAR"' in l][-1]
    GIO.write_stop(env.paths, reason="t2", who="owner")
    with open(env.paths.stop_history, "ab") as f:                  # replay epoch 1's CLEAR
        f.write(old_clear + b"\n")
    assert GIO.stop_present(env.paths, agent_halt="") is not None
    os.unlink(env.paths.stop)                                      # removed by hand
    assert GIO.stop_present(env.paths, agent_halt="") is not None
    Path(env.paths.stop).write_text("{not json")                   # malformed STOP
    assert GIO.stop_present(env.paths, agent_halt="") is not None


def test_X3_CONTROL_pass_not_reapplied_after_rollback(env):
    did, chal = M.commit_change(env)
    GA.rollback(env.paths, env.cfg, reason="x3")
    assert not GA.pending_passes(GIO.journal_read(env.paths))
    M.reload_ck(env)
    h = GA.loop_cycle_hook(env.ws, env.paths, env.cfg, {"n1_on": True, "checkpoint": env.ck})
    assert not h["rebuild"] and h["params_merge"] == _gen_settings()


def test_X3_CONTROL_reconcile_aborts_dead_owner_claim_and_finishes_commit(env, monkeypatch):
    te, chal = M.plant_pass(env)
    it = GA.apply_pass(env.paths, env.cfg, te, loop=M.loop_info(env), calibration=D.calibration_ok)
    monkeypatch.setattr(GA, "me", lambda: {"pid": 2 ** 22 + 7, "pid_start": "1"})
    g = {"decision_id": it["decision_id"], "cycle_id": "cyc_x", "checkpoint": env.ck,
         "workspace": env.ws.root, "children_path": str(env.base / "c.jsonl"),
         "n1_path": str(env.base / "n1.jsonl"), "histories": {"mode": "step1"},
         "cooldown_reset": None}
    GA.loop_after_step(env.ws, env.paths, env.cfg, g, 0, {"rc": 0})
    monkeypatch.undo()
    r = GA.reconcile(env.paths, env.cfg)
    assert it["decision_id"] in r["aborted"] and M.types_(env)[-1] == "ABORTED"
    assert GIO.read_active(env.paths) is None
    # crash between COMMITTED and the switches: finished forward
    te2, chal2 = M.plant_pass(env, try_index=2, chal=M.challenger(env, b"cfg-2"))
    it2 = GA.apply_pass(env.paths, env.cfg, te2, loop=M.loop_info(env),
                        calibration=D.calibration_ok)
    real = GA._finish_commit
    monkeypatch.setattr(GA, "_finish_commit",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("kill")))
    with pytest.raises(RuntimeError):
        M.rebuild(env, it2["decision_id"], cycle="cyc_y",
                  step2_sha=chal2["step2_config"]["config_sha256"])
    monkeypatch.setattr(GA, "_finish_commit", real)
    with pytest.raises(GIO.GateError):                             # ACTIVE_MISSING until redone
        GIO.read_active(env.paths)
    r = GA.reconcile(env.paths, env.cfg)
    assert it2["decision_id"] in r["finished"]
    assert GIO.read_active(env.paths)["settings"] == chal2


def test_X3_CONTROL_defaults_off_and_model_files_match_loop(env):
    from agents import watcher_loop as WL
    raw = json.loads((TREE / "configs" / "walk_forward_gate.json").read_text())
    assert GA.SETTINGS["apply"][0] == "off" and raw["apply"] == "off"
    assert GA.setting({}, "apply") == "off"
    assert GA.SETTINGS["promotion_requires_calibration"][0] is True
    assert raw["promotion_requires_calibration"] is True
    # [s302a] owner 2026-12-11 20:52 and 23:14: cadence 300 (was null)
    assert raw["retrain_cadence_draws"] == 300 and raw["c13_requests"] == "off"
    assert GA.incumbent_genesis(raw) == {"step2_apply": "off", "step2_config": None}
    assert tuple(GA.MODEL_FILES) == tuple(WL.MODEL_FILES)
    with pytest.raises(GIO.GateError):
        GA.setting({"apply": True}, "apply")
    with pytest.raises(GIO.GateError):
        GA.apply_pass(env.paths, {"state_root": env.cfg["state_root"]},
                      {"type": "TRY_ENDED", "verdict": "PASS", "published": "PASS"},
                      loop=M.loop_info(env))
