#!/usr/bin/env python3
"""[ITEM7 Lane 1, U3] The gate hook inside the TFM loop (agents/watcher_loop.py --loop-gate-settings).

Brief: docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md section 3.3 and section 5 (U3 rows
G22, G23, G25, G32 at loop level). Runs real replay cycles through the item-6 lane A harness
(tests/test_watcher_loop_lane_a.py: synthetic workspace, Chapter 13 stub, Step 6 sealing through
the real pool_contract). Steps 3 and 5 are fakes that write files the way the real ones do
(Step 3 into the workspace root; Step 5 into the output_dir it is given).

U2's modules are replaced by the doubles in tests/fixtures/wf_gate/u3/u3_doubles.py
(load_gate_config reads the JSON; calibration_status passes). After the merge the lead's proof
runs this file against the real U2 modules with a U2-valid config (integration, "(i)").

CPU only, synthetic draws only, no network, no GPU. State under /var/tmp.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
BASE_TMP = os.environ.get("U3_TEST_TMP", "/var/tmp")
os.environ.setdefault("WL_SELFTEST_DIR", tempfile.mkdtemp(prefix="s38u3_wl_", dir=BASE_TMP))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


LA = _load("wl_lane_a_harness_u3", "tests/test_watcher_loop_lane_a.py")
D = _load("u3_doubles_loop", "tests/fixtures/wf_gate/u3/u3_doubles.py")

import agents                                              # noqa: E402
from agents import walk_forward_gate_io as GIO            # noqa: E402
from agents import walk_forward_gate_apply as GA          # noqa: E402

ALLOW = ["step2_apply", "step2_config"]


@pytest.fixture(autouse=True)
def _doubles(monkeypatch):
    core, stats = D.fake_gate_core_module(), D.fake_stats_module(True)
    monkeypatch.setitem(sys.modules, "agents.walk_forward_gate", core)
    monkeypatch.setattr(agents, "walk_forward_gate", core, raising=False)
    monkeypatch.setitem(sys.modules, "agents.walk_forward_gate_stats", stats)
    monkeypatch.setattr(agents, "walk_forward_gate_stats", stats, raising=False)
    halt = Path(tempfile.mkdtemp(prefix="s38u3_halt_", dir=BASE_TMP)) / "agent_halt"
    monkeypatch.setattr(GIO, "AGENT_HALT_PATH", str(halt))
    yield
    shutil.rmtree(halt.parent, ignore_errors=True)


class GateWatcher(LA.FakeWatcher):
    """LA.FakeWatcher plus: WATCHER's N1 calls in WATCHER's order (dispatch -> build_rows ->
    loop intent -> arm_launch (a refusal: launch_failed + refuse, no child) -> Popen -> launched),
    a Step 3 that writes survivors_with_scores.json in the workspace root, and a Step 5 that writes
    into params["output_dir"] with the Step 2 identity of the config it was given."""

    def __init__(self, root, modes=None, step6_pin=None, n1_dir=None, n1_timeout=2.0):
        super().__init__(root, modes)
        self.step6_pin = step6_pin
        if n1_dir is not None:
            from agents.watcher_applied_record import AppliedRecorder
            self._n1_record = AppliedRecorder(str(n1_dir), n1_timeout, run_id="wr-u3")

    def run_step(self, step, params, _loop=None):
        n1 = getattr(self, "_n1_record", None)
        if n1 is not None and not n1.in_dispatch:
            return n1.dispatch(type(self).run_step, self, step, params, _loop=_loop)
        self.calls.append((step, dict(params)))
        mode = self.modes.get(step, "ok")
        if step == 6 and self.step6_pin:
            params = dict(params, **self.step6_pin)
        argv = ["python3", f"step{step}.py"]
        for k, v in params.items():
            if isinstance(v, list) and _loop is not None and k in _loop.list_keys:
                argv += [f"--{k.replace('_', '-')}"] + [str(int(x)) for x in v]
            else:
                argv += [f"--{k.replace('_', '-')}", str(v)]
        if n1 is not None:
            n1.build_rows(step, {}, dict(params), dict(params), argv, {}, {})
        key = _loop.intent(step, argv) if _loop is not None else None
        if n1 is not None:
            try:
                n1.arm_launch(step)
            except Exception as ne:          # as agents/watcher_agent.py _run_step_streaming
                if _loop is not None:
                    _loop.launch_failed(key, getattr(ne, "code", type(ne).__name__))
                    _loop.refuse(getattr(ne, "code", "N1_GATE_INTENT_FAILED"), str(ne))
                return {"success": False, "error": str(ne)}
        p = subprocess.Popen(["sleep", "0"], start_new_session=True)
        if _loop is not None:
            _loop.started(key, p.pid)
        if n1 is not None:
            n1.launched(step, p.pid)
        p.wait()
        rc = 0
        if mode == "fail" and step in (3, 5):
            rc = 1
        elif step == 3:
            (self.root / "survivors_with_scores.json").write_text(
                json.dumps([{"seed": 9000 + i} for i in range(11)]))
        elif step == 5:
            self._step5_gate(params)
        elif step == 6:
            rc = self._step6(params, mode)
        if _loop is not None:
            _loop.ended(key, rc)
        return {"success": rc == 0, "return_code": rc} if rc else {"success": True}

    def _step5_gate(self, params):
        sp = Path(params.get("survivors") or (self.root / "survivors_with_scores.json"))
        md = Path(params.get("output_dir") or (self.root / "models" / "reinforcement"))
        md.mkdir(parents=True, exist_ok=True)
        rows = json.loads(sp.read_text())
        dc = {"training_input": {"file": sp.name, "file_sha256": LA.sha256_bytes(sp.read_bytes()),
                                 "rows": len(rows)}}
        if params.get("step2_apply") == "on" and params.get("step2_config"):
            dc["step2"] = {"config_sha256": LA.sha256_bytes(Path(params["step2_config"]).read_bytes())}
        (md / "best_model.meta.json").write_text(json.dumps({"data_context": dc}))
        (md / "best_model.cbm").write_bytes(b"retrained-gate")

    def _records(self, params, abstain=False, sha_override=None):
        """LA.FakeWatcher._records with the seal's model_step2_config_sha256 (from the sidecar the
        model directory holds, as prediction_generator.py:1208-1238 reads it), set BEFORE the record
        hash is computed."""
        P = LA.PC()
        hist = params["lottery_history"]
        rows = P.load_rows(hist)
        dsha = sha_override or P.sha256_file(hist)
        vid = Path(hist).name[:-5]
        side_p = Path(params["models_dir"]) / "best_model.meta.json"
        s2 = (json.loads(side_p.read_text()).get("data_context") or {}).get("step2")
        w2 = {"training_input_binding": {"scored_file_sha256": P.sha256_file(params["survivors_scored"])},
              "sidecar_sha256": P.sha256_file(side_p),
              "model_step2_config_sha256": (s2 or {}).get("config_sha256")}
        recs = []
        for k in params["seal_k"]:
            pool = [(i * 37 + 7) % 1000 for i in range(k)]
            recs.append(P.build_pool_record(
                arm_id=f"step6_k{k}", settings={"selftest": "u3"}, dataset_sha256=dsha,
                history_rows=rows, target_date=params["target_date"],
                target_session=params["target_session"], pool=[] if abstain else pool,
                abstain=abstain, abstain_reason="signal_gate" if abstain else None,
                k_requested=k, dataset_version_id=vid, extra={"w2_input": w2}))
        return recs


class G(dict):
    pass


def setup(name, apply="on", extra_cfg=None):
    f = LA.make_ws(name)
    gs = Path(f["root"]).parent / f"{name}_gate_state"
    cfg = {"state_root": str(gs), "apply": apply, "allowlist": list(ALLOW),
           "lock_timeout_s": 5.0}
    cfg.update(extra_cfg or {})
    cfg_path = Path(f["root"]).parent / f"{name}_gate.json"
    cfg_path.write_text(json.dumps(cfg))
    paths = GIO.gate_paths(cfg, REPO)
    GIO.ensure_root(paths)
    W = LA.WL()
    ws = W.load_workspace(str(f["root"]))
    return G(f=f, cfg=cfg, cfg_path=str(cfg_path), paths=paths, ws=ws, n1=Path(f["root"]).parent /
             f"{name}_n1")


def run(g, watcher=None, gate=True, **kw):
    w = watcher or GateWatcher(g["f"]["root"], n1_dir=g["n1"])
    if gate:
        kw.update(gate_settings=str(g["paths"].root), gate_config=g["cfg_path"])
    return LA.run_loop(g["f"], w, **kw)


def ctx_of(cdir):
    return json.loads((Path(cdir) / "context.json").read_text())


def jtypes(g):
    return [r["type"] for r in GIO.journal_read(g["paths"])]


def plant(g, chal=None, try_index=1, incumbent=None):
    if chal is None:
        c = GIO.put_blob(g["paths"], b'{"synthetic_step2_config":1}')
        chal = {"step2_apply": "on", "step2_config": {"config_sha256": c, "pin_sha256": None}}
    te = D.plant_try(GIO, g["paths"], try_index=try_index,
                     incumbent_sha=incumbent or GIO.sha256_obj(GA.GENESIS_SETTINGS),
                     challenger=chal, allowlist=ALLOW, workspace=g["ws"].root,
                     loop_identity=GA.loop_identity(g["ws"]))
    return te, chal


def first_cycle(g):
    rc, w = run(g)
    assert rc == 0, rc
    assert LA.cycle_state(g["f"])["state"] == "COMPLETE"
    return w


def applied_cycle(name):
    g = setup(name)
    first_cycle(g)
    te, chal = plant(g)
    LA.publish_next(g["f"])
    rc, w = run(g)
    return g, chal, rc, w


# ============================================================================ gates =======
def test_g22_control_without_option_byte_identical_context(tmp_path):
    """Control: no --loop-gate-settings -> no gate block in the context, no gate import needed."""
    g = setup("u3_ctrl")
    rc, w = run(g, gate=False)
    assert rc == 0
    ctx = ctx_of(LA.last_cycle(g["f"]))
    assert "gate" not in ctx and not list(g["paths"].root.glob("journal.jsonl"))


def test_g22_generation0_cycle(tmp_path):
    g = setup("u3_gen0")
    first_cycle(g)
    ctx = ctx_of(LA.last_cycle(g["f"]))
    assert ctx["gate"]["generation"] == 0 and ctx["gate"]["rebuild"] is False
    assert ctx["gate"]["params_merge"] == {} and ctx["gate"]["state_root"] == str(g["paths"].root)


def test_g32_pass_to_confirmed_in_loop():
    """G32 main path: PASS -> INTENT -> Steps 3 -> 5 into staging -> COMMITTED -> this cycle's
    Step 6 seal names the new sidecar, scored file and the tested config -> CONFIRMED. G22: the keys
    reach Steps 3 and 5, N1 names source gate with source_ref; status applied only at CONFIRMED."""
    g, chal, rc, w = applied_cycle("u3_g32")
    assert rc == 0, rc
    cy = LA.cycle_state(g["f"])
    assert cy["state"] == "COMPLETE", cy
    cdir = LA.last_cycle(g["f"])
    dec = json.loads((cdir / "decision.json").read_text())
    assert dec["steps"] == [3, 5, 6] and dec["origin"] == "gate_rebuild"
    assert dec["needs_approval"] is False
    t = jtypes(g)
    assert t[-6:] == ["INTENT", "STAGING_CLAIM", "STAGED", "COMMITTED", "COOLDOWN_RESET",
                      "CONFIRMED"], t
    did = GIO.journal_read(g["paths"])[-1]["decision_id"]
    assert GA.applied_status(g["paths"], did) == "applied"
    act = GIO.read_active(g["paths"])
    assert act["generation"] == 1 and act["settings"] == chal
    assert GIO.sha256_file(g["ws"].checkpoint_path) == act["checkpoint_sha256"]
    calls = {s: p for s, p in w.calls}
    assert calls[3]["step2_apply"] == "on" and GIO.sha256_file(calls[3]["config"]) == \
        chal["step2_config"]["config_sha256"]
    assert calls[5]["step2_config"] == calls[3]["config"]
    assert calls[5]["survivors"].startswith(str(g["paths"].staging))
    assert calls[5]["output_dir"].startswith(str(g["paths"].staging))
    assert GA.GEN_DIR in calls[6]["survivors_scored"] and "config" not in calls[6]
    rows, _ = __import__("agents.watcher_applied_record", fromlist=["x"]).read_records(
        g["n1"] / "watcher_applied_params.jsonl")
    for step in (3, 5, 6):
        it = [r for r in rows if r["step"] == step and r["disposition"] == "launch_intent"]
        assert it and any(r.get("source_ref") == f"gate:{did}" for r in it), step
    g3 = [r for r in rows if r["step"] == 3 and r["key"] == "step2_apply"
          and r["disposition"] != "launch_intent"]
    assert g3 and g3[0]["source"] == "gate" and g3[0]["source_ref"] == f"gate:{did}"
    rt = json.loads((cdir / "gate_runtime.json").read_text())
    assert rt["state"] == "COMMITTED" and len(rt["dispatched_argv_sha256"]) == 2
    # the next cycle is routine on the new generation: [6], params unchanged by the gate
    LA.publish_next(g["f"])
    rc, w2 = run(g)
    assert rc == 0 and LA.cycle_state(g["f"])["state"] == "COMPLETE"
    c3 = ctx_of(LA.last_cycle(g["f"]))
    assert c3["gate"]["decision_id"] == did and c3["gate"]["rebuild"] is False
    assert [s for s, _ in w2.calls] == [6] and jtypes(g).count("COMMITTED") == 1


def test_g32a_decisive_old_checkpoint_in_use():
    """G32 (a), decisive: settings, cycle params and N1 as expected, but Step 6 seals with the old
    checkpoint -> FAILED, the seal is not counted (cycle STOPPED), STOP set."""
    g = setup("u3_g32a")
    first_cycle(g)
    old = {s: p for s, p in GateWatcher(g["f"]["root"]).calls}  # noqa: F841
    ck0 = json.loads(Path(g["ws"].checkpoint_path).read_text())
    pin6 = {"survivors_scored": ck0["scored"]["path"],
            "models_dir": os.path.dirname(ck0["sidecar"]["path"])}
    plant(g)
    LA.publish_next(g["f"])
    rc, w = run(g, watcher=GateWatcher(g["f"]["root"], step6_pin=pin6, n1_dir=g["n1"]))
    assert rc == 1
    cy = LA.cycle_state(g["f"])
    assert cy["state"] == "STOPPED"
    assert jtypes(g)[-1] == "FAILED" and GIO.journal_read(g["paths"])[-1]["stage"] == "readback"
    assert GIO.stop_present(g["paths"])["source"] == "gate_stop"
    assert "CONFIRMED" not in jtypes(g)


def test_g32b_rebuild_failure_keeps_live_and_predicts():
    """G32 (b): Step 5 fails -> FAILED before commit, active.json not written, the loop pointer is
    the old one, and the cycle still seals Step 6 on the live checkpoint (q6)."""
    g = setup("u3_g32b")
    first_cycle(g)
    ptr = Path(g["ws"].checkpoint_path).read_bytes()
    plant(g)
    LA.publish_next(g["f"])
    rc, w = run(g, watcher=GateWatcher(g["f"]["root"], modes={5: "fail"}, n1_dir=g["n1"]))
    assert rc == 0 and LA.cycle_state(g["f"])["state"] == "COMPLETE"
    assert jtypes(g)[-1] == "FAILED" and "COMMITTED" not in jtypes(g)
    assert GIO.read_active(g["paths"]) is None and Path(g["ws"].checkpoint_path).read_bytes() == ptr
    assert [s for s, _ in w.calls] == [3, 5, 6]
    six = [p for s, p in w.calls if s == 6][0]
    assert "config" not in six and GA.GEN_DIR not in six["survivors_scored"]
    # N1: the Step 6 launch after the abort names no gate decision (generation 0 in force)
    from agents.watcher_applied_record import read_records
    rows, _ = read_records(g["n1"] / "watcher_applied_params.jsonl")
    assert not [r for r in rows if r["step"] == 6 and r.get("source_ref")]


def test_g25_stop_blocks_apply_loop_keeps_predicting():
    g = setup("u3_stop")
    first_cycle(g)
    plant(g)
    GIO.write_stop(g["paths"], reason="owner", who="owner")
    LA.publish_next(g["f"])
    rc, w = run(g)
    assert rc == 0 and LA.cycle_state(g["f"])["state"] == "COMPLETE"
    ctx = ctx_of(LA.last_cycle(g["f"]))
    assert "apply_refused:STOP_PRESENT" in ctx["gate"]["notes"] and "INTENT" not in jtypes(g)
    assert [s for s, _ in w.calls] == [6]


def test_g22_n1_off_refused_when_settings_in_force():
    g, chal, rc, w = applied_cycle("u3_n1off")
    assert rc == 0
    n = len(LA.cycles(g["f"]))
    LA.publish_next(g["f"])
    rc, _ = run(g, watcher=GateWatcher(g["f"]["root"]))           # no N1 recorder
    assert rc == "N1_OFF" and len(LA.cycles(g["f"])) == n           # refused before a cycle dir


def test_g24_rollback_confirmed_on_next_seal():
    g, chal, rc, w = applied_cycle("u3_rb")
    ck_gen0 = [r for r in GIO.journal_read(g["paths"]) if r["type"] == "INTENT"][-1][
        "prev_checkpoint_id"]
    man0 = GA.verify_kept(g["paths"], ck_gen0)
    r = GA.rollback(g["paths"], g["cfg"], reason="owner test")
    assert r["state"] == "ROLLBACK_COMMITTED"
    LA.publish_next(g["f"])
    rc, w = run(g)
    assert rc == 0 and LA.cycle_state(g["f"])["state"] == "COMPLETE"
    assert jtypes(g)[-1] == "ROLLBACK_CONFIRMED"
    rec = json.loads((LA.last_cycle(g["f"]) / "gate_readback.json").read_text())
    assert rec["state"] == "CONFIRMED"
    last = GIO.journal_read(g["paths"])[-1]
    assert last["sidecar_sha256"] == man0["files"]["sidecar"]["sha256"]
    assert last["model_step2_config_sha256"] is None
    assert [s for s, _ in w.calls] == [6]


def test_g23_n1_lock_timeout_refuses_gate_launch():
    """G23 (b) in the loop: the N1 lock is held elsewhere; the gate-applied Step 6 launch is
    refused before any child (no 'started' for step 6), the cycle stops N1_LOCK_TIMEOUT."""
    g, chal, rc, w = applied_cycle("u3_n1to")
    assert rc == 0
    LA.publish_next(g["f"])
    lock = Path(str(g["n1"] / "watcher_applied_params.jsonl") + ".lock")
    ready = g["n1"].parent / "u3_n1to_ready"
    p = subprocess.Popen([sys.executable, "-c", D.hold_lock_script(lock, 60, ready)],
                         start_new_session=True)
    try:
        assert D.wait_file(ready)
        rc, w = run(g, watcher=GateWatcher(g["f"]["root"], n1_dir=g["n1"], n1_timeout=0.3))
    finally:
        p.kill()
        p.wait()
    assert rc == 1
    cy = LA.cycle_state(g["f"])
    assert cy["state"] == "STOPPED" and cy.get("reason") == "N1_LOCK_TIMEOUT", cy
    ev = [json.loads(x) for x in (LA.last_cycle(g["f"]) / "children.jsonl").read_text().splitlines()]
    k6 = [e["key"] for e in ev if e.get("event") == "intent" and e.get("step") == 6]
    assert len(k6) == 1
    assert [e["event"] for e in ev if e.get("key") == k6[0]] == ["intent", "launch_failed"]


def test_gate_refusals_before_any_cycle(monkeypatch):
    g = setup("u3_refuse")
    rc, _ = run(g, watcher=None, gate=False, gate_settings=str(g["paths"].root) + "_other",
                gate_config=g["cfg_path"])
    assert rc == "GATE_STATE_ROOT_MISMATCH" and LA.cycles(g["f"]) == []
    monkeypatch.setitem(sys.modules, "agents.walk_forward_gate", None)
    monkeypatch.delattr(agents, "walk_forward_gate", raising=False)
    rc, _ = run(g)
    assert rc == "GATE_MODULE_MISSING" and LA.cycles(g["f"]) == []


# ============================================================================ mutants ======
MUTANTS = {
    "G22_key_dropped": ("agents/watcher_loop.py", "                sp.update(overlay)\n",
                        "                pass\n", "test_g32_pass_to_confirmed_in_loop"),
    "G32_no_rebuild_route": ("agents/watcher_loop.py",
                             "    elif gate is not None and gate.get(\"rebuild\") is True:",
                             "    elif False:", "test_g32_pass_to_confirmed_in_loop"),
    "G32a_no_gate_readback": ("agents/watcher_loop.py",
                              "            why = self._gate_readback(cdir, ctx, sc, why)          # [ITEM7 U3]\n",
                              "            pass\n", "test_g32a_decisive_old_checkpoint_in_use"),
    "G23_refusal_dropped": ("agents/watcher_loop.py",
                            "        self.refusal = LoopRefusal(code, detail)\n", "        pass\n",
                            "test_g23_n1_lock_timeout_refuses_gate_launch"),
    "G22_control_gate_block_always": ("agents/watcher_loop.py",
                                      "        if gate_out is not None:\n            ctx[\"gate\"]",
                                      "        if True:\n            ctx[\"gate\"]",
                                      "test_g22_control_without_option_byte_identical_context"),
    "G32b_live_predict_lost": ("agents/watcher_loop.py",
                               "                        self._gate_abort(rt, step, rc)\n                        continue\n",
                               "                        self._gate_abort(rt, step, rc)\n                        return False, step, rc\n",
                               "test_g32b_rebuild_failure_keeps_live_and_predicts"),
}
MUTANT_ENV = "U3_LOOP_MUTANT"


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutants_killed(name):
    if os.environ.get(MUTANT_ENV):
        pytest.skip("inside a mutant run")
    rel, old, new, gate = MUTANTS[name]
    tmp = Path(tempfile.mkdtemp(prefix="s38u3_lmut_", dir=BASE_TMP))
    try:
        root = tmp / "code"
        shutil.copytree(REPO / "agents", root / "agents",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (root / "tests" / "fixtures" / "wf_gate").mkdir(parents=True)
        for f in ("test_walk_forward_gate_loop_hook.py", "test_watcher_loop_lane_a.py"):
            shutil.copy(REPO / "tests" / f, root / "tests" / f)
        shutil.copytree(REPO / "tests" / "fixtures" / "wf_gate" / "u3",
                        root / "tests" / "fixtures" / "wf_gate" / "u3")
        shutil.copytree(REPO / "agent_manifests", root / "agent_manifests")
        src = (root / rel).read_text()
        assert src.count(old) == 1, f"{name}: anchor found {src.count(old)} times"
        (root / rel).write_text(src.replace(old, new))
        env = dict(os.environ, **{MUTANT_ENV: "1", "PYTHONDONTWRITEBYTECODE": "1",
                                  "PYTHONPATH": str(REPO), "WL_CODE_ROOT": str(root),
                                  "WL_SELFTEST_DIR": str(tmp / "wl")})
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                            str(root / "tests" / "test_walk_forward_gate_loop_hook.py"), "-k", gate],
                           cwd=str(root), env=env, capture_output=True, text=True, timeout=900)
        assert r.returncode != 0, f"mutant {name} SURVIVED {gate}:\n{r.stdout[-1500:]}"
        assert "failed" in r.stdout, r.stdout[-800:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_s99f_p7_cycle_on_failed_generation_is_not_counted():
    """P-7 (loop side): after a FAILED readback the loop stops at that cycle (LATEST_CYCLE_STOPPED,
    the operator decides). A later cycle that runs on the same generation (the hook's "uncounted")
    ends with a non-counting reason even when its seal is clean; another reason is kept."""
    from types import SimpleNamespace
    from agents import watcher_loop as WL
    rb = WL.LoopRunner._gate_readback
    ctx = {"gate": {"uncounted": "readback_failed:d_x"}, "cycle_id": "c"}
    assert rb(SimpleNamespace(), "/nonexistent", ctx, {"class": WL.SEALED}, None) == \
        "gate_generation_readback_failed"
    assert rb(SimpleNamespace(), "/nonexistent", ctx, {"class": WL.SEALED}, "step_failed") == \
        "step_failed"
    fake = SimpleNamespace(gate={"paths": SimpleNamespace(root="/r"), "config_path": "/c"})
    assert WL.LoopRunner._gate_ctx(fake, {"uncounted": "readback_failed:d_x"})["uncounted"] == \
        "readback_failed:d_x"
