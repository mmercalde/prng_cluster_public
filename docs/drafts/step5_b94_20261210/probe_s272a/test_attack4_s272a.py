"""[s272a attack] cases the s253a sweep does not hold. Stub children, CPU only, nothing trained, no hit rate.
B94_MPO=<path> runs them on another copy. MATRIX cases print what they find; nothing here is a gate for main."""
import hashlib, json, os, subprocess, sys, itertools
from pathlib import Path
import pytest
REPO = Path(os.environ["S272_REPO"]); sys.path[:0] = [str(REPO), str(REPO/"tests")]
import test_b94_pair_restore as T
import training_health_check as THC
MPO, RIN, SC, OWN = T.MPO, T.RIN, T.SIDECAR, T.OWN_FILE
FAMS = list(OWN); CANON = RIN/SC
VAR = "S88_COMPARE_CHILD_SIDECAR"
ARGS = {"survivors": "s", "lottery_data": "l", "trials": 1}
sha = lambda b: hashlib.sha256(b).hexdigest()

def side(m, body, r2, run, ident):
    d = {"model_type": m, "checkpoint_path": f"models/reinforcement/{OWN[m]}", "training_metrics": {"r2": r2}, "run": run}
    if ident: d["step5_identity"] = {"checkpoint_sha256": sha(body)}
    return json.dumps(d).encode()

def target(kw):
    return Path((kw.get("env") or {}).get(VAR) or CANON)

def children(mp, run, winner, ident=True, rcs=None, at=None):
    def fake(cmd, **kw):
        m = cmd[cmd.index("--model-type")+1]; body = f"{run}:{m}".encode()
        if at: at("start", m, kw)
        (RIN/OWN[m]).write_bytes(body)
        target(kw).write_bytes(side(m, body, .9 if m == winner else .1, run, ident))
        if at: at("exit", m, kw)
        return subprocess.CompletedProcess(cmd, (rcs or {}).get(m, 0))
    mp.setattr(subprocess, "run", fake)

def state():
    """(family, run) the sidecar names, the bytes of its model file, and whether Step 6's hash check would refuse it"""
    if not CANON.exists(): return None
    s = json.loads(CANON.read_bytes()); f = RIN/OWN[s["model_type"]]
    b = f.read_bytes() if f.exists() else b"MISSING"
    want = (s.get("step5_identity") or {}).get("checkpoint_sha256")
    return s["model_type"], s["run"], b.decode(), ("REFUSES" if want and want != sha(b) else "LOADS")

def clock(mp, t): mp.setattr(MPO, "_s88_now_utc", lambda: t)

@pytest.mark.parametrize("ident", [True, False])
@pytest.mark.parametrize("when", ["before_child", "before_archive", "after_publish"])
def test_late_child_of_a_dead_run(tmp_path, monkeypatch, when, ident):
    """Run A's parent is killed; A's xgboost child lives on and finishes inside run B, whose winner is xgboost."""
    monkeypatch.chdir(tmp_path); RIN.mkdir(parents=True)
    clock(monkeypatch, "20260101_000000"); env = {}
    def late():
        b = b"A:xgboost"; (RIN/OWN["xgboost"]).write_bytes(b)
        target({"env": env}).write_bytes(side("xgboost", b, .5, "A", ident))
    def stop(ev, m, kw):
        if ev == "start" and m == "xgboost": env.update(kw["env"]); raise KeyboardInterrupt
    children(monkeypatch, "A", "xgboost", ident, at=stop)
    with pytest.raises(KeyboardInterrupt): MPO._s88_run_compare_models(dict(ARGS))
    clock(monkeypatch, "20260101_000100")
    def at(ev, m, kw):
        if m == "xgboost" and ((ev == "start" and when == "before_child") or (ev == "exit" and when == "before_archive")): late()
    children(monkeypatch, "B", "xgboost", ident, at=at)
    try: rc = MPO._s88_run_compare_models(dict(ARGS))
    except Exception as e: rc = type(e).__name__
    if when == "after_publish": late()
    st = state(); print("\nLATE", when, "identity" if ident else "no identity", "exit", rc, st)
    assert st is None or st[2] == f"{st[1]}:{st[0]}" or st[3] == "REFUSES", st

def kill_at(mp, n):
    """interrupt the runner at its n-th call of copy2/replace/remove/_b94_write_summary"""
    c = {"n": 0}
    def w(real):
        def f(*a, **k):
            c["n"] += 1
            if c["n"] == n: raise KeyboardInterrupt
            return real(*a, **k)
        return f
    mp.setattr(MPO.shutil, "copy2", w(MPO.shutil.copy2)); mp.setattr(os, "replace", w(os.replace))
    mp.setattr(os, "remove", w(os.remove)); mp.setattr(MPO, "_b94_write_summary", w(MPO._b94_write_summary))
    return c

@pytest.mark.parametrize("second", ["clean", "all_fail", "winner_fails", "apply_on_fails"])
def test_restart_after_a_stop_anywhere(tmp_path, second):
    """Run 1 is stopped at each of its file moves, run 2 then runs to its end; and run 2 in the same second."""
    bad, seen, n = [], {}, 0
    for same_second in (False, True):
        n = 0
        while True:
            n += 1
            d = tmp_path/f"{same_second}_{n}"; d.mkdir(); mp = pytest.MonkeyPatch()
            try:
                mp.chdir(d); RIN.mkdir(parents=True)
                b0 = b"0:lightgbm"; (RIN/OWN["lightgbm"]).write_bytes(b0); CANON.write_bytes(side("lightgbm", b0, .5, "0", True))
                clock(mp, "20260101_000000"); children(mp, "1", "catboost", rcs={"xgboost": 1})
                with mp.context() as k:
                    kill_at(k, n)
                    try: r1 = MPO._s88_run_compare_models(dict(ARGS))
                    except KeyboardInterrupt: r1 = "stopped"
                clock(mp, "20260101_000000" if same_second else "20260101_000100")
                rcs = {"clean": {}, "all_fail": {m: 1 for m in FAMS}, "winner_fails": {"xgboost": 1}, "apply_on_fails": {"catboost": 1}}[second]
                children(mp, "2", "xgboost", rcs=rcs)
                a = dict(ARGS, **({"step2_apply": "on", "step2_config": "c"} if second == "apply_on_fails" else {}))
                before = state()
                try: r2 = MPO._s88_run_compare_models(a)
                except Exception as e: r2 = f"raises {e}"[:60]
                st = state(); seen[(same_second, str(r2), str(st))] = seen.get((same_second, str(r2), str(st)), 0) + 1
                if st and st[2] != f"{st[1]}:{st[0]}": bad.append((n, r2, st))
                if st and r2 == 0 and second in ("clean", "winner_fails") and st[1] != "2": bad.append((n, r2, "old run", st))
            finally: mp.undo()
            if r1 != "stopped": break
    print("\nRESTART", second, "stops", n-1); [print("  ", k, v) for k, v in seen.items()]
    assert not bad, bad[:5]

@pytest.mark.parametrize("kind", ["partial", "no_sidecar", "no_model"])
def test_only_success_is_a_bad_child_with_exit_0(tmp_path, monkeypatch, kind):
    monkeypatch.chdir(tmp_path); RIN.mkdir(parents=True)
    b0 = b"0:xgboost"; (RIN/OWN["xgboost"]).write_bytes(b0); CANON.write_bytes(side("xgboost", b0, .5, "0", True))
    def fake(cmd, **kw):
        m = cmd[cmd.index("--model-type")+1]; body = f"1:{m}".encode(); s = side(m, body, .5, "1", True)
        if not (m == "xgboost" and kind == "no_model"): (RIN/OWN[m]).write_bytes(body)
        if not (m == "xgboost" and kind == "no_sidecar"): target(kw).write_bytes(s[:20] if m == "xgboost" and kind == "partial" else s)
        return subprocess.CompletedProcess(cmd, 0 if m == "xgboost" else 1)
    monkeypatch.setattr(subprocess, "run", fake); rc = MPO._s88_run_compare_models(dict(ARGS))
    try: st = state()
    except ValueError: st = "CUT-OFF SIDECAR"
    print("\nBADCHILD", kind, "exit", rc, st)

def test_regrade_gives_a_stopped_runs_report_to_the_run_before(tmp_path):
    """Run X (10:00) finished, catboost won. Run Y (11:00) stopped. A neural_net check archived at 11:30."""
    rec = lambda rid, w, **k: {"schema_version": "1.0.0", "run_id": rid, "models": {m: {"returncode": 0} for m in FAMS},
                               "winner_best_effort": {"model_type": w, "score": .5}, **k}
    d = tmp_path/"in"; d.mkdir()
    (d/"x.json").write_text(json.dumps(rec("S88_20260101_100000", "catboost")))
    def go(y):
        (d/"y.json").write_text(json.dumps(y)) if y else None
        arch = {"archived_at": "2026-01-01T11:30:00+00:00", "watcher_severity": "ok", "diagnostics": {"schema_version": "1", "training_summary": {}, "model_type": "neural_net", "diagnosis": {"severity": "ok"}}}
        (d/"a.json").write_text(json.dumps(arch))
        print("\n   kinds", [THC._classify_json(json.loads(p.read_text()))[0] for p in sorted(d.glob("*.json"))])
        pol = json.load(open(REPO/"watcher_policies.json")).get("training_diagnostics", {}); pol.setdefault("metric_bounds", THC.DEFAULT_METRIC_BOUNDS)
        o = THC.regrade([str(d)], pol)
        return [(r.get("compare_run_by_time"), r.get("winner_by_time"), r.get("graded_model_is_winner")) for r in o["rows"] if "legacy" in r], o["compare_summaries_found"]
    print("\nREGRADE stopped Y:", go(rec("S88_20260101_110000", "neural_net", incomplete="stopped in: x")))
    print("REGRADE finished Y:", go(rec("S88_20260101_110000", "neural_net")))

@pytest.mark.parametrize("a_rc", [0, 1])
def test_two_runs_overlap(tmp_path, monkeypatch, a_rc):
    """Run A is alive (WATCHER died, Step 5 did not); run B starts and ends while A's xgboost child is running."""
    monkeypatch.chdir(tmp_path); RIN.mkdir(parents=True); out = {}
    def a_child(cmd, **kw):
        m = cmd[cmd.index("--model-type")+1]; body = f"A:{m}".encode()
        if m == "xgboost" and "B" not in out:
            out["B"] = None; clock(monkeypatch, "20260101_000100"); children(monkeypatch, "B", "lightgbm")
            out["B"] = MPO._s88_run_compare_models(dict(ARGS)); out["after_B"] = state()
            monkeypatch.setattr(subprocess, "run", a_child)
        (RIN/OWN[m]).write_bytes(body); target(kw).write_bytes(side(m, body, .9 if m == "neural_net" else .1, "A", True))
        return subprocess.CompletedProcess(cmd, a_rc if m == "xgboost" else 0)
    clock(monkeypatch, "20260101_000000"); monkeypatch.setattr(subprocess, "run", a_child)
    try: out["A"] = MPO._s88_run_compare_models(dict(ARGS))
    except Exception as e: out["A"] = f"raises {e}"
    print("\nOVERLAP A child rc", a_rc, "| B exit", out["B"], out["after_B"], "| A:", str(out["A"])[:110], "| at the end", state(), "| B's sidecar kept:", [str(p) for p in Path(".").rglob("*.json") if p.name.startswith("unexpected")])
    st = state(); assert st is None or st[2] == f"{st[1]}:{st[0]}" or st[3] == "REFUSES"
