"""s197a fourth attack on B109 (round 3, s193a). Each test states the REQUIRED behaviour; red = BREAK,
except names starting test_fact_, which pin what happens today. No real /tmp/agent_halt is touched.
Run from the repo root: python3 -m pytest -q -p no:cacheprovider <this file>
ATTACK4_B94=<path to the B94 package's meta_prediction_optimizer_anti_overfit.py> adds its runner."""
import importlib.util
import json
import multiprocessing as mpx
import os
import random
import resource
import signal
import subprocess
import sys
import time
import traceback
import types
import uuid
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import test_watcher_b109_loopback as T
from test_watcher_b109_loopback import Rig, on, WA, PARAMS, EXIT, MODEL, SIDECAR, write_model, rc0, passes
from utils import step1_search_ledger as L

CTX = mpx.get_context("fork")
LOG = "watcher_decisions.jsonl"
A = WA.WatcherAgent
SLEEP = time.sleep
FOLDER = MODEL.parent


@pytest.fixture(autouse=True)
def restore():
    keep = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGXFSZ)}
    lim = resource.getrlimit(resource.RLIMIT_FSIZE)
    yield
    resource.setrlimit(resource.RLIMIT_FSIZE, lim)
    [signal.signal(s, h) for s, h in keep.items()]


def rig(tmp, mp, own, **kw):
    kw.setdefault("policy", on())
    r = Rig(WA, tmp, mp, own=own, pins=None, **kw)
    r.agent.config.daemon_state_file = str(tmp / "ds.json")
    return r


def current(r):
    sids = r.chain()
    return sids[0] if sids else r.first.search_id


def complete(r, sid=None):
    s = r.ledger.get_search(sid or current(r))
    r.ledger._append_event(s.search_id, L.selector_key(s.prng_base, s.required_modes), "completed", "t",
                           deterministic=True)


def actions(r):
    p = Path(LOG)
    out = []
    for x in p.read_text().splitlines() if p.exists() else []:
        try:
            out.append(json.loads(x)["action"])
        except Exception:
            out.append("TORN")
    return out


def sync(r, own):
    """The parent's view after a forked run: generation and seeds from the files."""
    r.own = list(own)
    cur = Path(".s172_accumulator/current")
    if cur.exists():
        r.gen = json.loads((cur / "provenance.json").read_text())["generation_id"]
        r.n = len(list(Path(".s172_accumulator/generations").iterdir()))
        with np.load(cur / "bidirectional_survivors_binary.npz") as z:
            r.seeds = z["seeds"]


def forked(fn, sig=None):
    def go():
        try:
            fn()
        except BaseException:
            Path("CRASH").write_text(traceback.format_exc())
        finally:
            os._exit(7)
    p = CTX.Process(target=go)
    p.start(); p.join(120)
    assert p.exitcode == (-sig if sig else 7), p.exitcode


def next_start(r, capsys=None, end=5):
    """What a start did: children, new searches, halt, texts. `silent` = none of them."""
    n, c, t = len(r.argv), len(r.chain()), len(r.texts)
    had_halt = r.halted
    r.restart().run(end=end)
    f = dict(children=r.steps[n:], new=len(r.chain()) - c, halted=r.halted, texts=len(r.texts) - t,
             halt_before=had_halt)
    f["silent"] = not (f["children"] or f["new"] or f["halted"] or f["texts"])
    return f


# =========================================================== Fix 1: what counts as a pass
def spent(tmp, mp, effect, before=True, own=(0, 0, 60, 0, 0, 0)):
    """N = 2 spent, then a Step 5 that exits 0 having done `effect`. True = the count was reset."""
    r = rig(tmp, mp, list(own))
    if before:
        write_model("an earlier pass")
    rc0(r, effect)
    r.run(end=5)
    assert r.steps == [1, 1, 1, 2, 3, 4, 5] and not r.halted, r.steps
    return r, bool(passes(r))


ELSEWHERE = {"outside_absolute": "/elsewhere/best_model.cbm", "parent_dir": "models/best_model.cbm",
             "compare_dir": "models/reinforcement/compare_models/run1/catboost/best_model.cbm"}


@pytest.mark.parametrize("name", ELSEWHERE)
def test_sidecar_names_a_file_outside_the_folder(name, tmp_path, monkeypatch):
    """The named file is not the one in the folder; a failed family changed the file of the same name."""
    _, reset = spent(tmp_path, monkeypatch, lambda: write_model("left by a failed family", ELSEWHERE[name]))
    assert not reset


NOT_A_PASS = {
    "names_missing_file": lambda: write_model("x", "models/reinforcement/best_model.gone"),
    "names_the_sidecar_itself": lambda: write_model("x", str(SIDECAR)),
    "dangling_symlink": lambda: (write_model("x"), MODEL.unlink(), MODEL.symlink_to("nowhere.cbm")),
    "symlink_to_the_same_bytes": lambda: ((FOLDER / "keep.cbm").write_bytes(MODEL.read_bytes()), write_model("x"),
                                          MODEL.unlink(), MODEL.symlink_to("keep.cbm")),
    "sidecar_is_a_list": lambda: (MODEL.write_text("new"), SIDECAR.write_text(json.dumps(["x" * 90]))),
    "empty_name": lambda: write_model("x", ""),
    "names_the_folder": lambda: write_model("x", "models/reinforcement"),
    "unchanged_other_type": lambda: write_model("x", "models/reinforcement/best_model.pth"),
}


@pytest.mark.parametrize("name", NOT_A_PASS)
def test_not_a_pass(name, tmp_path, monkeypatch):
    FX = tmp_path / FOLDER
    FX.mkdir(parents=True)
    (FX / "best_model.pth").write_text("an earlier neural_net")
    r, reset = spent(tmp_path, monkeypatch, NOT_A_PASS[name])
    assert not reset
    f = next_start(r)
    assert f["halted"] and not f["new"], f


@pytest.mark.parametrize("ext", ["cbm", "pth", "txt", "json"])
def test_real_pass_when_the_model_type_changes(ext, tmp_path, monkeypatch):
    """The winner's file type differs from the last run's: a real pass, with both hashes."""
    def effect():
        f = FOLDER / f"best_model.{ext}"
        write_model("winner", str(f))
        MODEL.write_text("model of an earlier pass") if ext != "cbm" else None
        f.write_text("winner " + ext)
    r, reset = spent(tmp_path, monkeypatch, effect)
    assert reset
    rec = passes(r)
    assert len(rec) == 1 and rec[0]["model"]["file"] == f"best_model.{ext}"
    assert rec[0]["model"]["sha256_after"] == T.sha(FOLDER / f"best_model.{ext}")
    assert rec[0]["record_sha256"] == WA._loopback_record_sha256(rec[0])


def test_first_ever_model_is_a_pass(tmp_path, monkeypatch):
    assert spent(tmp_path, monkeypatch, lambda: write_model("first"), before=False)[1]


@pytest.mark.parametrize("what", ["folder", "dangling_symlink", "unreadable"])
def test_stray_entry_does_not_hide_a_real_pass(what, tmp_path, monkeypatch):
    """Something else in the folder is called best_model*: the pass of a really trained model counts."""
    def effect():
        write_model("really trained")
    d = tmp_path / FOLDER
    d.mkdir(parents=True)
    x = d / "best_model_old"
    x.mkdir() if what == "folder" else x.symlink_to("gone") if what == "dangling_symlink" else (x.write_text("a"), x.chmod(0))
    r, reset = spent(tmp_path, monkeypatch, effect)
    assert reset, [x for x in r.log if x["action"].startswith("loopback_pass")]


def runner_module(which):
    if which == "main":
        import meta_prediction_optimizer_anti_overfit as M
        return M
    path = os.environ.get("ATTACK4_B94")
    if not path:
        pytest.skip("ATTACK4_B94 not set")
    spec = importlib.util.spec_from_file_location("mpo_b94", path)
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    return M


EXT = {"catboost": "cbm", "neural_net": "pth", "lightgbm": "txt", "xgboost": "json"}


@pytest.mark.parametrize("which", ["main", "b94"])
@pytest.mark.parametrize("won", [None, "catboost", "neural_net", "lightgbm", "xgboost"])
def test_real_compare_runner_failed_families_write_first(which, won, tmp_path, monkeypatch):
    """The real compare runner. Every failing family has already written its model file AND sidecar when
    it exits 1. A pass exactly when one family trained, whatever file type wins."""
    M = runner_module(which)

    def family(cmd, **kw):
        n = cmd[cmd.index("--model-type") + 1]
        f = FOLDER / f"best_model.{EXT[n]}"
        FOLDER.mkdir(parents=True, exist_ok=True)
        f.write_text(f"{n} {uuid.uuid4()}")
        SIDECAR.write_text(json.dumps({"model_type": n, "feature_schema": {}, "checkpoint_path": str(f),
                                       "training_metrics": {"r2": 0.1}, "id": str(uuid.uuid4()), "pad": "x" * 60}))
        return subprocess.CompletedProcess(cmd, 0 if n == won else 1)
    codes = []

    def run():
        with monkeypatch.context() as m:
            m.setattr(M.subprocess, "run", family)
            codes.append(M._s88_run_compare_models({"survivors": "s", "lottery_data": "l", "trials": 1}))
    r, reset = spent(tmp_path, monkeypatch, run)
    assert codes == [0] and reset == (won is not None), (codes, reset)
    if won:
        assert passes(r)[0]["model"]["file"] == f"best_model.{EXT[won]}"
    else:
        f = next_start(r)
        assert f["halted"] and len(r.chain()) == 2


def test_fact_identical_retrain_is_not_a_pass(tmp_path, monkeypatch):
    """A successful retrain with a new sidecar and byte-identical model: not counted, the next failing
    window halts (the safe side)."""
    r, reset = spent(tmp_path, monkeypatch, lambda: SIDECAR.write_text(SIDECAR.read_text().replace('"run": "', '"run": "n')))
    f = next_start(r)
    assert not reset and f["halted"] and not f["new"]


def test_step5_still_writing_after_exit(tmp_path, monkeypatch):
    """A child of Step 5 is still writing the pair when Step 5 has exited: the recorded hashes should be
    those of the files that stay."""
    later = []

    def effect():
        write_model("half")
        later.append(lambda: write_model("finished"))
    real = WA.step5_model_written

    def then(before):
        out = real(before)
        later and later.pop()()
        return out
    monkeypatch.setattr(WA, "step5_model_written", then)
    r, reset = spent(tmp_path, monkeypatch, effect)
    assert not reset or passes(r)[0]["model"]["sha256_after"] == T.sha(MODEL)


def test_orphan_step5_of_a_killed_watcher_is_not_this_runs_pass(tmp_path, monkeypatch):
    """Step 5 runs in its own session and outlives a killed WATCHER. It finishes while the next run's
    Step 5 (every family failed, exit 0 as today) is at work: nothing of this window was trained."""
    _, reset = spent(tmp_path, monkeypatch, lambda: write_model("trained by the orphan on another window"))
    assert not reset


def test_pass_recorded_once_in_a_full_run(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch, [60], step5=[0])
    r.run(end=5)
    (p,) = passes(r)
    assert {k for x in ("model", "sidecar") for k in p[x]} == {"file", "sha256_before", "sha256_after"}
    r.restart()
    assert len(passes(r)) == 1


# =========================================================== Fix 2: kills
SCEN = {  # own survivors, step 5 codes, policy, what a killed run leaves to be done
    "fail1": dict(own=[0, 60], step5=[0]),
    "fail3": dict(own=[60, 80], step5=[0], drop_scored=20),
    "fail5": dict(own=[60, 60], step5=[EXIT, 0]),
    "limit1": dict(own=[0, 60], step5=[0], used=2),
    "crash2": dict(own=[60, 60], step5=[0], crash=2),
    "pass": dict(own=[60, 60], step5=[0, 0]),
}
AT = {"fail1": 1, "fail3": 3, "fail5": 5, "limit1": 1, "crash2": 2, "pass": 5}


def scenario(name, tmp, mp, done):
    kw = dict(SCEN[name])
    used, crash = kw.pop("used", 0), kw.pop("crash", None)
    r = rig(tmp, mp, kw.pop("own"), **kw)
    if used:
        own = r.own
        r.own = [0, 0, 0]
        r.run(end=5)            # two loop-backs, then the halt; a person clears it
        assert len(r.chain()) == used and r.halted
        (tmp / "halt").unlink()
        r.own, r.argv = own, []
    n = []

    def child(cmd, step):
        if step == crash:
            r.argv.append((step, list(cmd)))
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="x")
        out = Rig.child(r, cmd, step)
        if step == 5 and out.returncode == 0:
            write_model(str(uuid.uuid4()))
        if step == 1 and done and not n:
            n.append(1)
            complete(r)
        return out
    r.child = child
    return r


def hook_points(r, act):
    """act(label) at every durable action: before and after each child, log line, halt file and text."""
    def wrap(obj, name, label):
        real = getattr(obj, name)

        def f(*a, **k):
            lab = label(*a)
            act("before " + lab)
            out = real(*a, **k)
            act("after " + lab)
            return out
        object.__setattr__(obj, name, f) if obj is not WA else setattr(obj, name, f)
    real = r.child
    r.child = lambda cmd, step: (act(f"before child{step}"), real(cmd, step), act(f"after child{step}"))[1]
    wrap(r.agent, "_log_decision", lambda x: f"line {x['action']}{x.get('step', '')}")
    wrap(r.agent.kill_switch, "create_halt_file", lambda *a: "halt file")
    wrap(WA, "notify_telegram", lambda *a: "text")


def sweep(name, tmp, mp, sig, done):
    """Kill at every point of the first window; what the next start then does."""
    labels = []
    (tmp / "probe").mkdir()
    r = scenario(name, tmp / "probe", mp, done)

    def probe():
        def act(lab):
            Path("labels").open("a").write(lab + "\n")
            if lab.startswith("after line loopback_to_step1"):
                os._exit(7)
        hook_points(r, act)
        r.run(end=5)
    forked(probe)
    labels = Path("labels").read_text().splitlines()
    out = []
    for k, lab in enumerate(labels):
        d = tmp / str(k)
        d.mkdir()
        r = scenario(name, d, mp, done)
        own0, st0 = list(r.own), list(r.step5)

        def go():
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            n = []

            def act(lab):
                n.append(1)
                if len(n) == k + 1:
                    os.kill(os.getpid(), sig)
                    SLEEP(5)
            hook_points(r, act)
            r.run(end=5)
        c0 = len(r.chain())
        forked(go, sig)
        sync(r, own0 if not any("after child1" in x for x in labels[:k + 1]) else own0[1:])
        r.step5 = st0 if not any("after child5" in x for x in labels[:k + 1]) else st0[1:]
        r.child = types.MethodType(Rig.child, r)
        pre = actions(r)
        f = next_start(r)
        f.update(point=lab, new_total=len(r.chain()) - c0, pre=pre[-3:], why=(r.log[-1].get("reasoning") or "")[-90:]
                 if Path(LOG).exists() and r.halted else "")
        out.append(f)
    return out


SIGS = [signal.SIGKILL, signal.SIGTERM]


@pytest.mark.parametrize("sig", SIGS, ids=["KILL", "TERM"])
@pytest.mark.parametrize("name", ["fail1", "fail3", "fail5", "limit1", "crash2"])
def test_kill_anywhere_failing_window_complete_search(name, sig, tmp_path, monkeypatch):
    """Search complete. Wherever WATCHER is killed, a person was told (halt file) or the next start does
    something: a new search, a child, a halt or a text."""
    got = sweep(name, tmp_path, monkeypatch, sig, True)
    for f in got:
        print(name, json.dumps(f))
    bad = [f["point"] for f in got if f["silent"] and not f["halt_before"]]
    assert not bad, bad


@pytest.mark.parametrize("name", ["fail1", "fail3", "fail5", "limit1", "crash2"])
def test_kill_anywhere_failing_window_open_search(name, tmp_path, monkeypatch):
    """Search open. The next start must not go on to Step 1 of the failed search once its Step 1 had
    published, unless a halt file had been written."""
    got = sweep(name, tmp_path, monkeypatch, signal.SIGKILL, False)
    bad = []
    for f in got:
        print(name, json.dumps(f))
        published = "before child1" not in f["point"] and "window_started" not in f["point"]
        if published and not f["halt_before"] and not f["new_total"] and not f["halted"]:
            bad.append(f["point"])
    assert not bad, bad


@pytest.mark.parametrize("done", [False, True], ids=["open", "complete"])
def test_kill_anywhere_passing_window_is_not_halted(done, tmp_path, monkeypatch):
    """Once the pass is in the decision log, the next start must not halt for this window."""
    got = sweep("pass", tmp_path, monkeypatch, signal.SIGKILL, done)
    bad = []
    for f in got:
        print(json.dumps(f))
        if "loopback_run_passed" in f["pre"] and f["halted"]:
            bad.append((f["point"], f["why"]))
    assert not bad, bad


# ----------------------------------------------------------- full disk, torn lines
def torn_at(r, which, k, times=1):
    """The `times` log writes from the first line of action `which` on stop after k bytes, as a full
    disk does (RLIMIT_FSIZE: the kernel writes k bytes, then fails)."""
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    real, n = r.agent._log_decision, []

    def log(x):
        if (x["action"] == which or n) and len(n) < times:
            n.append(1)
            p = Path(LOG)
            size = p.stat().st_size if p.exists() else 0
            hard = resource.getrlimit(resource.RLIMIT_FSIZE)[1]
            resource.setrlimit(resource.RLIMIT_FSIZE, (size + k, hard))
            try:
                return real(x)
            finally:
                resource.setrlimit(resource.RLIMIT_FSIZE, (hard, hard))
        return real(x)
    r.agent._log_decision = log
    return n


@pytest.mark.parametrize("k", [0, 1, 40, 250, 420])
def test_disk_full_once_at_the_note(k, tmp_path, monkeypatch):
    """Step 1 does not run un-noted; halt and text; the following starts lose nothing."""
    r = rig(tmp_path, monkeypatch, [0, 60], step5=[0])
    n = torn_at(r, "window_started", k)
    r.run(end=5)
    assert n and r.steps == [] and r.halted and any("CRITICAL" in t for t in r.texts), (r.steps, actions(r))
    f = next_start(r)
    assert f["children"] == [1, 1, 2, 3, 4, 5] and f["new"] == 1, (f, actions(r))


def test_disk_stays_full_at_the_note(tmp_path, monkeypatch):
    """No log write succeeds. WATCHER must still leave a halt file or send a text."""
    r = rig(tmp_path, monkeypatch, [0, 60], step5=[0])
    torn_at(r, "window_started", 0, times=99)
    err = None
    try:
        r.run(end=5)
    except OSError as e:
        err = e
    print("raised", repr(err), "halted", r.halted, "texts", len(r.texts), "children", r.steps)
    assert r.halted or r.texts


def test_fact_disk_stays_full_switch_off(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch, [60], policy=on(mode="off"))
    torn_at(r, "proceed", 0, times=99)
    with pytest.raises(OSError):
        r.run(end=5)
    assert not r.halted and not r.texts and r.steps == [1]


def test_torn_line_directly_before_the_note_and_a_kill(tmp_path, monkeypatch):
    """The build's own open case."""
    r = rig(tmp_path, monkeypatch, [0, 60], step5=[0])
    Path(LOG).write_text('{"step": 6, "action": "proc')

    def go():
        def child(cmd, step):
            Rig.child(r, cmd, step); complete(r); os.kill(os.getpid(), 9)
        r.child = child
        r.run(end=5)
    forked(go, 9)
    sync(r, [60])
    r.child = types.MethodType(Rig.child, r)
    f = next_start(r)
    assert not f["silent"], (f, actions(r))


@pytest.mark.parametrize("k", [0, 60])
def test_torn_proceed_of_a_passed_window(k, tmp_path, monkeypatch):
    """The pass is recorded; only the proceed line after it is cut short. The window has passed."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0, 0])
    real, seen = r.agent._log_decision, []

    def log(x):
        if x["action"] == "proceed" and x["step"] == 5 and not seen:
            seen.append(1)
            Path(LOG).open("a").write(json.dumps(x)[:k])
            raise OSError(28, "No space left on device")
        return real(x)
    r.agent._log_decision = log
    with pytest.raises(OSError):
        r.run(end=5)
    assert seen and len(passes_(r)) == 1
    f = next_start(r)
    assert not f["halted"], r.log_[-1]["reasoning"] if hasattr(r, "log_") else actions(r)[-3:]


def passes_(r):
    out = []
    for x in Path(LOG).read_text().splitlines():
        try:
            j = json.loads(x)
        except Exception:
            continue
        if j["action"] == "loopback_run_passed":
            out.append(j)
    return out


# ----------------------------------------------------------- "that WATCHER is still running"
def left_by(r, how):
    """A WATCHER in another process whose run stopped or hangs in Step 3 of a window, search complete.
    Returns the process and a function that ends it."""
    ready = CTX.Event()

    def go():
        def child(cmd, step):
            out = Rig.child(r, cmd, step)
            if step == 1:
                complete(r)
            if step == 3:
                if how == "zombie":
                    ready.set(); os.kill(os.getpid(), 9)
                if how in ("hung", "stopped_T"):
                    ready.set(); SLEEP(300)
                (r.tmp / "halt").write_text("operator stop")        # how == "idle_daemon"
            return out
        r.child = child
        r.run(end=5)
        ready.set()
        SLEEP(300)                                                  # the daemon lives on, idle
    p = CTX.Process(target=go)
    p.start()
    assert ready.wait(60)
    SLEEP(0.3)
    if how == "stopped_T":
        os.kill(p.pid, signal.SIGSTOP)
    sync(r, [60])
    return p


@pytest.mark.parametrize("how", ["hung", "stopped_T", "zombie", "idle_daemon"])
def test_start_beside_a_note_of_a_live_pid(how, tmp_path, monkeypatch):
    """hung / SIGSTOPped: alive but doing nothing. zombie: killed, not yet collected by its parent.
    idle_daemon: its run was stopped by a halt file that a person has cleared; the process lives on. The
    search is complete. A start must not end without a child, a halt or a text."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0])
    p = left_by(r, how)
    try:
        if how == "zombie":
            assert Path(f"/proc/{p.pid}/stat").read_text().rpartition(")")[2].split()[0] == "Z"
        f = next_start(r)
        print(how, f, actions(r)[-2:])
    finally:
        os.kill(p.pid, 9)
        p.join()
    assert not f["silent"], f


def test_idle_daemon_open_search_window_is_not_skipped(tmp_path, monkeypatch):
    """As idle_daemon, search open and the window failing at Step 5: after the halt is cleared another
    WATCHER process starts. The unjudged window must not be passed over for the next seeds."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0])
    monkeypatch.setattr(sys.modules[__name__], "complete", lambda r, sid=None: None)
    p = left_by(r, "idle_daemon")
    try:
        f = next_start(r)
    finally:
        os.kill(p.pid, 9); p.join()
    print(f, actions(r))
    assert f["halted"] or f["new"] or f["children"][:1] != [1], f


def test_pid_used_again(tmp_path, monkeypatch):
    """Same pid, other start time: the note is judged."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0])
    live = subprocess.Popen(["sleep", "60"])
    try:
        with monkeypatch.context() as m:
            m.setattr(WA.os, "getpid", lambda: live.pid)
            m.setattr(WA, "_loopback_process", lambda pid: f"{pid}:12345")
            r.child = lambda cmd, step: (Rig.child(r, cmd, step) if step == 1 else (_ for _ in ()).throw(T.Die()))
            with pytest.raises(T.Die):
                r.run(end=5)
        r.child = types.MethodType(Rig.child, r)
        assert next_start(r)["halted"]
    finally:
        live.kill(); live.wait()


def test_note_of_one_watcher_not_settled_by_another(tmp_path, monkeypatch):
    """A is in Step 5 when B starts on the same search. B notes its window and is killed after a Step 1
    with 0 own survivors. A then passes. B's failing window must still be dealt with."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0, 0])
    in5, go_on = CTX.Event(), CTX.Event()

    def a():
        def child(cmd, step):
            if step == 5:
                in5.set(); go_on.wait(60)
            return Rig.child(r, cmd, step)
        r.child = child
        r.run(end=5)
    pa = CTX.Process(target=a)
    pa.start(); assert in5.wait(60)
    sync(r, [0])

    def b():
        def child(cmd, step):
            Rig.child(r, cmd, step); complete(r); os.kill(os.getpid(), 9)
        r.child = child
        r.restart().run(end=5)
    forked(b, 9)
    go_on.set(); pa.join(60)
    sync(r, [60])
    r.child = types.MethodType(Rig.child, r)
    print(actions(r))
    f = next_start(r)
    assert not f["silent"], (f, actions(r))


def test_orphan_step1_of_a_killed_watcher(tmp_path, monkeypatch):
    """Step 1 outlives the killed WATCHER and publishes while the next start's Step 1 runs: not counted
    as this run's own, WATCHER halts."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[0])

    def go():
        r.child = lambda cmd, step: os.kill(os.getpid(), 9)
        r.run(end=5)
    forked(go, 9)

    def child(cmd, step):
        if step == 1:
            r.own.insert(0, 60); r.publish(r.own.pop(0), 5000)      # the orphan's generation first
        return Rig.child(r, cmd, step)
    r.child = child
    f = next_start(r)
    assert f["halted"] and f["children"] == [1] and "could not be counted" in r.log[-1]["reasoning"], f


# ----------------------------------------------------------- low disk / memory
def low_disk(r, mp, at, when="after"):
    low = []
    mp.setattr(WA, "check_safety", lambda: not low and not (r.tmp / "halt").exists())
    real = r.child

    def child(cmd, step):
        out = real(cmd, step)
        if step == at:
            low.append(1)
        return out
    r.child = child
    return low


@pytest.mark.parametrize("at,kw", [(1, dict(own=[0, 60], step5=[0])), (3, dict(own=[60, 80], drop_scored=20, step5=[0])),
                                   (5, dict(own=[60, 60], step5=[EXIT, 0]))])
def test_low_disk_at_a_failing_window(at, kw, tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch, kw.pop("own"), **kw)
    low = low_disk(r, monkeypatch, at)
    r.run(end=5)
    assert r.halted and sum("CRITICAL" in t for t in r.texts) == 1 and not r.chain()
    n = len(r.texts)
    r.restart().run(end=5)                  # halt cleared, the disk still low: main's own refusal
    assert not r.chain() and r.steps[at:] == [] and len(r.texts) == n
    low.clear()
    f = next_start(r)
    assert f["new"] == 1 and not f["halted"], f


@pytest.mark.parametrize("mode", ["on", "off"])
def test_fact_low_disk_between_steps_is_silent(mode, tmp_path, monkeypatch):
    """The window is not failing: disk gets low during Step 2. The loop just ends (both modes)."""
    r = rig(tmp_path, monkeypatch, [60], policy=on(mode=mode), step5=[0])
    low_disk(r, monkeypatch, 2)
    r.run(end=5)
    assert r.steps == [1, 2] and not r.halted and not any("CRITICAL" in t for t in r.texts)


@pytest.mark.parametrize("mode", ["on", "off"])
def test_fact_low_disk_at_start_is_silent(mode, tmp_path, monkeypatch, capsys):
    r = rig(tmp_path, monkeypatch, [60], policy=on(mode=mode))
    monkeypatch.setattr(WA, "check_safety", lambda: False)
    r.run(end=5)
    assert not r.steps and not r.halted and not r.texts and "Cannot start" in capsys.readouterr().out


# =========================================================== 4. the operator change
@pytest.mark.parametrize("at", [1, 2, 3, 4])
@pytest.mark.parametrize("how", ["halt_file", "sigterm"])
def test_ordinary_stop_halts_exactly_once(at, how, tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch, [60] * 4, step5=[0] * 4)
    T.stop_in_step(r, at, how)
    r.run(end=5)
    assert r.steps == list(range(1, at + 1))
    r.child = types.MethodType(Rig.child, r)
    f = next_start(r)
    assert f["halted"] and not f["children"] and f["texts"] == 1 and "--start-step 2" in r.texts[-1], f
    f = next_start(r)
    assert not f["halted"] and f["children"] == [1, 2, 3, 4, 5], f


@pytest.mark.parametrize("pieces", [[(None, 5)], [(None, 4), (5, 5)], [(None, None), (None, 5)], [(None, 6)]])
@pytest.mark.parametrize("at", [2, 3, 4])
def test_continuing_at_the_stopped_step_avoids_it(at, pieces, tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch, [60] * 4, step5=[0] * 4)
    T.stop_in_step(r, at, "halt_file")
    r.run(end=5)

    def child(cmd, step):
        if step == 6:
            r.argv.append((6, cmd)); return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="x")
        return Rig.child(r, cmd, step)
    r.child = child
    nxt = at
    for a, b in pieces:
        a, b = a or nxt, b or at
        if a <= b:
            r.restart().run(start=a, end=b)
            nxt = b + 1
    f = next_start(r)
    assert not f["halted"] and f["children"][:1] == [1], f


def test_passed_by_hand_with_switch_off_is_not_halted(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch, [60] * 4, step5=[0] * 4)
    T.stop_in_step(r, 3, "halt_file")
    r.run(end=5)
    r.child = types.MethodType(Rig.child, r)
    pol = tmp_path / "watcher_policies.json"
    text = pol.read_text()
    pol.write_text(json.dumps({"step1_loopback": on(mode="off")}))
    r.restart().run(start=3, end=5)
    pol.write_text(text)
    assert not next_start(r)["halted"]


def test_fact_step5_failing_after_a_hand_continue_never_loops_back(tmp_path, monkeypatch):
    """The halt text says --start-step 2. If Step 5 then exits 3, WATCHER halts, and the next start from
    Step 1 does not take the window up."""
    r = rig(tmp_path, monkeypatch, [60, 60], step5=[EXIT, 0])
    T.stop_in_step(r, 2, "halt_file")
    r.run(end=5)
    complete(r)
    r.child = types.MethodType(Rig.child, r)
    r.restart().run(start=2, end=5)
    assert r.halted and "CRITICAL" in r.texts[-1]
    f = next_start(r)
    print(f)
    assert f["silent"] and not r.chain()


# =========================================================== 5. the limit, at random
def uncounted_run(r):
    """Longest run of loop-back searches with no counted pass in between."""
    import sqlite3
    ok = set()
    for x in Path(LOG).read_text().splitlines() if Path(LOG).exists() else []:
        try:
            j = json.loads(x)
        except Exception:
            continue
        if j.get("action") == "loopback_run_passed" and j["record_sha256"] == WA._loopback_record_sha256(j):
            ok.add(j["new_search_id"])
    best = 0
    for sid in r.chain():
        n, s = 0, r.ledger.get_search(sid)
        while s.opened_reason == "watcher_loopback":
            n += 1
            if s.repeat_of in ok:
                break
            s = r.ledger.get_search(s.repeat_of)
        best = max(best, n)
    return best


@pytest.mark.parametrize("seed", range(int(os.environ.get("ATTACK4_SEEDS", "24"))))
def test_random_sequences_keep_the_limit(seed, tmp_path, monkeypatch):
    """12 starts in real processes with random windows, kills, stops, torn lines, hand runs, completed
    searches. Never more than N loop-backs without a counted pass; no search opened once a person's
    stop file is there."""
    rng = random.Random(1000 + seed)
    N = rng.choice([2, 3])
    r = rig(tmp_path, monkeypatch, [], policy=on(max_loopbacks=N))
    story = []
    for start in range(12):
        (tmp_path / "halt").unlink(missing_ok=True)
        sync(r, [rng.choice([0, 0, 60, 60]) for _ in range(12)])
        r.step5 = [rng.choice([0, EXIT, EXIT, 1]) for _ in range(12)]
        r.drop_scored = rng.choice([0, 0, 0, 20])
        ev, k = rng.choice(["none", "none", "kill", "term", "stop", "stop", "torn"]), rng.randrange(1, 30)
        first = rng.choice([1, 1, 1, 1, 2, 5]) if r.n else 1
        comp = rng.random() < .15
        before = len(r.chain())

        def go():
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            n, real = [], r.child

            def child(cmd, step):
                out = Rig.child(r, cmd, step)
                if step == 5 and out.returncode == 0:
                    write_model(str(uuid.uuid4()))
                if step == 1 and comp:
                    complete(r)
                return out
            r.child = child

            def act(lab):
                n.append(1)
                if len(n) != k:
                    return
                if ev in ("kill", "term"):
                    os.kill(os.getpid(), 9 if ev == "kill" else 15)
                if ev == "stop":
                    (tmp_path / "halt").write_text("operator stop")
                    (tmp_path / f"stopped{start}").write_text(str(len(r.chain())))
                if ev == "torn":
                    Path(LOG).open("a").write('{"action": "pro')
            hook_points(r, act)
            r.restart().run(start=first, end=5)
        p = CTX.Process(target=lambda: (go(), os._exit(0)))
        p.start(); p.join(120)
        assert p.exitcode in (0, -9, -15), (p.exitcode, story)
        stopped = tmp_path / f"stopped{start}"
        story.append((ev, k, first, p.exitcode, len(r.chain()) - before))
        if stopped.exists():
            assert len(r.chain()) == int(stopped.read_text()), ("opened after the stop file", story)
        assert uncounted_run(r) <= N, (N, uncounted_run(r), story)
    print(N, uncounted_run(r), len(r.chain()), story)


def test_stop_set_while_waiting_for_the_ledger_lock(tmp_path, monkeypatch):
    """Another program holds the ledger for 2 s; the person sets the stop file meanwhile. No search may
    be opened after that."""
    import sqlite3
    r = rig(tmp_path, monkeypatch, [0, 60], step5=[0])
    real = L.Step1SearchLedger.open_search

    def open_(self, **kw):
        ready = CTX.Event()

        def hold():
            c = sqlite3.connect(r.ledger.db_path, isolation_level=None)
            c.execute("BEGIN IMMEDIATE"); ready.set(); SLEEP(1)
            (tmp_path / "halt").write_text("operator stop"); SLEEP(1); os._exit(0)
        p = CTX.Process(target=hold)
        p.start(); ready.wait(20)
        try:
            return real(self, **kw)
        finally:
            p.join()
    monkeypatch.setattr(L.Step1SearchLedger, "open_search", open_)
    r.run(end=5)
    assert r.steps == [1]
    assert not r.chain(), "a search was opened after the stop file was set"


# =========================================================== a really full file system
@pytest.mark.skipif("ATTACK4_TMPFS" not in os.environ, reason="see run_tmpfs in ATTACK4_s197a.md")
def test_real_full_filesystem_at_the_note(tmp_path, monkeypatch):
    """The decision log lies on a full tmpfs (real ENOSPC) when Step 1 is about to be noted; then space is
    freed, the next start is killed after a Step 1 with 0 own survivors, and a third start follows."""
    fs = Path(os.environ["ATTACK4_TMPFS"])
    r = rig(tmp_path, monkeypatch, [0, 60], step5=[0])
    log = fs / "log.jsonl"
    r.agent.config.log_file = str(log)
    line = json.dumps({"step": 0, "action": "x", "pad": ""}) + "\n"
    log.write_text(line[:-3] + "p" * (4096 - 100 - len(line)) + line[-3:])      # 100 bytes left in its page
    with open(fs / "fill", "wb", buffering=0) as f:
        with pytest.raises(OSError):
            while True:
                f.write(b"x" * 4096)
    err = None
    try:
        r.run(end=5)
    except OSError as e:
        err = e
    print("raised", repr(err), "children", r.steps, "halted", r.halted, "texts", len(r.texts), "log", log.stat().st_size)
    told = r.halted or bool(r.texts)
    (fs / "fill").unlink()

    def go():
        def child(cmd, step):
            Rig.child(r, cmd, step); complete(r); os.kill(os.getpid(), 9)
        r.child = child
        r.restart().run(end=5)
    forked(go, 9)
    sync(r, [60])
    n = len(r.argv)
    r.child = types.MethodType(Rig.child, r)
    r.restart().run(end=5)
    print("third start: children", r.steps[n:], "new", len(r.chain()), "halted", r.halted, "texts", len(r.texts))
    assert (told, bool(r.steps[n:] or r.chain() or r.halted)) == (True, True)
