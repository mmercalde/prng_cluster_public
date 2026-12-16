"""[B94 R2 Q4/Q6, option D] In compare mode models/reinforcement/best_model.meta.json is written by the parent alone, last.

Team Beta, X-B94-COMPARE R2 Q4: a stop between a child's exit and the put-back left that child's own matching pair in
place; WATCHER's documented resume then skipped Step 5 and Step 6 loaded it. Now each child writes its sidecar into its
family folder (S88_COMPARE_CHILD_SIDECAR) and the parent publishes one sidecar at the end. Groups, as in section 5 of
docs/drafts/step5_b94_20261210/DESIGN_Q4_s237a.md:
  1 stops and a completed control, through WATCHER's real freshness check and verdict and Step 6's real file checks
  2 the parent killed as a child exits: each family, failed and successful
  3 WATCHER killed while a child finishes (real processes, nothing injected)
  4 no canonical sidecar while children run
  5 publication: hash check, full disk, EIO on stat and on open (Q6), and a failed read for a family's score
  6 the path variable counts only together with S88_COMPARE_MODELS_CHILD; each of the three sidecar writers uses it
  7 a child that writes the canonical sidecar anyway stops the run and its sidecar does not stay there
(Group 8 is the fault harness in that folder.) Children are stubs, CPU only, nothing is trained; no hit rate is measured.
B94_MPO=<path> runs the tests against another copy (mutant checks).
"""
import errno
import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(REPO), str(REPO / "tests")) if p not in sys.path]
import test_b94_pair_restore as T  # noqa: E402  the pair suite's helpers and code under test

MPO, RIN, SC, OWN = T.MPO, T.RIN, T.SIDECAR, T.OWN_FILE
FAMS = list(OWN)
CANON = RIN / SC
VAR, CHILD = "S88_COMPARE_CHILD_SIDECAR", "S88_COMPARE_MODELS_CHILD"
ARGS = {"survivors": "s.json", "lottery_data": "l.json", "trials": 1}


def _full_sidecar(m, body, r2):
    """A sidecar that WATCHER's and Step 6's file checks accept."""
    s = json.loads(T._sidecar(m, body, r2))
    s.update(signal_quality={"prediction_allowed": True, "signal_status": "normal"},
             feature_schema={"per_seed_feature_names": ["stub"]})
    return json.dumps(s).encode()


def _children(monkeypatch, rcs=None, winner="xgboost", after=None, write=_full_sidecar):
    """Stub children: model file into models/reinforcement, sidecar where the parent says. after(m, kw) runs as the child
    exits."""
    def fake_run(cmd, **kw):
        m = cmd[cmd.index("--model-type") + 1]
        body = f"new:{m}".encode()
        (RIN / OWN[m]).write_bytes(body)
        T._child_sidecar(kw).write_bytes(write(m, body, 0.9 if m == winner else 0.1))
        if after:
            after(m, kw)
        return subprocess.CompletedProcess(cmd, (rcs or {}).get(m, 0))
    monkeypatch.setattr(subprocess, "run", fake_run)


def _run(**extra):
    return MPO._s88_run_compare_models({**ARGS, **extra})


def _forked(fn):
    """fn() in a forked process; its exit code (negative: killed by that signal). An exception is 91, an interrupt 90."""
    pid = os.fork()
    if pid == 0:
        rc = 99
        try:
            rc = fn()
        except KeyboardInterrupt:
            rc = 90
        except Exception:
            rc = 91
        finally:
            os._exit(rc)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


# --- 1 and 2: what WATCHER's resume and Step 6 do with the files a stop leaves ------------------------------------

@pytest.fixture
def step5_dir(tmp_path, monkeypatch):
    """A work folder in which WATCHER's freshness check for Step 5 says fresh as soon as a newer sidecar is there. The
    baseline is older than the inputs, so Step 5 is due before the run."""
    monkeypatch.chdir(tmp_path)
    shutil.copytree(REPO / "agent_manifests", "agent_manifests")
    for p in json.loads((REPO / "agent_manifests/reinforcement.json").read_text())["required_inputs"]:
        Path(p).write_text("[]")
        os.utime(p, (10, 10))
    RIN.mkdir(parents=True)
    (RIN / "best_model.pth").write_bytes(b"baseline")
    CANON.write_bytes(_full_sidecar("neural_net", b"baseline", 0.2))
    os.utime(CANON, (5, 5))
    return tmp_path


def _resume(monkeypatch, step5_rc):
    """(verdict on the stopped step, 'skipped' or 'reruns', verdict on the resume, what Step 6 does with the files).
    WATCHER's run_step and evaluate_results and Step 6's constructor are real; the preflight, fleet and model loader
    are stubs, and run_step cannot launch anything here."""
    import agents.watcher_agent as W
    import prediction_generator as PG
    launched = []

    def launch(*a, **k):
        launched.append(a)
        raise RuntimeError("DISPATCHED")
    monkeypatch.setattr(W, "REPO_ROOT", os.getcwd())
    w = object.__new__(W.WatcherAgent)
    w.config = W.WatcherConfig(manifests_dir=str(Path("agent_manifests").resolve()))
    w._ensure_execution_set = lambda p: None
    w._run_preflight_check = lambda s: (True, "stub")
    w._run_step_streaming = launch
    first = None
    if step5_rc != 0:
        first = w.evaluate_results(5, {"success": False, "error": f"rc {step5_rc}"}, 1)[0].recommended_action
    r = w.run_step(5, {}) or {}
    if r.get("skipped"):
        how, second = "skipped", w.evaluate_results(5, r, 2)[0].recommended_action
    else:  # past the freshness check: launched, or refused by the dataset check that follows it
        assert launched or r.get("blocked_by") == "dataset_authority_p0_5", r
        how, second = "reruns", None
    monkeypatch.setattr(PG, "SurvivorScorer", lambda *a, **k: object())
    monkeypatch.setattr(PG, "load_model_from_sidecar", lambda *a, **k: (object(), None))
    try:
        g = PG.PredictionGenerator(PG.PredictionConfig(models_dir=str(RIN)), logging.getLogger("b94_held"))
        six = g.model_meta["model_type"]
    except (Exception, SystemExit) as e:
        six = f"refuses: {type(e).__name__}"
    return first, how, second, six


def _interrupt_first_record_of(monkeypatch, family):
    """Beta's case: an interruption at the summary write that follows this child's exit."""
    real = MPO._b94_write_summary

    def write(path, summary, incomplete=None):
        if incomplete == f"after the {family} child exited":
            raise KeyboardInterrupt
        return real(path, summary, incomplete=incomplete)
    monkeypatch.setattr(MPO, "_b94_write_summary", write)


def test_g1_completed_control_is_skipped_and_the_winner_loads(step5_dir, monkeypatch):
    _children(monkeypatch, {"lightgbm": 1})
    assert _run() == 0
    assert _resume(monkeypatch, 0) == (None, "skipped", "proceed", "xgboost")


def test_g1_before_the_run_step5_is_due(step5_dir, monkeypatch):
    """The fixture itself: the skip in the control comes from the sidecar the run published."""
    assert _resume(monkeypatch, 0)[1] == "reruns"


@pytest.mark.parametrize("rc", [0, 1], ids=["child_ok", "child_failed"])
@pytest.mark.parametrize("family, earlier", [("neural_net", []), ("lightgbm", ["neural_net"])],
                         ids=["before_the_first_record", "after_an_earlier_record"])
def test_g1_stop_at_the_record_after_a_child(step5_dir, monkeypatch, family, earlier, rc):
    _children(monkeypatch, {family: rc})
    with monkeypatch.context() as mp:
        _interrupt_first_record_of(mp, family)
        assert _forked(_run) == 90
    found = list(Path("diagnostics_outputs").glob("compare_models_summary_S88_*.json"))
    assert [sorted(json.loads(p.read_text())["models"]) for p in found] == ([earlier] if earlier else [])
    first, how, _, six = _resume(monkeypatch, 90)
    assert (first, how) == ("escalate", "reruns")
    assert six.startswith("refuses")


@pytest.mark.parametrize("at", ["stdout_gone", "killed"])
@pytest.mark.parametrize("rc", [0, 1], ids=["child_ok", "child_failed"])
@pytest.mark.parametrize("family", FAMS)
def test_g2_stop_as_a_child_exits(step5_dir, monkeypatch, family, rc, at):
    """The parent is killed, or cannot print, right after the child has written its whole pair."""
    import builtins
    real = print

    def after(m, kw):
        if m == family and at == "killed":
            os.kill(os.getpid(), signal.SIGKILL)
        if m == family:
            def gone(*a, **k):
                raise BrokenPipeError(errno.EPIPE, "Broken pipe")
            builtins.print = gone
    _children(monkeypatch, {family: rc}, winner="catboost" if family != "catboost" else "xgboost", after=after)
    try:
        out = _forked(_run)
    finally:
        builtins.print = real
    assert out == (-signal.SIGKILL if at == "killed" else 91)
    first, how, _, six = _resume(monkeypatch, out)
    if at == "stdout_gone" and rc == 0 and family == "catboost":
        # the last child succeeded: the parent reached the publication and stopped at its closing print. The pair that is
        # there is the right winner's (design section 3 D, "leaves" 1); a resume skips Step 5 and Step 6 loads it
        assert (first, how, six) == ("escalate", "skipped", "xgboost")
    else:
        assert (first, how) == ("escalate", "reruns") and six.startswith("refuses")
        assert not CANON.exists()


# --- 3: WATCHER dies while a child is finishing --------------------------------------------------------------------

PIPE = r'''
import hashlib, importlib.util, json, os, subprocess, sys, time
from pathlib import Path
RIN, SC = Path("models/reinforcement"), "best_model.meta.json"
OWN = {"neural_net": "best_model.pth", "lightgbm": "best_model.txt", "xgboost": "best_model.json", "catboost": "best_model.cbm"}
if os.environ.get("S88_COMPARE_MODELS_CHILD"):
    m = sys.argv[sys.argv.index("--model-type") + 1]
    b = f"fit {m}".encode()
    (RIN / OWN[m]).write_bytes(b)
    side = Path(os.environ.get("S88_COMPARE_CHILD_SIDECAR") or RIN / SC)
    side.write_text(json.dumps({"model_type": m, "checkpoint_path": str(RIN / OWN[m]), "training_metrics": {"r2": .1},
                                "step5_identity": {"checkpoint_sha256": hashlib.sha256(b).hexdigest()}}))
    if m == "lightgbm":
        Path("child_saved").touch()
        for _ in range(400):
            if Path("watcher_dead").exists():
                break
            time.sleep(.05)
    print("FINAL RESULTS")   # as main() does after the sidecar is saved
    sys.exit(0)
if os.environ.get("ROLE") == "step5":
    sp = importlib.util.spec_from_file_location("m", os.environ["CODE"])
    M = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(M)
    sys.exit(M._s88_run_compare_models({"survivors": "s", "lottery_data": "l", "trials": 1}))
p = subprocess.Popen([sys.executable, "-B", __file__], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                     bufsize=1, stdin=subprocess.DEVNULL, start_new_session=True,
                     env={**os.environ, "ROLE": "step5", "PYTHONUNBUFFERED": "1"})
Path("step5_pid").write_text(str(p.pid))
for _ in p.stdout:
    pass
'''


def _alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def test_g3_watcher_killed_while_a_child_finishes(tmp_path):
    """Nothing is injected: Step 5 runs as WATCHER starts it (own session, unbuffered, output in a pipe); the process that
    reads the pipe is killed while lightgbm finishes. Real processes; the children are stubs."""
    d = tmp_path / "run"
    (d / RIN).mkdir(parents=True)
    (tmp_path / "pipe.py").write_text(PIPE)
    env = {k: v for k, v in os.environ.items() if k not in (VAR, CHILD, "ROLE")}
    env.update(CODE=str(Path(MPO.__file__).resolve()), PYTHONPATH=str(REPO), CUDA_VISIBLE_DEVICES="")
    w = subprocess.Popen([sys.executable, "-B", str(tmp_path / "pipe.py")], cwd=d, env=env)
    end = time.time() + 120
    while not (d / "child_saved").exists():
        assert time.time() < end and w.poll() is None
        time.sleep(0.05)
    w.kill()
    w.wait()
    (d / "watcher_dead").touch()
    pid = int((d / "step5_pid").read_text())
    while _alive(pid) and time.time() < end:
        time.sleep(0.05)
    assert not _alive(pid)
    s = json.loads(next((d / "diagnostics_outputs").glob("compare_models_summary_S88_*.json")).read_text())
    assert {m: r["returncode"] for m, r in s["models"].items()} == {"neural_net": 0, "lightgbm": 1} and "incomplete" in s
    assert (d / RIN / "best_model.txt").read_bytes() == b"fit lightgbm"  # the failed child's model file is still there
    assert not (d / CANON).exists()                                     # and nothing vouches for it
    assert (d / RIN / "compare_models" / s["run_id"] / "lightgbm" / SC).exists()


# --- 4: only the parent, only last ----------------------------------------------------------------------------------

@pytest.mark.parametrize("rcs, extra, want_rc", [({}, {}, 0), ({"xgboost": 1}, {}, 0), ({m: 1 for m in FAMS}, {}, 1),  # [B136 s308a] every family failed, none recorded a fit failure: 1
                                                 ({"catboost": 1}, {"step2_apply": "on", "step2_config": "c"}, 1)],
                         ids=["all_ok", "one_fails", "all_fail", "refused"])
def test_g4_no_canonical_sidecar_while_children_run(tmp_path, monkeypatch, rcs, extra, want_rc):
    """Looked for at each child's start and end and at every record; it appears after the model files are in place."""
    T._baseline(tmp_path, monkeypatch)
    seen, order = [], []
    real_rec, real_rep, real_copy = MPO._b94_write_summary, os.replace, shutil.copy2

    def record(path, summary, incomplete=None):
        if incomplete:
            seen.append((incomplete, os.path.lexists(CANON)))
        return real_rec(path, summary, incomplete=incomplete)

    def replace(a, b, **k):
        out = real_rep(a, b, **k)
        if Path(b) == CANON:
            order.append("sidecar")
        return out

    def copy2(a, b, **k):
        if Path(b).parent == RIN:
            order.append("sidecar" if Path(b).name == SC else "model")
        return real_copy(a, b, **k)
    monkeypatch.setattr(MPO, "_b94_write_summary", record)
    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(shutil, "copy2", copy2)
    _children(monkeypatch, rcs, after=lambda m, kw: seen.append((m, os.path.lexists(CANON))))
    assert _run(**extra) == want_rc
    assert len(seen) >= 8 and not [s for s in seen if s[1]]
    assert order.count("sidecar") == 1 and order[-1] == "sidecar" and CANON.exists()
    T._assert_pair()


@pytest.mark.parametrize("rcs, extra", [({}, {}), ({m: 1 for m in FAMS}, {}),
                                        ({"catboost": 1}, {"step2_apply": "on", "step2_config": "c"})],
                         ids=["winner", "no_winner", "refused"])
def test_g4_every_publication_is_checked_and_replaced_in_one_step(tmp_path, monkeypatch, rcs, extra):
    """Winner, baseline without a winner, baseline after a refusal: each goes through _b94_publish_sidecar with the sha256
    this run recorded, and the file keeps the archived copy's time."""
    T._baseline(tmp_path, monkeypatch)
    os.utime(CANON, (1000, 1000))
    calls, real = [], MPO._b94_publish_sidecar

    def publish(src, canon, want):
        calls.append((Path(src), Path(canon), want, T._sha(Path(src).read_bytes()), os.path.lexists(canon)))
        return real(src, canon, want)
    monkeypatch.setattr(MPO, "_b94_publish_sidecar", publish)
    _children(monkeypatch, rcs)
    _run(**extra)
    (src, canon, want, got, there), = calls
    assert canon == CANON and want == got and not there
    assert CANON.read_bytes() == src.read_bytes() and CANON.stat().st_mtime == src.stat().st_mtime
    assert src.parent.name == ("baseline_backup" if rcs else "xgboost")
    assert (CANON.stat().st_mtime == 1000) == bool(rcs)


# --- 5: the publication ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sc, rcs, extra, stage", [
    ("xgboost", {}, {}, "putting the winner's (xgboost) files back"),
    ("baseline_backup", {m: 1 for m in FAMS}, {}, "putting the baseline sidecar back"),
    ("baseline_backup", {"catboost": 1}, {"step2_apply": "on", "step2_config": "c"}, "putting the baseline back")],
    ids=["winner", "no_winner", "refused"])
def test_g5_sidecar_changed_after_it_was_recorded_is_refused(tmp_path, monkeypatch, sc, rcs, extra, stage):
    T._baseline(tmp_path, monkeypatch)

    def damage(m, kw):
        if m == "catboost":  # the last child: every earlier sidecar has been read and recorded by now
            p = Path(kw["env"][VAR]).parents[1] / sc / SC
            p.write_bytes(p.read_bytes().replace(b'"r2": 0', b'"r2": 7'))
    _children(monkeypatch, rcs, after=damage)
    with pytest.raises(RuntimeError, match="not the sidecar this run recorded"):
        _run(**extra)
    assert not list(RIN.glob(SC + "*"))
    T._assert_stopped(T._summary(), stage)


@pytest.mark.parametrize("rcs, extra", [({}, {}), ({m: 1 for m in FAMS}, {}),
                                        ({"catboost": 1}, {"step2_apply": "on", "step2_config": "c"})],
                         ids=["winner", "no_winner", "refused"])
@pytest.mark.parametrize("how", ["full_disk", "killed"])
def test_g5_stop_in_the_publication_leaves_no_cut_off_sidecar(tmp_path, monkeypatch, rcs, extra, how):
    """WATCHER takes a cut-off sidecar for a fresh output, so there must be none: not after an error, not after a kill."""
    T._baseline(tmp_path, monkeypatch)
    _children(monkeypatch, rcs)
    if how == "full_disk":
        T._enospc_publish(monkeypatch, [])
        with pytest.raises(OSError, match="No space left"):
            _run(**extra)
        assert not list(RIN.glob(SC + "*"))
    else:
        monkeypatch.setattr(T._HalfWrite, "write", lambda s, b: (s.f.write(b[:len(b) // 2]), s.f.flush(),
                                                                 os.kill(os.getpid(), signal.SIGKILL)))
        T._enospc_publish(monkeypatch, [])
        assert _forked(lambda: _run(**extra)) == -signal.SIGKILL
        assert not CANON.exists()  # a kill can leave the .tmp, which nothing reads
    assert "incomplete" in T._summary()


# A disk that is really full (a small tmpfs in a private mount namespace), not an injected error. From the round 2
# attack (docs/drafts/step5_b94_20261210/test_s231a_attack3.py), children changed to write where the parent says.
FULL_DISK = r'''
import hashlib, importlib.util, json, os, subprocess, sys
from pathlib import Path
code, fs, which = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("m", code); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
os.chdir(fs); RIN = Path("models/reinforcement"); RIN.mkdir(parents=True)
OWN = {"neural_net": "best_model.pth", "lightgbm": "best_model.txt", "xgboost": "best_model.json", "catboost": "best_model.cbm"}
def put(m, body, r2, side):
    (RIN / OWN[m]).write_bytes(body)
    Path(side).write_text(json.dumps({"model_type": m, "checkpoint_path": str(RIN / OWN[m]), "pad": "p" * 9000,
        "training_metrics": {"r2": r2}, "step5_identity": {"checkpoint_sha256": hashlib.sha256(body).hexdigest()}}))
put("neural_net", b"B" * 60000, 0.5, RIN / "best_model.meta.json")
def fill():
    with open("filler", "wb", buffering=0) as f:
        try:
            while True: f.write(b"x" * 4096)
        except OSError: pass
def fill_at(name, first=lambda a, k: True, after=True):
    real = getattr(M, name)
    def hook(*a, **k):
        if not first(a, k): return real(*a, **k)
        if not after: fill()
        out = real(*a, **k)
        if after: fill()
        return out
    setattr(M, name, hook)
def fake(cmd, **k):
    m = cmd[cmd.index("--model-type") + 1]; side = k["env"]["S88_COMPARE_CHILD_SIDECAR"]
    if which == "rollback" and m == "neural_net":
        put(m, b"n", 0.1, side)      # a small file over the 60 kB baseline; the disk fills up before it is put back
        fill_at("_r19_clear_canonical_sidecar")
        return subprocess.CompletedProcess(cmd, 1)
    put(m, b"w" * 30000 if m == "neural_net" else b"s", 0.9 if m == "neural_net" else 0.1, side)
    if m == "catboost" and which == "winner":
        (RIN / "best_model.pth").write_bytes(b"tiny")  # a later family wrote a small file at the winner's path
        fill_at("_b94_write_summary", lambda a, k: "winner's" in (k.get("incomplete") or ""))
    if m == "catboost" and which == "publication":
        fill_at("_b94_publish_sidecar", after=False)
    return subprocess.CompletedProcess(cmd, 0)
subprocess.run = fake
try:
    print("RC", M._s88_run_compare_models({"survivors": "s", "lottery_data": "l", "trials": 1}), file=sys.stderr)
except OSError as e:
    print("RAISED", e.errno, file=sys.stderr)
s = json.loads(next(Path("diagnostics_outputs").glob("compare*S88*.json")).read_text())
print(json.dumps({"sidecar": [p.name for p in RIN.glob("best_model.meta.json*")], "incomplete": s.get("incomplete"),
                  "models": {m: r["returncode"] for m, r in s["models"].items()}}), file=sys.stderr)
'''


@pytest.mark.parametrize("which, models", [("rollback", {"neural_net": 1}), ("winner", dict.fromkeys(FAMS, 0)),
                                           ("publication", dict.fromkeys(FAMS, 0))])
def test_g5_really_full_disk_leaves_no_sidecar(tmp_path, which, models):
    (tmp_path / "fs").mkdir()
    (tmp_path / "run.py").write_text(FULL_DISK)
    cmd = (f"mount -t tmpfs -o size=320k tmpfs {tmp_path}/fs && {sys.executable} -B {tmp_path}/run.py {MPO.__file__} "
           f"{tmp_path}/fs {which}")
    p = subprocess.run(["unshare", "-Urm", "sh", "-c", cmd], capture_output=True, text=True, cwd=REPO,
                       env={**os.environ, "PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": ""})
    if "unshare" in p.stderr[:40] or "mount:" in p.stderr[:200]:
        pytest.skip("no private mount here")
    assert f"RAISED {errno.ENOSPC}" in p.stderr, p.stderr[-900:]
    r = json.loads(p.stderr.strip().splitlines()[-1])
    assert r["sidecar"] == [] and r["models"] == models and r["incomplete"]


def _eio(monkeypatch, kind, path_end, when=lambda: True):
    """One 'Input/output error' from stat or open on a path that ends so, once `when` holds. Returns the list of hits."""
    fired, real_stat, real_open = [], os.stat, open

    def hit(p):
        if not fired and isinstance(p, (str, Path)) and str(p).endswith(path_end) and when():
            fired.append(str(p))
            raise OSError(errno.EIO, "Input/output error", str(p))

    def stat(p, *a, **k):
        if kind == "stat":
            hit(p)
        return real_stat(p, *a, **k)

    def opened(p, *a, **k):
        if kind == "open":
            hit(p)
        return real_open(p, *a, **k)
    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr("builtins.open", opened)
    return fired


def _in_final_stage():
    """True once the runner has chosen a winner (its local 'winner_dir' is set)."""
    f = sys._getframe(1)
    while f:
        if f.f_code.co_name == "_s88_run_compare_models":
            return "winner_dir" in f.f_locals
        f = f.f_back
    return False


@pytest.mark.parametrize("kind", ["stat", "open"])
def test_g5_q6_eio_on_the_winners_archived_sidecar_is_an_error(tmp_path, monkeypatch, kind):
    """Beta R2 Q6: one EIO at the final copy (catboost last and best). Round 2 returned 0 with no canonical sidecar."""
    T._baseline(tmp_path, monkeypatch)
    _children(monkeypatch, winner="catboost")
    with monkeypatch.context() as mp:
        fired = _eio(mp, kind, f"catboost/{SC}", _in_final_stage)
        with pytest.raises(OSError, match="Input/output error"):
            _run()
        assert fired
    assert not list(RIN.glob(SC + "*"))
    s = T._summary()
    T._assert_stopped(s, "putting the winner's (catboost) files back")
    assert "Input/output error" in s["restore_error"]["error"]


@pytest.mark.parametrize("kind, path_end, stage", [
    ("stat", f"xgboost/{SC}", "saving the model files before the xgboost child"),  # is an old sidecar there?
    ("stat", "reinforcement/best_model.json", "saving the model files before the neural_net child"),
    ("open", f"xgboost/{SC}", "archiving the xgboost child's files"),              # the read for the score and sha256
])
def test_g5_a_failed_look_up_or_read_stops_the_run(tmp_path, monkeypatch, kind, path_end, stage):
    """Round 2 took a failed look-up for "not there" and a failed read for "no score": another family could win."""
    T._baseline(tmp_path, monkeypatch)
    started = []
    _children(monkeypatch)
    real = MPO._r19_clear_canonical_sidecar
    monkeypatch.setattr(MPO, "_r19_clear_canonical_sidecar", lambda *a: (started.append(1), real(*a))[1])
    with monkeypatch.context() as mp:
        fired = _eio(mp, kind, path_end, lambda: started)
        with pytest.raises(OSError, match="Input/output error"):
            _run()
        assert fired
    s = T._summary()
    assert "winner_best_effort" not in s and not CANON.exists()
    T._assert_stopped(s, stage)


def test_g5_eio_on_the_archived_sidecar_look_up_stops_the_run(tmp_path, monkeypatch):
    """The look-up after the child's exit: did this family write a sidecar? Round 2 went on and scored it as none."""
    T._baseline(tmp_path, monkeypatch)
    exited = []
    _children(monkeypatch, after=lambda m, kw: exited.append(m))
    with monkeypatch.context() as mp:
        fired = _eio(mp, "stat", f"xgboost/{SC}", lambda: "xgboost" in exited)
        with pytest.raises(OSError, match="Input/output error"):
            _run()
        assert fired
    s = T._summary()
    assert "winner_best_effort" not in s and not CANON.exists()
    T._assert_stopped(s, "archiving the xgboost child's files")


def test_g5_failed_read_of_a_failed_childs_sidecar_is_recorded_not_raised(tmp_path, monkeypatch):
    """A failed family is not scored, so its unreadable sidecar changes no winner: null with the reason, the run goes on."""
    T._baseline(tmp_path, monkeypatch)
    _children(monkeypatch, {"lightgbm": 1})
    with monkeypatch.context() as mp:
        assert _eio(mp, "open", f"lightgbm/{SC}") == []
        assert _run() == 0
    s = T._summary()
    assert s["models"]["lightgbm"]["sidecar_sha256"] is None
    assert "cannot read sidecar" in s["models"]["lightgbm"]["sidecar_sha256_reason"]
    assert s["winner_best_effort"]["model_type"] == "xgboost"
    T._assert_pair()


@pytest.mark.parametrize("rcs, extra", [({m: 1 for m in FAMS}, {}),
                                        ({"catboost": 1}, {"step2_apply": "on", "step2_config": "c"})],
                         ids=["no_winner", "refused"])
def test_g5_eio_never_deletes_the_baseline_model(tmp_path, monkeypatch, rcs, extra):
    """R2 open item 1: one failed look-up made the runner remove the baseline model as "not there before". Every stat of a
    copy of it, or of it, fails once."""
    n = 0
    while True:
        d = tmp_path / str(n)
        d.mkdir()
        body = T._baseline(d, monkeypatch)
        _children(monkeypatch, rcs)
        count = []
        with monkeypatch.context() as mp:
            fired = _eio(mp, "stat", "best_model.pth", lambda: (count.append(1), len(count) == n + 1)[1])
            try:
                rc = _run(**extra)
            except OSError:
                rc = None
        if not fired:
            break
        good = list(Path(RIN).rglob("best_model.pth"))
        assert any(p.read_bytes() == body for p in good), n  # the bytes are somewhere in this run's folders or in place
        if rc is not None or CANON.exists():
            T._assert_pair()
        n += 1
    assert n >= 6


# --- 6: the path variable --------------------------------------------------------------------------------------------

def _optimizer(out):
    o = MPO.AntiOverfitMetaOptimizer.__new__(MPO.AntiOverfitMetaOptimizer)
    o.output_dir, o.logger, o.start_time = str(out), logging.getLogger("b94_held"), datetime(2026, 1, 1)
    o.feature_schema, o.data_context = {"feature_schema_hash": "x"}, {"fingerprint_hash": "y"}
    o.signal_quality = {"prediction_allowed": True, "signal_status": "normal", "signal_confidence": 1.0}
    o.device, o.parent_run_id, o.survivors_file, o.X, o.model_type = "cpu", None, "s.json", [0], "lightgbm"
    o.compare_models, o.best_metrics, o.best_config = False, None, {}
    o._s115_sidecar_records = lambda: {}
    return o


def _write_tree_model(out):
    tr = MPO.MultiModelTrainer.__new__(MPO.MultiModelTrainer)
    tr.device, tr.logger = "cpu", logging.getLogger("b94_held")
    model = SimpleNamespace(save_model=lambda p: Path(p).write_bytes(b"tree"))
    tr.save_model(model, "xgboost", str(out), {}, {"r2": 0.1}, {}, {}, {}, {})


def _write_existing_checkpoint(out):
    (out / "best_model.pth").write_bytes(b"nn")
    _optimizer(out)._save_existing_checkpoint_sidecar(str(out / "best_model.pth"), "neural_net")


def _write_degenerate(out):
    _optimizer(out)._save_degenerate_sidecar()


WRITERS = [_write_tree_model, _write_existing_checkpoint, _write_degenerate]


@pytest.mark.parametrize("child, named, want", [("1", True, "held"), (None, True, "out"), ("", True, "out"),
                                                ("1", False, "out"), (None, False, "out")],
                         ids=["child", "no_child_mark", "empty_child_mark", "child_without_path", "single_run"])
@pytest.mark.parametrize("writer", WRITERS, ids=["tree_model", "existing_checkpoint", "degenerate"])
def test_g6_where_each_writer_puts_the_sidecar(tmp_path, monkeypatch, writer, child, named, want):
    """The path counts only for a process that is marked as a compare child; every other run writes as before."""
    out, held = tmp_path / "out", tmp_path / "held"
    out.mkdir()
    held.mkdir()
    for k, v in ((CHILD, child), (VAR, str(held / SC) if named else None)):
        monkeypatch.delenv(k, raising=False) if v is None else monkeypatch.setenv(k, v)
    writer(out)
    other = {"held": out, "out": held}[want]
    assert "model_type" in json.loads((tmp_path / want / SC).read_text())
    assert not (other / SC).exists()


def test_g6_no_other_code_writes_the_canonical_sidecar():
    """The only file that a Step 5 writer opens for the sidecar is the one _b94_sidecar_path gives."""
    src = Path(MPO.__file__).read_text()
    assert src.count("sidecar_path = _b94_sidecar_path(output_path)") == 3
    assert 'output_path / "best_model.meta.json"' not in src


def test_g6_children_get_their_own_absolute_path(tmp_path, monkeypatch):
    T._baseline(tmp_path, monkeypatch)
    monkeypatch.setenv(VAR, "/somewhere/else.json")  # one inherited from outside is replaced
    got = {}
    _children(monkeypatch, after=lambda m, kw: got.update({m: kw["env"][VAR]}))
    assert _run() == 0
    root = (RIN / "compare_models" / T._summary()["run_id"]).resolve()
    assert got == {m: str(root / m / SC) for m in FAMS}


# --- 7: a child that writes the canonical sidecar anyway -------------------------------------------------------------

@pytest.mark.parametrize("extra", [{}, {"step2_apply": "on", "step2_config": "c"}], ids=["off", "on"])
@pytest.mark.parametrize("rc", [0, 1], ids=["child_ok", "child_failed"])
@pytest.mark.parametrize("family", FAMS)
def test_g7_a_child_that_writes_the_canonical_sidecar_stops_the_run(step5_dir, monkeypatch, family, rc, extra):
    stray = _full_sidecar(family, f"new:{family}".encode(), 0.5)
    _children(monkeypatch, {family: rc}, after=lambda m, kw: m == family and CANON.write_bytes(stray))
    with pytest.raises(RuntimeError, match="was written while"):
        _run(**extra)
    s = T._summary()
    T._assert_stopped(s, f"archiving the {family} child's files")
    assert s["models"][family]["returncode"] == rc
    kept = RIN / "compare_models" / s["run_id"] / family / "unexpected_canonical_sidecar.json"
    assert kept.read_bytes() == stray and not CANON.exists()  # kept as evidence, not where WATCHER and Step 6 look
    first, how, _, six = _resume(monkeypatch, 1)
    assert (first, how) == ("escalate", "reruns") and six.startswith("refuses")


def test_g7_a_run_folder_used_before_is_refused(tmp_path, monkeypatch):
    """Two runs within one second share a run id: the first one's sidecar must not be scored as a child's that wrote none."""
    T._baseline(tmp_path, monkeypatch)
    monkeypatch.setattr(MPO, "_s88_now_utc", lambda: "20260101_000000")
    _children(monkeypatch)
    assert _run() == 0
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: pytest.fail("a child was started"))
    with pytest.raises(RuntimeError, match="is there before the neural_net child has run"):
        _run()


def test_hash_of_the_recorded_sidecar_is_that_of_the_scored_bytes(tmp_path, monkeypatch):
    """Score and sha256 come from one read: a sidecar that changes right after that read is refused at the publication."""
    T._baseline(tmp_path, monkeypatch)
    _children(monkeypatch, winner="catboost")
    real = MPO._b94_read_child_sidecar

    def read(path, written, rc):
        out = real(path, written, rc)
        if Path(path).parent.name == "catboost":
            Path(path).write_bytes(Path(path).read_bytes()[:40])
        return out
    monkeypatch.setattr(MPO, "_b94_read_child_sidecar", read)
    with pytest.raises(RuntimeError, match="not the sidecar this run recorded"):
        _run()
    want = _full_sidecar("catboost", b"new:catboost", 0.9)
    rec = T._summary()["models"]["catboost"]
    assert rec["sidecar_sha256"] == hashlib.sha256(want).hexdigest() and rec["score_best_effort"] == 0.9
    assert not CANON.exists()
