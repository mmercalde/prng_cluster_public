"""[s231a attack 3] Attack cases on the B94 round 2 package. Stub children, CPU only, no hit-rate measurement.

Run: python -m pytest docs/drafts/step5_b94_20261210/test_s231a_attack3.py   (B94_MPO=<path> for another copy)
Each test asserts the wanted behaviour. test_gap_* are the cases that notice the mutants the package's suites miss.
"""
import errno
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(os.environ["S272_REPO"])
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import test_b94_pair_restore as T  # noqa: E402  the package's own helpers and code under test

MPO, RIN, SC, OWN = T.MPO, T.RIN, T.SIDECAR, T.OWN_FILE
FAMS = list(OWN)


def pair_ok():
    """No valid sidecar, or one that describes the model file beside it."""
    p = RIN / SC
    if not p.exists():
        return True
    try:
        s = json.loads(p.read_text())
    except ValueError:
        return True
    f = Path(s["checkpoint_path"])
    return f.exists() and T._sha(f.read_bytes()) == s["step5_identity"]["checkpoint_sha256"]


# --- gaps in the package's tests (mutants Q4-1, Q4-2, Q4-3, Q6-4, WC-2, WC-5 of mutate_s231a.py) ------------

@pytest.mark.parametrize("rc", [1, -9, 3])
@pytest.mark.parametrize("failed", FAMS)
def test_gap_enospc_in_every_childs_rollback(tmp_path, monkeypatch, failed, rc):
    """Full disk while the file the failed child overwrote is put back; every family, also killed by a signal."""
    T._baseline(tmp_path, monkeypatch, failed)
    hits = []
    T._enospc_copy(monkeypatch, "_b94_pre_child", OWN[failed], hits)
    with pytest.raises(OSError, match="No space left"):
        T._compare(monkeypatch, {failed: rc}, "off")
    assert hits == [False] and not (RIN / SC).exists()
    T._assert_failed_child_record(T._summary(), failed, rc)


def test_gap_killed_while_the_record_is_replaced(tmp_path, monkeypatch):
    """A kill at any moment of a later record write leaves the earlier record readable."""
    T._baseline(tmp_path, monkeypatch)
    pid = os.fork()
    if pid == 0:
        real_open = open

        def opened(path, mode="r", *a, **k):
            f = real_open(path, mode, *a, **k)
            if "w" in mode and str(path).endswith(".json") and "compare_models_summary_S88" in str(path):
                os.kill(os.getpid(), signal.SIGKILL)  # the record itself was just truncated
            return f
        monkeypatch.setattr("builtins.open", opened)
        T._compare(monkeypatch, {}, "off")
        os._exit(0)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0  # the record is never opened for writing in place


def test_gap_winner_with_two_model_files(tmp_path, monkeypatch):
    T._baseline(tmp_path, monkeypatch)
    real = T._sidecar

    def sidecar(m, body, r2=0.1):
        (RIN / "best_model.pt").write_bytes(b"second file of " + m.encode())
        return real(m, body, r2)
    monkeypatch.setattr(T, "_sidecar", sidecar)
    T._winner_compare(monkeypatch, "lightgbm")
    assert (RIN / "best_model.pt").read_bytes() == b"second file of lightgbm"


def test_gap_dangling_sidecar_link_of_the_last_child(tmp_path, monkeypatch):
    """The last child leaves its sidecar as a link to nothing: the winner's sidecar must not be written through it."""
    T._baseline(tmp_path, monkeypatch)
    real = MPO._s88_safe_mkdir

    def fake_run(cmd, **kw):
        m = cmd[cmd.index("--model-type") + 1]
        body = f"new:{m}".encode()
        (RIN / OWN[m]).write_bytes(body)
        if m == "catboost":
            T._child_sidecar(kw).symlink_to(tmp_path / "nowhere.json")
        else:
            T._child_sidecar(kw).write_bytes(T._sidecar(m, body, 0.9 if m == "lightgbm" else 0.1))
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert MPO._s88_run_compare_models({"survivors": "s", "lottery_data": "l", "trials": 1}) == 0
    assert real and not (tmp_path / "nowhere.json").exists() and not (RIN / SC).is_symlink()
    T._assert_pair()


# --- a really full disk (tmpfs of 256 kB in a private mount namespace), not an injected error ----------------

FULL = r'''
import importlib.util, json, os, subprocess, sys, shutil, hashlib
from pathlib import Path
code, fs, which = sys.argv[1], sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location("m", code); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
os.chdir(fs); RIN = Path("models/reinforcement"); RIN.mkdir(parents=True)
OWN = {"neural_net": "best_model.pth", "lightgbm": "best_model.txt", "xgboost": "best_model.json", "catboost": "best_model.cbm"}
def put(m, body, r2, side=None):
    (RIN / OWN[m]).write_bytes(body)
    Path(side or RIN / "best_model.meta.json").write_text(json.dumps({"model_type": m, "checkpoint_path": str(RIN / OWN[m]),
        "training_metrics": {"r2": r2}, "step5_identity": {"checkpoint_sha256": hashlib.sha256(body).hexdigest()}}))
put("neural_net", b"B" * 60000, 0.5)
def fill():
    with open("filler", "wb", buffering=0) as f:
        try:
            while True: f.write(b"x" * 4096)
        except OSError: pass
def fake(cmd, **k):
    m = cmd[cmd.index("--model-type") + 1]
    if which == "rollback" and m == "neural_net":
        put(m, b"n", 0.1, k["env"]["S88_COMPARE_CHILD_SIDECAR"])            # a small file over the 60 kB baseline, then the disk fills up before it is put back
        real = M._r19_clear_canonical_sidecar
        def clear(*a): real(*a); fill()
        M._r19_clear_canonical_sidecar = clear
        return subprocess.CompletedProcess(cmd, 1)
    put(m, (b"w" * 30000 if m == "neural_net" else b"s"), 0.9 if m == "neural_net" else 0.1, k["env"]["S88_COMPARE_CHILD_SIDECAR"])
    if which == "winner" and m == "catboost":
        (RIN / "best_model.pth").write_bytes(b"tiny")   # a later family wrote a small file at the winner's path
        real_w = M._b94_write_summary
        def w(*a, **k):
            real_w(*a, **k)
            if "winner's" in (k.get("incomplete") or ""): fill()
        M._b94_write_summary = w
    return subprocess.CompletedProcess(cmd, 0)
subprocess.run = fake
try:
    print("RC", M._s88_run_compare_models({"survivors": "s", "lottery_data": "l", "trials": 1}), file=sys.stderr)
except OSError as e:
    print("RAISED", e.errno, file=sys.stderr)
s = json.loads(next(Path("diagnostics_outputs").glob("compare*S88*.json")).read_text())
print(json.dumps({"sidecar": (RIN / "best_model.meta.json").exists(), "pth": (RIN / "best_model.pth").stat().st_size,
                  "models": {m: r["returncode"] for m, r in s["models"].items()}, "incomplete": s.get("incomplete"),
                  "restore_error": s.get("restore_error")}), file=sys.stderr)
'''


@pytest.mark.parametrize("which, models", [("rollback", {"neural_net": 1}), ("winner", dict.fromkeys(FAMS, 0))])
def test_really_full_disk(tmp_path, which, models):
    (tmp_path / "fs").mkdir()
    (tmp_path / "run.py").write_text(FULL)
    cmd = (f"mount -t tmpfs -o size=280k tmpfs {tmp_path}/fs && {sys.executable} -B {tmp_path}/run.py {MPO.__file__} "
           f"{tmp_path}/fs {which}")
    p = subprocess.run(["unshare", "-Urm", "sh", "-c", cmd], capture_output=True, text=True, cwd=REPO,
                       env={**os.environ, "PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": ""})
    if "unshare" in p.stderr[:40] or "mount:" in p.stderr[:200]:
        pytest.skip("no private mount here")
    print(p.stderr[-900:])
    assert f"RAISED {errno.ENOSPC}" in p.stderr
    r = json.loads(p.stderr.strip().splitlines()[-1])
    assert not r["sidecar"] and r["models"] == models and r["incomplete"]


# --- does anything take the early record for a finished one? --------------------------------------------------

def test_regrade_does_not_count_a_stopped_run_as_a_compare_run(tmp_path, monkeypatch):
    """training_health_check.py --regrade reads every compare summary in a folder, not only the _latest one."""
    import training_health_check as H
    T._baseline(tmp_path, monkeypatch)
    T._enospc_copy(monkeypatch, "lightgbm", OWN["lightgbm"], [])
    with pytest.raises(OSError):
        T._winner_compare(monkeypatch, "lightgbm")
    assert "incomplete" in T._summary()
    out = H.regrade([str(tmp_path / "diagnostics_outputs")], H._load_policies())
    assert out["compare_summaries_found"] == 0


def test_stopped_run_leaves_the_winner_pointer_alone(tmp_path, monkeypatch):
    """Level full: the health check reads only compare_models_summary_latest.json; a stopped run must not write it."""
    T._baseline(tmp_path, monkeypatch)
    T._enospc_copy(monkeypatch, "lightgbm", OWN["lightgbm"], [])
    real = MPO._s88_run_compare_models
    monkeypatch.setattr(MPO, "_s88_run_compare_models", lambda a: real({**a, "enable_diagnostics": True, "diagnostics_level": "full",
                                                                        "diagnostics_options": {"level": "full", "run_id": "r"}}))
    with pytest.raises(OSError):
        T._winner_compare(monkeypatch, "lightgbm")
    assert not Path("diagnostics_outputs/compare_models_summary_latest.json").exists()


# --- the winner copy does not refuse --------------------------------------------------------------------------

def _late_writer(monkeypatch, winner_has_sidecar):
    """After the last child's files were archived, another process writes its own pair into models/reinforcement."""
    real = MPO._s88_copy_if_exists  # the hook also works on the round 1 code and on main
    body = b"another process's fit"

    def copy_if(src, dst):
        out = real(src, dst)
        if Path(dst).parent.name == "catboost" and Path(dst).name == "best_model.json":  # last file archived
            (RIN / OWN["catboost"]).write_bytes(body)
            (RIN / SC).write_bytes(T._sidecar("catboost", body, 0.7))
        return out
    monkeypatch.setattr(MPO, "_s88_copy_if_exists", copy_if)

    def fake_run(cmd, **kw):
        m = cmd[cmd.index("--model-type") + 1]
        b = f"new:{m}".encode()
        (RIN / OWN[m]).write_bytes(b)
        if winner_has_sidecar:
            T._child_sidecar(kw).write_bytes(T._sidecar(m, b, 0.9 if m == "lightgbm" else 0.1))
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(subprocess, "run", fake_run)
    return MPO._s88_run_compare_models({"survivors": "s", "lottery_data": "l", "trials": 1})


@pytest.mark.parametrize("winner_has_sidecar", [True, False])
def test_winner_copy_over_another_process_leaves_no_wrong_pair(tmp_path, monkeypatch, winner_has_sidecar):
    T._baseline(tmp_path, monkeypatch)
    assert _late_writer(monkeypatch, winner_has_sidecar) == 0
    assert pair_ok()
    assert (RIN / SC).exists() == winner_has_sidecar


def test_winner_copy_does_not_lose_the_other_process_sidecar(tmp_path, monkeypatch):
    """What not refusing costs: bytes that are archived nowhere are gone (asserted as wanted, so RED = lost)."""
    T._baseline(tmp_path, monkeypatch)
    _late_writer(monkeypatch, True)
    want = T._sidecar("catboost", b"another process's fit", 0.7)
    assert any(p.read_bytes() == want for p in tmp_path.rglob("*.json"))


@pytest.mark.parametrize("damage", ["cut", "one_char"])
def test_winner_copy_with_the_winners_own_archive_damaged(tmp_path, monkeypatch, damage):
    """The winner is the last child and its archived sidecar is damaged after it was scored: the good copy is the
    canonical one, which is then removed. Wanted: no valid sidecar that describes another model."""
    T._baseline(tmp_path, monkeypatch)
    real = MPO._b94_read_child_sidecar

    def after_scoring(archived, ok, rc):
        out = real(archived, ok, rc)
        p = Path(archived)
        if p.parent.name == "catboost":
            b = p.read_bytes()
            p.write_bytes(b[:40] if damage == "cut" else b.replace(b'checkpoint_sha256": "', b'checkpoint_sha256": "0'))
        return out
    monkeypatch.setattr(MPO, "_b94_read_child_sidecar", after_scoring)
    with pytest.raises(RuntimeError):
        T._winner_compare(monkeypatch, "catboost")
    assert pair_ok() and not (RIN / SC).exists()


# --- the rerun after a stop ----------------------------------------------------------------------------------

@pytest.mark.parametrize("step2_apply", ["off", "on"])
def test_rerun_after_a_stopped_rollback(tmp_path, monkeypatch, step2_apply):
    """WATCHER may run Step 5 again: the second run takes the half-written file as its baseline. Wanted: still no valid
    sidecar beside it, and the first run's folder still holds the good bytes."""
    body = T._baseline(tmp_path, monkeypatch)
    with monkeypatch.context() as mp:
        T._enospc_copy(mp, "_b94_pre_child", "best_model.pth", [])
        with pytest.raises(OSError):
            T._compare(mp, {"neural_net": 1}, step2_apply)
    half = (RIN / "best_model.pth").read_bytes()
    assert half != body
    monkeypatch.setattr(MPO, "_s88_now_utc", lambda: "20991231_000000")  # a later run id
    T._compare(monkeypatch, dict.fromkeys(FAMS, 1), step2_apply)
    assert pair_ok() and not (RIN / SC).exists()
    assert (RIN / "best_model.pth").read_bytes() == half  # what is left in place, stated in the report
    good = [p for p in (RIN / "compare_models").rglob("best_model.pth") if p.read_bytes() == body]
    assert good


# --- the items that stay open, as they are on this package ------------------------------------------------------

def test_open_q8_a3_only_family_with_nan_score_is_not_winner(tmp_path, monkeypatch):
    T._baseline(tmp_path, monkeypatch)

    def fake_run(cmd, **kw):
        m = cmd[cmd.index("--model-type") + 1]
        b = f"new:{m}".encode()
        (RIN / OWN[m]).write_bytes(b)
        T._child_sidecar(kw).write_bytes(T._sidecar(m, b, float("nan")))
        return subprocess.CompletedProcess(cmd, 0 if m == "lightgbm" else 1)
    monkeypatch.setattr(subprocess, "run", fake_run)
    MPO._s88_run_compare_models({"survivors": "s", "lottery_data": "l", "trials": 1})
    assert T._summary()["winner_best_effort"]["model_type"] is None


@pytest.mark.parametrize("folder", ["_b94_pre_child", "lightgbm", "baseline_backup"])
def test_open_n2_silent_wrong_copy(tmp_path, monkeypatch, folder):
    """A copy that puts back other bytes without an error. Wanted: no valid sidecar beside them."""
    T._baseline(tmp_path, monkeypatch, "lightgbm")
    real = shutil.copy2

    def copy2(src, dst, **kw):
        out = real(src, dst, **kw)
        if Path(src).parent.name == folder and Path(dst) == RIN / "best_model.txt":
            Path(dst).write_bytes(b"wrong bytes")
        return out
    monkeypatch.setattr(shutil, "copy2", copy2)
    if folder == "lightgbm":
        T._winner_compare(monkeypatch, "lightgbm")
    elif folder == "baseline_backup":
        T._compare(monkeypatch, {"catboost": 1}, "on")
    else:
        T._compare(monkeypatch, dict.fromkeys(FAMS, 1), "off")
    assert pair_ok()


def test_open_n3_failed_child_leaves_the_model_as_a_link(tmp_path, monkeypatch):
    """A failed child replaced best_model.pth by a link to its own file. Wanted: its own file is not overwritten."""
    T._baseline(tmp_path, monkeypatch)
    mine = tmp_path / "childs_own.pth"

    def fake_run(cmd, **kw):
        m = cmd[cmd.index("--model-type") + 1]
        if m == "neural_net":
            mine.write_bytes(b"child")
            (RIN / "best_model.pth").unlink()
            (RIN / "best_model.pth").symlink_to(mine)
        return subprocess.CompletedProcess(cmd, 1)
    monkeypatch.setattr(subprocess, "run", fake_run)
    MPO._s88_run_compare_models({"survivors": "s", "lottery_data": "l", "trials": 1})
    assert pair_ok() and mine.read_bytes() == b"child"
