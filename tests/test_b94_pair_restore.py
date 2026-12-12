"""[B94 A1/A2, attack s180a] After a refusal in Step 5 the canonical model file and its sidecar are a matching pair.

A1: compare mode with --step2-apply on and one failed child: models/reinforcement/best_model.* goes back to exactly
    what it was before the run (model files AND sidecar), and the summary records each restored file's sha256.
A2: a refused neural net fit (any refusal after the worker exited 0) leaves the previous best_model.pth and its
    sidecar as they were, as an rc != 0 worker does, and leaves no file of the refused fit.
Q4/Q6 (Team Beta, X-B94-COMPARE R1): a failed child's sidecar leaves models/reinforcement before any checkpoint is put
    back or removed, and every child outcome is on disk before files are put back; a restore error is recorded.
Every child and worker is a stub; CPU only. B94_MPO=<path> runs the tests against another copy (mutant checks).
"""
import errno
import hashlib
import importlib.util
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MPO = _load(os.environ.get("B94_MPO") or (REPO / "meta_prediction_optimizer_anti_overfit.py"), "b94_pair_mpo")

RIN = Path("models") / "reinforcement"
SIDECAR = "best_model.meta.json"
OWN_FILE = {"neural_net": "best_model.pth", "lightgbm": "best_model.txt", "xgboost": "best_model.json",
            "catboost": "best_model.cbm"}
ALL_FILES = ["best_model.cbm", "best_model.pt", "best_model.pth", "best_model.txt", "best_model.json", SIDECAR]


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _sidecar(family, model_bytes, r2=0.1):
    return json.dumps({"model_type": family, "checkpoint_path": f"models/reinforcement/{OWN_FILE[family]}",
                       "training_metrics": {"r2": r2},
                       "step5_identity": {"checkpoint_sha256": _sha(model_bytes)}}).encode()


def _state(d="."):
    return {p.name: p.read_bytes() for p in Path(d).glob("best_model*")}


def _assert_pair():
    """The canonical sidecar names a file that exists and has the sha256 the sidecar recorded."""
    sc = json.loads((RIN / SIDECAR).read_text())
    assert _sha(Path(sc["checkpoint_path"]).read_bytes()) == sc["step5_identity"]["checkpoint_sha256"]


def _child_sidecar(kw):
    """[B94 R2 Q4] Where a compare child writes its sidecar: the file the parent named (its family folder)."""
    assert kw["env"]["S88_COMPARE_MODELS_CHILD"] == "1"
    return Path(kw["env"]["S88_COMPARE_CHILD_SIDECAR"])


def _another_process(monkeypatch, at_stage, family="catboost"):
    """Another process writes its own pair into models/reinforcement when the runner records `at_stage`."""
    real, body = MPO._b94_write_summary, b"another process's fit"

    def write(path, summary, incomplete=None):
        real(path, summary, incomplete=incomplete)
        if incomplete == at_stage:
            (RIN / OWN_FILE[family]).write_bytes(body)
            (RIN / SIDECAR).write_bytes(_sidecar(family, body, 0.7))
    monkeypatch.setattr(MPO, "_b94_write_summary", write)
    return _sidecar(family, body, 0.7)


def _refused_compare(monkeypatch, rcs):
    """Compare run with step2_apply on; each child writes its own family's model file and sidecar."""
    def fake_run(cmd, **kw):
        m = cmd[cmd.index("--model-type") + 1]
        body = f"new:{m}".encode()
        (RIN / OWN_FILE[m]).write_bytes(body)
        _child_sidecar(kw).write_bytes(_sidecar(m, body))
        return subprocess.CompletedProcess(cmd, rcs.get(m, 0))
    monkeypatch.setattr(subprocess, "run", fake_run)
    return MPO._s88_run_compare_models({"survivors": "s.json", "lottery_data": "l.json", "trials": 1,
                                        "step2_apply": "on", "step2_config": "c.json"})


def _summary():
    out = list(Path("diagnostics_outputs").glob("compare_models_summary_S88_*.json"))
    assert len(out) == 1
    return json.loads(out[0].read_text())


# --- A1 ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("failed", ["catboost", "neural_net"], ids=["last_child_fails", "first_child_fails"])
@pytest.mark.parametrize("family", list(OWN_FILE))
def test_a1_refusal_restores_model_and_sidecar_together(tmp_path, monkeypatch, family, failed):
    monkeypatch.chdir(tmp_path)
    RIN.mkdir(parents=True)
    body = f"baseline:{family}".encode()
    (RIN / OWN_FILE[family]).write_bytes(body)
    (RIN / SIDECAR).write_bytes(_sidecar(family, body, 0.42))
    before = _state(RIN)
    _assert_pair()
    assert _refused_compare(monkeypatch, {failed: 1}) == 1
    _assert_pair()
    assert _state(RIN) == before  # nothing of another family is left beside the pair either
    # rule 9: the sha256 of each restored file; null = not there before the run, not there now
    assert _summary()["restored_baseline_sha256"] == {
        fn: (_sha(before[fn]) if fn in before else None) for fn in ALL_FILES}


def test_a1_refusal_without_baseline_leaves_no_model_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    RIN.mkdir(parents=True)
    assert _refused_compare(monkeypatch, {"catboost": 1}) == 1
    assert _state(RIN) == {}
    s = _summary()
    assert s["restored_baseline_sha256"] == {fn: None for fn in ALL_FILES}
    # the successful children's fits are not lost: each is in its family's archive dir
    root = RIN / "compare_models" / s["run_id"]
    for m in ("neural_net", "lightgbm", "xgboost"):
        assert (root / m / OWN_FILE[m]).read_bytes() == f"new:{m}".encode()


def test_a1_restore_that_stops_half_way_leaves_no_sidecar(tmp_path, monkeypatch):
    """Both or neither: if a model file cannot be put back, no sidecar is left to vouch for what is there."""
    monkeypatch.chdir(tmp_path)
    RIN.mkdir(parents=True)
    (RIN / "best_model.pth").write_bytes(b"baseline")
    (RIN / SIDECAR).write_bytes(_sidecar("neural_net", b"baseline"))
    real = shutil.copy2

    def copy2(src, dst, **kw):
        if "baseline_backup" in str(src) and str(src).endswith(".pth"):
            raise OSError("disk full")
        return real(src, dst, **kw)
    monkeypatch.setattr(shutil, "copy2", copy2)
    with pytest.raises(OSError, match="disk full"):
        _refused_compare(monkeypatch, {"catboost": 1})
    assert not (RIN / SIDECAR).exists()


# --- Beta X-B94-COMPARE R1 Q4 (the per-child rollback) and Q6 N1 (the failure record) -----------------------
# The test above stops the later baseline_backup restore; the Q4 tests stop the block that runs right after a failed
# child, which is the same code with step2_apply on and off.

SWITCH = pytest.mark.parametrize("step2_apply", ["off", "on"])


def _compare(monkeypatch, rcs, step2_apply):
    def fake_run(cmd, **kw):
        m = cmd[cmd.index("--model-type") + 1]
        body = f"new:{m}".encode()
        (RIN / OWN_FILE[m]).write_bytes(body)
        _child_sidecar(kw).write_bytes(_sidecar(m, body))
        return subprocess.CompletedProcess(cmd, rcs.get(m, 0))
    monkeypatch.setattr(subprocess, "run", fake_run)
    return MPO._s88_run_compare_models({"survivors": "s.json", "lottery_data": "l.json", "trials": 1,
                                        "step2_apply": step2_apply, "step2_config": "c.json"})


def _baseline(tmp_path, monkeypatch, family="neural_net"):
    monkeypatch.chdir(tmp_path)
    RIN.mkdir(parents=True)
    body = f"baseline:{family}".encode()
    (RIN / OWN_FILE[family]).write_bytes(body)
    (RIN / SIDECAR).write_bytes(_sidecar(family, body, 0.42))
    return body


def _enospc_copy(monkeypatch, from_dir, name, hits, act=None):
    """The copy of <from_dir>/<name> into models/reinforcement writes half the bytes, then the disk is full."""
    real = shutil.copy2

    def copy2(src, dst, **kw):
        src, dst = Path(src), Path(dst)
        if src.parent.name == from_dir and src.name == name and dst.parent == RIN:
            b = src.read_bytes()
            dst.write_bytes(b[:len(b) // 2])
            hits.append((RIN / SIDECAR).exists())
            if act:
                act()
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(src, dst, **kw)
    monkeypatch.setattr(shutil, "copy2", copy2)


def _assert_stopped(s, stage):
    """The record on disk is marked as that of a run that stopped, and says where."""
    assert stage in s["incomplete"]
    assert stage in s["restore_error"]["stage"]


def _assert_failed_child_record(s, family, rc):
    """The failed child's outcome is in the record, and its archived sidecar is the one it wrote."""
    rec = s["models"][family]
    assert rec["returncode"] == rc and rec["failure_cause"].startswith(f"rc {rc}")
    kept = RIN / "compare_models" / s["run_id"] / family / SIDECAR
    assert kept.read_bytes() == _sidecar(family, f"new:{family}".encode())
    assert rec["sidecar_sha256"] == _sha(kept.read_bytes())


@SWITCH
def test_q4_interrupted_just_after_child_rollback_leaves_no_sidecar(tmp_path, monkeypatch, step2_apply):
    body = _baseline(tmp_path, monkeypatch)
    real, calls = shutil.rmtree, []

    def rmtree(p, *a, **kw):
        if Path(p).name == "_b94_pre_child":
            calls.append(p)
            if len(calls) == 2:  # 1st: before the first child starts; 2nd: right after its rollback
                raise KeyboardInterrupt
        return real(p, *a, **kw)
    monkeypatch.setattr(shutil, "rmtree", rmtree)
    with pytest.raises(KeyboardInterrupt):
        _compare(monkeypatch, {"neural_net": 1}, step2_apply)
    assert _state(RIN) == {"best_model.pth": body}  # the old checkpoint is back, no sidecar of the failed child
    s = _summary()
    _assert_failed_child_record(s, "neural_net", 1)
    assert "incomplete" in s


@SWITCH
def test_q4_enospc_during_child_rollback_leaves_no_sidecar(tmp_path, monkeypatch, step2_apply):
    body = _baseline(tmp_path, monkeypatch)
    hits = []
    _enospc_copy(monkeypatch, "_b94_pre_child", "best_model.pth", hits)
    with pytest.raises(OSError, match="No space left"):
        _compare(monkeypatch, {"neural_net": 1}, step2_apply)
    assert hits == [False]  # the sidecar was gone before the first byte of a checkpoint was written
    assert _state(RIN) == {"best_model.pth": body[:len(body) // 2]}  # a partial checkpoint, nothing vouches for it
    s = _summary()
    _assert_failed_child_record(s, "neural_net", 1)
    _assert_stopped(s, "clearing the failed neural_net child's files")
    assert "No space left" in s["restore_error"]["error"]
    assert Path(s["restore_error"]["source_dir"], "best_model.pth").read_bytes() == body  # the good copy is named


@SWITCH
def test_q4_error_while_removing_failed_childs_model_leaves_no_sidecar(tmp_path, monkeypatch, step2_apply):
    """Same block, the other branch: the failed child's file was not there before, so it is removed, not replaced."""
    body = _baseline(tmp_path, monkeypatch)
    real = os.remove

    def remove(p, *a, **kw):
        if Path(p) == RIN / "best_model.txt":
            raise PermissionError("injected")
        return real(p, *a, **kw)
    monkeypatch.setattr(os, "remove", remove)
    with pytest.raises(PermissionError):
        _compare(monkeypatch, {"lightgbm": 2}, step2_apply)
    assert not (RIN / SIDECAR).exists()
    assert (RIN / "best_model.pth").read_bytes() == b"new:neural_net" != body
    s = _summary()
    _assert_failed_child_record(s, "lightgbm", 2)
    assert s["models"]["neural_net"]["returncode"] == 0  # the earlier child's outcome is kept too
    _assert_stopped(s, "clearing the failed lightgbm child's files")


def test_q4_sidecar_of_another_process_is_not_removed_by_the_rollback(tmp_path, monkeypatch):
    """Hash check before the clear: a canonical sidecar that is not archived in this run (no child of this run writes
    there any more, so it is another process's) stops the run and nothing canonical is touched."""
    _baseline(tmp_path, monkeypatch)
    other = _another_process(monkeypatch, "before the neural_net child's files are cleared")
    with pytest.raises(RuntimeError, match="not archived"):
        _compare(monkeypatch, {"neural_net": 1}, "off")
    _assert_pair()  # the other process's own checkpoint and sidecar
    assert (RIN / SIDECAR).read_bytes() == other
    assert (RIN / "best_model.pth").read_bytes() == b"new:neural_net"  # not rolled back
    _assert_stopped(_summary(), "clearing the failed neural_net child's files")


ALL_RC = {"neural_net": 0, "lightgbm": 3, "xgboost": 0, "catboost": 1}


def _assert_all_outcomes(s):
    assert {m: r["returncode"] for m, r in s["models"].items()} == ALL_RC
    for m in ("lightgbm", "catboost"):
        _assert_failed_child_record(s, m, ALL_RC[m])


def test_q6_enospc_in_final_restore_keeps_every_outcome(tmp_path, monkeypatch):
    body = _baseline(tmp_path, monkeypatch)
    hits = []
    _enospc_copy(monkeypatch, "baseline_backup", "best_model.pth", hits)
    with pytest.raises(OSError, match="No space left"):
        _compare(monkeypatch, ALL_RC, "on")
    assert hits == [False] and not (RIN / SIDECAR).exists()
    s = _summary()
    _assert_all_outcomes(s)
    assert s["step2_apply_failed_children"] == {"lightgbm": 3, "catboost": 1}
    assert s["winner_best_effort"] == {"model_type": None, "score": None}
    _assert_stopped(s, "putting the baseline back")
    assert "No space left" in s["restore_error"]["error"]
    assert "best_model.pth" not in s["restored_baseline_sha256"]  # not claimed as put back
    assert Path(s["restore_error"]["source_dir"], "best_model.pth").read_bytes() == body


def test_q6_outcomes_survive_when_the_error_cannot_be_recorded(tmp_path, monkeypatch):
    """The disk stays full: the summary cannot be rewritten either. The record written before the restore is whole."""
    _baseline(tmp_path, monkeypatch)
    real, full = MPO.json.dump, []

    def dump(obj, f, **kw):
        if full:
            f.write("{half")
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(obj, f, **kw)
    monkeypatch.setattr(json, "dump", dump)
    _enospc_copy(monkeypatch, "baseline_backup", "best_model.pth", [], act=lambda: full.append(1))
    with pytest.raises(OSError, match="No space left"):
        _compare(monkeypatch, ALL_RC, "on")
    s = _summary()
    _assert_all_outcomes(s)
    assert s["incomplete"] == "before the baseline is put back" and "restore_error" not in s
    assert not list(Path("diagnostics_outputs").glob("*.tmp"))


@pytest.mark.parametrize("from_dir, rcs, step2_apply", [
    ("_b94_pre_child", {"neural_net": 1}, "off"), ("baseline_backup", ALL_RC, "on")], ids=["child", "final"])
def test_q4_q6_killed_in_a_restore(tmp_path, monkeypatch, from_dir, rcs, step2_apply):
    """A real SIGKILL in the middle of the write: no except block runs, the record is already on disk."""
    body = _baseline(tmp_path, monkeypatch)
    pid = os.fork()
    if pid == 0:
        try:
            _enospc_copy(monkeypatch, from_dir, "best_model.pth", [], act=lambda: os.kill(os.getpid(), signal.SIGKILL))
            _compare(monkeypatch, rcs, step2_apply)
        finally:
            os._exit(99)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == -signal.SIGKILL
    assert not (RIN / SIDECAR).exists()
    assert (RIN / "best_model.pth").read_bytes() == body[:len(body) // 2]
    s = _summary()
    assert "incomplete" in s
    if from_dir == "baseline_backup":
        _assert_all_outcomes(s)
    else:
        _assert_failed_child_record(s, "neural_net", 1)


class _HalfWrite:
    """A file opened for writing: the first write puts half the bytes on disk, then the disk is full."""
    def __init__(self, f):
        self.f = f

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.f.close()

    def write(self, b):
        self.f.write(b[:len(b) // 2])
        self.f.flush()
        raise OSError(errno.ENOSPC, "No space left on device")


def _enospc_publish(monkeypatch, seen):
    """[B94 R2 Q4] The canonical sidecar is written by the parent alone, through a .tmp file: that write runs out of space.
    seen: whether a canonical sidecar was there at that moment."""
    real = open

    def opened(path, mode="r", *a, **k):
        f = real(path, mode, *a, **k)
        if "w" in mode and Path(path) in (RIN / SIDECAR, RIN / (SIDECAR + ".tmp")):
            seen.append((RIN / SIDECAR).exists())
            return _HalfWrite(f)
        return f
    monkeypatch.setattr("builtins.open", opened)


@pytest.mark.parametrize("rcs, stage", [
    ({"catboost": 1}, "putting the winner's (neural_net) files back"),
    ({m: 1 for m in OWN_FILE}, "putting the baseline sidecar back")],
    ids=["winner", "no_winner"])
def test_q6_enospc_in_default_mode_final_copy_keeps_every_outcome(tmp_path, monkeypatch, rcs, stage):
    """The model file of the winner, or the baseline's sidecar, cannot be put back."""
    _baseline(tmp_path, monkeypatch)
    seen = []
    if len(rcs) == 1:
        _enospc_copy(monkeypatch, "neural_net", "best_model.pth", seen)
    else:
        _enospc_publish(monkeypatch, seen)
    with pytest.raises(OSError, match="No space left"):
        _compare(monkeypatch, rcs, "off")
    assert seen == [False] and not list(RIN.glob(SIDECAR + "*"))  # none, whole or cut off; no .tmp either
    s = _summary()
    assert {m: r["returncode"] for m, r in s["models"].items()} == {m: rcs.get(m, 0) for m in OWN_FILE}
    for m in rcs:
        _assert_failed_child_record(s, m, 1)
    _assert_stopped(s, stage)


def test_q6_enospc_while_archiving_keeps_the_childs_exit(tmp_path, monkeypatch):
    """The outcome is on disk before the family's own archive is written. A failed child's archive is the sidecar it wrote
    itself, so the copy that fails here is that of a successful last child's model file."""
    rcs = {"neural_net": 0, "lightgbm": 3, "xgboost": 0, "catboost": 0}
    _baseline(tmp_path, monkeypatch)
    real = shutil.copy2

    def copy2(src, dst, **kw):
        if Path(dst).parent.name == "catboost":
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(src, dst, **kw)
    monkeypatch.setattr(shutil, "copy2", copy2)
    with pytest.raises(OSError, match="No space left"):
        _compare(monkeypatch, rcs, "on")
    s = _summary()
    assert {m: r["returncode"] for m, r in s["models"].items()} == rcs
    assert s["models"]["lightgbm"]["failure_cause"].startswith("rc 3")
    assert not (RIN / SIDECAR).exists()
    _assert_stopped(s, "archiving the catboost child's files")  # [B94 R2 open item 3] now named in the record


@pytest.mark.parametrize("rcs, step2_apply, want_rc", [({}, "off", 0), ({"xgboost": 1}, "off", 0), (ALL_RC, "on", 1)],
                         ids=["all_ok", "one_fails", "refused"])
@pytest.mark.parametrize("early_writes", ["work", "fail"])
def test_q6_completed_run_has_one_final_record(tmp_path, monkeypatch, rcs, step2_apply, want_rc, early_writes):
    """A run that completes leaves one summary without the in-between marks, also when no earlier write worked."""
    _baseline(tmp_path, monkeypatch)
    real, seen = json.dump, []

    def dump(obj, f, **kw):
        seen.append("incomplete" in obj)
        if early_writes == "fail" and "incomplete" in obj:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(obj, f, **kw)
    monkeypatch.setattr(json, "dump", dump)
    assert _compare(monkeypatch, rcs, step2_apply) == want_rc
    assert seen.count(False) == 1 and seen[-1] is False and True in seen
    s = _summary()
    assert "incomplete" not in s and "restore_error" not in s
    assert {m: r["returncode"] for m, r in s["models"].items()} == {m: rcs.get(m, 0) for m in OWN_FILE}
    assert [p.name for p in Path("diagnostics_outputs").iterdir()] == [f"compare_models_summary_{s['run_id']}.json"]


def test_a1_half_way_restore_after_a_successful_last_child_leaves_no_sidecar(tmp_path, monkeypatch):
    """As test_a1_restore_that_stops_half_way, but the failed child is the first one: the canonical sidecar is then the
    successful last child's, which the per-child block does not clear, so the final block has to."""
    body = _baseline(tmp_path, monkeypatch)
    hits = []
    _enospc_copy(monkeypatch, "baseline_backup", "best_model.pth", hits)
    with pytest.raises(OSError, match="No space left"):
        _compare(monkeypatch, {"neural_net": 1}, "on")
    assert hits == [False] and not (RIN / SIDECAR).exists()
    assert (RIN / "best_model.pth").read_bytes() == body[:len(body) // 2]


def test_q6_interruption_inside_the_child_rollback_is_recorded(tmp_path, monkeypatch):
    _baseline(tmp_path, monkeypatch)

    def interrupt():
        raise KeyboardInterrupt
    _enospc_copy(monkeypatch, "_b94_pre_child", "best_model.pth", [], act=interrupt)
    with pytest.raises(KeyboardInterrupt):
        _compare(monkeypatch, {"neural_net": 1}, "off")
    assert not (RIN / SIDECAR).exists()
    s = _summary()
    _assert_failed_child_record(s, "neural_net", 1)
    assert s["restore_error"]["error"].startswith("KeyboardInterrupt")


def test_q6_killed_in_the_winner_copy_keeps_every_outcome(tmp_path, monkeypatch):
    """Switch off, every child succeeded, SIGKILL while the winner's files go back: the last child's score is kept."""
    _baseline(tmp_path, monkeypatch)
    pid = os.fork()
    if pid == 0:
        try:
            _enospc_copy(monkeypatch, "neural_net", "best_model.pth", [],
                         act=lambda: os.kill(os.getpid(), signal.SIGKILL))
            _compare(monkeypatch, {}, "off")
        finally:
            os._exit(99)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == -signal.SIGKILL
    s = _summary()
    assert {m: r.get("score_best_effort") for m, r in s["models"].items()} == {m: 0.1 for m in OWN_FILE}
    assert s["winner_best_effort"]["model_type"] == "neural_net" and "incomplete" in s


def test_q6_last_write_error_is_raised_and_keeps_the_earlier_record(tmp_path, monkeypatch):
    """As before this fix, Step 5 does not report success without its final summary."""
    _baseline(tmp_path, monkeypatch)
    real = json.dump

    def dump(obj, f, **kw):
        if "incomplete" not in obj:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(obj, f, **kw)
    monkeypatch.setattr(json, "dump", dump)
    with pytest.raises(OSError, match="No space left"):
        _compare(monkeypatch, ALL_RC, "on")
    _assert_all_outcomes(_summary())
    assert not list(Path("diagnostics_outputs").glob("*.tmp"))


# --- the winner copy (s214a; found by Alpha, not asked by Beta) ---------------------------------------------
# Before the copy the canonical sidecar is the last child's (catboost here, unless it failed). The winner's model files go
# back first and its sidecar last, so no stop in between leaves a valid sidecar beside a half-written or wrong model.

WINNER = pytest.mark.parametrize("winner", list(OWN_FILE))


def _winner_compare(monkeypatch, winner, step2_apply="off", rcs=None):
    """Every child leaves its own pair; the winner's score is the highest."""
    def fake_run(cmd, **kw):
        m = cmd[cmd.index("--model-type") + 1]
        body = f"new:{m}".encode()
        (RIN / OWN_FILE[m]).write_bytes(body)
        _child_sidecar(kw).write_bytes(_sidecar(m, body, 0.9 if m == winner else 0.1))
        return subprocess.CompletedProcess(cmd, (rcs or {}).get(m, 0))
    monkeypatch.setattr(subprocess, "run", fake_run)
    return MPO._s88_run_compare_models({"survivors": "s.json", "lottery_data": "l.json", "trials": 1,
                                        "step2_apply": step2_apply, "step2_config": "c.json"})


def _assert_stopped_winner_copy(winner, hits):
    """No sidecar at any time during or after the write; the record names the good copies, which are whole."""
    body = f"new:{winner}".encode()
    assert hits == [False]
    assert not (RIN / SIDECAR).exists()
    assert (RIN / OWN_FILE[winner]).read_bytes() == body[:len(body) // 2]
    s = _summary()
    assert s["winner_best_effort"] == {"model_type": winner, "score": 0.9}
    assert {m: r["returncode"] for m, r in s["models"].items()} == {m: 0 for m in OWN_FILE}
    _assert_stopped(s, f"putting the winner's ({winner}) files back")
    good = Path(s["restore_error"]["source_dir"])
    assert (good / OWN_FILE[winner]).read_bytes() == body
    assert (good / SIDECAR).read_bytes() == _sidecar(winner, body, 0.9)
    return s


@SWITCH
@WINNER
def test_winner_copy_enospc_leaves_no_sidecar(tmp_path, monkeypatch, winner, step2_apply):
    _baseline(tmp_path, monkeypatch)
    hits = []
    _enospc_copy(monkeypatch, winner, OWN_FILE[winner], hits)
    with pytest.raises(OSError, match="No space left"):
        _winner_compare(monkeypatch, winner, step2_apply)
    s = _assert_stopped_winner_copy(winner, hits)
    assert "No space left" in s["restore_error"]["error"]


@WINNER
def test_winner_copy_interrupted_leaves_no_sidecar(tmp_path, monkeypatch, winner):
    _baseline(tmp_path, monkeypatch)
    hits = []

    def interrupt():
        raise KeyboardInterrupt
    _enospc_copy(monkeypatch, winner, OWN_FILE[winner], hits, act=interrupt)
    with pytest.raises(KeyboardInterrupt):
        _winner_compare(monkeypatch, winner)
    s = _assert_stopped_winner_copy(winner, hits)
    assert s["restore_error"]["error"].startswith("KeyboardInterrupt")


@WINNER
def test_winner_copy_killed_leaves_no_sidecar(tmp_path, monkeypatch, winner):
    """A real SIGKILL in the middle of the write: no except block runs."""
    _baseline(tmp_path, monkeypatch)
    pid = os.fork()
    if pid == 0:
        try:
            _enospc_copy(monkeypatch, winner, OWN_FILE[winner], [], act=lambda: os.kill(os.getpid(), signal.SIGKILL))
            _winner_compare(monkeypatch, winner)
        finally:
            os._exit(99)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == -signal.SIGKILL
    body = f"new:{winner}".encode()
    assert (RIN / OWN_FILE[winner]).read_bytes() == body[:len(body) // 2]
    assert not (RIN / SIDECAR).exists()
    s = _summary()
    assert s["winner_best_effort"]["model_type"] == winner and "incomplete" in s


BEFORE_FINAL = "before the winner's or the baseline's files are put back"


def test_winner_copy_enospc_on_the_sidecar_leaves_whole_model_and_no_sidecar(tmp_path, monkeypatch):
    """The last write is the one that fails: the model files are whole and no sidecar is there, not even a cut-off one
    (WATCHER would take a cut-off one for a fresh output and not run Step 5 again)."""
    _baseline(tmp_path, monkeypatch)
    seen = []
    _enospc_publish(monkeypatch, seen)
    with pytest.raises(OSError, match="No space left"):
        _winner_compare(monkeypatch, "lightgbm")
    assert seen == [False]
    assert (RIN / "best_model.txt").read_bytes() == b"new:lightgbm"
    assert not list(RIN.glob(SIDECAR + "*"))
    _assert_stopped(_summary(), "putting the winner's (lightgbm) files back")


def test_winner_copy_replaces_another_processs_sidecar(tmp_path, monkeypatch):
    """Unchanged: the winner's sidecar replaces whatever is canonical by then; a mismatch there does not stop the run."""
    _baseline(tmp_path, monkeypatch)
    _another_process(monkeypatch, BEFORE_FINAL)
    assert _winner_compare(monkeypatch, "lightgbm") == 0
    _assert_pair()
    assert json.loads((RIN / SIDECAR).read_text())["model_type"] == "lightgbm"


def test_winner_copy_clears_another_processs_sidecar_before_the_first_model_write(tmp_path, monkeypatch):
    """It would vouch for a half-written model file: another process left its lightgbm pair, then the disk is full while
    the winner's lightgbm file goes over it."""
    _baseline(tmp_path, monkeypatch)
    _another_process(monkeypatch, BEFORE_FINAL, "lightgbm")
    hits = []
    _enospc_copy(monkeypatch, "lightgbm", OWN_FILE["lightgbm"], hits)
    with pytest.raises(OSError, match="No space left"):
        _winner_compare(monkeypatch, "lightgbm")
    _assert_stopped_winner_copy("lightgbm", hits)


def test_refusal_does_not_put_the_baseline_over_another_processs_pair(tmp_path, monkeypatch):
    """--step2-apply on, one child failed: a canonical sidecar that is not archived in this run stops the put-back before
    any file is touched."""
    _baseline(tmp_path, monkeypatch)
    other = _another_process(monkeypatch, "before the baseline is put back", "lightgbm")
    with pytest.raises(RuntimeError, match="not archived"):
        _compare(monkeypatch, {"catboost": 1}, "on")
    _assert_pair()
    assert (RIN / SIDECAR).read_bytes() == other and (RIN / "best_model.pth").read_bytes() == b"new:neural_net"
    _assert_stopped(_summary(), "putting the baseline back")


def test_winner_copy_error_while_clearing_the_sidecar_is_recorded(tmp_path, monkeypatch):
    """If the clear itself fails, no model file has been touched: the pair that another process put there is whole."""
    _baseline(tmp_path, monkeypatch)
    other = _another_process(monkeypatch, BEFORE_FINAL)
    real = os.remove

    def remove(p, *a, **kw):  # the clear before the first child works; only the one after the last child fails
        if Path(p) == RIN / SIDECAR and b'"catboost"' in Path(p).read_bytes():
            raise PermissionError("injected")
        return real(p, *a, **kw)
    monkeypatch.setattr(os, "remove", remove)
    with pytest.raises(PermissionError):
        _winner_compare(monkeypatch, "lightgbm")
    _assert_pair()
    assert (RIN / SIDECAR).read_bytes() == other
    _assert_stopped(_summary(), "putting the winner's (lightgbm) files back")


# --- the gaps the attack s231a found (Beta X-B94-COMPARE R2 Q5: keep these in the regular suite) -----------------

@pytest.mark.parametrize("rc", [1, -9, 3])
@WINNER
def test_gap_enospc_in_every_childs_rollback(tmp_path, monkeypatch, winner, rc):
    """Full disk while the file the failed child overwrote is put back; every family (the last one too), also killed by a
    signal (negative return code)."""
    _baseline(tmp_path, monkeypatch, winner)
    hits = []
    _enospc_copy(monkeypatch, "_b94_pre_child", OWN_FILE[winner], hits)
    with pytest.raises(OSError, match="No space left"):
        _compare(monkeypatch, {winner: rc}, "off")
    assert hits == [False] and not (RIN / SIDECAR).exists()
    _assert_failed_child_record(_summary(), winner, rc)


def test_gap_killed_while_the_record_is_replaced(tmp_path, monkeypatch):
    """A kill at any moment of a later record write leaves the earlier record readable: it is never opened for writing in
    place (the child process below would be killed there)."""
    _baseline(tmp_path, monkeypatch)
    pid = os.fork()
    if pid == 0:
        try:
            real_open, real_copy = open, shutil.copy2

            def opened(path, mode="r", *a, **k):
                f = real_open(path, mode, *a, **k)
                if "w" in mode and str(path).endswith(".json") and "compare_models_summary_S88" in str(path):
                    os.kill(os.getpid(), signal.SIGKILL)
                return f

            def copied(real):
                def f(src, dst, *a, **k):
                    if "compare_models_summary_S88" in str(dst):  # a copy over the record writes it in place too
                        os.kill(os.getpid(), signal.SIGKILL)
                    return real(src, dst, *a, **k)
                return f
            monkeypatch.setattr("builtins.open", opened)
            monkeypatch.setattr(shutil, "copy2", copied(real_copy))
            monkeypatch.setattr(shutil, "copyfile", copied(shutil.copyfile))
            os._exit(_compare(monkeypatch, {}, "off"))
        finally:
            os._exit(99)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0


def test_gap_winner_with_two_model_files(tmp_path, monkeypatch):
    _baseline(tmp_path, monkeypatch)
    real = _sidecar

    def sidecar(m, body, r2=0.1):
        (RIN / "best_model.pt").write_bytes(b"second file of " + m.encode())
        return real(m, body, r2)
    monkeypatch.setitem(globals(), "_sidecar", sidecar)
    _winner_compare(monkeypatch, "lightgbm")
    assert (RIN / "best_model.pt").read_bytes() == b"second file of lightgbm"


@pytest.mark.parametrize("winner_has_sidecar", [True, False])
def test_gap_winner_copy_over_another_process(tmp_path, monkeypatch, winner_has_sidecar):
    """Another process's sidecar is cleared also when the winner has none of its own: it would vouch for the winner's
    model file."""
    _baseline(tmp_path, monkeypatch)
    _another_process(monkeypatch, BEFORE_FINAL, "lightgbm")

    def fake_run(cmd, **kw):
        m = cmd[cmd.index("--model-type") + 1]
        body = f"new:{m}".encode()
        (RIN / OWN_FILE[m]).write_bytes(body)
        if winner_has_sidecar:
            _child_sidecar(kw).write_bytes(_sidecar(m, body, 0.9 if m == "lightgbm" else 0.1))
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert MPO._s88_run_compare_models({"survivors": "s", "lottery_data": "l", "trials": 1}) == 0
    assert (RIN / SIDECAR).exists() == winner_has_sidecar
    if winner_has_sidecar:
        _assert_pair()


@pytest.mark.parametrize("where", ["family", "canonical"])
def test_gap_dangling_sidecar_link(tmp_path, monkeypatch, where):
    """A link to nothing is never written through. family: the last child leaves one as its sidecar; canonical: one was
    there before the run."""
    _baseline(tmp_path, monkeypatch)
    nowhere = tmp_path / "nowhere.json"
    if where == "canonical":
        (RIN / SIDECAR).unlink()
        (RIN / SIDECAR).symlink_to(nowhere)

    def fake_run(cmd, **kw):
        m = cmd[cmd.index("--model-type") + 1]
        body = f"new:{m}".encode()
        (RIN / OWN_FILE[m]).write_bytes(body)
        if m == "catboost" and where == "family":
            _child_sidecar(kw).symlink_to(nowhere)
        else:
            _child_sidecar(kw).write_bytes(_sidecar(m, body, 0.9 if m == "lightgbm" else 0.1))
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert MPO._s88_run_compare_models({"survivors": "s", "lottery_data": "l", "trials": 1}) == 0
    assert not nowhere.exists() and not (RIN / SIDECAR).is_symlink()
    _assert_pair()
    if where == "family":
        assert _summary()["models"]["catboost"]["sidecar_sha256_reason"] == "child exit 0: sidecar is a broken symlink"


def test_regrade_does_not_count_a_stopped_run_as_a_compare_run(tmp_path, monkeypatch):
    """[Beta R2 Q2] training_health_check.py --regrade reads every compare summary in a folder: a stopped run is not a
    compare run there (its winner was never put in place), a finished one still is."""
    import training_health_check as H
    _baseline(tmp_path, monkeypatch)
    with monkeypatch.context() as mp:
        _enospc_copy(mp, "lightgbm", OWN_FILE["lightgbm"], [])
        with pytest.raises(OSError):
            _winner_compare(mp, "lightgbm")
    assert "incomplete" in _summary()
    folder = [str(tmp_path / "diagnostics_outputs")]
    assert H.regrade(folder, H._load_policies())["compare_summaries_found"] == 0
    monkeypatch.setattr(MPO, "_s88_now_utc", lambda: "20991231_000000")
    assert _winner_compare(monkeypatch, "lightgbm") == 0
    assert H.regrade(folder, H._load_policies())["compare_summaries_found"] == 1


@pytest.mark.parametrize("rcs", [{}, {"catboost": 1}], ids=["all_ok", "last_child_failed"])
@pytest.mark.parametrize("winner", ["neural_net", "lightgbm", "xgboost"])
def test_winner_copy_that_completes_leaves_the_winners_pair(tmp_path, monkeypatch, winner, rcs):
    _baseline(tmp_path, monkeypatch)
    assert _winner_compare(monkeypatch, winner, rcs=rcs) == 0
    _assert_pair()
    assert (RIN / SIDECAR).read_bytes() == _sidecar(winner, f"new:{winner}".encode(), 0.9)
    s = _summary()
    assert s["winner_best_effort"] == {"model_type": winner, "score": 0.9}
    assert "restore_error" not in s and "incomplete" not in s


# --- A2 ---------------------------------------------------------------------------------------------------

GOOD = {"r2": 0.25, "train_mse": 1e-6, "val_mse": 1e-6, "normalize_features": True, "use_leaky_relu": True,
        "checkpoint_validated": True, "scaler_shape": [89]}


def _line(drop=(), **over):
    return json.dumps({**{k: v for k, v in GOOD.items() if k not in drop}, **over})


REFUSED = {"r2_missing": _line(drop=["r2"]), "r2_null": _line(r2=None), "r2_nan": _line(r2=float("nan")),
           "no_metrics_line": "", "category_b_missing": _line(drop=["normalize_features"]),
           "scaler_missing": _line(drop=["scaler_shape"])}


def _single_fit(d, monkeypatch, line, rc=0):
    """The single-shot neural_net path (compare mode off) down to the worker, which is a stub."""
    def fake_run(cmd, **kw):
        Path(cmd[cmd.index("--model-output-dir") + 1], "neural_net_trial-1.pth").write_bytes(b"refused-or-new")
        return subprocess.CompletedProcess(cmd, rc, stdout=line + "\n", stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    o = MPO.AntiOverfitMetaOptimizer.__new__(MPO.AntiOverfitMetaOptimizer)
    o.output_dir, o.logger, o.model_type = str(d), logging.getLogger("b94_pair"), "neural_net"
    o.X_train_val, o.y_train_val = np.zeros((10, 2)), np.zeros(10)
    (d / "split.npz").write_bytes(b"")
    o._export_split_npz = lambda *a, **k: str(d / "split.npz")
    saved = []
    o.save_best_model = lambda: saved.append(o.best_checkpoint_path)
    return o, saved


@pytest.fixture
def previous(tmp_path):
    (tmp_path / "best_model.pth").write_bytes(b"previous-good")
    (tmp_path / SIDECAR).write_bytes(_sidecar("neural_net", b"previous-good"))
    return _state(tmp_path)


@pytest.mark.parametrize("case", list(REFUSED))
def test_a2_refused_fit_leaves_previous_model_and_sidecar(tmp_path, monkeypatch, previous, case):
    o, saved = _single_fit(tmp_path, monkeypatch, REFUSED[case])
    with pytest.raises(RuntimeError):
        o._run_single_model()
    assert _state(tmp_path) == previous
    assert saved == []  # no sidecar write is reached
    assert not (tmp_path / "neural_net_trial-1.pth").exists()  # the refused fit's file is not left


def test_a2_control_rc1_leaves_previous(tmp_path, monkeypatch, previous):
    o, saved = _single_fit(tmp_path, monkeypatch, "", rc=1)
    with pytest.raises(RuntimeError):
        o._run_single_model()
    assert _state(tmp_path) == previous and saved == []


def test_a2_control_accepted_fit_replaces_previous(tmp_path, monkeypatch, previous):
    o, saved = _single_fit(tmp_path, monkeypatch, _line())
    o._run_single_model()
    assert (tmp_path / "best_model.pth").read_bytes() == b"refused-or-new"
    assert saved == [str(tmp_path / "best_model.pth")]
    assert not (tmp_path / "neural_net_trial-1.pth").exists()
