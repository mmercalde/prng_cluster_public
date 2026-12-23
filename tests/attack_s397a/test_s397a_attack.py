"""s397a attack on B160 fix round 6 (Codex, built on e170f9b). CPU only.

Each test states the tree it is written for. All of these exercise round 6 code
(label selection, resumed ids); none of them can pass on bare e170f9b, which has no
B160 identity (no `utils/step1_run_identity`).
"""
import multiprocessing
import os
import signal
import sqlite3
import stat
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(TESTS / "attack_s393a"))

import test_step1_b123_published_trial_config as d3          # noqa: E402
from test_step1_b123_published_trial_config import (          # noqa: E402,F401
    root, A, A2, B, C, wif, wob, rf)
from test_attack_s393a_merge import (                          # noqa: E402
    _ckpt_ids, _crash, _history, _assert_checkpoint_members)
from utils.step1_run_identity import checkpoint_step1_run_id, new_step1_run_id  # noqa: E402


def _records(root, study, n):
    return [d3._run_record_of(root, study, i)["checkpoint_run_id"] for i in range(n)]


def _ckpt_dir(root, name):
    return root.tmp / "ckpt" / ".s172_checkpoint" / name


def _killed_child(root, trials, patch_target, *, label, **run_kw):
    """Fork a run, stop it at `patch_target` (module, attribute), SIGKILL it."""
    root.legacy_checkpoint = False
    ctx = multiprocessing.get_context("fork")
    ready, notify = ctx.Pipe(duplex=False)

    def child():
        ready.close()
        os.environ["PRNG_CHECKPOINT_RUN_ID"] = label
        mod, attr = patch_target

        def stop(*a, **k):
            notify.send(list(root.studies))
            signal.pause()

        with root.mp.context() as m:
            m.setattr(mod, attr, stop)
            root.run(trials, **run_kw)

    p = ctx.Process(target=child)
    p.start()
    notify.close()
    try:
        assert ready.poll(60), "child never reached the stop point"
        studies = ready.recv()
    finally:
        p.kill()
        p.join(10)
        ready.close()
    assert p.exitcode == -signal.SIGKILL
    return studies


# ---- item 1: a resume of a resumed run (r6: expected to pass)
def test_resume_of_a_resumed_run_keeps_one_id(root, monkeypatch):
    original = _crash(root, [(A, 8)], "rr")
    run_id = checkpoint_step1_run_id(original)
    study = root.studies[0]
    # first resume also dies before publication (raise, no completion mark)
    d3._checkpoint_only(root, [(B, 3)], run_id="rr", resume=study, resume_checkpoint="rr")
    assert not (_ckpt_dir(root, original) / "step1_complete").exists()
    monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", "rr")
    root.run([(C, 2)], resume=study, resume_checkpoint="rr")
    assert _ckpt_ids(root) == {original}
    _assert_checkpoint_members(root, original)
    assert _records(root, study, 3) == [original] * 3
    assert {r[1] for r in _history(root)} == {run_id}


# ---- item 1: a SIGKILL during the first trial, after the run record, before any member
def test_kill_before_first_checkpoint_member_mints_a_fresh_id(root, monkeypatch):
    studies = _killed_child(root, [(A, 8)], (wif, "_flush_npz_incremental"), label="early")
    killed, = _ckpt_ids(root)                    # row binding created the directory
    # only d3's row binding is there; neither checkpoint member was written. [d4, s409a] and the
    # folder's lock file, made when the fresh run took the folder at its start
    assert sorted(p.name for p in _ckpt_dir(root, killed).iterdir()) == [
        "checkpoint.lock", "step1_b123_row_runs"]
    # a finished, unrelated run in a fresh study so a study can be resumed
    monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", "early")
    root.legacy_checkpoint = False
    __import__("time").sleep(1.1)               # studies are named by the second
    root.run([(B, 3)])
    done = _ckpt_ids(root) - {killed}
    done, = done
    assert (_ckpt_dir(root, done) / "step1_complete").exists()
    study = root.studies[-1]
    root.run([(C, 2)], resume=study, resume_checkpoint="early")
    fresh, = _ckpt_ids(root) - {killed, done}
    fresh_id = checkpoint_step1_run_id(fresh)
    assert fresh_id not in (checkpoint_step1_run_id(killed), checkpoint_step1_run_id(done))
    assert d3._run_record_of(root, study, 1)["checkpoint_run_id"] == fresh
    assert _history(root)[-1][1] == fresh_id
    assert len(studies) == 1                     # the killed trial was inside its sieve


# ---- item 2: a finished checkpoint beside an unfinished one of the same name
def test_finished_beside_unfinished_resumes_the_unfinished(root, monkeypatch):
    first = _crash(root, [(A, 8)], "fb")
    s0 = root.studies[0]
    monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", "fb")
    root.run([(B, 2)], resume=s0, resume_checkpoint="fb")          # finishes `first`
    assert (_ckpt_dir(root, first) / "step1_complete").exists()
    second = _crash(root, [(A2, 5)], "fb")
    s1 = root.studies[-1]
    monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", "fb")
    root.run([(C, 2)], resume=s1, resume_checkpoint="fb")
    assert _ckpt_ids(root) == {first, second}
    assert _records(root, s1, 2) == [second, second]


# ---- item 2: a name containing "--step1_", and its prefix
def test_name_containing_step1_and_its_prefix(root, monkeypatch):
    label = "w--" + new_step1_run_id()
    x = _crash(root, [(A, 8)], label)
    assert x.startswith(label + "--")
    s0 = root.studies[0]
    # the prefix "w" must not pick up "w--step1_<a>--step1_<b>"
    monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", "w")
    assert wif._select_checkpoint_run_id("w") == ""
    monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", label)
    root.run([(B, 2)], resume=s0, resume_checkpoint=label)
    assert _ckpt_ids(root) == {x}
    assert _records(root, s0, 2) == [x, x]
    assert {r[1] for r in _history(root)} == {checkpoint_step1_run_id(x)}


# ---- item 2: two processes resuming the same name at once
def test_two_resumers_of_one_label(root, monkeypatch):
    original = _crash(root, [(A, 8)], "dup")
    study = root.studies[0]
    _killed_child(root, [(B, 3)], (rf, "finalize_run"), label="dup",
                  resume=study, resume_checkpoint="dup")
    # After the child dies, one more resume keeps the id.
    monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", "dup")
    root.run([(C, 2)], resume=study, resume_checkpoint="dup")
    assert _ckpt_ids(root) == {original}
    assert _records(root, study, 3) == [original] * 3
    assert {r[1] for r in _history(root)} == {checkpoint_step1_run_id(original)}


def test_second_resumer_is_refused_while_first_finalizes(root, monkeypatch):
    """[d4, row B166; flipped by s409a from
    test_second_resumer_enters_while_first_finalizes_until_d4, which pinned that a second resumer
    entered while the first was paused at finalization (measured on main e170f9b, lead
    2026-12-16).] Closed (owner 2026-12-14 13:58 items 1, 2, 8): the original crashed (its
    process ended); the first resumer (a forked process, paused at finalization) holds the
    folder; the second is refused at once naming the first's pid, with the named B148 cause, is
    not retried, runs no trial and writes nothing in the folder or the study."""
    from utils import checkpoint_folder_lock as lock
    from test_attack_s393a_merge import _bytes
    original = _crash(root, [(A, 8)], "dup2")   # its run ended: no lock held
    study = root.studies[0]
    ctx = multiprocessing.get_context("fork")
    ready, notify = ctx.Pipe(duplex=False)

    def child():
        ready.close()
        os.environ["PRNG_CHECKPOINT_RUN_ID"] = "dup2"
        with root.mp.context() as m:
            m.setattr(rf, "finalize_run", lambda *a, **k: (notify.send(1), signal.pause()))
            root.run([(B, 3)], resume=study, resume_checkpoint="dup2")

    p = ctx.Process(target=child)
    p.start()
    notify.close()
    try:
        assert ready.poll(60)
        ready.recv()
        monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", "dup2")
        before_bytes = _bytes(_ckpt_dir(root, original), root.tmp / "optuna_studies")
        before = root.ordinals.copy()
        with pytest.raises(lock.CheckpointFolderBusyError) as refused:
            root.run([(C, 2)], resume=study, resume_checkpoint="dup2")
        message = str(refused.value)
        assert message.startswith(f"REFUSED B148_CAUSE={lock.B148_CAUSE_CHECKPOINT_FOLDER_BUSY}:")
        assert f"pid {p.pid} is alive with the recorded start time" in message and "it is not retried" in message
        assert root.ordinals == before                   # no trial ran, nothing retried
        assert _bytes(_ckpt_dir(root, original), root.tmp / "optuna_studies") == before_bytes
        assert _ckpt_ids(root) == {original}
        _assert_checkpoint_members(root, original)
        assert _records(root, study, 2) == [original] * 2
        run_id = checkpoint_step1_run_id(original)
        assert _history(root) == [(i, run_id, 1) for i in range(2)]
    finally:
        p.kill()
        p.join(10)
        ready.close()


# ---- item 2: a checkpoint whose files cannot be read (storage failure)
@pytest.mark.parametrize("what", ["members", "directory"])
def test_unreadable_unfinished_checkpoint_fails_closed(root, monkeypatch, what):
    original = _crash(root, [(A, 8)], "ro")
    study = root.studies[0]
    d = _ckpt_dir(root, original)
    targets = [d] if what == "directory" else [p for p in d.iterdir() if p.suffix == ".npz"]
    assert targets
    modes = {t: t.stat().st_mode for t in targets}
    for t in targets:
        t.chmod(0)
    try:
        monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", "ro")
        before = root.ordinals.copy()
        with pytest.raises(Exception):
            root.run([(B, 3)], resume=study, resume_checkpoint="ro")
        assert root.ordinals == before                      # no trial ran
        assert _ckpt_ids(root) == {original}                # no fresh id was minted
    finally:
        for t, m in modes.items():
            t.chmod(stat.S_IMODE(m))


# ---- item 1: Route B never resumes; a fresh Route B id is one id (r6: pass)
def test_route_b_refuses_a_label_resume_before_anything(root, monkeypatch):
    _crash(root, [(A, 8)], "rb")
    study = root.studies[0]
    monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", "rb")
    before = root.ordinals.copy()
    with pytest.raises(wif.CheckpointResumeError, match="n_parallel=2"):
        root.run([(B, 3)], resume=study, resume_checkpoint="rb", n_parallel=2)
    assert root.ordinals == before


# ---- item 3: the cross-study refusal through the label route, and for a finished checkpoint
def test_cross_study_refusal_by_label_writes_nothing(root):
    _crash(root, [(A2, 8)], "xs")
    _crash(root, [(A, 5)], "other")
    d3._assert_cross_study_refusal(root, [(C, 0)], resume=root.studies[-1],
                                   resume_checkpoint="xs")


def test_cross_study_reopen_of_a_finished_checkpoint_keeps_its_mark(root, monkeypatch):
    x = _crash(root, [(A2, 8)], "fin")
    monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", "fin")
    root.run([(B, 2)], resume=root.studies[0], resume_checkpoint="fin")
    assert (_ckpt_dir(root, x) / "step1_complete").exists()
    _crash(root, [(A, 5)], "other")
    d3._assert_cross_study_refusal(root, [(C, 0)], resume=root.studies[-1], resume_checkpoint=x)
    assert (_ckpt_dir(root, x) / "step1_complete").exists()
