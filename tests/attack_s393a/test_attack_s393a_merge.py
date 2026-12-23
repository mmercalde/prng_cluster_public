"""CPU checks for B160 checkpoint identity and d3 study binding."""
import json
import multiprocessing
import signal
import sqlite3
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import test_step1_b123_published_trial_config as d3          # noqa: E402
from test_step1_b123_published_trial_config import (          # noqa: E402,F401
    root, A, A2, B, C, describes, thresholds, wif, rf)
from utils import checkpoint_d6_2 as checkpoint
from utils.step1_run_identity import checkpoint_step1_run_id


def _ckpt_ids(root):
    d = root.tmp / "ckpt" / ".s172_checkpoint"
    return {p.name for p in d.iterdir() if p.is_dir()} if d.is_dir() else set()


def _crash(root, trials, label, *, legacy=False):
    """d3's _checkpoint_only, returning the checkpoint id the run really wrote."""
    before = _ckpt_ids(root)
    root.legacy_checkpoint = legacy
    d3._checkpoint_only(root, trials, run_id=label)
    new = _ckpt_ids(root) - before
    assert len(new) == 1, new
    return new.pop()


def test_hold_same_study_checkpoint_resume_publishes_with_settings(root):
    """Control. Crash on study 0; resume study 0 with its checkpoint: the crashed trial's
    settings come from the settings file (d3), the generation names one run (B160)."""
    x1 = _crash(root, [(A2, 8)], "crashed")
    c = root.run([(C, 0)], resume=root.studies[0], resume_checkpoint=x1)
    describes(c["published_trials"][0], A2, study_name=root.studies[0], trial_number=0,
              score=8.0, settings_source="settings_file", **thresholds(A2))


def test_hold_cross_study_checkpoint_resume_is_refused(root):
    # B160 and the owner's 2026-12-15 20:53 ruling defend the study boundary.
    x1 = _crash(root, [(A2, 8)], "crashed")
    _crash(root, [(A, 5)], "other")
    # A B-only recovery would normally repair the pair and write provenance.
    directory = root.tmp / "ckpt" / checkpoint.CHECKPOINT_DIRNAME / x1
    (directory / checkpoint.MEMBER_A_NAME).unlink()
    d3._assert_cross_study_refusal(root, [(C, 0)], resume=root.studies[-1],
                                   resume_checkpoint=x1)


def test_hold_cross_study_resume_of_a_legacy_checkpoint(root):
    """The legacy skip allows d3 to find settings for a pre-B160 checkpoint."""
    x1 = _crash(root, [(A2, 8)], "crashed", legacy=True)
    assert x1 == "crashed"
    _crash(root, [(A, 5)], "other")
    c = root.run([(C, 0)], resume=root.studies[-1], resume_checkpoint=x1)
    describes(c["published_trials"][0], A2, study_name=root.studies[0], trial_number=0,
              score=8.0, settings_source="settings_file", **thresholds(A2))


def _history(root):
    with sqlite3.connect(root.tmp / "prng_analysis.db") as db:
        return db.execute(
            "SELECT trial_number, run_id, run_id_verified FROM step1_trial_history "
            "ORDER BY trial_number").fetchall()


def _assert_checkpoint_members(root, run_id):
    directory = root.tmp / "ckpt" / checkpoint.CHECKPOINT_DIRNAME / run_id
    for member in (checkpoint.MEMBER_A_NAME, checkpoint.MEMBER_B_NAME):
        with np.load(directory / member, allow_pickle=False) as payload:
            assert payload["run_id"].item() == run_id


@contextmanager
def _paused_checkpoint_writer(root, monkeypatch):
    label = "killed"
    monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", label)
    root.legacy_checkpoint = False
    context = multiprocessing.get_context("fork")
    ready, notify = context.Pipe(duplex=False)

    def child():
        ready.close()

        def wait_for_kill(*args, **kwargs):
            notify.send(root.studies[0])
            signal.pause()

        with root.mp.context() as patch:
            patch.setattr(rf, "finalize_run", wait_for_kill)
            root.run([(A, 8)])

    process = context.Process(target=child)
    process.start()
    notify.close()
    try:
        assert ready.poll(30), "the child did not reach finalization"
        study = ready.recv()
        original, = _ckpt_ids(root)
        run_id = checkpoint_step1_run_id(original)
        assert run_id and original == f"{label}--{run_id}"
        _assert_checkpoint_members(root, original)
        assert d3._run_record_of(root, study)["checkpoint_run_id"] == original
        assert _history(root) == [(0, run_id, 1)]
        yield label, study, original, run_id
    finally:
        process.kill()
        process.join(10)
        ready.close()
    assert process.exitcode == -signal.SIGKILL


def test_resume_is_refused_while_original_writer_finalizes(root, monkeypatch):
    """[d4, row B166; flipped by s409a from
    test_resume_enters_while_original_writer_finalizes_until_d4, which pinned that a resume
    entered while the original writer was alive at finalization (measured on main e170f9b, lead
    2026-12-16).] Closed (owner 2026-12-14 13:58 items 1, 2, 8): the original fresh run (a
    forked process, paused at finalization) holds its folder from its start; the resume by label
    is refused at once, naming it, with the named B148 cause, is not retried, runs no trial and
    writes nothing in the folder or the study."""
    from utils import checkpoint_folder_lock as lock
    with _paused_checkpoint_writer(root, monkeypatch) as (label, study, original, run_id):
        directory = root.tmp / "ckpt" / checkpoint.CHECKPOINT_DIRNAME / original
        before = _bytes(directory, root.tmp / "optuna_studies")
        with pytest.raises(lock.CheckpointFolderBusyError) as refused:
            root.run([(B, 3)], resume=study, resume_checkpoint=label)
        message = str(refused.value)
        assert message.startswith(
            f"REFUSED B148_CAUSE={lock.B148_CAUSE_CHECKPOINT_FOLDER_BUSY}:"), message
        assert "is alive with the recorded start time" in message and "it is not retried" in message
        assert "pid UNKNOWN" not in message
        assert root.ordinals == []                       # no trial ran in this process
        assert _bytes(directory, root.tmp / "optuna_studies") == before
        assert _ckpt_ids(root) == {original}
        _assert_checkpoint_members(root, original)
        assert _history(root) == [(0, run_id, 1)]        # only the original's trial


def _bytes(*folders):
    """sha256 of every file under `folders`; checkpoint.lock by its stat, never opened."""
    import hashlib
    out = {}
    for folder in folders:
        for p in sorted(Path(folder).rglob("*")):
            if not p.is_file():
                continue
            if p.name == "checkpoint.lock":
                st = p.stat()
                out[str(p)] = ("lock", st.st_ino, st.st_size, st.st_mtime_ns)
            else:
                out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def test_killed_process_resumes_with_checkpoint_run_id(root, monkeypatch):
    with _paused_checkpoint_writer(root, monkeypatch) as (label, study, original, run_id):
        pass

    root.run([(B, 3)], resume=study, resume_checkpoint=label)
    assert _ckpt_ids(root) == {original}
    _assert_checkpoint_members(root, original)
    assert d3._run_record_of(root, study, 1)["checkpoint_run_id"] == original
    summary = json.loads((root.tmp / "bidirectional_survivors.json").read_text())
    assert (summary["d6_2_checkpoint_run_id"], summary["run_id"]) == (original, run_id)
    assert _history(root) == [(0, run_id, 1), (1, run_id, 1)]

    # The same label has zero unfinished matches once that run completes.
    root.run([(C, 2)], resume=study, resume_checkpoint=label)
    fresh, = _ckpt_ids(root) - {original}
    fresh_id = checkpoint_step1_run_id(fresh)
    assert fresh_id and fresh_id != run_id
    assert fresh == f"{label}--{fresh_id}"
    _assert_checkpoint_members(root, fresh)
    assert d3._run_record_of(root, study, 2)["checkpoint_run_id"] == fresh
    assert _history(root) == [(0, run_id, 1), (1, run_id, 1), (2, fresh_id, 1)]


def test_label_refuses_two_unfinished_checkpoints(root):
    first = _crash(root, [(A, 8)], "collision")
    second = _crash(root, [(B, 3)], "collision")
    assert first != second
    before = root.ordinals.copy()
    with pytest.raises(wif.CheckpointResumeError, match="multiple unfinished checkpoints") as error:
        root.run([(C, 2)], resume=root.studies[0], resume_checkpoint="collision")
    assert all(run_id in str(error.value) for run_id in (first, second))
    assert root.ordinals == before
    assert _ckpt_ids(root) == {first, second}


def test_label_finds_a_finished_checkpoint_reopened_by_id(root):
    label = "step1_" + "a" * 32  # A configured label may also look like a run ID.
    original = _crash(root, [(A, 8)], label)
    study = root.studies[0]
    root.run([(B, 2)], resume=study, resume_checkpoint=label)
    d3._checkpoint_only(root, [(C, 2)], run_id=label, resume=study,
                        resume_checkpoint=original)
    root.run([(B, 2)], resume=study, resume_checkpoint=label)
    assert _ckpt_ids(root) == {original}
    assert d3._run_record_of(root, study, 3)["checkpoint_run_id"] == original
