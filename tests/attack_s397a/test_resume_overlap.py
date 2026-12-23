"""CPU probes for overlapping resumes of one checkpoint.

[d4, row B166; s409a] test_two_resumers_until_d4 pinned the open overlap (measured on main
e170f9b, lead 2026-12-16): with the first resumer paused before its first flush, the second
resumer's durable rows (2, 200) and (2, 201) were overwritten. d4 flipped it to
test_two_resumers_second_is_refused_and_no_row_is_lost."""
import multiprocessing
import signal
import sys
from pathlib import Path

import pytest
TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(TESTS / "attack_s393a"))

from test_attack_s393a_merge import (_assert_checkpoint_members, _bytes, _ckpt_ids,  # noqa: F401
                                     _crash, _history)
from utils import checkpoint_folder_lock as lock
from test_step1_b123_published_trial_config import A, B, C, _run_record_of, rf, root, wif  # noqa: F401
from utils import checkpoint_d6_2 as ck
from utils.step1_run_identity import checkpoint_step1_run_id


def _snapshot(root, original):
    directory = root.tmp / "ckpt" / ck.CHECKPOINT_DIRNAME / original
    identity, _, _ = ck.read_member(directory / ck.MEMBER_B_NAME)
    outcome = ck.recover_checkpoint(directory, run_id=original,
                                    run_context_digest=identity["run_context_digest"])
    return (outcome.row, outcome.checkpoint_sequence,
            {(r["trial_number"], r["seed"]) for r in outcome.records})


@pytest.mark.parametrize("pause_before_flush", [False, True], ids=["finalizer", "flush"])
def test_two_resumers_second_is_refused_and_no_row_is_lost(root, monkeypatch, pause_before_flush):
    """Closed by d4 (owner 2026-12-14 13:58 items 1, 2, 8). The original crashes (its process
    ends). The first resumer (a forked process) is paused before its first flush ('flush') or at
    finalization ('finalizer'), holding the folder. The second resumer is refused at once,
    naming the first's pid, with the named B148 cause, not retried, runs no trial and writes
    nothing in the folder or the study; recovery reads the checkpoint unchanged.
    Then the first crashes (SIGKILL) and the second is run again (a new run, as the owner would
    start one after the escalation, not a retry by the code). Every durable row ever recovered is
    still recovered at the end. 'flush': the first died before its flush, so the second's rows
    are exactly (2, 200) and (2, 201), and the dead first cannot overwrite them (the loss d4
    closes). 'finalizer': the first's rows (2, 100..102) stay, the second's are (3, 200), (3, 201).
    """
    original = _crash(root, [(A, 8)], "dup")    # its run ended: no lock held
    study = root.studies[0]
    monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", "dup")
    directory = root.tmp / "ckpt" / ck.CHECKPOINT_DIRNAME / original
    initial = _snapshot(root, original)
    ctx = multiprocessing.get_context("fork")
    recv, send = ctx.Pipe(duplex=False)

    def child():
        recv.close()

        def pause_before_first_flush(*args, **kwargs):
            send.send("before-flush")
            signal.pause()

        def pause_before_finalizer(*args, **kwargs):
            send.send(("finalizer", _snapshot(root, original)))
            signal.pause()

        with root.mp.context() as patch:
            if pause_before_flush:
                patch.setattr(wif, "_flush_npz_incremental", pause_before_first_flush)
            patch.setattr(rf, "finalize_run", pause_before_finalizer)
            root.run([(B, 3)], resume=study, resume_checkpoint="dup")

    first = ctx.Process(target=child)
    first.start()
    send.close()
    original_rows = {(1, seed) for seed in range(8)}
    first_rows = {(2, seed) for seed in range(100, 103)}
    try:
        assert recv.poll(60)
        first_event = recv.recv()
        held = first_event[1] if not pause_before_flush else initial
        if pause_before_flush:
            assert first_event == "before-flush"
        else:
            assert first_event[0] == "finalizer"
            assert held == ("row6_consistent_transaction", 2, original_rows | first_rows)
        assert initial == ("row6_consistent_transaction", 1, original_rows)
        before = _bytes(directory, root.tmp / "optuna_studies")
        ordinals = root.ordinals.copy()
        with pytest.raises(lock.CheckpointFolderBusyError) as refused:
            root.run([(C, 2)], resume=study, resume_checkpoint="dup")
        message = str(refused.value)
        assert message.startswith(f"REFUSED B148_CAUSE={lock.B148_CAUSE_CHECKPOINT_FOLDER_BUSY}:")
        assert f"pid {first.pid} is alive with the recorded start time" in message
        assert "it is not retried" in message
        assert root.ordinals == ordinals                   # no trial, no retry
        assert _bytes(directory, root.tmp / "optuna_studies") == before
        assert _snapshot(root, original) == held           # recovery reads it unchanged
    finally:
        first.kill()
        first.join(10)
        recv.close()
    assert first.exitcode == -signal.SIGKILL
    # the first is dead; its lock went with it. The second runs again, as a new run.
    root.run([(C, 2)], resume=study, resume_checkpoint="dup")
    after = _snapshot(root, original)
    _assert_checkpoint_members(root, original)
    assert _ckpt_ids(root) == {original}
    if pause_before_flush:
        second_rows = {(2, 200), (2, 201)}
        assert after == ("row6_consistent_transaction", 2, original_rows | second_rows)
    else:
        second_rows = {(3, 200), (3, 201)}
        assert after == ("row6_consistent_transaction", 3,
                         original_rows | first_rows | second_rows)
    assert initial[2] <= after[2] and held[2] <= after[2]  # no durable row was ever lost
    assert second_rows <= after[2]
