"""CPU limit probes for overlapping resumes of one checkpoint."""
import multiprocessing
import signal
import sys
from pathlib import Path

import pytest
TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(TESTS / "attack_s393a"))

from test_attack_s393a_merge import _assert_checkpoint_members, _ckpt_ids, _crash, _history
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
def test_two_resumers_until_d4(root, monkeypatch, pause_before_flush):
    """Measured the same on main e170f9b (lead, 2026-12-16, explicit-ID resume).

    Finalizer pause keeps every row. First-flush pause loses the second
    resumer's two rows. d4, row B166, must flip the overlap expectation.
    """
    original = _crash(root, [(A, 8)], "dup")
    study = root.studies[0]
    monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", "dup")
    initial = _snapshot(root, original)
    ctx = multiprocessing.get_context("fork")
    recv, send = ctx.Pipe(duplex=False)
    released = ctx.Event()

    def child():
        recv.close()

        def pause_before_first_flush(*args, **kwargs):
            if not released.is_set():
                send.send("before-flush")
                assert released.wait(75)
            return flush(*args, **kwargs)

        def pause_before_finalizer(*args, **kwargs):
            send.send(("finalizer", _snapshot(root, original)))
            signal.pause()

        flush = wif._flush_npz_incremental
        with root.mp.context() as patch:
            if pause_before_flush:
                patch.setattr(wif, "_flush_npz_incremental", pause_before_first_flush)
            patch.setattr(rf, "finalize_run", pause_before_finalizer)
            root.run([(B, 3)], resume=study, resume_checkpoint="dup")

    first = ctx.Process(target=child)
    first.start()
    send.close()
    try:
        assert recv.poll(60)
        first_event = recv.recv()
        root.run([(C, 2)], resume=study, resume_checkpoint="dup")
        second = _snapshot(root, original)
        if pause_before_flush:
            assert first_event == "before-flush"
            released.set()
            assert recv.poll(60)
            first_event = recv.recv()
        assert first_event[0] == "finalizer"
        after = _snapshot(root, original)
        _assert_checkpoint_members(root, original)
        assert _ckpt_ids(root) == {original}
        assert [_run_record_of(root, study, i)["checkpoint_run_id"] for i in range(3)] == [original] * 3
        assert _history(root) == [(i, checkpoint_step1_run_id(original), 1) for i in range(3)]
        original_rows = {(1, seed) for seed in range(8)}
        first_rows = {(2, seed) for seed in range(100, 103)}
        assert initial == ("row6_consistent_transaction", 1, original_rows)
        assert first_event[1] == ("row6_consistent_transaction", 2, original_rows | first_rows)
        if pause_before_flush:
            second_rows = {(2, 200), (2, 201)}
            assert second == ("row6_consistent_transaction", 2, original_rows | second_rows)
            assert second[2] - after[2] == second_rows
            assert after == first_event[1]
        else:
            second_rows = {(3, 200), (3, 201)}
            assert second == ("row6_consistent_transaction", 3, original_rows | first_rows | second_rows)
            assert after == second
    finally:
        first.kill()
        first.join(10)
        recv.close()
    assert first.exitcode == -signal.SIGKILL
