"""Regime rerun, the fourth round: s965a's cases. An old file beside the live one that an EARLIER swap left does not
block a failed rerun; one that no journal owns does. A read error behind the seal costs one start and no second seal.
A decision that is no object counts as lost."""
import json
import shutil
import signal
from pathlib import Path

import pytest

from test_practice_loop_item54 import (W, rerun, asked, approve, regime_day, files_of, LIVE_MODEL)


@pytest.mark.parametrize("planted", [None, "models/reinforcement/.best_model.cbm.before"])
def test_q1_earlier_before_file_then_failed_rerun(tmp_path, monkeypatch, capsys, planted):
    with rerun(tmp_path, monkeypatch, 3, step3_code=1) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        if planted:     # what item 26's _copy_beside leaves when its _remove_clone did not run
            shutil.copyfile(game.out / LIVE_MODEL, game.out / planted)
        before = files_of(game)
        capsys.readouterr()
        rc = approve(game, cycle, request)
        said = capsys.readouterr()
        ap = json.loads((cycle / "approval.json").read_text())
        assert files_of(game) == before                      # nothing of this rerun was renamed
        regime_day(game, on=False)
        rcs = [game.run() for _ in range(3)]
        text = capsys.readouterr()
        if planted:
            assert rc == 2 and rcs == [2, 2, 2] and not (cycle / "cycle.json").exists()   # refused for good
        else:
            assert rc == 1 and 0 in rcs


def test_q1_item26_leftover_with_its_journal(tmp_path, monkeypatch, capsys):
    """The leftover as item 26 leaves it: its journal (in the approval store) lists the file in COPIES; its
    _remove_clone did not run. A later rerun fails at Step 3. Package: refused for good. Corrected: the old model seals."""
    from agents import retrain_check as C, watcher_trigger_approval as WA
    with rerun(tmp_path, monkeypatch, 3, step3_code=1) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        store = game.out / WA.DIRECTORY
        store.mkdir(exist_ok=True)
        rows = [{"event": "CLONE", "clone": "x"}, {"event": "COPIES", "files": [[LIVE_MODEL, "0" * 64]]},
                {"event": "PROMOTED", "files": [[LIVE_MODEL, "0" * 64]], "old": [[LIVE_MODEL, "1" * 64]]}]
        (store / "swap-earlier26.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        shutil.copyfile(game.out / LIVE_MODEL, C._beside(game.out, LIVE_MODEL, "before"))
        rc = approve(game, cycle, request)
        regime_day(game, on=False)
        rcs = [game.run() for _ in range(3)]
        state = json.loads((cycle / "cycle.json").read_text())["state"] if (cycle / "cycle.json").exists() else None
        assert rc == 1 and state == W.COMPLETE        # cycle 2; cycle 3 then meets the made-up PROMOTED row


from test_practice_loop_item54 import played


@pytest.mark.parametrize("where,name", [("readback", "pre_seal.json"), ("_terminal", "grade_check.json")])
def test_q1r_read_error_after_the_seal(tmp_path, monkeypatch, capsys, where, name):
    """Switch off, ordinary practice. One read error of `name`, made only inside LoopRunner.<where>, i.e. after
    Step 6 sealed. Does the next start finish the draw with one seal? Are the words true?"""
    with played(tmp_path, monkeypatch, 3) as game:
        real_read, real_fn, left, inside = Path.read_bytes, getattr(W.LoopRunner, where), [1], [False]

        def read_bytes(self):
            if inside[0] and self.name == name and left:
                left.pop()
                raise OSError(5, "Input/output error (made up)", str(self))
            return real_read(self)

        def fn(self, *a, **k):
            inside[0] = True
            try:
                return real_fn(self, *a, **k)
            finally:
                inside[0] = False
        with monkeypatch.context() as m:
            m.setattr(Path, "read_bytes", read_bytes)
            m.setattr(W.LoopRunner, where, fn)
            first = game.run()
        said = capsys.readouterr()
        words = [l for l in (said.out + said.err).splitlines() if "no step was run" in l or "made up" in l]
        rcs = [game.run() for _ in range(3)]
        assert not left and first == 2
        game.once(3)                                 # every draw sealed, graded and released once


from test_practice_loop_item54 import _die, _kill_after_two_renames, _sums

@pytest.mark.parametrize("decision", ["[]", "[{}]"])
def test_a_decision_that_is_no_object_is_a_lost_one(tmp_path, monkeypatch, decision):
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before, at_seal = _sums(game), {}
        game.after_seal[2] = lambda: at_seal.update(_sums(game))
        _kill_after_two_renames(game, cycle, request, monkeypatch)
        (cycle / "decision.json").write_text(decision)
        regime_day(game, on=False)
        assert [game.run() for _ in range(3)] == [0, 0, 0]
        assert at_seal == before
        assert json.loads((cycle / "cycle.json").read_text())["state"] == W.COMPLETE


# ---------------------------------------------------------------- Beta X-M1-REGIME-RERUN R3, Q1 and Q3, and the owner's rule
from test_practice_loop_item54 import WINDOW, _fail_once, no_copy_left


def _second_rerun_killed(game, monkeypatch):
    """Beta R3's sequence: a rerun that went well, then a second one killed after two renames. Its journal, the first
    one's journal, the sums before it and (filled later) at the old model's seal."""
    from agents import retrain_check as C
    assert game.run() == 0
    first, request = asked(game)
    assert approve(game, first, request) == 0
    assert game.run() == 0
    second, request = asked(game)
    before, at_seal = _sums(game), {}
    game.after_seal[len(game.sealed()) + 1] = lambda: at_seal.update(_sums(game))
    _kill_after_two_renames(game, second, request, monkeypatch)
    regime_day(game, on=False)
    return second, *(C._journal(c, f"regime-{c.name}") for c in (second, first)), before, at_seal


def _finished(game, cycle, before, at_seal):
    assert (game.run(), game.run()) == (0, 0)
    game.once(5)
    no_copy_left(game)
    assert at_seal == before and json.loads((cycle / "cycle.json").read_text())["state"] == W.COMPLETE


@pytest.mark.parametrize("damage", ["journal gone", "COPIES line torn"])
def test_r3_q1_a_second_rerun_without_its_own_list(tmp_path, monkeypatch, capsys, damage):
    """The first rerun's journal lists the same names and ended in REMOVED: it owns none of the later old files. Refused,
    nothing put back, no PUT_BACK line, no seal; with the journal back every file is back and the old model seals."""
    with rerun(tmp_path, monkeypatch, 5, pause=1) as game:
        second, journal, _, before, at_seal = _second_rerun_killed(game, monkeypatch)
        killed, sealed, kept = _sums(game), len(game.sealed()), journal.read_bytes()
        if damage == "journal gone":
            journal.unlink()
        else:
            journal.write_bytes(b"\n".join(x[:30] if b'"COPIES"' in x else x for x in kept.split(b"\n")))
        capsys.readouterr()
        assert (game.run(), game.run()) == (2, 2)
        said = capsys.readouterr()
        assert "no COPIES line" in said.out + said.err
        assert _sums(game) == killed != before and len(game.sealed()) == sealed
        assert "PUT_BACK" not in [row.get("event") for row in W.read_jsonl(journal)]
        assert not (second / "cycle.json").exists()
        journal.write_bytes(kept)
        _finished(game, second, before, at_seal)


def test_r3_q3_an_earlier_journal_is_not_read_when_the_own_list_is_there(tmp_path, monkeypatch):
    with rerun(tmp_path, monkeypatch, 5, pause=1) as game:
        second, _, earlier, before, at_seal = _second_rerun_killed(game, monkeypatch)
        left = _fail_once(monkeypatch, earlier, times=9)
        _finished(game, second, before, at_seal)
        assert len(left) == 9


INTERRUPTED = "not_due (rerun interrupted before seal)"


def test_a_read_error_before_the_put_back_is_not_told_as_put_back(tmp_path, monkeypatch):
    """[Beta R4 Q2] One read error on the swap journal: new files are still live, and the approval says only that the rerun
    was interrupted; the next start puts them back."""
    from agents import retrain_check as C
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before, at_seal, journal = _sums(game), {}, C._journal(cycle, f"regime-{cycle.name}")
        game.after_seal[2] = lambda: at_seal.update(_sums(game))
        _kill_after_two_renames(game, cycle, request, monkeypatch)
        regime_day(game, on=False)
        left = _fail_once(monkeypatch, journal)
        assert game.run() == 2 and not left and _sums(game) != before
        assert json.loads((cycle / "approval.json").read_text())["cooldown"] == INTERRUPTED
        assert "PUT_BACK" not in [row["event"] for row in W.read_jsonl(journal)]
        assert (game.run(), game.run()) == (0, 0)
        game.once(3)
        assert at_seal == before


# a file that was there before the rerun, one that was not, and [Beta R4 Q2] a kill behind the new checkpoint
@pytest.mark.parametrize("name,late", [(LIVE_MODEL, False), (WINDOW, False), (LIVE_MODEL, True)])
def test_put_back_is_written_only_when_every_file_is_the_old_one(tmp_path, monkeypatch, capsys, name, late):
    """[owner 2026-12-29, 6:37 AM] Someone wrote another model file after the kill: it is left alone, and nothing says that
    the old files are back until it is the old one again."""
    from agents import retrain_check as C
    with rerun(tmp_path, monkeypatch, 3) as game:
        assert game.run() == 0
        cycle, request = asked(game)
        before, at_seal = _sums(game), {}
        old = (game.out / name).read_bytes() if before[name] else None
        game.after_seal[2] = lambda: at_seal.update(_sums(game))
        if late:
            with monkeypatch.context() as child:
                child.setattr(W, "checkpoint_from_step5", lambda *a, real=W.checkpoint_from_step5, **k: (
                    real(*a, **k), _die()))
                assert approve(game, cycle, request, fork=True) == -signal.SIGKILL
        else:
            _kill_after_two_renames(game, cycle, request, monkeypatch)
        (game.out / name).write_text("made by hand")
        regime_day(game, on=False)
        capsys.readouterr()
        assert (game.run(), game.run()) == (2, 2)
        said = capsys.readouterr()
        assert f"not the old file again: {name}, " + (f"its old sha256 is {before[name]}" if old else
                                                     "there was none before, remove it") in said.out + said.err
        assert "restoration is incomplete; the checkpoint has not yet been checked" in said.out + said.err
        assert "old one again" not in said.out + said.err
        assert json.loads((cycle / "approval.json").read_text())["cooldown"] == INTERRUPTED
        now = _sums(game)
        assert len([n for n in before if now[n] != before[n]]) == 1 + late  # late: the checkpoint is still the rerun's
        assert "nothing was written" not in said.out + said.err
        assert (game.out / name).read_text() == "made by hand" and len(game.sealed()) == 1
        journal = C._journal(cycle, f"regime-{cycle.name}")
        assert "PUT_BACK" not in [row["event"] for row in W.read_jsonl(journal)]
        (game.out / name).write_bytes(old) if old else (game.out / name).unlink()
        assert (game.run(), game.run()) == (0, 0)
        game.once(3)
        no_copy_left(game)
        assert at_seal == before
        assert [row["event"] for row in W.read_jsonl(journal)].count("PUT_BACK") == 1
