"""s204a: two tests that stand BESIDE two tests of attack4_s197a.py, which are kept there unchanged and are
red on round 4 by design. The lead and the owner decide between the old and the new expectation.

  kept, red: test_note_of_one_watcher_not_settled_by_another   new: test_second_watcher_is_refused_...
  kept, red: test_passed_by_hand_with_switch_off_is_not_halted new: test_passed_by_hand_with_switch_off_halts_once

Run from the repo root: python3 -m pytest -q -p no:cacheprovider <this file>"""
import json
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests"), str(Path(__file__).resolve().parent)]
import test_watcher_b109_loopback as T
from attack4_s197a import CTX, actions, forked, next_start, passes_, restore, rig, sync  # noqa: F401
from test_watcher_b109_loopback import Rig, on


def test_second_watcher_is_refused_and_the_first_ones_pass_stands(tmp_path, monkeypatch):
    """The old test needs B to run Step 1 beside A, which fix 2 forbids. Here: B runs no step and says so
    in a text, A's window passes, and the next start goes on. (That a line of A cannot settle a note of B
    is gate g_note_settled_only_by_its_writer, which forces both to start in the same moment.)"""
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
    sync(r, [60])

    def b():
        r.restart().run(end=5)
        Path("b").write_text(json.dumps([r.steps, r.halted, r.texts]))
    forked(b)
    steps, halted, texts = json.loads(Path("b").read_text())
    assert steps == [] and not halted and len(texts) == 1 and "START REFUSED" in texts[0]
    go_on.set(); pa.join(60)
    assert len(passes_(r)) == 1 and actions(r)[-1] == "proceed"
    r.child = types.MethodType(Rig.child, r)
    f = next_start(r)
    assert f["children"] == [1, 2, 3, 4, 5] and not f["halted"] and not f["new"], f


def test_passed_by_hand_with_switch_off_halts_once(tmp_path, monkeypatch):
    """With the switch off no line names its writer (off must equal main), so the hand run cannot settle
    the note. The next start with the switch on halts once, with a text, and the one after it runs."""
    r = rig(tmp_path, monkeypatch, [60] * 4, step5=[0] * 4)
    T.stop_in_step(r, 3, "halt_file")
    r.run(end=5)
    r.child = types.MethodType(Rig.child, r)
    pol = tmp_path / "watcher_policies.json"
    text = pol.read_text()
    pol.write_text(json.dumps({"step1_loopback": on(mode="off")}))
    r.restart().run(start=3, end=5)
    pol.write_text(text)
    f = next_start(r)
    assert f["halted"] and f["texts"] == 1 and not f["children"] and not f["new"], f
    f = next_start(r)
    assert not f["halted"] and f["children"] == [1, 2, 3, 4, 5], f
