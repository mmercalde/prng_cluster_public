"""s220a: mutants of mine in round 5's lines against every gate of the build (GREEN everywhere = survives).
None is in the builder's list or an earlier attack's. MUT6=<k> runs one.
Run from the repo root: python3 -m pytest -q -s -p no:cacheprovider <this file>"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests"), str(Path(__file__).resolve().parent)]
import test_watcher_b109_loopback as T
from mutcheck2_s187c import run

# (anchor, replacement, what)
OWN = [
    ('self._step1_search_id = None  # only a start from Step 1 deals with it', 'pass', "a hand run on a failed window keeps its search name"),
    ('"watcher": f"{self._lb_writer}:left open"', '"watcher": self._lb_writer', "a window left open stays with the hand run"),
    ('"step3_counted": step3_counted or window.get("step3_counted", False)})\n        self._step1_search_id = None', '"step3_counted": step3_counted or window.get("step3_counted", False)})', "after leaving the window open the run keeps its search name"),
    ('take_over, lb["take_over"] = lb["take_over"], False', 'take_over = lb["take_over"]', "the person's word also holds for later windows of the run"),
    ('if step not in (3, min(window["end_step"], 5)):', 'if step not in (3, 5):', "no survivor count at the end of a shorter window"),
    ('("watcher" not in rec or (own and here))', '("watcher" not in rec or here)', "a proceed of any WATCHER counts as passed"),
    ('if action in ("halt_written", "loopback_skipped_stop") and found:', 'if action == "loopback_skipped_stop" and found:', "a halt does not release a failed window"),
    ('if rec.get("watcher") == found.get("handler"):', 'if True:', "anybody's halt releases a failed window"),
    ('window, (1, 3) if start_step > 3 else (1,), policy)', 'window, (1,), policy)', "a start at 4 or 5 does not count Step 3 before the take-over"),
    ('step3 = start_step > 3 and 3 in window["passed_steps"]', 'step3 = start_step > 3', "Step 3 noted as counted though it never ran for this window"),
    ('**window, **counted, "why": f"Steps 2 to', '**window, "why": f"Steps 2 to', "window_settled has no hashes"),
    ('(errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EFBIG, errno.EIO)', '(errno.ENOSPC,)', "quota, read-only and I/O errors are not called file errors"),
    ('{*getattr(self, "_lb_refused_requests", ()), request_id}', '{request_id}', "only the last refused request is remembered"),
    ('if _lb_hand and decision.recommended_action == "proceed":', 'if _lb_hand:', "the hand check runs also for a failed step"),
    ('if window["before_generation_id"] == lb["before_generation_id"]:\n            if not complete:\n                return None', 'if window["before_generation_id"] == lb["before_generation_id"]:\n            if not complete or passed:\n                return None', "nothing published, complete, steps passed: silent"),
    ('self._loopback_leave_open(window, short, step >= 3)', 'self._loopback_leave_open(window, short, False)', "a short Step 3 found by hand is not remembered"),
]


@pytest.mark.parametrize("k", range(len(OWN)))
def test_own(k, tmp_path, monkeypatch):
    a, b, what = OWN[k]
    assert T.SOURCE.count(a) == 1, (what, T.SOURCE.count(a))
    assert not [m for m in T.MUTANTS if m[1] == a and m[2] == b], "already in the builder's list"
    red = {}
    for g in sorted(T.GATES):
        (tmp_path / g).mkdir()
        with monkeypatch.context() as mp:
            res, _ = run(g, T.mutated(a, b), tmp_path / g, mp)
        if res != "GREEN":
            red[g] = res[:110]
    print(f"\nOWN {k} {what} | red in {red or 'NONE: SURVIVES'}")


def test_control_unchanged_code_is_green(tmp_path, monkeypatch):
    for g in sorted(T.GATES):
        (tmp_path / g).mkdir()
        with monkeypatch.context() as mp:
            assert run(g, T.mutated("# [B109] before its proceed line", "# [B109] before its proceed line "),
                       tmp_path / g, mp)[0] == "GREEN", g


@pytest.mark.parametrize("k", [0, 1, 2])
def test_control_known_red(k, tmp_path, monkeypatch):
    """Three of the builder's own round-5 mutants through this same runner: each must be red."""
    g, a, b = [m for m in T.MUTANTS if m[0] in ("g_hand_run_counts_step3", "g_block_lifted_by_hand",
                                                "g_second_start_during_a_loop_back")][3 * k]
    res, _ = run(g, T.mutated(a, b), tmp_path, monkeypatch)
    print("\nCONTROL", g, res[:120])
    assert res.startswith("RED")
