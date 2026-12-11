"""s211a: mutants of mine in round 4's code against every gate of the build (GREEN everywhere = survives).
None is in the builder's list. Run from the repo root: python3 -m pytest -q -s -p no:cacheprovider <this file>"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests"), str(Path(__file__).resolve().parent)]
import test_watcher_b109_loopback as T
from mutcheck2_s187c import run

# (gate aimed at, anchor, replacement, what)
OWN = [
    ("g_hand_run_does_not_need_the_take_over", 'if window["watcher"] != self._lb_writer:\n            self._log_window', 'if True:\n            self._log_window', "a WATCHER takes over its own note too"),
    ("g_zombie_is_dead", 'if stat[0] in "ZX" else', 'if stat[0] in "ZXT" else', "a suspended WATCHER counts as dead"),
    ("g_note_after_a_cut_line", 'decision_record.setdefault("watcher", self._lb_writer)', 'decision_record["watcher"] = decision_record.get("watcher") or "0:0"', "lines without a note do not name their writer"),
    ("g_dead_watchers_window_halts_once", '"window_kept": window_kept or', '"window_kept": True or', "no halt ever settles a window"),
    ("g_halt_that_keeps_the_window", 'found = None if own and not rec["window_kept"] else found', 'found = None if own else found', "window_kept is not read"),
    ("g_recorded_pass_settles", 'rec["new_search_id"] == search_id\n', 'True\n', "a pass of another search settles this one"),
    ("g_start_beside_a_live_watcher", '"action": "start_refused"', '"action": "halt_written", "window_kept": False', "a refusal is logged as a halt"),
    ("g_continued_by_hand", "self._step1_search_id = sel.search.search_id\n            self._loopback_take_over", "self._loopback_take_over", "the hand run does not know the search"),
    ("g_unwritable_files_are_told", "if self._lb_writer:  # [B109] a full disk", "if _lb:  # [B109] a full disk", "a full disk in a run from Step 2 on is silent"),
    ("g_unwritable_files_are_told", 'self.kill_switch.create_halt_file(f"Stopped at step', '(lambda x: None)(f"Stopped at step', "no halt file on a full disk"),
    ("g_unwritable_files_are_told", 'there = "pipeline HALTED (halt file written)" if os.path.exists(halt)', 'there = "pipeline HALTED (halt file written)" if True', "the text says halted though it is not"),
    ("", "self._lb_writer = _lb_on and _loopback_process(os.getpid())", "self._lb_writer = (_lb_on if start_step <= 1 else None) and _loopback_process(os.getpid())", "a run from Step 2 on does not name itself"),
    ("", "if not window or start_step > min(", "if not window or not sel.search or start_step >= min(", "a hand run AT the window's last step does not take it over"),
    ("", "refused = rec[\"watcher\"]", "refused = rec.get('watcher') or owner", "refusal's writer not required"),
    ("", "_lb = _lb_policy and {", "_lb = (None if getattr(self, '_daemon_state', None) else _lb_policy) and {", "the switch does nothing inside a daemon"),
]


@pytest.mark.parametrize("k", range(len(OWN)))
def test_own(k, tmp_path, monkeypatch):
    aimed, a, b, what = OWN[k]
    assert T.SOURCE.count(a) == 1, (what, T.SOURCE.count(a))
    red = {}
    for g in sorted(T.GATES):
        (tmp_path / g).mkdir()
        with monkeypatch.context() as mp:
            res, _ = run(g, T.mutated(a, b), tmp_path / g, mp)
        if res != "GREEN":
            red[g] = res[:90]
    print(f"\nOWN {k} {what} | aimed {aimed or '-'} {'RED' if aimed in red else 'green'} | red in {red or 'NONE: SURVIVES'}")
