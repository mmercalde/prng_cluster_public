"""s197a: mutants of mine in round 3's code against every gate of the build (GREEN everywhere = survives).
Run from the repo root: python3 -m pytest -q -s -p no:cacheprovider <this file>"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests"), str(Path(__file__).resolve().parent)]
import test_watcher_b109_loopback as T
from mutcheck2_s187c import run

# (gate aimed at, anchor, replacement, what)
OWN = [
    ("g_pass_needs_a_new_model", 'x["sha256_after"] not in (None, x["sha256_before"])', 'x["sha256_after"] is not None', "changed is not required, only present"),
    ("g_pass_records_both_hashes", '**({"loopbacks_used": 0} if wrote else {}), **hashes}', '**({"loopbacks_used": 0} if wrote else {}), **(hashes if wrote else {})}', "no hashes on a pass not counted"),
    ("g_unjudged_window_is_settled", 'return {**trigger, "resumed_from": window["resumed_from"]}', 'return {**trigger, "resumed_from": None}', "judged window loses the log's hash"),
    ("g_judged_window_is_not_settled_again", 'found, refused = (None if refused or last_step else found), False', 'found, refused = (None if refused else found), False', "an escalation does not end window_started"),
    ("g_running_watcher_is_not_dead", 'return f"{pid}:{Path(f\'/proc/{pid}/stat\').read_text().rpartition(\')\')[2].split()[19]}"', 'return f"{pid}:{os.path.exists(f\'/proc/{pid}\')}"', "start time not compared"),
    ("g_safety_stop_is_told", 'if LOOPBACK_SAFETY_STOP in why:  # no', 'if LOOPBACK_SAFETY_STOP in why and step != 3:  # no', "low disk at Step 3 is silent"),
    ("g_nothing_published_runs_again", 'if window["before_generation_id"] == lb["before_generation_id"]:', 'if window["before_generation_id"] is None:', "published or not is judged wrongly"),
    ("g_window_outlives_other_escalations", 'return {"success": False, "error": "STEP1_SEARCH_LOOKUP_FAILED: before', 'return {"success": False, "error": "LOOKUP: before', "a failed lookup ends the window"),
    ("", 'if pid != str(os.getpid()) and window["watcher"]', 'if window["watcher"]', "same process: its own old note counts as running"),
    ("", 'before is not None and all(', 'all(', "a pass although the hashes before could not be read"),
    ("", '_lb["model_before"] = step5_model_hashes()', '_lb["model_before"] = _lb["model_before"] or step5_model_hashes()', "model hashed only before the first Step 5 of a run"),
    ("", 'self._log_window("window_started", 1, None, {\n                    "why": "Step 1 is about to run", "end_step": lb["end_step"],', 'self._log_window("window_started", 1, None, {\n                    "why": "Step 1 is about to run", "end_step": 5,', "the run's own end step not noted"),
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
