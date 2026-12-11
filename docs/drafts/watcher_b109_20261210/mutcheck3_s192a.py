"""s192a: four of round 2's gates against their own mutants (control green, mutant red on an assertion),
then mutants of mine in round 2's code against every gate of the build.
Run from the repo root: python3 -m pytest -q -s -p no:cacheprovider <this file>"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests"), str(Path(__file__).resolve().parent)]
import test_watcher_b109_loopback as T
from mutcheck2_s187c import run

GATES4 = ("g_cleared_stop_is_not_silent", "g_killed_anywhere_next_start_continues",
          "g_partial_run_keeps_count", "g_stop_then_next_start_loops")
PICK = [m for m in T.MUTANTS if m[0] in GATES4]


@pytest.mark.parametrize("gate,a,b", PICK)
def test_pick(gate, a, b, tmp_path, monkeypatch):
    for x in "cm":
        (tmp_path / x).mkdir()
    with monkeypatch.context() as mp:
        control, _ = run(gate, T.WA, tmp_path / "c", mp)
    with monkeypatch.context() as mp:
        res, _ = run(gate, T.mutated(a, b), tmp_path / "m", mp)
    print(f"\nPICK {gate} [{b[:50]!r}] control={control} -> {res}")
    # IndexError: the gate reads a loop-back record that does not exist (the build accepts it too)
    assert control == "GREEN" and res.startswith(("RED AssertionError", "RED IndexError"))


OWN = [
    ('if rec["action"] == "escalate":\n                found = None', 'if rec["action"] == "escalate":\n                pass', "an escalation does not end the window"),
    ('        self._step1_search_id = sel.search_id\n        logger.warning("[B109] unfinished', '        logger.warning("[B109] unfinished', "resume does not set the search id"),
    ('rec["action"] == "window_failed" and rec["search_id"] == search_id:', 'rec["action"] == "window_failed":', "a window of any search is resumed"),
    ('if "trigger" not in window:\n                raise LoopbackError(window["why"])', 'if False:\n                pass', "uncountable window is looped"),
    ('"policy_file": lb["policy"]["policy_file"], **(trigger or {})})', '**(trigger or {})})', "refusal loses its evidence"),
    ('"loopbacks_used": attempt, "count_file": count_file,', '"loopbacks_used": attempt, "count_file": None,', "count_file not recorded"),
    ('replaces=failed_search_id, replaces_reason=why)', 'replaces=failed_search_id, replaces_reason="x")', "ledger close reason lost"),
    ('if not results.get("unfinished_loopback"):\n                self._log_window_failed', 'if True:\n                self._log_window_failed', "resumed window noted again"),
    ('            self._loopback_refuse_if_stopped()\n            from database', '            from database', "first stop check gone"),
    ('stopped, why = bool(stop), f"{why}; {stop}" if stop else why', 'stopped = bool(stop)', "stop reason not in the text"),
    ('"stopped by the halt file or a safety check" if', '"stopped" if', "stop cause not named"),
    ('params, _pin_bundle, training_health_retries = _lb["params"], _lb["pins"], 0', 'params, _pin_bundle = _lb["params"], _lb["pins"]', "health retry counter kept"),
]


@pytest.mark.parametrize("k", range(len(OWN)))
def test_own(k, tmp_path, monkeypatch):
    a, b, what = OWN[k]
    assert T.SOURCE.count(a) == 1, (what, T.SOURCE.count(a))
    red = []
    for g in sorted(T.GATES):
        d = tmp_path / g
        d.mkdir()
        with monkeypatch.context() as mp:
            res, _ = run(g, T.mutated(a, b), d, mp)
        if res != "GREEN":
            red.append(g)
    print(f"\nOWN {what}: {'SURVIVES all gates' if not red else 'red in ' + ', '.join(red)}")
