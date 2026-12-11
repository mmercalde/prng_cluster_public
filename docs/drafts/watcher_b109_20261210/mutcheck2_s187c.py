"""s187c: four round 1 gates against their own mutants (control green, mutant executed and red, why),
then mutants of mine in round 1's code against every gate of the build.
Run from the repo root: python3 -m pytest -q -s -p no:cacheprovider <this file>"""
import sys
import traceback
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import test_watcher_b109_loopback as T

NAME = "agents.watcher_agent_b109_mutant"
GATES4 = ("g_stop_before_close", "g_restart_keeps_count", "g_edited_record_not_trusted", "g_stopped_window_is_not_a_pass")
PICK = [m for m in T.MUTANTS if m[0] in GATES4]


def run(gate, module, tmp, mp, lines=frozenset()):
    hit = set()

    def tr(f, e, a):
        if f.f_code.co_filename != NAME:
            return None

        def loc(f, e, a):
            if e == "line":
                hit.add(f.f_lineno)
            return loc
        return loc
    sys.settrace(tr if lines else None)
    try:
        T.GATES[gate](module, tmp, mp)
        res = "GREEN"
    except BaseException as e:
        where = [x for x in traceback.extract_tb(e.__traceback__) if x.name == gate][-1]
        res = f"RED {type(e).__name__} at {where.lineno}: {where.line[:130]}"
    finally:
        sys.settrace(None)
    return res, bool(hit & lines)


@pytest.mark.parametrize("gate,a,b", PICK)
def test_pick(gate, a, b, tmp_path, monkeypatch):
    for x in "cm":
        (tmp_path / x).mkdir()
    with monkeypatch.context() as mp:
        control, _ = run(gate, T.WA, tmp_path / "c", mp)
    first = T.SOURCE[:T.SOURCE.index(a)].count("\n") + 1
    lines = frozenset(range(first - 1, first + a.count("\n") + 3))
    with monkeypatch.context() as mp:
        res, executed = run(gate, T.mutated(a, b), tmp_path / "m", mp, lines)
    print(f"\nPICK {gate} line={first} control={control} executed={executed} -> {res}")
    assert control == "GREEN" and executed and res.startswith("RED AssertionError")


OWN = [
    ('if _lb and _why_normal_end and not _lb["stopped"]:', 'if _lb and not _lb["stopped"]:', "any run end resets N"),
    ('            self._loopback_refuse_if_stopped()\n            from database', '            from database', "first stop check gone"),
    ('"loopbacks_used": attempt, "count_file": count_file,', '"loopbacks_used": attempt, "count_file": None,', "count_file not recorded"),
    ('if k not in ("record_sha256", "timestamp")}', 'if k in ("action",)}', "hash covers only the action"),
    ('if rec is None or rec.opened_reason != LOOPBACK_OPEN_REASON:', 'if rec is None:', "ledger count includes the operator's search"),
    ('if rec["action"] not in ("loopback_to_step1", "loopback_run_passed"):', 'if rec["action"] not in ("loopback_to_step1",):', "passed record ignored"),
    ('lb["stopped"] = True\n', 'lb["stopped"] = False\n', "stop never recorded as a stop"),
    ('"action": "loopback_skipped_stop" if lb["stopped"] else "loopback_refused",', '"action": "loopback_refused",', "skip record renamed"),
    ('"reasoning": why, "loopbacks_used": used,', '"reasoning": why, "loopbacks_used": None,', "refusal does not record the count"),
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
