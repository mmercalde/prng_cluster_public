"""s216a: stands BESIDE test_fact_two_starts_on_one_unfinished_window of attack3_s192a.py, which is kept there
unchanged and is red on round 5. That test holds each start inside the ledger's open_search until the other
one is there too. Round 5 refuses the second start before that (BREAK 3 of the fifth attack), so its barrier
breaks and nothing is opened. The requirement is the same here: one new search, at most one child.

Run from the repo root: python3 -m pytest -q -p no:cacheprovider <this file>"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests"), str(Path(__file__).resolve().parent)]
import test_watcher_b109_loopback as T
from attack3_s192a import CTX, LED, PARAMS, SLEEP, WA, Rig, on


def _start(r, barrier, q, where):
    if where == "read":                     # both have read the old note before either writes its own
        real = WA.unfinished_loopback

        def both(*a):
            got = real(*a)
            if barrier.n_waiting < 2 and not both.done:
                both.done = True
                barrier.wait(30)
            return got
        both.done = False
        WA.unfinished_loopback = both
    else:                                   # the winner is inside the ledger when the other one starts
        real = LED.open_search

        def slow(self, **kw):
            SLEEP(1)
            return real(self, **kw)
        LED.open_search = slow
        barrier.wait(30)
    r.child = lambda cmd, step: (q.put(("child", os.getpid())), subprocess.CompletedProcess(cmd, 1, "", ""))[1]
    r.agent.run_pipeline(1, 1, dict(PARAMS))
    q.put(("end", r.halted))


@pytest.mark.parametrize("where", ["read", "start"])
def test_two_starts_on_one_unfinished_window(where, tmp_path, monkeypatch):
    r = Rig(WA, tmp_path, monkeypatch, own=[0, 60], policy=on(), pins=None)
    T.stop_in_step(r, 1, "halt_file")
    r.run()
    r.restart()
    b, q = CTX.Barrier(2), CTX.Queue()
    ps = [CTX.Process(target=_start, args=(r, b, q, where)) for _ in "ab"]
    [p.start() for p in ps]
    [p.join(60) for p in ps]
    SLEEP(0.2)
    got = [q.get(timeout=5) for _ in range(q.qsize())]
    print(where, got, r.halted, [x["action"] for x in r.log])
    assert [p.exitcode for p in ps] == [0, 0] and [g[0] for g in got].count("end") == 2
    assert len(r.chain()) == 1 and [g[0] for g in got].count("child") <= 1
