"""s756a point 6: my own faults in and around the two lines, planted in memory, against every gate of both B109
files and the daemon tests of B143 (one process). usage: faults_mine.py first last"""
import inspect, time, logging, tempfile, os, sys, io, contextlib
from pathlib import Path
TREE = Path(os.environ["TREE"]); sys.path[:0] = [str(TREE), str(TREE / "tests")]
import pytest
import test_watcher_b109_round_a as R
import test_watcher_b109_loopback as T
logging.disable(logging.CRITICAL)
COND = '                        if not any(_lb["work"].values()):  # nothing was done: an approved request stays pending\n'
UPD = '                            outcome.update(safety_start_blocked=True, error=results["error"])\n'
PEND = '            if isinstance(result, dict) and result.get("safety_start_blocked"):\n                self._approval_stays_pending(request, approval_path)\n'
F = [
 ("X1 marker also after a shutdown request", COND + UPD, COND.replace(" " * 24, " " * 20, 1) + UPD.replace(" " * 28, " " * 24, 1)),
 ("X2 only a halt file counts, not a failed safety check", COND, COND.replace("values()):", 'values()) and "halt file" in results["error"]:')),
 ("X3 only when the request starts at Step 1", COND, COND.replace("values()):", "values()) and start_step == 1:")),
 ("X4 an executed Step 0 is not counted as work", COND, '                        if not ([s for s in _lb["work"]["steps"] if s] or _lb["work"]["searches_replaced"]):\n'),
 ("X5 the answer names a failed step as well", UPD, UPD.replace('error=results["error"])', 'error=results["error"], failed_step=1)')),
 ("X6 blocked_by only when work was done (direct command exits 0)", '                        outcome["blocked_by"] = "safety_halt"\n' + COND, '                        if any(_lb["work"].values()):\n                            outcome["blocked_by"] = "safety_halt"\n' + COND),
 ("X7 the daemon remembers the request and never starts it again", PEND, PEND + '                self._lb_refused_requests = {*getattr(self, "_lb_refused_requests", ()), request_id}\n'),
 ("X8 the work list outlives the run: a daemon that worked before archives the next stopped request", '"work": {"steps": [], "searches_replaced": []}}', '"work": self.__dict__.setdefault("_work", {"steps": [], "searches_replaced": []})}'),
 ("X9 a step whose child failed is not counted as work", '                        results.get("skipped") or results.get("blocked_by")):', '                        results.get("skipped") or results.get("blocked_by") or results.get("success") is False):'),
 ("X10 the reason is main's general text", UPD, UPD.replace('results["error"]', '"Pipeline blocked by safety halt"')),
 ("X11 a stop after a window was settled is not 'nothing done'", COND, COND.replace("values()):", 'values()) and not (os.path.exists(self.config.log_file) and b"window_settled" in open(self.config.log_file, "rb").read()):')),
 ("X12 the poll tells the person nothing and keeps the status processing", PEND, PEND.replace("self._approval_stays_pending(request, approval_path)", "pass")),
]
gates = [("round_a", k, v) for k, v in R.GATES.items()]
first = ("g_a_stop", "g_first_of", "g_halt", "g_shutdown", "g_failed")
gates.sort(key=lambda g: not g[1].startswith(first))
LG = [("loopback", k, v) for k, v in vars(T).items() if k.startswith("g_") and callable(v)]
which = os.environ.get("SET", "round_a")
use = gates if which == "round_a" else LG
a, b = int(sys.argv[1]), int(sys.argv[2])
os.makedirs(os.environ["TMPDIR"], exist_ok=True)
for name, old, new in F[a:b]:
    if os.environ.get("ONLY") and name.split()[0] not in os.environ["ONLY"].split(","): continue
    assert R.SOURCE.count(old) == 1, (name, R.SOURCE.count(old))
    W = R.module(R.SOURCE.replace(old, new), "agents.watcher_agent_x"); t = time.time(); red = None; n = 0
    for f, g, fn in use:
        n += 1
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as d, pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(io.StringIO()):
            try: fn(W, Path(d), mp)
            except (AssertionError, IndexError, pytest.fail.Exception) as e: red = (g, str(e).splitlines()[0][:160] if str(e) else type(e).__name__)
            finally: os.chdir(cwd)
        if red: break
    print(f"{name} | {which} | " + (f"RED {red[0]}: {red[1]}" if red else f"GREEN in all {n} gates") + f" | {time.time()-t:.0f}s", flush=True)
