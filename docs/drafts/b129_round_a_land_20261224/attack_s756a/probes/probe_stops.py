"""s756a points 2 and 4: stops of an approved request, and the dispatch after the block is lifted."""
import contextlib, io, logging, multiprocessing
from lib import *
logging.disable(logging.CRITICAL)
W = module(os.environ["SRC"], "agents.w_s756a") if os.environ.get("SRC") else T.WA
if W is T.WA:
    import builtins
    W.open = lambda p, *a, **k: io.StringIO("stand-in") if str(p) == "/tmp/agent_halt" else builtins.open(p, *a, **k)
LOOP = os.environ.get("LOOP", "1") == "1"
PRE = {}


def dead_writer(r, own, end=3, when="after", at=1):
    """another WATCHER, killed at Step `at`, with the parameters of an approval (none)"""
    r.own = [own]
    def run_go():
        import signal
        def child(cmd, step):
            if (step, when) == (at, "before"): os.kill(os.getpid(), signal.SIGKILL)
            out = r.plain(cmd, step)
            if step == at: os.kill(os.getpid(), signal.SIGKILL)
            return out
        r.child = child
        try: r.agent.run_pipeline(1, end)
        finally: os._exit(7)
    p = multiprocessing.get_context("fork").Process(target=run_go); p.start(); p.join(60)
    keep = r.plain
    resync(r, [60, 60, 60]); r.child = keep


def settled(r):  # its Steps 2, 3 passed afterwards in a run with the switch off: judged as settled by the next start
    dead_writer(r, 60)
    policies(r, on(mode="off")); r.agent.run_pipeline(2, 3); policies(r, on()); r.restart()


# name: (steps, prepare(r), the stop: fn(r, m))
def look(action, nth=1): return lambda r, m: on_look(W, m, lambda: action(r, m), nth)
def unsafe(r, m): m.setattr(W, "check_safety", lambda: False)
def file(r, m): halt(r)
def shut(r, m): setattr(r.agent, "_pipeline_running", False)
def skip(*s, then=None):
    def f(r, m):
        r.fresh = set(s)
        if then is not None: r.on_skip[then] = lambda: halt(r)
    return f
def both(a, b): return lambda r, m: (a(r, m), b(r, m))
def spawn_fails(at):
    def f(r, m):
        def child(cmd, step):
            if step == at: raise OSError(12, "Cannot allocate memory")
            return r.plain(cmd, step)
        r.child = child
    return f
def results_file(content):
    def f(r, m):
        (r.tmp / "results" / "x_results.json").write_text(json.dumps(content)); on_look(W, m, lambda: halt(r))
    return f
def seq(*vals):
    def f(r, m):
        it = iter(vals); m.setattr(W, "check_safety", lambda: next(it, False))
    return f
def preflight(r, m): m.setattr(W.WatcherAgent, "_run_preflight_check", lambda self, step: (False, "HARD: stub: dataset not found"))

LB = {
 "ordinary start, halt after the look": ((1, 2, 3), None, look(file)),
 "ordinary start, check false after the look": ((1, 2, 3), None, look(unsafe)),
 "real freshness skip of Step 0, halt after the look": ((0, 1, 2, 3), None, both(skip(0), look(file))),
 "window SETTLED in this run, then halt": ((1, 2, 3), settled, look(file)),
 "dead window, Step 1 published nothing, then halt": ((1, 2, 3), lambda r: dead_writer(r, 60, when="before"), look(file)),
 "L22 dead window too short, halt": ((1, 2, 3), lambda r: dead_writer(r, 0), look(file)),
 "L22b dead window too short, check false, no file": ((1, 2, 3), lambda r: dead_writer(r, 0), look(unsafe)),
 "L22c dead window, enough but no verdict, halt": ((1, 2, 3), lambda r: dead_writer(r, 60), look(file)),
 "Step 0 child cannot be started": ((0, 1, 2, 3), None, both(spawn_fails(0), look(file))),
 "Step 0 ran, a results file says skipped: 2, halt": ((0, 1, 2, 3), None, results_file({"success": True, "skipped": 2})),
 "Step 0 ran, a results file says blocked_by, halt": ((0, 1, 2, 3), None, results_file({"success": True, "blocked_by": "x"})),
 "Step 0 ran, its results file is a JSON list, halt": ((0, 1, 2, 3), None, results_file([{"a": 1}])),
 "shutdown after the look (L23)": ((1, 2, 3), None, look(shut)),
 "halt AND shutdown after the look": ((1, 2, 3), None, look(lambda r, m: (file(r, m), shut(r, m)))),
 "a dead window taken over by a start at Step 2, check false at loop top": ((2, 3), lambda r: dead_writer(r, 60), seq(True, False)),
}
ANY = {
 "check false at loop top": ((1, 2, 3), None, seq(True, False)),
 "L21 Step 0 skipped, halt before the top": ((0, 1, 2, 3), None, skip(0, then=0)),
 "Step 2 skipped, halt before Step 3": ((2, 3), T.earlier_files, skip(2, then=2)),
 "Steps 2 to 4 skipped, halt before Step 5": ((2, 3, 4, 5), T.earlier_files, skip(2, 3, 4, then=4)),
 "preflight blocks Step 1 (no halt of a person)": ((1, 2, 3), None, preflight),
}
only = os.environ.get("ONLY", "")
for name, (steps, prepare, stop) in {**(LB if LOOP else {}), **ANY}.items():
    if only not in name: continue
    for route in ("approve", "poll"):
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as d, pytest.MonkeyPatch.context() as mp:
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    r = rig(W, Path(d), mp, loop=True if LOOP else on(mode="off"))
                    if prepare: prepare(r); r.restart(); r.child = r.plain
                    req = ask(r, steps); n, t = len(r.steps), len(r.texts)
                    k = len(lines(r)) if (r.tmp / "watcher_decisions.jsonl").exists() else 0
                    with mp.context() as m:
                        stop(r, m); code = go(W, r, mp, route)
                    one = state(r, req, code, n, t, k)
                    n, t, k = len(r.steps), len(r.texts), len(lines(r)) if (r.tmp / "watcher_decisions.jsonl").exists() else 0
                    r.restart(); r.child = r.plain; r.fresh = set(); r.agent.config.pending_approval_file = str(req)
                    was = req.exists()
                    two = state(r, req, go(W, r, mp, route), n, t, k) if was else "-"
            except Exception as e:
                import traceback; one, two = "PROBE ERROR " + traceback.format_exc()[-900:], "-"
            os.chdir(cwd)
        print(f"## {name} | {route}\n   1st: {one}\n   2nd: {two}", flush=True)
