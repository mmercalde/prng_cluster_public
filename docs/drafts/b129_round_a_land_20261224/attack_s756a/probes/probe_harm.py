"""what the five faults that stay green do to an approval (SRC = the faulty watcher)"""
import contextlib, io, logging
from lib import *
logging.disable(logging.CRITICAL)
W = module(os.environ["SRC"], "agents.w_harm")
def case(name, fn):
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as d, pytest.MonkeyPatch.context() as mp:
        with contextlib.redirect_stdout(io.StringIO()):
            r = rig(W, Path(d), mp); got = fn(r, mp)
        os.chdir(cwd)
    print(f"   {name}: {got}", flush=True)
def st(req, r): return "PENDING" if req.exists() and json.loads(req.read_text())["status"] == "pending" else archived(r)
def shutdown(r, mp):
    req = ask(r, (1, 2, 3)); on_look(W, mp, lambda: setattr(r.agent, "_pipeline_running", False))
    return go(W, r, mp, "approve"), st(req, r)
def same_daemon(r, mp):  # one WATCHER object: stopped, block lifted, polled again
    req = ask(r, (1, 2, 3)); on_look(W, mp, lambda: halt(r)); go(W, r, mp, "poll"); a = st(req, r)
    (r.tmp / "halt").unlink(); go(W, r, mp, "poll"); return a, r.steps, st(req, r)
def worked_before(r, mp):  # one WATCHER object: a request done, then a second one stopped before any work
    ask(r, (1, 2, 3)); go(W, r, mp, "poll"); n = len(r.steps)
    req = ask(r, (1, 2, 3)); on_look(W, mp, lambda: halt(r)); go(W, r, mp, "poll"); return "steps of 2nd", r.steps[n:], st(req, r)
case("shutdown before Step 1, --approve", shutdown)
case("same daemon after the halt is lifted", same_daemon)
case("same daemon, second request stopped before any work", worked_before)
