"""s756a point 3: the real run_daemon, N cycles, with stops that stay, that come and go, and a complete search."""
import contextlib, io, logging, inspect
from lib import *
logging.disable(logging.CRITICAL)
W = module(os.environ.get("SRC") or TREE / "agents/watcher_agent.py", "agents.w_s756a_d")
N = 8


def daemon(name, prepare, m_setup, lift_at=None, auto=True, steps=(1, 2, 3)):
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as d, pytest.MonkeyPatch.context() as mp:
        with contextlib.redirect_stdout(io.StringIO()):
            r = rig(W, Path(d), mp, auto=auto)
            prepare and prepare(r)
            c = r.agent.config
            c.pid_file, c.poll_interval_seconds = str(r.tmp / "pid"), 1
            if hasattr(c, "daemon_state_file"): c.daemon_state_file = str(r.tmp / "state.json")
            mp.setattr(W.WatcherAgent, "_scan_watcher_requests", lambda self: 0, raising=False)
            mp.setattr(W.WatcherAgent, "_setup_signal_handlers", lambda self: None)
            mp.setattr(W.WatcherAgent, "_process_result_file", lambda self, f: None)
            real, starts, cycles, tell = W.WatcherAgent.run_pipeline, [], [], []
            mp.setattr(W.WatcherAgent, "run_pipeline", lambda self, *a, **k: (starts.append(len(cycles)), real(self, *a, **k))[1])
            req = ask(r, steps)

            def sleep(s):
                if inspect.stack()[1].function == "run_daemon":
                    cycles.append(1)
                    if len(cycles) == lift_at: (r.tmp / "halt").unlink(missing_ok=True); r.safe = True
                    if len(cycles) >= N: r.agent.running = False
            mp.setattr(W.time, "sleep", sleep)
            m_setup(r, mp)
            r.agent.run_daemon(str(r.tmp / "watch"))
            texts = [x.splitlines()[0][:80] for x in r.texts]
        print(f"## {name}\n   {N} cycles, starts of run_pipeline in cycles {starts}, children {r.steps}, request "
              f"{'PENDING' if req.exists() and json.loads(req.read_text())['status'] == 'pending' else archived(r)}\n   texts "
              + "\n         ".join(f"{texts.count(t)}x {t}" for t in dict.fromkeys(texts)), flush=True)
        os.chdir(cwd)


def flap(period_false_at):
    """check_safety is false only at the read right before Step 1 (free memory or disk near its limit)"""
    def f(r, mp):
        real = W.WatcherAgent._loopback_stop
        def stop(self):
            with pytest.MonkeyPatch.context() as m:
                m.setattr(W, "check_safety", lambda: False)
                return real(self)
        mp.setattr(W.WatcherAgent, "_loopback_stop", stop)
    return f
def top_flap(r, mp):
    """the same at main's own check at the top of the loop: true, true, false, ..."""
    n = []
    def check():
        n.append(1); return len(n) % 3 != 0
    mp.setattr(W, "check_safety", check)
def stay_false(r, mp):
    r.safe = True
    mp.setattr(W, "check_safety", lambda: r.safe)
    on_look(W, mp, lambda: setattr(r, "safe", False))


daemon("halt file after the look, stays", None, lambda r, m: on_look(W, m, lambda: halt(r)))
daemon("halt file after the look, lifted in cycle 4", None, lambda r, m: on_look(W, m, lambda: halt(r)), 4)
daemon("safety check fails after the look and stays so, no halt file", None, stay_false)
daemon("safety check fails after the look, good again in cycle 4", None, stay_false, 4)
daemon("safety check false in every start, only at the read before Step 1", None, flap(4))
daemon("safety check false in every start, only at the top of the loop (main's check)", None, top_flap)
daemon("complete search, halt after the look, lifted in cycle 4", complete, lambda r, m: on_look(W, m, lambda: halt(r)), 4)
daemon("complete search, halt after the look, stays", complete, lambda r, m: on_look(W, m, lambda: halt(r)))
daemon("production mode (no auto-approval)", None, lambda r, m: None, auto=False)
