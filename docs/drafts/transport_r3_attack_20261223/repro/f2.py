"""Q6: take the F2 fault out in several ways (and swap in other faults); run the F2 pair, sockets allowed and refused."""
from lib import *
src = (TREE/"tests"/F["s565a"]).read_text()
i = src.index('_F2_CHILD = """') + len('_F2_CHILD = """'); CHILD = src[i:src.index('"""', i)]
W = "    finished = lookup_done.wait(timeout=remaining_lookup)\n"; NF = "    if not finished:\n        raise SendDeadlineExceeded()\n"
CAP = W.replace("remaining_lookup)", "min(remaining_lookup, 5.0))")
A = "    addrs = lookup_result[0]\n"
V = [("fault present (as submitted)", [], "F2"),
 ("capped at 5 s", [(W, CAP)], "gone"),
 ("capped at TIMEOUT_MAX", [(W, W.replace("remaining_lookup)", "min(remaining_lookup, threading.TIMEOUT_MAX))"))], "gone"),
 ("no bound when too large", [(W, "    finished = lookup_done.wait(timeout=remaining_lookup if remaining_lookup <= threading.TIMEOUT_MAX else None)\n")], "gone"),
 ("OverflowError caught, then waits without bound", [(W, "    try:\n        finished = lookup_done.wait(timeout=remaining_lookup)\n    except OverflowError:\n        finished = lookup_done.wait()\n")], "gone"),
 ("waits in slices of 1 s", [(W, "    finished = False\n    while not finished and time.monotonic() - start_mono < request_deadline_seconds:\n        finished = lookup_done.wait(timeout=1.0)\n")], "gone"),
 ("join() instead of Event.wait", [(W, "    lookup_thread.join(min(remaining_lookup, 5.0))\n    finished = lookup_done.is_set()\n")], "gone"),
 ("settings refuse a deadline above TIMEOUT_MAX", None, "gone"),
 ("capped, but ANOTHER fault after the wait, huge deadline only", [(W, CAP), (A, "    if request_deadline_seconds > 1e9:\n        raise OSError('other fault')\n" + A)], "gone, other fault"),
 ("capped, but an OverflowError raised by hand after the wait", [(W, CAP), (A, "    if request_deadline_seconds > 1e9:\n        raise OverflowError('other')\n" + A)], "gone, other fault"),
 ("the lookup is skipped", [(W, "    raise OSError('x')\n" + W)], "not reached")]
def go(ed):
    def f():
        d = copy(); m = d/"utils/scraper_fetch_transport.py"
        if ed is None:
            s = m.read_text(); k = "def _resolve_with_deadline("
            t = d/"tests"/F["s565a"]
            m.write_text(s + "\n_old_init = FetchRun.__init__\ndef _init(self, settings, *a, **k):\n    if settings.request_deadline_seconds > threading.TIMEOUT_MAX:\n        raise FetchConfigError('BAD_SETTING')\n    _old_init(self, settings, *a, **k)\nFetchRun.__init__ = _init\n")
        for o, n in ed or []: sub(m, o, n)
        out = []
        for s in ("allowed", "refused"):
            r = subprocess.run([sys.executable, "-c", CHILD, str(d/"tests"/F["s565a"]), s], capture_output=True, text=True, cwd=d, timeout=100,
                               env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", FT_TRANSPORT_PATH=str(m)))
            out.append(f"{s}: {r.stdout.strip() or r.stderr[-300:]}")
        return " | ".join(out)
    return f
pool([(f"{n} -> F2 {w}", go(e)) for n, e, w in V])
