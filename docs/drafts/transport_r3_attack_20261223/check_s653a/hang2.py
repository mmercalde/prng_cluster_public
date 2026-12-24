"""s653a: s565a's G1 and G2 classes as late_return.py runs them, no fault and the two GAP 1 faults, R2 and R3 files; 8 side by side quiet, then 16 side by side beside 16 busy processes. Then one planted 0.03 s pause in making the TLS context."""
import runpy, lib
from lib import *
p, lib.pool = lib.pool, lambda *a, **k: None
g = runpy.run_path(str(Path(__file__).with_name("late_return.py")))
R2 = Path(os.environ["S645_R2"]); FA = [("no fault", None)] + g["FA"][::2]
H = "test_hanging_lookups_hold_one_thread_each_until_the_resolver_returns"
def go(tree, f, k, plant=False):
    def h():
        d = copy(tree); m = d/"utils/scraper_fetch_transport.py"
        if f: sub(m, *f)
        if plant: end(d/"tests"/F["s565a"], "_c = ssl.create_default_context\ndef _cc(*a, **k):\n    time.sleep(0.03)\n    return _c(*a, **k)\nimport ssl\nssl.create_default_context = _cc\n".replace("_c = ssl", "import ssl\n_c = ssl", 1))
        red, msg = 0, set()
        for _ in range(k):
            rc, o, e = run(d, *(["TestG1LookupGuards." + H] if plant else ["TestG1LookupGuards", "TestG2Paths"]), file="s565a", env={"FT_TRANSPORT_PATH": str(m)})
            if rc: red += 1; msg |= {l[:110] for l in e.splitlines() if l.startswith(("FAIL:", "ERROR:", "AssertionError"))}
        return f"red {red} of {k} {sorted(msg)}"
    return h
J = lambda k: [(f"{lab} | {n} | lane {i}", go(t, f, k)) for i in range(4) for n, f in FA for lab, t in (("R2", R2), ("R3", TREE))]
print("== quiet"); p(J(3), 8)
busy = [subprocess.Popen([sys.executable, "-c", "while 1: pass"]) for _ in range(16)]
try: print("== with load"); p(J(3), 16)
finally: [b.kill() for b in busy]
print("== planted 0.03 s, no fault"); p([(lab, go(t, None, 3, True)) for lab, t in (("R2", R2), ("R3", TREE))], 2)
