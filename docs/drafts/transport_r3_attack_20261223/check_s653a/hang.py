"""s653a: is the red of test_hanging_lookups the fault or the load? Same test, no fault / two GAP 1 faults, on R2 and R3 files; idle (1 at a time per lane) and crowded."""
import runpy, lib
from lib import *
p, lib.pool = lib.pool, lambda *a, **k: None
g = runpy.run_path(str(Path(__file__).with_name("late_return.py")))
R2 = Path(os.environ["S645_R2"]); FA = [("no fault", None)] + g["FA"][::2]
def go(tree, f, k):
    def h():
        d = copy(tree); m = d/"utils/scraper_fetch_transport.py"
        if f: sub(m, *f)
        red, msg = 0, set()
        for _ in range(k):
            rc, o, e = run(d, "TestG1LookupGuards.test_hanging_lookups_hold_one_thread_each_until_the_resolver_returns", file="s565a", env={"FT_TRANSPORT_PATH": str(m)})
            if rc: red += 1; msg.add(next((l for l in e.splitlines() if "Error:" in l), e[-200:])[:160])
        return f"red {red} of {k} {sorted(msg)}"
    return h
for w in (2, 24):
    print(f"== {w} side by side"); p([(f"{lab} | {n} | lane {i}", go(t, f, 6)) for i in range(4) for n, f in FA for lab, t in (("R2", R2), ("R3", TREE))], w)
