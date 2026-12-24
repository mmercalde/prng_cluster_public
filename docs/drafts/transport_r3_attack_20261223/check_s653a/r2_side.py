"""s653a: the attack's GAP 2, 3, 4, 5 and NIT 1 cases on the R2 package (row 67 there is the first free row). Env as lib.py plus S645_R2."""
import runpy
import lib
from lib import *
R2 = Path(os.environ["S645_R2"]); lp = lib.pool; lib.pool = lambda *a, **k: None
_c = lib.copy; lib.copy = lambda tree=R2: _c(R2)
import builtins
n = runpy.run_path(str(Path(__file__).with_name("names.py")))
dl = runpy.run_path(str(Path(__file__).with_name("delay.py")))
d2 = runpy.run_path(str(Path(__file__).with_name("delay2.py")))
f2 = runpy.run_path(str(Path(__file__).with_name("f2.py")).replace("f2.py", "f2_v.py"))
def late():
    d = _c(R2); noop(d, "s536a"); p = d/"tests"/F["s536a"]
    end(p, f"def load_tests(loader, tests, pattern):\n    if T.__name__ != {CLEAN}:\n        class TestLate(unittest.TestCase):\n            def test_late(self): self.fail('x')\n        tests.addTest(TestLate('test_late'))\n    return tests\n")
    return run(d, "--mutants", "67", "67")
def pause(text, D):
    def f():
        d = _c(R2); noop(d, "s553a"); end(d/"tests"/F["s553a"], f"D = {D}\n" + dl["HEAD"] + text)
        rc, o, e = run(d, "--mutants", "67", "67"); return f"rc={rc} {o.splitlines()[-1] if o else ''} {e[-200:]}"
    return f
def pair(ed):
    def f():
        d = _c(R2); m = d/"utils/scraper_fetch_transport.py"
        if ed is None:
            m.write_text(m.read_text() + "\n_old_init = FetchRun.__init__\ndef _init(self, settings, *a, **k):\n    if settings.request_deadline_seconds > threading.TIMEOUT_MAX:\n        raise FetchConfigError('INVALID_NUMBER')\n    _old_init(self, settings, *a, **k)\nFetchRun.__init__ = _init\n")
        for o, w in ed or []: sub(m, o, w)
        out = []
        names = re.findall(r"def (test_huge_but_valid_deadline_\w+)", (d/"tests"/F["s565a"]).read_text())
        for t in names:
            rc, o, e = run(d, f"TestG1LookupGuards.{t}", file="s565a", env={"FT_TRANSPORT_PATH": str(m)}); out.append(f"{t}: rc={rc} {e.splitlines()[-1]}")
        return "\n".join(out)
    return f
jobs = [("R2 names " + k, g) for k, g in n["jobs"] if g and k[:2] in ("03", "10", "13", "14")]
jobs += [("R2 names 20 late extra test", late)]
jobs += [(f"R2 s553a pause | {k} | 0.55 s", pause(v, 0.55)) for k, v in d2["SPOTS"].items()]
jobs += [(f"R2 F2 pair | {a}", pair(b)) for a, b, _w in f2["V"]]
lp(jobs, 6)
