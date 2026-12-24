"""s653a: the tests the attack did not run on the GAP 1 faults: other s565a classes and the three records, on a full R3 tree with the fault in the module."""
import runpy, lib
from lib import *
p, lib.pool = lib.pool, lambda *a, **k: None
g = runpy.run_path(str(Path(__file__).with_name("late_return.py")))
D = "docs/drafts/"
_g3 = re.findall(r"    def (test_\w+)", (TREE/"tests"/F["s565a"]).read_text().split("class TestG3Runner")[1])
T = ["tests/"+F["s565a"]+" TestG3Runner."+x for x in _g3] + ["tests/"+F["s565a"]+" "+c for c in ("TestG1LookupGuards", "TestF2PairOnChangedCopies", "TestG2Paths")] + ["tests/"+F["main"], "tests/"+F["s536a"], "tests/"+F["s545a"], "tests/"+F["s553a"], D+"fetch_transport_attack5_20261222/tests_s579a.py", D+"fetch_transport_attack6_20261222/tests_s587a.py", D+"fetch_transport_20261222/tests_s597a.py"]
def go(f, t):
    def h():
        d = Path(tempfile.mkdtemp(dir=WORK)); 
        for x in ("utils", "tests"):
            (d/x).mkdir()
            for q in (TREE/x).glob("*scraper_fetch_transport*"): shutil.copy(q, d/x)
        shutil.copytree(TREE/"docs/drafts", d/"docs/drafts")
        m = d/"utils/scraper_fetch_transport.py"
        if f: sub(m, *f)
        r = subprocess.run([sys.executable, str(d/t.split()[0]), *t.split()[1:]], capture_output=True, text=True, cwd=d, timeout=580, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", FT_TRANSPORT_PATH=str(m)))
        e = r.stderr; return f"rc={r.returncode} {e.strip().splitlines()[-1]}" + "".join("\n"+l for l in e.splitlines() if l.startswith(("FAIL:", "ERROR:")))
    return h
p([(f"{n} | {t.split('/')[-1]}", go(f, t)) for n, f in [("no fault", None)] + g["FA"][::2] for t in T], 12)
