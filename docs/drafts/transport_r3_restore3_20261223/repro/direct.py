"""s684a, adapted by s695a (rows 74 and 75; recorded.py with recorded_more.py appended): put each fault in a copy of the module (or main test file) by hand and run ONLY the test that KILL_LIST.md names, one process at a time.
Then each named test once on the unchanged tree. argv: SCRATCH (holds new, recorded.py) KILL_LIST"""
import importlib.util, re, shutil, subprocess, sys, tempfile
from pathlib import Path
S, KL = Path(sys.argv[1]), Path(sys.argv[2]); N = "test_scraper_fetch_transport"; sys.argv = ["x", str(S), str(S/"w")]
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
rows = load("mut", S/"new/tests"/f"{N}_mutants.py").MUTANTS; rec = load("recorded", S/"recorded.py").F
txt = KL.read_text(); named = {}
for l in txt.splitlines():
    m = re.match(r"\| (.+?) \| .* \| killed now by `(\w+):([\w.]+)`", l)
    if m: named[m[1]] = (m[2], m[3])
files = {"main": f"{N}.py", **{k: f"{N}_attack_{k}.py" for k in ("s536a", "s545a", "s553a")}}
J = [(str(i), r[0], r[1], [(r[2], r[3])]) for i, r in enumerate(rows, 1) if i != 55]
J += [("rec", n, "transport", f if isinstance(f, list) else [f]) for n, f in rec]
extra = {**{str(i): None for i in range(67, 76)}}
for l in (S/"killers.txt").read_text().splitlines():
    a, b = l.split(" "); extra[a] = tuple(b.split(":"))
def run(edits, kind, suite, test):
    d = Path(tempfile.mkdtemp(dir=S/"w")); (d/"utils").mkdir(); (d/"tests").mkdir()
    for f in (S/"new/tests").glob(N+"*.py"): shutil.copy(f, d/"tests")
    shutil.copy(S/"new/utils/scraper_fetch_transport.py", d/"utils")
    p = d/"utils/scraper_fetch_transport.py" if kind == "transport" else d/"tests"/files["main"]
    s = p.read_text()
    for a, b in edits: assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
    p.write_text(s)
    try: r = subprocess.run([sys.executable, f"tests/{files[suite]}", test], cwd=d, capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired: return "TIMEOUT", ""
    finally: shutil.rmtree(d)
    e = r.stderr.splitlines(); ran = any(l.startswith("Ran 1 test") for l in e)
    red = [l for l in e if l.startswith(("FAIL:", "ERROR:"))]
    msg = [l for l in e if re.match(r"\w*(Error|Exception|Tripped)\b", l)]
    st = "green" if r.returncode == 0 and ran else ("RED" if red and all(l.startswith("FAIL") for l in red) else "ERROR/OTHER")
    return st, (msg[-1] if msg else (e[-1] if e else ""))[:140]
seen, cnt = set(), {}
for i, n, kind, ed in J:
    t = named.get(i) or named.get(n) or extra.get(i)
    if not t: print(f"[{i}] {n}: not on the kill list as a kill, skipped", flush=True); continue
    seen.add(t); st, msg = run(ed, kind, *t); cnt[st] = cnt.get(st, 0) + 1
    print(f"[{i}] {n} | {t[0]}:{t[1]} | {st} | {msg}", flush=True)
print("with fault:", cnt, flush=True)
c2 = {}
for t in sorted(seen):
    st, msg = run([], "transport", *t); c2[st] = c2.get(st, 0) + 1; print(f"[no fault] {t[0]}:{t[1]} | {st} | {msg}", flush=True)
print("no fault:", c2)
