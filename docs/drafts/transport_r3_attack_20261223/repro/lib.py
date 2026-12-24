"""Shared helper: builds small copies (utils + tests) of the R3 tree and runs its runner. argv/env: S645_TREE = the R3 tree."""
import os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
TREE = Path(os.environ["S645_TREE"])
WORK = Path(os.environ["S645_WORK"])
N = "test_scraper_fetch_transport"
F = {"main": f"{N}.py", "s536a": f"{N}_attack_s536a.py", "s545a": f"{N}_attack_s545a.py", "s553a": f"{N}_attack_s553a.py",
     "s565a": f"{N}_attack_s565a.py", "mut": f"{N}_mutants.py"}
CLEAN = '"_scraper_fetch_transport_clean_control"'
MAIN_END = '\n\nif __name__ == "__main__":\n'
def copy(tree=TREE):
    d = Path(tempfile.mkdtemp(dir=WORK))
    (d / "utils").mkdir(); (d / "tests").mkdir()
    shutil.copy(tree / "utils/scraper_fetch_transport.py", d / "utils")
    for f in F.values(): shutil.copy(tree / "tests" / f, d / "tests")
    return d
def sub(p, old, new):
    s = p.read_text(); assert s.count(old) == 1, (p.name, s.count(old), old[:70]); p.write_text(s.replace(old, new))
def end(p, text):
    s = p.read_text(); i = s.rindex(MAIN_END); p.write_text(s[:i] + "\n\n" + text + s[i:])
NOOP = ('\n    ("s645a: no-op", "transport", "            context = ssl.create_default_context()\\n",'
        ' "            context = ssl.create_default_context()\\n"),')
def noop(d, order=None):
    m = d / "tests" / F["mut"]
    sub(m, "\n)\n\n\ndef _load_test_module", NOOP + "\n)\n\n\ndef _load_test_module")
    if order: one(d, order)
def one(d, order):
    sub(d / "tests" / F["mut"], '_SUITE_ORDER: tuple[str, ...] = ("main", "s536a", "s545a", "s553a")', f'_SUITE_ORDER: tuple[str, ...] = ("{order}",)')
def run(d, *a, env=None, file="mut", timeout=400):
    r = subprocess.run([sys.executable, str(d / "tests" / F[file]), *a], capture_output=True, text=True, cwd=d, timeout=timeout,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **(env or {})))
    return r.returncode, r.stdout.strip(), r.stderr.strip()
def pool(jobs, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        for name, out in ex.map(lambda j: (j[0], j[1]()), jobs): print(f"[{name}]\n    " + str(out).replace("\n", "\n    "), flush=True)
