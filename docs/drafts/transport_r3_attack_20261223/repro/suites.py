"""Every suite of the package as shipped, s565a one test per process; then why the pin is red when the settings refuse 1e10."""
from lib import *
import unittest
src = (TREE/"tests"/F["s565a"]).read_text()
ids, c = [], None
for l in src.splitlines():
    if m := re.match(r"class (Test\w+)", l): c = m[1]
    if (m := re.match(r"    def (test_\w+)", l)) and c: ids.append(f"{c}.{m[1]}")
def py(rel, *a):
    def f():
        r = subprocess.run([sys.executable, str(TREE/rel), *a], capture_output=True, text=True, cwd=TREE, timeout=280, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        L = r.stderr.strip().splitlines(); return f"rc={r.returncode} {[x for x in L if x.startswith('Ran ')]} {L[-1] if L else ''}"
    return f
B = "docs/drafts/"
print("s565a tests:", len(ids))
pool([(i, py("tests/" + F["s565a"], i)) for i in sorted(ids, key=lambda i: "G3" not in i)] + [(k, py("tests/" + F[k])) for k in ("main", "s536a", "s545a", "s553a")] +
     [(f, py(B + f)) for f in ("fetch_transport_20261222/tests_s579a.py", "fetch_transport_attack5_20261222/tests_s579a.py", "fetch_transport_attack6_20261222/tests_s587a.py", "fetch_transport_20261222/tests_s597a.py")], 12)
