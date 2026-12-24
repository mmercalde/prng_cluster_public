"""The four faults of the read s800a (F1 to F4, its own texts) and four at _halted. Each is planted in a
throw-away tree, the test file is run, and the loop file is put back.
Usage: python -I plant_s801a.py <throw-away package tree>. One test process at a time."""
import re, subprocess, sys
from pathlib import Path
T = Path(sys.argv[1]).resolve(); L = T / "agents/watcher_loop.py"; TEST = "tests/test_b140_loop_staged_name.py"; good = L.read_text()
ADD = "ws.withheld_beside.setdefault(d, set()).add((name, str(sha256)))"
HALT = 'self.out(f"[LOOP] {status.message}")'
F = [
 ("F1 no comma or semicolon behind a name", r"""(?![^\s'",:;)\]])""", r"""(?![^\s'":)\]])"""),
 ("F2 no [ in front of a name", r"""(?<![^\s'"/=(\[])""", r"""(?<![^\s'"/=(])"""),
 ("F3 the pair keeps the name without .json", ADD, ADD.replace("(name,", "(name.removesuffix('.json'),")),
 ("F4 the pair keeps the sum in small letters", ADD, ADD.replace("str(sha256)", "str(sha256).lower()")),
 ("H1 _halted prints around the last check", HALT, HALT.replace("self.out", "print")),
 ("H2 LoopRunner.out no longer passes the last check", "self.out = lambda text: out(shown_text(ws, text))", "self.out = out"),
 ("H3 _halted says nothing", HALT, "pass"),
 ("H4 a cut released name is shown", "if whole and whole.group(1) in released:", "if any(n.startswith(m.group(0)) for n in released) or whole and whole.group(1) in released:"),
]
def run():
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rf", "--tb=line", TEST], cwd=T, capture_output=True, text=True, timeout=90)
    return p.returncode, p.stdout.strip().splitlines()[-1], sorted(set(re.findall(r"^(?:FAILED|SUBFAILED\S*).*?::(test_\w+)", p.stdout, re.M)))
try:
    print("control", *run()[:2]); n = 0
    for label, old, new in F:
        assert good.count(old) == 1, (label, good.count(old))
        L.write_text(good.replace(old, new)); rc, last, names = run(); n += rc == 1
        print("CAUGHT    " if rc == 1 else "NOT CAUGHT", label, "|", last, "|", names)
    print("caught", n, "of", len(F))
finally:
    L.write_text(good)
print("control again", *run()[:2])
