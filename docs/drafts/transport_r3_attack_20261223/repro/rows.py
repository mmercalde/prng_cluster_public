"""The 67 rows in 12 ranges side by side, then compared with the shipped runner_all.txt. argv[1] = that log."""
from lib import *
d = copy(); cuts = [(i, min(i + 5, 67)) for i in range(1, 68, 6)]
with ThreadPoolExecutor(12) as ex: res = list(ex.map(lambda c: run(d, "--mutants", str(c[0]), str(c[1])), cuts))
rows = [l for r in res for l in r[1].splitlines() if l.startswith("#")]
ship = [l for l in Path(sys.argv[1]).read_text().splitlines() if l.startswith("#")]
print("\n".join(rows)); print("rcs", [r[0] for r in res], "rows", len(rows), "killed", sum(": killed (" in l for l in rows), "equal to the shipped rows:", rows == ship)
for a, b in zip(rows, ship):
    if a != b: print("DIFF", a, "||", b)
