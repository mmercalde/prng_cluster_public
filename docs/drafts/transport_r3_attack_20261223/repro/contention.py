"""Q5 with real load: no pause planted. Each lane is pinned to ONE core shared with N busy processes. The no-op row runs through the whole runner."""
from lib import *
def go(core, n):
    def f():
        d = copy(); noop(d)
        burn = [subprocess.Popen(["taskset", "-c", str(core), sys.executable, "-c", "while True: pass"]) for _ in range(n)]
        out = []
        try:
            r = subprocess.run(["taskset", "-c", str(core), sys.executable, str(d/"tests"/F["mut"]), "--mutants", "68", "68"], capture_output=True, text=True, timeout=300, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            out.append(f"rc={r.returncode} {r.stdout.strip()} {r.stderr.strip()[-200:]}")
        except subprocess.TimeoutExpired: out.append("not finished in 300 s")
        finally: [b.kill() for b in burn]
        return "\n".join(out)
    return f
pool([(f"lane {i}, {n} busy processes on its core", go(4 + i, n)) for i, n in enumerate((1, 1, 2, 2, 3, 3, 5, 5))], 8)
