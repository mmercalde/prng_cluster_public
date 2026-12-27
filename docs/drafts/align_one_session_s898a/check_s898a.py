"""s898a: made-up numbers only. argv: 1 = a git-archive tree of 1238a39, 2 = an empty work folder."""
import importlib.util, json, sys, time, types
from pathlib import Path
import numpy as np
TREE, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(TREE))
import pool_contract as PC

def tell(name, call):
    try:
        out = call()
    except Exception as exc:
        out = f"{type(exc).__name__}: {str(exc)[:170]}"
    print(f"{name}: {out}")

print("## 1. a one-session practice file through main's functions")
from scripts.practice import practice_streams as G, run_practice_loop as R
from scripts import stage_release as K3
SPEC = {"calendar": {"sessions": ["midday"], "n_days": 400}}
rows, _ = G.build_practice(SPEC)
print("generator:", len(rows), "rows, sessions", sorted({r['session'] for r in rows}))
spec = WORK / "spec.json"; spec.write_text(json.dumps(SPEC))
def setup(sessions, where):
    spec.write_text(json.dumps({"calendar": {"sessions": sessions, "n_days": 400}}))
    p = WORK / where; p.mkdir()
    a = types.SimpleNamespace(spec=str(spec), controls_seed=None, holdout=5)
    return R.generate(a, p)[2:]
tell("practice setup, both sessions (rows, total)", lambda: setup(["midday", "evening"], "p2"))
tell("practice setup, midday only", lambda: setup(["midday"], "p1"))
hist, nxt = rows[:-1], rows[-1]
last = PC.latest_draw_key(hist)
print("last draw", last, "| next_draw_key", PC.next_draw_key(last), "| next row of the file", PC.draw_key(nxt))
vault = WORK / "v.json"; vault.write_text(json.dumps(rows))
print("K3's vault reader takes", K3._vault_reader(vault, last)()[0])
gidx = PC._GradingIndex(rows) if hasattr(PC, "_GradingIndex") else None
if gidx is None:
    cls = [c for c in vars(PC).values() if isinstance(c, type) and hasattr(c, "time_position")][0]
    gidx = cls(rows)
held = [PC.draw_key(r) for r in hist]
print("grader, target next midday:", PC._target_follows(held, last, PC.draw_key(nxt), gidx))
print("grader, target same evening:", PC._target_follows(held, last, PC.next_draw_key(last), gidx))
from agents.retrain_check import held_back
print("item 26 on the one-session file: leaves out", held_back(rows, 300)[0], "rows, targets", len(held_back(rows, 300)[1]))
two, _ = G.build_practice({"calendar": {"sessions": ["midday", "evening"], "n_days": 400}})
n, t = held_back(two, 300)
print("item 26 on a two-session file: leaves out", n, "rows; midday among the 300:", sum(k[1] == "midday" for k in t))
from miner.range_miner_worker import load_residue_window
f = WORK / "d.json"; f.write_text(json.dumps(rows))
for s in (["midday", "evening"], ["midday"], ["evening"]):
    tell(f"Step 1 window, option {s}", lambda: f"{len(load_residue_window(str(f), 12, s, 25))} rows")

print("## 1b. a whole date released at once (both sessions), by the loop's own two questions")
base = two[:-2]; day = two[-2:]
tgt = PC.next_draw_key(PC.latest_draw_key(base))
print("sealed for", tgt, "| stored last row", PC.draw_key(day[-1]), "| graded_draw the loop pins", PC.latest_draw_key(two),
      "| equal:", PC.latest_draw_key(two) == tgt, "| next target", PC.next_draw_key(PC.latest_draw_key(two)))
print("one release line of file order keeps the midday rows a prefix:",
      [r for r in two if r['session'] == 'midday'][:len([r for r in base if r['session'] == 'midday'])]
      == [r for r in base if r['session'] == 'midday'])

print("## 2. the skip, recomputed from window size, anchor and range")
from prng_registry import java_lcg_cpu
A, C, M = 25214903917, 11, (1 << 48) - 1

def jump(n):
    a, c = 1, 0
    for _ in range(n):
        a, c = a * A & M, (c * A + C) & M
    return a, c

def recompute(seeds, window, lo, hi, chunk=50_000):
    """best skip and match count: output i is raw number g + s + i(s+1), g = 0; strict >, lowest s wins."""
    w = np.asarray(window)
    best_s, best_n = np.zeros(len(seeds), np.int32), np.zeros(len(seeds), np.int32)
    for b in range(0, len(seeds), chunk):
        st0 = seeds[b:b + chunk].astype(np.uint64)
        bn, bs = np.zeros(len(st0), np.int32), np.zeros(len(st0), np.int32)
        for s in range(lo, hi + 1):
            a1, c1 = map(np.uint64, jump(s + 1))
            st, m = st0, np.zeros(len(st0), np.int32)
            for d in w:
                st = (st * a1 + c1) & np.uint64(M)
                m += ((st >> np.uint64(16)) & np.uint64(0xFFFFFFFF)) % np.uint64(1000) == np.uint64(d)
            up = m > bn
            bn[up], bs[up] = m[up], s
        best_s[b:b + chunk], best_n[b:b + chunk] = bs, bn
    return best_s, best_n

def kernel(seed, window, lo, hi):
    """the kernel's own loops (prng_registry.py JAVA_LCG_KERNEL, offset 0), in plain Python with float32 rates"""
    best, bs, k = np.float32(0), 0, len(window)
    for s in range(lo, hi + 1):
        raw = java_lcg_cpu(seed, s + k * (s + 1))
        n = sum(raw[s + i * (s + 1)] % 1000 == d for i, d in enumerate(window))
        r = np.float32(n) / np.float32(k)
        if r > best:
            best, bs = r, s
    return bs, float(best)

rng = np.random.default_rng(898)
seeds = rng.integers(0, 2**32, 3000, dtype=np.uint64)
W, planted = 12, rng.integers(0, 17, 40)
bad = near = 0
for j, s in enumerate(planted):                       # windows with real matches: draws of seed j at skip s, one third noise
    raw = java_lcg_cpu(int(seeds[j]), int(s) + W * (int(s) + 1))
    win = [raw[s + i * (s + 1)] % 1000 for i in range(W)]
    for i in rng.choice(W, 4, replace=False): win[i] = int(rng.integers(0, 1000))
    for lo, hi in ((0, 16), (3, 60)):
        s1, n1 = recompute(seeds[j:j + 3], win, lo, hi)
        for q in range(3):
            ks, kr = kernel(int(seeds[j + q]), win, lo, hi)
            bad += (int(s1[q]), float(np.float32(n1[q]) / np.float32(W))) != (ks, kr)
print("240 comparisons with the kernel's loops, different:", bad)
# the range matters: a survivor kept at [0, 16] whose row says [skip_min, skip_max] = [3, 60]
win = rng.integers(0, 1000, W); big = rng.integers(0, 2**32, 3_000_000, dtype=np.uint64)
s16, n16 = recompute(big, win, 0, 16); keep = n16 >= 2
s60, n60 = recompute(big[keep], win, 3, 60)
wrong = s60 != s16[keep]
print("chance survivors with 2 or more of 12 at [0,16]:", int(keep.sum()), "| another skip when [3,60] is taken:", int(wrong.sum()),
      "| of those, the match count still equals the saved one:", int((wrong & (n60 == n16[keep])).sum()))
for count, w, hi in ((1000, 12, 16), (1000, 50, 250), (1_000_000, 12, 16), (1_000_000, 50, 16)):
    t0 = time.time(); recompute(rng.integers(0, 2**32, count, dtype=np.uint64), rng.integers(0, 1000, w), 0, hi)
    print(f"cost, {count} survivors, window {w}, skip 0..{hi}: {time.time() - t0:.2f} s on one CPU core")
