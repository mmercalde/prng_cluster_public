#!/usr/bin/env python3
"""Item 7 plan v3 statistics. Synthetic only: reads no file, no draw value.
Tests are the v2 bar: chance leg = exact one-sided binomial at p0 = k/1000 (uniform p_t, so the
Poisson-binomial is a binomial); paired leg = exact one-sided sign test (McNemar) on discordant draws.
PASS = both legs reject at the same alpha_i and n >= n_min.
Sections:
 S1 Beta's block counterexample, exact.
 S2 Calibration under synthetic nulls: iid with overlap; composite nulls with one true leg;
    serial dependence (Markov repeat) with block-frozen pools.
 S3 Reuse options: alpha per node from transcript counting; power at n=5026, k=100.
 S4 Feedback leak: next challenger built from per-number hits of an earlier try (global null).
 S5 Block-level sign-flip test (replacement candidate): power and size.
 S6 Retrain cadence: origins per slice and paired power with shared pools.
"""
import itertools, math, sys
import numpy as np
from scipy.stats import binom, norm

N_A = 5026; K = 100; P0 = K / 1000

def crit_upper(n, p, a):
    c = int(binom.isf(a, n, p))
    while binom.sf(c - 1, n, p) > a: c += 1
    while c > 0 and binom.sf(c - 2, n, p) <= a: c -= 1
    return c

_mc = {}
def mcrit_vec(dmax, a):
    key = (dmax, a)
    if key in _mc: return _mc[key]
    d = np.arange(0, dmax + 1)
    m = np.ceil(binom.isf(a, np.maximum(d, 1), 0.5)).astype(int)
    m = np.maximum(m, 0)
    for _ in range(4):
        up = binom.sf(m - 1, d, 0.5) > a; m = m + up
        dn = (m > 0) & (binom.sf(m - 2, d, 0.5) <= a); m = m - dn
    m[d == 0] = 10**9
    _mc[key] = m
    return m

def and_pass(H, Bc, Ci, n, a):
    """H = challenger hits, Bc = challenger-only, Ci = incumbent-only (arrays)."""
    cc = crit_upper(n, P0, a)
    mv = mcrit_vec(n, a)
    return (H >= cc) & (Bc >= mv[Bc + Ci])

def mc_iid(n, pco, pio, pb, a, reps, rng):
    pn = 1 - pco - pio - pb
    x = rng.multinomial(n, [pco, pio, pb, pn], size=reps)
    co, io, b = x[:, 0], x[:, 1], x[:, 2]
    ok = and_pass(co + b, co, io, n, a)
    return ok.mean(), (co + b >= crit_upper(n, P0, a)).mean(), (co >= mcrit_vec(n, a)[co + io]).mean()

def se(p, r): return math.sqrt(max(p * (1 - p), 1e-12) / r)

def s1():
    print("## S1 Beta counterexample: 10 blocks x 500 identical outcomes, disjoint pools, each arm 0.10")
    n, nb, L = 5000, 10, 500
    a = 0.005
    cc = crit_upper(n, P0, a); mv = mcrit_vec(n, a)
    tot = 0.0
    for x in range(nb + 1):
        for y in range(nb - x + 1):
            z = nb - x - y
            pr = math.factorial(nb) / (math.factorial(x) * math.factorial(y) * math.factorial(z)) \
                 * 0.1**x * 0.1**y * 0.8**z
            H = L * x; Bc = L * x; Ci = L * y
            if H >= cc and Bc >= mv[Bc + Ci]: tot += pr
    print(f"chance crit {cc}; exact false PASS at alpha_i 0.005 = {tot:.5f} (Beta: >= 0.10709)")

def s2(rng):
    print("## S2 Calibration under synthetic nulls, n=5026, k=100, alpha_i 0.005, reps 400000 (iid)")
    a = 0.005; reps = 400000
    print("S2a iid uniform, both arms at chance, shared numbers s (overlap):")
    for s in (0, 50, 90):
        pb = s / 1000; pco = pio = P0 - pb
        f, c, p = mc_iid(N_A, pco, pio, pb, a, reps, rng)
        print(f"  s={s}: AND {f:.5f} (se {se(f,reps):.5f}); chance leg {c:.5f}; paired leg {p:.5f}")
    print("S2b composite, paired null true, chance null false (both arms 0.12, s=0):")
    f, c, p = mc_iid(N_A, 0.12, 0.12, 0.0, a, reps, rng)
    print(f"  AND {f:.5f} (se {se(f,reps):.5f}); paired leg alone {p:.5f}")
    print("S2c composite, chance null true, paired null false (challenger 0.10, incumbent 0.08, s=0):")
    f, c, p = mc_iid(N_A, 0.10, 0.08, 0.0, a, reps, rng)
    print(f"  AND {f:.5f} (se {se(f,reps):.5f}); chance leg alone {c:.5f}")
    print("S2d serial dependence: with prob rho draw t repeats draw t-1 (marginal uniform);")
    print("     pools frozen per block of L draws, new random pools each block, s=0; reps 4000")
    cc = crit_upper(N_A, P0, a); mv = mcrit_vec(N_A, a)
    for L in (600,):
        for rho in (0.0, 0.01, 0.05, 0.2, 0.5):
            r = 4000
            st = rng.choice(4, size=(r, N_A), p=[P0, P0, 0.0, 1 - 2 * P0])  # 0 C-only, 1 I-only, 3 none
            rep = rng.random((r, N_A)) < rho
            t = np.arange(N_A)
            rep[:, t % L == 0] = False
            rep[:, 0] = False
            idx = np.where(rep, 0, t[None, :])
            idx = np.maximum.accumulate(idx, axis=1)
            st = np.take_along_axis(st, idx, axis=1)
            co = (st == 0).sum(1); io = (st == 1).sum(1)
            ok = (co >= cc) & (co >= mv[co + io])
            print(f"  L={L} rho={rho}: AND false PASS {ok.mean():.4f} (se {se(ok.mean(), r):.4f})")

def power_and(n, lam, a, s=0, reps=200000, rng=None):
    pb = s / 1000; pco = P0 * lam - pb; pio = P0 - pb
    return mc_iid(n, pco, pio, pb, a, reps, rng)[0]

def lam80(n, a, s=0, rng=None, reps=60000):
    lo, hi = 1.0, 2.5
    for _ in range(14):
        mid = (lo + hi) / 2
        if power_and(n, mid, a, s, reps, rng) >= 0.8: hi = mid
        else: lo = mid
    return hi

def s3(rng):
    print("## S3 Reuse options: nodes in the transcript tree and alpha per node (alpha 0.05, 10 tries)")
    T, A = 10, 0.05
    rows = []
    for q in (1, 2, 3, 10):
        nodes = sum(sum(math.comb(j - 1, i) for i in range(0, min(q - 1, j - 1) + 1)) for j in range(1, T + 1))
        rows.append((f"tree, at most {q} PASS per slice", nodes, A / nodes))
    rows.insert(0, ("one pre-declared test", 1, A))
    rows.insert(1, ("fixed family of 3, Bonferroni", 3, A / 3))
    rows.insert(2, ("fixed family of 10 / R1 one PASS closes", 10, A / 10))
    print("option | nodes | alpha_i | lam80 (AND, s=0) | AND power lam 1.2 | lam 1.3")
    for name, nodes, ai in rows:
        l80 = lam80(N_A, ai, 0, rng)
        p12 = power_and(N_A, 1.2, ai, 0, 200000, rng); p13 = power_and(N_A, 1.3, ai, 0, 200000, rng)
        print(f"{name} | {nodes} | {ai:.3g} | {l80:.3f} | {p12:.3f} | {p13:.3f}")
    print("weighted tree q=2: 0.04 on the 10 all-FAIL nodes (0.004 each), 0.01 on 45 post-PASS nodes:")
    for ai in (0.004, 0.01 / 45):
        print(f"  alpha {ai:.3g}: lam80 {lam80(N_A, ai, 0, rng):.3f}")

def s4(rng):
    print("## S4 Feedback leak, global null (uniform iid draws), reps 4000")
    print("try 1 grades challenger C1 (random 100); its per-number hit counts are visible;")
    print("try 2 challenger C2 = C1 minus its r least-hit numbers plus r random outsiders; incumbent random")
    a = 0.005; reps = 4000
    cc = crit_upper(N_A, P0, a); mv = mcrit_vec(N_A, a)
    for r_sw in (0, 10, 30):
        fp = 0
        for _ in range(reps):
            counts = rng.multinomial(N_A, np.full(1000, 1 / 1000))
            perm = rng.permutation(1000)
            C1 = perm[:100]; out = perm[100:]
            inc = rng.choice(1000, 100, replace=False)
            worst = C1[np.argsort(counts[C1])[:r_sw]] if r_sw else np.array([], int)
            add = rng.choice(out, r_sw, replace=False) if r_sw else np.array([], int)
            C2 = np.setdiff1d(C1, worst); C2 = np.concatenate([C2, add])
            inC = np.zeros(1000, bool); inC[C2] = True
            inI = np.zeros(1000, bool); inI[inc] = True
            H = counts[inC].sum(); co = counts[inC & ~inI].sum(); io = counts[inI & ~inC].sum()
            fp += (H >= cc) and (co >= mv[co + io])
        print(f"  r={r_sw}: false PASS of C2 {fp/reps:.4f} (same draws reused; se {se(fp/reps, reps):.4f})")

def signflip_power(n, L, lam, a, reps, rng, s=0):
    m = n // L
    pb = s / 1000; pco = P0 * lam - pb; pio = P0 - pb
    x = rng.multinomial(L, [pco, pio, pb, 1 - pco - pio - pb], size=(reps, m))
    d = x[..., 0] - x[..., 1]
    signs = np.array(list(itertools.product([1, -1], repeat=m))) if m <= 16 else None
    obs = d.sum(1)
    if signs is not None:
        allsums = d @ signs.T  # reps x 2^m
        p = (allsums >= obs[:, None]).mean(1)
    else:
        sg = rng.choice([1, -1], size=(4000, m))
        p = ((d @ sg.T) >= obs[:, None]).mean(1)
    return (p <= a).mean(), m

def s5(rng):
    print("## S5 Block sign-flip test on per-block (challenger - incumbent) hits, alpha 0.005, s=0")
    print("     (exact under arm exchangeability within each block; any within-block dependence)")
    for L in (600, 300):
        for lam in (1.0, 1.2, 1.3):
            pw, m = signflip_power(N_A, L, lam, 0.005, 4000, rng)
            print(f"  L={L} blocks={m} lam={lam}: reject rate {pw:.4f}")
    print("  note: blocks=8 gives min p 1/256=0.0039; only the all-positive pattern can reject at 0.005")

def s6(rng):
    print("## S6 Retrain cadence: origins over slice A (5,026 draws) and paired power with shared pools")
    for c in (10, 30, 100, 300, 600):
        print(f"  cadence {c} draws: about {math.ceil(N_A / c)} retrain origins (x{math.ceil(N_A/c)/math.ceil(N_A/600):.0f} the 600-draw count)")
    print("  AND and paired power, stale arm at chance, fresh lift lam, s shared numbers:")
    for s in (0, 50, 90):
        for lam in (1.05, 1.1, 1.2):
            pb = s / 1000; pco = P0 * lam - pb; pio = P0 - pb
            f, c, p = mc_iid(N_A, pco, pio, pb, 0.005, 200000, rng)
            print(f"  s={s} lam={lam}: AND {f:.3f}; paired {p:.3f}; chance {c:.3f}")

def s7(rng):
    print("## S7 Effective Chapter 13 retrain cadence (synthetic hits at rate h, reps 200 x 20000 draws)")
    print("     rules: cooldown 3 counted cycles after a reset; miss trigger at streak >= 5;")
    print("     N-draws trigger at counter >= 10; counter evaluated then incremented; a retrain resets")
    for h in (0.02, 0.10, 0.12):
        gaps = []
        for _ in range(200):
            hits = rng.random(20000) < h
            streak = 0; ctr = 0; last = -1; since = None
            for t in range(20000):
                streak = 0 if hits[t] else streak + 1
                cooling = since is not None and ctr < 3
                fire = (not cooling) and (streak >= 5 or ctr >= 10)
                ctr += 1
                if fire:
                    if last >= 0: gaps.append(t - last)
                    last = t; ctr = 0; since = t
        g = np.array(gaps)
        print(f"  hit rate {h}: mean gap {g.mean():.2f} draws; median {np.median(g):.0f}; "
              f"retrains over 5,026 draws about {5026 / g.mean():.0f}")

if __name__ == "__main__":
    rng = np.random.default_rng(20261201)
    which = sys.argv[1:] or ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]
    for w in which:
        globals()[w]() if w == "s1" else globals()[w](rng)
