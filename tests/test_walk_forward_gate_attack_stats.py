"""Attack s97x, area 5: the statistics of agents/walk_forward_gate_stats.py checked against an
independent computation written here (pure Python: math.comb, Fraction, lgamma; no scipy, no
code from the unit). Synthetic data only. Run:
    python -m pytest -q tests/test_walk_forward_gate_attack_stats.py
[s99f] Ported from attack s97x (attack_item7/tests/test_attack_stats.py); the tree under test is this repository.
A test that FAILS marks a measured defect; the docstring says which finding (ST-n)."""
import itertools
import math
import os
import sys
from fractions import Fraction

import numpy as np
import pytest

TREE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")   # [s99f] this repository
sys.path.insert(0, os.path.abspath(TREE))
from agents import walk_forward_gate_stats as S  # noqa: E402

ALPHA, BUDGET = 0.05, 10
NODE = ALPHA / BUDGET


# ------------------------------------------------------------ independent references -----
def ref_upper_tail(x, n, p):
    """P(X >= x), X ~ Bin(n, p); p a Fraction. Exact, computed as 1 - lower CDF (the unit sums
    the upper side), so a shared summation slip would not cancel."""
    if x <= 0:
        return Fraction(1)
    if x > n:
        return Fraction(0)
    q = 1 - p
    low = sum(math.comb(n, j) * p ** j * q ** (n - j) for j in range(0, x))
    return 1 - low


def ref_upper_tail_log(x, n, p):
    """Float reference for large n: log-space terms, math.fsum."""
    if x <= 0:
        return 1.0
    if x > n:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                      + j * lp + (n - j) * lq) for j in range(x, n + 1)]
    return math.fsum(terms)


def ref_signflip(vals):
    vals = [Fraction(v).limit_denominator(10 ** 9) for v in vals]
    obs = sum(vals)
    cnt = 0
    for signs in itertools.product((1, -1), repeat=len(vals)):
        if sum(s * v for s, v in zip(signs, vals)) >= obs:
            cnt += 1
    return Fraction(cnt, 2 ** len(vals))


def ref_wealth(hc, hi, lam):
    w, mx = Fraction(1), Fraction(1)
    lam = Fraction(lam).limit_denominator(10 ** 9)
    for c, i in zip(hc, hi):
        w *= 1 + lam * (c - i)
        mx = max(mx, w)
    return w, mx


def close(a, b, rel=1e-9, abs_=1e-15):
    return abs(float(a) - float(b)) <= max(abs_, rel * abs(float(b)))


# ------------------------------------------------------------------------ the tests -------
CHANCE_GRID = [(0, 1, 100), (1, 1, 100), (0, 3, 100), (3, 3, 100), (2, 7, 20), (0, 50, 300),
               (50, 50, 300), (13, 40, 300), (100, 1000, 100), (128, 1000, 100),
               (131, 1000, 100), (0, 1000, 100), (1000, 1000, 100), (40, 300, 100)]


@pytest.mark.parametrize("hits,n,k", CHANCE_GRID)
def test_ST0_chance_leg_matches_exact(hits, n, k):
    """Control. chance_leg_p == exact Bin(n, k/1000) upper tail (zero hits, all hits, tiny n)."""
    ref = ref_upper_tail(hits, n, Fraction(k, 1000))
    assert close(S.chance_leg_p(hits, n, k), ref)


@pytest.mark.parametrize("hits,n,k", [(560, 5026, 100), (600, 5026, 100), (540, 5026, 100),
                                      (1150, 5026, 200), (1650, 5026, 300), (510, 5026, 100)])
def test_ST0_chance_leg_large_n(hits, n, k):
    """Control at slice A's size (5,026 draws), k = 100 / 200 / 300."""
    assert close(S.chance_leg_p(hits, n, k), ref_upper_tail_log(hits, n, k / 1000), rel=1e-8)


@pytest.mark.parametrize("dc,di", [(0, 0), (0, 5), (5, 0), (1, 1), (3, 2), (10, 3), (17, 4),
                                   (300, 250), (40, 40), (1, 0), (0, 1)])
def test_ST0_paired_leg_matches_exact(dc, di):
    """Control. Sign test on discordant draws; ties (both hit, both miss) never enter it."""
    nd = dc + di
    ref = Fraction(1) if nd == 0 else ref_upper_tail(dc, nd, Fraction(1, 2))
    assert close(S.paired_leg_p(dc, di), ref)


def test_ST0_recompute_agrees_with_reference():
    """Control. The unit's own recompute_exact agrees with this file's reference."""
    for hits, n, k, dc, di in [(0, 10, 100, 0, 0), (7, 20, 300, 4, 1), (130, 1000, 100, 60, 35)]:
        r = S.recompute_exact(hits, n, k, dc, di)
        assert close(r["p_chance"], ref_upper_tail(hits, n, Fraction(k, 1000)))
        nd = dc + di
        assert close(r["p_paired"], 1 if nd == 0 else ref_upper_tail(dc, nd, Fraction(1, 2)))


@pytest.mark.parametrize("seed", range(12))
def test_ST0_block_signflip_matches_bruteforce(seed):
    """Control. Includes zero-valued blocks and repeated values (ties count as >=)."""
    rng = np.random.default_rng(seed)
    b = int(rng.integers(1, 11))
    vals = rng.integers(-4, 5, size=b).astype(float)
    if seed % 3 == 0:
        vals[0] = 0.0
    if seed % 4 == 0:
        vals = np.abs(vals)
    assert close(S.block_signflip_p(vals), ref_signflip(vals))


def test_ST0_block_signflip_float_residuals():
    """Control. Residuals of the form hits - L*k/1000 (not exact in binary floating point)."""
    L, k = [628] * 6 + [629] * 2, 100
    hits = [63, 61, 70, 59, 66, 63, 64, 62]
    vals = [h - l * k / 1000 for h, l in zip(hits, L)]
    exact = [Fraction(h) - Fraction(l * k, 1000) for h, l in zip(hits, L)]
    assert close(S.block_signflip_p(vals), ref_signflip(exact))


@pytest.mark.parametrize("seed", range(6))
def test_ST0_supermartingale_wealth(seed):
    """Control. Wealth path, max wealth and reject flag against Fraction arithmetic,
    lambda 0.5 and 1.0 (lambda 1 with an incumbent-only draw sends wealth to 0 for good)."""
    rng = np.random.default_rng(100 + seed)
    n = 400
    hc = (rng.random(n) < 0.16).astype(int)
    hi = (rng.random(n) < 0.10).astype(int)
    for lam in (0.5, 1.0, 0.0):
        r = S.supermartingale_paired(hc, hi, {"rule": "fixed", "value": lam}, NODE)
        w, mx = ref_wealth(hc, hi, lam)
        assert close(r["max_wealth"], mx, rel=1e-9)
        assert close(r["final_wealth"], w, rel=1e-9, abs_=1e-300)
        assert r["reject"] == (mx >= Fraction(1) / Fraction(NODE).limit_denominator(10 ** 6))


def test_ST0_decide_exhaustive_tiny_n():
    """Control. Every pair of hit vectors for n = 1..5: p-values and verdict equal the reference
    (PASS iff n >= n_min and both legs <= node alpha); zero hits and ties included."""
    for n in range(1, 6):
        for hc in itertools.product((0, 1), repeat=n):
            for hi in itertools.product((0, 1), repeat=n):
                for k, n_min, node in ((300, 1, 0.5), (300, 3, 0.2), (100, 6, 0.9)):
                    v = S.decide(hc, hi, [0] * n, k=k, pass_test="per_draw_exact",
                                 node_alpha=node, n_min=n_min)
                    pc = ref_upper_tail(sum(hc), n, Fraction(k, 1000))
                    dc = sum(1 for a, b in zip(hc, hi) if a == 1 and b == 0)
                    di = sum(1 for a, b in zip(hc, hi) if a == 0 and b == 1)
                    pp = Fraction(1) if dc + di == 0 else ref_upper_tail(dc, dc + di, Fraction(1, 2))
                    assert close(v["p_chance"], pc) and close(v["p_paired"], pp)
                    want = "INSUFFICIENT" if n < n_min else (
                        "PASS" if (pc <= Fraction(node).limit_denominator(10 ** 6)
                                   and pp <= Fraction(node).limit_denominator(10 ** 6)) else "FAIL")
                    assert v["verdict"] == want, (n, hc, hi, k, n_min, node, v)


def test_ST0_exact_size_of_per_draw_legs():
    """Control. Exact size of each per-draw leg at node alpha 0.005: chance leg for n = 1000 and
    5026 (k = 100), sign test for nd = 1..400. Every size <= node alpha."""
    for n in (1000, 5026):
        p = 0.1
        # smallest x with tail <= NODE; size = tail(x)
        x = next(x for x in range(int(n * p), n + 1) if ref_upper_tail_log(x, n, p) <= NODE)
        assert ref_upper_tail_log(x, n, p) <= NODE
        assert S.chance_leg_p(x - 1, n, 100) > NODE
    for nd in range(1, 401):
        size = sum(Fraction(math.comb(nd, j), 2 ** nd) for j in range(nd + 1)
                   if S.paired_leg_p(j, nd - j) <= NODE)
        assert size <= Fraction(NODE).limit_denominator(10 ** 6), nd


def _signflip_chance_size(L, k, node, reps, seed):
    """Monte Carlo size of the block_signflip CHANCE leg under N0 (each draw hits the
    challenger's distinct-k pool with probability k/1000, independent): rows of
    per-block (hits - L*k/1000), the unit's block_signflip_p, share with p <= node."""
    rng = np.random.default_rng(seed)
    L = np.asarray(L)
    hits = rng.binomial(L[None, :], k / 1000, size=(reps, len(L)))
    res = hits - L[None, :] * k / 1000
    signs = np.array(list(itertools.product((1, -1), repeat=len(L))), dtype=float)
    sums = res @ signs.T
    obs = res.sum(axis=1)
    p = (sums >= obs[:, None] - 1e-9).sum(axis=1) / len(signs)
    return float((p <= node).mean())


def test_ST1_block_signflip_chance_leg_exact_size_declared_geometry():
    """Control at the slice A geometry (6 x 628 + 2 x 629): the chance leg rejects exactly when
    all 8 residuals are > 0; exact size = prod P(Bin(L,.1) > L/10) = 0.00459 <= 0.005."""
    L = [628] * 6 + [629] * 2
    size = 1.0
    for l in L:
        size *= ref_upper_tail_log(math.floor(l / 10) + 1, l, 0.1)
    assert size <= NODE
    mc = _signflip_chance_size(L, 100, NODE, 400_000, 1)
    assert abs(mc - size) < 6 * math.sqrt(size / 400_000)


def test_ST1_block_signflip_chance_leg_size_other_geometry_measured():
    """ST-1 measurement (kept from the attack; it measures the METHOD, not the code, so it is a
    fact, not a gate): at 8 origins of 309 draws the sign-flip chance leg's exact size under N0
    is prod P(Bin(309,.1) >= 31) = 0.5202^8 = 0.0054 > node alpha 0.005 (Monte Carlo agrees)."""
    L = [309] * 8
    size = 1.0
    for l in L:
        size *= ref_upper_tail_log(math.floor(l / 10) + 1, l, 0.1)
    mc = _signflip_chance_size(L, 100, NODE, 400_000, 2)
    assert size > NODE and abs(mc - size) < 6 * math.sqrt(size / 400_000), (size, mc)


def _ref_combined_chance_size(L, k=100, node=NODE):
    """Independent (pure Python, lgamma) exact size under N0 of a chance leg that rejects iff
    every block residual H_b - L_b q is > 0 AND the pooled binomial tail P(Bin(n, q) >= H) is
    <= node: convolution of the block binomials truncated to H_b > L_b q, summed from x*."""
    q = k / 1000
    n = sum(L)
    x_star = next(x for x in range(int(n * q), n + 2) if x > n or ref_upper_tail_log(x, n, q) <= node)
    lq, lp = math.log1p(-q), math.log(q)
    dist = [1.0]
    for b in L:
        lo = math.floor(b * q + 1e-9) + 1
        pmf = [0.0] * (b + 1)
        for h in range(lo, b + 1):
            pmf[h] = math.exp(math.lgamma(b + 1) - math.lgamma(h + 1) - math.lgamma(b - h + 1)
                              + h * lp + (b - h) * lq)
        new = [0.0] * (len(dist) + b)
        for i, a in enumerate(dist):
            if a:
                for h in range(lo, b + 1):
                    new[i + h] += a * pmf[h]
        dist = new
    return math.fsum(dist[x_star:]) if x_star <= n else 0.0


def test_ST1_block_signflip_chance_leg_size_other_geometry():
    """ST-1 (FAILS on the defect) [s99f port]. The original attack test asserted that the
    sign-flip chance leg's exact size at 8 x 309 is <= node alpha; that is a fact about the
    method (it is 0.0054, kept as the measurement above), so no code could make it pass. Lead
    decision (s99f, brief/plan v3 Q1.D, U2 READY D8 "the chance leg stays the exact binomial"):
    the chance leg's exact size at the declared geometry must be <= node alpha. The fixed leg is
    the sign flip AND the exact binomial. Checked here: (1) the module reports the leg's exact
    size equal to an independent computation and <= node alpha, at 8 x 309 and at slice A's
    geometry; (2) the discriminating case: every block one hit above expectation (31 of 309),
    incumbent no hit -- the sign-flip-only leg PASSes it (p = 1/256) while the pooled hit rate
    is at chance (binomial p ~ 0.49); decide() must not PASS."""
    fn = getattr(S, "chance_leg_size", None)
    assert fn is not None, "the stats module computes no exact chance-leg size"
    for L in ([309] * 8, [628] * 6 + [629] * 2):
        ref = _ref_combined_chance_size(L)
        got = fn(L, 100, 1000, NODE, "block_signflip")
        assert got["exact"] is not None and abs(got["exact"] - ref) <= 1e-12 + 1e-9 * ref, (L, got, ref)
        assert ref <= NODE and got["upper_bound"] <= NODE, (L, got, ref)
    L = [309] * 8
    bid = np.repeat(np.arange(8), L)
    n = int(sum(L))
    hc = np.zeros(n, int)
    for b in range(8):
        hc[b * 309: b * 309 + 31] = 1
    v = S.decide(hc, np.zeros(n, int), bid, k=100, pass_test="block_signflip", node_alpha=NODE,
                 n_min=1000)
    assert v["verdict"] != "PASS", ("a challenger at chance (31/309 per block) PASSes the "
                                    "sign-flip chance leg", v["p_chance"])
    # control: a real lift still passes at 8 x 309
    hc2 = np.zeros(n, int)
    for b in range(8):
        hc2[b * 309: b * 309 + 60] = 1
    v2 = S.decide(hc2, np.zeros(n, int), bid, k=100, pass_test="block_signflip", node_alpha=NODE,
                  n_min=1000)
    assert v2["verdict"] == "PASS", v2


def test_ST2_block_signflip_with_7_origins_can_never_pass():
    """ST-2 (FAILS on the defect). With B <= 7 origins the smallest sign-flip p is 1/2^B >= 1/128
    = 0.0078 > node alpha 0.005, so decide() returns FAIL for the most extreme data possible
    (challenger hits every draw, incumbent none) and nothing in decide or the calibration rule
    (false-pass only) reports that the test has no power at this geometry."""
    L = [200] * 7
    bid = np.repeat(np.arange(7), L)
    n = int(sum(L))
    v = S.decide(np.ones(n, int), np.zeros(n, int), bid, k=100, pass_test="block_signflip",
                 node_alpha=NODE, n_min=1000)
    assert v["verdict"] == "PASS" or v.get("refused_geometry"), v["p_chance"]


def _composite_null_rate(reps, seed):
    """Independent simulation of Beta's R2 Q2 composite (6 x 628 + 2 x 629; disjoint pools each
    hit w.p. 0.20; after an origin boundary where the running sign-test tail <= 0.005 both arms
    use ONE pool). Per draw categories, not pools: before switch c-only .2, i-only .2;
    after switch no discordant draws. Returns the share with paired p <= node alpha
    (the chance leg is ~always met: challenger hit rate .2 against k/1000 = .1)."""
    rng = np.random.default_rng(seed)
    L = [628] * 6 + [629] * 2
    out = 0
    for _ in range(reps):
        dc = di = 0
        switched = False
        for l in L:
            if not switched:
                u = rng.random(l)
                dc += int((u < 0.2).sum())
                di += int(((u >= 0.2) & (u < 0.4)).sum())
            nd = dc + di
            tail = 1.0 if nd == 0 else S.paired_leg_p(dc, di)
            switched |= tail <= 0.005
        out += S.paired_leg_p(dc, di) <= NODE
    return out / reps


def test_ST3_composite_null_reproduces_recorded_rate():
    """Recorded case (Beta R2 Q2; brief §4.1 says per_draw_exact must reproduce ~1.9 %): an
    independent simulation gives the same order. This is a status check of the recorded
    anti-conservative case, not a new finding: it PASSES when the rate is 1.5-2.4 %."""
    r = _composite_null_rate(20_000, 7)
    assert 0.015 <= r <= 0.024, r
