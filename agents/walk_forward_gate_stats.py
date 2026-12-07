"""walk_forward_gate_stats.py -- statistics of the item 7 walk-forward gate (Lane 1, unit U2).

Build brief BUILD_BRIEF_ITEM7_LANE1_20261201.md §3.2, §4.1 (Q2 rows); plan v3 §B.3, §Q1.D.
CPU only. Launches nothing. Makes NO claim about TFM: it computes test p-values on pairs of
per-draw membership hits and measures, on SYNTHETIC draws only, how often the gate's own
pools -> verdict path passes under declared nulls (calibration, G19b).

Legs (both must hold, each at the node alpha):
  chance leg  : exact one-sided binomial, H = challenger hits on n common draws, p = k/draw_space
                (equal distinct k on every pair is a precondition checked by the aggregator).
  paired leg  : `pass_test`
      per_draw_exact      exact one-sided sign test on discordant draws,
                          binom.sf(disc_c - 1, nd, 0.5) -- the formula of e2e_grader.py:873-874.
      block_signflip      exact randomisation over the 2^B sign flips of per-block
                          (challenger - incumbent) hit differences. Chance leg [s99f ST-1]: the
                          sign flip of per-block (hits - expected) (plan v3 Q1.D) AND the exact
                          binomial; p_chance = max of the two. The sign flip alone assumes a
                          symmetric block residual, and the binomial residual is not symmetric:
                          at 8 blocks of 309 draws its exact size under N0 is 0.0054 > 0.005
                          (attack s97x ST-1). Requiring the exact binomial as well (it "stays
                          the exact binomial", READY_ITEM7_U2 D8, plan v3 Q1.D "Declared nulls")
                          bounds the leg's size under N0 by the binomial's exact size, <= node
                          alpha at every geometry; `chance_leg_size` computes it.
      test_supermartingale  wealth W_t = prod (1 + lambda_t (h_c - h_i)), predictable
                          0 <= lambda_t <= 1 (config `supermartingale_lambda`), reject when
                          max_t W_t >= 1/node_alpha (Ville). Beta R2 Q2. The chance leg stays the
                          exact binomial, which is exact under N0 for any causal pools (plan
                          v3 Q1.D "Declared nulls").

Independent recompute (G19): `recompute_exact` uses integer/rational arithmetic only (no scipy)
and must agree with the scipy path to 1e-12.
[s106a owner ruling 1] `recompute_signflip_exact` is the block_signflip counterpart: full
enumeration of the 2^B sign flips in plain integers, up to config signflip_crosscheck_max_blocks;
the gate (aggregate) refuses a try whose two p-values differ by more than
signflip_crosscheck_tolerance, and records "not run" above the max.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from fractions import Fraction
from itertools import product

import numpy as np
from scipy.stats import beta as _beta
from scipy.stats import binom

STATS_VERSION = "walk_forward_gate_stats 1.1.0 (item 7 Lane 1 U2; s99f ST-1 chance leg AND binomial, ST-2)"
PASS_TESTS = ("per_draw_exact", "block_signflip", "test_supermartingale")
CALIBRATION_RULES = ("upper95_le_node_alpha",)
CAL_SCHEMA = "tfm.gate.calibration.v1"
REQUIRED_SCENARIOS = ("N0", "one_true_leg_paired", "one_true_leg_chance", "repeat_rho_0.01",
                      "repeat_rho_0.05", "cross_origin_correlation", "session_heterogeneity",
                      "real_arm_regenerated")
REPORT_ONLY_SCENARIOS = ("beta_block_case", "adaptive_overlap_composite")
ALL_SCENARIOS = REQUIRED_SCENARIOS + REPORT_ONLY_SCENARIOS
# [s99f4 X2-1] The settings a calibration geometry is built from besides pass_test and the block
# lengths (geometry_record). A try's declared geometry carries them (planned_geometry,
# `calibration_basis`), so the apply-time check uses the values the try was declared under,
# never those of a config loaded later.
CAL_BASIS_KEYS = ("primary_k", "draw_space", "node_alpha", "n_min", "supermartingale_lambda")


class StatsError(Exception):
    code = "STATS_ERROR"

    def __init__(self, code, detail):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


# ----------------------------------------------------------------------------- legs -------
def chance_leg_p(hits: int, n: int, k: int, draw_space: int = 1000) -> float:
    """P(X >= hits), X ~ Binomial(n, k/draw_space). Exact (scipy)."""
    if n <= 0:
        return 1.0
    return float(binom.sf(hits - 1, n, k / draw_space))


def paired_leg_p(disc_c: int, disc_i: int) -> float:
    """Exact one-sided sign test on discordant draws, as e2e_grader.py:873-874."""
    nd = disc_c + disc_i
    return 1.0 if nd == 0 else float(binom.sf(disc_c - 1, nd, 0.5))


_SIGN_CACHE: dict = {}


def _signs(b: int) -> np.ndarray:
    if b not in _SIGN_CACHE:
        _SIGN_CACHE[b] = np.array(list(product((1, -1), repeat=b)), dtype=np.int64)
    return _SIGN_CACHE[b]


def block_signflip_p(block_values, max_blocks: int = 24) -> float:
    """Exact one-sided sign-flip p: share of the 2^B flips whose sum is >= the observed sum."""
    v = np.asarray(block_values, dtype=np.float64)
    b = len(v)
    if b == 0:
        return 1.0
    if b > max_blocks:
        raise StatsError("AGGREGATE_REFUSED", f"block_signflip with {b} blocks > max {max_blocks}")
    if not np.all(np.isfinite(v)):                  # [s99f4 X2-8] NaN compares False: p would be 0
        raise StatsError("AGGREGATE_REFUSED", "block_signflip block values are not all finite")
    obs = v.sum()
    sums = _signs(b) @ v
    return float(np.count_nonzero(sums >= obs - 1e-9)) / float(len(sums))


def lambda_sequence(rule: dict, n: int) -> np.ndarray:
    """Predictable bet fractions. Only the declared rule `fixed` is built; anything else refuses."""
    if not isinstance(rule, dict) or rule.get("rule") != "fixed":
        raise StatsError("CONFIG_BAD_VALUE", f"supermartingale_lambda rule {rule!r} not built "
                                             f"(only {{'rule':'fixed','value':x}})")
    lam = rule.get("value")
    if isinstance(lam, bool) or not isinstance(lam, (int, float)) or not 0.0 <= lam <= 1.0:
        raise StatsError("CONFIG_BAD_VALUE", f"supermartingale_lambda value {lam!r} not in [0, 1]")
    return np.full(n, float(lam))


def supermartingale_paired(h_c, h_i, rule: dict, alpha: float) -> dict:
    h_c = np.asarray(h_c, dtype=np.int64)
    h_i = np.asarray(h_i, dtype=np.int64)
    lam = lambda_sequence(rule, len(h_c))
    if len(h_c) == 0:
        return {"max_wealth": 1.0, "final_wealth": 1.0, "reject": False, "p_equiv": 1.0}
    logw = np.cumsum(np.log1p(lam * (h_c - h_i)))   # factor >= 0 since lam <= 1
    mx = float(np.exp(logw.max())) if np.isfinite(logw.max()) else 0.0
    mx = max(mx, 1.0)                               # W_0 = 1
    return {"max_wealth": mx, "final_wealth": float(np.exp(logw[-1])),
            "reject": bool(mx >= 1.0 / alpha), "p_equiv": float(min(1.0, 1.0 / mx))}


def signflip_reject_count(n_blocks: int, node_alpha: float) -> int:
    """[s99f] attack ST-2: the largest number m of the 2^B flips that may reach the observed sum
    for p = m / 2^B <= node_alpha. m == 0: no data can pass at this geometry."""
    return int(math.floor(node_alpha * (2 ** n_blocks) + 1e-9))


def binomial_critical(n: int, k: int, draw_space: int, node_alpha: float) -> int:
    """x*: the smallest hit count on n draws whose exact upper tail P(H >= x*) is <= node_alpha
    (n + 1 when none is)."""
    q = k / draw_space
    x = max(0, min(n + 1, int(binom.isf(node_alpha, n, q)) - 2)) if n > 0 else 1
    while x > 0 and x - 1 <= n and float(binom.sf(x - 2, n, q)) <= node_alpha:
        x -= 1
    while x <= n and float(binom.sf(x - 1, n, q)) > node_alpha:
        x += 1
    return x


def binomial_size(n: int, k: int, draw_space: int, node_alpha: float) -> float:
    """Exact size under N0 of the one-sided binomial chance leg on n draws: P(H >= x*)."""
    if n <= 0:
        return 0.0
    x = binomial_critical(n, k, draw_space, node_alpha)
    return float(binom.sf(x - 1, n, k / draw_space)) if x <= n else 0.0


def chance_leg_size(block_lengths, k: int, draw_space: int, node_alpha: float,
                    pass_test: str) -> dict:
    """[s99f attack ST-1] Size under N0 (each draw hits a distinct-k pool with probability
    k/draw_space, independently: plan v3 Q1.D) of the chance leg `decide` uses, at this geometry.
    Returns {"exact": float | None, "upper_bound": float, "how": str}.

    per_draw_exact / test_supermartingale: the exact binomial; exact = its size.
    block_signflip: the leg rejects iff the sign flip AND the binomial reject. m = number of the
    2^B flips allowed to reach the observed sum (signflip_reject_count). m == 0: nothing rejects
    (exact 0). m == 1: the flip rejects exactly when every block residual H_b - L_b q is > 0, so
    exact = P(all H_b > L_b q and sum H >= x*), by convolution of the truncated block binomials.
    m >= 2: no closed form here; upper_bound = the binomial's exact size (the AND can only lower
    it). In every case upper_bound <= node_alpha."""
    L = [int(x) for x in block_lengths]
    n = int(sum(L))
    bsize = binomial_size(n, k, draw_space, node_alpha)
    if pass_test != "block_signflip":
        return {"exact": bsize, "upper_bound": bsize, "how": "binomial"}
    m = signflip_reject_count(len(L), node_alpha)
    if m == 0:
        return {"exact": 0.0, "upper_bound": 0.0, "how": "signflip_cannot_reject"}
    if m >= 2:
        return {"exact": None, "upper_bound": bsize, "how": "binomial_bound"}
    q = k / draw_space
    dist = np.array([1.0])
    for b in L:
        lo = int(math.floor(b * q + 1e-9)) + 1                  # residual strictly > 0
        pmf = np.zeros(b + 1)
        if lo <= b:
            h = np.arange(lo, b + 1)
            pmf[lo:] = binom.pmf(h, b, q)
        dist = np.convolve(dist, pmf)
    x = binomial_critical(n, k, draw_space, node_alpha)
    exact = float(dist[x:].sum()) if x <= n else 0.0
    return {"exact": exact, "upper_bound": bsize, "how": "signflip_all_positive_and_binomial"}


# ----------------------------------------------------------------------------- decide -----
def decide(h_c, h_i, block_id, *, k: int, pass_test: str, node_alpha: float, n_min: int,
           draw_space: int = 1000, lam_rule: dict | None = None, max_blocks: int = 24) -> dict:
    """The gate's one verdict core, from per-draw hit arrays on COMMON graded draws.

    Used by the aggregator (rows -> arrays -> decide) and by the calibration harness
    (pools -> membership hits -> decide), so G19b measures the gate's own path.
    """
    if pass_test not in PASS_TESTS:
        raise StatsError("CONFIG_BAD_VALUE", f"pass_test {pass_test!r} not in {PASS_TESTS}")
    h_c = np.asarray(h_c, dtype=np.int64)
    h_i = np.asarray(h_i, dtype=np.int64)
    bid = np.asarray(block_id, dtype=np.int64)
    n = int(len(h_c))
    hits_c, hits_i = int(h_c.sum()), int(h_i.sum())
    disc_c = int(np.count_nonzero((h_c == 1) & (h_i == 0)))
    disc_i = int(np.count_nonzero((h_c == 0) & (h_i == 1)))
    out = {"pass_test": pass_test, "node_alpha": node_alpha, "n_common": n, "k": k,
           "hits_challenger": hits_c, "hits_incumbent": hits_i,
           "discordant_challenger_only": disc_c, "discordant_incumbent_only": disc_i,
           "expected_hits": n * k / draw_space}
    if pass_test == "block_signflip":
        blocks = np.unique(bid)
        d = [float((h_c[bid == b] - h_i[bid == b]).sum()) for b in blocks]
        r = [float(h_c[bid == b].sum() - (bid == b).sum() * k / draw_space) for b in blocks]
        p_paired = block_signflip_p(d, max_blocks)
        # [s99f ST-1] chance leg: the sign flip AND the exact binomial (see module docstring)
        p_sf = block_signflip_p(r, max_blocks)
        p_bin = chance_leg_p(hits_c, n, k, draw_space)
        out["p_chance_signflip"] = p_sf
        out["p_chance_binomial"] = p_bin
        p_chance = max(p_sf, p_bin)
        out["n_blocks"] = int(len(blocks))
        # [s99f ST-2] with 2^-B > node alpha no data can pass; reported, never a PASS
        if signflip_reject_count(len(blocks), node_alpha) == 0:
            out["refused_geometry"] = (f"block_signflip with {len(blocks)} blocks: the smallest "
                                       f"p is 1/2^{len(blocks)} > node alpha {node_alpha}")
    else:
        p_chance = chance_leg_p(hits_c, n, k, draw_space)
        if pass_test == "per_draw_exact":
            p_paired = paired_leg_p(disc_c, disc_i)
        else:
            sm = supermartingale_paired(h_c, h_i, lam_rule or {}, node_alpha)
            out["supermartingale"] = sm
            p_paired = sm["p_equiv"]
    out["p_chance"] = p_chance
    out["p_paired"] = p_paired
    if n < n_min or out.get("refused_geometry"):
        out["verdict"] = "INSUFFICIENT"
    else:
        ok_chance = p_chance <= node_alpha
        ok_paired = (out["supermartingale"]["reject"] if pass_test == "test_supermartingale"
                     else p_paired <= node_alpha)
        out["verdict"] = "PASS" if (ok_chance and ok_paired) else "FAIL"
    return out


# --------------------------------------------------------------------- recompute (G19) ----
def _binom_sf_exact(x: int, n: int, p: Fraction) -> Fraction:
    """P(X >= x) exactly, X ~ Bin(n, p), p rational."""
    if x <= 0:
        return Fraction(1)
    if x > n:
        return Fraction(0)
    q = 1 - p
    tot = Fraction(0)
    for j in range(x, n + 1):
        tot += math.comb(n, j) * p ** j * q ** (n - j)
    return tot


def recompute_exact(hits_c: int, n: int, k: int, disc_c: int, disc_i: int,
                    draw_space: int = 1000) -> dict:
    """Integer/rational recompute of both per-draw legs; no scipy."""
    pc = _binom_sf_exact(hits_c, n, Fraction(k, draw_space)) if n > 0 else Fraction(1)
    nd = disc_c + disc_i
    if nd == 0:
        pp = Fraction(1)
    else:
        pp = Fraction(sum(math.comb(nd, j) for j in range(disc_c, nd + 1)), 2 ** nd)
    return {"p_chance": float(pc), "p_paired": float(pp)}


def _signflip_count_exact(values) -> int:
    """[s106a owner ruling 1] Full enumeration of the 2^B sign flips of integer block values:
    the number of sign vectors s (s_b = +1 or -1) with sum s_b v_b >= sum v_b. Integer
    arithmetic only, one sign vector per bit pattern of range(2^B): bit b set = block b flipped.
    No numpy, no float, no tolerance on the tie (exact integers tie exactly)."""
    vals = [int(x) for x in values]
    obs = sum(vals)
    count = 0
    for mask in range(1 << len(vals)):
        tot = 0
        for b, x in enumerate(vals):
            tot += -x if (mask >> b) & 1 else x
        if tot >= obs:
            count += 1
    return count


def recompute_signflip_exact(h_c, h_i, block_id, *, k: int, draw_space: int,
                             max_blocks: int) -> dict:
    """[s106a owner ruling 1, OWNER_RULING_item7_s105a_3q_20261205.txt] Exact, independent
    cross-check of the two block_signflip p-values `decide` computes (paired: per-block
    challenger - incumbent hits; chance: per-block hits - expected). Built from the per-draw 0/1
    hit lists and block ids directly, in plain Python integers: it shares no code with
    `block_signflip_p` / `_signs` / `decide`. The chance residual H_b - L_b k / draw_space is
    scaled by draw_space to the integer draw_space H_b - L_b k (a positive scale leaves every
    sign-flip p unchanged), so no rounding enters.

    `max_blocks` is the largest block count enumerated (config signflip_crosscheck_max_blocks).
    Above it nothing is enumerated and the record says so: {"run": False, ...}. It never
    returns without saying whether the cross-check ran."""
    if isinstance(max_blocks, bool) or not isinstance(max_blocks, int) or max_blocks < 0:
        raise StatsError("CONFIG_BAD_VALUE", f"signflip cross-check max blocks {max_blocks!r}")
    hc, hi, bid = list(h_c), list(h_i), list(block_id)
    if not (len(hc) == len(hi) == len(bid)):
        raise StatsError("AGGREGATE_REFUSED", "signflip cross-check: per-draw lists differ in length")
    per = {}
    for c, i, b in zip(hc, hi, bid):
        c, i = int(c), int(i)
        if c not in (0, 1) or i not in (0, 1):
            raise StatsError("AGGREGATE_REFUSED", "signflip cross-check: hit not 0/1")
        s = per.setdefault(int(b), [0, 0, 0])          # [challenger hits, incumbent hits, draws]
        s[0] += c
        s[1] += i
        s[2] += 1
    nb = len(per)
    rec = {"method": "full_enumeration_integer", "n_blocks": nb, "max_blocks": max_blocks}
    if nb > max_blocks:
        rec.update({"run": False,
                    "reason": f"{nb} blocks > signflip_crosscheck_max_blocks {max_blocks}: the "
                              f"2^{nb} sign flips were not enumerated; the block_signflip "
                              f"p-values of this try have no independent cross-check"})
        return rec
    paired = [s[0] - s[1] for s in per.values()]
    chance = [int(draw_space) * s[0] - s[2] * int(k) for s in per.values()]
    den = 1 << nb
    cp, cc = _signflip_count_exact(paired), _signflip_count_exact(chance)
    rec.update({"run": True, "flips": den,
                "p_paired_exact": f"{cp}/{den}", "p_paired": cp / den,
                "p_chance_signflip_exact": f"{cc}/{den}", "p_chance_signflip": cc / den})
    return rec


# -------------------------------------------------------------------- calibration ---------
def clopper_pearson_upper95(x: int, n: int) -> float:
    if x >= n:
        return 1.0
    return float(_beta.ppf(0.95, x + 1, n - x))


def geometry_record(block_lengths, k, draw_space, pass_test, node_alpha, n_min, lam_rule):
    g = {"block_lengths": [int(b) for b in block_lengths], "k": int(k),
         "draw_space": int(draw_space), "pass_test": pass_test, "node_alpha": float(node_alpha),
         "n_min": int(n_min),
         "supermartingale_lambda": lam_rule if pass_test == "test_supermartingale" else None}
    g["geometry_sha256"] = hashlib.sha256(_canon(g).encode()).hexdigest()
    return g


def _block_index(block_lengths):
    return np.repeat(np.arange(len(block_lengths)), block_lengths)


def _sample_segments(rng, shape, segments):
    """Positions 0..draw_space-1 drawn piecewise-uniform: segments = [(lo, hi, mass), ...]."""
    masses = np.array([m for _, _, m in segments], dtype=np.float64)
    masses = masses / masses.sum()
    cat = rng.choice(len(segments), size=shape, p=masses)
    lo = np.array([s[0] for s in segments])[cat]
    hi = np.array([s[1] for s in segments])[cat]
    return lo + (rng.random(shape) * (hi - lo)).astype(np.int64)


def _masks_from_perm(perm, lo, hi, draw_space):
    """perm: (R, B, draw_space) value permutations; pool = perm[..., lo:hi] -> bool masks."""
    r, b, _ = perm.shape
    m = np.zeros((r, b, draw_space), dtype=bool)
    np.put_along_axis(m, perm[:, :, lo:hi], True, axis=2)
    return m


def _scenario_chunk(name, rng, reps, block_lengths, k, draw_space, real_pools=None):
    """Returns (h_c, h_i, block_id) hit arrays (reps, n) built by pool MEMBERSHIP of draws.

    Each scenario declares pools (as value sets per block) and a draw process. Hits are then
    computed exactly as the grader does (drawn value in the distinct pool, R5)."""
    blocks = np.asarray(block_lengths)
    bid = _block_index(blocks)
    n = int(blocks.sum())
    nb = len(blocks)
    rows = np.arange(reps)[:, None]

    def perms(nblocks, same_across_blocks=False):
        if same_across_blocks:
            p = np.argsort(rng.random((reps, 1, draw_space)), axis=2)
            return np.repeat(p, nblocks, axis=1)
        return np.argsort(rng.random((reps, nblocks, draw_space)), axis=2)

    def values_from_positions(perm, pos, block_of_t):
        return perm[rows, block_of_t[None, :], pos]

    seg_c, seg_i = (0, k), (k, 2 * k)
    if name in ("N0", "one_true_leg_paired", "one_true_leg_chance", "repeat_rho_0.01",
                "repeat_rho_0.05", "beta_block_case"):
        perm = perms(nb)
        if name == "one_true_leg_paired":          # both arms the same edge (paired null true)
            segs = [(0, k, 1.2 * k / draw_space), (k, 2 * k, 1.2 * k / draw_space),
                    (2 * k, draw_space, 1 - 2.4 * k / draw_space)]
        elif name == "one_true_leg_chance":        # challenger at chance, incumbent below
            segs = [(0, k, k / draw_space), (k, 2 * k, 0.7 * k / draw_space),
                    (2 * k, draw_space, 1 - 1.7 * k / draw_space)]
        else:
            segs = [(0, draw_space, 1.0)]
        pos = _sample_segments(rng, (reps, n), segs)
        vals = values_from_positions(perm, pos, bid)
        if name.startswith("repeat_rho"):
            rho = float(name.split("_")[-1])
            copy = rng.random((reps, n)) < rho
            copy[:, 0] = False
            idx = np.where(copy, 0, np.arange(n)[None, :])
            idx = np.maximum.accumulate(idx, axis=1)
            vals = np.take_along_axis(vals, idx, axis=1)
        if name == "beta_block_case":              # every draw of a block is one repeated value
            starts = np.concatenate([[0], np.cumsum(blocks)[:-1]])
            vals = vals[:, starts][:, bid]
        mc = _masks_from_perm(perm, *seg_c, draw_space)
        mi = _masks_from_perm(perm, *seg_i, draw_space)
    elif name == "cross_origin_correlation":       # pools identical across origins; arms share k/2
        perm = perms(nb, same_across_blocks=True)
        vals = rng.integers(0, draw_space, size=(reps, n))
        mc = _masks_from_perm(perm, 0, k, draw_space)
        mi = _masks_from_perm(perm, k // 2, k // 2 + k, draw_space)
    elif name == "session_heterogeneity":          # two sessions, own pools, own overlap
        vals = rng.integers(0, draw_space, size=(reps, n))
        sess = np.arange(n) % 2
        p0, p1 = perms(nb), perms(nb)
        mc0, mi0 = _masks_from_perm(p0, 0, k, draw_space), _masks_from_perm(p0, k, 2 * k, draw_space)
        ov = int(0.9 * k)
        mc1 = _masks_from_perm(p1, 0, k, draw_space)
        mi1 = _masks_from_perm(p1, k - ov, 2 * k - ov, draw_space)
        h0c = mc0[rows, bid[None, :], vals]
        h0i = mi0[rows, bid[None, :], vals]
        h1c = mc1[rows, bid[None, :], vals]
        h1i = mi1[rows, bid[None, :], vals]
        h_c = np.where(sess[None, :] == 0, h0c, h1c).astype(np.int8)
        h_i = np.where(sess[None, :] == 0, h0i, h1i).astype(np.int8)
        return h_c, h_i, bid
    elif name == "real_arm_regenerated":
        if real_pools is None:
            raise StatsError("CALIBRATION_MISSING",
                             "scenario real_arm_regenerated needs `calibration_real_arm_pools` "
                             "(the real arms' per-block pools on a synthetic dataset)")
        mc = np.zeros((1, nb, draw_space), dtype=bool)
        mi = np.zeros((1, nb, draw_space), dtype=bool)
        for (arm, b), pool in real_pools.items():
            if b >= nb:
                raise StatsError("CALIBRATION_MISSING", f"real pools block {b} >= {nb} blocks")
            (mc if arm == "challenger" else mi)[0, b, list(pool)] = True
        mc = np.repeat(mc, reps, axis=0)
        mi = np.repeat(mi, reps, axis=0)
        vals = rng.integers(0, draw_space, size=(reps, n))
    else:
        raise StatsError("CONFIG_BAD_VALUE", f"unknown calibration scenario {name!r}")
    h_c = mc[rows, bid[None, :], vals].astype(np.int8)
    h_i = mi[rows, bid[None, :], vals].astype(np.int8)
    return h_c, h_i, bid


def _adaptive_composite_chunk(rng, reps, block_lengths, k, draw_space, switch_tail):
    """Beta R2 Q2 composite null: disjoint distinct-k pools each hit with prob 0.20; once the
    running paired tail at an origin boundary is <= switch_tail, later origins use ONE pool for
    both arms (hit prob 0.20). Hits by membership."""
    blocks = np.asarray(block_lengths)
    nb = len(blocks)
    rows = np.arange(reps)[:, None]
    hc_parts, hi_parts = [], []
    dc = np.zeros(reps, dtype=np.int64)
    di = np.zeros(reps, dtype=np.int64)
    switched = np.zeros(reps, dtype=bool)
    mass = 2 * k / draw_space                      # 0.20 for k = 100
    for b in range(nb):
        L = int(blocks[b])
        perm = np.argsort(rng.random((reps, draw_space)), axis=1)
        segs = [(0, k, mass), (k, 2 * k, mass), (2 * k, draw_space, 1 - 2 * mass)]
        pos_dis = _sample_segments(rng, (reps, L), segs)
        pos_same = _sample_segments(rng, (reps, L), [(0, k, mass), (k, draw_space, 1 - mass)])
        pos = np.where(switched[:, None], pos_same, pos_dis)
        vals = perm[rows, pos]
        pc = np.zeros((reps, draw_space), dtype=bool)
        np.put_along_axis(pc, perm[:, 0:k], True, axis=1)
        pi_dis = np.zeros((reps, draw_space), dtype=bool)
        np.put_along_axis(pi_dis, perm[:, k:2 * k], True, axis=1)
        pi = np.where(switched[:, None], pc, pi_dis)
        hc = np.take_along_axis(pc, vals, axis=1).astype(np.int8)
        hi = np.take_along_axis(pi, vals, axis=1).astype(np.int8)
        hc_parts.append(hc)
        hi_parts.append(hi)
        dc += ((hc == 1) & (hi == 0)).sum(axis=1)
        di += ((hc == 0) & (hi == 1)).sum(axis=1)
        nd = dc + di
        tail = np.where(nd > 0, binom.sf(dc - 1, np.maximum(nd, 1), 0.5), 1.0)
        switched |= tail <= switch_tail
    return np.concatenate(hc_parts, axis=1), np.concatenate(hi_parts, axis=1), \
        _block_index(blocks)


def run_scenario(name, *, block_lengths, k, draw_space, pass_test, node_alpha, n_min,
                 lam_rule, replicates, seed, chunk=500, real_pools=None, max_blocks=24,
                 decide_fn=None) -> dict:
    """False-pass count of `decide` (the gate's verdict core) over `replicates` synthetic runs."""
    decide_fn = decide_fn or decide
    # [s99f4 X2-9] beta_block_case runs at the geometry under calibration (it had a literal
    # [500]*10 with no committed source). The composite keeps the brief's own fixture (Q2 :319).
    if name == "adaptive_overlap_composite":
        block_lengths = [628] * 6 + [629] * 2
    rng = np.random.default_rng(seed)
    passes = done = 0
    while done < replicates:
        r = min(chunk, replicates - done)
        if name == "adaptive_overlap_composite":
            h_c, h_i, bid = _adaptive_composite_chunk(rng, r, block_lengths, k, draw_space, 0.005)
        else:
            h_c, h_i, bid = _scenario_chunk(name, rng, r, block_lengths, k, draw_space, real_pools)
        for j in range(r):
            v = decide_fn(h_c[j], h_i[j], bid, k=k, pass_test=pass_test, node_alpha=node_alpha,
                          n_min=n_min, draw_space=draw_space, lam_rule=lam_rule,
                          max_blocks=max_blocks)
            passes += v["verdict"] == "PASS"
        done += r
    up = clopper_pearson_upper95(passes, replicates)
    return {"scenario": name, "replicates": replicates, "false_pass": passes,
            "rate": passes / replicates, "upper95": up, "block_lengths": list(block_lengths),
            "seed": seed, "passed_rule": bool(up <= node_alpha)}


def _run_scenario_star(kw):
    try:
        return run_scenario(**kw)
    except StatsError as e:
        return {"scenario": kw["name"], "status": "MISSING" if e.code == "CALIBRATION_MISSING"
                else "ERROR", "error": str(e), "passed_rule": False}


def calibrate(*, block_lengths, k, draw_space, pass_test, node_alpha, n_min, lam_rule,
              replicates, seed, required, report_only, rule="upper95_le_node_alpha",
              real_pools=None, workers=None, max_blocks=24) -> dict:
    """G19b harness. Every scenario in `required` must meet `rule`; `report_only` is reported."""
    if rule not in CALIBRATION_RULES:
        raise StatsError("CONFIG_BAD_VALUE", f"calibration_rule {rule!r} not in {CALIBRATION_RULES}")
    if not list(required):                          # [s99f4 X2-3] all([]) would pass with no run
        raise StatsError("CONFIG_BAD_VALUE", "calibration with no required scenario")
    if "real_arm_regenerated" in required and real_pools is None:      # [s99f4 X2-5] before any run
        raise StatsError("CALIBRATION_MISSING", "required scenario real_arm_regenerated needs "
                                                "`calibration_real_arm_pools`")
    geom = geometry_record(block_lengths, k, draw_space, pass_test, node_alpha, n_min, lam_rule)
    names = list(required) + list(report_only)
    jobs = [dict(name=nm, block_lengths=block_lengths, k=k, draw_space=draw_space,
                 pass_test=pass_test, node_alpha=node_alpha, n_min=n_min, lam_rule=lam_rule,
                 replicates=replicates, seed=seed + 1009 * i, real_pools=real_pools,
                 max_blocks=max_blocks) for i, nm in enumerate(names)]
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 2) - 1))
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            res = pool.map(_run_scenario_star, jobs)
    else:
        res = [_run_scenario_star(j) for j in jobs]
    for r in res:
        r["required"] = r["scenario"] in required
    passed = all(r.get("passed_rule") for r in res if r["required"])
    return {"schema": CAL_SCHEMA, "stats_version": STATS_VERSION, "rule": rule,
            "geometry": geom, "geometry_sha256": geom["geometry_sha256"],
            "replicates": replicates, "seed": seed, "scenarios": res,
            "required": list(required), "report_only": list(report_only), "passed": passed}


def calibration_status(cfg, *, pass_test, geometry) -> dict:
    """[s99f] U3's hook (agents/walk_forward_gate_apply.py _calibration): {passed, record_sha256}
    for the try's pass_test and geometry. `geometry` is the try's block lengths (a list) or a
    dict holding `block_lengths`; anything else is not passed. The record is looked up with the
    gate's own rule (agents.walk_forward_gate.calibration_for) under the config's state root."""
    bl = geometry.get("block_lengths") if isinstance(geometry, dict) else geometry
    if not isinstance(bl, (list, tuple)) or not bl:
        return {"passed": False, "record_sha256": None, "why": f"no block lengths in {geometry!r}"}
    # [s99f4 X2-1] k, draw space, node alpha, n_min and lambda are the DECLARED ones (the
    # geometry's calibration_basis, written at declaration); without them: not passed.
    basis = geometry.get("calibration_basis") if isinstance(geometry, dict) else None
    if not isinstance(basis, dict) or set(basis) != set(CAL_BASIS_KEYS) or \
            geometry.get("pass_test", pass_test) != pass_test:
        return {"passed": False, "record_sha256": None,
                "why": "the declared geometry carries no calibration_basis for this pass_test"}
    from agents import walk_forward_gate as G                  # lazy: G imports this module
    paths = G._io().gate_paths(cfg, G.REPO)
    # [s109p root fix] the declared basis and pass_test go in as `basis` (read from it, never
    # from a config dict); every other value is the committed file's as loaded
    c = G.calibration_for(paths, cfg, list(bl), basis=dict(basis, pass_test=pass_test))
    return {"passed": bool(c["passed"]), "record_sha256": c["record_sha256"], "why": c["why"],
            "geometry_sha256": c["geometry_sha256"]}
