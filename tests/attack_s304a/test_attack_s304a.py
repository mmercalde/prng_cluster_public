"""[s304a] Re-attack of the gate-test package after fix rounds s301a and s302a.

Each test named test_C* is a break: it FAILS on the package as built (s302a, sha256 2ad99764...).
Each test named test_ctrl_* is its control and PASSES.
Synthetic keys only (two sessions a day, a new date forced at every slice edge); no draw is read.
Run: python -m pytest tests/attack_s304a/test_attack_s304a.py --basetemp <worktree>/data/...
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "tests" / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, S = harness.load_gate()
CFG_PATH = REPO / "configs" / "walk_forward_gate.json"


def _committed():
    return json.loads(CFG_PATH.read_text())


def _keys(raw):
    """(date, session) keys, two per date, with a date change at every slice edge."""
    edges = set()
    for s in raw["slices"].values():
        edges.update((int(s["start"]), int(s["end"])))
    n = max(edges) + 10
    keys, d, run = [], 0, 0
    for i in range(n):
        if i and (run == 2 or i in edges):
            d, run = d + 1, 0
        keys.append((f"D{d:06d}", "evening" if run == 0 else "midday"))
        run += 1
    return keys


def _with_block_length(raw, L):
    a = list(raw["wf"]["base_args"])
    a[a.index("--block-length") + 1] = str(L)
    return dict(raw, wf=dict(raw["wf"], base_args=a))


def _block_counts(raw):
    keys = _keys(raw)
    out = {}
    for name, s in raw["slices"].items():
        g = G.planned_geometry(raw, [int(s["start"]), int(s["end"])], keys)
        out[name] = len(g["block_lengths"])
    return out


def _hits(nb, L=300, seed=1):
    rng = np.random.default_rng(seed)
    n = nb * L
    return (rng.integers(0, 2, n).tolist(), rng.integers(0, 2, n).tolist(),
            [i // L for i in range(n)])


# --------------------------------------------------------------------- C1 (MEDIUM) -------
def test_C1_committed_block_length_keeps_the_owner_signflip_crosscheck():
    """Owner ruling 1 of 2026-12-05 (OWNER_RULING_item7_s105a_3q_20261205.txt): an exact
    cross-check of the block_signflip p-value. It runs only up to signflip_crosscheck_max_blocks
    (config 16, agents/walk_forward_gate_stats.py:333-338). At --block-length 300 both slices cut
    17 blocks (round(5026/300) = round(5025/300) = 17), so every try on either slice, case S and
    case R, records the cross-check as not run."""
    raw = _committed()
    counts = _block_counts(raw)
    mx = raw["signflip_crosscheck_max_blocks"]
    assert all(c <= mx for c in counts.values()), \
        f"blocks per slice {counts} > signflip_crosscheck_max_blocks {mx}: the cross-check never runs"


def test_C1_crosscheck_runs_at_the_committed_geometry():
    raw = _committed()
    nb = _block_counts(raw)["A"]
    hc, hi, bid = _hits(nb)
    x = S.recompute_signflip_exact(hc, hi, bid, k=raw["primary_k"], draw_space=raw["draw_space"],
                                   max_blocks=raw["signflip_crosscheck_max_blocks"])
    assert x["run"] is True, x.get("reason")


def test_ctrl_C1_at_600_the_crosscheck_runs():
    raw = _with_block_length(_committed(), 600)
    counts = _block_counts(raw)
    assert counts == {"A": 8, "B": 8}, counts
    hc, hi, bid = _hits(8, L=600)
    x = S.recompute_signflip_exact(hc, hi, bid, k=raw["primary_k"], draw_space=raw["draw_space"],
                                   max_blocks=raw["signflip_crosscheck_max_blocks"])
    assert x["run"] is True


# ---------------------------------------------------------------------- C3 (LOW) ---------
def _pools(nb):
    return {(arm, b): list(range(100 * (b % 9), 100 * (b % 9) + 100))
            for arm in ("challenger", "incumbent") for b in range(nb)}


def test_C3_real_pools_for_fewer_blocks_than_the_geometry_are_refused():
    """s301a open item 4 (ALREADY RECORDED): the record check (_real_pools_record) holds the file to
    the record's own block count, not the try's. The stats layer refuses only a pools block >= nb
    (agents/walk_forward_gate_stats.py:460-462). Pools made from a 600-draw run (8 blocks) calibrate
    the 17-block geometry of 300: blocks 8..16 get empty pools for both arms (no hit, no difference),
    and the scenario real_arm_regenerated is computed on 8 real blocks of 17."""
    rng = np.random.default_rng(0)
    with pytest.raises(S.StatsError):
        S._scenario_chunk("real_arm_regenerated", rng, 2, [300] * 17, 100, 1000, real_pools=_pools(8))


def test_ctrl_C3_pools_for_every_block_are_used():
    rng = np.random.default_rng(0)
    h_c, h_i, bid = S._scenario_chunk("real_arm_regenerated", rng, 2, [300] * 17, 100, 1000,
                                      real_pools=_pools(17))
    assert h_c.shape == (2, 5100) and int(bid.max()) == 16


# -------------------------------------------- held: tolerance and cadence (controls) ------
@pytest.mark.parametrize("L,ok", [(300, True), (306, True), (307, False), (600, False)])
def test_ctrl_retrain_declared_holds_tolerance_and_cadence(L, ok):
    """Held (s302a): _retrain_declared refuses a cadence/block-length pair that differs, and a cut
    block or warm-up more than 6 from 300."""
    raw = _committed()
    cfg = {"retrain_cadence_draws": 300, "retrain_block_tolerance_draws": 6, "wf": raw["wf"]}
    geo = {"block_lengths": [300, 300, L if L < 400 else 300]}
    wu = {"start_index": 900, "end_index": 1200, "rows": 300}
    if L == 600:
        cfg["wf"] = _with_block_length(raw, 600)["wf"]
    if ok:
        r = G._retrain_declared(cfg, geo, wu)
        assert r["max_stray_draws"] == abs(L - 300)
    else:
        with pytest.raises(G.GateError) as e:
            G._retrain_declared(cfg, geo, wu)
        want = "CADENCE_MISMATCH" if L == 600 else "BLOCK_LENGTH_STRAYS"
        assert want in str(e.value), str(e.value)
