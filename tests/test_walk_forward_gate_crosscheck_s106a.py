#!/usr/bin/env python3
"""[s106a] Owner ruling 1 (logs/e2e_session/OWNER_RULING_item7_s105a_3q_20261205.txt): an exact,
independent cross-check of the block_signflip p-values by full enumeration of the 2^n sign flips.

What is proven here (CPU, synthetic draws only):
  X1  the exact count equals hand-counted values, ties included;
  X2  on random geometries (0..12 blocks, with zero and tied blocks) the exact p equals the gate's
      p exactly, for the paired leg and for the sign-flip part of the chance leg;
  X3  above signflip_crosscheck_max_blocks nothing is enumerated and the record says so;
  X4  the cross-check shares no code with the gate's sign-flip path (AST);
  X5  aggregate() refuses a try whose gate p differs from the exact p by more than
      signflip_crosscheck_tolerance, and accepts it within; the bound is the config value;
  X6  the loader requires both settings and refuses bad values;
  X7  a full try (8 origins, block_signflip) seals the record in gate_result.json, keeps it out of
      the journal, and a disagreeing try ends ERROR with the reason sealed.
Sandboxes live under <repo>/data/wf_gate_u2_selftest/ (harness.Sandbox), never /tmp.
"""
import ast
import inspect
import json
import os
import random
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fixtures" / "wf_gate" / "u2"))
import harness  # noqa: E402

G, S = harness.load_gate()
REPO = harness.REPO
KEYS = ("signflip_crosscheck_max_blocks", "signflip_crosscheck_tolerance")


@pytest.fixture
def sb(request, monkeypatch):
    s = harness.Sandbox(request.node.name)
    harness.stand_in_committed(monkeypatch, s.cfg_path)
    yield s
    if not os.environ.get("WF_GATE_U2_KEEP"):
        s.cleanup()


def _brute(vals):
    """Test-side reference: count the sign vectors by recursion (a third, separate method)."""
    obs = sum(vals)

    def rec(i, tot):
        if i == len(vals):
            return 1 if tot >= obs else 0
        return rec(i + 1, tot + vals[i]) + rec(i + 1, tot - vals[i])
    return rec(0, 0)


# ------------------------------------------------------------------------------ X1 -------
@pytest.mark.parametrize("vals,count", [
    ([], 1), ([0], 2), ([3], 1), ([-3], 2), ([1, 1, 1], 1), ([0, 0], 4), ([2, -1], 2),
    ([1, 2, 3], 1), ([5, -5], 3), ([1, 1, -2], 5), ([0, 1, 1], 2)])
def test_s106a_X1_exact_count_hand_values(vals, count):
    assert _brute(vals) == count, "hand value wrong"
    assert S._signflip_count_exact(vals) == count


# ------------------------------------------------------------------------------ X2 -------
def _random_case(rng, nb):
    lens = [rng.randrange(5, 40) for _ in range(nb)]
    hc, hi, bid = [], [], []
    pc, pi = rng.uniform(0.0, 0.4), rng.uniform(0.0, 0.3)
    for b, L in enumerate(lens):
        mode = rng.randrange(4)
        for _ in range(L):
            if mode == 0:                        # equal arms: a zero paired block (a tie)
                h = int(rng.random() < pc)
                hc.append(h); hi.append(h)
            else:
                hc.append(int(rng.random() < pc)); hi.append(int(rng.random() < pi))
            bid.append(b * 7 + 3)                # block ids need not be 0..n-1
    return hc, hi, bid


def test_s106a_X2_exact_equals_gate_on_random_geometries():
    rng = random.Random(20261205)
    n = 0
    for nb in range(1, 13):
        for _ in range(25):
            hc, hi, bid = _random_case(rng, nb)
            v = S.decide(hc, hi, bid, k=100, pass_test="block_signflip", node_alpha=0.005,
                         n_min=1)
            x = S.recompute_signflip_exact(hc, hi, bid, k=100, draw_space=1000, max_blocks=16)
            assert x["run"] is True and x["n_blocks"] == nb == v["n_blocks"]
            assert x["p_paired"] == v["p_paired"], (nb, x, v["p_paired"])
            assert x["p_chance_signflip"] == v["p_chance_signflip"], (nb, x)
            num, den = map(int, x["p_paired_exact"].split("/"))
            assert den == 2 ** nb and num / den == x["p_paired"]
            n += 1
    assert n == 300


def test_s106a_X2_chance_residual_ties_are_exact():
    # every block has L_b = 10 draws and H_b = 1 hit at k/draw_space = 0.1: every residual is
    # exactly 0, so all 2^n flips tie and p = 1 (the integer form draw_space*H - L*k = 0).
    nb = 6
    hc = ([1] + [0] * 9) * nb
    hi = [0] * (10 * nb)
    bid = [b for b in range(nb) for _ in range(10)]
    x = S.recompute_signflip_exact(hc, hi, bid, k=100, draw_space=1000, max_blocks=16)
    assert x["p_chance_signflip_exact"] == f"{2 ** nb}/{2 ** nb}"
    v = S.decide(hc, hi, bid, k=100, pass_test="block_signflip", node_alpha=0.005, n_min=1)
    assert v["p_chance_signflip"] == 1.0 == x["p_chance_signflip"]


def test_s106a_X2_refuses_non_binary_hits_and_ragged_lists():
    with pytest.raises(S.StatsError):
        S.recompute_signflip_exact([2], [0], [0], k=100, draw_space=1000, max_blocks=16)
    with pytest.raises(S.StatsError):
        S.recompute_signflip_exact([1, 0], [0], [0, 0], k=100, draw_space=1000, max_blocks=16)
    for bad in (True, -1, 1.5, None):
        with pytest.raises(S.StatsError):
            S.recompute_signflip_exact([1], [0], [0], k=100, draw_space=1000, max_blocks=bad)


# ------------------------------------------------------------------------------ X3 -------
def test_s106a_X3_above_max_is_recorded_not_run():
    hc, hi, bid = _random_case(random.Random(7), 9)
    x = S.recompute_signflip_exact(hc, hi, bid, k=100, draw_space=1000, max_blocks=8)
    assert x["run"] is False and x["n_blocks"] == 9 and x["max_blocks"] == 8
    assert "not enumerated" in x["reason"] and "p_paired" not in x
    x = S.recompute_signflip_exact(hc, hi, bid, k=100, draw_space=1000, max_blocks=9)
    assert x["run"] is True                            # n == max: enumerated


# ------------------------------------------------------------------------------ X4 -------
def test_s106a_X4_cross_check_shares_no_code_with_the_gate_path():
    banned = {"block_signflip_p", "_signs", "decide", "np", "numpy", "_SIGN_CACHE", "product",
              "float"}
    for fn in (S.recompute_signflip_exact, S._signflip_count_exact):
        tree = ast.parse(inspect.getsource(fn).lstrip())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
                {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not names & banned, f"{fn.__name__} uses {names & banned}"


# ------------------------------------------------------------------------------ X5 -------
def _grade_out(sb, role, origin, rows):
    out = sb.root / "g" / role / f"o{origin}" / "out"
    out.mkdir(parents=True)
    pd = out / "per_draw.jsonl"
    pd.write_text("".join(json.dumps(r) + "\n" for r in rows))
    sm = {"schema": "tfm.e2e.grade_summary.v1", "mode": "COUNTED", "controls_ok": True,
          "above_chance": [], "results": [],
          "outputs": {"per_draw.jsonl": {"sha256": harness.sha_file(pd), "lines": len(rows)}}}
    (out / "summary.json").write_text(json.dumps(sm))
    return {"out_dir": str(out), "summary_sha256": harness.sha_file(out / "summary.json"),
            "per_draw_sha256": harness.sha_file(pd), "config_id": f"cfg_{role}_o{origin}",
            "pools_sha256": "p" * 64}


def _agg8(sb, *, pass_test="block_signflip", nblocks=8, blen=150, seed=11):
    rng = random.Random(seed)
    n = nblocks * blen
    hc = [int(rng.random() < 0.13) for _ in range(n)]
    hi = [int(rng.random() < 0.10) for _ in range(n)]
    decl = {"primary_k": 100, "pass_test": pass_test, "node_alpha": 0.005, "n_min": 1000,
            "draw_space": 1000, "supermartingale_lambda": {"rule": "fixed", "value": 0.5},
            "abstention": {"allow_abstention": False}}
    origins, gidx = [], {}
    for j in range(nblocks):
        s, e = j * blen, (j + 1) * blen
        o = {"origin": j, "b_i": 1000 + s, "b_next": 1000 + e, "arms": []}
        for role, hits in (("challenger", hc), ("incumbent", hi)):
            cid = f"cfg_{role}_o{j}"
            rows = [{"arm_id": role, "config_id": cid, "combined_index": 1000 + t, "k": 100,
                     "hit": hits[t], "status": "graded"} for t in range(s, e)]
            gidx[(role, j)] = _grade_out(sb, role, j, rows)
            o["arms"].append({"arm_id": role, "role": role, "config_id": cid,
                              "pools_sha256": "p" * 64})
        origins.append(o)
    cfg = G.load_gate_config(sb.cfg_path)
    return cfg, decl, origins, gidx


def _perturb(monkeypatch, key, delta):
    real = G.gstats.decide

    def decide(*a, **kw):
        v = real(*a, **kw)
        if kw.get("pass_test") == "block_signflip":
            v[key] = v[key] + delta
        return v
    monkeypatch.setattr(G.gstats, "decide", decide)


def test_s106a_X5_clean_try_carries_a_matching_record(sb):
    cfg, decl, origins, gidx = _agg8(sb)
    v = G.aggregate(cfg, decl, origins, gidx)
    x = v["signflip_crosscheck"]
    assert x["run"] is True and x["n_blocks"] == 8 and x["flips"] == 256
    assert x["p_paired"] == v["p_paired"] and x["p_chance_signflip"] == v["p_chance_signflip"]
    assert x["tolerance"] == cfg["signflip_crosscheck_tolerance"]
    json.dumps(v)                                        # sealed as JSON


@pytest.mark.parametrize("key", ["p_paired", "p_chance_signflip"])
def test_s106a_X5_disagreement_beyond_tolerance_refuses(sb, monkeypatch, key):
    cfg, decl, origins, gidx = _agg8(sb)
    _perturb(monkeypatch, key, 1 / 256)
    with pytest.raises(G.GateError) as e:
        G.aggregate(cfg, decl, origins, gidx)
    assert e.value.code == "AGGREGATE_REFUSED"
    assert f"cross-check disagrees on {key}" in str(e.value), str(e.value)


@pytest.mark.parametrize("key", ["p_paired", "p_chance_signflip"])
def test_s106a_X5_tolerance_is_the_config_value(sb, monkeypatch, key):
    cfg, decl, origins, gidx = _agg8(sb)
    _perturb(monkeypatch, key, 1 / 256)                  # 0.00390625
    cfg = dict(cfg, signflip_crosscheck_tolerance=0.004)
    v = G.aggregate(cfg, decl, origins, gidx)            # within: accepted, recorded
    assert v["signflip_crosscheck"]["tolerance"] == 0.004
    cfg = dict(cfg, signflip_crosscheck_tolerance=0.0039)
    with pytest.raises(G.GateError):
        G.aggregate(cfg, decl, origins, gidx)
    monkeypatch.undo()
    harness.stand_in_committed(monkeypatch, sb.cfg_path)
    cfg = dict(cfg, signflip_crosscheck_tolerance=0)     # exact agreement passes at 0
    assert G.aggregate(cfg, decl, origins, gidx)["signflip_crosscheck"]["run"] is True
    _perturb(monkeypatch, key, 1e-15)
    with pytest.raises(G.GateError):                     # and any difference fails at 0
        G.aggregate(cfg, decl, origins, gidx)


def test_s106a_X5_nan_gate_p_refuses(sb, monkeypatch):
    cfg, decl, origins, gidx = _agg8(sb)
    _perturb(monkeypatch, "p_paired", float("nan"))
    with pytest.raises(G.GateError) as e:
        G.aggregate(cfg, decl, origins, gidx)
    assert "cross-check disagrees on p_paired" in str(e.value)


def test_s106a_X5_above_max_is_recorded_and_the_try_proceeds(sb):
    cfg, decl, origins, gidx = _agg8(sb)
    cfg = dict(cfg, signflip_crosscheck_max_blocks=7)
    v = G.aggregate(cfg, decl, origins, gidx)
    x = v["signflip_crosscheck"]
    assert x["run"] is False and x["n_blocks"] == 8 and x["max_blocks"] == 7
    assert "8 blocks > signflip_crosscheck_max_blocks 7" in x["reason"]
    assert v["verdict"] in ("PASS", "FAIL", "INSUFFICIENT")


def test_s106a_X5_other_pass_tests_record_not_run(sb):
    cfg, decl, origins, gidx = _agg8(sb, pass_test="per_draw_exact")
    x = G.aggregate(cfg, decl, origins, gidx)["signflip_crosscheck"]
    assert x == {"run": False, "reason": "pass_test per_draw_exact: no sign-flip p-value"}


def test_s106a_X5_missing_setting_refuses_under_block_signflip(sb):
    cfg, decl, origins, gidx = _agg8(sb)
    for k in KEYS:
        c = {kk: vv for kk, vv in cfg.items() if kk != k}
        with pytest.raises(G.GateError) as e:
            G.aggregate(c, decl, origins, gidx)
        assert f"config lacks {k}" in str(e.value)


# ------------------------------------------------------------------------------ X6 -------
def test_s106a_X6_committed_config_names_both_settings():
    raw = json.loads((REPO / "configs" / "walk_forward_gate.json").read_bytes())
    # [s306a] owner 2026-12-12 01:11: "Gate: raise signflip_crosscheck_max_blocks to 17." (was 16, B75)
    assert raw["signflip_crosscheck_max_blocks"] == 17
    assert raw["signflip_crosscheck_tolerance"] == 1e-12
    cfg = G.load_gate_config(REPO / "configs" / "walk_forward_gate.json")
    assert all(k in cfg for k in KEYS)
    assert not set(KEYS) & set(G.OPTIONAL_KEYS) and not set(KEYS) & set(G.OPTIONAL_DEFAULTS)


@pytest.mark.parametrize("key,bad", [
    ("signflip_crosscheck_max_blocks", None), ("signflip_crosscheck_max_blocks", 0),
    ("signflip_crosscheck_max_blocks", True), ("signflip_crosscheck_max_blocks", 8.0),
    ("signflip_crosscheck_max_blocks", "16"), ("signflip_crosscheck_tolerance", -1e-12),
    ("signflip_crosscheck_tolerance", 1), ("signflip_crosscheck_tolerance", True),
    ("signflip_crosscheck_tolerance", "1e-12"), ("signflip_crosscheck_tolerance", None),
    ("signflip_crosscheck_tolerance", float("inf")), ("signflip_crosscheck_tolerance", "MISSING"),
    ("signflip_crosscheck_max_blocks", "MISSING")])
def test_s106a_X6_loader_refuses_bad_or_missing(sb, key, bad):
    raw = dict(sb.cfg_raw)
    if bad == "MISSING":
        del raw[key]
    else:
        raw[key] = bad
    p = sb.root / "bad.json"
    p.write_text(json.dumps(raw))                       # inf -> Infinity, which json.loads reads
    with pytest.raises(G.GateError) as e:
        G.load_gate_config(p)
    assert key in str(e.value), str(e.value)


# ------------------------------------------------------------------------------ X7 -------
def _try_sb(sb):
    sb.write_cfg(pass_test="block_signflip")
    a = ["--dataset", str(sb.dataset), "--dataset-sha256", sb.ds_sha,
         "--block-length", "150", "--mode", "lift"]
    sb.cfg_raw["wf"] = dict(sb.cfg_raw["wf"], base_args=a)
    sb.write_cfg()
    cfg = G.load_gate_config(sb.cfg_path)
    io = G._io()
    return cfg, io, io.gate_paths(cfg, REPO)


def test_s106a_X7_full_try_seals_the_record_and_keeps_it_out_of_the_journal(sb):
    cfg, io, paths = _try_sb(sb)
    res = G.test_once(paths, cfg, sb.challenger())
    td = Path(paths.tries) / "A" / "1"
    gr = json.loads((td / "gate_result.json").read_bytes())
    assert gr["verdict"] in ("PASS", "FAIL"), gr.get("error")
    st = gr["statistics"]
    x = st["signflip_crosscheck"]
    assert x["run"] is True and x["n_blocks"] == 8 == len(gr["origins"])
    assert x["p_paired"] == st["p_paired"] and x["p_chance_signflip"] == st["p_chance_signflip"]
    raw = Path(paths.journal).read_bytes()
    for word in (b"signflip", b"crosscheck", b"p_paired"):
        assert word not in raw, f"{word!r} reached the journal"
    assert res["published"] in ("PASS", "CONTINUE", "FAIL")


def test_s106a_X7_disagreeing_try_ends_error_with_the_reason_sealed(sb, monkeypatch):
    cfg, io, paths = _try_sb(sb)
    _perturb(monkeypatch, "p_paired", 1 / 256)
    G.test_once(paths, cfg, sb.challenger())
    td = Path(paths.tries) / "A" / "1"
    gr = json.loads((td / "gate_result.json").read_bytes())
    assert gr["verdict"] == "ERROR"
    assert "cross-check disagrees on p_paired" in gr["error"], gr["error"]
    end = [r for r in io.journal_read(paths) if r["type"] == "TRY_ENDED"]
    assert len(end) == 1 and end[0]["published"] != "PASS"
    assert b"cross-check" not in Path(paths.journal).read_bytes()


# ------------------------------------------------------------------- ruling 2 check ------
@pytest.mark.parametrize("shape", ["continue_only_masked", "brief"])
def test_s106a_R2_masked_shape_hides_the_counter_under_full_release_too(sb, shape):
    """[s106a, owner ruling 2 check] s105a built 3q-2 with _masked() reading only
    journal_verdict_shape (agents/walk_forward_gate.py _masked, _end_try); its tests use the
    committed verdict_release continue_only. The ruling names full release too: under
    verdict_release full and the masked shape the TRY_ENDED line still has no skipped_draws, while
    the sealed gate_result.json keeps it; the brief shape (control) journals it."""
    sb.write_cfg(verdict_release="full", journal_verdict_shape=shape)
    cfg = G.load_gate_config(sb.cfg_path)
    io = G._io()
    paths = io.gate_paths(cfg, REPO)
    G.test_once(paths, cfg, sb.challenger())
    gr = json.loads((Path(paths.tries) / "A" / "1" / "gate_result.json").read_bytes())
    assert "skipped_draws" in gr, "sealed record lost the counter"
    end = [r for r in io.journal_read(paths) if r["type"] == "TRY_ENDED"]
    assert len(end) == 1
    if shape == "continue_only_masked":
        assert "skipped_draws" not in end[0], end[0]
        assert b"skipped" not in Path(paths.journal).read_bytes()
        assert end[0]["verdict"] == gr["verdict"]         # full release: four-valued verdict
    else:
        assert end[0]["skipped_draws"] == gr["skipped_draws"], end[0]
