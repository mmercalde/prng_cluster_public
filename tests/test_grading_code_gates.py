#!/usr/bin/env python3
"""
tests/test_grading_code_gates.py - code-side gates for the grading link (2026-11-28).

Written by the CODE agent (s11a) to prove its own build; the independent test file is
tests/test_grading_link.py (test agent s11b). CPU only, synthetic draws only.

  python3 tests/test_grading_code_gates.py --out <dir under the worktree, not /tmp>

Gates (each has a mutant it must kill; the mutant table is printed at the end):
  U1  every single-record grade state of pool_contract.grade_record
  U2  index-shift case: an evening that sorts before an existing midday grades GRADED_*, not stale
  U3  distinct-k hit rule and k_distinct/1000 baseline (repeats do not count twice)
  U4  earliest sealed record graded, later ones SUPERSEDED; ERROR_MISSING for a due target
  U5  idempotence: grade_sealed_ledger twice on one version adds nothing
  U6  parity with e2e_grader.validate_pool_values / grade_draw on the same fixtures
  U7  chance control: uniform random pools, hits within 4 SE of sum k/1000; known-count exact
  C1  Ch13 consecutive_misses: +1 on GRADED_MISS only, reset on GRADED_HIT, else unchanged
  S1  Step 6 defaults: canonical file equals the baseline (git HEAD) file, no ledger written
  S2  Step 6 --survivor-source scored + --seal-pool-ledger: record fields, skip rule, method
  S3  Step 6 refuses a target already in the history (exit 5, nothing appended)
  S4  Ch13 --pool-source sealed end to end: grade appended once, legacy fields beside new ones
  S5  Ch13 legacy default output equals the baseline (git HEAD) output
"""
import argparse
import copy
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import types
from datetime import date, timedelta
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pool_contract as PC_REAL  # noqa: E402

RESULTS = []
MUTANTS = []


class GateFail(AssertionError):
    pass


def check(cond, msg):
    if not cond:
        raise GateFail(msg)


def load_mutant(path, old, new, name):
    src = Path(path).read_text()
    assert isinstance(old, str) or len(old) == len(new), f"mutant {name}: {len(old)} old texts, {len(new)} new"
    for o, n in ([(old, new)] if isinstance(old, str) else zip(old, new)):   # row B179: or several edits
        assert src.count(o) >= 1, f"mutant {name}: pattern not found"
        src = src.replace(o, n)
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


def run_mutant(gate_fn, mod, label, gate_name):
    try:
        gate_fn(mod)
        killed = False
    except Exception:
        killed = True
    MUTANTS.append((gate_name, label, "KILLED" if killed else "SURVIVED"))


# ----------------------------------------------------------------------------- fixtures --
def rows_canonical(n_dates, rs, start=date(2020, 1, 1), skip_last_evening=False):
    """Canonical order: date asc, evening BEFORE midday (DAILY3 contract :445)."""
    rows = []
    for i in range(n_dates):
        d = (start + timedelta(days=i)).isoformat()
        last = i == n_dates - 1
        if not (last and skip_last_evening):
            rows.append({"date": d, "session": "evening", "draw": rs.randrange(1000)})
        rows.append({"date": d, "session": "midday", "draw": rs.randrange(1000)})
    return rows


def ident(sha, version_id="v", published="2030-01-01T00:00:00.000000Z", pred=None):
    return {"sha256": sha, "version_id": version_id, "published_utc": published,
            "predecessor_sha256": pred}


def rows_sha(rows):
    return PC_REAL.sha256_bytes(json.dumps(rows).encode())


PUB_ROOT = {"d": None}      # fix 2: set in main() to <out>/pubs


def pubs_for(PC, name, versions):
    """fix 2 (B5): every live grade reads the publication records, the direct successor too.
    Writes each (rows, published_utc) as an immutable version file and returns
    PC.Publications over them."""
    d = PUB_ROOT["d"] / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for rows, published in versions:
        body = json.dumps(rows).encode()
        sha = PC_REAL.sha256_bytes(body)
        stamp = re.sub(r"[-:.Z]", "", published)          # YYYYMMDDThhmmssffffff
        (d / f"daily3-{stamp}Z-{sha[:12]}.json").write_bytes(body)
    return PC.Publications([d])


def known_of(P):
    """fix 4 (F1): outcomes known when first published: per draw, the earliest publication time
    of a version file in P holding it."""
    out = {}
    for e in P.entries:
        inf = P.info(e)
        if "error" in inf:
            continue
        t = e["published"].strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        for k in inf["keys"]:
            out[k] = min(out.get(k, t), t)
    return out


def sealed_kw(rec, P):
    """fix 4 (F1): a seal that reached disk when it was built, and the outcome-known map of P."""
    kw = {"sealed_utc": rec.get("generated_at_utc") if isinstance(rec, dict) else None}
    if P is not None:
        kw["outcome_known"] = known_of(P)
    return kw


PUB_V1 = "2028-06-01T00:00:00.000000Z"     # the producer version, before every gen
PUB_V2 = "2030-01-01T00:00:00.000000Z"     # the grading version (ident() default)


def mk_record(PC, prod_rows, prod_sha, tdate, tsess, pool, **kw):
    settings = {"survivor_source": "scored", "pool_size": 20}
    return PC.build_pool_record(arm_id=kw.pop("arm_id", "step6_k20"), settings=settings,
                                dataset_sha256=prod_sha, history_rows=prod_rows,
                                target_date=tdate, target_session=tsess, pool=pool,
                                k_requested=20, generated_at_utc=kw.pop(
                                    "gen", "2029-01-01T00:00:00.000000Z"), **kw)


# --------------------------------------------------------------------------- U gates ----
def u1_states(PC):
    rs = random.Random(1)
    v1 = rows_canonical(30, rs, skip_last_evening=True)      # last date: midday only
    s1 = rows_sha(v1)
    last_date = v1[-1]["date"]
    ev = {"date": last_date, "session": "evening", "draw": 5}
    v2 = v1[:-1] + [ev, v1[-1]]                               # evening sorts before midday
    s2 = rows_sha(v2)
    g2 = ident(s2, "v2", pred=s1)
    P = pubs_for(PC, "u1", [(v1, PUB_V1), (v2, PUB_V2)])
    # fix 2 (B5): every grade_record call below gets the records P unless it passes its own
    _gr = PC.grade_record
    PC = types.SimpleNamespace(**{k: getattr(PC, k) for k in dir(PC) if not k.startswith("__")})
    def _grk(*a, **kw):
        pubs = kw.get("publications", P)
        full = dict(sealed_kw(a[0], pubs if pubs is not None else P))
        full.update(kw)
        full["publications"] = pubs
        return _gr(*a, **full)
    PC.grade_record = _grk     # fix 4 (F1): with the durable seal time and outcome-known map
    hit = mk_record(PC, v1, s1, last_date, "evening", [5, 6, 7])
    miss = mk_record(PC, v1, s1, last_date, "evening", [6, 7])
    check(PC.grade_record(hit, v2, g2, v1)["state"] == PC.GRADED_HIT, "hit")
    check(PC.grade_record(miss, v2, g2, v1)["state"] == PC.GRADED_MISS, "miss")
    check(PC.grade_record(hit, v1, ident(s1), v1)["state"] == PC.PENDING, "pending")
    ab = mk_record(PC, v1, s1, last_date, "evening", [], abstain=True, abstain_reason="signal_gate")
    check(PC.grade_record(ab, v2, g2, v1)["state"] == PC.ABSTAINED, "abstained")
    bad = dict(hit); bad["pool"] = [5, 6, 8]
    check(PC.grade_record(bad, v2, g2, v1)["state"] == PC.ERROR_MALFORMED, "bad pool sha")
    bad2 = dict(hit); bad2["arm_id"] = "x"
    check(PC.grade_record(bad2, v2, g2, v1)["state"] == PC.ERROR_MALFORMED, "bad record sha")
    val = copy.deepcopy(hit); val["pool"] = [5, 1000]; val["pool_sha256"] = PC.pool_sha256(val["pool"])
    val["k_distinct"] = 2; val["record_sha256"] = PC.record_sha256(val)
    check(PC.grade_record(val, v2, g2, v1)["state"] == PC.ERROR_VALUE, "value range")
    valb = copy.deepcopy(hit); valb["pool"] = [True, 6]; valb["pool_sha256"] = PC.pool_sha256(valb["pool"])
    valb["record_sha256"] = PC.record_sha256(valb)
    check(PC.grade_record(valb, v2, g2, v1)["state"] == PC.ERROR_VALUE, "bool value")
    # stale: producer row changed in the grading version
    v2b = copy.deepcopy(v2); v2b[0]["draw"] = (v2b[0]["draw"] + 1) % 1000
    check(PC.grade_record(hit, v2b, ident(rows_sha(v2b)), v1)["state"] == PC.ERROR_STALE, "stale value")
    check(PC.grade_record(hit, v2, g2, None)["state"] == PC.ERROR_STALE, "producer not found")
    held = mk_record(PC, v1, s1, v1[-1]["date"], "midday", [5])
    check(PC.grade_record(held, v2, g2, v1)["state"] == PC.ERROR_STALE, "target held")
    late = mk_record(PC, v1, s1, last_date, "evening", [5], gen="2031-01-01T00:00:00.000000Z")
    check(PC.grade_record(late, v2, g2, v1)["state"] == PC.ERROR_NOT_FROZEN, "not frozen")
    # fix 2: the grading version's own published_utc alone makes a late seal final, even with
    # no publication records (the records check is a second layer, not the only one)
    check(PC.grade_record(late, v2, g2, v1, publications=None)["state"] == PC.ERROR_NOT_FROZEN,
          "not frozen without records")
    nopub = ident(s2, "v2", published=None)
    # fix 1 (N2): no published_utc is retryable, not final ERROR_NOT_FROZEN
    check(PC.grade_record(hit, v2, nopub, v1)["state"] == PC.ERROR_SEAL_UNPROVEN, "no published_utc")
    check(PC.grade_record(hit, v2, g2, v1)["frozen_check"] == "exact", "frozen exact")
    # fix 2 (B5): the direct successor needs the records too; without them it is unproven
    check(PC.grade_record(hit, v2, g2, v1, publications=None)["state"] == PC.ERROR_SEAL_UNPROVEN,
          "exact without publication records")
    check(PC.grade_record("x", v2, g2, v1)["state"] == PC.ERROR_MALFORMED, "non-dict")


def u2_index_shift(PC):
    rs = random.Random(2)
    v1 = rows_canonical(10, rs, skip_last_evening=True)
    s1 = rows_sha(v1)
    d = v1[-1]["date"]
    # pool for the evening, voted at index len(v1); in v2 the evening sits at len(v1)-1
    v2 = v1[:-1] + [{"date": d, "session": "evening", "draw": 321}, v1[-1]]
    r = mk_record(PC, v1, s1, d, "evening", [321])
    P = pubs_for(PC, "u2", [(v1, PUB_V1), (v2, PUB_V2)])
    g = PC.grade_record(r, v2, ident(rows_sha(v2), pred=s1), v1, publications=P, **sealed_kw(r, P))
    check(g["state"] == PC.GRADED_HIT, f"index shift: {g['state']} {g['reason']}")
    check(g["grading_row_index"] == len(v1) - 1, "row found by key, not by index")


def u3_distinct(PC):
    rs = random.Random(3)
    v1 = rows_canonical(5, rs, skip_last_evening=True)
    s1 = rows_sha(v1)
    d = v1[-1]["date"]
    v2 = v1[:-1] + [{"date": d, "session": "evening", "draw": 0}, v1[-1]]
    r = mk_record(PC, v1, s1, d, "evening", [0, 0, 0, 7])
    P = pubs_for(PC, "u3", [(v1, PUB_V1), (v2, PUB_V2)])
    g = PC.grade_record(r, v2, ident(rows_sha(v2), pred=s1), v1,   # fix 1: v2 follows v1
                        publications=P, **sealed_kw(r, P))
    check(g["state"] == PC.GRADED_HIT and g["membership_hit"] is True, "000 is a valid hit")
    check(g["k_distinct"] == 2 and abs(g["baseline_p"] - 0.002) < 1e-12, "distinct k baseline")


def u4_ledger(PC, tmp):
    rs = random.Random(4)
    v1 = rows_canonical(6, rs, skip_last_evening=True)
    s1 = rows_sha(v1)
    d = v1[-1]["date"]
    v2 = v1[:-1] + [{"date": d, "session": "evening", "draw": 9}, v1[-1]]
    a = mk_record(PC, v1, s1, d, "evening", [8])          # earliest: a miss
    b = mk_record(PC, v1, s1, d, "evening", [9])          # later retry: would hit
    P = pubs_for(PC, "u4", [(v1, PUB_V1), (v2, PUB_V2)])
    gr = PC.grade_ledger([a, b], v2, ident(rows_sha(v2), pred=s1), lambda sha: v1 if sha == s1 else None,
                         due_targets=[(d, "evening"), ("2099-01-01", "midday")],
                         publications=P, outcome_known=known_of(P),   # fix 4 (F1)
                         seal_times={1: a["generated_at_utc"], 2: b["generated_at_utc"]})
    st = [g["state"] for g in gr]
    check(st[0] == PC.GRADED_MISS and st[1] == PC.SUPERSEDED, f"earliest rule {st}")
    check(st.count(PC.ERROR_MISSING) == 1, f"missing due target {st}")


def u5_idempotent(PC, tmp):
    rs = random.Random(5)
    v1 = rows_canonical(6, rs, skip_last_evening=True)
    s1 = rows_sha(v1)
    d = v1[-1]["date"]
    v2 = v1[:-1] + [{"date": d, "session": "evening", "draw": 9}, v1[-1]]
    pub = tmp / "u5"; shutil.rmtree(pub, ignore_errors=True); pub.mkdir(parents=True)
    (pub / "v1.json").write_text(json.dumps(v1))
    s1 = PC.sha256_file(pub / "v1.json")
    led = pub / "sealed.jsonl"; grd = pub / "grades.jsonl"
    # fix 4 (F1): the real sealer (records, then receipts); durable time injected before PUB_V2
    PC.append_sealed(led, [mk_record(PC, v1, s1, d, "evening", [9]),
                           mk_record(PC, v1, s1, d, "midday", [9], arm_id="other")],
                     _now=lambda: "2029-01-01T00:00:01.000000Z")
    gid = ident(rows_sha(v2), pred=s1)                     # fix 2: a real, published version
    P = pubs_for(PC, "u5", [(v1, PUB_V1), (v2, PUB_V2)])
    o1 = PC.grade_sealed_ledger(led, grd, gid, v2, search_dirs=[pub], publications=P,
                                outcome_known=known_of(P))
    n1 = grd.read_bytes()
    o2 = PC.grade_sealed_ledger(led, grd, gid, v2, search_dirs=[pub], publications=P,
                                outcome_known=known_of(P))
    check(len(o1["new"]) == 2 and o1["new"][0]["state"] == PC.GRADED_HIT, f"first pass {o1['new']}")
    check(len(o2["new"]) == 0 and grd.read_bytes() == n1, "second pass added grades")
    check(led.read_bytes().count(b"\n") == 2, "ledger rewritten")


def u6_parity(PC):
    import importlib.util
    spec = importlib.util.spec_from_file_location("e2e_grader", REPO / "scripts/diagnostics/e2e_grader.py")
    G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
    rs = random.Random(6)
    for _ in range(300):
        pool = [rs.randrange(1000) for _ in range(rs.randrange(1, 30))]
        o = rs.randrange(1000)
        a = G.validate_pool_values(pool, 1000, "x"); b = PC.validate_pool_values(pool)
        check(a == b, "validate parity")
        check(G.grade_draw(a[0], o) == PC.grade_draw(b[0], o), "grade parity")
        check(G.pool_sha256(pool) == PC.pool_sha256(pool), "pool sha parity")
    for bad in ([1000], [-1], [True], ["1"], [1.0]):
        e1 = e2 = False
        try: G.validate_pool_values(bad, 1000, "x")
        except G.GraderError: e1 = True
        try: PC.validate_pool_values(bad)
        except PC.PoolValueError: e2 = True
        check(e1 and e2, f"bad value parity {bad}")


def u7_chance(PC):
    rs = random.Random(7)
    hist = rows_canonical(1, rs)
    s = rows_sha(hist)
    grading = list(hist)
    recs = []
    for i in range(2000):
        dd = (date(2021, 1, 1) + timedelta(days=i)).isoformat()
        grading.append({"date": dd, "session": "midday", "draw": rs.randrange(1000)})
        recs.append(mk_record(PC, hist, s, dd, "midday", [rs.randrange(1000) for _ in range(20)]))
    # fix 1: these targets are not the draw after `hist` (B2) and the grading version has no
    # publication records (B1); the hit rule is what U7 checks, so it grades in replay mode
    gr = PC.grade_ledger(recs, grading, ident("e" * 64), lambda sha: hist, mode="replay")
    sm = PC.summarize(gr)
    var = sum(g["baseline_p"] * (1 - g["baseline_p"]) for g in gr)
    check(sm["graded"] == 2000, "all graded")
    check(abs(sm["hits"] - sm["expected_hits"]) <= 4 * var ** 0.5, f"chance {sm}")
    # known count: pools hold the outcome on exactly the even-numbered draws
    recs2 = []
    for i in range(200):
        dd = (date(2021, 1, 1) + timedelta(days=i)).isoformat()
        o = grading[1 + i]["draw"] if len(hist) == 2 else None
        o = next(r["draw"] for r in grading if r["date"] == dd)
        pool = [o] if i % 2 == 0 else [(o + 1) % 1000]
        recs2.append(mk_record(PC, hist, s, dd, "midday", pool))
    sm2 = PC.summarize(PC.grade_ledger(recs2, grading, ident("e" * 64), lambda sha: hist, mode="replay"))
    check(sm2["hits"] == 100, f"known count {sm2['hits']}")


def c1_consecutive(D):
    prev = {"pipeline_health": {"consecutive_misses": 2, "current_hit_rate": 0.0, "survivor_count": 1}}
    def cm(state, hits=0):
        pv = {"exact_hits": hits, "pool_size": 20}
        if state is not None:
            pv["grade_state"] = state
        return D.compute_pipeline_health(pv, [{}], prev)["consecutive_misses"]
    check(cm("GRADED_MISS") == 3, "miss +1")
    check(cm("GRADED_HIT", 1) == 0, "hit reset")
    for s in ("PENDING", "ABSTAINED", "SUPERSEDED", "ERROR_MISSING", "ERROR_STALE",
              "ERROR_NOT_FROZEN", "ERROR_MALFORMED", "ERROR_VALUE"):
        check(cm(s) == 2, f"{s} must leave consecutive_misses unchanged")
    check(cm(None) == 3 and cm(None, 1) == 0, "legacy rule unchanged")


# ---------------------------------------------------------------------- Step 6 fixtures --
def build_step6_fixture(fx):
    import numpy as np
    import full_scoring_worker as fw
    from survivor_scorer import SurvivorScorer
    import meta_prediction_optimizer_anti_overfit as mpo
    from models.wrappers.lightgbm_wrapper import LightGBMWrapper
    fx.mkdir(parents=True)
    rs = np.random.RandomState(20261128)
    train = [int(x) for x in rs.randint(0, 1000, 240)]
    hold = [int(x) for x in rs.randint(0, 1000, 30)]
    seeds = sorted(set(int(x) for x in rs.randint(0, 2 ** 31, 50)))[:40]
    rows = fw.score_survivors(seeds, train, prng_type="java_lcg", mod=1000,
                              scorer_class=SurvivorScorer, holdout_history=hold)
    # mixed skips: half the rows carry a variable-skip span, skip_min = 2
    for i, r in enumerate(rows):
        if i % 2:
            r["features"]["skip_min"] = 2.0
            r["features"]["skip_max"] = 5.0
    sv = fx / "survivors_with_scores.json"
    sv.write_text(json.dumps(rows))
    hist = []
    d0 = date(2020, 1, 1)
    for i, v in enumerate(train):           # canonical: evening before midday on a date
        hist.append({"date": (d0 + timedelta(days=i // 2)).isoformat(),
                     "session": "evening" if i % 2 == 0 else "midday", "draw": v})
    (fx / "history.json").write_text(json.dumps(hist))
    (fx / "optimal_window_config.json").write_text(json.dumps({"prng_type": "java_lcg"}))
    cfg = {"prediction": {"pool_size": 20, "k": 20, "use_dual_sieve": True,
                          "prng": {"prng_type": "java_lcg", "mod": 1000, "skip": 0},
                          "output": {"save_predictions": True, "log_level": "WARNING"}}}
    (fx / "prediction_config.json").write_text(json.dumps(cfg))
    (fx / "forward.json").write_text(json.dumps(rows))
    X, y, schema, _ = mpo.load_survivors_with_features(str(sv))
    from utils.training_input import record_for_file      # fix 5 (B2)
    sq = mpo.compute_signal_quality(y, target_name="holdout_quality")
    md = fx / "models"; md.mkdir()
    lg = LightGBMWrapper(config={"n_estimators": 20, "num_leaves": 7, "force_cpu": True}, device="cpu")
    lg.fit(X, y); lg.save(str(md / "best_model.txt"))
    sc = {"schema_version": "3.4.0", "model_type": "lightgbm",
          "checkpoint_path": str(md / "best_model.txt"), "checkpoint_format": "txt",
          "feature_schema": schema, "signal_quality": sq,
          # fix 4 (F6): Step 5 records its windows; the labels end at the history's last draw
          "data_context": {"training_window": {"start_draw": 1, "end_draw": len(train) - 30,
                                               "draw_count": len(train) - 30},
                           "holdout_window": {"start_draw": len(train) - 29, "end_draw": len(train),
                                              "draw_count": 30},
                           # fix 5 (attack-3 B2): Step 5 --record-training-input on records the
                           # file this model was fit on (utils/training_input.py); Step 6 scored
                           # binds its rows to it
                           "training_input": record_for_file(sv, len(X))},
          "training_metrics": {}, "hyperparameters": {},
          "agent_metadata": {"pipeline_step": 5, "run_id": "fixture"}}
    (md / "best_model.meta.json").write_text(json.dumps(sc))
    return {"fx": fx, "rows": rows, "hist": hist, "models": md}


def run_pg(fx, pg_file, extra, env_path=None):
    cmd = [sys.executable, str(pg_file), "--config", str(fx / "prediction_config.json"),
           "--lottery-history", str(fx / "history.json"), "--models-dir", str(fx / "models"),
           "--log-level", "WARNING"] + extra
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(cmd, cwd=str(fx), env=env, capture_output=True, text=True, timeout=600)


VOLATILE = {"timestamp", "generated_at", "created_at", "run_id", "agent_run_id", "started_at",
            "completed_at", "duration_seconds", "pipeline_run_id", "draw_timestamp",
            "timestamp_injected"}


# [hash policy B6, 2026-12-02] Step 6 appends the files it read to agent_metadata.inputs, each
# {file, hash, required, role}, after the two legacy entries (kept unchanged). The baseline never
# writes them. Those entries alone are set aside before the canonical file is compared; they are
# gated in tests/test_hash_policy_b1_b6.py (B6).
# [hash policy W7, s53f] Only the expected entries are set aside: exactly `roles`, in that order and
# count, right after the two legacy entries, each {file, hash, required, role} with a sha256 hash.
# Anything else (an extra, a duplicate, another order) is left in place and fails the comparison.
_HASH_POLICY_KEYS = {"file", "hash", "required", "role"}


def drop_hash_policy_inputs(obj, roles):
    import re
    am = obj.get("agent_metadata") if isinstance(obj, dict) else None
    inp = am.get("inputs") if isinstance(am, dict) else None
    if not isinstance(inp, list) or len(inp) != 2 + len(roles):
        return obj
    if all(isinstance(e, dict) and set(e) == _HASH_POLICY_KEYS and e["role"] == r and e["required"] is True
           and isinstance(e["hash"], str) and re.fullmatch(r"sha256:[0-9a-f]{64}", e["hash"])
           for e, r in zip(inp[2:], roles)):
        am["inputs"] = inp[:2]
    return obj


def strip_volatile(x):
    if isinstance(x, dict):
        return {k: strip_volatile(v) for k, v in x.items() if k not in VOLATILE}
    if isinstance(x, list):
        return [strip_volatile(v) for v in x]
    return x


def s1_defaults(F, base_pg):
    fx = F["fx"]
    outs = []
    for pg in (base_pg, REPO / "prediction_generator.py"):
        p = fx / "predictions" / "next_draw_prediction.json"
        if p.exists():
            p.unlink()
        r = run_pg(fx, pg, ["--survivors-forward", str(fx / "forward.json")])
        check(r.returncode == 0, f"default run exit {r.returncode}: {r.stderr[-800:]}")
        obj = json.loads(p.read_text())
        # [s117a fix, 2026-12-07] the B6 hash entries are set aside on BOTH sides: since the
        # hash landing (aa29a31) the baseline (git HEAD) file writes them too, so the former
        # one-sided drop left the baseline's entries in place and this gate was red on main
        # (inputs 8 vs 2). The entries themselves are gated in tests/test_hash_policy_b1_b6.py
        # (B6); the drop is a no-op when a side carries no hash entries.
        obj = drop_hash_policy_inputs(obj, ["step6_config", "upstream_config",
                                            "survivors_forward", "lottery_history",
                                            "model_sidecar", "model_checkpoint"])
        outs.append(strip_volatile(obj))
    check(outs[0] == outs[1], "default canonical file differs from baseline")
    check(not (fx / "predictions" / "sealed_pools.jsonl").exists(), "default wrote a ledger")
    return outs[1]


def s2_scored_seal(F):
    fx = F["fx"]
    led = fx / "predictions" / "sealed_pools.jsonl"
    if led.exists():
        led.unlink()
    r = run_pg(fx, REPO / "prediction_generator.py",
               ["--survivor-source", "scored", "--survivors-scored", str(fx / "survivors_with_scores.json"),
                "--seal-pool-ledger", str(led), "--target-date", "2020-04-30",
                "--target-session", "midday", "--seal-k", "5", "20"])   # fix 1 (B2): the next draw
    check(r.returncode == 0, f"scored seal exit {r.returncode}: {r.stderr[-800:]}")
    lines = led.read_text().splitlines()
    check(len(lines) == 2, f"one line per k, got {len(lines)}")
    recs = [json.loads(x) for x in lines]
    canon = json.loads((fx / "predictions" / "next_draw_prediction.json").read_text())
    check(canon["metadata"]["method"] == "scored_rows", "method scored_rows")
    from holdout_quality import get_survivor_skip
    by_seed = {int(rw["seed"]): get_survivor_skip(rw["features"]) for rw in F["rows"]}
    for rec, K in zip(recs, (5, 20)):
        check(rec["record_sha256"] == PC_REAL.record_sha256(rec), "record sha")
        check(rec["target"] == {"combined_index": len(F["hist"]), "date": "2020-04-30",
                                "session": "midday"}, "target as declared")
        check(rec["k_requested"] == K and rec["arm_id"] == f"step6_k{K}", "k per record")
        check(rec["dataset_sha256"] == PC_REAL.sha256_file(fx / "history.json"), "dataset sha")
        check([by_seed[s] for s in rec["pool_seeds"]] == rec["pool_skips"], "Step 3 skip rule")
        check(rec["settings"]["survivor_source"] == "scored", "settings source")
    check(recs[1]["pool"] == canon["predictions"], "k=20 pool equals canonical predictions")
    check(recs[0]["pool"] == recs[1]["pool"][:5], "k=5 is the prefix")
    check(any(s == 2 for s in recs[1]["pool_skips"]) or 2 not in by_seed.values(),
          "variable-skip rows vote with skip_min")
    return recs


def s3_refuse(F):
    fx = F["fx"]
    led = fx / "predictions" / "sealed_refuse.jsonl"
    h = F["hist"][-1]
    r = run_pg(fx, REPO / "prediction_generator.py",
               ["--survivor-source", "scored", "--survivors-scored", str(fx / "survivors_with_scores.json"),
                "--seal-pool-ledger", str(led), "--target-date", h["date"],
                "--target-session", h["session"]])
    check(r.returncode == 5, f"refusal exit {r.returncode}")
    check(not led.exists(), "refusal appended a record")


def write_version(pub, rows, pred_sha, stamp):
    data = json.dumps(rows).encode()
    sha = PC_REAL.sha256_bytes(data)
    name = f"daily3-{stamp}Z-{sha[:12]}.json"
    (pub / name).write_bytes(data)
    man = {"manifest_schema_version": 1, "version_id": name[:-5], "filename": name,
           "sha256": sha, "size_bytes": len(data), "record_count": len(rows),
           "published_utc": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[9:11]}:{stamp[11:13]}:"
                            f"{stamp[13:15]}.{stamp[15:21]}Z",
           "predecessor_sha256": pred_sha, "dataset_lineage_id": "fixture"}
    return name, sha, man


def s4_ch13_sealed(F, tmp):
    run = tmp / "s4"; shutil.rmtree(run, ignore_errors=True); run.mkdir(parents=True)
    pub = run / "pub"; pub.mkdir()
    v1 = F["hist"]
    n1, sha1, m1 = write_version(pub, v1, None, "20200101T000000000000")
    d_last = v1[-1]["date"]
    rs = random.Random(44)
    # fix 1 (B2): the target is the draw after v1 (the next date's midday); v2 adds only it
    nd = (date.fromisoformat(d_last) + timedelta(days=1)).isoformat()
    v2 = v1 + [{"date": nd, "session": "midday", "draw": rs.randrange(1000)}]
    n2, sha2, m2 = write_version(pub, v2, sha1, "20991231T000000000000")
    (pub / "daily3_current.json").write_text(json.dumps(m2))
    fx = F["fx"]
    led = run / "sealed_pools.jsonl"
    shutil.copy(pub / n1, fx / n1)
    for sess in ("midday",):
        r = subprocess.run([sys.executable, str(REPO / "prediction_generator.py"), "--config",
                            str(fx / "prediction_config.json"), "--lottery-history", str(fx / n1),
                            "--models-dir", str(fx / "models"), "--log-level", "WARNING",
                            "--survivor-source", "scored", "--survivors-scored",
                            str(fx / "survivors_with_scores.json"), "--seal-pool-ledger", str(led),
                            "--target-date", nd, "--target-session", sess],
                           cwd=str(fx), env=dict(os.environ, CUDA_VISIBLE_DEVICES="",
                                                 PYTHONPATH=str(REPO)),
                           capture_output=True, text=True, timeout=600)
        check(r.returncode == 0, f"seal v1 {sess} exit {r.returncode}: {r.stderr[-600:]}")
    (fx / n1).unlink()
    rec = json.loads(led.read_text().splitlines()[0])
    check(rec["dataset_version_id"] == n1[:-5] and rec["dataset_sha256"] == sha1, "version identity")
    grades = run / "pool_grades.jsonl"
    # fix 4 (F1): the intake learns the target outcome when v2 is published (2099)
    known = run / "outcome_known.jsonl"
    known.write_text(json.dumps(PC_REAL.outcome_known_line(nd, "midday", m2["published_utc"])) + "\n")
    cmd = [sys.executable, str(REPO / "chapter_13_diagnostics.py"), "--pool-source", "sealed",
           "--dataset-pointer", str(pub / "daily3_current.json"), "--sealed-ledger", str(led),
           "--pool-grades", str(grades), "--outcome-known-log", str(known),
           "--output", str(run / "post.json"), "--no-archive"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO))
    p1 = subprocess.run(cmd, cwd=str(run), env=env, capture_output=True, text=True, timeout=300)
    check(p1.returncode == 0, f"ch13 sealed exit {p1.returncode}: {p1.stdout[-800:]}")
    b1 = grades.read_bytes()
    p2 = subprocess.run(cmd, cwd=str(run), env=env, capture_output=True, text=True, timeout=300)
    check(p2.returncode == 0 and grades.read_bytes() == b1, "second Ch13 run added grades")
    g = [json.loads(x) for x in b1.decode().splitlines()]
    check(len(g) == 1 and all(x["state"] in PC_REAL.IN_HIT_RATE for x in g), f"grade {g}")
    check(all(x["frozen_check"] == "exact" for x in g), "direct successor: exact frozen check")
    post = json.loads((run / "post.json").read_text())
    pv = post["prediction_validation"]
    check(pv["grade_state"] == g[0]["state"] and "exact_hits" in pv and "k_distinct" in pv, "pv fields")
    check(post["sealed_grading"]["due_target"] == {"date": nd, "session": "midday"}, "due = latest in time")
    return post


def s5_ch13_legacy(F, tmp, base_diag):
    run = tmp / "s5"; shutil.rmtree(run, ignore_errors=True); run.mkdir(parents=True)
    (run / "prediction_pool.json").write_text(json.dumps(
        {"predictions": [{"value": 1, "rank": 1}, {"value": 1, "rank": 2}, {"value": 7, "rank": 3}]}))
    (run / "lottery_history.json").write_text(json.dumps({"draws": [{"draw": 1}, {"draw": 7}]}))
    outs = []
    for i, f in enumerate((base_diag, REPO / "chapter_13_diagnostics.py")):
        for x in (".previous_diagnostics.json",):
            if (run / x).exists():
                (run / x).unlink()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO))
        p = subprocess.run([sys.executable, str(f), "--output", str(run / f"post{i}.json"),
                            "--no-archive"], cwd=str(run), env=env, capture_output=True, text=True,
                           timeout=300)
        check(p.returncode == 0, f"legacy ch13 exit {p.returncode}: {p.stdout[-500:]}")
        o = strip_volatile(json.loads((run / f"post{i}.json").read_text()))
        if i == 1:  # [hash policy B10, s48h 2026-12-02] the one added key, checked and set aside
            ih = o.pop("input_sha256", None)
            check(isinstance(ih, dict) and ih["lottery_history"]["sha256"] == hashlib.sha256(
                (run / "lottery_history.json").read_bytes()).hexdigest(), "input_sha256 missing or wrong")
        o.pop("input_sha256", None)  # a baseline (git HEAD) that already carries B10
        outs.append(o)
    check(outs[0] == outs[1], "legacy Ch13 output differs from baseline")


# ------------------------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-step6", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    for bad in ("/tmp", "/dev/shm", "/var/tmp"):
        if str(out).startswith(bad):
            sys.exit(f"--out under {bad} refused")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    PUB_ROOT["d"] = out / "pubs"
    pc_path = REPO / "pool_contract.py"
    unit = [
        ("U1", u1_states, [("stale check skipped", "        why = _producer_inside(prod_rows, cutoff, gidx)\n",
                            "        why = None\n"),
                           ("frozen check skipped", "        if seal_t >= pub:", "        if False:"),
                           # row B179: the hold (_hold_until_target) is a second guard on this, so the
                           # mutant also lets a counted state through it
                           ("pending graded as miss",
                            ('return _grade(PENDING, "target not yet in the grading version"',
                             '    if g["state"] not in FINAL_STATES or not isinstance(record, dict):\n'),
                            ('return _grade(GRADED_MISS, "target not yet in the grading version"',
                             '    if g["state"] not in FINAL_STATES or g["state"] in IN_HIT_RATE '
                             'or not isinstance(record, dict):\n')),
                           ("record sha not checked", '        if r["record_sha256"] != record_sha256(r):',
                            '        if False:')]),
        ("U2", u2_index_shift, [("lookup by row index", "    hit = gidx.by_key.get(tkey)\n",
                                 "    _i = record['target']['combined_index']\n"
                                 "    hit = ((gidx.rows[_i]['draw'], _i) if _i < len(gidx.rows) and "
                                 "(gidx.rows[_i]['date'], gidx.rows[_i]['session']) == tkey else None)\n")]),
        ("U3", u3_distinct, [("raw k baseline", '    k = len(distinct)\n', '    k = len(record["pool"])\n')]),
        ("U4", u4_ledger, [("latest graded", "                    first_line.setdefault(key, lineno)",
                            "                    first_line[key] = lineno"),
                           ("no missing check",          # s423a (B133): the line now also names damaged pins
                            # s511a (B193): and a missing decision a checked grade disproves (md)
                            "            if (aid, d, s) not in first_line or (aid, d, s) in damaged_pins or md is not None:",
                            "            if False:")]),
        ("U5", u5_idempotent, [("no idempotence",           # s423a (s218a item 12): regrade check
                                "            prev = done_keys.get(k)\n            if prev is not None:\n",
                                "            prev = done_keys.get(k)\n            if False:\n")]),
        ("U6", u6_parity, [("bool accepted", "    return isinstance(x, int) and not isinstance(x, bool)",
                            "    return isinstance(x, int)")]),
        ("U7", u7_chance, [("hit on any near value", "    return 1 if outcome in distinct_values else 0",
                            "    return 1 if any(abs(v - outcome) <= 2 for v in distinct_values) else 0")]),
    ]
    for name, fn, muts in unit:
        try:
            fn(PC_REAL) if fn.__code__.co_argcount == 1 else fn(PC_REAL, out)
            RESULTS.append((name, "PASS", ""))
        except Exception as e:
            RESULTS.append((name, "FAIL", f"{type(e).__name__}: {e}"))
        for label, old, new in muts:
            m = load_mutant(pc_path, old, new, f"pc_mut_{name}")
            g = (lambda M, fn=fn: fn(M)) if fn.__code__.co_argcount == 1 else (lambda M, fn=fn: fn(M, out))
            run_mutant(g, m, label, name)
    import chapter_13_diagnostics as D
    try:
        c1_consecutive(D); RESULTS.append(("C1", "PASS", ""))
    except Exception as e:
        RESULTS.append(("C1", "FAIL", f"{type(e).__name__}: {e}"))
    dm = load_mutant(REPO / "chapter_13_diagnostics.py",
                     '            else:\n                consecutive_misses = prev_misses\n',
                     '            else:\n                consecutive_misses = prev_misses + 1\n', "d_mut")
    run_mutant(c1_consecutive, dm, "non-graded states count as misses", "C1")

    if not a.skip_step6:
        F = build_step6_fixture(out / "fx")
        base_pg = out / "fx" / "baseline_prediction_generator.py.txt"
        base_pg.write_text(subprocess.run(["git", "-C", str(REPO), "show", "HEAD:prediction_generator.py"],
                                          capture_output=True, text=True, check=True).stdout)
        base_d = out / "baseline_chapter_13_diagnostics.py.txt"
        base_d.write_text(subprocess.run(["git", "-C", str(REPO), "show", "HEAD:chapter_13_diagnostics.py"],
                                         capture_output=True, text=True, check=True).stdout)
        for name, fn in (("S1", lambda: s1_defaults(F, base_pg)), ("S2", lambda: s2_scored_seal(F)),
                         ("S3", lambda: s3_refuse(F)), ("S4", lambda: s4_ch13_sealed(F, out)),
                         ("S5", lambda: s5_ch13_legacy(F, out, base_d))):
            try:
                fn(); RESULTS.append((name, "PASS", ""))
            except Exception as e:
                RESULTS.append((name, "FAIL", f"{type(e).__name__}: {e}"))
        # Step 6 mutant for S2: scored rows fall back to the default skip
        mut_dir = out / "mut_pg"; mut_dir.mkdir()
        src = (REPO / "prediction_generator.py").read_text().replace(
            "            return get_survivor_skip(feats if isinstance(feats, dict) else {})",
            "            return fallback_skip")
        (mut_dir / "prediction_generator.py").write_text(src)
        killed = False
        try:
            fx = F["fx"]
            led = fx / "predictions" / "sealed_mut.jsonl"
            r = run_pg(fx, mut_dir / "prediction_generator.py",
                       ["--survivor-source", "scored", "--survivors-scored",
                        str(fx / "survivors_with_scores.json"), "--seal-pool-ledger", str(led),
                        "--target-date", "2020-04-30", "--target-session", "midday"])
            rec = json.loads(led.read_text().splitlines()[0])
            from holdout_quality import get_survivor_skip
            by_seed = {int(rw["seed"]): get_survivor_skip(rw["features"]) for rw in F["rows"]}
            killed = [by_seed[s] for s in rec["pool_seeds"]] != rec["pool_skips"]
        except Exception:
            killed = True
        MUTANTS.append(("S2", "scored rows use the default skip", "KILLED" if killed else "SURVIVED"))
        shutil.rmtree(mut_dir, ignore_errors=True)

    print("\nGATES")
    for n, st, msg in RESULTS:
        print(f"  {n:4s} {st}  {msg}")
    print("\nMUTANTS")
    for g, lab, st in MUTANTS:
        print(f"  {g:4s} {st:9s} {lab}")
    ok = all(st == "PASS" for _, st, _ in RESULTS) and all(st == "KILLED" for *_, st in MUTANTS)
    print("\nRESULT:", "ALL PASS, ALL MUTANTS KILLED" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
