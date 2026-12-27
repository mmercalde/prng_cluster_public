#!/usr/bin/env python3
"""s893a: which output number of a survivor meets which draw, shown by run.

Made-up numbers only. Reads no file but the repository's own modules. No card (CUDA hidden),
no training, no pipeline step. Positions only: nothing here measures hit rate or judges a sieve.

Run from the root of a `git archive` tree:  python3 <this file>

Kernel: the existing processor form tests/phase6/known_answer_reference.py (hand-transcribed
from java_lcg_flexible_sieve / java_lcg_reverse_sieve / java_lcg_hybrid_multi_strategy_sieve).

How the output numbers of the real functions are seen: the two java_lcg references in
prng_registry.KERNEL_REGISTRY are wrapped by a spy that writes down (n, skip) of every call.
Both references emit n consecutive outputs starting at output number `skip` (counted from 0 =
the first output after the seed). The spy changes no value.
"""
import os
import sys
import types
import logging

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.getcwd())
logging.disable(logging.CRITICAL)

import prng_registry as PR                                     # noqa: E402
from tests.phase6 import known_answer_reference as KAR         # noqa: E402

CALLS = []
_ent = PR.KERNEL_REGISTRY["java_lcg"]
_cpu0, _gpu0 = _ent["cpu_reference"], _ent.get("pytorch_gpu")


def _cpu_spy(seed, n, skip=0, **kw):
    CALLS.append(("cpu", int(n), int(skip)))
    return _cpu0(seed, n, skip=skip, **kw)


def _gpu_spy(seeds, n, mod, device="cuda", skip=0, **kw):
    CALLS.append(("gpu", int(n), int(skip)))
    return _gpu0(seeds, n, mod, device, skip, **kw)


_ent["cpu_reference"] = _cpu_spy
if _gpu0 is not None:
    _ent["pytorch_gpu"] = _gpu_spy

import survivor_scorer as SS                                   # noqa: E402
import full_scoring_worker as FSW                              # noqa: E402
import prediction_generator as PG                              # noqa: E402
from scripts.practice import practice_streams as PS            # noqa: E402
from utils.dataset_histories import split_history              # noqa: E402

SEED = 0x2B3C4D5E          # made up
OTHER = 0x0BADF00D         # made up: fills rows that are not in the kernel's window
N_DAYS = 50                # 100 rows when two sessions
WINDOW = 30


def raw(seed, upto):
    return _cpu0(seed, upto, skip=0)


def make_rows(two_sessions, trial_sessions, anchor, s):
    """Rows in FILE order. Two sessions: file order is daily3_sort, evening stored before midday.
    Kernel convention: the k-th row of the trial's session-filtered list, k >= anchor, is output
    s + (k - anchor)(s+1). Every other row comes from OTHER."""
    rows = []
    for d in range(N_DAYS):
        date = f"2020-{1 + d // 28:02d}-{1 + d % 28:02d}"
        for sess in (["evening", "midday"] if two_sessions else ["midday"]):
            rows.append({"date": date, "session": sess})
    filt = [i for i, r in enumerate(rows) if trial_sessions is None or r["session"] in trial_sessions]
    R = raw(SEED, s + (len(rows) + 2) * (s + 1) + 2)
    Ro = raw(OTHER, len(rows) + 2)
    kpos = {}
    for k, i in enumerate(filt):
        if k >= anchor:
            kpos[i] = s + (k - anchor) * (s + 1)
    for i, r in enumerate(rows):
        r["draw"] = (R[kpos[i]] if i in kpos else Ro[i]) % 1000
    # next draw after the file, in the kernel's frame (same session list, next k)
    k_next = len(filt) - anchor
    nxt = s + k_next * (s + 1)
    return rows, kpos, filt, nxt, R


def fmt(pos):
    return "-" if pos is None else str(pos)


def show(label, row_ids, rows, kpos, func_pos, limit=4):
    agree = sum(1 for i in row_ids if kpos.get(i) == func_pos[i])
    print(f"  {label}: rows {row_ids[0]}..{row_ids[-1]} ({len(row_ids)}), "
          f"same output number as the kernel: {agree}/{len(row_ids)}")
    pick = row_ids[:limit] + (row_ids[-2:] if len(row_ids) > limit else [])
    for i in pick:
        r = rows[i]
        print(f"      file row {i:3d} {r['date']} {r['session']:7s}  kernel output {fmt(kpos.get(i)):>4s}"
              f"   this function output {func_pos[i]:>4d}")


def run_case(title, two_sessions, trial_sessions, anchor, s):
    print("=" * 100)
    print(f"{title}: skip s={s}, window anchor={anchor}, window {WINDOW}, "
          f"trial sessions={trial_sessions or 'all in file'}, file sessions={'2 (evening stored first)' if two_sessions else '1'}")
    rows, kpos, filt, nxt, R = make_rows(two_sessions, trial_sessions, anchor, s)
    draws = [r["draw"] for r in rows]
    split, train, hold = split_history(draws)
    print(f"  rows {len(rows)}, split (Step 1's own function) {split}: train rows 0..{split-1}, holdout rows {split}..{len(rows)-1}")

    # (a) the kernel on its own window, through the processor form
    win_rows = filt[anchor:anchor + WINDOW]
    resid = [draws[i] for i in win_rows]
    for rev in (False, True):
        got = KAR.constant_sieve(resid, SEED, 1, reverse=rev, skip_min=0, skip_max=8,
                                 offset=0, threshold=0.0)
        rate, best = got[SEED]
        print(f"  ({'b' if rev else 'a'}) kernel {'reverse' if rev else 'forward'}: best skip {best}, "
              f"match fraction {rate:.3f} (window file rows {win_rows[0]}..{win_rows[-1]})")

    # (d) (e) (f): the real Step 3 call, one survivor, metadata as the NPZ carries it
    meta = {SEED: {"skip_min": 0, "skip_max": 8, "skip_range": 8, "offset": anchor,
                   "window_size": WINDOW, "forward_count": 1.0, "reverse_count": 1.0}}
    CALLS.clear()
    res = FSW.score_survivors([SEED], train, prng_type="java_lcg", mod=1000,
                              scorer_class=SS.SurvivorScorer, survivor_metadata=meta,
                              holdout_history=hold)[0]
    calls = list(CALLS)
    # call 1: holdout_hits (cpu, n=len(hold), skip=split); call 2: batch features (gpu or cpu,
    # n=len(train), skip=0); call 3: holdout_features (cpu, n=len(hold), skip=skip_min)
    print(f"  spy, Step 3 calls (ref, n, skip): {calls}")
    hh = [c for c in calls if c[1] == len(hold) and c[2] == split]
    tr = [c for c in calls if c[1] == len(train)]
    hf = [c for c in calls if c[1] == len(hold) and c not in hh]
    pos_train = {i: tr[0][2] + i for i in range(split)}
    show("(d) extract_ml_features_batch, the 19 order inputs", list(range(split)), rows, kpos, pos_train)
    print(f"      exact_matches {res['features']['exact_matches']:.0f} of {split}, "
          f"residue_1000_match_rate {res['features']['residue_1000_match_rate']:.3f}")
    pos_hh = {split + h: hh[0][2] + h for h in range(len(hold))}
    show("(e) holdout_hits", list(range(split, len(rows))), rows, kpos, pos_hh)
    print(f"      holdout_hits {res['holdout_hits']:.3f}")
    pos_hf = {split + h: hf[0][2] + h for h in range(len(hold))}
    show("(f) holdout_features -> holdout_quality", list(range(split, len(rows))), rows, kpos, pos_hf)
    print(f"      holdout_features.residue_1000_match_rate "
          f"{res['holdout_features']['residue_1000_match_rate']:.3f}, holdout_quality {res['holdout_quality']:.4f}")

    # (f') the same, with the kernel's best skip put where get_survivor_skip looks first
    best_fwd = KAR.constant_sieve(resid, SEED, 1, reverse=False, skip_min=0, skip_max=8,
                                  offset=0, threshold=0.0)[SEED][1]
    meta2 = {SEED: dict(meta[SEED], skip_best=best_fwd)}
    CALLS.clear()
    res2 = FSW.score_survivors([SEED], train, prng_type="java_lcg", mod=1000,
                               scorer_class=SS.SurvivorScorer, survivor_metadata=meta2,
                               holdout_history=hold)[0]
    print(f"  (f') same with skip_best={best_fwd} given (no Step 1 writes it today): spy {list(CALLS)}; "
          f"holdout residue_1000_match_rate {res2['holdout_features']['residue_1000_match_rate']:.3f}")

    # (g) Step 6's vote: the real _build_prediction_pool, unbound, on a stub with no model
    scorer = SS.SurvivorScorer(prng_type="java_lcg", mod=1000)
    stub = types.SimpleNamespace(
        config=types.SimpleNamespace(require_feature_schema=False, schema_check="off",
                                     survivor_source="scored", default_skip=0),
        feature_names=["score"], model=None, model_meta={}, scorer=scorer,
        logger=logging.getLogger("stub"), _normalize_features=False)
    stub._get_survivor_skip = types.MethodType(PG.PredictionGenerator._get_survivor_skip, stub)
    stub._empty_pool_result = lambda: {}
    surv = {"seed": SEED, "features": {"score": 1.0, "skip_min": 0.0}}
    CALLS.clear()
    out = PG.PredictionGenerator._build_prediction_pool(stub, [surv], draws, pool_size=1)
    (ref, n, sk), = [c for c in CALLS]
    vote_pos = sk + (n - 1)
    print(f"  (g) Step 6 vote on the full file of {len(draws)} rows: spy {list(CALLS)} -> output number "
          f"{vote_pos} voted for the next draw; kernel frame says {nxt}; vote {out['predictions'][0]}, "
          f"kernel's next output {R[nxt] % 1000}")
    return rows


def practice_case(s):
    print("=" * 100)
    print(f"(h) practice stream generator, one machine, java_lcg seed {SEED}, pre={s}, post=0, "
          f"chronological consumption, file_order daily3_sort")
    spec = {"calendar": {"source": "synthetic", "start_date": "2020-01-01", "n_days": 4,
                         "sessions": ["midday", "evening"]},
            "machines": [{"family": "java_lcg", "seed": SEED, "kwargs": {}, "burn_in": 0,
                          "output_range": None, "seed_transform": "raw"}],
            "consumption": {"default": {"pre": s, "post": 0, "anomaly": {"prob": 0.0, "units": 0}}}}
    recs, truth = PS.build_practice(spec)
    by_key = {(t["date"], t["session"]): t for t in truth["rows"]}
    for i, r in enumerate(recs):
        t = by_key[(r["date"], r["session"])]
        print(f"      file row {i} {r['date']} {r['session']:7s}  generator used output {t['used'][0][0]:>3d}"
              f"   kernel (both sessions, anchor 0) lays output {s + i * (s + 1):>3d} on this row")


def hybrid_case():
    print("=" * 100)
    print("(c) hybrid forward kernel, processor form: gaps before each draw [2,3,2,4,3,2,...] (made up)")
    gaps = [2, 3, 2, 4, 3, 2] * 5
    out = KAR.generate_variable_stream(SEED, gaps)
    strategies = [{"max_consecutive_misses": 3, "skip_tolerance": 5, "enable_reseed_search": False}]
    try:
        got = KAR.hybrid_forward_sieve(out, SEED, 1, strategies=strategies, threshold=0.0)
    except TypeError as e:
        print("      hybrid reference call refused:", e)
        return
    rate, sid, seq, ndef = got[SEED]
    pos, p = [], -1
    for g in seq[:ndef]:
        p += g + 1
        pos.append(p)
    print(f"      rate {rate:.3f}; skip sequence found {seq[:8]}...; draw i met output {pos[:8]}...")
    print("      none of this sequence reaches Step 3: extract_survivor_records keeps seed and match_rate only")


def stepped_sketch():
    """UNTESTED SKETCH of a correction, checked here on made-up numbers only: the kernel's strided
    outputs are a java_lcg with stepped constants A = a^(s+1), C = c(1 + a + ... + a^s) mod 2^48,
    so the existing java_lcg_cpu(seed, n, skip=j, a=A, c=C) gives outputs j..j+n-1 of the
    kernel's frame (generator_phase 0)."""
    print("=" * 100)
    print("SKETCH: stepped constants through the existing java_lcg_cpu, against the processor form")
    a, c, m = KAR.JAVA_A, KAR.JAVA_C, 1 << 48
    for s in (0, 3, 7, 16):
        A, C = 1, 0
        for _ in range(s + 1):
            A, C = (a * A) % m, (a * C + c) % m
        for j in (0, 25, 40):
            want = KAR.generate_constant_stream(SEED, j + 20, skip=s)[j:]
            got = _cpu0(SEED, 20, skip=j, a=A, c=C)
            print(f"      s={s:2d} first index j={j:2d}: equal to the kernel's outputs j..j+19: {want == got}")


if __name__ == "__main__":
    stepped_sketch()
    for s in (0, 3, 7):
        run_case("CASE 1 one session", False, None, 0, s)
    run_case("CASE 2 one session, window not at file start", False, None, 10, 3)
    for s in (0, 3):
        run_case("CASE 3 two sessions, trial both", True, None, 10, s)
    run_case("CASE 4 two sessions, trial midday only", True, ["midday"], 10, 3)
    for s in (0, 3):
        practice_case(s)
    hybrid_case()
