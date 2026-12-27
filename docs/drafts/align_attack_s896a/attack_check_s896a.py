#!/usr/bin/env python3
"""s896a attack: independent checks of s893a and s894a. Made-up numbers only.

Usage: attack_check_s896a.py TREE WORK
  TREE = a `git archive HEAD` tree; WORK = an empty folder outside every repository.
Reads no dataset, pointer, draw or ledger file. No card (CUDA hidden), no training, no pipeline
step, no network. Nothing here measures hit rate or judges anything by whether a seed is found.

Method differs from s893a on purpose: no spy on the registry. Each real function is judged by its
VALUES: the draws are planted in the kernel's frame, so a function that lays the right output on a
row agrees with that row's draw, and one that does not agrees only by chance (about 1 in 1000).
"""
import hashlib, importlib.util, json, logging, os, random, subprocess, sys, types
from datetime import date, timedelta
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
sys.dont_write_bytecode = True
TREE, WORK = (Path(p).resolve() for p in sys.argv[1:3])
sys.path.insert(0, str(TREE))
os.chdir(WORK)
logging.disable(logging.CRITICAL)

import numpy as np                                             # noqa: E402
import prng_registry as PR                                     # noqa: E402
from tests.phase6 import known_answer_reference as KAR         # noqa: E402
import survivor_scorer as SS                                   # noqa: E402
import full_scoring_worker as FSW                              # noqa: E402
import prediction_generator as PG                              # noqa: E402
from utils.dataset_histories import split_history              # noqa: E402
from models.global_state_tracker import GlobalStateTracker     # noqa: E402

CPU = PR.KERNEL_REGISTRY["java_lcg"]["cpu_reference"]
M48 = (1 << 48) - 1
SEED = 0x13579BDF        # made up, not s893a's
W = 24                   # window size, not s893a's


def kernel_outputs(seed, n, s, g=0):
    """Outputs 0..n-1 of the constant kernel's frame, by my own stepped constants (not s893a's code):
    output i = raw output number g + s + i(s+1)."""
    a, c = KAR.JAVA_A, KAR.JAVA_C
    A, C = 1, 0
    for _ in range(s + 1):
        A, C = (a * A) % (M48 + 1), (a * C + c) % (M48 + 1)
    st = seed & M48
    for _ in range(g + s + 1):
        st = (a * st + c) & M48
    out = []
    for _ in range(n):
        out.append((st >> 16) & 0xFFFFFFFF)
        st = (A * st + C) & M48          # one stepped advance = s+1 single advances
    return out


def rows_in_file_order(n_days, two):
    rows = []
    for d in range(n_days):
        dt = (date(2031, 3, 1) + timedelta(days=d)).isoformat()
        for ses in (["evening", "midday"] if two else ["midday"]):
            rows.append({"date": dt, "session": ses})
    return rows


def plant(rows, sessions, A, s, rng):
    F = [i for i, r in enumerate(rows) if sessions is None or r["session"] in sessions]
    out = kernel_outputs(SEED, len(F) - A + 1, s)
    pos = {}
    for k, i in enumerate(F):
        if k >= A:
            pos[i] = k - A
    for i, r in enumerate(rows):
        r["full"] = out[pos[i]] if i in pos else rng.randrange(1 << 32)
        r["draw"] = r["full"] % 1000
    return F, pos, out[len(F) - A] % 1000


def stub_step6():
    sc = SS.SurvivorScorer(prng_type="java_lcg", mod=1000)
    st = types.SimpleNamespace(
        config=types.SimpleNamespace(require_feature_schema=False, schema_check="off",
                                     survivor_source="scored", default_skip=0),
        feature_names=["score"], model=None, model_meta={}, scorer=sc,
        logger=logging.getLogger("s896a"), _normalize_features=False)
    st._get_survivor_skip = types.MethodType(PG.PredictionGenerator._get_survivor_skip, st)
    st._empty_pool_result = lambda: {}
    return st


def part1():
    print("#" * 90)
    print("PART 1. Values of the real functions on draws planted in the kernel's frame")
    print("columns: kernel fwd (rate, best skip) | legacy PWC road g=A (rate) | Step 3 train exact | "
          "holdout_hits | holdout r1000 | Step 6 vote = kernel next?")
    rng = random.Random(896)
    for s_, g_ in ((0, 0), (5, 0), (2, 7)):
        assert kernel_outputs(SEED, 30, s_, g_) == KAR.generate_constant_stream(SEED, 30, skip=s_, offset=g_)
    print("  own stepped generator equals the processor form of the kernel for (s,g) = (0,0), (5,0), (2,7)")
    cases = [("one session", False, None, 0, 5), ("one session", False, None, 6, 5),
             ("one session", False, None, 6, 0), ("two sess, trial both", True, None, 6, 2),
             ("two sess, trial evening", True, ["evening"], 6, 2),
             ("two sess, trial both", True, None, 0, 0)]
    for name, two, ses, A, s in cases:
        rows = rows_in_file_order(60, two)
        F, pos, nxt = plant(rows, ses, A, s, rng)
        win = [rows[i]["full"] for i in F[A:A + W]]
        fwd = KAR.constant_sieve(win, SEED, 1, reverse=False, skip_min=0, skip_max=8, offset=0, threshold=0.0)[SEED]
        rev = KAR.constant_sieve(win, SEED, 1, reverse=True, skip_min=0, skip_max=8, offset=0, threshold=0.0)[SEED]
        leg = KAR.constant_sieve(win, SEED, 1, reverse=False, skip_min=0, skip_max=8, offset=A, threshold=0.0)[SEED]
        draws = [r["draw"] for r in rows]
        split, train, hold = split_history(draws)
        right_train = sum(1 for i in range(split) if i in pos)
        right_hold = sum(1 for i in range(split, len(rows)) if i in pos)
        res = {}
        for label, meta_skip in (("skip_min=0", 0), (f"skip_min=skip_max={s}", s)):
            meta = {SEED: {"skip_min": meta_skip, "skip_max": meta_skip if label != "skip_min=0" else 8,
                           "offset": A, "window_size": W}}
            r = FSW.score_survivors([SEED], train, prng_type="java_lcg", mod=1000, scorer_class=SS.SurvivorScorer,
                                    survivor_metadata=meta, holdout_history=hold)[0]
            res[label] = r
        st = stub_step6()
        v = PG.PredictionGenerator._build_prediction_pool(
            st, [{"seed": SEED, "features": {"score": 1.0, "skip_min": float(s)}}], draws, pool_size=1)
        print(f"- {name}, A={A}, s={s}, rows {len(rows)}, split {split}: kernel fwd {fwd[0]:.2f}/{fwd[1]}, "
              f"rev {rev[0]:.2f}/{rev[1]}, legacy g=A {leg[0]:.2f}/{leg[1]}")
        for label, r in res.items():
            print(f"    Step 3 with {label}: exact_matches {r['features']['exact_matches']:.0f} of {split} "
                  f"(kernel-frame rows there {right_train}); holdout_hits {r['holdout_hits']:.3f}; "
                  f"holdout r1000 {r['holdout_features'].get('residue_1000_match_rate', 0):.3f} "
                  f"(kernel-frame share of holdout {right_hold/len(hold):.3f})")
        print(f"    Step 6 vote {v['predictions'][0]} ; kernel's next output for the trial's next draw {nxt} ; "
              f"equal {v['predictions'][0] == nxt}")
        # my own corrected computation on the trial's rows (positions k-A on F), for comparison
        tr = [i for i in F if i < split and i in pos]
        mine = kernel_outputs(SEED, len(F), s)
        ok = sum(1 for i in tr if mine[pos[i]] % 1000 == rows[i]["draw"])
        print(f"    positions k-A on the trial's own rows (stepped outputs): {ok} of {len(tr)} train rows agree")


def part1_pairing():
    print("#" * 90)
    print("PART 1.2. Which inputs pair output i with draw i (draws exchanged inside the list)")
    rng = np.random.default_rng(1)
    sc = SS.SurvivorScorer(prng_type="java_lcg", mod=1000)
    X = 0x2468ACE1
    own = [int(v) for v in sc._generate_sequence(X, 300)]
    # half the draws are the survivor's own outputs, so match inputs are not all zero
    H = [own[i] if i % 2 == 0 else int(rng.integers(0, 1000)) for i in range(300)]
    base = sc.extract_ml_features_batch([X], H)[0]
    changed = set()
    for rep in range(5):
        P = list(H)
        rng.shuffle(P)
        f = sc.extract_ml_features_batch([X], P)[0]
        changed |= {k for k in base if abs(base[k] - f[k]) > 1e-9}
    # one swap of two draws only
    P = list(H); P[3], P[200] = P[200], P[3]
    f1 = sc.extract_ml_features_batch([X], P)[0]
    one_swap = {k for k in base if abs(base[k] - f1[k]) > 1e-9}
    print(f"  inputs whose value changes when the draws are re-ordered (5 shuffles): {len(changed)}")
    print("   ", sorted(changed))
    print(f"  of these, changed by a single exchange of two draws: {len(one_swap)}: {sorted(one_swap)}")
    for k in ("residual_mean", "actual_mean", "actual_std", "pred_mean"):
        print(f"  {k}: {base[k]:.6f} -> shuffled {f[k]:.6f}  (changes: {k in changed})")
    # which inputs depend on WHICH outputs: single path with skip 0 vs 3 (draws fixed)
    a0 = sc.extract_ml_features(X, H, skip=0)
    a3 = sc.extract_ml_features(X, H, skip=3)
    outdep = {k for k in a0 if abs(a0[k] - a3[k]) > 1e-9}
    print(f"  inputs whose value changes when other outputs are made (single path, skip 0 vs 3): {len(outdep)}")
    seq = sc._generate_sequence(X, 300)
    b0 = sc.compute_battery_features(seq)
    sq = seq.copy(); np.random.default_rng(2).shuffle(sq)
    b1 = sc.compute_battery_features(sq)
    print(f"  battery inputs that change when the same outputs are re-ordered: "
          f"{sum(1 for k in b0 if abs(b0[k]-b1[k])>1e-9)} of {len(b0)}")
    # globals
    G = [int(x) for x in rng.integers(0, 1000, 2500)]
    g0 = GlobalStateTracker(G, {"mod": 1000}).get_global_state()
    P = list(G); rng.shuffle(P)
    g1 = GlobalStateTracker(P, {"mod": 1000}).get_global_state()
    gch = sorted(k for k in g0 if abs(g0[k] - g1[k]) > 1e-12)
    print(f"  global inputs that change with the order of the rows (2500 made-up draws): {len(gch)} of {len(g0)}: {gch}")
    print(f"  unchanged: {sorted(k for k in g0 if k not in gch)}")


# --------------------------------------------------------------------------- PART 3 (s894a)
def part3():
    print("#" * 90)
    print("PART 3. s894a cases 1 and 5 with my own made-up draws, through the real harness and grader")
    import pool_contract as PC
    DIAG = TREE / "scripts" / "diagnostics"
    K = 10
    rows_surv = [{"seed": 5000 + 11 * i, "features": {"a": 1.0}, "metadata": {"skip": 0},
                  "forward_match_rate": 1.0, "reverse_match_rate": 1.0} for i in range(30)]
    conf = {"prediction": {"pool_size": K, "k": K, "prng": {"prng_type": "java_lcg", "mod": 1000, "skip": 0},
                           "output": {"save_predictions": False, "log_level": "ERROR"}}}
    (WORK / "surv.json").write_text(json.dumps(rows_surv))
    (WORK / "conf.json").write_text(json.dumps(conf))
    rng = random.Random(4242)
    days = 50
    rows = []
    for i in range(days):
        dt = (date(2032, 5, 1) + timedelta(days=i)).isoformat()
        rows += [{"date": dt, "session": "evening", "draw": rng.randrange(1000)},
                 {"date": dt, "session": "midday", "draw": rng.randrange(1000)}]
    in_time = sorted([PC.draw_key(r) for r in rows], key=PC.time_order_key)

    def run(cmd, log):
        with open(log, "w") as f:
            rc = subprocess.run([sys.executable, "-B"] + [str(c) for c in cmd], cwd=WORK,
                                stdout=f, stderr=subprocess.STDOUT).returncode
        if rc:
            raise SystemExit(f"{log}: exit {rc}: {Path(log).read_text()[-600:]}")

    for name, b, end in (("case1 evening first, edges between dates", 30, 90),
                         ("case5 evening first, edges inside a date", 31, 89)):
        d = WORK / name.split()[0]; d.mkdir()
        (d / "data.json").write_text(json.dumps(rows))
        (d / "hist.json").write_text(json.dumps([r["draw"] for r in rows[:b]]))
        run([DIAG / "e2e_vote_harness.py", "--survivors", WORK / "surv.json", "--dataset", d / "data.json",
             "--seal-from", b, "--history", d / "hist.json", "--data-cutoff-index", b, "--block-start", b,
             "--block-end", end, "--config", WORK / "conf.json", "--k", K, "--pool-size", K, "--ranking",
             "seed_asc", "--arm-id", "A", "--out-dir", d / "vote", "--log-level", "ERROR"], d / "vote.log")
        pools = [json.loads(x) for x in (d / "vote" / "pools.jsonl").read_text().splitlines()]
        (d / "arms.json").write_text(json.dumps({"schema": "tfm.e2e.arms.v1", "arms": [
            {"arm_id": "A", "config_id": pools[0]["config_id"], "upstream_unseen_from_index": b}]}))
        (d / "abst.json").write_text(json.dumps({"schema": "tfm.e2e.abstention.v1", "allow_abstention": False,
                                                 "allowed_reasons": None, "empty_pool": "error"}))
        (d / "gb.json").write_text(json.dumps({
            "schema": "tfm.e2e.grade_block.v1", "name": name.split()[0], "start_index": b, "end_index": end,
            "sessions": ["midday", "evening"], "frequency_control_block": {"start_index": 0, "end_index": b},
            "mode": "development"}))
        run([DIAG / "e2e_grader.py", "--pools", d / "vote" / "pools.jsonl", "--dataset", d / "data.json",
             "--dataset-sha256", hashlib.sha256((d / "data.json").read_bytes()).hexdigest(), "--grade-block",
             d / "gb.json", "--arms", d / "arms.json", "--abstention", d / "abst.json", "--out-dir", d / "grade",
             "--out-of-block-records", "exclude_and_count", "--control-reps", 20, "--workers", 1,
             "--no-provenance", "--mode", "development"], d / "grade.log")
        per = {r["combined_index"]: r for r in map(json.loads, (d / "grade" / "per_draw.jsonl").read_text().splitlines())}
        named_ne_time = counted_ne_named = same_date_other = 0
        before_seal_in_time = []
        for p in pools:
            t = p["target"]["combined_index"]
            named = (p["target"]["date"], p["target"]["session"])
            g = per[t]
            counted = (g["date"], g["session"])
            counted_ne_named += counted != named
            want = in_time[t]                     # the draw that has exactly t draws before it in time
            named_ne_time += named != want
            same_date_other += named != want and named[0] == want[0]
            if in_time.index(counted) < b:
                before_seal_in_time.append(f"{counted[0][5:]} {counted[1]}")
        seen = {PC.draw_key(r) for r in rows[:b]}
        hist_not_first = [f"{k[0][5:]} {k[1]}" for k in in_time[:b] if k not in seen]
        print(f"- {name}: block [{b},{end}), {len(pools)} votes")
        print(f"    grader counts a vote against another draw than the harness named it for: {counted_ne_named}")
        print(f"    harness name differs from the draw with exactly t draws before it in time: {named_ne_time} "
              f"(other session of the same date: {same_date_other})")
        print(f"    graded draws that lie before the seal in time: {before_seal_in_time or 'none'}; "
              f"draws among the first b in time missing from the history: {hist_not_first or 'none'}")


if __name__ == "__main__":
    which = sys.argv[3] if len(sys.argv) > 3 else "all"
    if which in ("all", "1"):
        part1()
    if which in ("all", "1", "2"):
        part1_pairing()
    if which in ("all", "3"):
        part3()
