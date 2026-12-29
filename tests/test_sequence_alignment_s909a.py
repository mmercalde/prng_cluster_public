"""Correction 2 (sequence_alignment, practice only): does the same survivor meet the same draw with the same output
everywhere?  Every expected output here comes from REF below: a plain loop over java_lcg, one output after the
other, written from the rule in words, not from utils/sequence_alignment.py.

The rule in words: the sieve lays a survivor on the draws of its session from the first draw of its window.
Inside the window the kernel's walk is made again (constant: skip + 1 outputs per draw over skips 0..16, the first
skip with the most matches wins; variable: the hybrid kernel's walk).  Behind the window the survivor goes on from
its LAST HIT (draw h of the window, output p): draw i of the session, counted from the window's first draw, gets
output p + (i - h) * (gap + 1); gap = the found skip (constant) or the most frequent gap among the hits, on a tie
the one that hit latest (variable).

Stand-ins: only the fits of Step 5 (a model that returns fixed scores), the pointer resolution (the made-up
version file is named directly).
"""
import copy
import inspect
import json
import logging
import random
import sys
import textwrap
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ------------------------------------------------------------------ REF: written from the rule in words
A, C, M = 0x5DEECE66D, 11, (1 << 48) - 1
STRATEGIES = [(3, 5), (10, 20), (5, 5), (7, 10), (20, 50)]      # hybrid_strategy.py STRATEGY_PRESETS, checked below


def ref_stream(seed, n):
    """out[p] = the p-th output after the seed (p from 1), mod 1000."""
    out, x = [None], seed & M
    for _ in range(n):
        x = (A * x + C) & M
        out.append(((x >> 16) & 0xFFFFFFFF) % 1000)
    return out


def ref_constant(st, draws):
    best = None
    for skip in range(0, 17):
        hits = [i for i in range(len(draws)) if st[(i + 1) * (skip + 1)] == draws[i]]
        if best is None or len(hits) > len(best[0]):
            best = (hits, skip)
    hits, skip = best
    return {"hits": len(hits), "last": hits[-1] if hits else None,
            "output": (hits[-1] + 1) * (skip + 1) if hits else None, "gap": skip}


def ref_forward(st, draws):
    best = []
    for misses, tol in STRATEGIES:
        p, expect, run, hits = 0, 5, 0, []
        for i, d in enumerate(draws):
            low, high = max(expect - tol, 0), expect + tol
            for g in range(low, high + 1):
                if st[p + g + 1] == d:
                    p, expect, run = p + g + 1, g, 0
                    hits.append((i, p, g))
                    break
            else:
                p, run = p + high, run + 1
                if run >= misses:
                    break
        if len(hits) > len(best):
            best = hits
    if not best:
        return {"hits": 0, "last": None, "output": None, "gap": None}
    counts = {}
    for _, _, g in best:
        counts[g] = counts.get(g, 0) + 1
    top = max(counts.values())
    gap = next(g for _, _, g in reversed(best) if counts[g] == top)
    return {"hits": len(best), "last": best[-1][0], "output": best[-1][1], "gap": gap}


def ref_reverse(st, draws, threshold):
    for misses, tol in STRATEGIES:
        p, run, m, failed = 0, 0, 0, False
        for d in draws[::-1]:
            for g in range(0, tol + 1):
                if st[p + g + 1] == d:
                    p, m, run = p + g + 1, m + 1, 0
                    break
            else:
                run += 1
                if run > misses:
                    failed = True
                    break
        if not failed and np.float32(m) / np.float32(len(draws)) >= np.float32(threshold):
            return m
    return 0


def ref_own(st, walk, first, row):
    """The survivor's own output for file row `row` behind its window, by the rule in words."""
    return st[walk["output"] + (row - (first + walk["last"])) * (walk["gap"] + 1)]


# ------------------------------------------------------------------ the made-up practice: one session
SPLIT, HOLD, ROWS = 100, 50, 260          # HOLD: 50 target draws, the scorer's least for every part
SPLIT2 = 104                                  # the retrain: four more draws revealed, the split moved
TRIALS = {1: (5, 12, "constant"), 2: (20, 12, "constant"), 3: (34, 12, "variable"), 4: (20, 12, "variable")}
THRESHOLD = 0.0


def _plant(draws, st, rows_outputs):
    for row, p in rows_outputs:
        draws[row] = st[p]


def make_world():
    rnd = random.Random(909)
    draws = [rnd.randrange(1000) for _ in range(ROWS)]
    spec = [  # (seed, trial, planted (window index, output number))
        (123456789, 1, [(i, (i + 1) * 4) for i in range(6)]),                # constant skip 3, ends on 6 misses
        (987654321, 1, [(i, (i + 1) * 8) for i in range(6, 12)]),            # constant skip 7, the middle one
        (192837465, 2, [(i, (i + 1) * 1) for i in range(12)]),               # constant skip 0, every draw
        (555000111, 3, []),                                                  # variable, planted below
        (0, 4, []),                                                          # variable, found by chance below
    ]
    streams = {}
    for seed, trial, plant in spec[:3]:
        st = streams[seed] = ref_stream(seed, 4000)
        _plant(draws, st, [(TRIALS[trial][0] + i, p) for i, p in plant])
    st = streams[555000111] = ref_stream(555000111, 4000)
    place = 0
    for i, g in enumerate([5, 7, 4, 6, 6, 9, 6]):                            # then five misses at the end
        place += g + 1
        draws[TRIALS[3][0] + i] = st[place]
    first4 = TRIALS[4][0]
    window4 = draws[first4:first4 + 12]
    seed = 31337
    while True:                                                              # a chance survivor of window 4
        st = ref_stream(seed, 4000)
        if ref_forward(st, window4)["hits"] >= 2:
            break
        seed += 1
    streams[seed] = st
    spec[4] = (seed, 4, [])
    from utils.prng_encoding import encode_prng_type, encode_skip_mode
    rows, refs = [], {}
    for seed, trial, _ in spec:
        first, size, mode = TRIALS[trial]
        window = draws[first:first + size]
        st = streams[seed]
        if mode == "constant":
            walk, back = ref_constant(st, window), ref_constant(st, window[::-1])["hits"]
        else:
            walk, back = ref_forward(st, window), ref_reverse(st, window, THRESHOLD)
        refs[seed] = (walk, first, size, st)
        rows.append({"seed": seed, "trial_number": trial, "window_size": size, "offset": first,
                     "skip_min": 0, "skip_max": 16, "skip_mode": encode_skip_mode(mode),
                     "prng_type": encode_prng_type("java_lcg" if mode == "constant" else "java_lcg_hybrid"),
                     "forward_matches": walk["hits"] / size, "reverse_matches": back / size})
    for row in (SPLIT, SPLIT + 1):                       # two holdout draws that some survivor's rule names
        seed = rows[row - SPLIT + 2]["seed"]
        draws[row] = expected(refs, seed, row)
    return draws, rows, refs


def expected(refs, seed, row):
    walk, first, size, st = refs[seed]
    return ref_own(st, walk, first, row)


def make_workspace(tmp, draws, aligned=True, sessions=("midday",)):
    from agents.watcher_loop import MARKER_NAME, PRACTICE_SCHEMA, SCHEMA_WORKSPACE
    ws = tmp / "ws"
    stream = ws / "data" / "practice" / "s909"
    stream.mkdir(parents=True)
    rows = [{"date": f"2021-{1 + i // 28:02d}-{1 + i % 28:02d}", "session": sessions[i % len(sessions)],
             "draw": d} for i, d in enumerate(draws)]
    (stream / "version.json").write_text(json.dumps(rows))
    practice = {"schema": PRACTICE_SCHEMA}
    if aligned:
        practice["sequence_alignment"] = "practice"
    (ws / MARKER_NAME).write_text(json.dumps({
        "schema": SCHEMA_WORKSPACE, "mode": "replay", "workspace": str(ws), "execution_set_nodes": "localhost",
        "practice": practice, "stream": {"stream_id": "s909", "watch_pointer": str(stream / "daily3_current.json"),
                                         "ledger_dir": str(stream)}}))
    trials = [{"row_trial_number": t, "window_size": s, "offset": f, "sessions": ["midday"],
               "reverse_threshold": THRESHOLD} for t, (f, s, _) in TRIALS.items()]
    (ws / "optimal_window_config.json").write_text(json.dumps({"published_trials": trials}))
    return ws, stream / "version.json"


def open_world(tmp_path, monkeypatch):
    import miner.dataset_authority as DA
    draws, rows, refs = make_world()
    ws, version = make_workspace(tmp_path, draws)
    monkeypatch.setattr(DA, "resolve_pointer", lambda path, **kw: types.SimpleNamespace(path=str(version)))
    return types.SimpleNamespace(draws=draws, rows=rows, refs=refs, ws=ws, tmp=tmp_path)


@pytest.fixture
def world(tmp_path, monkeypatch):
    return open_world(tmp_path, monkeypatch)


# ------------------------------------------------------------------ the stations, through the real functions
def attach(w, split=SPLIT):
    from utils.sequence_alignment import attach as real_attach
    rows = copy.deepcopy(w.rows)
    real_attach(rows, w.draws[:split], w.draws[split:split + HOLD], str(w.ws), "java_lcg", 1000, 100)
    return rows


class Caught:
    def __init__(self):
        self.inputs, self.histories, self.targets = {}, {}, {}


def step3(w, rows, split=SPLIT):
    """full_scoring_worker.score_survivors with a scorer that notes what it is handed and then works as always."""
    import full_scoring_worker as FSW
    from survivor_scorer import SurvivorScorer
    caught = Caught()

    class Spy(SurvivorScorer):
        def extract_ml_features_batch(self, seeds, lottery_history, own_outputs=None, **kw):
            for seed, laid in zip(seeds, np.asarray(own_outputs)):
                caught.inputs[int(seed)] = laid.tolist()
                caught.histories[int(seed)] = list(lottery_history)
            return super().extract_ml_features_batch(seeds, lottery_history, own_outputs=own_outputs, **kw)

        def extract_ml_features(self, seed, lottery_history, own_outputs=None, **kw):
            caught.targets[int(seed)] = np.asarray(own_outputs).tolist()
            return super().extract_ml_features(seed, lottery_history, own_outputs=own_outputs, **kw)

    out = FSW.score_survivors([r["seed"] for r in rows], w.draws[:split], survivor_metadata={r["seed"]: r for r in rows},
                              holdout_history=w.draws[split:split + HOLD], scorer_class=Spy)
    return out, caught


class StandInModel:
    """The only stand-in for Step 5's fit: fixed scores, so the ranking is known."""
    def __init__(self, scores):
        self.scores = scores

    def predict(self, X):
        assert len(X) == len(self.scores)
        return np.asarray(self.scores, dtype=np.float64)


def step6(scored, history_len, w, junk=True, pool_size=4):
    """PredictionGenerator._build_prediction_pool, the real vote loop; a bare entry in the middle of the input is
    skipped by it, and the middle survivor is ranked last so that it is left out of the pool."""
    gen = make_gen()
    gen.model = StandInModel([5.0, 0.0, 4.0, 3.0, 2.0][:len(scored)])
    rows = list(scored)
    if junk:
        rows.insert(1, "not a survivor")
    gen._build_prediction_pool(rows, w.draws[:history_len], pool_size=pool_size)
    return gen._last_pool


def make_gen():
    import prediction_generator as PG
    gen = PG.PredictionGenerator.__new__(PG.PredictionGenerator)
    gen.config = types.SimpleNamespace(require_feature_schema=False, schema_check="off", default_skip=0,
                                       survivor_source="scored")
    gen.feature_names, gen.model_meta, gen.logger = ["score"], {"model_type": "stand_in"}, logging.getLogger("s909")
    from survivor_scorer import SurvivorScorer
    gen.scorer = SurvivorScorer(prng_type="java_lcg", mod=1000)
    return gen


def check_vote(w, pool, row):
    return [(s, row, v, expected(w.refs, s, row)) for s, v in zip(pool["seeds"], pool["predictions"])
            if v != expected(w.refs, s, row)]


def chain(w, monkeypatch):
    """Every station; returns the list of (station, survivor, draw, program's output, the rule's output) that differ."""
    bad = []
    rows = attach(w)
    for r in rows:
        walk, first, size, st = w.refs[r["seed"]]
        got = r["sequence_alignment"]
        if (got["walk"]["last_hit"], got["walk"]["output"], got["continuation"]["gap"]) != \
                (walk["last"], walk["output"], walk["gap"]):
            bad.append(("walk", r["seed"], got, walk))
    scored, caught = step3(w, rows)
    for seed, laid in caught.inputs.items():                         # station: Step 3's input matrix
        first_row = SPLIT - len(laid)
        bad += [("input", seed, first_row + j, v, expected(w.refs, seed, first_row + j))
                for j, v in enumerate(laid) if v != expected(w.refs, seed, first_row + j)]
    for seed, laid in caught.targets.items():                        # station: the training target
        bad += [("target", seed, SPLIT + j, v, expected(w.refs, seed, SPLIT + j))
                for j, v in enumerate(laid) if v != expected(w.refs, seed, SPLIT + j)]
    for r in scored:
        want = np.mean([expected(w.refs, r["seed"], SPLIT + j) == w.draws[SPLIT + j] for j in range(HOLD)])
        if abs(r["holdout_hits"] - want) > 1e-12:
            bad.append(("holdout_hits", r["seed"], r["holdout_hits"], want))
    nxt = SPLIT + HOLD
    pool = step6(scored, nxt, w)                                     # station: Step 6's vote, and the seal
    bad += [("vote",) + x for x in check_vote(w, pool, nxt)]
    if set(pool["seeds"]) & {w.rows[1]["seed"]} or len(pool["seeds"]) != 4:
        bad.append(("pool", pool["seeds"]))
    gaps = {r["seed"]: w.refs[r["seed"]][0]["gap"] for r in w.rows}
    bad += [("seal_skip", s, k, gaps[s]) for s, k in zip(pool["seeds"], pool["skips"]) if k != gaps[s]]
    # station: the matrix of the loop's attribution, in LL-8's own test (LL8.loop_votes_from_each_survivors_place)
    rows2 = attach(w, SPLIT2)                                        # the retrain, split moved by four draws
    scored2, caught2 = step3(w, rows2, SPLIT2)
    for seed, laid in caught2.inputs.items():
        first_row = SPLIT2 - len(laid)
        bad += [("retrain input", seed, first_row + j, v, expected(w.refs, seed, first_row + j))
                for j, v in enumerate(laid) if v != expected(w.refs, seed, first_row + j)]
        old = caught.inputs[seed]                                    # the same draw, the same output
        bad += [("retrain moved", seed, j) for j in range(len(old)) if old[j] != laid[j]]
    for seed, laid in caught2.targets.items():
        bad += [("retrain target", seed, SPLIT2 + j) for j, v in enumerate(laid)
                if v != expected(w.refs, seed, SPLIT2 + j)]
    from scripts.diagnostics.e2e_vote_harness import full_vote_matrix   # station: the retrain's check
    vis = list(range(SPLIT2, SPLIT2 + HOLD))
    Vh = full_vote_matrix(make_gen(), scored2, 0, vis, 1)
    bad += [("check", r["seed"], t, int(Vh[i, j]), expected(w.refs, r["seed"], t))
            for i, r in enumerate(scored2) for j, t in enumerate(vis) if Vh[i, j] != expected(w.refs, r["seed"], t)]
    pool2 = step6(scored2, SPLIT2 + HOLD, w)                         # station: the next prediction
    bad += [("next vote",) + x for x in check_vote(w, pool2, SPLIT2 + HOLD)]
    return bad, caught, caught2


def test_strategies_are_the_kernels():
    from hybrid_strategy import get_all_strategies
    assert [(s.max_consecutive_misses, s.skip_tolerance) for s in get_all_strategies()] == STRATEGIES


def test_chain_same_draw_same_output_everywhere(world, monkeypatch):
    bad, caught, caught2 = chain(world, monkeypatch)
    assert bad == []
    assert len(caught.inputs) == len(caught.targets) == 5 == len(caught2.inputs)
    ends = {r["seed"]: world.refs[r["seed"]][0]["last"] for r in world.rows}
    assert ends[world.rows[0]["seed"]] == 5 and ends[world.rows[3]["seed"]] <= 6     # two end on misses


def cycle(w, revealed, leak=False, exclude=None):
    """One cycle on the first `revealed` draws, split by the existing rule (utils/dataset_histories.split_history,
    Step 1's own): the rows its inputs were made from, and the rows of its training target."""
    from utils.dataset_histories import split_history
    from utils.sequence_alignment import attach as real_attach
    import full_scoring_worker as FSW
    split, train, hold = split_history(w.draws[:revealed])
    if exclude is not None:                                  # planted: a graded draw kept out for good
        hold = hold[:exclude - split]
    rows = copy.deepcopy(w.rows)
    real_attach(rows, train, hold, str(w.ws), "java_lcg", 1000, 100)
    caught = Caught()
    from survivor_scorer import SurvivorScorer

    class Spy(SurvivorScorer):
        def extract_ml_features_batch(self, seeds, lottery_history, own_outputs=None, **kw):
            for seed in seeds:
                caught.histories[int(seed)] = list(lottery_history)
            return super().extract_ml_features_batch(seeds, lottery_history, own_outputs=own_outputs, **kw)

        def extract_ml_features(self, seed, lottery_history, own_outputs=None, **kw):
            caught.targets[int(seed)] = list(lottery_history)
            return super().extract_ml_features(seed, lottery_history, own_outputs=own_outputs, **kw)

    train_given = train + hold[:1] if leak else train        # planted: one withheld draw reaches the inputs
    FSW.score_survivors([r["seed"] for r in rows], train_given, survivor_metadata={r["seed"]: r for r in rows},
                        holdout_history=hold, scorer_class=Spy)
    inputs, target = set(), set()
    for seed, hist in caught.histories.items():
        first_row = len(train_given) - len(hist)
        assert hist == w.draws[first_row:len(train_given)]
        inputs |= set(range(first_row, len(train_given)))
    for seed, hist in caught.targets.items():
        assert hist == w.draws[split:split + len(hist)]
        target |= set(range(split, split + len(hist)))
    return split, inputs, target


def protected(split, revealed, inputs, target):
    """No draw withheld from the model (its holdout and target draws, the draw it is judged on, every draw not
    yet revealed) is among the draws its inputs were made from; its target is its holdout, nothing later."""
    return not inputs & set(range(split, ROWS)) and target <= set(range(split, revealed))


CYCLE1 = 255                    # draws revealed in cycle 1; it is judged on draw 255 (51 held back)
CYCLE2 = 256                    # draw 255 revealed and graded


def test_protected_and_not_lost(world):
    s1, in1, t1 = cycle(world, CYCLE1)
    s2, in2, t2 = cycle(world, CYCLE2)
    assert protected(s1, CYCLE1, in1, t1) and protected(s2, CYCLE2, in2, t2)
    assert CYCLE1 not in in1 | t1                                    # cycle 1 never sees the draw it is judged on
    assert CYCLE1 in in2 | t2                                        # not lost: cycle 2 trains with it


def test_planted_leak_and_exclusion_are_caught(world):
    with pytest.raises(ValueError, match="the training draws end at"):  # the worker itself refuses the leak
        cycle(world, CYCLE1, leak=True)
    s1, in1, t1 = cycle(world, CYCLE1)
    assert not protected(s1, CYCLE1, in1 | {s1}, t1)                 # and the measure of this test sees one
    s2, in2, t2 = cycle(world, CYCLE2, exclude=CYCLE1)
    assert CYCLE1 not in in2 | t2                                    # the permanent exclusion is seen


# ------------------------------------------------------------------ the walk made again, against REF
def test_walk_equal_to_plain_kernel_walk():
    import utils.sequence_alignment as SA
    rnd = random.Random(7)
    equal = total = 0
    for case in range(60):
        size = rnd.choice([8, 12, 30])
        seed = rnd.randrange(1 << 32)
        st = ref_stream(seed, 3000)
        draws = [rnd.randrange(1000) for _ in range(size)]
        if case % 3:                                         # planted: a gap that changes, with misses
            p, g = 0, rnd.randrange(11)
            for i in range(size):
                g = max(0, g + rnd.choice([0, 0, 1, -1]) * (case % 3 == 2))
                p += g + 1
                if rnd.random() > 0.2:
                    draws[i] = st[p]
        d = np.array(draws)
        seeds = np.array([seed], np.uint64)
        cf, cr = SA._constant(seeds, d)[:, 0].tolist(), SA._constant(seeds, d[::-1])[0, 0]
        rc = ref_constant(st, draws)
        pairs = [(cf[0], rc["hits"]), (cr, ref_constant(st, draws[::-1])["hits"]), (cf[3], rc["gap"])]
        if rc["hits"]:
            pairs += [(cf[1], rc["last"]), (cf[2], rc["output"])]
        best, back = SA._variable(seeds, d, STRATEGIES, 0.25)
        vf, rv = best[:, 0].tolist(), int(back[0])
        rf = ref_forward(st, draws)
        pairs += [(vf[0], rf["hits"]), (rv, ref_reverse(st, draws, 0.25))]
        if rf["hits"]:
            pairs += [(vf[1], rf["last"]), (vf[2], rf["output"]), (vf[3], rf["gap"])]
        total += len(pairs)
        equal += sum(a == b for a, b in pairs)
    print(f"walk equal {equal} of {total}")
    assert equal == total


# ------------------------------------------------------------------ misses at the window's end
def trailing(m, n=400):
    """Per cent right at the first draw behind the window: by the rule, and with the fault that the missed draws are
    not counted. One walk of each survivor serves both."""
    import utils.sequence_alignment as SA
    rnd = random.Random(100 + m)
    size, seeds, gaps, streams, laid = 12, [], [], [], []
    for _ in range(n):
        seed, g = rnd.randrange(1 << 32), rnd.randrange(11)
        st = ref_stream(seed, (size + 2) * 12)
        laid.append([st[(i + 1) * (g + 1)] if i < size - m else rnd.randrange(1000) for i in range(size)])
        seeds.append(seed), gaps.append(g), streams.append(st)
    # every survivor against its own draws, all in one call: draw i is a column with one number for each survivor
    best, _ = SA._variable(np.array(seeds, np.uint64), np.array(laid).T[:, :, None], STRATEGIES, 0.25)
    right = [0, 0]
    for seed, g, st, (hits, last, output, gap) in zip(seeds, gaps, streams, best.T.tolist()):
        for at, hit in enumerate((last, size - 1)):
            rec = {"walk": {"window_first_row": 0, "last_hit": hit, "output": output}, "continuation": {"gap": gap}}
            right[at] += int(SA.outputs([seed], [rec], size, 1)[0, 0]) == st[(size + 1) * (g + 1)]
    return [100.0 * r / n for r in right]


@pytest.mark.parametrize("m,low,high", [(0, 97, 100), (1, 87, 99), (2, 77, 93), (3, 68, 86), (4, 60, 80)])
def test_trailing_misses(m, low, high):
    got, uncounted = trailing(m)
    print(f"trailing misses {m}: {got:.1f} %")
    assert low <= got <= high
    if m:
        assert uncounted < 5.0


# ------------------------------------------------------------------ refusals, nothing written
def _refused(w, rows, split=SPLIT, holdout=None):
    from utils.sequence_alignment import attach as real_attach
    before = copy.deepcopy(rows)
    with pytest.raises(ValueError) as e:
        real_attach(rows, w.draws[:split], holdout if holdout is not None else w.draws[split:split + HOLD],
                    str(w.ws), "java_lcg", 1000, 100)
    assert rows == before               # true after every refusal: each row is as it was, none has a place
    return str(e.value)


def test_refusals_by_name(world):
    rows = copy.deepcopy(world.rows)
    rows[2]["forward_matches"] += 1 / 12
    assert "the sieve counted" in _refused(world, rows)
    assert "reaches into the holdout" in _refused(world, copy.deepcopy(world.rows[3:4]), split=40)
    assert "draws between the window and the holdout" in _refused(world, copy.deepcopy(world.rows), split=80)
    rows = copy.deepcopy(world.rows)
    rows.append(dict(rows[0], trial_number=2, offset=20))
    assert "more than once" in _refused(world, rows)
    from utils.prng_encoding import encode_prng_type
    rows = copy.deepcopy(world.rows)
    rows[0]["prng_type"] = encode_prng_type("xorshift32")
    assert "java_lcg with mod 1000 only" in _refused(world, rows)
    trials = json.loads((world.ws / "optimal_window_config.json").read_text())
    trials["published_trials"][0]["sessions"] = ["evening", "midday"]
    (world.ws / "optimal_window_config.json").write_text(json.dumps(trials))
    assert "searched the sessions" in _refused(world, copy.deepcopy(world.rows))


def test_a_refusal_in_a_later_group_leaves_the_earlier_ones_as_they_were(world):
    rows = copy.deepcopy(world.rows)
    rows[-1]["forward_matches"] += 1 / 12                   # the last group is refused, three before it were made
    assert "the sieve counted" in _refused(world, rows)


def test_two_session_stream_refused(tmp_path, monkeypatch):
    import miner.dataset_authority as DA
    from utils.sequence_alignment import attach as real_attach
    draws, rows, _ = make_world()
    ws, version = make_workspace(tmp_path, draws, sessions=("midday", "evening"))
    monkeypatch.setattr(DA, "resolve_pointer", lambda path, **kw: types.SimpleNamespace(path=str(version)))
    with pytest.raises(ValueError, match="one session"):
        real_attach(rows, draws[:SPLIT], draws[SPLIT:SPLIT + HOLD], str(ws), "java_lcg", 1000, 100)
    assert all("sequence_alignment" not in r for r in rows)


def test_real_or_unset_workspace_is_off_or_refused(tmp_path, monkeypatch):
    from agents.watcher_loop import aligned_workspace
    import generate_step3_scoring_jobs as G
    draws, _, _ = make_world()
    ws, _ = make_workspace(tmp_path, draws)
    marker = json.loads((ws / "loop_workspace.json").read_text())
    marker["mode"] = "real"
    (ws / "loop_workspace.json").write_text(json.dumps(marker))
    assert aligned_workspace(ws) is None
    monkeypatch.chdir(ws)
    with pytest.raises(SystemExit, match="off for real draws"):
        G._sequence_alignment()
    marker["mode"] = "replay"
    del marker["practice"]["sequence_alignment"]
    (ws / "loop_workspace.json").write_text(json.dumps(marker))
    assert G._sequence_alignment() == "off"
    (ws / "loop_workspace.json").unlink()
    assert G._sequence_alignment() == "off"


def test_rows_without_place_and_bare_seeds(world):
    """Rows without their place in an aligned practice: Step 5 makes no model (meta optimizer guard, tested in
    test_step5_refuses_rows_without_place).  Mixed rows and bare seeds beside placed rows are refused in Step 6."""
    from utils.sequence_alignment import records_of, votes_at
    rows = attach(world)
    with pytest.raises(ValueError, match="some survivors carry"):
        records_of(rows + [{"seed": 1}])
    with pytest.raises(ValueError, match="some survivors carry"):
        votes_at(rows + [5], [SPLIT])
    assert votes_at([{"seed": 1}, {"seed": 2}], [SPLIT]) is None          # off: the old road


def test_step5_refuses_rows_without_place(world, monkeypatch, capsys):
    """The guard is in the meta optimizer's main, before the optimizer is made; the main is entered here with
    a parser stand-in that stops right after the guard would pass (no training is started)."""
    src = (ROOT / "meta_prediction_optimizer_anti_overfit.py").read_text()
    start = src.index("    # sequence_alignment: in a practice workspace set up with it every scored row")
    end = src.index("    # Run optimizer\n    try:\n        optimizer = AntiOverfitMetaOptimizer(")
    guard = textwrap.dedent(src[start:end])
    scored = world.tmp / "scored.json"
    for rows, refused in ((list(world.rows), True), (attach(world), False)):
        scored.write_text(json.dumps(rows))
        ns = {"Path": lambda _f: types.SimpleNamespace(resolve=lambda: types.SimpleNamespace(parent=world.ws)),
              "__file__": "x", "json": json, "sys": sys, "args": types.SimpleNamespace(survivors=str(scored)),
              "lottery_history": world.draws[:SPLIT]}
        if refused:
            with pytest.raises(SystemExit):
                exec(guard, ns)
            assert "carry none; no model is made" in capsys.readouterr().err
        else:
            exec(guard, ns)
            assert ns["_aligned_rule"] == "last_hit_most_frequent_gap.v1"
    ns["lottery_history"] = world.draws[:SPLIT + 1]                       # places of another split
    with pytest.raises(SystemExit):
        exec(guard, ns)
    assert "the training draws end at 101" in capsys.readouterr().err


def test_other_vote_programs_refuse(world, tmp_path):
    rows = attach(world)
    from scripts.diagnostics.e2e_vote_harness import HarnessError, survivors_for_arm
    with pytest.raises(HarnessError, match="per_skip"):
        survivors_for_arm("per_skip", rows, 3)
    from utils.step1_screen import ScreenPlan, Step1ScreenError
    screen = ScreenPlan.__new__(ScreenPlan)
    screen.settings = {"default_skip": 0}
    with pytest.raises(Step1ScreenError, match="sequence_alignment"):
        screen._skips(rows)             # the miss report and the ranker: test_sequence_alignment_lines_s913a.py


def test_retrain_clone_keeps_the_setting(world):
    """The road to a retrain: agents/retrain_check.py makes <ws>_retrain_<n> whose marker names its source."""
    from agents.watcher_loop import aligned_workspace
    clone = world.ws.parent / f"{world.ws.name}_retrain_1"
    clone.mkdir()
    (clone / "loop_workspace.json").write_text(json.dumps({"source": str(world.ws)}))
    assert aligned_workspace(clone) is not None
    assert aligned_workspace(world.tmp) is None


def test_next_draw_of_one_session():
    import pool_contract as PC
    assert PC.next_draw_key(("2021-06-01", "midday")) == ("2021-06-01", "evening")        # default unchanged
    assert PC.next_draw_key(("2021-06-01", "midday"), ["midday"]) == ("2021-06-02", "midday")
    assert PC.next_draw_key(("2021-06-01", "evening"), ["evening"]) == ("2021-06-02", "evening")
    from agents.watcher_loop import practice_sessions
    rows = [{"session": "midday"}]
    assert practice_sessions({"practice": {"sequence_alignment": "practice"}}, rows) == {"midday"}
    assert practice_sessions({"practice": {}}, rows) == PC.SESSIONS
    src = (ROOT / "agents/watcher_loop.py").read_text()                              # both places of the loop
    assert src.count("PC.next_draw_key(") == src.count("practice_sessions(self.ws.marker, rows)") == 2


# ------------------------------------------------------------------ planted faults: each must be caught
def mutate(monkeypatch, owner, name, old, new):
    fn = getattr(owner, name)
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count(old) == 1, (name, old)
    ns = dict(fn.__globals__)
    exec(compile(src.replace(old, new), inspect.getsourcefile(fn), "exec"), ns)
    monkeypatch.setattr(owner, name, ns[name])


FAULTS = {
    "gap instead of gap + 1": ("utils.sequence_alignment", None, "outputs",
                               '["gap"] for r in records], np.int64) + 1', '["gap"] for r in records], np.int64)'),
    "start at the walk's last place": ("utils.sequence_alignment", None, "_walk",
                                       "output[found] = place[found]", "output[:] = place; last[:] = i"),
    "tie to the first": ("utils.sequence_alignment", None, "most_frequent_gap",
                         "for g in reversed(hits)", "for g in hits"),
    "rows counted from the file's first row": ("utils.sequence_alignment", None, "outputs",
                                               "last_output + (first_row - last_hit_row) * step",
                                               "first_row * step + step"),
    "the wrong row after a skipped survivor": ("prediction_generator", "PredictionGenerator", "_build_prediction_pool",
                                               "seed, survivor_skip, survivor = survivor_data[idx]",
                                               "seed, survivor_skip, _ = survivor_data[idx]; survivor = survivors[idx]"),
    "vote back to the old counting": ("prediction_generator", "PredictionGenerator", "_build_prediction_pool",
                                      "if aligned:     # the output", "if False:     # the output"),
    "target back to the old counting": ("full_scoring_worker", None, "score_survivors",
                                        "if holdout_outputs is not None:     # the holdout",
                                        "if False:     # the holdout"),
    "check back to the old counting": ("scripts.diagnostics.e2e_vote_harness", None, "full_vote_matrix",
                                       "if aligned is not None:", "if False:"),
}


@pytest.mark.parametrize("fault", list(FAULTS))
def test_planted_fault_is_caught(fault, world, monkeypatch):
    import importlib
    module, cls, name, old, new = FAULTS[fault]
    owner = importlib.import_module(module)
    mutate(monkeypatch, getattr(owner, cls) if cls else owner, name, old, new)
    if fault == "tie to the first":                     # the made-up world has no tie on its own: one of its own
        import utils.sequence_alignment as SA
        assert SA.most_frequent_gap([3, -1, 5, 3, 5]) != 5
        return
    try:
        bad = chain(world, monkeypatch)[0]
    except (ValueError, SystemExit, AssertionError, IndexError, KeyError, AttributeError, TypeError) as e:
        bad = [("refused", repr(e))]
    print(fault, bad[:2])
    assert bad


def test_planted_fault_setting_lost_on_its_road(world, monkeypatch):
    import agents.watcher_loop as WL
    clone = world.ws.parent / f"{world.ws.name}_retrain_2"
    clone.mkdir()
    (clone / "loop_workspace.json").write_text(json.dumps({"source": str(world.ws)}))
    monkeypatch.setattr(WL, "_alignment_root", lambda root: Path(root).resolve())       # the road lost
    assert WL.aligned_workspace(clone) is None                                          # caught: the clone is off


# ------------------------------------------------------------------ s912a: the fix round
def _walk(name, value):
    return lambda rows: [r["sequence_alignment"]["walk"].__setitem__(name, value) for r in rows]


def _swap(rows):
    rows[0]["sequence_alignment"], rows[1]["sequence_alignment"] = \
        rows[1]["sequence_alignment"], rows[0]["sequence_alignment"]


def _shift(rows):
    for r in rows:
        r["sequence_alignment"]["walk"]["window_first_row"] += 3


def _one(name, value):
    return lambda rows: rows[2]["sequence_alignment"]["walk"].__setitem__(name, value)


DAMAGED = {
    "empty": lambda rows: [r.__setitem__("sequence_alignment", {}) for r in rows],
    "null": lambda rows: [r.__setitem__("sequence_alignment", None) for r in rows],
    "one empty": lambda rows: rows[2].__setitem__("sequence_alignment", {}),
    "a text": lambda rows: rows[2].__setitem__("sequence_alignment", "practice"),
    "no walk": lambda rows: rows[2]["sequence_alignment"].pop("walk"),
    "no continuation": lambda rows: rows[2]["sequence_alignment"].pop("continuation"),
    "no draws_compared": lambda rows: rows[2]["sequence_alignment"].pop("draws_compared"),
    "gap negative": lambda rows: rows[2]["sequence_alignment"]["continuation"].__setitem__("gap", -1),
    "gap true": lambda rows: rows[2]["sequence_alignment"]["continuation"].__setitem__("gap", True),
    "another rule": lambda rows: rows[2]["sequence_alignment"]["continuation"].__setitem__("rule", "other.v1"),
    "output 0": _one("output", 0), "output a text": _one("output", "48"), "output a fraction": _one("output", 48.0),
    "output not from the gap": _one("output", 11), "output beyond any": _one("output", 2**62),
    "last hit negative": _one("last_hit", -1), "last hit behind the window": _one("last_hit", 12),
    "first row negative": _one("window_first_row", -1), "hits 0": _one("hits", 0), "no session": _one("session", None),
    "another window, one row": _one("window_first_row", 23), "another window, every row": _shift,
    "another split, one row": lambda rows: rows[2]["sequence_alignment"].__setitem__("draws_compared", 60),
    "two sessions": _one("session", "evening"), "another survivor's place": _swap,
}
DAMAGED.update({f"without {key}": (lambda k: lambda rows: rows[2]["sequence_alignment"]["walk"].pop(k))(key)
                for key in ("seed", "session", "window_first_row", "window_size", "skip_mode", "last_hit", "output",
                            "hits", "reverse_hits", "counts_agree")})
DAMAGED.update({f"without {key}": (lambda k: lambda rows: rows[2]["sequence_alignment"]["continuation"].pop(k))(key)
                for key in ("gap", "rule", "status")})


@pytest.fixture(scope="module")
def scored_once(tmp_path_factory):
    import miner.dataset_authority as DA
    draws, rows, refs = make_world()
    ws, version = make_workspace(tmp_path_factory.mktemp("s912"), draws)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(DA, "resolve_pointer", lambda path, **kw: types.SimpleNamespace(path=str(version)))
        w = types.SimpleNamespace(draws=draws, rows=rows, refs=refs, ws=ws)
        placed = attach(w)
        return w, placed, step3(w, placed)[0]


@pytest.mark.parametrize("case", list(DAMAGED))
def test_a_damaged_place_is_refused_everywhere(case, scored_once, world, monkeypatch):
    """Step 6, the retrain's check and Step 3's worker: a plain sentence, no vote, no target. The loop's attribution:
    LL-8's own test (LL8.loop_refuses_damaged_places), the one test file that may load it."""
    from scripts.diagnostics.e2e_vote_harness import full_vote_matrix
    w, placed, scored = scored_once
    bad, chunk = copy.deepcopy(scored), copy.deepcopy(placed)
    DAMAGED[case](bad)
    DAMAGED[case](chunk)
    said = "sequence_alignment|some survivors carry"
    if case != "another window, every row":          # Step 6 knows that one only with the model's record, below
        with pytest.raises(ValueError, match=said):
            step6(bad, SPLIT + HOLD, w)
        with pytest.raises(ValueError, match=said):
            full_vote_matrix(make_gen(), bad, 0, [SPLIT + HOLD], 1)
    with pytest.raises(ValueError, match=said):
        step3(w, chunk)


def _model(split=SPLIT, rule="last_hit_most_frequent_gap.v1"):
    context = {"training_window": {"start_draw": 1, "end_draw": split, "draw_count": split}}
    if rule:
        context["sequence_alignment"] = {"rule": rule, "status": "hypothesis"}
    return {"model_type": "stand_in", "data_context": context}


def _vote(rows, w, meta):
    gen = make_gen()
    gen.model, gen.model_meta = StandInModel([1.0] * len(rows)), meta
    gen._build_prediction_pool(rows, w.draws[:SPLIT + HOLD], pool_size=len(rows))
    return gen._last_pool


def test_rows_and_model_must_fit(scored_once):
    w, _, scored = scored_once
    assert not check_vote(w, _vote(scored, w, _model()), SPLIT + HOLD)
    shifted = copy.deepcopy(scored)
    _shift(shifted)
    bare = [{k: v for k, v in r.items() if k != "sequence_alignment"} for r in scored]
    for rows, meta, said in ((shifted, _model(), "the training draws end at 100"),
                             (scored, _model(split=SPLIT + 1), "the training draws end at 101"),
                             (scored, _model(rule=None), "does not name its rule"),
                             (scored, _model(rule="other.v1"), "does not name its rule"),
                             (bare, _model(), "carry no place")):
        with pytest.raises(ValueError, match=said):
            _vote(rows, w, meta)
    assert len(_vote(bare, w, _model(rule=None))["seeds"]) == 5               # off: the old road, as before


def test_rows_without_a_place_in_an_aligned_folder(scored_once, world):
    """The harness and the attribution ask with their own folder; a program elsewhere (the console) may read placed rows."""
    from utils.sequence_alignment import places_for
    _, _, scored = scored_once
    bare = [{k: v for k, v in r.items() if k != "sequence_alignment"} for r in scored]
    for folder in (world.ws, _folder(world, "clone")):
        assert places_for(scored, None, {"midday"}, folder)
        with pytest.raises(ValueError, match="carry no place"):
            places_for(bare, None, {"midday"}, folder)
    assert places_for(scored, _model()["data_context"], {"midday"}, world.tmp)
    assert places_for(bare, None, {"midday", "evening"}, world.tmp) is None


def test_harness_from_another_folder(scored_once, tmp_path, monkeypatch):
    """scripts/diagnostics/e2e_vote_harness.py, its own main, as the console calls it: from a folder that is not the
    practice. Placed rows vote by the rule; a dataset of two sessions is refused."""
    import scripts.diagnostics.e2e_vote_harness as H
    w, _, scored = scored_once
    monkeypatch.chdir(tmp_path)
    rows = json.loads((w.ws / "data/practice/s909/version.json").read_text())[:SPLIT + HOLD + 5]
    for i, r in enumerate(scored):                      # a made-up order of the survivors: the file's
        scored[i] = dict(r, features=dict(r["features"], made_up_rank=float(len(scored) - i)))
    (tmp_path / "rows.json").write_text(json.dumps(scored))
    (tmp_path / "settings.json").write_text("{}")

    def run(name, dataset):
        (tmp_path / "dataset.json").write_text(json.dumps(dataset))
        return H.main(["--survivors", "rows.json", "--dataset", "dataset.json", "--data-cutoff-index", "t",
                       "--block-start", str(SPLIT + HOLD), "--block-end", str(SPLIT + HOLD + 5), "--config",
                       "settings.json", "--ranking", "field_sum", "--ranking-fields", "made_up_rank", "--k", "5",
                       "--pool-size", "5", "--emit-value-ordering", "full_vote", "--out-dir", name])

    assert run("out", rows) == 0
    lines = [json.loads(x) for x in (tmp_path / "out/pools.jsonl").read_text().splitlines()]
    assert [x["pool"] for x in lines] == [[expected(w.refs, r["seed"], t) for r in scored]
                                          for t in range(SPLIT + HOLD, SPLIT + HOLD + 5)]
    two = copy.deepcopy(rows)
    two[0]["session"] = "evening"
    with pytest.raises(H.HarnessError, match="the history holds"):
        run("out2", two)
    assert not (tmp_path / "out2").exists()
    (tmp_path / "rows.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "sequence_alignment"} for r in scored]))
    monkeypatch.setattr(H, "REPO_ROOT", w.ws)                           # bare rows in the practice's own folder
    with pytest.raises(H.HarnessError, match="carry no place"):
        run("out3", rows)


def test_no_vote_for_a_draw_before_the_split(scored_once):
    from utils.sequence_alignment import votes_at
    _, _, scored = scored_once
    assert votes_at(scored, [SPLIT]).shape == (5, 1)
    with pytest.raises(ValueError, match="no vote for it"):
        votes_at(scored, [SPLIT + 3, SPLIT - 1])


def test_the_session_is_the_historys(scored_once):
    from utils.sequence_alignment import records_of
    _, _, scored = scored_once
    evening = copy.deepcopy(scored)
    _walk("session", "evening")(evening)
    assert records_of(scored, SPLIT, {"midday"})
    for rows, held in ((evening, {"midday"}), (scored, {"midday", "evening"})):
        with pytest.raises(ValueError, match="the history holds"):
            records_of(rows, SPLIT, held)


def test_a_rows_own_fields_fit_its_place(scored_once):
    from utils.sequence_alignment import records_of
    _, placed, _ = scored_once
    assert records_of(placed)
    for name, value in (("window_size", 13), ("offset", 6)):
        rows = copy.deepcopy(placed)
        rows[0][name] = value
        with pytest.raises(ValueError, match="of another window"):
            records_of(rows)
    rows = copy.deepcopy(placed)
    rows[0]["trial_number"] = 2                              # [s947a] row 2 at window 5: another run's trial 2
    assert records_of(rows)
    for row in rows:                                         # without its window, the number alone: refused
        del row["window_size"], row["offset"]
    with pytest.raises(ValueError, match="other survivors of trial 2"):
        records_of(rows)


# --- the folders: aligned, its retrain's clone, an old practice, a real-style one, none
def _folder(world, kind):
    marker = json.loads((world.ws / "loop_workspace.json").read_text())
    if kind == "aligned":
        return world.ws
    folder = world.ws.parent / (f"{world.ws.name}_retrain_7" if kind == "clone" else kind)
    folder.mkdir()
    (folder / "optimal_window_config.json").write_bytes((world.ws / "optimal_window_config.json").read_bytes())
    if kind == "clone":
        marker = {"schema": marker["schema"], "mode": "replay", "workspace": str(folder), "source": str(world.ws)}
    elif kind == "old practice":
        marker["workspace"] = str(folder)
        del marker["practice"]["sequence_alignment"]
    elif kind == "real style":
        checkout = world.ws.parent / "checkout"         # a real workspace is made from the repository, no practice
        checkout.mkdir()
        marker = {"schema": marker["schema"], "mode": "real", "workspace": str(folder), "source": str(checkout)}
    if kind != "no marker":
        (folder / "loop_workspace.json").write_text(json.dumps(marker))
    return folder


FOLDERS = ("aligned", "clone", "old practice", "real style", "no marker")


@pytest.mark.parametrize("kind", FOLDERS)
def test_job_maker_and_placed_rows(kind, scored_once, world):
    """Step 3's job maker at its own command line. Not set up with the setting: no jobs file, no chunk."""
    import subprocess
    _, placed, _ = scored_once
    folder = _folder(world, kind)
    for name, value in (("rows.json", placed), ("train.json", world.draws[:SPLIT]),
                        ("hold.json", world.draws[SPLIT:SPLIT + HOLD])):
        (folder / name).write_text(json.dumps(value))
    # the pointer resolution is this file's only stand-in: the made-up version file is named directly
    version = world.ws / "data/practice/s909/version.json"
    code = ("import sys, types, runpy; sys.path.insert(0, sys.argv[1]); import miner.dataset_authority as D; "
            "version = sys.argv[2]; D.resolve_pointer = lambda p, **k: types.SimpleNamespace(path=version); "
            "script = sys.argv[1] + '/generate_step3_scoring_jobs.py'; sys.argv = [script] + sys.argv[3:]; "
            "runpy.run_path(script, run_name='__main__')")
    done = subprocess.run([sys.executable, "-c", code, str(ROOT), str(version), "--survivors", "rows.json",
                           "--train-history", "train.json", "--holdout-history", "hold.json", "-o", "jobs.json"],
                          cwd=folder, capture_output=True, text=True, timeout=300)
    if kind in ("aligned", "clone"):
        assert done.returncode == 0, done.stdout + done.stderr
        chunk = json.loads((folder / "scoring_chunks/chunk_0000.json").read_text())
        assert [r["sequence_alignment"] for r in chunk] == [r["sequence_alignment"] for r in placed]
    else:
        assert done.returncode != 0 and "carry a place on the draws" in done.stderr
        assert not (folder / "jobs.json").exists() and not (folder / "scoring_chunks").exists()


@pytest.mark.parametrize("kind", FOLDERS)
def test_step6_and_its_folder(kind, scored_once, world):
    """Step 6 at its own command line. A right pair gets as far as the model, which is not there."""
    import subprocess
    _, _, scored = scored_once
    folder = _folder(world, kind)
    bare = [{k: v for k, v in r.items() if k != "sequence_alignment"} for r in scored]
    rows = json.loads((world.ws / "data/practice/s909/version.json").read_text())[:SPLIT + HOLD]
    (folder / "history.json").write_text(json.dumps(rows))
    (folder / "settings.json").write_text("{}")
    for name, value in (("placed", scored), ("bare", bare)):
        (folder / "rows.json").write_text(json.dumps(value))
        done = subprocess.run([sys.executable, str(ROOT / "prediction_generator.py"), "--survivor-source", "scored",
                               "--survivors-scored", "rows.json", "--lottery-history", "history.json",
                               "--config", "settings.json"],
                              cwd=folder, capture_output=True, text=True, timeout=300)
        refused = [x for x in done.stderr.splitlines() if x.startswith("STEP 6 REFUSED")]
        assert done.returncode == 1 and len(refused) == 1, done.stderr
        fits = (name == "placed") == (kind in ("aligned", "clone"))
        assert ("model sidecar" in refused[0]) == fits, refused
        assert fits or "sequence_alignment" in refused[0]
        assert not (folder / "predictions").exists() or not list((folder / "predictions").glob("next*"))


def test_step6_refuses_a_history_of_two_sessions(scored_once, world, monkeypatch):
    import prediction_generator as PG
    _, _, scored = scored_once
    monkeypatch.chdir(world.ws)
    rows = json.loads((world.ws / "data/practice/s909/version.json").read_text())
    assert PG._places_here(scored, rows)
    rows[0]["session"] = "evening"
    with pytest.raises(ValueError, match="the history holds"):
        PG._places_here(scored, rows)


def test_a_damaged_marker_is_never_off(world):
    from utils.sequence_alignment import setting_of
    assert setting_of(world.ws) == "practice"
    clone = _folder(world, "clone")
    assert setting_of(clone) == "practice"
    marker = world.ws / "loop_workspace.json"
    whole = marker.read_text()
    for text in ("", "{", "[]", json.dumps(dict(json.loads(whole), practice=None))):
        marker.write_text(text)
        for folder in (world.ws, clone):
            with pytest.raises(ValueError, match="cannot be read"):
                setting_of(folder)
    marker.unlink()
    marker.symlink_to(world.tmp / "nowhere")
    src = (ROOT / "meta_prediction_optimizer_anti_overfit.py").read_text()
    guard = textwrap.dedent(src[src.index("    # sequence_alignment: in a practice workspace set up"):src.index("    # Run optimizer\n    try:")])
    for folder in (world.ws, clone):
        with pytest.raises(ValueError, match="cannot be read"):
            setting_of(folder)
        with pytest.raises(SystemExit):                                 # Step 5, before any training
            exec(guard, {"Path": lambda _f: types.SimpleNamespace(resolve=lambda: types.SimpleNamespace(
                parent=folder)) if _f == "x" else Path(_f), "__file__": "x", "os": __import__("os"), "sys": sys, "json": json})
    marker.unlink()
    assert setting_of(world.ws) == setting_of(clone) == "off"       # no marker, as the live folder: off


def test_a_folder_without_a_marker_loads_no_loop(tmp_path):
    """The setting is asked for in every folder; where nothing names it, the loop's program is not loaded for it."""
    import subprocess
    code = ("import sys, os; sys.path.insert(0, sys.argv[1]); import prediction_generator as PG, "
            "generate_step3_scoring_jobs as G; assert PG._places_here([{'seed': 1}], [{'session': 'midday'}]) is None; "
            "assert G._sequence_alignment() == 'off'; "
            "assert 'agents' not in sys.modules and 'agents.watcher_loop' not in sys.modules")
    done = subprocess.run([sys.executable, "-c", code, str(ROOT)], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# --- the training target: a failed calculation is no measured zero
@pytest.mark.parametrize("aligned", [True, False])
@pytest.mark.parametrize("fault", ["fails", "zero", "none"])
def test_a_failed_target_is_no_zero(aligned, fault, scored_once, tmp_path, monkeypatch, capsys):
    """Step 3's worker, its own main. With the setting a failed target stops it and no file is written; without it
    the row gets 0.0 as before (a separate correction). A real zero stays a zero, both ways."""
    import full_scoring_worker as FSW
    from survivor_scorer import SurvivorScorer
    w, placed, _ = scored_once
    rows = placed if aligned else w.rows
    real, victim = SurvivorScorer.extract_ml_features, rows[2]["seed"]

    def extract(self, seed, lottery_history, *a, **kw):
        if seed == victim and fault == "fails":
            raise RuntimeError("made to fail")
        found = real(self, seed, lottery_history, *a, **kw)
        return dict.fromkeys(found, 0.0) if seed == victim and fault == "zero" else found

    monkeypatch.setattr(SurvivorScorer, "extract_ml_features", extract)
    monkeypatch.setattr(FSW, "setup_gpu_environment", lambda gpu: None)
    for name, value in (("chunk", rows), ("train", w.draws[:SPLIT]), ("hold", w.draws[SPLIT:SPLIT + HOLD])):
        (tmp_path / f"{name}.json").write_text(json.dumps(value))
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["full_scoring_worker.py", "--seeds-file", str(tmp_path / "chunk.json"),
                                      "--train-history", str(tmp_path / "train.json"), "--holdout-history",
                                      str(tmp_path / "hold.json"), "--output-file", str(out)])
    if aligned and fault == "fails":
        with pytest.raises(SystemExit) as stop:
            FSW.main()
        assert stop.value.code == 1 and not out.exists()
        assert f"the training target of survivor {victim} could not be made" in capsys.readouterr().out
        return
    try:
        FSW.main()
    except SystemExit as stop:
        assert not stop.code
    made = {r["seed"]: r for r in json.loads(out.read_text())}
    assert len(made) == 5 and (made[victim]["holdout_quality"] == 0.0) == (fault != "none")
    assert (made[victim]["holdout_features"] == {}) == (fault == "fails")


# --- s919a: each part that the target formula reads is measured and a finite number (full_scoring_worker.TARGET_PARTS)
def _worker_main(worker, rows, train, hold, folder, monkeypatch, capsys):
    """Step 3's worker at its own main on made-up files in `folder`: (exit code, the output file, what it printed)."""
    folder.mkdir()
    for name, value in (("chunk", rows), ("train", train), ("hold", hold)):
        (folder / f"{name}.json").write_text(json.dumps(value))
    out = folder / "out.json"
    monkeypatch.setattr(worker, "setup_gpu_environment", lambda gpu: None)
    monkeypatch.setattr(sys, "argv", ["full_scoring_worker.py", "--seeds-file", str(folder / "chunk.json"),
                                      "--train-history", str(folder / "train.json"), "--holdout-history",
                                      str(folder / "hold.json"), "--output-file", str(out)])
    capsys.readouterr()
    try:
        worker.main()
        code = 0
    except SystemExit as stop:
        code = stop.code or 0
    return code, out, capsys.readouterr().out


def test_49_target_draws_are_refused_and_50_accepted(scored_once, tmp_path, monkeypatch, capsys):
    """Below 50 target draws the scorer makes no temporal part (survivor_scorer.py, window 100): no target, no file."""
    import full_scoring_worker as FSW
    w, placed, _ = scored_once
    code, out, said = _worker_main(FSW, placed, w.draws[:SPLIT], w.draws[SPLIT:SPLIT + 49], tmp_path / "49",
                                   monkeypatch, capsys)
    assert code == 1 and not out.exists()
    assert "could not be made: temporal_stability_mean is None with 49 target draws" in said, said
    code, out, said = _worker_main(FSW, placed, w.draws[:SPLIT], w.draws[SPLIT:SPLIT + 50], tmp_path / "50",
                                   monkeypatch, capsys)
    made = json.loads(out.read_text())
    assert code == 0 and len(made) == len(placed)
    assert all(isinstance(r["holdout_features"]["temporal_stability_mean"], float) for r in made)


TARGET_FAULTS = {"missing": None, "NaN": float("nan"), "infinite": float("inf"), "minus infinite": float("-inf"),
                 "True": True, "a text": "0.5", "a measured 0.0": 0.0}


@pytest.mark.parametrize("fault", list(TARGET_FAULTS))
def test_each_part_of_the_target_measured_and_finite(fault, scored_once, monkeypatch):
    """One part of one survivor's target at a time, each of the eight: refused with the part's name and the number of
    target draws; a measured 0.0 is a number and is kept."""
    import full_scoring_worker as FSW
    from survivor_scorer import SurvivorScorer
    w, placed, _ = scored_once
    real, victim = SurvivorScorer.extract_ml_features, placed[2]["seed"]
    for part in FSW.TARGET_PARTS:
        def extract(self, seed, lottery_history, *a, **kw):
            found = real(self, seed, lottery_history, *a, **kw)
            if seed == victim:
                found.pop(part) if fault == "missing" else found.__setitem__(part, TARGET_FAULTS[fault])
            return found

        monkeypatch.setattr(SurvivorScorer, "extract_ml_features", extract)
        score = lambda: FSW.score_survivors(  # noqa: E731
            [r["seed"] for r in placed], w.draws[:SPLIT], survivor_metadata={r["seed"]: r for r in placed},
            holdout_history=w.draws[SPLIT:SPLIT + HOLD], scorer_class=SurvivorScorer)
        if fault == "a measured 0.0":
            made = {r["seed"]: r for r in score()}
            assert made[victim]["holdout_features"][part] == 0.0 and 0.0 <= made[victim]["holdout_quality"] <= 1.0
        else:
            with pytest.raises(ValueError, match=f"survivor {victim} could not be made: {part} is .* with {HOLD} "
                                                 "target draws"):
                score()


def test_the_eight_parts_are_the_formulas_own():
    """What compute_holdout_quality really asks for, seen by a dictionary that notes each name, is TARGET_PARTS."""
    import full_scoring_worker as FSW
    from holdout_quality import compute_holdout_quality

    class Noting(dict):
        asked = []

        def get(self, name, default=None):
            self.asked.append(name)
            return 0.5

        def __getitem__(self, name):
            return self.get(name)

    compute_holdout_quality(Noting(anything=1))
    assert len(Noting.asked) == len(set(Noting.asked)) == 8 and sorted(Noting.asked) == sorted(FSW.TARGET_PARTS)


def test_setting_off_ten_target_draws_as_72128a7(scored_once, tmp_path, monkeypatch, capsys):
    """Without the setting nothing is checked: 10 target draws give the same file as the worker of 72128a7 (read from
    git), byte for byte but for the clock; both run here, so the host is the same."""
    import importlib.util
    import re
    import subprocess
    import full_scoring_worker as FSW
    w, _, _ = scored_once
    old = subprocess.run(["git", "show", "72128a7:full_scoring_worker.py"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout
    (tmp_path / "fsw_72128a7.py").write_text(old)
    spec = importlib.util.spec_from_file_location("fsw_72128a7", tmp_path / "fsw_72128a7.py")
    OLD = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(OLD)
    made = {}
    for name, worker in (("now", FSW), ("72128a7", OLD)):
        code, out, _ = _worker_main(worker, w.rows, w.draws[:SPLIT], w.draws[SPLIT:SPLIT + 10], tmp_path / name,
                                    monkeypatch, capsys)
        assert code == 0
        made[name] = re.sub(rb'"timestamp": [0-9.e+-]+', b'"timestamp": 0', out.read_bytes())
    rows = json.loads(made["now"])
    assert made["now"] == made["72128a7"] and len(rows) == len(w.rows)
    assert not any("temporal_stability_mean" in r["holdout_features"] or "sequence_alignment" in r for r in rows)


def test_no_holdout_is_no_target(scored_once):
    import full_scoring_worker as FSW
    from survivor_scorer import SurvivorScorer
    w, placed, _ = scored_once
    for none in (None, []):
        with pytest.raises(ValueError, match="no holdout draws"):
            FSW.score_survivors([r["seed"] for r in placed], w.draws[:SPLIT], holdout_history=none,
                                survivor_metadata={r["seed"]: r for r in placed}, scorer_class=SurvivorScorer)


# --- the reverse walk at a threshold of 0; the fixed sum of the miss report
def test_reverse_threshold_zero_is_the_kernels():
    import utils.sequence_alignment as SA
    rnd = random.Random(912)
    decided_at_none = 0
    for _ in range(300):
        draws = [rnd.randrange(1000) for _ in range(9)]
        seed = rnd.randrange(1 << 32)
        want = ref_reverse(ref_stream(seed, 600), draws, 0.0)
        got = int(SA._variable(np.array([seed], np.uint64), np.array(draws), STRATEGIES, 0.0)[1][0])
        assert got == want
        decided_at_none += want == 0
    assert decided_at_none > 5


# ------------------------------------------------------------------ s915a: a retrain of a folder that has no marker
# The live folder is such a folder. Its clone's marker is written by the real `make_loop_workspace.py create`, started by
# the real agents/retrain_check.py _make_clone. The only stand-in is `git`: it copies the programs of the source folder.
GIT = """#!/usr/bin/env python3
import shutil, sys
from pathlib import Path
if sys.argv[1] != "clone":
    sys.exit(print("0" * 40))
source, target = Path(sys.argv[-2]), Path(sys.argv[-1])
for name in (source / ".git/tracked").read_text().split():
    (target / name).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / name, target / name)
"""
REACHED = """import os, sys
sys.path.insert(0, "")
import meta_prediction_optimizer_anti_overfit as M
def fit(*a, **k):
    print("reached the fit", flush=True)
    os._exit(0)
M.AntiOverfitMetaOptimizer, M.initialize_cuda_early = fit, lambda *a, **k: False
sys.argv[0] = "meta_prediction_optimizer_anti_overfit.py"
M.main()
"""
RETRAINED_AT = 106                                                      # the draws after the split are the holdout's


def _program(folder, *args):
    import os
    import subprocess
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TFM_", "GIT_")) and k != "PYTHONPATH"}
    return subprocess.run([sys.executable, *map(str, args)], cwd=folder, capture_output=True, text=True, timeout=300,
                          env=dict(env, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"))


def _git_checkout(folder):
    """The folder gets this tree's programs and looks like a checkout to `create`."""
    import shutil
    import socket
    names = [n.relative_to(ROOT).as_posix() for n in ROOT.iterdir() if n.suffix in (".py", ".json", ".sh")
             and n.name != "loop_workspace.json"]
    names += [n.relative_to(ROOT).as_posix() for d in ("agents", "integration", "miner", "models", "scripts", "utils",
              "agent_manifests", "schemas", "configs") for n in (ROOT / d).rglob("*") if n.suffix in (".py", ".json") and n.is_file()]
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, folder / name)
    rigs = folder / "rig_profiles_config.json"          # this machine stands in for VM101, as in item 54's test
    rigs.write_text(rigs.read_text().replace('"zeus-ubuntu-vm"', json.dumps(socket.gethostname())))
    (folder / ".git").mkdir()
    (folder / ".git/tracked").write_text("\n".join(names))


def _retrain_clone(live, bin_dir):
    """The clone that agents/retrain_check.py _make_clone makes of the folder; only `git` is a stand-in."""
    import os
    from agents import retrain_check as RC
    bin_dir.mkdir()
    (bin_dir / "git").write_text(GIT)
    (bin_dir / "git").chmod(0o755)
    clone = RC._clone_path(live, "7")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        for name in [n for n in os.environ if n.startswith("GIT_")]:
            mp.delenv(name)
        RC._make_clone(live, clone)
    marker = json.loads((clone / "loop_workspace.json").read_text())
    assert marker["source"] == str(live) and clone.name == f"{live.name}_retrain_7"
    return clone


def _old_way_inputs(*folders):
    """Survivors without a place, as Steps 1 and 3 leave them without the setting, and draws of two sessions."""
    import full_scoring_worker as FSW
    from survivor_scorer import SurvivorScorer
    draws, rows, _ = make_world()
    scored = FSW.score_survivors([r["seed"] for r in rows], draws[:SPLIT], survivor_metadata={r["seed"]: r for r in rows},
                                 holdout_history=draws[SPLIT:SPLIT + HOLD], scorer_class=SurvivorScorer)
    dated = [{"date": f"2021-{1 + i // 56:02d}-{1 + i // 2 % 28:02d}", "session": ("midday", "evening")[i % 2], "draw": d}
             for i, d in enumerate(draws)]
    for folder in folders:
        for name, value in (("rows.json", rows), ("scored.json", scored), ("train.json", draws[:RETRAINED_AT]),
                            ("hold.json", draws[RETRAINED_AT:RETRAINED_AT + HOLD]), ("dataset.json", dated),
                            ("settings.json", {})):
            (folder / name).write_text(json.dumps(value))
    return scored, dated


@pytest.fixture(scope="module")
def unmarked(tmp_path_factory):
    """(the live folder without a marker, its clone, its rows as Step 3 scored them, its dated draws of two sessions)"""
    tmp = tmp_path_factory.mktemp("s915")
    live = tmp / "live"
    live.mkdir()
    _git_checkout(live)
    clone = _retrain_clone(live, tmp / "bin")
    assert not (live / "loop_workspace.json").exists()
    return (live, clone) + _old_way_inputs(live, clone)


def test_a_retrain_of_an_unmarked_folder_gets_its_jobs(unmarked):
    _, clone, _, _ = unmarked
    done = _program(clone, "generate_step3_scoring_jobs.py", "--survivors", "rows.json", "--train-history", "train.json",
                    "--holdout-history", "hold.json", "-o", "jobs.json")
    assert done.returncode == 0, done.stderr[-600:]
    assert json.loads((clone / "scoring_chunks/chunk_0000.json").read_text()) == json.loads((clone / "rows.json").read_text())


def test_a_retrain_of_an_unmarked_folder_reaches_the_fit(unmarked):
    _, clone, _, _ = unmarked
    done = _program(clone, "-c", REACHED, "--survivors", "scored.json", "--lottery-data", "train.json",
                    "--holdout-history", "hold.json", "--model-type", "lightgbm", "--trials", "1", "--device", "cpu",
                    "--output-dir", "made")
    assert done.returncode == 0 and "reached the fit" in done.stdout, done.stderr[-600:]


def test_a_retrain_of_an_unmarked_folder_votes_as_before(unmarked):
    """The harness's own main in the clone (REPO_ROOT is the clone), as retrain_check._orderings starts it."""
    _, clone, scored, dated = unmarked
    first = RETRAINED_AT
    done = _program(clone, "scripts/diagnostics/e2e_vote_harness.py", "--survivors", "scored.json", "--dataset",
                    "dataset.json", "--data-cutoff-index", "t", "--block-start", first, "--block-end", first + 4,
                    "--config", "settings.json", "--ranking", "field_sum", "--ranking-fields", "pred_mean", "--k", "5",
                    "--pool-size", "5", "--emit-value-ordering", "full_vote", "--out-dir", "votes")
    assert done.returncode == 0, done.stderr[-600:]
    order = sorted(scored, key=lambda r: -r["features"]["pred_mean"])
    lines = [json.loads(x) for x in (clone / "votes/pools.jsonl").read_text().splitlines()]
    assert [x["pool"] for x in lines] == [[ref_stream(r["seed"], t + 1)[t + 1] for r in order]
                                          for t in range(first, first + 4)]     # counted from the first row, as before


def test_an_aligned_practice_that_lost_its_marker_is_still_caught(scored_once, world, monkeypatch):
    """Without its marker the folder counts as off; the first look of the retrain (agents/retrain_check.py run, before
    the clone and before any training) refuses, because the live model's record names the setting. What a program
    started by hand behind it meets: placed rows find no jobs, bare rows do not vote beside the live model's record,
    placed rows do not vote beside a record that does not name the rule."""
    from agents import retrain_check as RC, retrain_swap as RS
    from utils.sequence_alignment import places_for, setting_of
    import generate_step3_scoring_jobs as G
    _, placed, scored = scored_once
    clone = _folder(world, "clone")
    for item in ROOT.iterdir():
        if item.name != "data" and not (world.ws / item.name).exists():
            (world.ws / item.name).symlink_to(item)
    step2 = {"pin_digest": "a" * 64, "survivors_npz_sha256": "b" * 64}
    made_with = RS.recipe_of(world.ws, step2, {})
    context = dict(_model()["data_context"], retrain_recipe=made_with)
    monkeypatch.setattr(RC, "_live_record", lambda root, fit: world.tmp / "record.json")
    (world.tmp / "record.json").write_text(json.dumps({"data_context": context}))
    (world.ws / "loop_workspace.json").unlink()
    now = RS.recipe_of(world.ws, step2, {})
    assert made_with and now and now != made_with
    with pytest.raises(ValueError, match=r"\(sequence_alignment\) and the other is not; they are not compared"):
        RC._live_seen(world.ws, {}, [], 0, now)
    assert setting_of(clone) == "off"
    monkeypatch.chdir(clone)
    for name, value in (("rows.json", placed), ("train.json", world.draws[:SPLIT]), ("hold.json", world.draws[SPLIT:])):
        (clone / name).write_text(json.dumps(value))
    with pytest.raises(SystemExit, match="this folder is not set up with it"):
        G.generate_jobs("rows.json", "train.json", "hold.json", None)
    bare = [{k: v for k, v in r.items() if k != "sequence_alignment"} for r in scored]
    for rows, meta, said in ((bare, context, "carry no place"), (scored, _model(rule=None)["data_context"], "does not name")):
        with pytest.raises(ValueError, match=said):
            places_for(rows, meta, {"midday"}, clone)


# ------------------------------------------------------------------ s917a: the marker is lost, the rule is still named
RECORD = "models/reinforcement/best_model.meta.json"


def _four_programs(folder, scored="scored.json"):
    """Step 3's job maker, Step 5 up to the fit, Step 6 and the harness, each at its own command line in this folder, on
    rows without a place. Each is an ended process."""
    import shutil
    for left in ("scoring_chunks", "jobs.json", "votes", "made"):
        shutil.rmtree(folder / left, ignore_errors=True)
        (folder / left).unlink(missing_ok=True)
    first = RETRAINED_AT
    calls = {
        "step 3": (folder, "generate_step3_scoring_jobs.py", "--survivors", "rows.json", "--train-history",
                           "train.json", "--holdout-history", "hold.json", "-o", "jobs.json"),
        "step 5": (folder, "-c", REACHED, "--survivors", scored, "--lottery-data", "train.json",
                           "--holdout-history", "hold.json", "--model-type", "lightgbm", "--trials", "1", "--device", "cpu",
                           "--output-dir", "made"),
        "step 6": (folder, "prediction_generator.py", "--survivor-source", "scored", "--survivors-scored",
                           scored, "--lottery-history", "dataset.json", "--config", "settings.json"),
        "harness": (folder, "scripts/diagnostics/e2e_vote_harness.py", "--survivors", scored, "--dataset",
                            "dataset.json", "--data-cutoff-index", "t", "--block-start", first, "--block-end", first + 4,
                            "--config", "settings.json", "--ranking", "field_sum", "--ranking-fields", "pred_mean", "--k",
                            "5", "--pool-size", "5", "--emit-value-ordering", "full_vote", "--out-dir", "votes")}
    with ThreadPoolExecutor(len(calls)) as side_by_side:
        return dict(zip(calls, side_by_side.map(lambda call: _program(*call), calls.values())))


@pytest.fixture(scope="module")
def aligned_pair(tmp_path_factory):
    """(an aligned practice with its programs and its model's record, the retrain's clone of it)"""
    tmp = tmp_path_factory.mktemp("s917")
    ws, _ = make_workspace(tmp, make_world()[0])
    _git_checkout(ws)
    clone = _retrain_clone(ws, tmp / "bin")
    _old_way_inputs(ws, clone)
    (ws / RECORD).parent.mkdir(parents=True)
    (ws / RECORD).write_text(json.dumps(_model()))
    return ws, clone


def _rewrite(folder, change):
    marker = json.loads((folder / "loop_workspace.json").read_text())
    change(marker)
    (folder / "loop_workspace.json").write_text(json.dumps(marker))


def _unmark(folder):
    (folder / "loop_workspace.json").unlink()


def _clone_renamed(ws, clone):
    return clone.rename(clone.with_name("another name"))


def _clone_by_hand(ws, clone):
    made = _clone_renamed(ws, clone)
    _rewrite(made, lambda m: m.update(workspace=str(made)))
    return made


LOST = {  # case: (what happens to the practice and its clone; the folder that is worked in, what is said)
    "1 the practice's marker is deleted": (lambda ws, clone: (_unmark(ws), ws)[1], "the marker is lost"),
    "2 its practice part is gone": (lambda ws, clone: (_rewrite(ws, lambda m: m.pop("practice")), ws)[1], "the marker is lost"),
    "3 a clone, its source's marker is deleted": (lambda ws, clone: (_unmark(ws), clone)[1], "the marker is lost"),
    "4 a clone, its source is moved": (lambda ws, clone: (ws.rename(ws.with_name("moved")), clone)[1], "is not there"),
    "5 a clone, its own marker is deleted": (lambda ws, clone: (_unmark(clone), clone)[1], "its marker is lost"),
    "6 a clone, its marker names no source": (lambda ws, clone: (_rewrite(clone, lambda m: m.pop("source")), clone)[1],
                                              "its marker is lost"),
    "7 a clone that was renamed": (_clone_renamed, "or it was moved or renamed"),
    "7 a clone made by hand under another name": (_clone_by_hand, "or it was moved or renamed"),
}


@pytest.fixture
def put_back(aligned_pair):
    """Whatever a case does to the two folders' names, markers and records is undone."""
    ws, clone = aligned_pair
    kept = {p: p.read_bytes() for p in (ws / "loop_workspace.json", ws / RECORD, clone / "loop_workspace.json")}
    yield ws, clone
    for folder, other in ((ws, "moved"), (clone, "another name")):
        if not folder.exists():
            folder.with_name(other).rename(folder)
    for path, data in kept.items():
        path.write_bytes(data)


@pytest.mark.parametrize("case", list(LOST))
def test_a_lost_marker_is_refused(case, put_back):
    """The seven cases of s916a, GAP 1: rows without a place, by hand, in a folder where something still names the rule."""
    change, said = LOST[case]
    folder = change(*put_back)
    before = (folder / RECORD).read_bytes() if (folder / RECORD).exists() else None
    done = _four_programs(folder)
    silent = {name: (d.returncode, (d.stdout + d.stderr)[-300:]) for name, d in done.items()
              if not d.returncode or said not in d.stderr or "sequence_alignment" not in d.stderr}
    assert not silent
    assert "reached the fit" not in done["step 5"].stdout and "REFUSED" in done["step 5"].stderr
    assert not any((folder / name).exists() for name in ("scoring_chunks", "jobs.json", "votes", "predictions/next_draw_prediction.json"))
    assert ((folder / RECORD).read_bytes() if before else None) == before


def test_two_things_lost_at_once(put_back):
    """As long as one thing names the rule, the folder is refused; when nothing does, it is off (a stated limit)."""
    from utils.sequence_alignment import setting_of
    ws, clone = put_back
    whole = (ws / "loop_workspace.json").read_bytes(), (clone / "loop_workspace.json").read_bytes()
    assert setting_of(ws) == setting_of(clone) == "practice"
    _unmark(ws)
    _unmark(clone)                                                          # both markers: the source's record names it
    with pytest.raises(ValueError, match="the marker is lost"):
        setting_of(clone)
    (clone / "loop_workspace.json").write_bytes(whole[1])
    renamed = _clone_renamed(ws, clone)                                     # renamed, and the source's marker gone
    with pytest.raises(ValueError, match="the marker is lost"):
        setting_of(renamed)
    ws.rename(ws.with_name("moved"))                                        # renamed, and the source moved
    with pytest.raises(ValueError, match="is not there"):
        setting_of(renamed)
    ws.with_name("moved").rename(ws)
    (ws / RECORD).unlink()
    assert setting_of(renamed) == setting_of(ws) == "off"                   # no marker, no record: nothing names it
    renamed.rename(clone)
    (ws / "loop_workspace.json").write_bytes(whole[0])
    _unmark(clone)
    new = ws.parent / "elsewhere"                                           # both folders moved together
    new.mkdir()
    ws.rename(new / ws.name)
    (clone / "loop_workspace.json").write_bytes(whole[1])
    clone.rename(new / clone.name)
    try:
        for folder in (new / ws.name, new / clone.name):
            with pytest.raises(ValueError, match="moved or renamed|is not there"):
                setting_of(folder)
    finally:
        (new / ws.name).rename(ws)
        (new / clone.name).rename(clone)
    (ws / RECORD).write_text("x")


ORDINARY = json.dumps({"model_type": "lightgbm", "data_context": {"training_window": {"start_draw": 1, "end_draw": SPLIT}}})
RECORDS = {"an ordinary record": ORDINARY, "no record": None, "a record that is no JSON": "{", "a record that is a list": "[]"}


def _real_marker(kind, live):
    """None, the marker of a real workspace or of an old practice; both name the checkout they were made from."""
    from agents.watcher_loop import PRACTICE_SCHEMA, SCHEMA_WORKSPACE
    marker = {"schema": SCHEMA_WORKSPACE, "mode": "real", "workspace": str(live), "source": str(live.with_name("checkout"))}
    if kind == "old practice":
        marker.update(mode="replay", practice={"schema": PRACTICE_SCHEMA})
    return None if kind == "no marker" else json.dumps(marker)


def _set(live, kind, record):
    """The live folder of the fixture as this kind of folder, with this model's record."""
    for path, text in ((live / "loop_workspace.json", _real_marker(kind, live)), (live / RECORD, RECORDS[record])):
        path.unlink(missing_ok=True)
        if text is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)


REAL = [(kind, "an ordinary record") for kind in ("no marker", "real workspace", "old practice")] + \
    [("no marker", record) for record in list(RECORDS)[1:]]


@pytest.mark.parametrize("kind, record", REAL)
def test_a_folder_that_never_had_the_setting_goes_on(kind, record, unmarked):
    """The other side: nothing names the rule, in the folder and in the retrain's clone of it."""
    live, clone, scored, _ = unmarked
    order = sorted(scored, key=lambda r: -r["features"]["pred_mean"])
    _set(live, kind, record)
    try:
        for folder in (live, clone) if record == "an ordinary record" else (live,):
            done = _four_programs(folder)
            assert not done["step 3"].returncode, done["step 3"].stderr[-600:]
            assert json.loads((folder / "scoring_chunks/chunk_0000.json").read_text()) == json.loads((folder / "rows.json").read_text())
            assert not done["step 5"].returncode and "reached the fit" in done["step 5"].stdout, done["step 5"].stderr[-600:]
            refused = [x for x in done["step 6"].stderr.splitlines() if x.startswith("STEP 6 REFUSED")]
            assert len(refused) == 1 and "sequence_alignment" not in refused[0]     # its model is not there: later, and as before
            assert not done["harness"].returncode, done["harness"].stderr[-600:]
            lines = [json.loads(x) for x in (folder / "votes/pools.jsonl").read_text().splitlines()]
            assert [x["pool"] for x in lines] == [[ref_stream(r["seed"], t + 1)[t + 1] for r in order]
                                                  for t in range(RETRAINED_AT, RETRAINED_AT + 4)]
    finally:
        _set(live, "no marker", "no record")


def test_every_real_folder_is_off(unmarked):
    """All kinds with all records, the clone too, and the checkout they name there or gone."""
    from utils.sequence_alignment import setting_of
    live, clone, _, _ = unmarked
    checkout = live.with_name("checkout")
    try:
        for there in (False, True):
            if there:
                checkout.mkdir()
            for kind in ("no marker", "real workspace", "old practice"):
                for record in RECORDS:
                    _set(live, kind, record)
                    assert setting_of(live) == setting_of(clone) == "off", (kind, record, there)
    finally:
        _set(live, "no marker", "no record")


def test_step5_refuses_placed_rows_in_a_folder_without_the_setting(unmarked, scored_once):
    """Rows with a place are an aligned practice's own, wherever they lie: no model without the rule in its record."""
    live, _, _, _ = unmarked
    (live / "placed.json").write_text(json.dumps(scored_once[2]))
    done = _program(live, "-c", REACHED, "--survivors", "placed.json", "--lottery-data", "train.json", "--holdout-history",
                    "hold.json", "--model-type", "lightgbm", "--trials", "1", "--device", "cpu", "--output-dir", "made")
    assert done.returncode == 2 and "this folder is not set up with it; no model is made" in done.stderr
    assert "reached the fit" not in done.stdout
