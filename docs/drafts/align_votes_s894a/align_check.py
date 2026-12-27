#!/usr/bin/env python3
"""s894a: which draw does vote number t belong to? Made-up draws only, on the processor.

Usage: align_check.py TREE WORK    TREE = a `git archive` tree of main; WORK = an empty folder outside every
repository. It imports TREE's Step 6 and starts TREE's vote harness and grader, unchanged, one at a time.

The made-up draw at place t in TIME is the first number of the pool that Step 6 itself votes when it is handed
exactly the t draws before it. So a join by time counts a hit on every draw, and any other join only by accident.
This is a marker for the join. It says nothing about hit rate.
"""
import hashlib, importlib.util, json, logging, os, subprocess, sys
from datetime import date, timedelta
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
sys.dont_write_bytecode = True
TREE, WORK = (Path(p).resolve() for p in sys.argv[1:3])
sys.path.insert(0, str(TREE))
os.chdir(WORK)
import pool_contract as PC
import prediction_generator as pg

DIAG = TREE / "scripts" / "diagnostics"
def load(name):
    spec = importlib.util.spec_from_file_location(name, DIAG / f"{name}.py")
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m
H, G = load("e2e_vote_harness"), load("e2e_grader")

K, FIRST = 10, date(2030, 1, 1)
ROWS = [{"seed": 1000 + 37 * i, "features": {"a": 1.0}, "metadata": {"skip": 0},
         "forward_match_rate": 1.0, "reverse_match_rate": 1.0} for i in range(40)]
CONF = {"prediction": {"pool_size": K, "k": K, "prng": {"prng_type": "java_lcg", "mod": 1000, "skip": 0},
                       "output": {"save_predictions": False, "log_level": "ERROR"}}}
(WORK / "survivors.json").write_text(json.dumps(ROWS))
(WORK / "config.json").write_text(json.dumps(CONF))

def step6():
    """Step 6's own object with the harness's arm that needs no model (rank = lowest seed first)."""
    a = H.parse_args(["--survivors", "x", "--dataset", "x", "--data-cutoff-index", "t", "--block-start", "0",
                      "--block-end", "1", "--config", str(WORK / "config.json"), "--k", str(K), "--pool-size", str(K),
                      "--ranking", "seed_asc", "--out-dir", "x", "--log-level", "ERROR"])
    log = logging.getLogger("s894a"); log.setLevel(logging.ERROR)
    a.models_dir_given = False
    return H.build_generator(pg, H.build_config(pg, a), log, a, ROWS, None)[0]
GEN = step6()

def vote(history_rows):
    """(the draw Step 6 votes for, its pool) for exactly this history. The target rule is the one Step 6's sealing
    asks for: next_draw_key(latest_draw_key(history))."""
    got = GEN.generate_predictions(ROWS, [r["draw"] for r in history_rows], None, k=K)
    return PC.next_draw_key(PC.latest_draw_key(history_rows)), [int(v) for v in got["predictions"]]

def day(i):
    return (FIRST + timedelta(days=i)).isoformat()

def dataset(days, first_of, last_midday_only=False):
    """rows in file order; first_of(i) = the session stored first on day i."""
    keys = []
    for i in range(days):
        a = first_of(i)
        keys += [(day(i), a), (day(i), "midday" if a == "evening" else "evening")]
    if last_midday_only:
        keys.append((day(days), "midday"))
    in_time, draw, sofar = sorted(keys, key=PC.time_order_key), {}, []
    for key in in_time:
        if sofar:
            target, pool = vote(sofar)
            assert target == key, (target, key)
        else:
            pool = [0]
        draw[key] = pool[0]
        sofar.append({"date": key[0], "session": key[1], "draw": draw[key]})
    return [{"date": d, "session": s, "draw": draw[(d, s)]} for d, s in keys], in_time

def run(cmd, log):
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, "-B"] + [str(c) for c in cmd], cwd=WORK, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        raise SystemExit(f"{log} ended with {rc}: {Path(log).read_text()[-900:]}")

def short(key):
    return f"{key[0][5:]} {key[1]}"

def block(name, rows, in_time, b, end):
    """harness and grader called as the walk-forward driver calls them: sealed at b, history = rows [0, b)."""
    d = WORK / name; d.mkdir()
    (d / "data.json").write_text(json.dumps(rows))
    (d / "history.json").write_text(json.dumps([r["draw"] for r in rows[:b]]))
    run([DIAG / "e2e_vote_harness.py", "--survivors", WORK / "survivors.json", "--dataset", d / "data.json", "--seal-from", b,
         "--history", d / "history.json", "--data-cutoff-index", b, "--block-start", b, "--block-end", end, "--config",
         WORK / "config.json", "--k", K, "--pool-size", K, "--ranking", "seed_asc", "--arm-id", "A", "--out-dir", d / "vote",
         "--log-level", "ERROR"], d / "vote.log")
    pools = [json.loads(x) for x in (d / "vote" / "pools.jsonl").read_text().splitlines()]
    cid = pools[0]["config_id"]
    (d / "arms.json").write_text(json.dumps({"schema": "tfm.e2e.arms.v1", "arms": [
        {"arm_id": "A", "config_id": cid, "upstream_unseen_from_index": b}]}))
    (d / "abst.json").write_text(json.dumps({"schema": "tfm.e2e.abstention.v1", "allow_abstention": False,
                                             "allowed_reasons": None, "empty_pool": "error"}))
    hits, graded = {}, {}
    for view, ss in (("midday", ["midday"]), ("evening", ["evening"]), ("pooled", ["midday", "evening"])):
        (d / f"gb_{view}.json").write_text(json.dumps({
            "schema": "tfm.e2e.grade_block.v1", "name": name, "start_index": b, "end_index": end, "sessions": ss,
            "frequency_control_block": {"start_index": 0, "end_index": b}, "mode": "development"}))
        run([DIAG / "e2e_grader.py", "--pools", d / "vote" / "pools.jsonl", "--dataset", d / "data.json", "--dataset-sha256",
             hashlib.sha256((d / "data.json").read_bytes()).hexdigest(), "--grade-block", d / f"gb_{view}.json", "--arms",
             d / "arms.json", "--abstention", d / "abst.json", "--out-dir", d / f"grade_{view}", "--out-of-block-records",
             "exclude_and_count", "--control-reps", 50, "--workers", 1, "--no-provenance", "--mode", "development"],
            d / f"grade_{view}.log")
        st = json.loads((d / f"grade_{view}" / "summary.json").read_text())["results"][0]["stats"]
        hits[view] = f"{st['hits']} of {st['n_graded']}"
        if view == "pooled":
            graded = {r["combined_index"]: r for r in map(json.loads, (d / f"grade_{view}" / "per_draw.jsonl").read_text().splitlines())}
    by_key = {PC.draw_key(r): r["draw"] for r in rows}
    seen = {PC.draw_key(r) for r in rows[:b]}
    wrong, other_session, by_time, show, live, follows = 0, 0, 0, [], 0, PC._RowIndex(rows)
    for p in pools:
        t = p["target"]["combined_index"]
        named = (p["target"]["date"], p["target"]["session"])
        before = [r for r in rows if in_time.index(PC.draw_key(r)) < t]          # file order, as a stored version holds them
        six, six_pool = vote(before)
        assert six_pool == p["pool"], "the harness's pool is not Step 6's"
        g = graded[t]
        counted = (g["date"], g["session"])
        assert g["outcome"] == by_key[counted]
        wrong += counted != six
        other_session += counted != six and counted[0] == six[0]
        by_time += by_key[six] in p["pool"]
        live += PC._target_follows([PC.draw_key(r) for r in before], PC.latest_draw_key(before), counted, follows) is not None
        if len(show) < 3 or t == end - 1:
            show.append([t, short(six), short(named), short(counted), g["hit"]])
    print(f"\n## {name}: block [{b}, {end}), {end - b} draws")
    print("vote t | Step 6 votes for | harness names | grader counts against | hit")
    for r in show:
        print(" | ".join(map(str, r)))
    print(f"counted against another draw than Step 6 voted for: {wrong} of {len(pools)} "
          f"(of these the other session of the same date: {other_session})")
    print(f"hits as the grader reports them: midday {hits['midday']}, evening {hits['evening']}, pooled {hits['pooled']}")
    print(f"hits when vote t goes to the draw at place t in time: {by_time} of {len(pools)}")
    print(f"joins of this harness and grader that the live grader's own rule (pool_contract._target_follows) refuses: {live} of {len(pools)}")
    print(f"dates split by the seal b={b}: {sorted({k[0] for k in seen} & {PC.draw_key(r)[0] for r in rows[b:]})}")
    early = [short(PC.draw_key(r)) for r in rows[b:end] if in_time.index(PC.draw_key(r)) < b]
    late = [short(k) for k in in_time[b:] if k in seen]
    print(f"counted, although earlier in time than place b: {early or 'none'}; in the history [0, b), although at or after place b in time: {late or 'none'}")

def screen(name, rows, w=40, n=80):
    """Step 1's cheap screen (utils/step1_screen.py score) on the same rows. Only its look at the gate's reservation is
    replaced by nothing: these are made-up dates."""
    import utils.step1_screen as S
    S._reservation_check_block = lambda *a: None
    st = dict(S.SCREEN_DEFAULTS, pool_size=K, selection_draws=n, workers=1)
    ses = [r["session"] for r in rows]
    plan = S.ScreenPlan(objective="screen_hits", settings=st, settings_sha256="-", dataset_path="made-up", dataset_sha256="-",
                        sessions_by_row=ses, combined_by_option={("evening", "midday"): list(range(len(rows)))},
                        selection_end_max=len(rows), confirmation_blocks=[], grader=G, _draws=[r["draw"] for r in rows])
    _, rec = plan.score([dict(r, skip=0) for r in ROWS], 0, w, ["midday", "evening"])
    print(f"Step 1 screen, {name}: selection block {rec['selection_block']}, hits {rec['hits']} of {rec['graded_draws']}")

D, B = 60, 40
even = lambda i: "evening"
cases = {"1 evening stored first": (dataset(D, even), B, 2 * D),
         "2 midday stored first": (dataset(D, lambda i: "midday"), B, 2 * D),
         "3 mixed (even days evening first)": (dataset(D, lambda i: "evening" if i % 2 == 0 else "midday"), B, 2 * D),
         "4 evening first, last date midday only": (dataset(D, even, True), B, 2 * D + 1)}
for name, ((rows, in_time), b, end) in cases.items():
    block(name, rows, in_time, b, end)
rows, in_time = cases["1 evening stored first"][0]
block("5 evening first, both edges between the sessions of one date", rows, in_time, B + 1, 2 * D - 1)
print()
for name in list(cases)[:3]:
    screen(name, cases[name][0][0])
