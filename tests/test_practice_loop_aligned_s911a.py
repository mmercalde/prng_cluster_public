"""s911a, completed by s914a: the practice loop with sequence_alignment practice, on a one-session stream (Correction 2).
A controlled integration test on the processor, no practice experiment; nothing here measures hit rate.

Real: the set-up program, the runner, the loop, Chapter 13, WATCHER, its approver, item 26's check with the vote
harness, make_loop_workspace.py create, Step 3's job maker and worker, Step 6, the control pools, the attribution, the
console's import. Stand-ins: Step 5's fit (`fit`: a small fixed model file, and the record that the real Step 5
writes), the `git clone` inside `create` (item 54's copy of the programs), and the shell around Step 3
(run_step3_full_scoring.sh: `step3` below starts its two programs and puts their rows in one file).

The rule in words, worked out by `Stream` and `Survivor` below with one output after the other and without
utils/sequence_alignment.py: inside its search window a survivor's outputs lie as the kernel laid them; behind it the
survivor goes on from its LAST HIT (draw h of the session, output p): draw i gets output p + (i - h) * (gap + 1).
Whether the source does that is a hypothesis; it is not judged here."""
import contextlib
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from array import array
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

RULE_RECORD = {"rule": "last_hit_most_frequent_gap.v1", "status": "hypothesis"}
ROWS, BINDING, RECORD = "survivors_with_scores.json", "survivors_with_scores.step2_binding.json", "best_model.meta.json"
MODEL = "models/reinforcement/best_model.txt"
BEFORE, DRAWS, RETRAIN = 1746, 5, 3     # draws before the first played one; played ones; the cycle of the one retrain
PAUSE, SIZES = 50, (20, 300)
HELD = 50                               # the draws of the target: the split leaves 350 of 1746 (and of 1749), the check holds back 300
SURVIVORS = 600                         # enough for the check's pools of 300 different numbers
TRIALS = {1: (12, 25, "constant"), 2: (50, 40, "constant"), 3: (30, 0, "variable"), 4: (50, 70, "variable")}
REVERSE_THRESHOLD = 0.01


# ------------------------------------------------------------------ the rule in words, one output after the other
class Stream:
    """out(p): the p-th output after the seed (p >= 1)."""
    def __init__(self, seed):
        self.state, self.made = seed, array("H", [0])

    def out(self, p):
        while len(self.made) <= p:
            self.state = (0x5DEECE66D * self.state + 11) % 2 ** 48
            self.made.append((self.state >> 16) % 2 ** 32 % 1000)
        return self.made[p]


STRATEGIES = [(3, 5), (10, 20), (5, 5), (7, 10), (20, 50)]      # misses in a row, tolerance: hybrid_strategy.py


def constant_walk(stream, window):
    """(hits, last hit, its output, gap) of the first skip with the most hits: JAVA_LCG_KERNEL."""
    best = (0, 0, 0, 0)
    for skip in range(17):
        hits = [i for i, draw in enumerate(window) if stream.out((i + 1) * (skip + 1)) == draw]
        if len(hits) > best[0]:
            best = (len(hits), hits[-1], (hits[-1] + 1) * (skip + 1), skip)
    return best


def variable_walk(stream, window):
    """The same of the first strategy with the most hits: JAVA_LCG_HYBRID_KERNEL. The gap is the most frequent one, on
    a tie the one that hit latest."""
    best = (0, 0, 0, 0)
    for most_missed, tolerance in STRATEGIES:
        at, expected, missed, hits = 0, 5, 0, []
        for i, draw in enumerate(window):
            for gap in range(max(expected - tolerance, 0), expected + tolerance + 1):
                if stream.out(at + gap + 1) == draw:
                    at, expected, missed = at + gap + 1, gap, 0
                    hits.append((i, at, gap))
                    break
            else:
                at, missed = at + expected + tolerance, missed + 1
                if missed >= most_missed:
                    break
        if len(hits) > best[0]:
            gaps = [gap for _, _, gap in hits]
            most = max(map(gaps.count, gaps))
            best = (len(hits), hits[-1][0], hits[-1][1], [gap for gap in gaps if gaps.count(gap) == most][-1])
    return best


def variable_hits_in_reverse(stream, window):
    for most_missed, tolerance in STRATEGIES:
        at = missed = hits = 0
        for draw in window[::-1]:
            for gap in range(tolerance + 1):
                if stream.out(at + gap + 1) == draw:
                    at, missed, hits = at + gap + 1, 0, hits + 1
                    break
            else:
                missed += 1
                if missed > most_missed:
                    break
        else:
            if hits / len(window) >= REVERSE_THRESHOLD:
                return hits
    return 0


class Survivor:
    def __init__(self, seed, trial, draws):
        self.seed, self.trial, self.stream = seed, trial, Stream(seed)
        self.size, self.first, self.mode = TRIALS[trial]
        window = draws[self.first:self.first + self.size]
        if self.mode == "constant":
            walk, self.back = constant_walk(self.stream, window), constant_walk(self.stream, window[::-1])[0]
        else:
            walk, self.back = variable_walk(self.stream, window), variable_hits_in_reverse(self.stream, window)
        self.hits, last, self.output, self.gap = walk
        self.last_row = self.first + last

    def own(self, row):
        """Its output for the draw at this row, behind its window."""
        return self.stream.out(self.output + (row - self.last_row) * (self.gap + 1))


def make_survivors(draws):
    """Made-up seeds, no search: a seed whose walk hits nothing is no survivor and the next one is taken."""
    rng, found = random.Random(914), {}
    while len(found) < SURVIVORS:
        one = Survivor(rng.randrange(2 ** 32), 1 + len(found) % len(TRIALS), draws)
        if one.hits:
            found.setdefault(one.seed, one)
    return found


def write_npz(path, survivors):
    """What Step 1 leaves: the counts of each survivor's walk, in its real columns."""
    from utils.canonical_arrays import CANONICAL_ARRAY_CONTRACT
    from utils.prng_encoding import encode_prng_type, encode_skip_mode
    values = [{"seeds": s.seed, "forward_matches": s.hits / s.size, "reverse_matches": s.back / s.size,
               "window_size": s.size, "offset": s.first, "trial_number": s.trial, "skip_min": 0, "skip_max": 16,
               "skip_range": 16, "score": s.hits / s.size, "skip_mode": encode_skip_mode(s.mode),
               "prng_type": encode_prng_type("java_lcg" if s.mode == "constant" else "java_lcg_hybrid")}
              for s in survivors.values()]
    np.savez(path, **{name: np.array([v.get(name, 1) for v in values], dtype=kind)
                      for name, kind in CANONICAL_ARRAY_CONTRACT})


# ------------------------------------------------------------------ Step 3's two programs, and the stand-in of the fit
def step3(argv):
    """In the place of run_step3_full_scoring.sh, with its arguments: the real job maker, the real worker for each of
    its jobs, and the rows in one file with their binding. Runs in the folder of the step, as a program of its own."""
    given, here = dict(zip(argv[::2], argv[1::2])), Path.cwd()
    say = lambda key, default: given.get(key, default)      # noqa: E731
    make = [sys.executable, "generate_step3_scoring_jobs.py", "--survivors",
            say("--survivors", "bidirectional_survivors_binary.npz"), "--config",
            say("--config", "optimal_scorer_config.json"), "--chunk-size", "1000", "--step2-apply",
            say("--step2-apply", "on"), "--remote-base-path", str(here), "--output-file", "scoring_jobs.json"]
    histories = {f"--{part}-history": str(here / say(f"--{part}-history", f"{part}_history.json"))
                 for part in ("train", "holdout")}
    subprocess.run(make + [word for pair in histories.items() for word in pair], check=True)
    rows = []
    for job in json.loads(Path("scoring_jobs.json").read_text()):
        args = job["args"]
        for name, path in histories.items():        # the run's own files, not copies in /dev/shm; the job holds their sums
            args[args.index(name) + 1] = path
        subprocess.run([sys.executable, job["script"], *args], check=True)
        rows += json.loads(Path(job["expected_output"]).read_text())
    Path(ROWS).write_text(json.dumps(rows))
    Path(BINDING).write_text(json.dumps({"scored": hashlib.sha256(Path(ROWS).read_bytes()).hexdigest()}))


def fit(folder, number):
    """In the place of Step 5's fit alone: a small fixed LightGBM model, written as text and not trained (each input
    splits the survivors at its median into two fixed random values), and the record that Step 5 leaves. A net would
    need a card in Step 6."""
    from agents import retrain_swap, watcher_loop
    from models.feature_manifest import load_manifest, schema_hash
    from utils import step2_config

    digest = lambda name: hashlib.sha256((folder / name).read_bytes()).hexdigest()      # noqa: E731
    names = list(load_manifest()["versions"]["v1"]["trained_by_default"])
    rows = json.loads((folder / ROWS).read_text())
    X = np.array([[row["features"][name] for name in names] for row in rows], dtype=np.float32)
    assert np.isfinite(X).all()
    rng, trees = random.Random(number), []
    for column in range(len(names)):
        middle, low = float(np.median(X[:, column])), int((X[:, column] <= np.median(X[:, column])).sum())
        if low == len(rows):
            continue                    # the same value everywhere, as the 14 global inputs
        a, b = rng.gauss(0, 1), rng.gauss(0, 1)
        mean = (a * low + b * (len(rows) - low)) / len(rows)
        trees.append(f"Tree={len(trees)}\nnum_leaves=2\nnum_cat=0\nsplit_feature={column}\nsplit_gain=1\n"
                     f"threshold={middle!r}\ndecision_type=2\nleft_child=-1\nright_child=-2\nleaf_value={a!r} {b!r}\n"
                     f"leaf_weight={low} {len(rows) - low}\nleaf_count={low} {len(rows) - low}\n"
                     f"internal_value={mean!r}\ninternal_weight={len(rows)}\ninternal_count={len(rows)}\n"
                     "is_linear=0\nshrinkage=1\n\n\n")
    head = ("tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\n"
            f"max_feature_idx={len(names) - 1}\nobjective=regression\nfeature_names={' '.join(names)}\n"
            f"feature_infos={' '.join(['[-1e+30:1e+30]'] * len(names))}\n"
            f"tree_sizes={' '.join(str(len(tree)) for tree in trees)}\n\n")
    (folder / MODEL).parent.mkdir(parents=True, exist_ok=True)
    (folder / MODEL).write_text(head + "".join(trees) + "end of trees\n\nfeature_importances:\n\nparameters:\n"
                                "end of parameters\n\npandas_categorical:null\n")
    split, held = (len(json.loads((folder / f"{part}_history.json").read_text())) for part in ("train", "holdout"))
    pin = step2_config.load_pinned(folder / "optimal_scorer_config.json")
    recipe = retrain_swap.recipe_of(folder, pin.step5_record(), {"step2_apply": "on"})
    assert recipe
    data = {"retrain_recipe": recipe, "step2": pin.step5_record(), "training_window": {"start_draw": 1, "end_draw": split},
            "holdout_window": {"start_draw": split + 1, "end_draw": split + held},
            "lottery_data": {"file_sha256": digest("train_history.json")},
            "holdout_data": {"file_sha256": digest("holdout_history.json")},
            "training_input": {"schema": "tfm.step5.training_input.v1", "rows": len(rows), "file_sha256": digest(ROWS)}}
    aligned_workspace = getattr(watcher_loop, "aligned_workspace", lambda root: None)     # not there without the package
    if aligned_workspace(folder) is not None:
        data["sequence_alignment"] = dict(RULE_RECORD)
    (folder / MODEL).with_name(RECORD).write_text(json.dumps({
        "schema_version": "3.4.0", "model_type": "lightgbm", "checkpoint_path": MODEL, "checkpoint_format": "txt",
        "agent_metadata": {"run_id": f"made_up_{number}"},
        "signal_quality": {"prediction_allowed": True}, "step5_identity": {"checkpoint_sha256": digest(MODEL)},
        "feature_schema": {"feature_count": len(names), "feature_names": names, "feature_schema_hash": schema_hash(names)},
        "data_context": data}))


def plant(program, lines):
    """A fault behind everything that the program defines and before it starts to work. Returns what it was."""
    whole = program.read_text()
    before, start, after = whole.rpartition('\nif __name__ == "__main__":')
    assert start
    program.write_text(f"{before}\n{lines}\n{start}{after}")
    return whole


# ------------------------------------------------------------------ the loop
@contextlib.contextmanager
def loop(tmp_path, monkeypatch, draws=DRAWS, aligned=True, in_learner=None, in_clone=None,
         in_step3=None):
    """Item 54's `played` with the real programs in the place of its stand-ins. Planted faults: `in_learner`
    and `in_clone` change a file of that folder; `in_step3` is put into the worker of the clone while its Step 3 runs and
    is taken back before Step 5, so that no check of the programs' sums sees it."""
    import test_item54_inputs
    import test_practice_loop_item54 as t54
    from agents import retrain_check, retrain_swap
    from scripts.practice import practice_streams
    from utils import step2_config

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    runner, first = t54.entry(), tmp_path / "first"
    calendar = {"start_date": "2021-06-01", "n_days": BEFORE + draws, "sessions": ["midday"]} if aligned else {
        "start_date": "2021-06-01", "n_days": (BEFORE + draws + 1) // 2}
    stream, _ = practice_streams.build_practice({"calendar": calendar})
    numbers = [row["draw"] for row in stream]
    survivors = make_survivors(numbers)
    monkeypatch.setattr(test_item54_inputs, "write_survivors", lambda path: write_npz(path, survivors))
    write_pin = step2_config.write_config_and_pin

    def usual_residues(params, *a, **k):    # item 54's made-up ones (7, 75, 777) give inputs that no manifest knows
        params.update(residue_mod_1=8, residue_mod_2=125, residue_mod_3=1000)
        return write_pin(params, *a, **k)

    monkeypatch.setattr(step2_config, "write_config_and_pin", usual_residues)
    monkeypatch.setattr(t54, "LIVE_MODEL", MODEL)
    game_setup = t54.practice_setup
    monkeypatch.setattr(t54, "practice_setup", lambda *a, **k: game_setup(*a, **dict(k, calendar=calendar)))
    main, digest = runner.main, runner.workspace.sha256_file

    def first_model(argv):
        """The first model's own folder, as play_once.py leaves it (its marker, line 447): then the real set-up."""
        if argv[0] != "setup":
            return main(argv)
        copy_programs = runner.workspace._git

        def with_integration(arguments, cwd=None):      # item 54's copy leaves this folder out; the real Step 6 needs it
            done = copy_programs(arguments, cwd=cwd)
            if arguments[0] == "clone":
                shutil.copytree(runner.REPO / "integration", Path(arguments[-1]) / "integration",
                                ignore=shutil.ignore_patterns("__pycache__"))
            return done

        monkeypatch.setattr(runner.workspace, "_git", with_integration)
        runner.workspace._git(["clone", str(first)])
        prefix = stream[:len(stream) - draws]
        (tmp_path / "published.json").write_text(json.dumps(prefix))
        pointer = first / "data/practice/play_once/daily3_current.json"
        pointer.parent.mkdir(parents=True)
        runner.workspace.cmd_publish(SimpleNamespace(
            workspace=str(first), history=str(tmp_path / "published.json"), upto=len(prefix),
            lineage_id="practice-play_once-L001", published_utc=None, no_outcome_known=True),
            practice_marker={"stream": {"watch_pointer": str(pointer)}})
        shutil.copy2(tmp_path / "finished.npz", first / "bidirectional_survivors_binary.npz")
        config = tmp_path / "optimal_scorer_config.json"
        for path in (config, step2_config.pin_path_for(config), tmp_path / "train_history.json",
                     tmp_path / "holdout_history.json"):    # item 54 made them, without the last 300 draws
            shutil.copy2(path, first / Path(path).name)
        (first / "optimal_window_config.json").write_text(json.dumps({"window_size": 50, "offset": 70, "published_trials": [
            {"row_trial_number": trial, "window_size": size, "offset": at, "reverse_threshold": REVERSE_THRESHOLD,
             "sessions": ["midday"] if aligned else ["midday", "evening"]} for trial, (size, at, _) in TRIALS.items()]}))
        if aligned:
            (first / "loop_workspace.json").write_text(json.dumps({
                "schema": runner.loop.SCHEMA_WORKSPACE, "mode": "replay", "workspace": str(first),
                "execution_set_nodes": "localhost",
                "practice": {"schema": runner.loop.PRACTICE_SCHEMA, "sequence_alignment": "practice"},
                "stream": {"stream_id": "play_once", "watch_pointer": str(pointer), "ledger_dir": str(pointer.parent)}}))
        with open(tmp_path / "first_step3.log", "w") as log:
            subprocess.run([sys.executable, __file__], cwd=first, check=True, stdout=log, stderr=subprocess.STDOUT)
        fit(first, 1)
        given = {"--scored": first / ROWS, "--model": first / MODEL, "--sidecar": (first / MODEL).with_name(RECORD)}
        proof = Path(argv[argv.index("--checkpoint-proof") + 1])
        proof.write_text(json.dumps(dict(json.loads(proof.read_text()), **{
            name[2:] + "_sha256": digest(path) for name, path in given.items()})))
        argv = list(argv)
        for name, path in given.items():
            argv[argv.index(name) + 1] = str(path)
        return main(argv + (["--sequence-alignment", "practice"] if aligned else []))

    monkeypatch.setattr(runner, "main", first_model)
    real = {(where, name): getattr(where, name) for where, name in (
        (retrain_swap, "verify_step6_bundle"), (retrain_swap, "ordering_from_value_scores"))}
    popen = subprocess.Popen
    with t54.played(tmp_path, monkeypatch, draws, pause=PAUSE) as game:
        for (where, name), function in real.items():
            monkeypatch.setattr(where, name, function)
        item54 = subprocess.Popen
        game.first, game.survivors, game.numbers, game.stream = first, survivors, numbers, stream
        game.clones, game.votes_of, game.step6_said = [], {}, []
        was = {}
        if in_learner:
            in_learner(game.out)

        def start(cmd, *more, **options):
            name = " ".join(map(str, cmd))
            if "env" not in options:            # a call of this test, not WATCHER's
                return popen(cmd, *more, **options)
            if "run_step3_full_scoring.sh" in name:
                row = {"step": 3}
                if in_step3:
                    worker = Path("full_scoring_worker.py").resolve()
                    was[worker] = plant(worker, in_step3)
                at = next(i for i, part in enumerate(cmd) if "run_step3" in str(part)) + 1
                run = [sys.executable, __file__, *map(str, cmd[at:])]
            elif "prediction_generator.py" in name:
                row, run = {"step": 6}, cmd
            else:
                process = item54(cmd, *more, **options)
                if "meta_prediction_optimizer_anti_overfit.py" in name:
                    for worker, text in was.items():
                        worker.write_text(text)
                    fit(Path.cwd(), 1 + len(game.clones))       # over the text that item 54's stand-in wrote
                return process
            game.started.append(dict(row, cmd=list(map(str, cmd)), env=dict(options["env"]), cwd=str(Path.cwd())))
            return popen(run, *more, **options)

        def make_clone(root, clone):
            """retrain_check's own command, in this process, where item 54 stands in for `git clone`."""
            (root / ".git").mkdir()             # create asks that its source is a checkout
            try:
                assert not runner.workspace.main(["create", "--source", str(root), "--workspace", str(clone), "--shared"])
            finally:
                (root / ".git").rmdir()
            game.clones.append(json.loads((clone / "loop_workspace.json").read_text()))
            if in_clone:
                in_clone(clone)

        orderings = retrain_check._orderings

        def kept_votes(hook, clone, *a, **k):
            result = orderings(hook, clone, *a, **k)
            who = a[-1]
            game.votes_of[who] = [json.loads(line) for line in
                                  (clone / f"retrain_check_votes_{who}/pools.jsonl").read_text().splitlines()]
            return result

        monkeypatch.setattr(subprocess, "Popen", start)
        monkeypatch.setattr(retrain_check, "_make_clone", make_clone)
        monkeypatch.setattr(retrain_check, "_orderings", kept_votes)
        (game.out / t54.W.COOLDOWN_NAME).write_text(json.dumps(
            {"last_retrain_at": "2021-06-01T00:00:00+00:00", "runs_since_retrain": PAUSE - 2}))
        game.seals = lambda: [row for _, _, row, error in runner.PC.read_ledger(game.ws.ledger) if not error]
        game.play = lambda: game.run("--seal-k", *map(str, SIZES))
        yield game


def wrong_seals(game):
    """(numbers compared, the ones that are not their survivor's by the rule or whose skip is not its gap)."""
    compared, wrong = 0, []
    for row in game.seals():
        at = row["target"]["combined_index"]
        assert len(row["pool"]) == len(row["pool_seeds"]) == len(row["pool_skips"]) == row["k_requested"]
        for seed, skip, number in zip(row["pool_seeds"], row["pool_skips"], row["pool"]):
            one, compared = game.survivors[seed], compared + 1
            if (number, skip) != (one.own(at), one.gap):
                wrong.append((at, seed, number, one.own(at), skip, one.gap))
    return compared, wrong


def wrong_rows(game, scored, split, held):
    """The inputs and the target of one constant and one variable survivor, as Step 3 wrote them, against the values
    that its scorer gives for the plain loop's outputs; the two hit rates are counted here."""
    from survivor_scorer import SurvivorScorer
    from utils.step2_config import load_pinned

    rows = {row["seed"]: row for row in json.loads(scored.read_text())}
    assert sorted(rows) == sorted(game.survivors)               # none dropped
    settings = json.loads(load_pinned(game.out / "optimal_scorer_config.json").delivery_json())
    settings = settings.get("settings") or {k: v for k, v in settings.items() if k != "config_sha256"}
    inputs, target = (SurvivorScorer(prng_type="java_lcg", mod=1000, **more) for more in ({"config_dict": settings}, {}))
    compared, wrong = 0, []
    for mode in ("constant", "variable"):
        one = next(s for s in game.survivors.values() if s.mode == mode and s.last_row < s.first + s.size - 1 and s.gap)
        row, behind = rows[one.seed], one.first + one.size
        own, own_held = ([one.own(i) for i in span] for span in (range(behind, split), range(split, split + held)))
        history, holdout = game.numbers[behind:split], game.numbers[split:split + held]
        made = inputs.extract_ml_features_batch([one.seed], history, own_outputs=[own])[0]
        kept = target.extract_ml_features(one.seed, holdout, own_outputs=own_held)
        from_the_sieve = {k for k in made if k in SIEVE_COLUMNS}
        pairs = [(k, row["features"][k], v) for k, v in made.items() if k not in from_the_sieve]
        pairs += [("target " + k, row["holdout_features"][k], v) for k, v in kept.items() if k in row["holdout_features"]]
        pairs += [("target holdout_hits", row["holdout_hits"], sum(map(int.__eq__, own_held, holdout)) / held),
                  ("draws compared", row["sequence_alignment"]["draws_compared"], split - behind),
                  ("exact matches, counted here", row["features"]["exact_matches"], sum(map(int.__eq__, own, history))),
                  ("mean output, counted here", row["features"]["pred_mean"], sum(own) / len(own)),
                  ("lane agreement of 8, counted here", row["features"]["lane_agreement_8"],
                   sum(a % 8 == b % 8 for a, b in zip(own, history)) / len(own))]
        compared += len(pairs)
        wrong += [(mode, name, have, want) for name, have, want in pairs
                  if abs(float(have) - float(want)) > 1e-5 * max(1.0, abs(float(want)))]
    return compared, wrong


SIEVE_COLUMNS = {"skip_min", "skip_max", "skip_range", "forward_count", "reverse_count", "bidirectional_count",
                 "intersection_count", "intersection_ratio", "intersection_weight", "bidirectional_selectivity",
                 "forward_only_count", "reverse_only_count", "survivor_overlap_ratio"}


def retrain(game):
    """The one retrain that went live, by its cycle's record."""
    records = [game.record(cycle) for cycle in game.cycles()]
    assert [i for i, record in enumerate(records) if "model" in (record or {})] == [RETRAIN]
    return records[RETRAIN]


# ------------------------------------------------------------------ planted faults, each red
OLD_COUNTING = """
import utils.sequence_alignment as _planted
def _old_counting(rows, targets):
    scorer, targets = SurvivorScorer(prng_type="java_lcg", mod=1000), np.asarray(targets)
    return np.array([scorer._generate_sequence(row["seed"], int(targets.max()) + 1)[targets] for row in rows])
_planted.votes_at = _old_counting"""
ONE_DRAW_LATE = """
import utils.sequence_alignment as _planted
_outputs = _planted.outputs
_planted.outputs = lambda seeds, records, first_row, n: _outputs(seeds, records, first_row + (n == %d), n)"""


def test_planted_fault_step6_counts_the_old_way(tmp_path, monkeypatch):
    """Every vote from the start of the sequence, as with the setting off."""
    fault = lambda out: plant(out / "prediction_generator.py", OLD_COUNTING)        # noqa: E731
    with loop(tmp_path, monkeypatch, draws=1, in_learner=fault) as game:
        assert game.play() == 0
        compared, wrong = wrong_seals(game)
        print(f"S914A planted, Step 6 the old way: {len(wrong)} of {compared} sealed numbers differ")
        assert len(wrong) > compared * 0.9


def test_planted_fault_the_retrains_split_is_wrong_by_one_draw(tmp_path, monkeypatch):
    """The worker of the clone lays the target one draw too late."""
    with loop(tmp_path, monkeypatch, draws=RETRAIN + 1, in_step3=ONE_DRAW_LATE % HELD) as game:
        assert game.play() == 0
        retrain(game)
        window = json.loads((game.out / MODEL).with_name(RECORD).read_text())["data_context"]
        split, end = (window[name]["end_draw"] for name in ("training_window", "holdout_window"))
        compared, wrong = wrong_rows(game, game.out / ROWS, split, end - split)
        print(f"S914A planted, split wrong by one: {len(wrong)} of {compared} inputs and targets differ")
        assert wrong and all(name.startswith("target") for _, name, _, _ in wrong)


def test_planted_fault_setting_lost_on_the_road_to_the_retrain(tmp_path, monkeypatch):
    """The clone's marker no longer names its source, so its Step 3 does not find the setting: no retrain goes live."""
    def fault(clone):
        marker = clone / "loop_workspace.json"
        marker.write_text(json.dumps({k: v for k, v in json.loads(marker.read_text()).items() if k != "source"}))

    with loop(tmp_path, monkeypatch, draws=RETRAIN + 1, in_clone=fault) as game:
        with contextlib.suppress(AssertionError):
            game.play()
        records = [game.record(cycle) for cycle in game.cycles()]
        why = [d.get("launch", {}).get("reason") for d in game.decisions()]
        print("S914A planted, setting lost:", why)
        assert not any("model" in (record or {}) for record in records) and len(set(game.sealed())) == 1
        assert any("recipe" in str(reason) or "programs and settings" in str(reason) for reason in why)


FEW_TARGET_DRAWS = """
_score_survivors = score_survivors
def score_survivors(*a, holdout_history=None, **k):
    return _score_survivors(*a, holdout_history=holdout_history[:49], **k)"""


def test_a_retrain_with_too_few_target_draws_trains_nothing(tmp_path, monkeypatch, caplog):
    """s919a: the clone's Step 3 gets 49 target draws (planted in the clone's worker while its Step 3 runs). The worker
    makes no target: the clone has no Step 5, no retrain goes live and the live model stays. Stand-in: Step 5's fit."""
    with loop(tmp_path, monkeypatch, draws=RETRAIN + 1, in_step3=FEW_TARGET_DRAWS) as game:
        with contextlib.suppress(AssertionError):
            game.play()
        records = [game.record(cycle) for cycle in game.cycles()]
        steps = game.steps()
        told = [line for line in caplog.text.splitlines()       # WATCHER's own line with the worker's words
                if "Step 3 reason" in line and "temporal_stability_mean is None with 49 target draws" in line]
        why = [d.get("launch", {}).get("reason") for d in game.decisions()]
        print("S919A few target draws:", steps, why, told)
        assert any("RETRAIN_REFUSED" in str(reason) and "the live model stays" in str(reason) for reason in why)
        assert (3, "clone") in steps and (5, "clone") not in steps and told
        assert not any("model" in (record or {}) for record in records) and len(set(game.sealed())) == 1
        assert not any((Path(clone["workspace"]) / ROWS).exists() for clone in game.clones)


def test_planted_fault_first_model_without_the_rule_is_refused(tmp_path, monkeypatch, capsys):
    """s911a's: the first model's record loses the setting on its way to the set-up that asks for it."""
    made = fit

    def forgets(folder, number):
        made(folder, number)
        path = (folder / MODEL).with_name(RECORD)
        side = json.loads(path.read_text())
        assert side["data_context"].pop("sequence_alignment") == RULE_RECORD
        path.write_text(json.dumps(side))

    monkeypatch.setitem(globals(), "fit", forgets)
    with pytest.raises(AssertionError, match="assert 2 == 0"):
        with loop(tmp_path, monkeypatch, draws=1):
            pass
    assert "must both have sequence_alignment practice" in capsys.readouterr().err


# ------------------------------------------------------------------ the setting off
def test_setting_off_on_two_sessions_counts_as_on_main(tmp_path, monkeypatch):
    """Runs in a tree with and without the package. S914A_OFF: a folder for the run's files, to be compared."""
    import test_practice_loop_item54 as t54
    with loop(tmp_path, monkeypatch, aligned=False) as game:
        assert game.play() == 0
        retrain(game)
        rows = game.seals()
        wrong = [1 for row in rows for seed, skip, number in zip(row["pool_seeds"], row["pool_skips"], row["pool"])
                 if number != Stream(seed).out(skip + row["target"]["combined_index"] + 1)]
        assert len(rows) == DRAWS * len(SIZES) and not wrong
        assert {row["target"]["session"] for row in rows} == {"midday", "evening"}
        assert not any("sequence_alignment" in row for row in json.loads((game.out / ROWS).read_text()))
        keep = os.environ.get("S914A_OFF")
        if keep:
            files, steps = t54.masked(game)
            files["first/" + ROWS] = (game.first / ROWS).read_text()
            files["votes_of_the_check"] = json.dumps(game.votes_of)
            Path(keep).write_text(json.dumps({"files": files, "steps": steps}))


# ------------------------------------------------------------------ the loop with the setting on, once for all tests below
# (they stand last: the loop stays set up until the file ends, and the tests above play their own)
@pytest.fixture(scope="module")
def played(tmp_path_factory):
    """The loop once, for all tests that only read what it left."""
    with pytest.MonkeyPatch.context() as monkeypatch, loop(tmp_path_factory.mktemp("on"), monkeypatch) as game:
        assert game.play() == 0
        yield game


def test_every_sealed_number_is_its_survivors_own(played):
    compared, wrong = wrong_seals(played)
    behind = [row for row in played.seals() if row["target"]["combined_index"] >= BEFORE + RETRAIN]
    print(f"S914A sealed numbers compared {compared}, different {len(wrong)}, "
          f"of them behind the retrain {sum(len(row['pool']) for row in behind)}; "
          f"survivors that end on misses {sum(s.last_row < s.first + s.size - 1 for s in played.survivors.values())} "
          f"of {len(played.survivors)}; left out of the pool of {SIZES[-1]}: {len(played.survivors) - SIZES[-1]}")
    assert compared == DRAWS * sum(SIZES) and not wrong
    assert {played.survivors[seed].mode for row in behind for seed in row["pool_seeds"]} == {"constant", "variable"}


def test_inputs_and_target_of_the_first_model_and_of_the_retrain(played):
    first = json.loads((played.first / MODEL).with_name(RECORD).read_text())
    live = json.loads((played.out / MODEL).with_name(RECORD).read_text())
    compared, wrong = 0, []
    splits = []
    for scored, side in ((played.first / ROWS, first), (played.out / ROWS, live)):
        split, end = (side["data_context"][name]["end_draw"] for name in ("training_window", "holdout_window"))
        splits.append((split, end))
        more = wrong_rows(played, scored, split, end - split)
        compared, wrong = compared + more[0], wrong + more[1]
    print(f"S914A inputs and targets compared {compared}, different {len(wrong)}; (split, end) {splits}")
    assert splits[1][1] == splits[0][1] + RETRAIN and [end - split for split, end in splits] == [HELD] * 2
    assert not wrong, wrong


def test_the_next_draw_is_the_next_day_of_the_session(played):
    PC = played.runner.PC
    last = date.fromisoformat(played.stream[BEFORE - 1]["date"])
    want = [((last + timedelta(days=i + 1)).isoformat(), "midday") for i in range(DRAWS)]
    assert {row["session"] for row in played.stream} == {"midday"}
    for size in SIZES:
        assert [PC.draw_key(r["target"]) for r in played.seals() if r["arm_id"] == f"step6_k{size}"] == want
    contexts = [json.loads((cycle / "context.json").read_text()) for cycle in played.cycles()]
    assert [PC.draw_key(c["target_draw"]) for c in contexts][:DRAWS] == want
    asked = [row["cmd"] for row in played.started if row["step"] == 6 and "--target-date" in row["cmd"]]
    assert [(c[c.index("--target-date") + 1], c[c.index("--target-session") + 1]) for c in asked] == want
    side = Path(played.ws.ledger).parent / "random_control"
    controls = [row for _, _, row, bad in PC.read_ledger(side / "sealed_pools.jsonl") if not bad]
    grades = [g for g in PC._read_grades(side / "pool_grades.jsonl") if g["state"].startswith("GRADED")]
    for size in SIZES:
        assert [PC.draw_key(r["target"]) for r in controls if r["arm_id"] == f"random_control_k{size}"] == want
    assert sorted(PC.draw_key(g["target"]) for g in grades) == sorted(want * len(SIZES))


def test_no_draw_is_lost_sealed_twice_or_graded_twice(played):
    PC = played.runner.PC
    keys = lambda rows: sorted((*PC.draw_key(r["target"]), r["arm_id"]) for r in rows)      # noqa: E731
    seals = keys(played.seals())
    grades = keys(g for g in PC._read_grades(played.ws.grades) if g["state"].startswith("GRADED"))
    released = [r for r in played.runner.k3._release_lines(played.paths["release"]) if r["phase"] == "released"]
    assert len(seals) == len(set(seals)) == DRAWS * len(SIZES) and seals == grades and len(released) == DRAWS


def test_the_retrain_went_live_whole_and_its_clone_has_the_setting(played):
    record = retrain(played)
    assert record["outcome"] == "completed" and record["check"]["verdict"] == "not refused"
    assert played.steps() == [(6, "live")] * RETRAIN + [(3, "clone"), (5, "clone"), (6, "live")] + [
        (6, "live")] * (DRAWS - RETRAIN)
    clone, = played.clones
    assert clone["source"] == str(played.out) and "practice" not in clone
    played.whole()
    live = json.loads((played.out / MODEL).with_name(RECORD).read_text())
    assert live["data_context"]["sequence_alignment"] == RULE_RECORD
    sealed = played.sealed()
    assert sealed[RETRAIN - 1] != sealed[RETRAIN] == record["sidecar"]["sha256"]
    assert set(sealed[RETRAIN:]) == {record["sidecar"]["sha256"]} and len(set(sealed[:RETRAIN])) == 1
    marker = json.loads((played.out / "loop_workspace.json").read_text())
    assert marker["practice"]["sequence_alignment"] == "practice"


def test_the_retrains_check_votes_by_the_rule(played):
    """Both models on the 300 held-back draws: the pool of 20, and the first place of every number among all survivors'
    votes, for the places that the model's own sealed order (300 survivors) names."""
    compared, wrong = 0, []
    order = {"live": played.seals()[1]["pool_seeds"], "new": played.seals()[-1]["pool_seeds"]}
    assert played.seals()[-1]["k_requested"] == SIZES[-1] == len(order["new"]) and sorted(played.votes_of) == ["live", "new"]
    for who, lines in played.votes_of.items():
        assert len(lines) == 300
        for line in lines:
            at = line["target"]["combined_index"]
            votes = [played.survivors[seed].own(at) for seed in order[who]]
            compared += 20
            wrong += [(who, at)] if line["pool"] != votes[:20] else []
            for place, number in enumerate(votes, 1):
                if number not in votes[:place - 1]:
                    compared += 1
                    wrong += [(who, at, number)] if line["value_scores"][number] != -place else []
    print(f"S914A votes of the retrain's check compared {compared}, different {len(wrong)}")
    assert not wrong


def test_every_played_draw_has_its_attribution(played):
    PC = played.runner.PC
    sealed = {row["record_sha256"]: row for row in played.seals()}
    cycles = played.cycles()[:DRAWS]
    assert [cycle.name for cycle in cycles if not (cycle / "attribution/record.json").exists()] == []
    for cycle in cycles:
        record, end = (json.loads((cycle / name).read_text()) for name in ("attribution/record.json", "cycle.json"))
        own = sealed[end["hand_on"]["record_sha256"]]
        assert record["checkpoint_sha256"] == own["w2_input"]["checkpoint_sha256"]
        table = np.load(cycle / "attribution/survivors.npz")
        assert table["seed"][np.argsort(table["rank"])][:20].tolist() == own["pool_seeds"]
    assert record["checkpoint_sha256"] == PC.sha256_file(played.out / MODEL)      # behind the retrain: the new one


def test_the_console_shows_the_setting_and_the_sealed_pool(played, tmp_path):
    described = tmp_path / "experiments.json"
    described.write_text(json.dumps({"experiments": [{
        "id": "s914a", "label": "made up", "class": "synthetic", "root": str(played.out.parent),
        "first": "first/diagnostics_outputs", "archive": "first/models/reinforcement/compare_models",
        "workspace": played.out.name, "planned_draws": DRAWS}]}))
    done = subprocess.run([sys.executable, "observation_console/ingest/import_practice.py", "--experiments", str(described),
                           "--out", str(tmp_path / "console"), "--rankings"], cwd=played.runner.REPO,
                          capture_output=True, text=True)
    print(done.stdout[-1500:], done.stderr[-1500:])
    assert done.returncode == 0
    folder = tmp_path / "console/practice/s914a"
    assert json.loads((folder / "progress.json").read_text())["sequence_alignment"] == "practice"
    draws = [json.loads(path.read_text()) for path in sorted(folder.glob("draw-*.json"))]
    assert len(draws) == DRAWS
    for draw, pool in zip(draws, [row["pool"] for row in played.seals() if row["k_requested"] == SIZES[-1]]):
        assert draw["ranking"]["status"] == "recorded", draw["ranking"]
        assert draw["ranking"]["order"][:len(set(pool))] == list(dict.fromkeys(pool))
        assert draw["ranking"]["survivors"] == SURVIVORS
    print(f"S914A console: setting shown, {len(draws)} rebuilt rankings begin with their sealed pool")


def step6_alone(game, folder, history, rows=None):
    """Step 6 at its command line in the practice's own folder, with the live model; what it says and whether it left a
    prediction. History and ledger stand in a folder of this test, and the loop's own prediction is put back."""
    folder.mkdir()
    (folder / "history.json").write_text(json.dumps(history))
    left, aside = game.out / "predictions/next_draw_prediction.json", folder / "aside.json"
    archive = set((game.out / "predictions/history").iterdir())
    left.rename(aside)
    target = (date.fromisoformat(history[BEFORE - 1]["date"]) + timedelta(days=1)).isoformat()
    try:
        done = subprocess.run([
            sys.executable, "prediction_generator.py", "--config", "reinforcement_engine_config.json", "--models-dir",
            "models/reinforcement", "--survivor-source", "scored", "--survivors-scored", str(rows or ROWS),
            "--lottery-history", str(folder / "history.json"), "--strict-inputs", "on", "--seal-pool-ledger",
            str(folder / "ledger.jsonl"), "--target-date", target, "--target-session", "midday"],
            cwd=game.out, capture_output=True, text=True)
        return done, left.exists(), (folder / "ledger.jsonl").exists()
    finally:
        for path in set((game.out / "predictions/history").iterdir()) - archive:
            path.unlink()
        aside.replace(left)


def test_step6_refuses_a_history_of_two_sessions(played, tmp_path):
    one = played.stream[:BEFORE]
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps(json.loads((played.out / ROWS).read_text()) + [12345]))
    for name, history, rows in (("two sessions", one + [dict(one[-1], session="evening", draw=7)], None),
                                ("a bare seed among the rows", one, bare)):
        done, prediction, seal = step6_alone(played, tmp_path / name.replace(" ", "_"), history, rows)
        said = [line for line in done.stderr.splitlines() if "REFUSED" in line]
        print(f"S914A Step 6, {name}: exit {done.returncode}, prediction {prediction}, seal {seal} |", *said[-1:])
        assert done.returncode != 0 and said and "Traceback" not in done.stderr and not prediction and not seal
        assert name != "two sessions" or "session" in said[-1]
    # The same call with the one session is taken, so it is the second session that was refused.
    done, prediction, seal = step6_alone(played, tmp_path / "one", one)
    assert done.returncode == 0 and prediction and seal, done.stderr[-800:]


if __name__ == "__main__":
    step3(sys.argv[1:])
