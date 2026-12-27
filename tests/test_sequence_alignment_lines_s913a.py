"""Correction 2 (sequence_alignment, practice only): for each line of the package where a planted fault went unnoticed
(s913a), the smallest test that sees it. It uses the made-up world of test_sequence_alignment_s909a.py. No training, no
real file."""
import copy, hashlib, json, sys, types
from pathlib import Path
import numpy as np
import pytest
from test_sequence_alignment_s909a import ROOT, SPLIT, HOLD, attach, make_world, make_workspace, step3, world  # noqa: F401


def block(file, start, end, **names):
    """Runs the program's own lines from `start` up to `end`, as the package's test_step5_refuses_rows_without_place does."""
    import textwrap
    text = (ROOT / file).read_text()
    a = text.rindex("\n", 0, text.index(start)) + 1
    exec("def go():\n" + textwrap.indent(textwrap.dedent(text[a:text.index(end, a)]), "    ") + "\nresult = go()", names)
    return names["result"]


def test_retrain_check(world, monkeypatch):
    from agents import retrain_check as RC
    record = RC._live_record(world.ws, {})
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"data_context": {"retrain_recipe": "a"}}))          # made without the setting
    with pytest.raises(ValueError, match="sequence_alignment"):
        RC._live_seen(world.ws, {}, [], 0, "b")


def test_retrain_swap(world, monkeypatch):
    from agents import retrain_swap as RS
    for item in ROOT.iterdir():
        if item.name != "data" and not (world.ws / item.name).exists():
            (world.ws / item.name).symlink_to(item)
    step2 = {"pin_digest": "a" * 64, "survivors_npz_sha256": "b" * 64}
    seen, real = [], RS.sha256_file
    monkeypatch.setattr(RS, "sha256_file", lambda path: seen.append(Path(path).name) or real(path))
    aligned = RS.recipe_of(world.ws, step2, {})
    assert "sequence_alignment.py" in seen                                # the rule's program is part of the recipe
    marker = world.ws / "loop_workspace.json"
    marker.write_text(marker.read_text().replace('"sequence_alignment": "practice"', '"sequence_alignment": "off"'))
    assert aligned and aligned != RS.recipe_of(world.ws, step2, {})


def test_watcher_loop(world):
    from agents.watcher_loop import aligned_workspace
    marker = world.ws / "loop_workspace.json"
    data = json.loads(marker.read_text())
    data["stream"]["watch_pointer"] = str(world.ws / "data/daily3_current.json")       # not the practice stream's
    marker.write_text(json.dumps(data))
    assert aligned_workspace(world.ws) is None


def test_full_scoring_worker(world):
    import full_scoring_worker as FSW
    from survivor_scorer import SurvivorScorer

    class Fails(SurvivorScorer):
        def extract_ml_features_batch(self, *a, **k):
            raise RuntimeError("made to fail")
    rows = attach(world)
    with pytest.raises(RuntimeError, match="made to fail"):
        FSW.score_survivors([r["seed"] for r in rows], world.draws[:SPLIT], survivor_metadata={r["seed"]: r for r in rows},
                            holdout_history=world.draws[SPLIT:SPLIT + HOLD], scorer_class=Fails)


def test_generate_step3(world, monkeypatch):
    import generate_step3_scoring_jobs as G
    monkeypatch.chdir(world.ws)
    for name, what in (("s.json", world.rows), ("t.json", world.draws[:SPLIT]), ("h.json", world.draws[SPLIT:SPLIT + HOLD])):
        Path(name).write_text(json.dumps(what))
    G.generate_jobs("s.json", "t.json", "h.json", None, remote_base_path=str(world.ws))
    chunks = [json.loads(p.read_text()) for p in world.ws.rglob("*chunk*.json")]
    assert chunks and all("sequence_alignment" in row for chunk in chunks for row in chunk)


def test_meta_optimizer():
    optimizer = types.SimpleNamespace(data_context={})
    block("meta_prediction_optimizer_anti_overfit.py", "    if _i26:\n",
          "    # [grading fix 5, attack-3 B2]", _i26=None, _aligned_rule="r", optimizer=optimizer)
    assert optimizer.data_context["sequence_alignment"]["rule"] == "r"


def test_prediction_generator(world, monkeypatch, capsys):
    """Step 6 at its own main, WITHOUT sealing: a history of two sessions and rows with a place, no prediction."""
    import prediction_generator as PG
    monkeypatch.chdir(world.ws)
    rows = json.loads((world.ws / "data/practice/s909/version.json").read_text())[:SPLIT + HOLD]
    scored = step3(world, attach(world))[0]
    said = []
    for name, value in (("rows.json", scored), ("settings.json", {})):
        Path(name).write_text(json.dumps(value))
    for session in ("midday", "evening"):
        Path("history.json").write_text(json.dumps(rows[:-1] + [dict(rows[-1], session=session)]))
        monkeypatch.setattr(sys, "argv", ["prediction_generator.py", "--survivor-source", "scored", "--survivors-scored",
                                          "rows.json", "--lottery-history", "history.json", "--config", "settings.json"])
        capsys.readouterr()
        assert PG.main() == 1
        said.append(capsys.readouterr().err)
    assert "model sidecar" in said[0] and "the history holds ['evening', 'midday']" in said[1]


def test_step6_rows_and_the_models_record(world, monkeypatch, capsys):
    """Step 6 at its own main: rows with a place and a model whose record does not name the rule. Refused by main, before
    the vote is asked for; the generator and the binding of the rows are stand-ins."""
    import prediction_generator as PG

    class Generator:
        model, _signal_gate_blocked, _consumed_checkpoint, model_meta_sha256 = None, False, ("m", "s"), "s"
        model_meta = {"data_context": {"training_window": {"end_draw": SPLIT}}}

        def __init__(self, config, logger):
            pass

        def generate_predictions(self, *a, **k):
            raise AssertionError("the vote was asked for")

    monkeypatch.chdir(world.ws)
    monkeypatch.setattr(PG, "PredictionGenerator", Generator)
    monkeypatch.setattr(PG, "_w2_input_identity", lambda *a, **k: {"training_input_binding": {"scored_file_sha256": "s"}})
    rows = json.loads((world.ws / "data/practice/s909/version.json").read_text())[:SPLIT + HOLD]
    for name, value in (("rows.json", step3(world, attach(world))[0]), ("history.json", rows), ("settings.json", {}),
                        ("models/reinforcement/best_model.meta.json", Generator.model_meta)):
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).write_text(json.dumps(value))
    monkeypatch.setattr(sys, "argv", ["prediction_generator.py", "--survivor-source", "scored", "--survivors-scored",
                                      "rows.json", "--lottery-history", "history.json", "--config", "settings.json"])
    assert PG.main() == 1
    assert "does not name its rule" in capsys.readouterr().err


def test_miss_report(world, monkeypatch):
    from scripts.diagnostics import e2e_miss_report as M
    harness = types.SimpleNamespace(parse_args=lambda a: types.SimpleNamespace(survivors="s"),
                                    load_survivor_rows=lambda p: attach(world))
    monkeypatch.chdir(world.ws)
    with pytest.raises(M.MissReportError, match="sequence_alignment"):
        M.rebuild_ranking(harness, None, {"argv": ["x"], "cwd": str(world.ws)})


def test_step5_ranker(world, tmp_path):
    from scripts.diagnostics import e2e_step5_ranker as R
    file = lambda n, x: (tmp_path / n).write_text(json.dumps(x)) and str(tmp_path / n)     # noqa: E731
    y = file("y.json", [1, 2])
    with pytest.raises(SystemExit, match="sequence_alignment"):
        R.main(["--survivors", file("s.json", attach(world)), "--label-history", y, "--label-start", "0",
                "--expect-label-sha256", hashlib.sha256(Path(y).read_bytes()).hexdigest(), "--sidecar-template",
                file("m.json", {"feature_schema": {"feature_names": []}}), "--pg-config", y,
                "--objective", sorted(R.OBJECTIVES)[0], "--out-dir", str(tmp_path / "out")])


def test_vote_harness(world):
    info, rows = {}, attach(world)
    block("scripts/diagnostics/e2e_vote_harness.py", "skips = {}\n    for r in survivors:  # the skip", "    arm_id = args.arm_id",
          survivors=rows, arm_info=info, config=types.SimpleNamespace(default_skip=0),
          gen=types.SimpleNamespace(_get_survivor_skip=lambda r, d: 99))
    assert "99" not in info["effective_skip_counts"]


def test_play_once(tmp_path):
    import shutil
    import test_play_once as P
    programs = tmp_path / "source-play/programs"            # what its stand-in for `git clone` puts into the play's folder
    for folder in ("agents", "integration", "miner", "models", "utils"):
        shutil.copytree(ROOT / folder, programs / folder, ignore=shutil.ignore_patterns("__pycache__"))
    (programs / "miner/__init__.py").write_text("")         # main's own loads the worker, here a stand-in that never ends
    for path in ROOT.glob("*.py"):                          # what they import; the stand-ins are written over these
        shutil.copyfile(path, programs / path.name)
    proc, play = P.run(tmp_path, options=("--sequence-alignment", "practice"))
    assert proc.returncode == 0, proc.stderr
    marker, = play.rglob("loop_workspace.json")
    assert json.loads(marker.read_text())["practice"]["sequence_alignment"] == "practice"


def test_random_control(monkeypatch):
    from scripts.practice import random_control as C
    rows = [{"date": "2021-06-01", "session": "midday", "draw": 1}]
    monkeypatch.setattr(C, "resolve_pointer", lambda p: types.SimpleNamespace(path="", sha256=""))
    monkeypatch.setattr(C.PC, "load_rows", lambda p: rows)
    monkeypatch.setattr(C.PC, "OutcomeKnown", lambda p: types.SimpleNamespace(error=None, known=lambda key: True))
    ws = types.SimpleNamespace(watch_pointer="", known_log="", marker={"practice": {"sequence_alignment": "practice"}})
    with pytest.raises(SystemExit, match="^2021-06-02 midday"):
        C.seal(ws, None, "x")


def test_run_practice_loop(tmp_path, monkeypatch, capsys):
    import test_practice_loop_item54 as L
    real = L.entry()
    main = real.main
    monkeypatch.setattr(real, "main", lambda argv: main([*argv, "--sequence-alignment", "practice"]))
    with L.practice_setup(real, tmp_path, monkeypatch, expected_setup=2, calendar={"n_days": 23, "sessions": ["midday"]}):  # its first model is made without it
        pass
    assert "must both have sequence_alignment" in "".join(capsys.readouterr())


def test_survivor_scorer(world):
    from survivor_scorer import SurvivorScorer
    draws = world.draws[:SPLIT]
    row = SurvivorScorer(prng_type="java_lcg", mod=1000).extract_ml_features_batch([5], draws, own_outputs=np.array([draws]))[0]
    assert row["exact_matches"] == len(draws)                                        # its outputs are these very draws


def test_x_scorer_target(world):
    from survivor_scorer import SurvivorScorer
    draws = world.draws[:SPLIT]
    row = SurvivorScorer(prng_type="java_lcg", mod=1000).extract_ml_features(5, draws, own_outputs=np.array(draws))
    assert row["exact_matches"] == len(draws)


def test_sequence_alignment(world):
    world.draws = [(d + 1) % 1000 for d in world.draws]                              # not the stream's draws any more
    with pytest.raises(ValueError, match="not the first draws"):
        attach(world)


def test_step1_screen(world):
    import utils.step1_screen as S1
    owner, = [c for c in vars(S1).values() if isinstance(c, type) and "_skips" in vars(c)]
    with pytest.raises(S1.Step1ScreenError, match="sequence_alignment"):
        owner._skips(types.SimpleNamespace(settings={"default_skip": 0}), attach(world))
