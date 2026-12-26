"""Chapter 14 in the loop: every finished practice cycle explains its own model, and only watches."""
import json
import shutil

import numpy as np

import test_practice_loop_item54 as practice
import test_watcher_loop_lane_a as lane

W = lane.WL()
PROGRAM = "scripts/diagnostics/loop_attribution.py"
DRAWS, SURVIVORS = 3, 320
RUNS = {"on": {}, "off": {"mode": "off"}, "fails": {}, "too slow": {"timeout_seconds": 1}}
BROKEN = {"fails": "import sys; sys.exit('made up fault')", "too slow": "import time; time.sleep(60)"}


def install_model(game):
    """In the place of Steps 3 and 5: rows with made-up features and a net with random weights."""
    import torch
    from models.feature_manifest import load_manifest, schema_hash
    from models.wrappers.neural_net_wrapper import SurvivorQualityNet

    rng, folder = np.random.default_rng(7), game.out / "made_up"
    torch.manual_seed(7)
    folder.mkdir()
    names = list(load_manifest()["versions"]["v1"]["trained_by_default"])
    X = rng.normal(size=(SURVIVORS, len(names))).astype(np.float32)
    rows = [{"seed": int(seed), "features": dict(zip(names, map(float, x)), skip_best=int(seed) % 4)}
            for seed, x in zip(rng.choice(2**31, SURVIVORS, replace=False), X)]
    X = np.array([[row["features"][name] for name in names] for row in rows], dtype=np.float32)
    scored, model = folder / "survivors_with_scores.json", folder / "best_model.pth"
    scored.write_text(json.dumps(rows))
    net = SurvivorQualityNet(len(names), [16], 0.0)
    torch.save({"state_dict": net.state_dict(), "feature_count": len(names), "hidden_layers": [16], "dropout": 0.0,
                "config": {}, "normalize_features": True, "scaler_mean": X.mean(0), "scaler_scale": X.std(0) + 1e-9,
                "y_mean": 0.2, "y_std": 0.01}, model)
    digest = game.runner.workspace.sha256_file
    (folder / "best_model.meta.json").write_text(json.dumps({
        "schema_version": "3.4.0", "model_type": "neural_net", "checkpoint_path": str(model),
        "checkpoint_format": "pth", "signal_quality": {"prediction_allowed": True},
        "feature_schema": {"feature_count": len(names), "feature_names": names,
                           "feature_schema_hash": schema_hash(names)},
        "data_context": {"training_input": {"rows": SURVIVORS, "file_sha256": digest(scored)}}}))
    W.checkpoint_from_step5(game.ws, "made_up", str(scored), str(folder), practice=True)


def seal(watcher, params):
    """In the place of Step 6: the votes of the survivors that the installed model ranks first."""
    import pool_contract as PC
    from holdout_quality import get_survivor_skip
    from models.inference_bundle import load_inference_bundle
    from survivor_scorer import SurvivorScorer

    bundle = load_inference_bundle(params["models_dir"])
    rows, history = json.loads(open(params["survivors_scored"]).read()), PC.load_rows(params["lottery_history"])
    order = np.argsort(bundle.predict(bundle.matrix([row["features"] for row in rows])))[::-1]
    scorer, records = SurvivorScorer(prng_type="java_lcg", mod=1000), []
    scored = PC.sha256_file(params["survivors_scored"])
    for k in params["seal_k"]:
        top = [rows[i] for i in order[:k]]
        skips = [get_survivor_skip(row["features"]) for row in top]
        records.append(PC.build_pool_record(
            arm_id=f"step6_k{k}", dataset_sha256=PC.sha256_file(params["lottery_history"]), history_rows=history,
            settings={"survivors_sha256": scored, "prng_type": "java_lcg", "mod": 1000},
            target_date=params["target_date"], target_session=params["target_session"], k_requested=k,
            abstain=False, abstain_reason=None, dataset_version_id=params["lottery_history"].split("/")[-1][:-5],
            pool=[int(scorer._generate_sequence(row["seed"], len(history) + 1, skip=skip)[-1])
                  for row, skip in zip(top, skips)],
            extra={"pool_seeds": [row["seed"] for row in top], "pool_skips": skips, "w2_input": {
                "training_input_binding": {"scored_file_sha256": scored}, "checkpoint_sha256": bundle.checkpoint_hash,
                "sidecar_sha256": PC.sha256_file(params["models_dir"] + "/best_model.meta.json")}}))
    return records


def check_records(game):
    """Each cycle's own record: every survivor's seed, rank and signed shares, and the model's sum."""
    PC = game.runner.PC
    sealed = {row["record_sha256"]: row for _, _, row, error in PC.read_ledger(game.ws.ledger) if not error}
    for i, cycle in enumerate(game.cycles()):
        folder = cycle / "attribution"
        record, end = (json.loads(path.read_text()) for path in (folder / "record.json", cycle / "cycle.json"))
        own = sealed[end["hand_on"]["record_sha256"]]
        table = np.load(folder / "survivors.npz")
        assert table["seed"][np.argsort(table["rank"])][:20].tolist() == own["pool_seeds"]
        assert sorted(table["rank"]) == list(range(1, SURVIVORS + 1))
        assert table["signed_share"].shape == (SURVIVORS, len(table["feature_names"]))
        assert np.allclose(np.abs(table["signed_share"]).sum(axis=1), 1) and (table["signed_share"] < 0).any()
        assert str(table["checkpoint_sha256"]) == record["checkpoint_sha256"] == own["w2_input"]["checkpoint_sha256"]
        assert record["generator"] == {"prng_type": "java_lcg", "mod": 1000}
        assert record["graded_draws"] == i and record["cycle_id"] == cycle.name
        assert record["outputs"] == {str(p.relative_to(folder)): PC.sha256_file(p) for p in folder.rglob("*")
                                     if p.is_file() and p.name != "record.json"}      # as it was written
    assert not (game.out / "data/attribution_work").exists()


def test_pools_grades_and_decisions_are_the_same_on_off_and_broken(tmp_path, monkeypatch, capsys):
    seen = {}
    for name, setting in RUNS.items():
        folder = tmp_path / name.replace(" ", "_")
        folder.mkdir()
        with monkeypatch.context() as scoped, practice.played(folder, scoped, DRAWS, approver="person") as game:
            scoped.setattr(lane.FakeWatcher, "_records", seal)
            install_model(game)
            game.policy(loop_attribution=setting)                   # {}: as it is shipped
            (game.out / PROGRAM).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(game.runner.REPO / PROGRAM, game.out / PROGRAM)
            if name in BROKEN:
                (game.out / PROGRAM).write_text(BROKEN[name])
            capsys.readouterr()
            assert game.run() == 0
            game.once(DRAWS)
            said = [line.split("attribution: ")[1] for line in capsys.readouterr().out.splitlines()
                    if "attribution: " in line]
            assert said == {"on": ["written"], "off": [], "fails": ["no report (exit 1: made up fault)"],
                            "too slow": ["no report (TimeoutExpired)"]}[name] * DRAWS
            if name == "on":
                check_records(game)
                # No practice request, as in a loop on other draws: nothing is started, read or said.
                other = W.LoopRunner(None, game.ws, out=lambda line: said.append(line))
                other._explain(str(game.cycles()[0]))
                assert len(said) == DRAWS
            PC = game.runner.PC
            files, steps = practice.masked(game)
            files = {path: text for path, text in files.items() if "/attribution/" not in path and path != PROGRAM}
            settings = json.loads(files["watcher_policies.json"])
            settings.pop("loop_attribution")                        # the one part in which the runs differ
            files["watcher_policies.json"] = settings
            seen[name] = {
                "pools": [json.dumps([row["target"], row["pool"], row["pool_seeds"]]).encode()
                          for _, _, row, _ in PC.read_ledger(game.ws.ledger)],
                "grades": [json.dumps([g["target"], g["state"], g.get("membership_hit")]).encode()
                           for g in PC._read_grades(game.ws.grades)],
                "decisions": [text for path, text in files.items() if path.endswith("/decision.json")],
                "files": files, "steps": steps}
    for name in RUNS:
        for what in ("pools", "grades", "decisions", "steps"):
            assert seen[name][what] == seen["off"][what] and seen[name][what], (name, what)
        assert sorted(seen[name]["files"]) == sorted(seen["off"]["files"]), name
        assert [p for p, text in seen[name]["files"].items() if text != seen["off"]["files"][p]] == [], name
