#!/usr/bin/env python3
"""l209a: the 000-999 map and the layer inspector on finished practice records: import, ranking, server and page.

Everything is made up, in a temporary folder: 320 survivors, a small net with random weights and five draws, whose pools are
sealed by the stand-in for Step 6 below (`install_model` and `seal` are those of tests/test_loop_attribution.py, copied so that
this file needs no other package; l216a). That one ranks by itself, so it checks the ranking program
(scripts/diagnostics/e2e_vote_harness.py), which runs for real on the processor. Draws 1 to 3 are released, draw 4
is graded but not released, draw 5 is only sealed.
Run: python3 -m pytest tests/test_console_map_practice.py -q
"""
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_console_o2_practice as practice  # noqa: E402
import pool_contract as PC  # noqa: E402

ip, serve, tv = practice.ip, practice.serve, practice.tv
FIRST, DRAWS = 40, 5                # draws before the first pool; pools
HOME, LISTS = "ws/loop_runs/checkpoint_import/", "ws/data/practice/made-up/"
SEALED = LISTS + "predictions/"
SURVIVORS = 320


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


class Base(practice.Base):
    @classmethod
    def setUpClass(cls):
        """One made-up run; each test works on its own copy."""
        cls.made = Path(ip.tempfile.mkdtemp(prefix="l209a_"))
        cls.addClassCleanup(shutil.rmtree, cls.made)
        game = types.SimpleNamespace(out=cls.made, runner=types.SimpleNamespace(
            workspace=types.SimpleNamespace(sha256_file=PC.sha256_file)))
        install_model(game)

    def lines(self, name, rows):
        self.put(SEALED + name, "".join(json.dumps(r) + "\n" for r in rows))

    def setUp(self):
        super().setUp()
        for name in os.listdir(self.made / "made_up"):
            os.makedirs(os.path.join(self.root, HOME), exist_ok=True)
            shutil.copy(self.made / "made_up" / name, os.path.join(self.root, HOME, name))
        meta = json.load(open(os.path.join(self.root, HOME, "best_model.meta.json")))
        meta["checkpoint_path"] = "best_model.pth"
        side = PC.sha256_file(self.put(HOME + "best_model.meta.json", meta))
        config = PC.sha256_file(self.put("ws/step6_config.json", {"prediction": {"pool_size": 300}}))
        draws = [{"date": self.draw(n)[0], "session": self.draw(n)[1], "draw": (n * 377) % 1000} for n in range(1, FIRST + DRAWS + 1)]
        self.sealed, self.grade, self.release, self.keys = [], [], [], []
        for i in range(DRAWS):
            now, target = draws[:FIRST + i], draws[FIRST + i]
            version = "daily3-made-up-%d" % i
            path = self.put(LISTS + version + ".json", now)
            self.keys.append((target["date"], target["session"]))
            rows = seal(None, {"models_dir": os.path.join(self.root, HOME), "survivors_scored": os.path.join(self.root, HOME, "survivors_with_scores.json"),
                                    "lottery_history": path, "seal_k": [20, 100, 300], "target_date": target["date"], "target_session": target["session"]})
            for r in rows:
                r["settings"]["sidecar_sha256"], r["w2_input"]["rows"], r["model_type"] = side, SURVIVORS, "neural_net"
                r["settings"]["survivor_source"] = "scored"             # the skip of each survivor (0 to 3) is its own skip_best
                self.sealed.append(self.signed(r))
            self.put("ws/predictions/history/predictions_%d.json" % i, {
                "predictions": rows[0]["pool"], "raw_scores": [1 - j / 64 for j in range(20)], "agent_metadata": {"inputs": [
                    {"role": "lottery_history", "hash": "sha256:" + PC.sha256_file(path)}, {"role": "step6_config", "hash": "sha256:" + config}]}})
            if i < 3:
                self.release.append({"phase": "released", "keys": [{"date": target["date"], "session": target["session"]}],
                                     "version_id": "daily3-made-up-%d" % (i + 1), "sha256": None})
        self.drawn = {k: d["draw"] for k, d in zip(self.keys, draws[FIRST:])}
        self.write()

    @staticmethod
    def signed(rec):
        rec["pool_sha256"], rec["k_distinct"] = PC.pool_sha256(rec["pool"]), len(set(rec["pool"]))
        rec["record_sha256"] = PC.record_sha256(rec)
        return rec

    def write(self):
        """The ledger, the grades of draws 1 to 4 and the releases of draws 1 to 3."""
        self.lines("sealed_pools.jsonl", self.sealed)
        rows = open(os.path.join(self.root, SEALED, "sealed_pools.jsonl"), "rb").read().splitlines()
        self.lines("pool_grades.jsonl", [
            {"schema": PC.SCHEMA_GRADE, "arm_id": r["arm_id"], "target": r["target"], "k_distinct": r["k_distinct"], "baseline_p": r["k_distinct"] / 1000,
             "state": "GRADED_HIT" if self.drawn[PC.draw_key(r["target"])] in r["pool"] else "GRADED_MISS", "ledger_line": n + 1,
             "line_sha256": hashlib.sha256(rows[n]).hexdigest(), "record_sha256": r["record_sha256"]} for n, r in enumerate(self.sealed[:12])])
        for r in self.release:
            r["sha256"] = PC.sha256_file(os.path.join(self.root, LISTS, r["version_id"] + ".json"))
        self.lines("release_record.jsonl", self.release)

    def run_import(self, code=0, rankings=False, **over):
        whole = ip.argparse.Namespace
        with mock.patch.object(ip.argparse, "Namespace", lambda **kw: whole(rankings=rankings, **kw)):
            return super().run_import(code, **over)

    def rows(self):
        return self.view()["progress"]["draws"]

    def record(self, i, kind="draw"):
        name = "draw-%s-%s" % self.keys[i] if kind == "draw" else i
        code, body = serve.practice_record(kind, "made_up", name)
        self.assertEqual((code, body["states"]), (200, ["ok"]), body.get("error"))
        return body

    def pools(self, i):
        return {k: self.sealed[3 * i + j]["pool"] for j, k in enumerate(("20", "100", "300"))}

    def page(self, *actions):
        routes = {"/api/o2/practice": serve.practice_view()}
        for path in glob.glob(os.path.join(self.out, "practice/made_up/*-*.json")):
            name = os.path.basename(path)[:-5]
            kind = name.split("-")[0]
            if kind in ("draw", "net"):
                routes["/api/o2/practice/%s/made_up/%s" % (kind, name)] = serve.practice_record(kind, "made_up", name)[1]
        out = tv._run_node_app("training.html", {k: {"status": 200, "body": json.dumps(serve._non_finite_to_none(v, "", set()))}
                                                 for k, v in routes.items()}, list(actions))
        html = out["finalHtml"][out["finalHtml"].index("The numbers 000 to 999"):]
        return html, re.sub(r"<[^>]+>", " ", html[:html.index("What the model leaned on")]), out["snapshots"]


class Open(Base):
    def test_a_draw_that_is_not_released_never_appears(self):
        before = self.snapshot()
        self.run_import(rankings=True)
        self.assertEqual(self.snapshot(), before)                       # nothing is written into the run
        self.assertEqual([("name" in r, "still open" in r.get("reason", "")) for r in self.rows()], [(True, False)] * 3 + [(False, True)] * 2)
        text = "".join(open(p).read() for p in glob.glob(os.path.join(self.out, "practice/made_up/*.json")))
        for i in (3, 4):
            self.assertEqual(serve.practice_record("draw", "made_up", "draw-%s-%s" % self.keys[i])[0], 404)
            for r in self.sealed[3 * i:3 * i + 3]:
                self.assertNotIn(r["record_sha256"], text)
                self.assertNotIn(json.dumps(r["pool"][:20])[1:-1].replace(" ", ""), re.sub(r"\s", "", text))
        self.release.append(dict(self.release[-1], keys=[dict(zip(("date", "session"), self.keys[3]))], version_id="daily3-made-up-4"))
        self.write()
        self.run_import()
        self.assertEqual(["name" in r for r in self.rows()], [True] * 4 + [False])   # released now, so it is there
        self.assertEqual(self.record(3)["record"]["drawn"]["value"], self.drawn[self.keys[3]])

    def test_a_drawn_number_that_contradicts_the_grade_is_named(self):
        self.drawn[self.keys[1]] = next(n for n in range(1000) if (n in self.pools(1)["300"]) != (self.drawn[self.keys[1]] in self.pools(1)["300"]))
        self.write()
        self.run_import()
        self.assertIn("does not agree with this draw's grades", self.rows()[1]["reason"])
        self.assertIn("name", self.rows()[0])


    def second_seal(self):
        """Draw 1's pool of 100, sealed again with other numbers and graded by the repository's own grader. Returns (the new line, its grade)."""
        folder = os.path.join(self.root, SEALED)
        self.lines("pool_grades.jsonl", [dict(json.loads(g), first_for_key=True) for g in open(folder + "pool_grades.jsonl").readlines()])
        ledger, grades = folder + "sealed_pools.jsonl", folder + "pool_grades.jsonl"
        again = json.loads(json.dumps(self.sealed[1]))
        drawn, was_hit = self.drawn[self.keys[0]], self.drawn[self.keys[0]] in again["pool"]
        again["pool"] = [(drawn + 1 + j) % 1000 for j in range(100)] if was_hit else [(drawn + j) % 1000 for j in range(100)]
        PC.append_sealed(ledger, [self.signed(again)])
        last = os.path.join(self.root, LISTS, "daily3-made-up-4.json")
        PC.grade_sealed_ledger(ledger, grades, {"sha256": PC.sha256_file(last), "version_id": "daily3-made-up-4"}, PC.load_rows(last),
                               search_dirs=[os.path.join(self.root, LISTS)], release_record=folder + "release_record.jsonl")
        line = len(self.sealed) + 1
        return line, [g for g in map(json.loads, open(grades)) if g.get("ledger_line") == line][-1]

    def test_a_second_seal_that_the_grader_refused_never_replaces_the_graded_pool(self):
        line, grade = self.second_seal()
        self.assertEqual((line, grade["state"]), (16, PC.SUPERSEDED))
        self.run_import()
        body, first = self.record(0), self.sealed[1]
        shown = body["record"]["pools"]["100"]
        self.assertEqual((shown["line"], shown["pool"], shown["hit"]), (2, first["pool"], self.drawn[self.keys[0]] in first["pool"]))
        self.assertEqual(body["landscape"]["members"]["100"], sorted(set(first["pool"])))

    def test_a_changed_ledger_line_is_named_as_such(self):
        path = os.path.join(self.root, SEALED, "sealed_pools.jsonl")
        rows = open(path).read().splitlines()
        rec = json.loads(rows[4])                                                  # draw 2, pool of 100
        rec["pool"][30], rec["pool"][31] = rec["pool"][31], rec["pool"][30]
        for changed in (rec, self.signed(dict(rec))):                              # as it is, and signed anew
            self.lines("sealed_pools.jsonl", [changed if n == 4 else json.loads(r) for n, r in enumerate(rows)])
            self.run_import()
            self.assertEqual(self.rows()[1]["reason"], "its sealed pool of 100: its ledger line does not match its grade")
            self.assertEqual(["still open" in r.get("reason", "") for r in self.rows()], [False] * 3 + [True] * 2)
        self.write()
        grades = os.path.join(self.root, SEALED, "pool_grades.jsonl")
        self.lines("pool_grades.jsonl", [json.loads(r) for n, r in enumerate(open(grades)) if n != 4])
        self.run_import()                                                          # released, and the grade itself is gone
        self.assertEqual(self.rows()[1]["reason"], "released, but its sealed pool of 100 has no hit or miss that counts")

    def test_a_pool_that_the_ledger_lost_is_named(self):
        path = os.path.join(self.root, SEALED, "sealed_pools.jsonl")
        rows = open(path).read().splitlines()
        self.put(SEALED + "sealed_pools.jsonl", "\n".join(rows[:5] + ["{"] + rows[6:]) + "\n")       # draw 2's pool of 300 is damaged
        self.run_import()
        self.assertEqual([r.get("missing_pools") for r in self.rows()], [None, [300], None, None, None])
        self.assertEqual(sorted(self.record(1)["record"]["pools"]), ["100", "20"])
        if tv.NODE:
            self.assertIn("the ledger has no sealed pool of 300, though a grade for it exists", self.page()[1])


class Ranked(Base):
    def test_the_ranking_equals_the_sealed_pools_and_only_the_flag_makes_it(self):
        said = self.run_import()
        self.assertIn("draws: 3 of 5 sealed ones, 0 with the ranking", said)
        plain = [self.record(i)["record"] for i in range(3)]
        self.assertIn("--rankings makes it", plain[0]["ranking"]["reason"])
        self.assertIn("3 with the ranking", self.run_import(rankings=True))
        for i in range(3):
            r, sealed = self.record(i)["record"], self.pools(i)
            self.assertEqual({k: v["pool"] for k, v in r["pools"].items()}, sealed)
            self.assertEqual(dict(r, ranking=0), dict(plain[i], ranking=0))        # only the missing part was filled
            order, votes = r["ranking"]["order"], r["ranking"]["votes"]
            for pool in sealed.values():
                self.assertEqual(order[:len(set(pool))], list(dict.fromkeys(pool)))
            self.assertEqual((r["ranking"]["kind"], sum(votes), len(set(order))), ("reconstructed", SURVIVORS, len(order)))
            self.assertTrue(all(votes[order.index(n)] >= sealed["300"].count(n) for n in set(sealed["300"])))
            self.assertEqual(r["raw_scores"]["value"], [1 - j / 64 for j in range(20)])
        kept = {p: open(p, "rb").read() for p in glob.glob(os.path.join(self.out, "practice/made_up/draw-*"))}
        with mock.patch.object(ip, "rankings", side_effect=AssertionError("made again")):
            self.run_import(rankings=True)
        self.run_import()
        self.assertEqual({p: open(p, "rb").read() for p in kept}, kept)

    def test_a_ranking_that_differs_from_the_sealed_pool_is_refused(self):
        rec = self.sealed[4]                                                       # draw 2, pool of 100: two votes change places
        at = next(j for j in range(20, 99) if rec["pool"][j] != rec["pool"][j + 1])
        rec["pool"][at], rec["pool"][at + 1] = rec["pool"][at + 1], rec["pool"][at]
        self.signed(rec)
        self.write()
        self.run_import(rankings=True)
        body = self.record(1)
        self.assertIn("does not begin with the sealed pool of 100", body["record"]["ranking"]["reason"])
        self.assertEqual([r.get("reconstructed") for r in self.rows()[:3]], [True, False, True])
        self.assertEqual(body["landscape"]["members"]["100"], sorted(set(rec["pool"])))
        self.assertEqual(sum(v is not None for v in body["landscape"]["values"]), len(set(self.pools(1)["300"])))

    def test_raw_scores_of_another_pool_are_not_shown(self):
        path = os.path.join(self.root, "ws/predictions/history/predictions_1.json")
        saved = json.load(open(path))
        saved["predictions"] = saved["predictions"][1:] + saved["predictions"][:1]      # draw 2: as many scores, another pool
        self.put("ws/predictions/history/predictions_1.json", saved)
        self.run_import()
        self.assertEqual([self.record(i)["record"]["raw_scores"]["status"] for i in range(3)], ["recorded", "not_recorded", "recorded"])
        if tv.NODE:
            best = self.pools(1)["20"][0]
            said = self.page({"type": "select_record", "id": "practice-map-made_up", "index": "draw-%s-%s" % self.keys[1], "name": "x"},
                             {"type": "click_cell", "index": best, "name": "best"})[2]
            self.assertIn("raw score not recorded: no saved prediction holds this pool's scores", said["best"])

    def test_files_with_other_sums_are_not_used(self):
        self.put("ws/step6_config.json", {"prediction": {"pool_size": 299}})
        self.run_import(rankings=True)
        self.assertIn("settings file that this draw names is not", self.record(0)["record"]["ranking"]["reason"])
        self.put(HOME + "survivors_with_scores.json", [])
        self.run_import(rankings=True)
        self.assertIn("survivor file that this draw names is not", self.record(0)["record"]["ranking"]["reason"])

    def test_the_cache_limit_holds(self):
        with mock.patch.object(ip, "MAX_FILES", 5 + 1 + 1):                       # first.json and one more
            self.run_import()
        self.assertEqual(["name" in r for r in self.rows()], [True, False, False, False, False])
        self.assertIn("no room left", self.rows()[1]["reason"])


class Outline(Base):
    def test_membership_comes_from_the_sealed_pool(self):
        self.run_import(rankings=True)
        body = self.record(2)
        for k, pool in self.pools(2).items():
            self.assertEqual(body["landscape"]["members"][k], sorted(set(pool)))
        rec = body["record"]
        rec["ranking"]["order"][0], rec["ranking"]["order"][700 % len(rec["ranking"]["order"])] = \
            rec["ranking"]["order"][700 % len(rec["ranking"]["order"])], rec["ranking"]["order"][0]
        with self.assertRaises(serve.Unreadable):                                   # a ranking never overrules the sealed pool
            serve._practice_landscape(rec)
        rec["ranking"] = {"status": "not_recorded", "reason": "x"}
        self.assertEqual(serve._practice_landscape(rec)["members"], body["landscape"]["members"])

    @unittest.skipUnless(tv.NODE, "node not available in this environment")
    def test_the_page(self):
        self.run_import(rankings=True)
        pools, drawn = self.pools(0), self.drawn[self.keys[0]]
        choose = {"type": "select_record", "id": "practice-map-made_up", "index": "draw-%s-%s" % self.keys[0], "name": "x"}
        size = {"type": "select_record", "id": "practice-map-k-made_up", "index": "100", "name": "y"}
        best = pools["20"][0]
        nobody = next(n for n in range(1000) if n not in self.record(0)["record"]["ranking"]["order"] and n != drawn)
        html, text, said = self.page(choose, size, *({"type": "click_cell", "index": n, "name": str(n)} for n in (best, nobody, drawn)))
        self.assertEqual(html.count("heat-cell pool-member"), len(set(pools["100"])))
        self.assertIn("number %03d; rank 1 (reconstructed); votes " % best, said[str(best)])
        self.assertIn("raw score 1; in the sealed pool of 20, 100, 300", said[str(best)])
        self.assertRegex(said[str(nobody)], r"shared by the \d+ numbers that no survivor named \(reconstructed\); votes 0 of 320.*in no sealed pool; not drawn")
        self.assertIn("this number was drawn", said[str(drawn)])
        for words in ("Reconstructed:", "probability calibration pending", "documented alignment discrepancy", "still open", "of the sealed pool of 100",
                      "Places after the sealed pool of 300 have no sealed record to compare with"):
            self.assertIn(words, text)
        # no estimate is called a probability: the word stands only in these three sentences
        for words in ("probability calibration pending", "it is not a probability", "probability of at least this many hits at the reference rate"):
            text = text.replace(words, "")
        for words in ("probability", "unreadable", "SYNTHETIC practice pool"):
            self.assertNotIn(words, text)
        self.assertNotIn("draw-%s-%s" % self.keys[4], html)


class Inside(Base):
    def test_the_net_of_a_training_and_what_is_not_saved(self):
        stage = "learn/s5/cmp-neural_net/"
        shutil.copytree(os.path.join(self.root, HOME), os.path.join(self.root, stage))
        self.put(stage + "neural_net_diagnostics.json", practice.report("neural_net"))
        self.retrain("a1", 4)
        self.state()
        self.run_import()
        rec = self.record("net-first", "net")["record"]
        self.assertEqual([layer["width"] for layer in rec["topology"]["layers"]][1:], [16, 1])
        self.assertEqual(rec["checkpoint_sha256"], self.sealed[0]["w2_input"]["checkpoint_sha256"])
        self.assertEqual(rec["topology"]["layers"][1]["weights"]["count"], 16 * rec["topology"]["layers"][0]["width"])
        self.assertEqual([("name" in n, n["training"]) for n in self.view()["progress"]["nets"]], [(True, "first"), (False, "retrain-a1")])
        if tv.NODE:
            _html, text, _said = self.page()
            for words in ("The best score had catboost, not this net", "This net is the live model", "Activations: not recorded. Gradients for each epoch: not recorded",
                          "Selected layer: Hidden 1", "neural_net, from the first training", "retrain 1: not recorded: no stage folder"):
                self.assertIn(words, text)
            self.assertNotIn("This record has faults", text)
        first = open(os.path.join(self.out, "practice/made_up/net-first.json"), "rb").read()
        with open(os.path.join(self.root, stage, "best_model.pth"), "ab") as fh:
            fh.write(b"x")
        self.run_import()                                                           # an earlier record stays
        self.assertEqual(open(os.path.join(self.out, "practice/made_up/net-first.json"), "rb").read(), first)

    @unittest.skipUnless(tv.NODE, "node not available in this environment")
    def test_the_net_does_not_deny_a_history_that_the_training_has(self):
        """l232a: with the full recording the page names its place; an invalid one is named with its reason."""
        import test_training_curves as tc
        stage = "learn/s5/cmp-neural_net/"
        shutil.copytree(os.path.join(self.root, HOME), os.path.join(self.root, stage))
        for block, words in ((tc.made_up_curves(5).block(), "What each layer did during the training was recorded: open neural_net under"),
                             ({"schema": "x"}, "The full recording of the training is not shown (invalid). Reason: ")):
            self.put(stage + "neural_net_diagnostics.json", practice.report("neural_net", training_curves=block))
            shutil.rmtree(self.out, ignore_errors=True)
            self.run_import()
            _html, text, _said = self.page()
            self.assertIn(words, text)
            self.assertNotIn("Gradients for each epoch: not recorded", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
