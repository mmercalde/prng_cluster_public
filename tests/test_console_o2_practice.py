#!/usr/bin/env python3
"""l191a: the practice import (observation_console/ingest/import_practice.py), its route, its page section and its copy.

Every source tree here is made up, in a temporary folder. No network, no card, no training.
Run: python3 -m pytest tests/test_console_o2_practice.py -q
"""
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

TESTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TESTS)
sys.path.insert(0, TESTS)
import test_console_o2_serve as ts  # noqa: E402
import test_console_o2_view as tv  # noqa: E402

serve = ts.serve
sys.path.insert(0, os.path.join(ROOT, "observation_console", "ingest"))
import import_practice as ip  # noqa: E402

FAMILIES = ip.o2v.FAMILIES
RUNBOOK = os.path.join(ROOT, "docs/drafts/console_o2_20261211/RUNBOOK_SER8_CACHE_l191a.md")


def report(family, rounds=20, saved=10, **more):
    rows = [{"round": r, "train_loss": 1.0 / (r + 1), "val_loss": 1.0 / (r + 1) + 0.25} for r in range(rounds - saved, rounds)]
    top = [{"feature": "col_%s" % c, "importance": 0.5} for c in "abc"]
    return dict({"model_type": family, "diagnostics_run_id": "run", "round_data_sample": rows,
                 "training_summary": {"rounds_captured": rounds, "final_train_loss": 0.05, "final_val_loss": 0.3,
                                      "overfit_gap": 0.25},
                 "diagnosis": {"severity": "critical", "issues": ["Severe overfitting"], "suggested_fixes": []},
                 "model_specific": {"feature_importance": {"top_10": top, "importance_kind": "gain"}}}, **more)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="l191a_")
        self.addCleanup(self.clean)
        self.root, self.out = os.path.join(self.tmp, "run"), os.path.join(self.tmp, "build")
        self.decisions = {}
        self.training("learn")
        self.grades(1, 14)
        self.addCleanup(setattr, serve, "O2_CACHE_DIR", serve.O2_CACHE_DIR)
        serve.O2_CACHE_DIR = self.out

    def clean(self):
        for d, _dirs, _files in os.walk(self.tmp):
            os.chmod(d, 0o755)
        shutil.rmtree(self.tmp)

    def put(self, rel, value):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(value if isinstance(value, str) else json.dumps(value))
        return path

    def training(self, folder, leave=()):
        models = {f: {"returncode": 0, "score_best_effort": -0.01} for f in FAMILIES if f not in leave}
        body = {"run_id": "S88_1", "models": models, "winner_best_effort": {"model_type": "catboost"}}
        self.put(folder + "/compare_models_summary_S88_1.json", body)
        self.put(folder + "/compare_models_summary_latest.json", dict(body, diagnostics_run_id="run"))
        for f in FAMILIES:
            self.put("%s/%s_diagnostics.json" % (folder, f), report(f))

    @staticmethod
    def draw(n):
        return "2024-01-%02d" % ((n + 1) // 2), "midday" if n % 2 else "evening"

    def grades(self, first, last, tail="", distinct=None):
        text = ""
        for n in range(first, last + 1):
            date, session = self.draw(n)
            for k in (20, 100, 300):
                hit = k == 300 and n % 2 == 0
                own = (distinct or {}).get(k, k)
                text += json.dumps({"arm_id": "step6_k%d" % k, "baseline_p": own / 1000.0, "k_distinct": own,
                                    "state": "GRADED_HIT" if hit else "GRADED_MISS", "ledger_line": n * 1000 + k,
                                    "target": {"date": date, "session": session}}) + "\n"
        self.put("ws/data/practice/made-up/predictions/pool_grades.jsonl", text + tail)

    def retrain(self, rid, n, outcome="completed", new=88, **launch):
        good = new >= 75
        check = {"verdict": "not refused" if good else "refused: broken", "reason": "floor 75", "held_back_draws": 300,
                 "totals": {str(k): {"challenger_hits": new, "incumbent_hits": 90, "denominator": 300} for k in (20, 100, 300)}}
        body = {"outcome": outcome, "reason": None if good else "RETRAIN_REFUSED: broken", "time_utc": "2024-02-%02dT00:00:00+00:00" % n,
                "check": check}
        self.decisions[rid] = {"approval_id": rid, "outcome": "approved", "reason": "ELIGIBLE", "approver": "watcher",
                               "request_id": "req_" + rid, "evidence": {"draw_id": "%s:%s" % self.draw(n)}, "launch": dict(body, **launch)}
        self.training("ws/%s/training-%s" % (ip.STORE, rid))
        self.journal(rid, "CLONE", "CHECK", *(("PROMOTING", "PROMOTED", "REMOVED", "STEP6") if good else ("REMOVED",)))

    def journal(self, rid, *events):
        self.put("ws/%s/swap-%s.jsonl" % (ip.STORE, rid), "".join(json.dumps({"event": e}) + "\n" for e in events))

    def state(self, **spoil):
        body = {"schema": 2, "decisions": self.decisions}
        self.put("ws/%s/state.json" % ip.STORE, dict(body, payload_sha256=ip.digest(body), **spoil))

    def run_import(self, code=0, **over):
        exp = dict({"id": "made_up", "label": "Made up", "class": "synthetic", "root": self.root, "first": "learn",
                    "workspace": "ws", "planned_draws": 300}, **over)
        path = os.path.join(self.tmp, "experiments.json")
        with open(path, "w") as fh:
            json.dump({"experiments": [exp]}, fh)
        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            self.assertEqual(ip.run(ip.argparse.Namespace(experiments=path, out=self.out)), code)
        return said.getvalue()

    def view(self):
        view = serve.practice_view()
        self.assertEqual(view["excluded"], [])
        return view["experiments"][0]

    def snapshot(self):
        out = {}
        for d, _dirs, files in os.walk(self.root):
            for p in [d] + [os.path.join(d, f) for f in files]:
                s = os.stat(p)
                out[p] = (s.st_mtime_ns, s.st_ctime_ns, s.st_size, s.st_mode,
                          hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else sorted(os.listdir(p)))
        return out

    HISTORY = "/api/o2/practice/first/made_up/first"

    def histories(self, name):
        with open(os.path.join(self.out, "practice", "made_up", name), "rb") as fh:
            data = fh.read()
        self.assertLessEqual(len(data), ip.o2v.RECORD_MAX_BYTES)
        return {f["family"]: f.get("training_history") for f in json.loads(data)["training"]["families"]}


class Import(Base):
    def test_a_repeated_import_adds_the_new_retrain_and_leaves_the_earlier_bytes(self):
        self.retrain("a1", 2)
        self.state()
        self.run_import()
        folder = os.path.join(self.out, "practice", "made_up")
        before = {n: open(os.path.join(folder, n), "rb").read() for n in ("first.json", "retrain-a1.json")}
        self.retrain("b2", 9, outcome="failed", new=74)
        self.state()
        self.run_import()
        for n, data in before.items():
            self.assertEqual(open(os.path.join(folder, n), "rb").read(), data)
        x = self.view()
        self.assertEqual([(r["id"], r["answer"], r["hits"]["300"]["new"]) for r in x["retrains"]],
                         [("a1", "accepted", 88), ("b2", "refused", 74)])
        self.assertEqual([r["after_draw"] for r in x["progress"]["retrains"]], [2, 9])
        shutil.rmtree(os.path.join(self.root, "learn"))           # an earlier record stays when its source is gone
        self.run_import()
        self.assertEqual(open(os.path.join(folder, "first.json"), "rb").read(), before["first.json"])

    def test_the_source_is_untouched_writable_and_read_only(self):
        self.retrain("a1", 2)
        self.state()
        for mode in (None, 0o555):
            if mode:
                for d, _dirs, files in os.walk(self.root, topdown=False):
                    for f in files:
                        os.chmod(os.path.join(d, f), 0o444)
                    os.chmod(d, mode)
            before = self.snapshot()
            self.run_import()
            self.assertEqual(self.snapshot(), before)

    def test_an_unfinished_first_training_is_left_out_by_name(self):
        path = "learn/compare_models_summary_S88_1.json"
        whole = json.load(open(os.path.join(self.root, path)))
        for spoil, words in ((json.dumps(whole)[:80], "half written"), (dict(whole, incomplete="after xgboost"), "not finished"),
                             (dict(whole, models={f: whole["models"][f] for f in FAMILIES[:3]}), "no outcome of xgboost")):
            self.put(path, spoil)
            self.run_import()
            x = self.view()
            self.assertIsNone(x["first"])
            self.assertEqual(x["progress"]["left_out"][0]["what"], "first training")
            self.assertIn(words, x["progress"]["left_out"][0]["reason"])

    def test_a_missing_or_foreign_report_costs_that_family_only(self):
        os.remove(os.path.join(self.root, "learn/catboost_diagnostics.json"))
        self.put("learn/lightgbm_diagnostics.json", report("lightgbm", diagnostics_run_id="another"))
        stage = "learn/made_run/cmp-neural_net/"
        self.put(stage + "neural_net_diagnostics.json", report("neural_net", rounds=10))
        self.put(stage + "identity.json", {"report_sha256": "0" * 64})
        self.run_import()
        fam = {f["family"]: f for f in self.view()["first"]["training"]["families"]}
        for name, words in (("catboost", "No such file"), ("lightgbm", "belongs to run another"), ("neural_net", "not the report")):
            self.assertEqual(fam[name]["report"]["status"], "not_recorded")
            self.assertIn(words, fam[name]["report"]["reason"])
            self.assertEqual(fam[name]["score"]["value"], -0.01)
        self.assertEqual(fam["xgboost"]["curve"], {"saved": 10, "stride": 1, "of": 20})
        self.assertEqual(fam["xgboost"]["checkpoint"]["status"], "not_recorded")

    def with_history(self, folder, rounds=20):
        """The reports of all four families of one training get their full history, as training_diagnostics.py writes it."""
        import test_training_curves as tc
        for f in FAMILIES:
            if f == "neural_net":
                block = tc.made_up_curves(rounds).block()
            else:
                curves = tc.td.TrainingCurves()
                curves.tree_rounds({"rounds": range(20), "train": [0.5] * 20, "val": [0.6] * 20, "rounds_run": 20, "stride": 1})
                block = curves.block()
            self.put("%s/%s_diagnostics.json" % (folder, f), report(f, training_curves=block))

    def test_the_full_history_is_in_both_records(self):
        """X-B128C-CURVES R1 Q1: the first training and the retrain."""
        self.retrain("a1", 2)
        self.with_history("learn")
        self.with_history("ws/%s/training-a1" % ip.STORE)
        self.put("learn/xgboost_diagnostics.json", report("xgboost", diagnostics_run_id="another", training_curves={}))
        self.state()
        self.run_import()
        for name in ("first.json", "retrain-a1.json"):
            for family, h in self.histories(name).items():
                if (name, family) == ("first.json", "xgboost"):
                    self.assertIsNone(h)                        # another run's report gives no history either
                    continue
                self.assertEqual((h["status"], h["round"], h["every_round"]), ("recorded", list(range(20)), True))
                self.assertEqual("layers" in h, family == "neural_net")
        self.assertEqual(len(self.view()["retrains"]), 1)

    def test_a_history_that_is_too_large_costs_only_itself(self):
        self.retrain("a1", 2)
        self.with_history("ws/%s/training-a1" % ip.STORE, rounds=60)
        self.state()
        self.run_import()
        whole = os.path.getsize(os.path.join(self.out, "practice", "made_up", "retrain-a1.json"))
        shutil.rmtree(self.out)
        old, ip.o2v.RECORD_MAX_BYTES = ip.o2v.RECORD_MAX_BYTES, whole - 1
        self.addCleanup(setattr, ip.o2v, "RECORD_MAX_BYTES", old)
        self.run_import()
        h = self.histories("retrain-a1.json")
        self.assertEqual(h["neural_net"]["status"], "invalid")
        self.assertIn("does not stay under the record limit of %d bytes" % (whole - 1), h["neural_net"]["reason"])
        self.assertEqual({h[f]["status"] for f in FAMILIES if f != "neural_net"}, {"recorded"})
        fam = self.view()["retrains"][0]["training"]["families"]
        self.assertTrue(all(f["measurements"] for f in fam))

    def test_a_record_imported_without_a_history_stays_as_it_is(self):
        self.run_import()
        path = os.path.join(self.out, "practice", "made_up", "first.json")
        before = open(path, "rb").read()
        self.with_history("learn")
        self.assertIn("first.json: kept as first imported", self.run_import())
        self.assertEqual(open(path, "rb").read(), before)

    def test_a_retrain_that_is_still_open_is_left_out(self):
        for change, words in (({"outcome": "intent"}, "says intent"), ({"outcome": "interrupted", "reason": "CHILDREN_RECONCILED"}, "RECONCILED")):
            self.retrain("a1", 2, **change)
            self.state()
            self.run_import()
            self.assertIn(words, self.view()["progress"]["left_out"][0]["reason"])
        for events in (("CLONE",), ("CLONE", "PROMOTING"), ("CLONE", "PROMOTED", "REMOVED")):
            self.retrain("a1", 2)
            self.state()
            self.journal("a1", *events)
            self.run_import()
            self.assertIn("still open", self.view()["progress"]["left_out"][0]["reason"])
            self.assertEqual(self.view()["retrains"], [])
        self.put("ws/%s/training-a1/compare_models_summary_S88_1.json" % ip.STORE, "{")
        self.journal("a1", "CLONE", "REMOVED")
        self.run_import()
        self.assertIn("half written", self.view()["progress"]["left_out"][0]["reason"])

    def test_a_retrain_that_is_running_is_named_as_running(self):
        self.retrain("a1", 2, outcome="intent", reason="HISTORIES_PREPARING")
        self.state()
        steps = "ws/%s/children-a1.jsonl" % ip.STORE
        row = lambda e, key="step:5": json.dumps({"key": key, "event": e}) + "\n"  # noqa: E731
        running = row("started", "step:3") + row("ended", "step:3") + row("intent") + row("started")
        for text, words in ((running + '{"key', "being trained or checked now"), (running + row("ended"), "says intent")):
            self.put(steps, text)
            self.run_import()
            self.assertIn(words, self.view()["progress"]["left_out"][0]["reason"])

    def test_a_retrain_without_a_comparison_and_the_refused_requests(self):
        self.retrain("a1", 2, outcome="failed", reason="RETRAIN_REFUSED: a training failed", check={})
        shutil.rmtree(os.path.join(self.root, "ws", ip.STORE, "training-a1"))
        for n in (3, 4):
            self.decisions["r%d" % n] = {"approval_id": "r%d" % n, "outcome": "refused", "reason": "COOLDOWN",
                                         "evidence": {"draw_id": "%s:%s" % self.draw(n)}}
        self.state()
        self.run_import()
        x = self.view()
        self.assertEqual(x["retrains"][0]["answer"], "ended without a comparison")
        self.assertEqual(x["retrains"][0]["hits"]["20"]["status"], "not_recorded")
        self.assertEqual(x["progress"]["refused_requests"], [{"reason": "COOLDOWN", "count": 2, "draws": [3, 4]}])
        self.state(extra=1)
        self.run_import()
        self.assertIn("own fingerprint", json.dumps(self.view()["progress"]["left_out"]))

    def test_the_pool_figures(self):
        self.retrain("a1", 4)
        self.state()
        self.grades(1, 14, tail='{"arm_id": "step6_k20", "sta')
        self.run_import()
        pools = {p["k"]: p for p in self.view()["progress"]["pools"]}
        self.assertEqual(sorted(pools), [20, 100, 300])
        whole, one, two = pools[300]["parts"]
        self.assertEqual([(p["graded"], p["hits"]) for p in (whole, one, two)], [(14, 7), (4, 2), (10, 5)])
        self.assertAlmostEqual(whole["expected_hits"], 4.2)
        self.assertAlmostEqual(whole["lift"], 7 / 4.2)
        import math
        self.assertAlmostEqual(whole["odds"], sum(math.comb(14, i) * .3 ** i * .7 ** (14 - i) for i in range(7, 15)))
        self.assertLess(whole["lift_low"], whole["lift"])
        self.assertEqual(pools[20]["estimate"]["pool_hit_probability_pct"], "Candidate ranking — probability calibration pending")
        self.put("ws/data/practice/made-up/predictions/pool_grades.jsonl", "")
        self.run_import()
        self.assertEqual({p["graded"] for p in self.view()["progress"]["pools"]}, {0})

    def test_what_is_refused(self):
        for over in ({"class": "historical"}, {"id": "POST_1"}, {"root": "relative"}, {"first": "../x"}, {"root": self.tmp}):
            with self.assertRaises(ip.x5.ExtractError):
                self.run_import(**over)

    def test_a_damaged_marker_costs_its_own_run_the_setting_only(self):
        self.put("ws/loop_workspace.json", {"practice": {"sequence_alignment": "practice"}})
        cut = os.path.join(self.tmp, "cut")
        shutil.copytree(self.root, cut)
        with open(os.path.join(cut, "ws/loop_workspace.json"), "w") as fh:
            fh.write('{"practice": {')
        spec = os.path.join(self.tmp, "two.json")
        with open(spec, "w") as fh:
            json.dump({"experiments": [{"id": i, "label": i, "class": "synthetic", "root": root, "first": "learn", "workspace": "ws",
                                        "planned_draws": 300} for i, root in (("cut", cut), ("whole", self.root))]}, fh)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ip.run(ip.argparse.Namespace(experiments=spec, out=self.out)), 0)
        shown = {e["id"]: e["progress"] for e in serve.practice_view()["experiments"]}
        self.assertEqual(sorted(shown), ["cut", "whole"])
        self.assertEqual(shown["whole"]["sequence_alignment"], "practice")
        self.assertNotIn("sequence_alignment", shown["cut"])
        self.assertIn("loop_workspace.json", *[l["reason"] for l in shown["cut"]["left_out"] if l["what"] == "the practice's setting"])
        self.assertEqual([shown[i]["draws_graded"] for i in ("cut", "whole")], [14, 14])

    def test_a_file_that_changes_while_it_is_read(self):
        src, real = ip.Source(self.root), os.stat
        path = os.path.join(self.root, "learn/catboost_diagnostics.json")

        def later(p, *a, **k):
            if p == path:
                with open(path, "a") as fh:
                    fh.write(" ")
            return real(p, *a, **k)
        ip.os.stat = later
        try:
            with self.assertRaisesRegex(ip.LeftOut, "changed while"):
                src.read("learn/catboost_diagnostics.json")
        finally:
            ip.os.stat = real


class Shown(Base):
    def setUp(self):
        super().setUp()
        self.retrain("a1", 4)
        self.state()

    def test_a_changed_record_is_left_out_by_name(self):
        self.run_import()
        with open(os.path.join(self.out, "practice/made_up/first.json"), "a") as fh:
            fh.write(" ")
        view = serve.practice_view()
        self.assertEqual([e["path"] for e in view["excluded"]], ["made_up/first.json"])
        self.assertEqual(len(view["experiments"][0]["retrains"]), 1)
        serve.O2_CACHE_DIR = self.tmp
        self.assertEqual(serve.practice_view()["error"], "no records imported")

    def page(self):
        """The practice section as the real page shows it: one line per table row, paragraph and heading."""
        self.run_import()
        self.assertEqual(serve.practice_view()["excluded"], [])
        body = json.dumps(serve._non_finite_to_none(serve.practice_view(), "", set()))
        html = tv._run_node_app("training.html", {"/api/o2/practice": {"status": 200, "body": body}})["fullHtml"]
        html = re.sub(r"</t[dh]>", " | ", re.sub(r"</(tr|p|h\d|table|summary|div)>", "\n", html[html.index('id="practice-root"'):]))
        return re.sub(r"<[^>]+>", "", html)

    @unittest.skipUnless(tv.NODE, "node not available in this environment")
    def test_the_chart_and_the_table_say_the_same_chance(self):
        self.grades(1, 14, distinct={20: 18, 100: 95, 300: 260})
        text = self.page()
        for k, pct in ((20, "1.8%"), (100, "9.5%"), (300, "26.0%")):
            card = text[text.index("pool of %d\n" % k):]
            row = [c.strip() for c in re.search(r"all draws \|.*", card).group(0).split("|")]
            self.assertEqual(row[4], pct)
            self.assertEqual(re.search(r"reference rate = (\S+) \(dashed\)", card).group(1), pct)
        self.assertNotIn("luck k/1000", text)
        self.assertEqual(text.count("fewer different numbers than its name"), 1)
        for pool in self.view()["progress"]["pools"]:
            self.assertEqual(pool["history"]["luck_probability"], pool["parts"][0]["chance"])

    @unittest.skipUnless(tv.NODE, "node not available in this environment")
    def test_the_errors_are_named_for_the_steps_the_model_kept(self):
        for f, kept in (("catboost", 1), ("lightgbm", 20), ("xgboost", 15)):
            body = report(f)
            body["training_summary"].update(used_rounds=kept, rounds_run=20)
            self.put("learn/%s_diagnostics.json" % f, body)
        text = self.page()
        first = text[text.index("First training\n"):]
        row = lambda name: [c.strip() for c in re.search(re.escape(name) + r" \|.*", first).group(0).split("|")][1:5]  # noqa: E731
        self.assertEqual(ip.o2v.FAMILIES, FAMILIES)
        at = dict(zip(FAMILIES, zip(row("steps kept"), row("training error of the kept model"),
                                    row("validation error of the kept model"), row("overfit gap (validation minus training)"))))
        self.assertEqual(at["catboost"], ("1 of 20", "0.05000", "0.3000", "0.2500"))
        self.assertEqual(at["lightgbm"][0], "20 of 20")
        self.assertEqual(at["neural_net"], ("not recorded: not in its report", "0.05000 (its last step)", "0.3000 (its last step)",
                                            "0.2500 (its last step)"))
        self.assertEqual(first.count("These later steps (10 to 19) are not in the model: it keeps the first 1 of 20"), 1)
        self.assertEqual(first.count("The steps from 15 on are not in the model: it keeps the first 15 of 20"), 1)
        self.assertEqual(first.count("not in the model"), 2)
        cut = first.index("Validation error, step by step")        # the first family's two curves
        self.assertIn("lowest 0.05", first[first.index("Training error, step by step"):cut])
        self.assertIn("lowest 0.3", first[cut:cut + 200])

    @unittest.skipUnless(tv.NODE, "node not available in this environment")
    def test_a_draw_without_a_grade_is_named_under_its_pool(self):
        def none(date, session, state="ERROR_MISSING", reason="no sealed record", k=20):
            return json.dumps({"arm_id": "step6_k%d" % k, "state": state, "reason": reason, "ledger_line": None, "baseline_p": None,
                               "k_distinct": None, "target": {"date": date, "session": session}}) + "\n"
        rows = [none("2023-12-31", "evening"), none("2024-01-08", "midday"), none("2024-01-08", "evening", "PENDING", "not drawn", 100),
                none("2024-01-03", "midday"),                       # graded as well: not named
                json.dumps({"arm_id": "step6_k300", "state": "ERROR_MALFORMED", "reason": "bad JSON", "ledger_line": 9}) + "\n"]
        self.grades(1, 14, tail="".join(rows))
        text = self.page()
        a, b, c = [text.index("pool of %d\n" % k) for k in (20, 100, 300)]
        self.assertIn("Without a grade: 2023-12-31 evening. Reason: no sealed record. This lies before the run's first sealed pool "
                      "(2024-01-01 midday), so nothing was lost.", text[a:b])
        self.assertIn("Without a grade: 2024-01-08 midday. Reason: no sealed record. A pool is missing here.", text[a:b])
        self.assertIn("Not graded yet: 2024-01-08 evening. Reason: not drawn.", text[b:c])
        self.assertIn("Without a grade: a draw that its line does not name. Reason: bad JSON.", text[c:])
        self.assertEqual(text.count("Without a grade"), 3)
        self.assertNotIn("2024-01-03", text[a:])

    @unittest.skipUnless(tv.NODE, "node not available in this environment")
    def test_the_page(self):
        os.remove(os.path.join(self.root, "learn/catboost_diagnostics.json"))
        self.run_import()
        body = json.dumps(serve._non_finite_to_none(serve.practice_view(), "", set()))
        html = tv._run_node_app("training.html", {"/api/o2/practice": {"status": 200, "body": body}})["fullHtml"]
        text = re.sub(r"<[^>]+>", " ", html[html.index('id="practice-root"'):])
        for words in ("synthetic practice draws", "last 10 rounds saved of 20", "new 88, live 90 of 300", "accepted", "col_a",
                      "probability calibration pending", "documented alignment discrepancy", "class historical", "class live", "no records imported", "Reproducibility remains to be established",
                      "draws graded 14 (planned 300)", "Severe overfitting", "made at the import"):
            self.assertIn(words, text)
        self.assertNotIn("unreadable", text)
        self.assertRegex(text, r"not recorded: learn/catboost_diagnostics.json: No such file")

    @unittest.skipUnless(tv.NODE, "node not available in this environment")
    def test_the_address_opens_the_practice_part_and_a_hit_stands_out(self):
        self.run_import()
        body = json.dumps(serve._non_finite_to_none(serve.practice_view(), "", set()))
        old = tv._NODE_HARNESS_JS
        self.addCleanup(setattr, tv, "_NODE_HARNESS_JS", old)
        for address, opened in (("#practice-root", 1), ("", 0)):
            tv._NODE_HARNESS_JS = old.replace("const ctx = {", "NodeEl.prototype.scrollIntoView = function () { this.setAttribute("
                                              "'data-opened', this.children.length); };\nconst ctx = {location: {hash: '%s'}," % address, 1)
            html = tv._run_node_app("training.html", {"/api/o2/practice": {"status": 200, "body": body}})["fullHtml"]
            self.assertEqual(len(re.findall(r'id="practice-root" data-opened="[1-9]', html)), opened)      # when it is filled
        marks = re.findall(r'<rect x="[^"]*" width="[^"]*" y="(\d+)" height="(\d+)"', html)
        self.assertEqual(marks.count(("74", "11")), 7)                  # the hits of the pool of 300: tall bars
        self.assertEqual(marks.count(("87", "1")), 35)                  # every miss: a dot below them


@unittest.skipUnless(tv.NODE, "node not available in this environment")
class FullHistory(Base):
    """l232a: the full recording (training_history) on the page. The recorder writes it, the importer takes it in."""
    EPOCHS = 14

    def net(self, epochs=EPOCHS, bad=(), max_bytes=None):
        """The recorder on a very small made-up net: no optimiser step, losses made up; `bad`: epochs without a finite validation error."""
        import torch
        import test_training_curves as tc
        net = torch.nn.Sequential()
        net.add_module("network", tc.small_net())                                     # the layer names of the real net
        diag = tc.nn_with_curves(net)
        diag._curves.max_bytes = max_bytes or diag._curves.max_bytes
        diag._curves.loss = {"function": "MSELoss", "reduction": "mean"}
        for e in range(epochs):
            net.train()
            net.zero_grad()
            torch.nn.functional.mse_loss(net(torch.rand(6, 3) - 0.5).squeeze(-1), torch.rand(6)).backward()
            diag.on_backward_end()
            net.eval()
            with torch.no_grad():
                net(torch.full((2, 3), 3.0))
            diag.on_round_end(e, 2.0 / (e + 1), float("nan") if e in bad else 1.0 + abs(e - 5) / 8, learning_rate=0.1 / (e + 1))
        return diag._curves.block()

    def tree(self, family, rounds=30):
        import test_training_curves as tc
        curves, k = tc.td.TrainingCurves(), FAMILIES.index(family)
        curves.tree_rounds({"rounds": range(rounds), "train": [(k + 2) / (r + 1) for r in range(rounds)],
                            "val": [(k + 3) / (r + 2) for r in range(rounds)], "rounds_run": rounds, "stride": 1})
        return curves.block()

    def history(self, **blocks):
        """Reports with these blocks, imported; the record's histories by family."""
        for f, block in blocks.items():
            body = report(f, training_curves=block)
            if f != "neural_net":
                body["training_summary"].update(used_rounds=20, rounds_run=30)
            self.put("learn/%s_diagnostics.json" % f, body)
        self.run_import()
        self.view()
        return self.histories("first.json")

    def fold(self, family):
        return "practice-family-made_up-first-" + family

    def shown(self, *actions):
        """The page after the import, and after each action: the fold's HTML by the action's name."""
        body = json.dumps(serve._non_finite_to_none(serve.practice_view(), "", set()))
        code, first = serve.practice_record("first", "made_up", "first")
        return tv._run_node_app("training.html", {"/api/o2/practice": {"status": 200, "body": body}, self.HISTORY: {
            "status": code, "body": json.dumps(first)}}, list(actions))

    def opened(self, family):
        return {"type": "open", "id": self.fold(family), "name": family}

    def picked(self, what, value):
        return {"type": "select_record", "id": self.fold("neural_net") + "-" + what, "index": value, "of": self.fold("neural_net"),
                "name": "%s %s" % (what, value)}

    @staticmethod
    def text(html):
        return re.sub(r"<[^>]+>", "", re.sub(r"</(tr|p|h\d|table|summary|div|option)>", "\n", html))

    def curves(self, html):
        """The charts that draw a series: for each the points, and the number of separate lines."""
        svgs = [g for g in re.findall(r"<svg.*?</svg>", html, re.S) if "<circle" in g]
        return [([tuple(map(float, p)) for p in re.findall(r'<circle cx="([^"]+)" cy="([^"]+)"', g)], g.count("<polyline")) for g in svgs]

    def same(self, curve, values, height):
        """Every value is a point, at its own height: the first, the last and all between."""
        points, (lo, hi) = curve[0], (min(values), max(values))
        self.assertEqual(len(points), len(values))
        for (_x, y), v in zip(points, values):
            self.assertAlmostEqual(y, height - 14 - (v - lo) / ((hi - lo) or 1) * (height - 28), delta=0.0501)

    def test_every_held_round_is_a_point_in_all_four_families(self):
        held = self.history(neural_net=self.net(), **{f: self.tree(f) for f in FAMILIES if f != "neural_net"})
        out = self.shown(*map(self.opened, FAMILIES))
        self.assertNotIn("Learning rate, step by step", out["fullHtml"])              # nothing is drawn before a fold is opened
        for f in FAMILIES:
            html, h = out["snapshots"][f], held[f]
            series = [h[k] for k in ("train_loss", "val_loss", "learning_rate") if k in h]
            self.assertEqual(len(series), 3 if f == "neural_net" else 2)
            for curve, values in zip(self.curves(html), series):
                self.same(curve, values, 110)
                self.assertEqual(curve[1], 1)
            self.assertIn("(%d rounds ran, all are held)" % len(h["round"]), html)
            self.assertIn("Dashed line: step %d" % (5 if f == "neural_net" else 19), html)
            self.assertEqual(len(re.findall(r"<svg[^>]*><line ", html)), len(self.curves(html)))
        self.assertIn("the weights of step 5, counted from 0; 14 steps ran", out["fullHtml"])
        self.assertNotIn("ran without the full recording", out["fullHtml"])
        self.assertNotIn("does not say which steps the model kept", out["fullHtml"])

    def test_a_gap_breaks_the_line_and_is_named(self):
        h = self.history(neural_net=self.net(bad=(3, 9)))["neural_net"]
        self.assertEqual(h["val_loss"]["gap_rounds"], [3, 9])
        out = self.shown(self.opened("neural_net"), self.picked("figure", "dead_unit_pct"))["snapshots"]
        train, val = self.curves(out["neural_net"])[:2]
        self.assertEqual((train[1], len(train[0])), (1, 14))
        self.assertEqual(val[1], 3)
        self.same(val, h["val_loss"]["values"], 110)
        self.assertEqual(out["neural_net"].count("No finite value at 2 steps: 3, 9. Nothing is drawn there."), 1)
        self.assertIn("lowest 1.0000", self.text(out["neural_net"]).split("Validation error, step by step")[1][:80])      # no zero
        self.assertIn("val_loss: 2 steps, the first is step 3", out["neural_net"])
        dead = self.curves(out["figure dead_unit_pct"])[3:]                            # one layer has the figure, the other has not
        self.assertEqual([(len(points), lines) for points, lines in dead], [(12, 3)])
        self.assertIn("This layer has no such figure: no activation follows it.", out["figure dead_unit_pct"])

    def test_what_was_left_out_and_an_invalid_history_are_named_with_their_reason(self):
        import test_training_curves as tc
        whole = self.net(60)
        block = self.net(60, max_bytes=int(len(json.dumps({"training_curves": whole}, indent=2)) * 0.6))
        broken = {"schema": tc.td.TRAINING_CURVES_SCHEMA, "every_round": False, "faults": {}}
        held = self.history(neural_net=block, xgboost=broken)
        why = held["neural_net"]["layer_figures_left_out"]["reason"]
        self.assertEqual(held["xgboost"]["status"], "invalid")
        out = self.shown(self.opened("neural_net"), self.picked("figure", "bias_grad_l2"))
        self.assertIn("Not held for any layer: the weight and bias gradients. Reason: " + why, out["snapshots"]["neural_net"])
        left = out["snapshots"]["figure bias_grad_l2"]
        self.assertIn("Bias gradient, overall size (L2 norm): not held. Reason: " + why, left)
        self.assertEqual(len(self.curves(left)), 3)                                   # the losses and the learning rate only
        text = self.text(out["fullHtml"]).replace("&quot;", '"')
        self.assertIn("The full recording is not shown (invalid). Reason: " + held["xgboost"]["reason"], text)
        self.assertEqual(text.count("The record holds no full recording of this family."), 2)
        self.assertEqual(text.count("last 10 rounds saved of 20"), 9)                 # those three as before: summary and two curves

    def test_a_training_without_the_history_is_todays_page_and_one_sentence(self):
        self.history()
        out = self.shown(*map(self.opened, FAMILIES))
        text = self.text(out["fullHtml"])
        self.assertEqual(text.count("This training ran without the full recording of every round."), 1)
        self.assertEqual(text.count("last 10 rounds saved of 20"), 12)
        self.assertEqual([len(c[0]) for c in self.curves(out["fullHtml"])], [10] * 8)
        self.assertEqual(out["finalHtml"], out["fullHtml"])                           # opening a fold adds nothing
        for word in ("Dashed line", "are held", "practice-history", "The full recording is not shown", "The record holds no full recording"):
            self.assertNotIn(word, out["fullHtml"])

    def test_each_layer_each_figure_and_each_epoch_can_be_chosen(self):
        import test_training_curves as tc
        curves = tc.made_up_curves(12)
        rng = tc.np.random.RandomState(1)
        for parts in curves.histograms.values():                                      # other counts at every step
            for part in parts:
                parts[part] = [" ".join(map(str, rng.multinomial(99999, [1 / 32] * 32))) for _ in range(12)]
        h = self.history(neural_net=curves.block())["neural_net"]
        names = ["network.0", "network.4", "network.8", "network.12"]
        opened = self.shown(self.opened("neural_net"))["snapshots"]["neural_net"]
        offered = re.findall(r'<option value="([^"]+)">([^<]+)<', opened)
        figures = [k for k, _ in offered if k in h["layer_figures"]]
        self.assertEqual(sorted(figures), sorted(h["layer_figures"]))
        self.assertFalse([k for k, words in offered if k == words and k in h["layer_figures"]])          # each has plain words
        steps = [(k, words) for k, words in offered if k not in h["layer_figures"]]
        self.assertEqual([int(k) for k, _ in steps], h["weight_histograms"]["rounds"])
        self.assertEqual([words for _, words in steps if "," in words], ["7, the step the model kept", "11, the last step"])
        out = self.shown(self.opened("neural_net"), *[self.picked("figure", k) for k in figures], *[self.picked("epoch", k) for k, _ in steps])
        for k in figures:
            html = out["snapshots"]["figure " + k]
            self.assertEqual(re.findall(r"Layer \d of 4 \(([^)]+)\)", html), names * 2)
            for name, curve in zip(names, self.curves(html)[3:]):
                self.same(curve, h["layers"][name][k], 90)
            self.assertIn(k + ": " + h["layer_figures"][k], html.replace("&lt;", "<"))
        curves.rounds_run, curves._last, curves._best, curves.max_rounds = 20, 19, 15, 12      # stopped at its limit: neither step is held
        shutil.rmtree(self.out)
        self.history(neural_net=curves.block())
        cut = self.shown(self.opened("neural_net"))["snapshots"]["neural_net"]
        self.assertIn("No dashed line, because this step is not held: step 15,", cut)
        self.assertIn("20 rounds ran, 12 are held (at most 12): the first 12", cut)
        self.assertIn('id="%s-epoch" value="11"' % self.fold("neural_net"), cut)
        for k, _ in steps:
            drawn = [" ".join(re.findall(r"[\])]: (\d+)</title>", g)) for g in re.findall(r"<svg.*?</svg>", out["snapshots"]["epoch " + k], re.S) if "<title" in g]
            self.assertEqual(drawn, [h["weight_histograms"]["counts"][n][p][int(k)] for n in names for p in ("weight", "bias")])

    def test_histogram_ranges_the_opening_choice_and_one_drawing(self):
        """l233a: each part has its own range, equal ends are widened, the list opens at the kept step, a fold draws once."""
        h = self.history(neural_net=self.net())["neural_net"]
        out = self.shown(self.opened("neural_net"), dict(self.opened("neural_net"), name="again"))["snapshots"]
        html = out["neural_net"]
        self.assertEqual(out["again"], html)
        self.assertIn('id="%s-epoch" value="5"' % self.fold("neural_net"), html)
        drawn = [re.findall(r"<title>\[([^,]+), ([^\])]+)[\])]", g) for g in re.findall(r"<svg.*?</svg>", html, re.S) if "<title" in g]
        parts = [(h["layers"][n][p + "_min"][5], h["layers"][n][p + "_max"][5]) for n in ("network.0", "network.2") for p in ("weight", "bias")]
        self.assertEqual(parts[3][0], parts[3][1])                                    # one bias only: its range is widened
        parts[3] = (parts[3][0], parts[3][0] + 1 / 32)                                # the one filled bin of value - 0.5 to value + 0.5
        self.assertEqual(len(drawn), 4)
        for bins, (lo, hi) in zip(drawn, parts):
            self.assertAlmostEqual(float(bins[0][0]), lo, delta=0.002)
            self.assertAlmostEqual(float(bins[-1][1]), hi, delta=0.002)

    def test_thinned_points_and_a_chart_that_ends_before_the_kept_step_say_so(self):
        import test_training_curves as tc
        curves, rounds = tc.td.TrainingCurves(), list(range(2, 1800, 3))
        curves.tree_rounds({"rounds": rounds, "train": [1.0 if r < 1198 else None for r in rounds], "val": [1.0] * len(rounds),
                            "rounds_run": 1800, "stride": 3})
        self.put("learn/lightgbm_diagnostics.json", report("lightgbm", training_curves=curves.block()))
        body = json.load(open(os.path.join(self.root, "learn/lightgbm_diagnostics.json")))
        body["training_summary"].update(used_rounds=1200, rounds_run=1800)
        self.put("learn/lightgbm_diagnostics.json", body)
        self.run_import()
        html = self.shown(self.opened("lightgbm"))["snapshots"]["lightgbm"]
        self.assertNotIn("only the line is drawn", html)
        self.assertEqual(html.count("a point without a neighbour as a dot"), 1)       # the validation chart: 600 points
        self.assertEqual(html.count("No dashed line here: this chart does not reach step 1199."), 1)


@unittest.skipIf(shutil.which("rsync") is None, "needs rsync")
class Copied(Base):
    def setUp(self):
        import test_console_o2_cache_swap as cs
        super().setUp()
        self.helper = cs.Base("build")
        self.helper.tmp, self.helper.src = self.tmp, self.out
        self.helper.new_build(1)
        self.run_import()

    def copy(self, dest):
        return subprocess.run(["bash", os.path.join(ROOT, "observation_console/ingest/copy_to_ser8.sh"), "--src", self.out,
                               "--local-dest", dest], capture_output=True, text=True, timeout=60)

    def test_the_copy_takes_the_practice_records_and_refuses_an_unlisted_one(self):
        old = serve.o2_index()["cache_manifest"]
        dest = os.path.join(self.tmp, "cache")
        p = self.copy(dest)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        serve.O2_CACHE_DIR = dest
        self.assertEqual(self.view()["id"], "made_up")
        self.assertEqual(serve.o2_index()["cache_manifest"]["records_listed"], old["records_listed"])
        shutil.rmtree(os.path.join(self.out, "practice"))
        serve.O2_CACHE_DIR = self.out
        self.assertEqual(serve.o2_index()["cache_manifest"], old)     # practice/ changes nothing the older list says
        self.run_import()
        open(os.path.join(self.out, "practice/made_up/extra.json"), "w").close()
        p = self.copy(dest)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("not on its list", p.stderr)

    def test_the_runbook_block(self):
        text = open(RUNBOOK, encoding="utf-8").read()
        block = re.search(r"<!-- pull-block -->\n```\n(.*?)```", text, re.S).group(1)
        home, bins = os.path.join(self.tmp, "home"), os.path.join(self.tmp, "bin")
        far = os.path.join(self.tmp, "far")
        for d in (home, bins, far):
            os.makedirs(d)
        shutil.copytree(self.out, os.path.join(far, "tfm_observation_build"))
        os.makedirs(os.path.join(far, "distributed_prng_analysis"))
        os.symlink(os.path.join(ROOT, "observation_console"), os.path.join(far, "distributed_prng_analysis/observation_console"))
        with open(os.path.join(bins, "ssh"), "w") as fh:           # stand-in: runs the command in the made-up far home
            fh.write('#!/bin/bash\nwhile [[ "$1" == -* ]]; do case "$1" in -o|-l) shift;; esac; shift; done\nshift\ncd "%s" && eval "$*"\n' % far)
        os.chmod(os.path.join(bins, "ssh"), 0o755)
        sha = lambda rel: hashlib.sha256(open(os.path.join(self.out, rel), "rb").read()).hexdigest()  # noqa: E731
        block = block.replace("PASTE_THE_FIRST_FINGERPRINT", sha("cache_manifest.json"))
        for second, words in (("0" * 64, "COPY FAILED"), (sha("practice/SHA256SUMS"), "COPY DONE")):
            p = subprocess.run(["bash", "-c", block.replace("PASTE_THE_SECOND_FINGERPRINT", second)], capture_output=True, text=True,
                               timeout=60, env=dict(os.environ, HOME=home, PATH=bins + ":" + os.environ["PATH"]))
            self.assertIn(words, p.stdout, p.stdout + p.stderr)
        self.assertTrue(os.path.isfile(os.path.join(home, "tfm_observation_cache/practice/made_up/first.json")))


if __name__ == "__main__":
    unittest.main()
