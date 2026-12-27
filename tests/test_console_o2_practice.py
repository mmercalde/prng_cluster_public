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

    def histories(self, name):
        with open(os.path.join(self.out, "practice", "made_up", name), "rb") as fh:
            data = fh.read()
        self.assertLessEqual(len(data), ip.o2v.RECORD_MAX_BYTES)
        return {f["family"]: f.get("training_history") for f in json.loads(data)["training"]["families"]}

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
