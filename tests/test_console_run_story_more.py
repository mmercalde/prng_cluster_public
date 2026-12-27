#!/usr/bin/env python3
"""l234a, points 4 to 6: the searches, CatBoost's own files of the first training, and the front page. Made-up trees only.
Run: python3 -m pytest tests/test_console_run_story_more.py -q
"""
import json
import os
import sqlite3
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_console_run_story as rs  # noqa: E402

ip, serve, tv, op = rs.ip, rs.serve, rs.tv, rs.op
DB = "optuna_studies/scorer_meta_opt_1.db"


class More(rs.Story):
    def study(self, rel=DB, last="COMPLETE"):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with rs.ip.contextlib.closing(sqlite3.connect(path)) as db:
            db.executescript("CREATE TABLE study_directions(direction); CREATE TABLE trials(trial_id, number, state);"
                             "CREATE TABLE trial_values(trial_id, value); CREATE TABLE trial_params(param_id, trial_id, param_name, param_value, distribution_json);")
            db.execute("INSERT INTO study_directions VALUES ('MAXIMIZE')")
            for i, v in enumerate((0.1, 0.4, 0.2, None)):
                db.execute("INSERT INTO trials VALUES (?, ?, ?)", (i + 1, i, last if v is None else "COMPLETE"))
                db.execute("INSERT INTO trial_values VALUES (?, ?)", (i + 1, v))
                for p, (name, value, dist) in enumerate((("depth", 3.0 + i, {"name": "IntDistribution", "attributes": {}}), ("rate", 0.5, {"name": "FloatDistribution", "attributes": {}}),
                                                         ("kind", 1.0, {"name": "CategoricalDistribution", "attributes": {"choices": ["a", "b"]}}))):
                    db.execute("INSERT INTO trial_params VALUES (?, ?, ?, ?, ?)", (10 * i + p, i + 1, name, value, json.dumps(dist)))
            db.commit()

    def test_a_search_is_read_without_a_change_and_an_open_one_is_only_named(self):
        self.study(last="FAIL")
        self.study("optuna_studies/window_opt_1.db", last="RUNNING")
        self.study("optuna_studies/step5_catboost_1.db", last="FAIL")
        self.put("optuna_studies/step5_catboost_1.db-journal", "x")
        before, asked, real = self.snapshot(), [], sqlite3.connect
        self.addCleanup(setattr, ip.sqlite3, "connect", real)
        ip.sqlite3.connect = lambda name, **k: asked.append(name) or real(name, **k)
        self.run_import()
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(len(asked), 2)                                     # the one with a journal is not opened at all
        self.assertTrue(all(a.startswith("file:") and "mode=ro" in a for a in asked))
        s = self.view()["story"]["searches"]
        self.assertEqual(s["scorer_meta_opt_1.db"], {"missing": [], "step": "Step 2", "goal": "largest", "trials": 4, "ended": 3, "values": [[0, 0.1], [1, 0.4], [2, 0.2], [3, None]],
                                                     "best": {"trial": 1, "value": 0.4, "settings": {"depth": 4, "rate": 0.5, "kind": "b"}}})
        self.assertIn("a trial has not ended", s["window_opt_1.db"]["missing"][0])
        self.assertIn("a journal lies beside it", s["step5_catboost_1.db"]["missing"][0])
        self.assertEqual(s["step5_xgboost_"]["missing"], ["no database of this search is here"])
        if tv.NODE:
            _out, text = self.page()
            self.assertIn("Trials: 4, with a value 3. Best value (the largest): 0.400000, trial 1.", text)
            self.assertIn("Its settings: depth 4, rate 0.5000, kind b", text)
            self.assertNotIn("unreadable", text)

    def test_sqlite_opens_only_a_copy_of_a_search(self):
        self.study(last="FAIL")
        home, asked, real = os.path.join(self.root, os.path.dirname(DB)), [], sqlite3.connect

        def connect(name, **k):
            asked.append(ip.urllib.parse.unquote(name[len("file:"):name.index("?")]))
            with open(asked[-1] + "-shm", "wb"):  # what a sqlite open can leave beside the file
                return real(name, **k)

        def state():
            return {n: rs.ip.hashlib.sha256(open(os.path.join(home, n), "rb").read()).hexdigest() for n in sorted(os.listdir(home))}
        before = state()
        self.addCleanup(setattr, ip.sqlite3, "connect", real)
        ip.sqlite3.connect = connect
        self.run_import()
        self.assertEqual(state(), before)  # same files, same bytes
        self.assertEqual(len(asked), 1)
        self.assertNotEqual(os.path.commonpath([os.path.realpath(asked[0]), os.path.realpath(self.root)]), os.path.realpath(self.root))
        self.assertFalse(os.path.exists(asked[0]))  # the copy is gone
        self.assertEqual(self.view()["story"]["searches"]["scorer_meta_opt_1.db"]["best"]["value"], 0.4)

    def test_the_familys_own_curve_is_taken_only_if_it_is_the_reports(self):
        home = "learn/s5/cmp-catboost/"
        body = op.report("catboost")
        body["training_summary"]["used_rounds"] = 5
        self.put("learn/catboost_diagnostics.json", body)
        self.put(home + "catboost_diagnostics.json", body)
        self.put(home + "best_model.cbm", "model")
        loss = {"learn": lambda r: 1.0 / (r + 1), "test": lambda r: 1.0 / (r + 1) + 0.25}
        for spoil, taken in ((1.0, True), (1.001, False)):
            for side, f in loss.items():
                self.put("catboost_info/%s_error.tsv" % side, "iter\tRMSE\n" + "".join("%d\t%.10g\n" % (r, f(r) ** 0.5 * (spoil if r == 15 else 1)) for r in range(20)))
            rs.shutil.rmtree(self.out, ignore_errors=True)
            self.run_import()
            c = self.view()["story"]["curves"]["catboost"]
            self.assertEqual(bool(c["missing"]), not taken)
            if taken:
                self.assertEqual((c["rounds"], c["compared"], len(c["learn"]), len(c["test"])), (20, 10, 20, 20))
            else:
                self.assertIn("not those of the kept model's report", c["missing"][0])
            if tv.NODE:
                self.assertEqual("Validation error, all 20 rounds" in self.page()[1], taken)

    @unittest.skipUnless(tv.NODE, "node not available in this environment")
    def test_the_front_page_shows_the_runs_records_and_leads_to_the_others(self):
        panels = {"/api/panel/" + p: {"status": 200, "body": json.dumps(serve.build_panel(p))} for p in serve.PANELS}
        old = tv._run_node_app("index.html", dict(panels, **{"/api/o2/practice": {"status": 200, "body": json.dumps({"experiments": []})}}))["fullHtml"]
        self.run_import()
        out, text = self.page(page="index.html", more=panels)
        html = out["fullHtml"]
        at = lambda h, a, b: h[h.index('data-panel="%s"' % a):h.index(b)]  # noqa: E731
        both = at(html, "event_timeline", "<script")
        for words in ("retrain 1 (accepted)", "Chapter 13&#39;s answers in 8 cycles", "synthetic practice draws"):
            self.assertIn(words.replace("&#39;", "'"), both)
        self.assertNotIn("unreadable", both)
        self.assertEqual((html.count(">SYNTHETIC<"), html.count(">PRACTICE RUN<")), (old.count(">SYNTHETIC<") - 1, 1))
        self.assertIn("pending approval | hit rate collapse | reason of day 6", text)
        for a, b in (("q3_selfplay_activity", 'id="q4"'), ("fleet_strip", 'id="timeline"')):
            self.assertEqual(at(html, a, b), at(old, a, b))                 # stays made up, and marked so
        self.assertEqual(html.count('href="/training#practice-root"'), 3)
        self.assertNotEqual(at(old, "event_timeline", "<script"), both)


for _n in [n for n in dir(rs.Story) if n.startswith("test_")]:
    setattr(More, _n, None)

if __name__ == "__main__":
    unittest.main(verbosity=2)
