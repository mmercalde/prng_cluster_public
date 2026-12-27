#!/usr/bin/env python3
"""l234a: the run's story (story.json): the timeline, Chapter 14's later verdict, the facts of the retrains, and a training's
history that is loaded when its fold is opened. Every tree is made up, in a temporary folder, by the helpers of
tests/test_console_o2_practice.py. No network, no card, no training.
Run: python3 -m pytest tests/test_console_run_story.py -q
"""
import hashlib
import json
import os
import re
import shutil
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_console_o2_practice as op  # noqa: E402

ip, serve, tv = op.ip, op.serve, op.tv
STORE = "ws/%s/" % ip.STORE
MADE = "2024-03-01T00:00:00+00:00"


class Story(op.Base):
    """Eight cycles: draw 2 leads to retrain a1 (accepted), draw 6 to retrain b2 (refused after the comparison), draw 7 to a
    request refused at once (its cycle stands out by that alone); the others are ordinary days."""

    def setUp(self):
        super().setUp()
        for n in range(1, 9):
            self.cycle(n, "pending_approval" if n in (2, 6) else "no_action_needed")
        self.retrain("a1", 2)
        self.retrain("b2", 6, outcome="failed", new=74)
        self.decisions["c3"] = {"approval_id": "c3", "outcome": "refused", "reason": "COOLDOWN", "approver": "watcher"}
        for rid, n in (("a1", 2), ("b2", 6), ("c3", 7)):
            self.request(rid, n)
        self.state()
        self.verdicts()

    def cid(self, n):
        return "cyc_%05d_x" % n

    def at(self, n, minute):
        return "%sT%02d:%02d:00Z" % (self.draw(n)[0], 8 if n % 2 else 16, minute)

    def cycle(self, n, answer):
        folder, cid = "ws/loop_runs/%s/" % self.cid(n), self.cid(n)
        day = lambda m: dict(zip(("date", "session"), self.draw(m)))  # noqa: E731
        self.put(folder + "context.json", {"cycle_id": cid, "graded_draw": day(n), "target_draw": day(n + 1), "started_utc": self.at(n, 0)})
        path = self.put(folder + "c13_result.json", {"loop_cycle_id": cid, "outcome": answer, "error": None, "result": {
            "started_at": self.at(n, 2), "steps": {"triggers": {"trigger_type": None if answer == "no_action_needed" else "hit_rate_collapse",
                                                              "reasoning": "reason of day %d, see /home/someone/run/x.json" % n}}}})
        self.put(folder + "decision.json", {"cycle_id": cid, "steps": [6], "origin": "routine",
                                            "c13_result_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()})
        self.put(folder + "children.jsonl", self.children(n, [("grade", 1, 3), (6, 40, 41)]))
        self.put(folder + "cycle.json", {"cycle_id": cid, "state": "COMPLETE", "reason": "sealed", "time_utc": self.at(n, 45),
                                         "due_grade": {"state": "GRADED_MISS"}})

    def children(self, n, steps):
        rows = []
        for step, start, end in steps:
            key = "k:%s:%s" % (step, start)
            rows += [{"event": "intent", "key": key, "step": step, "time_utc": self.at(n, start)}, {"event": "started", "key": key, "time_utc": self.at(n, start)},
                     {"event": "ended", "key": key, "rc": 0, "time_utc": self.at(n, end)}]
        return "".join(json.dumps(r) + "\n" for r in rows)

    def request(self, rid, n):
        path = self.put(STORE + "requests/%s.json" % rid, {"created_at": self.at(n, 5), "evaluation": {"reasoning": "why of %s" % rid}})
        row = self.decisions[rid]
        row.update(evidence={"draw_id": "%s:%s" % self.draw(n), "cycle_id": self.cid(n)}, request_id="req_" + rid, trigger_type="hit_rate_collapse",
                   request_path="/somewhere/requests/%s.json" % rid, request_sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(),
                   time_utc=self.at(n, 6), approved_at=self.at(n, 7))
        if "launch" not in row:
            return
        row["launch"]["time_utc"] = self.at(n, 39)
        row["launch"]["check"].update(first_held_back=["2023-01-01", "midday"], last_held_back=list(self.draw(n)), new_model={
            "made_with_draws": 2000 + n, "files": {"model": rid * 32}}, live_model={"made_with_draws": 1000 + n})
        self.put(STORE + "children-%s.jsonl" % rid, self.children(n, [(3, 8, 9), (5, 10, 30)]))
        if row["outcome"] == "approved" and row["launch"]["outcome"] == "completed":
            self.put("ws/loop_runs/%s/swap-%s/best_model.meta.json" % (self.cid(n), rid), {
                "model_type": "catboost", "training_metrics": {"r2": -0.0125}, "hyperparameters": {"depth": 7, "learning_rate": 0.11},
                "step5_identity": {"checkpoint_sha256": rid * 32}})

    def verdicts(self, severity="critical"):
        rows = []
        for d, _dirs, names in sorted(os.walk(self.root)):
            for n in names:
                if n.endswith("_diagnostics.json"):
                    with open(os.path.join(d, n), "rb") as fh:
                        data = fh.read()
                    late = json.loads(data)["model_type"] == "catboost"
                    rows.append({"sha256": hashlib.sha256(data).hexdigest(), "fixed": severity if late else "ok",
                                 "fixed_issues": ["Early stop ratio 0.00"] if late else []})
        self.put("chapter14_verdicts.json", {"schema": "ch14_regrade/1.0", "generated_at": MADE, "rows": rows})

    def files(self):
        folder = os.path.join(self.out, "practice", "made_up")
        return {n: open(os.path.join(folder, n), "rb").read() for n in sorted(os.listdir(folder))}

    def source(self, rel):
        with open(os.path.join(self.root, rel)) as fh:
            return json.load(fh)

    def page(self, *actions, page="training.html", more=None):
        """(the whole reply of the page, its practice part as text)."""
        view = serve.practice_view()
        self.assertEqual(view["excluded"], [])
        routes = dict({"/api/o2/practice": {"status": 200, "body": json.dumps(serve._non_finite_to_none(view, "", set()))}}, **more or {})
        out = tv._run_node_app(page, routes, list(actions))
        return out, self.text(out["fullHtml"])

    @staticmethod
    def text(html):
        return re.sub(r"<[^>]+>", "", re.sub(r"</(tr|p|h\d|table|summary|div)>", "\n", re.sub(r"</t[dh]>", " | ", html)))


class Told(Story):
    def test_the_story_equals_the_files_of_the_run(self):
        before = self.snapshot()
        self.run_import()
        self.assertEqual(self.snapshot(), before)
        s = self.view()["story"]
        self.assertEqual(sorted(s["cycles"]), [self.cid(n) for n in range(1, 9)])
        for n in range(1, 9):
            c, folder = s["cycles"][self.cid(n)], "ws/loop_runs/%s/" % self.cid(n)
            c13, end = self.source(folder + "c13_result.json"), self.source(folder + "cycle.json")
            self.assertEqual((c["missing"], c["draw"], c["pool_for"]), ([], "%s:%s" % self.draw(n), "%s:%s" % self.draw(n + 1)))
            self.assertEqual((c["started"], c["ended"], c["state"], c["reason"], c["grade"]), (self.at(n, 0), end["time_utc"], "COMPLETE", "sealed", "GRADED_MISS"))
            self.assertEqual((c["c13"]["answer"], c["c13"]["at"]), (c13["outcome"], c13["result"]["started_at"]))
            self.assertEqual(c["c13"]["why"], "reason of day %d, see x.json" % n)          # no folder of the machine
            self.assertEqual(c["programs"], [["grade", self.at(n, 1), self.at(n, 3), 0], ["6", self.at(n, 40), self.at(n, 41), 0]])
        for rid, n, result in (("a1", 2, "completed"), ("b2", 6, "failed")):
            q = s["requests"][rid]
            self.assertEqual((q["cycle"], q["trigger"], q["why"], q["decision"], q["result"]), (self.cid(n), "hit_rate_collapse", "why of " + rid, "approved", result))
            self.assertEqual((q["requested"], q["decided"], q["approved"], q["ended"]), tuple(self.at(n, m) for m in (5, 6, 7, 39)))
            self.assertEqual((q["made_with"], q["judged"]), ({"new": 2000 + n, "live": 1000 + n}, [["2023-01-01", "midday"], list(self.draw(n))]))
            self.assertEqual(q["programs"], [["3", self.at(n, 8), self.at(n, 9), 0], ["5", self.at(n, 10), self.at(n, 30), 0]])
        self.assertEqual(s["requests"]["a1"]["switch"], ["CLONE", "CHECK", "PROMOTING", "PROMOTED", "REMOVED", "STEP6"])
        self.assertEqual(s["requests"]["a1"]["winner"], {"family": "catboost", "r2": -0.0125, "settings": {"depth": 7, "learning_rate": 0.11}})
        self.assertEqual((s["requests"]["c3"]["decision"], s["requests"]["c3"]["reason"], s["requests"]["c3"]["retrain"]), ("refused", "COOLDOWN", None))
        with open(os.path.join(self.out, "practice", "SOURCES_SHA256SUMS.txt")) as fh:
            self.assertIn("made_up/ws/loop_runs/%s/c13_result.json" % self.cid(3), fh.read())
        again = self.files()["story.json"]
        self.run_import()
        self.assertEqual(self.files()["story.json"], again)

    @unittest.skipUnless(tv.NODE, "node not available in this environment")
    def test_the_page_names_what_stands_out_and_folds_the_ordinary_days(self):
        path = "ws/loop_runs/%s/c13_result.json" % self.cid(4)
        evil = self.source(path)
        evil["result"]["steps"]["triggers"]["reasoning"] = "<img src=x>"
        evil = self.put(path, evil)
        dec = self.source("ws/loop_runs/%s/decision.json" % self.cid(4))
        self.put("ws/loop_runs/%s/decision.json" % self.cid(4), dict(dec, c13_result_sha256=hashlib.sha256(open(evil, "rb").read()).hexdigest()))
        self.run_import()
        out, text = self.page()
        for words in ("Chapter 13's answers in 8 cycles: no action needed 6, pending approval 2.", "The other 5 cycles", "2024-01-01 evening: retrain 1 (accepted); Chapter 13: pending approval",
                      "retrain 2 (refused)", "request refused (COOLDOWN)", "2024-01-01 16:06:00 | WATCHER: approved (ELIGIBLE)", "its journal holds no times | The switch, step by step: a working copy was made",
                      "For the retrain: Step 5 ran until 2024-01-01 16:30:00", "| 2002 | 1002 | catboost | -0.0125", "depth 7, learning_rate 0.11", "2023-01-01 midday to 2024-01-01 evening"):
            self.assertIn(words, text)
        self.assertNotIn("reason of day 3", text)                       # an ordinary day: only when the list is opened
        self.assertLess(text.index("Step 3 ran"), text.index("The retrain ended"))
        self.assertNotIn("<img", out["finalHtml"])
        self.assertNotIn("unreadable", text)
        for path in ("/home/", "/somewhere", self.tmp):
            self.assertNotIn(path, text)

    def test_what_is_not_there_is_named_and_costs_nothing_else(self):
        folder = "ws/loop_runs/%s/"
        os.remove(os.path.join(self.root, folder % self.cid(8), "cycle.json"))
        os.remove(os.path.join(self.root, folder % self.cid(3), "children.jsonl"))
        self.put(folder % self.cid(4) + "c13_result.json", '{"loop_cycle_id": ')
        self.put(folder % self.cid(5) + "c13_result.json", {"loop_cycle_id": self.cid(5), "outcome": "changed", "result": {}})
        os.remove(os.path.join(self.root, STORE, "requests", "b2.json"))
        self.run_import()
        s = self.view()["story"]
        for n, words in ((8, "the cycle has not ended (as of this import)"), (3, "children.jsonl: No such file"), (4, "half written or damaged"),
                         (5, "not the file that the cycle's decision names")):
            self.assertEqual(len(s["cycles"][self.cid(n)]["missing"]), 1)
            self.assertIn(words, s["cycles"][self.cid(n)]["missing"][0])
        self.assertEqual([n for n in range(1, 9) if not s["cycles"][self.cid(n)]["missing"]], [1, 2, 6, 7])
        self.assertEqual((s["cycles"][self.cid(4)]["ended"], s["cycles"][self.cid(4)]["c13"]), (self.at(4, 45), {}))
        self.assertIn("requests/b2.json", s["requests"]["b2"]["missing"][0])
        self.assertEqual(s["requests"]["b2"]["made_with"], {"new": 2006, "live": 1006})
        self.assertEqual(len(self.view()["retrains"]), 2)
        if tv.NODE:
            _out, text = self.page()
            self.assertIn("not recorded: the cycle has not ended (as of this import)", text)
            self.assertNotIn("unreadable", text)

    def test_an_import_of_before_still_shows_and_the_next_one_leaves_its_files(self):
        self.run_import()
        old = {n: d for n, d in self.files().items() if n not in ("story.json", "progress.json")}
        folder = os.path.join(self.out, "practice")                     # as an import before l234a left it
        os.remove(os.path.join(folder, "made_up", "story.json"))
        with open(os.path.join(folder, "SHA256SUMS")) as fh:
            rows = [r for r in fh if not r.endswith("/story.json\n")]
        with open(os.path.join(folder, "SHA256SUMS"), "w") as fh:
            fh.writelines(rows)
        self.assertIsNone(self.view()["story"])
        if tv.NODE:
            _out, text = self.page()
            self.assertIn("not recorded at this import; import the run again", text)
            self.assertIn("new 88, live 90 of 300", text)
            self.assertNotIn("unreadable", text)
        self.run_import()
        now = self.files()
        self.assertEqual({n: now[n] for n in old}, old)
        whole = json.loads(now["story.json"])
        # what is whole stays, also when its source is gone or reads differently; what was open is filled in
        self.cycle(9, "no_action_needed")
        self.put("ws/loop_runs/%s/cycle.json" % self.cid(1), dict(self.source("ws/loop_runs/%s/cycle.json" % self.cid(1)), state="CHANGED"))
        shutil.rmtree(os.path.join(self.root, "ws/loop_runs", self.cid(3)))
        self.verdicts("warning")
        said = self.run_import()
        s = json.loads(self.files()["story.json"])
        self.assertEqual({k: v for k, v in s["cycles"].items() if k != self.cid(9)}, whole["cycles"])
        self.assertEqual((s["verdicts"], s["cycles"][self.cid(9)]["missing"]), (whole["verdicts"], []))
        self.assertIn("cycles/%s: kept as first imported" % self.cid(1), said)
        self.assertEqual([x for x in s["sources"] if self.cid(9) not in x["part"]], whole["sources"])

    def test_a_held_request_a_program_that_never_began_and_a_source_that_went(self):
        """l235a: a pending request is asked for again; a failed launch is not a run; an open part never loses facts."""
        whole = self.decisions["a1"]
        self.decisions["a1"] = dict({k: v for k, v in whole.items() if k not in ("launch", "approved_at")}, approval_id="a0", outcome="pending", reason="RUN_BUSY")
        self.state()
        for n, end in ((3, [{"event": "launch_failed", "key": "z", "time_utc": self.at(3, 21)}]), (4, [])):
            self.put("ws/loop_runs/%s/children.jsonl" % self.cid(n), "".join(json.dumps(r) + "\n" for r in [
                {"event": "intent", "key": "z", "step": 6, "time_utc": self.at(n, 20)}] + end))
        self.put("ws/loop_runs/%s/context.json" % self.cid(4), "{")
        self.put("ws/loop_runs/%s/children.jsonl" % self.cid(5), self.children(5, [(6, 40, 41)]).replace('"rc": 0', '"rc": 9'))
        self.put(STORE + "requests/c3.json", {"created_at": self.at(7, 5), "evaluation": {"reasoning": "changed"}})
        end = "ws/loop_runs/%s/cycle.json" % self.cid(8)
        self.put(end, dict(self.source(end), state="STOPPED", reason="step_failed"))
        self.run_import()
        self.assertIn("is not the file that WATCHER's record names", self.view()["story"]["requests"]["c3"]["missing"][0])
        self.assertIn("has not decided yet", self.view()["story"]["requests"]["a1"]["missing"][0])
        self.decisions["a1"] = whole
        self.state()
        self.run_import()
        s = self.view()["story"]
        self.assertEqual((s["requests"]["a1"]["decision"], s["requests"]["a1"]["retrain"], s["requests"]["a1"]["missing"]), ("approved", "a1", []))
        self.assertEqual(s["cycles"][self.cid(3)]["programs"], [["6", self.at(3, 20), self.at(3, 21), "not started"]])
        self.assertTrue(s["requests"]["b2"]["missing"])
        if tv.NODE:
            _out, text = self.page()
            for words in ("08:20:00 | Step 6 could not be started", "16:20:00 | Step 6 ran; its end is not recorded", "08:40:00 | Step 6 ran until 2024-01-03 08:41:00, exit code 9",
                          "2024-01-03 midday: Chapter 13: no action needed; a program did not end as usual", "2024-01-04 evening: Chapter 13: no action needed; the cycle ended: stopped"):
                self.assertIn(words, text)
            self.assertLess(text.index("16:06:00 | WATCHER: approved"), text.index("16:40:00 | Step 6 ran"))
            self.assertNotIn("unreadable", text)
        os.remove(os.path.join(self.root, STORE, "state.json"))
        self.run_import()
        self.assertEqual(self.view()["story"]["requests"], s["requests"])

    def test_the_later_verdict_stands_beside_the_trainings_own_with_its_time(self):
        self.run_import()
        x = self.view()
        report = {f["family"]: f["report"]["value"] for f in x["first"]["training"]["families"]}
        self.assertEqual(x["story"]["verdicts"][report["catboost"]], {"missing": [], "verdict": "critical", "issues": ["Early stop ratio 0.00"], "at": MADE})
        self.assertEqual(x["story"]["verdicts"][report["xgboost"]]["verdict"], "ok")
        if tv.NODE:
            _out, text = self.page()
            own, later = (next(r for r in text.splitlines() if r.startswith(w)) for w in ("Chapter 14's verdict |", "Chapter 14's later verdict"))
            self.assertEqual(own.count("critical: Severe overfitting"), 4)
            self.assertIn("not known during the training", later)
            self.assertEqual((later.count("critical: Early stop ratio 0.00 (made 2024-03-01 00:00:00 UTC)"), later.count("ok (made 2024-03-01 00:00:00 UTC)")), (1, 3))
        shutil.rmtree(self.out)
        os.remove(os.path.join(self.root, "chapter14_verdicts.json"))
        self.run_import()
        self.assertIn("chapter14_verdicts.json: No such file", self.view()["story"]["verdicts"][report["catboost"]]["missing"][0])


@unittest.skipUnless(tv.NODE, "node not available in this environment")
class Opened(op.FullHistory):
    """The drawings themselves are checked by FullHistory's own tests, which open the same folds."""

    def test_an_opened_fold_asks_once_and_a_failure_is_named(self):
        self.history(catboost=self.tree("catboost"))
        closed = next(f for f in self.view()["first"]["training"]["families"] if f["family"] == "catboost")["training_history"]
        self.assertEqual((closed["status"], closed["rounds_run"], closed["rounds_recorded"], closed["round_stride"]), ("recorded", 30, 30, 1))
        self.assertFalse({"round", "train_loss", "val_loss", "layers"} & set(closed))
        whole = serve.practice_record("first", "made_up", "first")[1]["record"]
        self.assertEqual(json.loads(json.dumps(whole["training"]["families"][1]["training_history"])), self.histories("first.json")["catboost"])
        out = self.shown(self.opened("catboost"), self.opened("catboost"))
        self.assertEqual(out["fetchCounts"][self.HISTORY], 1)
        self.assertEqual([len(c[0]) for c in self.curves(out["snapshots"]["catboost"])], [30, 30])
        self.assertNotIn("Loading", out["finalHtml"])
        self.assertNotIn(self.HISTORY, self.shown()["fetchCounts"])
        with open(os.path.join(self.out, "practice/made_up/first.json"), "a") as fh:
            view = serve.practice_view()
            fh.write(" ")
        body = json.dumps(serve._non_finite_to_none(view, "", set()))
        code, first = serve.practice_record("first", "made_up", "first")
        for route, words in (({"status": code, "body": json.dumps(first)}, "does not match its fingerprint"), ({"network_error": True}, "could not be loaded")):
            got = tv._run_node_app("training.html", {"/api/o2/practice": {"status": 200, "body": body}, self.HISTORY: route}, [self.opened("catboost")])
            self.assertIn("The full recording is not shown. Reason: ", got["snapshots"]["catboost"])
            self.assertIn(words, got["snapshots"]["catboost"])
        for kind, name in (("first", "retrain-a1"), ("retrain", "first"), ("progress", "progress"), ("story", "story")):
            self.assertEqual(serve.practice_record(kind, "made_up", name)[0], 404)


for _n in [n for n in dir(op.FullHistory) if n.startswith("test_")]:    # they run in their own file
    setattr(Opened, _n, None)

if __name__ == "__main__":
    unittest.main(verbosity=2)
