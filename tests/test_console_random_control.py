"""l229a: the console's comparison of TFM, the random control and mathematical chance. Every tree is made up, in a
temporary folder, by the helpers of tests/test_console_o2_practice.py.
Run: python3 -m pytest tests/test_console_random_control.py -q"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_console_o2_practice as op  # noqa: E402

ip, PRED = op.ip, "ws/data/practice/made-up/predictions/"
MARKER = {"stream": {"stream_id": "made-up"}, "practice": {"schema": "made up"}}
ORDERS = {"midday first": lambda n: n, "evening first": lambda n: ((n + 1) // 2, n % 2),
          "mixed": lambda n: ((n + 1) // 2, (n % 2) ^ ((n + 1) // 2 % 2))}


class Control(op.Shown):
    """Fourteen draws. TFM hits with 300 on every even draw. The control is missing for draw 3, TFM abstained from draw 5,
    and the control hits with 300 on draws 1, 2, 6 and 7."""
    HITS = {1, 2, 6, 7}

    def setUp(self):
        super().setUp()
        self.control()

    def control(self, order="midday first", experiment=None):
        exp = experiment or ip.digest(MARKER)
        self.put("ws/loop_workspace.json", MARKER)
        self.put(PRED + "random_control/master_seed.json", {"experiment": exp, "master_seed": "0" * 64})
        own, sealed, control = "", "", ""
        for n in sorted(range(1, 15), key=ORDERS[order]):
            date, session = self.draw(n)
            for k in (20, 100, 300):
                line = {"baseline_p": k / 1000.0, "k_distinct": k, "ledger_line": n * 1000 + k,
                        "record_sha256": "%064x" % (5 * 10 ** 6 + n * 1000 + k), "target": {"date": date, "session": session}}
                line.update({"state": "ABSTAINED", "reason": "signal_gate", "baseline_p": None, "k_distinct": None} if n == 5 else
                            {"state": "GRADED_HIT" if k == 300 and n % 2 == 0 else "GRADED_MISS"}, arm_id="step6_k%d" % k)
                own += json.dumps(line) + "\n"
        # the control's lines stand the other way round: nothing may go by a line's place
        for n in sorted(set(range(1, 15)) - {3, 5}, key=ORDERS[order], reverse=True):
            date, session = self.draw(n)
            for k in (300, 20, 100):
                name = "%064x" % (n * 1000 + k)
                sealed += json.dumps({"record_sha256": name, "experiment": exp, "arm_id": "random_control_k%d" % k,
                                      "beside_record_sha256": "%064x" % (5 * 10 ** 6 + n * 1000 + k),
                                      "target": {"date": date, "session": session}}) + "\n"
                control += json.dumps({"arm_id": "random_control_k%d" % k, "record_sha256": name, "ledger_line": n * 1000 + k,
                                       "state": "GRADED_HIT" if k == 300 and n in self.HITS else "GRADED_MISS",
                                       "baseline_p": k / 1000.0, "k_distinct": k, "target": {"date": date, "session": session}}) + "\n"
        self.put(PRED + "pool_grades.jsonl", own)
        self.put(PRED + "random_control/sealed_pools.jsonl", sealed)
        self.put(PRED + "random_control/pool_grades.jsonl", control)

    def shown(self):
        self.run_import()
        return {p["k"]: p for p in self.view()["progress"]["pools"]}

    def test_the_same_draws_whatever_the_order_of_the_lines(self):
        for order in ORDERS:
            self.control(order)
            pools = self.shown()
            c = pools[300]["control"]
            self.assertEqual((c["tfm"]["graded"], c["tfm"]["hits"]), (12, 7), order)
            self.assertEqual((c["random"]["graded"], c["random"]["hits"]), (12, 4), order)
            self.assertAlmostEqual(c["tfm"]["expected_hits"], 3.6)
            self.assertEqual((c["played"], c["with_tfm"], c["with_control"]), (14, 13, 12))     # the abstained draw is kept
            self.assertEqual(c["without_control"], ["2024-01-02 midday", "2024-01-03 midday"])
            self.assertEqual(pools[300]["parts"][0]["graded"], 13)                              # TFM's own figure stays

    def test_the_hits_are_joined_draw_by_draw(self):
        """One more TFM hit on the draw without a control changes TFM's figure, not the comparison."""
        before = self.shown()[300]
        text = open(os.path.join(self.root, PRED + "pool_grades.jsonl")).read().splitlines()
        for i, line in enumerate(text):
            row = json.loads(line)
            if row["ledger_line"] == 3300:
                text[i] = json.dumps(dict(row, state="GRADED_HIT"))
        self.put(PRED + "pool_grades.jsonl", "\n".join(text) + "\n")
        after = self.shown()[300]
        self.assertEqual(after["parts"][0]["hits"], before["parts"][0]["hits"] + 1)
        self.assertEqual(after["control"], before["control"])

    def test_a_control_of_another_experiment_is_not_shown(self):
        self.control(experiment="f" * 64)
        for pool in self.shown().values():
            self.assertEqual(pool["control"]["status"], "not_recorded")
            self.assertIn("another experiment", pool["control"]["reason"])
            self.assertEqual(pool["parts"][0]["graded"], 13)

    def test_a_damaged_line_costs_its_own_draw_and_a_failed_start_is_said(self):
        for name in ("sealed_pools.jsonl", "pool_grades.jsonl"):
            self.control()
            path = os.path.join(self.root, PRED, "random_control", name)
            text = open(path).read()
            self.put(PRED + "random_control/" + name, '{"arm_id": "rand#TORN-TAIL-CLOSED\n' + text)
            self.assertEqual(self.shown()[300]["control"]["random"]["graded"], 12, name)
        self.put(PRED + "random_control/pool_grades.jsonl", "[" * 100000 + "\n")
        self.assertEqual(self.shown()[300]["parts"][0]["graded"], 13)       # TFM's own figure stays
        op.shutil.rmtree(os.path.join(self.root, PRED + "random_control"))
        self.put("ws/watcher_policies.json", {"random_control": {"mode": "practice"}})
        self.assertIn("switched on: no master seed can be read: its start failed", self.shown()[300]["control"]["reason"])

    def change(self, name, one):
        """Every line of a file through `one`, which gives back a row or, for a torn line, a text."""
        path = os.path.join(self.root, PRED, name)
        rows = [one(json.loads(x)) for x in open(path).read().splitlines()]
        self.put(PRED + name, "".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))

    def figures(self):
        return {k: (p["control"]["tfm"]["graded"], p["control"]["random"]["graded"], p["control"]["with_control"],
                    [(len(x["draws"]), x["reason"]) for x in p["control"]["left_out"]]) for k, p in self.shown().items()}

    def test_a_pair_needs_the_seal_that_stands_beside_tfms_own_line(self):
        """Q3 (a), Beta X-RANDOM-CONTROL R1: TFM's grades of another run beside this run's controls make no pair."""
        self.assertEqual(self.figures(), dict.fromkeys((20, 100, 300), (12, 12, 12, [])))
        self.change("pool_grades.jsonl", lambda r: dict(r, record_sha256="%064x" % (9 * 10 ** 6 + r["ledger_line"])))
        other = (0, 0, 0, [(12, "it was sealed beside another line than TFM's graded one")])
        self.assertEqual(self.figures(), dict.fromkeys((20, 100, 300), other))
        self.control()                      # one line that names no hash at all, on both sides
        self.change("pool_grades.jsonl", lambda r: {n: v for n, v in r.items() if n != "record_sha256"})
        self.change("random_control/sealed_pools.jsonl", lambda r: {n: v for n, v in r.items() if n != "beside_record_sha256"})
        self.assertEqual(self.figures(), dict.fromkeys((20, 100, 300), other))
        for wrong in ({"arm_id": "random_control_k20"}, {"target": {"date": "2024-01-01", "session": "midday"}}, {"experiment": "f" * 64}):
            self.control()                  # draw 7 with 300: the seal is of another arm, another draw, another experiment
            self.change("random_control/sealed_pools.jsonl",
                        lambda r: dict(r, **wrong) if r["record_sha256"] == "%064x" % 7300 else r)
            got = self.figures()
            self.assertEqual((got[300][:3], got[20][:3], got[100][:3]), ((11, 11, 11), (12, 12, 12), (12, 12, 12)), wrong)

    def test_tfms_coverage_stands_without_a_control(self):
        """Q3 (b): the folder is gone, or its files are of another experiment; draws played and TFM's own count stay."""
        self.control(experiment="f" * 64)
        foreign = self.shown()
        op.shutil.rmtree(os.path.join(self.root, PRED + "random_control"))
        for pools, why in ((foreign, "another experiment"), (self.shown(), "sealed no random control pools")):
            for pool in pools.values():
                c = pool["control"]
                self.assertEqual((c["played"], c["with_tfm"], c["status"]), (14, 13, "not_recorded"))
                self.assertIn(why, c["reason"])
                self.assertNotIn("tfm", c)

    def test_a_torn_seal_costs_its_own_pair(self):
        """Q3 (c): the seal of draw 7 with 300 is torn or gone, its grade is there."""
        for torn in ('{"arm_id": "rand#TORN-TAIL-CLOSED', ""):
            self.control()
            self.change("random_control/sealed_pools.jsonl", lambda r: torn if r["record_sha256"] == "%064x" % 7300 else r)
            self.assertEqual(self.figures(), {20: (12, 12, 12, []), 100: (12, 12, 12, []), 300: (
                11, 11, 11, [(1, "its own sealed line is missing or damaged, or is of another experiment")])})
            c = self.shown()[300]["control"]
            self.assertEqual((c["random"]["hits"], c["tfm"]["hits"], c["played"], c["with_tfm"]), (3, 7, 14, 13))
            self.assertIn("2024-01-04 midday", c["without_control"])

    @unittest.skipUnless(op.tv.NODE, "node not available in this environment")
    def test_the_page_says_what_is_left_out_and_keeps_the_coverage(self):
        self.change("random_control/sealed_pools.jsonl", lambda r: "{" if r["record_sha256"] == "%064x" % 7300 else r)
        text = self.page()
        self.assertIn("Random control left out for 2024-01-04 midday: its own sealed line is missing or damaged", text)
        self.assertIn("No counted random control for: 2024-01-02 midday, 2024-01-03 midday.", text[text.index("pool of 300\n"):])  # not named twice
        self.assertIn("small grey dot below = miss; tall bar = hit (orange)", text)
        op.shutil.rmtree(os.path.join(self.root, PRED + "random_control"))
        self.assertEqual(self.page().count("Coverage: draws played 14, with a TFM prediction 13, with a random control not recorded."), 3)

    @unittest.skipUnless(op.tv.NODE, "node not available in this environment")
    def test_the_page_names_the_three(self):
        text = self.page()
        card = text[text.index("pool of 300\n"):]
        self.assertIn("TFM | 12 | 7 | 58.3%", card)
        self.assertIn("random control (numbers picked at random) | 12 | 4 | 33.3%", card)
        self.assertIn("mathematical chance (calculated) | 12 | 3.60 | 30.0%", card)
        self.assertIn("Coverage: draws played 14, with a TFM prediction 13, with a random control 12.", card)
        self.assertIn("No counted random control for: 2024-01-02 midday, 2024-01-03 midday.", card)
        self.assertEqual(text.count("A single random control fluctuates by itself."), 3)

    @unittest.skipUnless(op.tv.NODE, "node not available in this environment")
    def test_a_run_without_controls_reads_not_recorded(self):
        op.shutil.rmtree(os.path.join(self.root, PRED + "random_control"))
        text = self.page()
        self.assertEqual(text.count("Random control: not recorded: this run sealed no random control pools"), 3)
        self.assertNotIn("numbers picked at random", text)


for _name in dir(op.Shown):                 # only the helpers of the parent, not its tests
    if _name.startswith("test_") and _name not in vars(Control):
        setattr(Control, _name, None)

if __name__ == "__main__":
    unittest.main()
