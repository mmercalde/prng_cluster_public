#!/usr/bin/env python3
"""l207a: the attribution records of a practice run's cycles in the console: import, route, page, and what is missing.

The records are real ones of a made-up run: tests/fixtures/practice_attribution_l207a.zip holds four cycles, played with
tests/test_loop_attribution.py's own helpers (made-up draws, 102 survivors, a small net with random weights). Cycles 1
and 3 have their record (0 and 2 graded draws), cycle 2 sealed a pool and has none, cycle 4 has not ended.
Run: python3 -m pytest tests/test_console_attribution_view.py -q
"""
import glob
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import sys
import threading
import unittest
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_console_o2_practice as practice  # noqa: E402
from scripts.diagnostics import e2e_miss_report as miss  # noqa: E402

ip, serve, tv = practice.ip, practice.serve, practice.tv
FIXTURE = os.path.join(practice.TESTS, "fixtures", "practice_attribution_l207a.zip")
ON = {"loop_attribution": {"mode": "practice"}}


class Base(practice.Base):
    def setUp(self):
        super().setUp()
        with zipfile.ZipFile(FIXTURE) as z:
            z.extractall(os.path.join(self.root, "ws"))
        self.cycles = [os.path.relpath(p, self.root) for p in sorted(glob.glob(os.path.join(self.root, "ws/loop_runs/cyc_*")))]
        self.names = [os.path.basename(c) for c in self.cycles]
        self.put("ws/watcher_policies.json", ON)

    def source(self, rel):
        return os.path.join(self.root, rel)

    def rewrite(self, folder, name, data):
        """Another content of one file of a record, with its new sum in record.json."""
        own = self.source(folder + "/attribution/")
        with open(own + name, "wb") as fh:
            fh.write(data)
        rec = json.load(open(own + "record.json"))
        rec["outputs"][name] = hashlib.sha256(data).hexdigest()
        self.put(folder + "/attribution/record.json", rec)

    def index(self):
        return {c["cycle"]: c.get("reason") for c in self.view()["progress"]["attribution"]}

    def kept(self, i):
        code, body = serve.practice_attribution("made_up", self.names[i])
        self.assertEqual((code, body["states"]), (200, ["ok"]), body.get("error"))
        return body["record"]

    def page(self, actions=()):
        routes = {"/api/o2/practice": serve.practice_view()}
        for name in self.names:
            routes["/api/o2/practice/attribution/made_up/" + name] = serve.practice_attribution("made_up", name)[1]
        out = tv._run_node_app("training.html", {k: {"status": 200, "body": json.dumps(v)} for k, v in routes.items()}, list(actions))
        html = out["finalHtml"]
        html = re.sub(r"</t[dh]>", " | ", re.sub(r"</(tr|p|h\d|table|summary|div)>", "\n", html[html.index('id="practice-root"'):]))
        text = re.sub(r"<[^>]+>", "", html)
        return text[text.index("What the model leaned on"):text.index("First training\n")]


class Imported(Base):
    def test_a_finished_record_is_kept_as_the_cycle_wrote_it(self):
        before = self.snapshot()
        said = self.run_import()
        self.assertEqual(self.snapshot(), before)                       # nothing is written into the run
        self.assertIn("attribution records: 2 of 4 cycles", said)
        rec = self.kept(2)
        own = self.source(self.cycles[2] + "/attribution/")
        made = json.load(open(own + "record.json"))
        self.assertEqual(rec["model"], {"family": made["model_type"], "checkpoint_sha256": made["checkpoint_sha256"]})
        self.assertEqual((rec["draw"], rec["graded_draws"]), ("2023-06-25:evening", 2))
        with np.load(own + "survivors.npz") as z:
            seed, rank, share, names = (z[n] for n in ("seed", "rank", "signed_share", "feature_names"))
        names = names.tolist()
        self.assertEqual([r[0] for r in rec["survivors"]], list(range(1, 103)))
        for row in rec["survivors"]:
            i = rank.tolist().index(row[0])
            self.assertEqual(row[1], seed[i])
            want = sorted(share[i].tolist(), key=abs, reverse=True)[:10]
            np.testing.assert_allclose(row[3::2], want, atol=5.1e-5)
            np.testing.assert_allclose([share[i][names.index(rec["features"][j][0])] for j in row[2::2]], want, atol=1e-7)
        self.assertEqual(sorted(f[0] for f in rec["features"]), sorted(names))
        for name, size, signed, _same in rec["features"]:
            self.assertAlmostEqual(size, float(abs(share[:, names.index(name)]).mean()), 4)
            self.assertAlmostEqual(signed, float(share[:, names.index(name)].mean()), 4)
        self.assertEqual([f[1] for f in rec["features"]], sorted((f[1] for f in rec["features"]), reverse=True))
        self.assertEqual({f[0] for f in rec["features"] if f[3]}, set())   # LL-8 counted several values in every input
        first = {n: open(os.path.join(self.out, "practice/made_up", n), "rb").read() for n in
                 ("first.json", "attribution-%s.json" % self.names[2])}
        shutil.rmtree(self.source(self.cycles[2]))                      # an earlier record stays when its source is gone
        self.run_import()
        for n, data in first.items():
            self.assertEqual(open(os.path.join(self.out, "practice/made_up", n), "rb").read(), data)
        self.assertIsNone(self.index()[self.names[2]])

    def test_a_record_that_does_not_fit_is_not_taken_and_is_named(self):
        own = self.cycles[2] + "/attribution/"
        whole = {n: open(self.source(own + n), "rb").read() for n in ("record.json", "survivors.npz", "report/result.json", "spec.json")}
        with np.load(io.BytesIO(whole["survivors.npz"])) as z:
            table = dict(z)

        def npz(**change):
            out = io.BytesIO()
            np.savez_compressed(out, **dict(table, **change))
            return out.getvalue()
        cases = [("survivors.npz", lambda: self.put(own + "spec.json", "{}"), "spec.json is not the file its record names"),
                 ("missing", lambda: os.remove(self.source(own + "report/result.json")), "No such file"),
                 ("half", lambda: self.put(own + "record.json", whole["record.json"].decode()[:200]), "half written"),
                 ("no record.json yet", lambda: os.remove(self.source(own + "record.json")), "No such file"),
                 ("ranks", lambda: self.rewrite(self.cycles[2], "survivors.npz", npz(rank=table["rank"] * 0 + 1)), "not whole"),
                 ("model", lambda: self.rewrite(self.cycles[2], "survivors.npz", npz(checkpoint_sha256=np.array("0" * 64))), "another model"),
                 ("no table", lambda: self.rewrite(self.cycles[2], "survivors.npz", b"PK no zip"), "damaged"),
                 ("other cycle", lambda: self.put(own + "record.json", dict(json.loads(whole["record.json"]), cycle_id="x")), "not this cycle's")]
        for what, spoil, words in cases:
            with self.subTest(what):
                spoil()
                self.run_import()
                self.assertIn(words, self.index()[self.names[2]])
                self.assertIsNone(self.index()[self.names[0]])          # the others are taken all the same
                self.assertEqual(serve.practice_attribution("made_up", self.names[2])[0], 404)
                for n, data in whole.items():
                    with open(self.source(own + n), "wb") as fh:
                        fh.write(data)
        self.put(self.cycles[2] + "/context.json", {"target_draw": {"date": "2023-01-01", "session": "midday"}})
        self.run_import()
        self.assertIn("not the file the record was made from", self.index()[self.names[2]])

    def test_the_cache_limit_holds_and_names_what_it_leaves_out(self):
        self.run_import()
        first, size = (os.path.getsize(os.path.join(self.out, "practice/made_up", n)) for n in
                       ("first.json", "attribution-%s.json" % self.names[2]))
        shutil.rmtree(self.out)
        self.addCleanup(setattr, ip.o2v, "CACHE_MAX_BYTES", ip.o2v.CACHE_MAX_BYTES)
        ip.o2v.CACHE_MAX_BYTES = ip.LISTS + first + int(1.5 * size)     # one record, not two
        self.run_import()
        self.assertIsNone(self.index()[self.names[0]])
        self.assertIn("no room left", self.index()[self.names[2]])
        self.assertIsNotNone(self.view()["first"])

    def test_a_value_that_is_not_a_number_leaves_out_this_record_only(self):
        rel = self.cycles[2] + "/attribution/report/attribution_cycle.json"
        report = json.load(open(self.source(rel)))
        row = {"feature": report["namespaces"]["per_seed"][0], "point": float("nan"), "ci95": [0, 1]}
        report["contrasts"]["loop/midday"] = {"cohorts": {"20": {"C1": {
            "H": {"draws": 20}, "M": {"draws": 20}, "abstained": False, "features": [row], "selection_reference": [row]}}}}
        self.rewrite(self.cycles[2], "report/attribution_cycle.json", json.dumps(report).encode())
        said = self.run_import()
        self.assertIn(self.names[2] + "/attribution/ holds a value that is not a number", self.index()[self.names[2]])
        self.assertIn(self.index()[self.names[2]], said)
        self.assertIsNone(self.index()[self.names[0]])
        self.assertIsNotNone(self.view()["first"])

    def test_an_import_over_the_limit_says_so_and_the_runbooks_way_makes_room(self):
        self.assertNotIn("OVER THE LIMIT", self.run_import())
        old = os.path.join(self.out, "practice/made_up")
        self.addCleanup(setattr, ip.o2v, "CACHE_MAX_BYTES", ip.o2v.CACHE_MAX_BYTES)
        ip.o2v.CACHE_MAX_BYTES = sum(os.path.getsize(os.path.join(d, f)) for d, _dirs, names in os.walk(self.out) for f in names) + 9000
        second = {"id": "second", "workspace": None}                    # its first training alone passes the limit
        self.assertIn("OVER THE LIMIT", self.run_import(**second))      # the first run is off the list: that frees nothing
        with open(practice.RUNBOOK, encoding="utf-8") as fh:
            self.assertIn("How to make room", fh.read())
        shutil.move(old, os.path.join(self.tmp, "moved_away"))
        self.assertNotIn("OVER THE LIMIT", self.run_import(**second))
        self.assertEqual((self.view()["id"], len(serve.practice_view()["experiments"])), ("second", 1))

    def test_a_source_changed_after_its_import_and_a_tiny_share_are_told(self):
        self.assertEqual([ip.short(v, 4) for v in (0.12345, -0.00003, 0.0)], [0.1235, -0.00003, 0.0])
        self.run_import()
        with open(self.source(self.cycles[2] + "/attribution/survivors.npz"), "ab") as fh:
            fh.write(b"x")
        self.assertIn("attribution-%s.json: kept as first imported" % self.names[2], self.run_import())
        self.kept(2)

    def test_a_record_changed_after_the_import_is_not_shown(self):
        self.run_import()
        with open(os.path.join(self.out, "practice/made_up/attribution-%s.json" % self.names[2]), "a") as fh:
            fh.write(" ")
        body = serve.practice_attribution("made_up", self.names[2])[1]
        self.assertIsNone(body["record"])
        self.assertIn("does not match its fingerprint", body["error"])
        for bad in ("../first", "x"):
            self.assertEqual(serve.practice_attribution("made_up", bad)[0], 404)


class Served(Base):
    def test_the_route_answers_over_http(self):
        self.run_import()
        server = serve.make_server(0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        for tail, code, draw in (("made_up/" + self.names[2], 200, "2023-06-25:evening"), ("made_up/" + self.names[1], 404, None),
                                 ("made_up/x/y", 404, None), ("..%2f..", 404, None)):
            talk = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            talk.request("GET", "/api/o2/practice/attribution/" + tail)
            got = talk.getresponse()
            body = json.loads(got.read())
            talk.close()
            self.assertEqual((got.status, (body.get("record") or {}).get("draw")), (code, draw), tail)


@unittest.skipUnless(tv.NODE, "node not available in this environment")
class Shown(Base):
    def compared(self):
        """LL-8's own comparison on made-up votes, put into the report of cycle 3: 40 draws, 20 of them with a hit."""
        rel = self.cycles[2] + "/attribution/report/attribution_cycle.json"
        report = json.load(open(self.source(rel)))
        names = report["namespaces"]["per_seed"]
        rng = np.random.default_rng(3)
        votes = np.zeros((102, 40), dtype=bool)
        votes[:20, :20], votes[20:, 20:] = rng.random((20, 20)) < 0.3, rng.random((82, 20)) < 0.1
        votes[0, :20] = True
        got = miss.contrasts(votes, rng.normal(size=(102, len(names))), np.arange(20), names,
                             {"min_pairs": 20, "min_draws": 10, "min_survivors": 5}, 200, rng)
        report["contrasts"]["loop/midday"] = {"draws": 40, "cohorts": {"20": got}}
        report["namespaces"]["per_run"][0]["distinct_values"] = 1
        self.rewrite(self.cycles[2], "report/attribution_cycle.json", json.dumps(report).encode())
        return got["C1"]

    def test_the_page_shows_a_chosen_draw(self):
        c1 = self.compared()
        self.put("learn/x/cmp-neural_net/best_model.pth", "made up")
        self.run_import()
        rec = self.kept(2)
        text = self.page()
        self.assertIn("Pool for 2023-06-25 evening. Model: neural_net, not found among the trainings shown", text)
        self.assertIn("It ranked 102 survivors", text)
        for words in ("ranks 1 to 20", "ranks 21 to 100", "ranks 101 to 102", "midday, pool of 20: 20 draws with a hit, 20 without; the 10 largest of ",
                      "evening, pool of 20: 0 draws with a hit, 1 without: not recorded: too few to compare",
                      "It does not say why a number was drawn or why a pool hit"):
            self.assertIn(words, text)
        rows = [[c.strip() for c in line.split("|")] for line in text.splitlines() if "|" in line]
        for r in (rec["survivors"][0], rec["survivors"][101]):
            shown = [x for x in rows if x[:2] == [str(r[0]), str(r[1])]]
            self.assertEqual(len(shown), 1)
            name, share = shown[0][2].split(", ")[0].split(" ")
            self.assertEqual((name, share[0]), (rec["features"][r[2]][0], "+" if r[3] > 0 else "\u2212"))
            self.assertAlmostEqual(float(share[1:-1]), abs(r[3]) * 100, delta=0.051)
        top = c1["features"][0]
        shown = [x for x in rows if x[0] == top["feature"] and len(x) == 5][0]
        self.assertAlmostEqual(float(shown[1]), top["point"], 3)
        alone = {f["feature"]: f["point"] for f in c1["selection_reference"]}
        self.assertAlmostEqual(float(shown[3]), alone[top["feature"]], 3)
        self.assertEqual(text.count("yes: it cannot order them"), 1)
        self.assertNotRegex(text.lower(), r"\bcause|because|explains why")
        self.assertNotIn("unreadable", text)

    def test_another_draw_can_be_chosen_and_no_graded_draw_is_said(self):
        self.run_import()
        text = self.page([{"type": "select_record", "name": "a", "id": "practice-draw-made_up", "index": self.names[0]}])
        self.assertIn("Pool for 2023-06-24 evening.", text)
        self.assertIn("not recorded: no pool that this model made has a graded draw yet", text)
        self.assertNotIn("Over all 0", text)

    def test_the_model_is_named_by_the_training_that_made_it(self):
        self.run_import()
        view = serve.practice_view()
        family = view["experiments"][0]["first"]["training"]["families"][0]
        family["checkpoint"] = {"status": "recorded", "value": self.kept(2)["model"]["checkpoint_sha256"]}
        real, serve.practice_view = serve.practice_view, lambda: view
        self.addCleanup(setattr, serve, "practice_view", real)
        self.assertIn("Model: neural_net, from the first training.", self.page())

    def test_what_is_missing_is_named(self):
        self.run_import()
        text = self.page()
        self.assertIn("not recorded for 1 of 4 cycles (pool for 2023-06-25 midday): its report failed, was cut or was never started", text)
        self.assertIn("not recorded for 1 of 4 cycles (pool for 2023-06-26 midday): the cycle has not ended", text)
        for i in (0, 2):
            shutil.rmtree(self.source(self.cycles[i] + "/attribution"))
        for settings, words in (({}, "the run was set up before they existed"), ({"loop_attribution": {"mode": "off"}}, "(loop_attribution: off)"),
                                (None, "its settings file is not here")):
            self.put("ws/watcher_policies.json", settings) if settings is not None else os.remove(self.source("ws/watcher_policies.json"))
            shutil.rmtree(self.out)
            self.run_import()
            text = self.page()
            self.assertIn("not recorded for 3 of 4 cycles", text)
            self.assertIn(words, text)
            self.assertNotIn("|", text)                                 # no table, so no empty one
            self.assertNotIn("0.0%", text)
        end = json.load(open(self.source(self.cycles[1] + "/cycle.json")))
        self.put(self.cycles[1] + "/cycle.json", dict(end, state="STOPPED", reason="version_gap"))
        self.run_import()
        self.assertIn("did not end with a sealed pool that was read back (STOPPED, version_gap)", self.page())
        self.put("ws/watcher_policies.json", ON)
        shutil.rmtree(self.source(self.cycles[3]))                      # cycle 3 is now the newest, and its report is being written
        os.makedirs(self.source("ws/data/attribution_work"))
        self.run_import()
        self.assertIn("its report was being written at this import, or it was cut", self.page())

    def test_a_cycle_that_stopped_after_a_seal_is_not_said_to_have_sealed_nothing(self):
        end = json.load(open(self.source(self.cycles[1] + "/cycle.json")))
        for state, reason, words in (("STOPPED", "partial_seal", "did not end with a sealed pool that was read back (STOPPED, partial_seal)"),
                                     ("COMPLETE_ABSTAINED", "sealed", "sealed an abstention and no pool (COMPLETE_ABSTAINED)")):
            self.put(self.cycles[1] + "/cycle.json", dict(end, state=state, reason=reason))
            self.run_import()
            text = self.page()
            self.assertIn(words, text)
            self.assertNotIn("sealed no pool", text)

    def test_no_room_and_no_workspace_have_their_own_words(self):
        self.addCleanup(setattr, ip, "MAX_FILES", ip.MAX_FILES)
        ip.MAX_FILES = 5
        self.run_import()
        self.assertIn("not taken into the console for 2 of 4 cycles", self.page())
        shutil.rmtree(self.out)
        self.run_import(workspace=None)
        self.assertIn("names no workspace, so its cycles were not looked for", self.page())

    def test_an_import_from_before_says_so(self):
        self.run_import()
        view = serve.practice_view()
        del view["experiments"][0]["progress"]["attribution"]
        real, serve.practice_view = serve.practice_view, lambda: view
        self.addCleanup(setattr, serve, "practice_view", real)
        self.assertIn("import it again", self.page())


@unittest.skipIf(shutil.which("rsync") is None, "needs rsync")
class Copied(practice.Copied, Base):
    """The copy to SER8 takes these records too (the two inherited tests run with them in the cache)."""

    def copy(self, dest):
        p = super().copy(dest)
        if p.returncode == 0:
            for i in (0, 2):
                name = "practice/made_up/attribution-%s.json" % self.names[i]
                self.assertEqual(open(os.path.join(dest, name), "rb").read(), open(os.path.join(self.out, name), "rb").read())
        return p


if __name__ == "__main__":
    unittest.main()
