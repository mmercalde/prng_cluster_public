"""Tests for Observation Console phase O1 (row B110). Standard library unittest only.

Run from the repo root, either way:
  python3 tests/test_observation_console_o1.py -v
  python3 -m unittest tests.test_observation_console_o1 -v
"""
import ast
import hashlib
import html.parser
import json
import os
import re
import shutil
import tempfile
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONSOLE = os.path.join(ROOT, "observation_console")
FIXTURES = os.path.join(CONSOLE, "fixtures")
STATIC = os.path.join(CONSOLE, "static")
sys.path.insert(0, CONSOLE)
import serve  # noqa: E402

FORBIDDEN = ("gpu_monitor", "gpu_data_collector", "system_monitor", "ProgressWriter",
             "cluster_status", "sqlite3", "optuna")
# The one exception: the practice import reads a finished search from a temporary copy, never from the database itself
# (O0_RECONCILIATION_20261130.md, "Never read live"); test_console_run_story_more.py holds it to that.
COPIES_ONLY = ("sqlite3", os.path.join("ingest", "import_practice.py"))

# Audit hook: records every file the process opens while RECORDING is set.
RECORDING = threading.Event()
OPENED = []


def _audit(event, args):
    if RECORDING.is_set() and event == "open" and args and isinstance(args[0], (str, bytes)):
        p = args[0].decode() if isinstance(args[0], bytes) else args[0]
        OPENED.append(os.path.realpath(p))


sys.addaudithook(_audit)


def _get(port, path):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _copy_epoch():
    with open(os.path.join(FIXTURES, "SYNTHETIC_copy_manifest.json"), encoding="utf-8") as fh:
        t = next(iter(json.load(fh)["copies"].values()))["copy_time"]
    return serve._parse_iso(t)


COPY_EPOCH = _copy_epoch()

# s144a: figures the server derives for each pool-hit probability (never pool contents).
S144A_SERVED = {"pool_hit_probability_pct", "luck_probability", "luck_pct", "difference_vs_luck",
                "difference_vs_luck_text", "calibration_label"}
S144A_LUCK = {20: "2.0%", 50: "5.0%", 100: "10.0%", 300: "30.0%"}
S144A_CAL = re.compile(r"^(UNCALIBRATED estimate|calibrated on [1-9][0-9]* graded draws)$")


class _Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._clock = serve.CLOCK
        serve.CLOCK = lambda: COPY_EPOCH + 60  # fixtures read as a fresh copy (s141a, F-8)
        cls.srv = serve.make_server(0)
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        serve.CLOCK = cls._clock

    def panel(self, pid):
        code, body = _get(self.port, "/api/panel/" + pid)
        self.assertEqual(code, 200)
        return json.loads(body)


class ServerCase(_Server):
    def test_binds_loopback_only(self):
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")
        self.assertEqual(serve.BIND_HOST, "127.0.0.1")

    def test_every_panel_has_sha256_and_synthetic_label(self):
        for pid, spec in serve.PANELS.items():
            env = self.panel(pid)
            self.assertIn("SYNTHETIC", env["synthetic_label"], pid)
            for key in ("source_file", "sha256", "copy_time", "file_mtime", "states"):
                self.assertIn(key, env, pid)
            path = os.path.join(FIXTURES, spec["file"])
            if os.path.exists(path):
                with open(path, "rb") as fh:
                    raw = fh.read()
                self.assertEqual(env["sha256"], hashlib.sha256(raw).hexdigest(), pid)
                self.assertIn(b"SYNTHETIC", raw, pid)
                self.assertNotEqual(env["copy_time"], "not available", pid)

    def test_missing_file_is_not_available(self):
        spec = serve.PANELS["q4_sealed_pool_grades"]
        self.assertFalse(os.path.exists(os.path.join(FIXTURES, spec["file"])))
        env = self.panel("q4_sealed_pool_grades")
        self.assertEqual(env["states"], ["not available"])
        self.assertEqual(env["sha256"], "not available")
        self.assertIsNone(env["data"])

    def test_states_in_words(self):
        self.assertEqual(self.panel("ch13_cycle_history")["states"], ["unreadable"])
        self.assertIn("DEVELOPMENT", self.panel("q4_learning_curves")["states"])
        fleet = self.panel("fleet_strip")
        self.assertTrue(any(s.startswith("stale") for s in fleet["states"]))
        self.assertEqual([h["state"] for h in fleet["data"]["hosts"]], ["ok", "ok", "stale"])

    def test_q1_aggregate_only(self):
        d = self.panel("q1_candidate_landscape")["data"]
        for p in d["pools"]:
            self.assertEqual(set(p), S144A_SERVED | {"pool_id", "arm", "pool_size_k", "identity", "outcome_state",
                                                     "created", "pool_hit_probability", "calibration_state",
                                                     "calibration_n", "probability_steps"})
        self.assertIn("SYNTHETIC", d["synthetic_practice_landscape"]["label"])
        self.assertIn("NOT a probability", d["synthetic_practice_landscape"]["quantity"])

    def test_every_fixture_labelled_synthetic(self):
        for name in os.listdir(FIXTURES):
            if name == ".gitignore":
                continue
            self.assertTrue(name.startswith("SYNTHETIC_"), name)
            with open(os.path.join(FIXTURES, name), "rb") as fh:
                self.assertIn(b"SYNTHETIC", fh.read(), name)

    def test_training_placeholder_and_pages(self):
        for path in ("/", "/static/app.js", "/static/style.css", "/training", "/api/panels"):
            code, body = _get(self.port, path)
            self.assertEqual(code, 200, path)
        self.assertIn(b"CD-21", _get(self.port, "/training")[1])

    def test_traversal_refused(self):
        for path in ("/static/../serve.py", "/api/panel/../../serve", "/api/panel/%2e%2e%2fserve",
                     "/../../etc/passwd", "/fixtures/SYNTHETIC_q4_walkforward.json"):
            code, _ = _get(self.port, path)
            self.assertEqual(code, 404, path)

    def test_no_path_outside_fixtures_opened(self):
        paths = ["/", "/static/app.js", "/static/style.css", "/training", "/api/panels"] + \
                ["/api/panel/" + p for p in serve.PANELS] + ["/static/../serve.py", "/api/panel/nope"]
        del OPENED[:]
        RECORDING.set()
        try:
            for p in paths:
                _get(self.port, p)
        finally:
            RECORDING.clear()
        fix, stat = os.path.realpath(FIXTURES), os.path.realpath(STATIC)
        self.assertTrue(OPENED, "audit hook saw no opens")
        outside = [p for p in OPENED
                   if os.path.commonpath([p, fix]) != fix and os.path.commonpath([p, stat]) != stat]
        self.assertEqual(outside, [])
        self.assertTrue(any(os.path.commonpath([p, fix]) == fix for p in OPENED))


class _PrivateFixtures(_Server):
    """Each test runs on a private copy of fixtures/, so the shipped fixtures are never touched."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="s141a_fix_")
        self.fix = os.path.join(self.tmp, "fixtures")
        shutil.copytree(FIXTURES, self.fix)
        self._fixdir, serve.FIXTURES_DIR = serve.FIXTURES_DIR, self.fix

    def tearDown(self):
        serve.FIXTURES_DIR = self._fixdir
        for d, _, files in os.walk(self.tmp):
            os.chmod(d, 0o755)
            for f in files:
                if not os.path.islink(os.path.join(d, f)):
                    os.chmod(os.path.join(d, f), 0o644)
        shutil.rmtree(self.tmp)

    def path(self, name):
        return os.path.join(self.fix, name)

    def edit_json(self, name, fn, refresh=True):
        with open(self.path(name), encoding="utf-8") as fh:
            doc = json.load(fh)
        fn(doc)
        with open(self.path(name), "w", encoding="utf-8") as fh:
            json.dump(doc, fh)
        if refresh:
            self.refresh(name)

    def refresh(self, name, **fields):
        def upd(m):
            with open(self.path(name), "rb") as fh:
                m["copies"][name]["sha256_at_copy"] = hashlib.sha256(fh.read()).hexdigest()
            m["copies"][name].update(fields)
        self.edit_json("SYNTHETIC_copy_manifest.json", upd, refresh=False)

    def assert_up(self):
        self.assertEqual(_get(self.port, "/api/panels")[0], 200)
        self.assertEqual(_get(self.port, "/")[0], 200)



class Fixes141a(_PrivateFixtures):
    """One test per s141a fix of attack s140a (F-3..F-9, F-12, F-14, F-15)."""

    def test_f3_unreadable_fixture(self):
        os.chmod(self.path("SYNTHETIC_q2_model_diagnostics.json"), 0)
        env = self.panel("q2_model_diagnostics")
        self.assertEqual(env["states"], ["unreadable"])
        self.assertTrue(env["error"].startswith("fixture unreadable: PermissionError"), env["error"])
        self.assertIsNone(env["data"])
        self.assertEqual(self.panel("q3_selfplay_activity")["states"], ["ok"])  # that panel only
        self.assert_up()

    def test_f4_unreadable_manifest(self):
        os.chmod(self.path("SYNTHETIC_copy_manifest.json"), 0)
        for pid in ("q2_model_diagnostics", "fleet_strip"):
            env = self.panel(pid)
            self.assertEqual(env["states"], ["unreadable"], pid)
            self.assertTrue(env["error"].startswith("copy manifest unreadable: PermissionError"), env["error"])
            self.assertIsNone(env["data"])
        self.assert_up()

    def test_f5_malformed_content_keyerror(self):
        self.edit_json("SYNTHETIC_q4_walkforward.json", lambda d: d["origins"][0].pop("incumbent_hits"))
        env = self.panel("q4_learning_curves")
        self.assertEqual(env["states"], ["unreadable"])
        self.assertTrue(env["error"].startswith("content malformed: KeyError"), env["error"])
        self.assert_up()

    def test_f5_bad_manifest_date(self):
        self.refresh("SYNTHETIC_q2_model_diagnostics.json", copy_time="8 Dec 2026")
        env = self.panel("q2_model_diagnostics")
        self.assertEqual(env["states"], ["unreadable"])
        self.assertIn("copy_time is not an ISO-8601 date", env["error"])
        self.assertIsNone(env["data"])
        self.assert_up()

    def test_f5_symlink_escape_refused(self):
        name = "SYNTHETIC_q3_selfplay_episodes.json"
        os.remove(self.path(name))
        os.symlink("/etc/hostname", self.path(name))
        env = self.panel("q3_selfplay_activity")
        self.assertEqual(env["states"], ["unreadable"])
        self.assertIn("escapes its folder", env["error"])
        self.assertEqual(env["sha256"], "not available")
        self.assert_up()

    def test_f6_no_copy_record_not_ok(self):
        name = "SYNTHETIC_q2_model_diagnostics.json"
        self.edit_json("SYNTHETIC_copy_manifest.json", lambda m: m["copies"].pop(name), refresh=False)
        with open(self.path(name), "ab") as fh:
            fh.write(b" ")
        env = self.panel("q2_model_diagnostics")
        self.assertEqual(env["states"], ["not available: no copy record"])
        self.assertIsNone(env["data"])
        os.remove(self.path("SYNTHETIC_copy_manifest.json"))
        self.assertEqual(self.panel("fleet_strip")["states"], ["not available: no copy record"])

    def test_f8_stale_copy_against_clock(self):
        serve.CLOCK = lambda: COPY_EPOCH + 2 * 86400
        try:
            env = self.panel("q2_model_diagnostics")
        finally:
            serve.CLOCK = lambda: COPY_EPOCH + 60
        self.assertTrue(any(s.startswith("stale (copy is") for s in env["states"]), env["states"])
        self.assertNotIn("ok", env["states"])

    def test_f8_stale_sample_against_clock(self):
        # Copy time unchanged (rrig6600 sampled 30 s before it); clock 2 h later: only the clock
        # check can see that every host's newest sample is now 2 h old.
        serve.CLOCK = lambda: COPY_EPOCH + 7200
        try:
            env = self.panel("fleet_strip")
        finally:
            serve.CLOCK = lambda: COPY_EPOCH + 60
        self.assertEqual([h["state"] for h in env["data"]["hosts"]], ["stale", "stale", "stale"])

    def test_f8_sample_after_copy_unreadable(self):
        self.refresh("SYNTHETIC_rig_gpu_recorder.jsonl", copy_time="2020-01-01T00:00:00Z")
        env = self.panel("fleet_strip")
        self.assertEqual({h["state"] for h in env["data"]["hosts"]},
                         {"unreadable: sample time after copy time"})
        self.assertNotIn("ok", env["states"])

    def test_f9_label_exact_field(self):
        self.edit_json("SYNTHETIC_q2_model_diagnostics.json",
                       lambda d: d.update(label="PRODUCTION run - NOT SYNTHETIC"))
        env = self.panel("q2_model_diagnostics")
        self.assertEqual(env["states"], ["not labelled SYNTHETIC - refused"])
        self.assertIsNone(env["data"])

    def test_f12_q1_allow_list(self):
        def leak(d):
            d["pools"][0]["pool_contents"] = [123, 456]
            d["pools"][0]["identity"]["draw_values"] = [789]
            d["draws"] = [987]
        self.edit_json("SYNTHETIC_q1_pool_aggregates.json", leak)
        code, body = _get(self.port, "/api/panel/q1_candidate_landscape")
        env = json.loads(body)
        self.assertEqual(env["states"], ["ok"])
        for p in env["data"]["pools"]:
            self.assertLessEqual(set(p), set(serve.Q1_POOL) | {"identity", "probability_steps"} | S144A_SERVED)
            self.assertLessEqual(set(p["identity"]), set(serve.Q1_IDENTITY))
        self.assertNotIn("draws", env["data"])
        self.assertEqual(env["withheld_fields"],
                         ["file.draws", "pools[].identity.draw_values", "pools[].pool_contents"])

    def test_f14_changed_since_copy(self):
        with open(self.path("SYNTHETIC_q3_selfplay_episodes.json"), "ab") as fh:
            fh.write(b"\n")
        self.assertEqual(self.panel("q3_selfplay_activity")["states"], ["changed since copy"])

    def test_f15_unlabelled_refused(self):
        self.edit_json("SYNTHETIC_q3_selfplay_episodes.json", lambda d: d.pop("label"))
        env = self.panel("q3_selfplay_activity")
        self.assertEqual(env["states"], ["not labelled SYNTHETIC - refused"])
        self.assertIsNone(env["data"])


class ProbabilityS144a(_PrivateFixtures):
    """s144a: pool-hit probability percentage (owner 2026-12-08 08:54, row B110)."""
    Q1 = "SYNTHETIC_q1_pool_aggregates.json"

    def q1(self):
        env = self.panel("q1_candidate_landscape")
        self.assertEqual(env["states"], ["ok"])
        return env

    def test_s144a_percentage_luck_difference_per_size(self):
        for p, text in ((0.02, "2.0%"), (0.05, "5.0%"), (0.1, "10.0%"), (0.3, "30.0%"), (0.125, "12.5%"),
                        (0.0331, "3.3%"), (0.0, "0.0%")):
            self.assertEqual(serve.pct_text(p), text)
        pools = self.q1()["data"]["pools"]
        self.assertEqual({p["pool_size_k"] for p in pools}, set(S144A_LUCK))
        with open(os.path.join(FIXTURES, self.Q1), encoding="utf-8") as fh:
            raw = {p["pool_id"]: p for p in json.load(fh)["pools"]}
        n_with = 0
        for p in pools:
            k, est = p["pool_size_k"], raw[p["pool_id"]]["pool_hit_probability"]
            self.assertEqual(p["luck_pct"], S144A_LUCK[k], p["pool_id"])
            self.assertAlmostEqual(p["luck_probability"], k / 1000.0)
            if est is None:
                continue
            n_with += 1
            self.assertEqual(p["pool_hit_probability"], est)
            self.assertEqual(p["pool_hit_probability_pct"], "%s%%" % serve.pct_text(est)[:-1])
            self.assertAlmostEqual(float(p["pool_hit_probability_pct"][:-1]), est * 100, delta=0.05)
            self.assertAlmostEqual(p["difference_vs_luck"], est - k / 1000.0, places=6)
            want = "%+.1f" % ((est - k / 1000.0) * 100)
            self.assertEqual(p["difference_vs_luck_text"],
                             ("0.0" if want in ("+0.0", "-0.0") else want) + " points", p["pool_id"])
        self.assertGreaterEqual(n_with, 4)

    def test_s144a_missing_estimate_not_available(self):
        bad = [None, "absent", "0.03", 1.5, -0.1, True, float("nan")]

        def edit(d):
            for p, v in zip(d["pools"], bad):
                if v == "absent":
                    p.pop("pool_hit_probability")
                else:
                    p["pool_hit_probability"] = v
            d["pools"][7]["probability_steps"][0]["pool_hit_probability"] = None
        self.edit_json(self.Q1, edit)
        pools = self.q1()["data"]["pools"]
        for p in pools[:len(bad)]:
            self.assertEqual(p["pool_hit_probability_pct"], "not available", p["pool_id"])
            self.assertEqual(p["difference_vs_luck_text"], "not available", p["pool_id"])
            self.assertIsNone(p["difference_vs_luck"])
            self.assertEqual(p["luck_pct"], S144A_LUCK[p["pool_size_k"]])
        self.assertEqual(pools[7]["probability_steps"][0]["pool_hit_probability_pct"], "not available")
        body = json.dumps([p for p in pools if p["pool_hit_probability_pct"] == "not available"])
        self.assertNotIn('"0%"', body)
        self.assertNotIn('"0.0%"', body)
        js = _get(self.port, "/static/app.js")[1].decode()
        self.assertIn('view.pool_hit_probability_pct || "not available"', js)

    def test_s144a_calibration_label_always_present(self):
        env = self.q1()
        h = self.panel("q4_learning_curves")["data"]["probability_history"]
        views = [env["data"]["newest_pool"], h] + h["entries"]
        for p in env["data"]["pools"]:
            views += [p] + p["probability_steps"]
        for v in views:
            self.assertRegex(v["calibration_label"], S144A_CAL)
        cases = [("calibrated", None), ("calibrated", 0), ("calibrated", True), ("calibrated", "60"),
                 ("Calibrated", 60), (None, 60), ("calibrated", 60)]

        def edit(d):
            for p, (st, n) in zip(d["pools"], cases):
                p["calibration_state"], p["calibration_n"] = st, n
        self.edit_json(self.Q1, edit)
        pools = self.q1()["data"]["pools"]
        for p in pools[:len(cases) - 1]:
            self.assertEqual(p["calibration_label"], "UNCALIBRATED estimate", p["pool_id"])
            for s in p["probability_steps"]:
                self.assertEqual(s["calibration_label"], "UNCALIBRATED estimate")
        self.assertEqual(pools[len(cases) - 1]["calibration_label"], "calibrated on 60 graded draws")
        # On the page, the number is drawn only by probFigure, and probFigure puts the label beside it.
        js = _get(self.port, "/static/app.js")[1].decode()
        fig = js[js.index("function probFigure"):js.index("function probTile")]
        self.assertIn('el("span", "prob-pct"', fig)
        self.assertIn('"prob-calib"', fig)
        self.assertEqual(js.count("pool_hit_probability_pct"), 1, "the percentage is drawn only in probFigure")

    def test_s144a_allow_list_keeps_probability_drops_contents(self):
        def leak(d):
            d["pools"][0]["pool_contents"] = [123, 456]
            d["pools"][0]["probability_steps"][1]["draw_values"] = [789]
            d["pools"][9]["pool_members"] = [321]
        self.edit_json(self.Q1, leak)
        code, body = _get(self.port, "/api/panel/q1_candidate_landscape")
        env = json.loads(body)
        self.assertEqual(env["withheld_fields"], ["pools[].pool_contents", "pools[].pool_members",
                                                  "pools[].probability_steps[].draw_values"])
        pools_text = json.dumps(env["data"]["pools"])
        for tok in ("123", "456", "789", "321", "pool_contents", "draw_values", "pool_members"):
            self.assertNotRegex(pools_text, r"(?<![\w.])%s(?![\w.])" % tok)
        p0 = env["data"]["pools"][0]
        self.assertIsInstance(p0["pool_hit_probability"], float)
        self.assertNotEqual(p0["pool_hit_probability_pct"], "not available")
        self.assertIn("calibration_state", p0)
        self.assertIn("calibration_n", p0)
        for s in p0["probability_steps"]:
            self.assertEqual(set(s), set(serve.Q1_STEP) | S144A_SERVED)
        self.assertLessEqual({"pool_hit_probability", "calibration_state", "calibration_n"}, set(serve.Q1_POOL))

    def test_s144a_step_trail(self):
        for p in self.q1()["data"]["pools"]:
            steps = p["probability_steps"]
            self.assertEqual([s["step"] for s in steps], ["after sieve", "after training", "after vote"])
            for s in steps:
                self.assertEqual(s["pool_hit_probability_pct"], serve.pct_text(s["pool_hit_probability"]))
                self.assertEqual(s["calibration_label"], p["calibration_label"])
                self.assertEqual(s["luck_pct"], p["luck_pct"])
            self.assertEqual(steps[-1]["pool_hit_probability_pct"], p["pool_hit_probability_pct"])
        js = _get(self.port, "/static/app.js")[1].decode()
        self.assertIn('(p.probability_steps || []).forEach', js)

    def test_s144a_q4_history_line(self):
        with open(os.path.join(FIXTURES, "SYNTHETIC_q4_walkforward.json"), encoding="utf-8") as fh:
            raw = json.load(fh)["probability_history"]
        h = self.panel("q4_learning_curves")["data"]["probability_history"]
        k = raw["pool_size_k"]
        self.assertEqual((h["luck_probability"], h["luck_pct"]), (k / 1000.0, S144A_LUCK[k]))
        graded = [e for e in raw["entries"] if e["hit"] is not None]
        self.assertEqual(h["graded_draws"], len(graded))
        self.assertEqual(h["hits"], sum(1 for e in graded if e["hit"]))
        self.assertGreater(h["hits"], 0)
        self.assertIn(None, [e["hit"] for e in raw["entries"]])
        for e, r in zip(h["entries"], raw["entries"]):
            self.assertEqual(e["outcome"], {True: "hit", False: "miss", None: "not graded"}[r["hit"]])
            self.assertEqual(e["pool_hit_probability_pct"], serve.pct_text(r["said"]))
        js = _get(self.port, "/static/app.js")[1].decode()
        self.assertIn("node.appendChild(historyChart(d.probability_history", js)

    def test_s144a_collapsed_q1_header_shows_newest(self):
        tree = _Tree(_get(self.port, "/")[1].decode()).root
        heads = {}
        for n in tree.walk():
            if "card" in n.classes():
                heads[n.attrs["data-card"]] = [c for c in n.children if "card-head" in c.classes()][0]
        lines = {cid: [n for n in h.walk() if n.attrs.get("id") == "q1-headline"] for cid, h in heads.items()}
        self.assertEqual(len(lines["q1"]), 1)
        self.assertEqual(sum(len(v) for v in lines.values()), 1)
        self.assertEqual(lines["q1"][0].all_text().strip(), "newest pool: not available")
        newest = self.q1()["data"]["newest_pool"]
        self.assertEqual(newest["pool_id"], "SYN-POOL-010")
        self.assertNotEqual(newest["pool_hit_probability_pct"], "not available")

        def move(d):
            d["pools"][2]["created"] = "2026-12-31T00:00:00Z"
        self.edit_json(self.Q1, move)
        newest = self.q1()["data"]["newest_pool"]
        self.assertEqual(newest["pool_id"], "SYN-POOL-003")
        self.assertEqual(newest["pool_hit_probability_pct"], "not available")
        self.assertRegex(newest["calibration_label"], S144A_CAL)
        js = _get(self.port, "/static/app.js")[1].decode()
        self.assertIn('document.getElementById("q1-headline")', js)
        self.assertIn('h.appendChild(probFigure("prob-head", n));', js)


def _lum(hexc):
    """WCAG relative luminance of #rrggbb."""
    def ch(c):
        c = c / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


class LegendS145a(_PrivateFixtures):
    """s145a: Q1 heat-map colour legend, brighter palette, outcome key (owner 2026-12-08 09:10, B110)."""
    Q1 = "SYNTHETIC_q1_pool_aggregates.json"

    def landscape(self):
        env = self.panel("q1_candidate_landscape")
        self.assertEqual(env["states"], ["ok"])
        return env["data"]["synthetic_practice_landscape"]

    def page(self, path):
        code, body = _get(self.port, path)
        self.assertEqual(code, 200, path)
        return body.decode("utf-8")

    def fixture_values(self):
        with open(self.path(self.Q1), encoding="utf-8") as fh:
            return json.load(fh)["synthetic_practice_landscape"]

    def test_s145a_legend_ticks_match_fixture(self):
        vals = self.fixture_values()["values"]
        lg = self.landscape()["legend"]
        self.assertGreaterEqual(len(lg["ticks"]), 5)
        self.assertEqual((lg["ticks"][0], lg["ticks"][-1]), (min(vals), max(vals)))
        self.assertEqual((lg["min"], lg["max"]), (min(vals), max(vals)))
        self.assertEqual(lg["ticks"], sorted(lg["ticks"]))
        self.assertEqual(len(set(lg["ticks"])), len(lg["ticks"]), "ticks are distinct numbers")
        # The ticks follow the file, not a baked-in range.
        def rescale(d):
            v = d["synthetic_practice_landscape"]["values"]
            d["synthetic_practice_landscape"]["values"] = [round(x * 3 - 0.5, 4) for x in v]
        self.edit_json(self.Q1, rescale)
        vals = self.fixture_values()["values"]
        lg = self.landscape()["legend"]
        self.assertEqual((lg["ticks"][0], lg["ticks"][-1]), (min(vals), max(vals)))
        js = self.page("/static/app.js")
        self.assertIn('(lg.ticks || []).slice().reverse().forEach((t, i, a) => {', js)
        self.assertIn('box.appendChild(row);', js)
        self.assertIn('wrap.appendChild(heatLegend(lg));', js)
        self.assertIn('node.appendChild(heatMap(L));', js)
        # A landscape that is not a list of numbers is unreadable, never a made-up legend.
        self.edit_json(self.Q1, lambda d: d["synthetic_practice_landscape"].update(values=[0.1, True]))
        env = self.panel("q1_candidate_landscape")
        self.assertTrue(env["states"][0].startswith("unreadable"), env["states"])

    def test_s145a_unit_and_cell_text(self):
        lg = self.landscape()["legend"]
        self.assertIn("normalized support", lg["unit"])
        self.assertIn("NOT a probability", lg["unit"])
        self.assertIn("One cell is one number from 000 to 999", lg["cell"])
        self.assertIn("A brighter cell means more normalized support", lg["cell"])
        self.assertIn("left to right, then top to bottom", lg["layout"])
        self.assertIn("each row holds %d numbers" % lg["columns"], lg["layout"])
        self.assertEqual(lg["columns"] * lg["rows"], 1000)
        self.assertIn("Colour follows rank", lg["scale"])
        js = self.page("/static/app.js")
        for s in ('box.appendChild(el("div", "legend-unit", "Unit: " + (lg.unit || "not available")));',
                  'box.appendChild(el("div", "legend-text", lg.cell || "not available"));',
                  'box.appendChild(el("div", "legend-text", lg.layout || "not available"));',
                  'box.appendChild(el("div", "legend-text", lg.scale || "not available"));',
                  'out.appendChild(heatLegendText(lg));',
                  'if (i % cols === 0) g.appendChild(el("div", "heat-row", String(i).padStart(3, "0")));',
                  'g.appendChild(el("div", "heat-col", c % 10 === 0 ? "+" + c : ""));',
                  'c.addEventListener("click", () => show(i, v));',
                  'c.addEventListener("mouseover", () => show(i, v));'):
            self.assertIn(s, js)

    def test_s145a_palette_bright_ordered_both_themes(self):
        css = self.page("/static/style.css")
        blocks = dict(re.findall(r'\[data-theme="(dark|light)"\]\s*\{([^}]*)\}', css))
        for theme in ("dark", "light"):
            stops = dict(re.findall(r"--heat-(\d+):\s*(#[0-9a-fA-F]{6})", blocks[theme]))
            self.assertEqual(sorted(map(int, stops)), list(range(10)), theme)
            lums = [_lum(stops[str(i)]) for i in range(10)]
            self.assertEqual(lums, sorted(lums), "%s: each stop brighter than the last" % theme)
            self.assertEqual(len(set(lums)), 10, theme)
            self.assertLess(lums[0], 0.05, "%s: lowest is dark" % theme)
            self.assertGreater(lums[-1], 0.7, "%s: highest is bright" % theme)
            self.assertGreater((lums[-1] + 0.05) / (lums[0] + 0.05), 10, "%s: high contrast" % theme)
        js = self.page("/static/app.js")
        self.assertIn('const HEAT_STOPS = Array.from({length: 10}, (_, i) => "--heat-" + i);', js)
        self.assertIn("c.style.background = heatColour(rankOf(v), rgb);", js)
        self.assertIn('HEAT_STOPS.map(v => "var(" + v + ")").join(", ")', js)
        self.assertNotIn("Math.round(shade * 0.6)", js, "old dim orange shading is gone")

    def test_s145a_pool_members_outlined(self):
        L = self.landscape()
        src = self.fixture_values()
        k, vals = src["practice_pool_size_k"], src["values"]
        top = sorted(sorted(range(len(vals)), key=lambda i: (-vals[i], i))[:k])
        self.assertEqual(L["practice_pool_members"], top)
        self.assertEqual(len(top), k)
        self.assertIn("Outlined cell: one of the %d numbers in the SYNTHETIC practice pool" % k,
                      L["legend"]["pool_marker"])
        css = self.page("/static/style.css")
        self.assertRegex(css, r"\.heat \.pool-member, \.pool-member-sample \{ outline: 2px solid var\(--pool-mark\);")
        js = self.page("/static/app.js")
        self.assertIn('const c = el("div", "heat-cell" + (members.has(i) ? " pool-member" : ""));', js)
        self.assertIn('pm.appendChild(el("span", "pool-member-sample"));', js)
        self.assertIn('pm.appendChild(document.createTextNode(lg.pool_marker || "not available"));', js)
        # No pool size in the file: nothing is outlined and the legend says so.
        self.edit_json(self.Q1, lambda d: d["synthetic_practice_landscape"].pop("practice_pool_size_k"))
        L = self.landscape()
        self.assertEqual(L["practice_pool_members"], [])
        self.assertIn("not available", L["legend"]["pool_marker"])

    def test_s145a_outcome_key(self):
        env = self.panel("q1_candidate_landscape")
        served = {p["outcome_state"] for p in env["data"]["pools"]}
        js = self.page("/static/app.js")
        key = re.search(r"const OUTCOME_KEY = \[(.*?)\];", js, re.S).group(1)
        entries = re.findall(r'\["([^"]+)", "(outcome-[a-z]+)", "([^"]+)"\]', key)
        states = {e[0] for e in entries}
        self.assertLessEqual(served, states, "every served outcome state has a colour in the key")
        self.assertEqual({e[1] for e in entries},
                         {"outcome-hit", "outcome-miss", "outcome-sealed", "outcome-pending"})
        for e in entries:
            self.assertTrue(e[2].startswith(e[1][len("outcome-"):] + ":"), "key explains %s in words" % e[0])
        css = self.page("/static/style.css")
        blocks = dict(re.findall(r'\[data-theme="(dark|light)"\]\s*\{([^}]*)\}', css))
        for theme in ("dark", "light"):
            for v in ("--outcome-hit", "--outcome-miss", "--outcome-sealed", "--outcome-pending"):
                self.assertRegex(blocks[theme], re.escape(v) + r":\s*#[0-9a-fA-F]{6}", theme)
        for c in ("hit", "miss", "sealed"):
            self.assertIn(".outcome-%s { color: var(--outcome-%s); }" % (c, c), css)
        self.assertIn("node.appendChild(outcomeLegend());", js)
        self.assertIn("tr.lastChild.appendChild(outcomeBadge(d.pools[r - 1].outcome_state));", js)
        self.assertIn("title.appendChild(outcomeBadge(p.outcome_state));", js)


class StaticChecks(unittest.TestCase):
    def py_files(self):
        out = []
        for d, _, files in os.walk(CONSOLE):
            out += [os.path.join(d, f) for f in files if f.endswith(".py")]
        return out

    def test_no_forbidden_import_and_stdlib_only(self):
        files = self.py_files()
        self.assertTrue(files)
        for path in files:
            with open(path, encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), path)
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""] + [a.name for a in node.names]
                for n in names:
                    if (n, os.path.relpath(path, CONSOLE)) == COPIES_ONLY:
                        continue
                    for bad in FORBIDDEN:
                        self.assertNotIn(bad, n, "%s imports %s" % (path, n))
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertIn(a.name.split(".")[0], sys.stdlib_module_names, path)
                if isinstance(node, ast.ImportFrom) and node.level == 0:
                    self.assertIn(node.module.split(".")[0], sys.stdlib_module_names, path)
                if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "__import__":
                    self.fail("dynamic import in %s" % path)

    def test_static_assets_offline(self):
        for name in os.listdir(STATIC):
            with open(os.path.join(STATIC, name), encoding="utf-8") as fh:
                text = fh.read()
            urls = re.findall(r"(?:https?:)?//[A-Za-z0-9.-]+\.[A-Za-z]{2,}[^\s\"')]*", text)
            urls = [u for u in urls if u != "http://www.w3.org/2000/svg"]
            self.assertEqual(urls, [], name)


class _Node:
    def __init__(self, tag, attrs, parent):
        self.tag, self.attrs, self.parent, self.children, self.text = tag, dict(attrs), parent, [], ""

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()

    def all_text(self):
        return self.text + "".join(c.all_text() for c in self.children)

    def classes(self):
        return (self.attrs.get("class") or "").split()


class _Tree(html.parser.HTMLParser):
    VOID = {"meta", "link", "br", "img", "input", "hr"}

    def __init__(self, text):
        super().__init__()
        self.root = self.cur = _Node("#root", [], None)
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        n = _Node(tag, attrs, self.cur)
        self.cur.children.append(n)
        if tag not in self.VOID:
            self.cur = n

    def handle_endtag(self, tag):
        n = self.cur
        while n is not self.root and n.tag != tag:
            n = n.parent
        if n is not self.root:
            self.cur = n.parent

    def handle_data(self, data):
        self.cur.text += data


CARDS = ("q1", "q2", "q3", "q4", "strip", "timeline")


class PageControlsS142a(_Server):
    """s142a: theme setting, collapsible cards, per-browser memory (owner 2026-12-08 08:51)."""

    def page(self, path="/"):
        code, body = _get(self.port, path)
        self.assertEqual(code, 200, path)
        return body.decode("utf-8")

    def cards(self):
        tree = _Tree(self.page()).root
        return tree, {n.attrs.get("data-card"): n for n in tree.walk() if "card" in n.classes()}

    def test_s142a_theme_control_default_dark(self):
        tree, _ = self.cards()
        html_el = next(n for n in tree.walk() if n.tag == "html")
        self.assertEqual(html_el.attrs.get("data-theme"), "dark")
        sel = [n for n in tree.walk() if n.attrs.get("id") == "theme-select"]
        self.assertEqual(len(sel), 1)
        self.assertEqual(sel[0].tag, "select")
        self.assertEqual(sorted(o.attrs.get("value") for o in sel[0].children if o.tag == "option"),
                         ["dark", "light"])
        js = self.page("/static/app.js")
        self.assertIn('try { return window.localStorage.getItem(key); } catch (e)', js)
        self.assertIn('try { window.localStorage.setItem(key, value); } catch (e)', js)
        self.assertEqual(len(re.findall(r"\blocalStorage\.", js)), 2, "localStorage only inside the two try/catch helpers")
        self.assertNotIn("document.cookie", js)
        self.assertNotIn("method:", js, "no request other than GET")

    def test_s142a_both_theme_variables(self):
        css = self.page("/static/style.css")
        blocks = dict(re.findall(r'\[data-theme="(dark|light)"\]\s*\{([^}]*)\}', css))
        self.assertEqual(sorted(blocks), ["dark", "light"])
        names = {t: set(re.findall(r"(--[a-z0-9-]+)\s*:", b)) for t, b in blocks.items()}
        self.assertEqual(names["dark"], names["light"], "every variable defined in both themes")
        for v in ("--bg", "--fg", "--banner-bg", "--banner-fg", "--synthetic-fg", "--synthetic-bg",
                  "--chart-bg", "--series-1", "--series-2", "--series-3", "--series-base",
                  "--state-ok", "--state-warn"):
            self.assertIn(v, names["dark"])
        rest = re.sub(r'(?:\:root,\s*)?\[data-theme="(?:dark|light)"\]\s*\{[^}]*\}', "", css)
        self.assertEqual(re.findall(r"#[0-9a-fA-F]{3,6}\b", rest), [], "colours only through variables")
        js = self.page("/static/app.js")
        self.assertEqual(re.findall(r'"#[0-9a-fA-F]{3,6}"', js), [], "chart colours only through variables")
        self.assertIn('p.style.stroke = "var(--" + s.colour + ")"', js)

    def test_s142a_collapse_button_per_card(self):
        tree, cards = self.cards()
        self.assertEqual(sorted(k for k in cards if k), sorted(CARDS))
        in_cards = set()
        for cid in CARDS:
            card = cards[cid]
            btns = [n for n in card.walk() if "card-toggle" in n.classes()]
            self.assertEqual(len(btns), 1, cid)
            b = btns[0]
            self.assertEqual(b.tag, "button", cid)
            self.assertEqual(b.attrs.get("type"), "button", cid)
            self.assertEqual(b.attrs.get("aria-expanded"), "true", cid)
            bodies = [n for n in card.walk() if "card-body" in n.classes()]
            self.assertEqual(len(bodies), 1, cid)
            self.assertEqual(b.attrs.get("aria-controls"), bodies[0].attrs.get("id"), cid)
            panels = [n.attrs["data-panel"] for n in bodies[0].walk() if "data-panel" in n.attrs]
            self.assertTrue(panels, cid)
            in_cards.update(panels)
        every = {n.attrs["data-panel"] for n in tree.walk() if "data-panel" in n.attrs}
        self.assertEqual(every, in_cards, "every panel sits inside a collapsible card body")
        self.assertEqual(every, set(serve.PANELS), "every served panel has a place on the page")
        for bid, word in (("collapse-all", "collapse all"), ("expand-all", "expand all")):
            b = [n for n in tree.walk() if n.attrs.get("id") == bid]
            self.assertEqual(len(b), 1, bid)
            self.assertEqual((b[0].tag, b[0].all_text().strip()), ("button", word))

    def test_s142a_collapsed_header_keeps_state_and_synthetic(self):
        _, cards = self.cards()
        for cid in CARDS:
            heads = [n for n in cards[cid].children if "card-head" in n.classes()]
            self.assertEqual(len(heads), 1, cid)
            head = heads[0]
            self.assertFalse([n for n in head.walk() if "card-body" in n.classes()], cid)
            state = [n for n in head.walk() if "card-state" in n.classes()]
            self.assertEqual(len(state), 1, cid)
            self.assertIn("state", state[0].classes())
            self.assertEqual(state[0].all_text().strip(), serve.NOT_AVAILABLE, cid)
            syn = [n for n in head.walk() if "synthetic" in n.classes()]
            self.assertEqual(len(syn), 1, cid)
            self.assertEqual(syn[0].all_text().strip(), serve.SYNTHETIC, cid)
            self.assertTrue(head.all_text().strip(), cid)
        js = self.page("/static/app.js")
        # Collapsing hides only the body; the header (title, state, SYNTHETIC) stays in view.
        self.assertIn('body.hidden = collapsed;', js)
        self.assertIn('btn.setAttribute("aria-expanded", collapsed ? "false" : "true");', js)
        self.assertIn('card.querySelector(".card-body")', js)
        self.assertIn(".card-body[hidden] { display: none; }", self.page("/static/style.css"))


# ---------------------------------------------------------------------------------------------
# s150a: fixes for attack s148x (row B110). Each test names the finding it covers.
def _strict(body):
    """Parse as strict JSON: NaN / Infinity tokens are an error, as in a browser's JSON.parse."""
    def bad(tok):
        raise ValueError("non-JSON token %s" % tok)
    return json.loads(body, parse_constant=bad)


def _css_vars(css):
    out = {}
    for theme, sel in (("dark", r':root, \[data-theme="dark"\]'), ("light", r'\[data-theme="light"\]')):
        block = re.search(sel + r"\s*\{(.*?)\}", css, re.S).group(1)
        vals = dict(re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b|transparent)", block))
        out[theme] = {k: ("#" + "".join(c * 2 for c in v[1:]) if len(v) == 4 else v) for k, v in vals.items()}
    return out


def _contrast(a, b):
    la, lb = sorted([_lum(a), _lum(b)], reverse=True)
    return (la + 0.05) / (lb + 0.05)


class Fixes150a(_PrivateFixtures):
    Q1 = "SYNTHETIC_q1_pool_aggregates.json"
    Q4 = "SYNTHETIC_q4_walkforward.json"

    def body(self, pid):
        code, body = _get(self.port, "/api/panel/" + pid)
        self.assertEqual(code, 200)
        return body.decode("utf-8")

    def test_s150a_a1_non_finite_q1_is_figure_not_available(self):
        def edit(d):
            d["pools"][0]["pool_hit_probability"] = float("nan")
            d["pools"][1]["probability_steps"][0]["pool_hit_probability"] = float("-inf")
            d["synthetic_practice_landscape"]["values"][5] = float("inf")
        self.edit_json(self.Q1, edit)
        with open(self.path(self.Q1), encoding="utf-8") as fh:
            self.assertIn("NaN", fh.read(), "the fixture really holds a NaN token")
        body = self.body("q1_candidate_landscape")
        env = _strict(body)                      # the server never emits invalid JSON
        self.assertEqual(env["states"], ["ok"])  # one bad value never blanks the panel
        pools = env["data"]["pools"]
        self.assertEqual(len(pools), 10)
        self.assertEqual(pools[0]["pool_hit_probability_pct"], "not available")
        self.assertIsNone(pools[0]["pool_hit_probability"])
        self.assertEqual(pools[1]["probability_steps"][0]["pool_hit_probability_pct"], "not available")
        self.assertNotEqual(pools[1]["pool_hit_probability_pct"], "not available")
        self.assertEqual(env["data"]["newest_pool"]["pool_id"], "SYN-POOL-010")
        L = env["data"]["synthetic_practice_landscape"]
        self.assertIsNone(L["values"][5])
        finite = [v for v in L["values"] if v is not None]
        self.assertEqual((L["legend"]["min"], L["legend"]["max"]), (min(finite), max(finite)))
        self.assertEqual(L["legend"]["not_available_cells"], 1)
        self.assertIn("not available", L["legend"]["not_available_text"])
        self.assertEqual(env["not_available_fields"],
                         ["pools[].pool_hit_probability", "pools[].probability_steps[].pool_hit_probability",
                          "synthetic_practice_landscape.values[]"])
        # A malformed file is 'unreadable' for its own panel only.
        with open(self.path(self.Q4), "w", encoding="utf-8") as fh:
            fh.write('{"label": "SYNTHETIC", "origins": [')
        self.refresh(self.Q4)
        self.assertEqual(_strict(self.body("q4_learning_curves"))["states"], ["unreadable"])
        self.assertEqual(_strict(self.body("q1_candidate_landscape"))["states"], ["ok"])

    def test_s150a_a3_non_finite_q4_and_other_panels(self):
        def edit(d):
            d["probability_history"]["entries"][2]["said"] = float("nan")
            d["origins"][0]["incumbent_hits"] = float("inf")
        self.edit_json(self.Q4, edit)
        self.edit_json("SYNTHETIC_q2_model_diagnostics.json",
                       lambda d: d["models"][0]["train_loss"].__setitem__(1, float("nan")))
        env = _strict(self.body("q4_learning_curves"))
        self.assertNotIn("unreadable", env["states"])
        h = env["data"]["probability_history"]
        self.assertEqual(h["entries"][2]["pool_hit_probability_pct"], "not available")
        self.assertFalse(h["entries"][2]["said_valid"])
        self.assertTrue(h["entries"][3]["said_valid"])
        o = env["data"]["origins"]
        self.assertIsNone(o[0]["incumbent_rate"])
        self.assertIsNotNone(o[0]["challenger_rate"])
        self.assertIsNotNone(o[1]["incumbent_rate"])
        q2 = _strict(self.body("q2_model_diagnostics"))
        self.assertNotIn("unreadable", q2["states"])
        self.assertIsNotNone(q2["data"])
        self.assertIsNone(q2["data"]["models"][0]["train_loss"][1])
        for pid in serve.PANELS:
            _strict(self.body(pid))

    def test_s150a_a6_history_marks_valid_only(self):
        def edit(d):
            e = d["probability_history"]["entries"]
            e[3]["said"], e[4]["said"], e[5]["said"] = 7.5, -0.2, None
        self.edit_json(self.Q4, edit)
        h = _strict(self.body("q4_learning_curves"))["data"]["probability_history"]
        valid = [e["said_valid"] for e in h["entries"]]
        self.assertEqual([i for i, v in enumerate(valid) if not v], [3, 4, 5])
        self.assertEqual(h["entries"][3]["pool_hit_probability_pct"], "not available")
        js = _get(self.port, "/static/app.js")[1].decode()
        chart = js[js.index("function historyChart"):js.index("function heatMap")]
        self.assertIn('e.said_valid === true && typeof e.said === "number" ? [x(i), y(e.said)] : null', chart)
        self.assertIn('filter(e => e.said_valid === true', chart)
        self.assertIn("not available (left out of the line): ", chart)

    def test_s150a_a7_newest_by_utc_time(self):
        def put(created):
            def f(d):
                for p, c in zip(d["pools"], created):
                    p["created"] = c
            self.edit_json(self.Q1, f)
            return _strict(self.body("q1_candidate_landscape"))["data"]["newest_pool"]
        base = ["2026-12-08T09:%02d:00Z" % i for i in range(10)]
        n = put(["2026-12-08T10:00:00+05:00"] + base[1:])      # 05:00Z, the oldest
        self.assertEqual(n["pool_id"], "SYN-POOL-010")
        self.assertEqual(n["created_utc"], "2026-12-08T09:09:00Z")
        n = put(base[:9] + ["unknown"])                          # junk is never newest
        self.assertEqual(n["pool_id"], "SYN-POOL-009")
        n = put(base[:8] + ["2026-12-31T00:00:00", None])        # no time zone, missing
        self.assertEqual(n["pool_id"], "SYN-POOL-008")
        n = put(["never"] * 10)
        self.assertIsNone(n)
        js = _get(self.port, "/static/app.js")[1].decode()
        self.assertIn('if (!n) { h.appendChild(el("span", null, "newest pool: not available")); return; }', js)

    def test_s150a_a4_allow_list_checks_types(self):
        leak = [123, 456, 789, 42]

        def edit(d):
            p = d["pools"][0]
            for f in ("pool_hit_probability", "created", "calibration_state", "calibration_n"):
                p[f] = list(leak)
            p["pool_size_k"] = "20"
            p["probability_steps"][0]["step"] = {"pool_members": list(leak)}
            d["synthetic_practice_landscape"]["practice_pool_size_k"] = {"draws": list(leak)}
        self.edit_json(self.Q1, edit)
        env = _strict(self.body("q1_candidate_landscape"))
        self.assertEqual(env["states"], ["ok"])
        self.assertEqual(env["withheld_fields"], [
            "pools[].calibration_n", "pools[].calibration_state", "pools[].created",
            "pools[].pool_hit_probability", "pools[].pool_size_k", "pools[].probability_steps[].step",
            "synthetic_practice_landscape.practice_pool_size_k"])
        text = json.dumps(env["data"]["pools"]) + json.dumps(
            {k: v for k, v in env["data"]["synthetic_practice_landscape"].items() if k != "values"})
        for tok in ("123", "456", "789", "pool_members"):
            self.assertFalse(re.search(r"(?<![\w.])%s(?![\w.])" % tok, text), tok)
        self.assertNotIn('"draws"', text)
        p0 = env["data"]["pools"][0]
        self.assertEqual(p0["pool_hit_probability_pct"], "not available")
        self.assertEqual(p0["calibration_label"], "UNCALIBRATED estimate")
        self.assertNotIn("pool_size_k", p0)
        for f, kind in serve.FIELD_KIND.items():
            self.assertEqual(serve._kind_ok(kind, [1]), kind == "list", f)
            self.assertEqual(serve._kind_ok(kind, {"a": 1}), kind == "object", f)

    def test_s150a_a5_q4_history_allow_list(self):
        def edit(d):
            h = d["probability_history"]
            h["pool_members"] = [123, 456]
            h["entries"][0]["draw_value"] = 789
            h["entries"][1]["said"] = [0.1, 0.2]
            h["entries"][2]["time"] = "2026-12-01T00:00:00Z"
        self.edit_json(self.Q4, edit)
        env = _strict(self.body("q4_learning_curves"))
        self.assertEqual(env["withheld_fields"], ["probability_history.entries[].draw_value",
                                                  "probability_history.entries[].said",
                                                  "probability_history.pool_members"])
        h = env["data"]["probability_history"]
        self.assertNotIn("pool_members", h)
        for e in h["entries"]:
            self.assertLessEqual(set(e), set(serve.Q4_ENTRY) | S144A_SERVED | {"outcome", "said_valid"})
        self.assertEqual(h["entries"][2]["time"], "2026-12-01T00:00:00Z")
        self.assertEqual(h["entries"][1]["pool_hit_probability_pct"], "not available")
        self.assertFalse(re.search(r"(?<![\w.])(123|456|789)(?![\w.])", json.dumps(h)), "contents leaked")
        self.assertEqual(set(serve.Q4_ENTRY), {"draw_id", "time", "said", "hit"})

    def test_s150a_ties_ordered_by_number(self):
        lg = _strict(self.body("q1_candidate_landscape"))["data"]["synthetic_practice_landscape"]["legend"]
        self.assertIn("ties are ordered by number", lg["ties"])   # the shipped fixture has ties
        self.edit_json(self.Q1, lambda d: d["synthetic_practice_landscape"].update(values=list(range(1000))))
        lg = _strict(self.body("q1_candidate_landscape"))["data"]["synthetic_practice_landscape"]["legend"]
        self.assertIsNone(lg["ties"])
        self.assertIn("(the 20 highest-support numbers here)", lg["pool_marker"])
        self.edit_json(self.Q1, lambda d: d["synthetic_practice_landscape"].update(values=[5.0] * 1000))
        lg = _strict(self.body("q1_candidate_landscape"))["data"]["synthetic_practice_landscape"]["legend"]
        self.assertIn("ties are ordered by number", lg["ties"])
        self.assertNotIn("highest", lg["pool_marker"])
        self.assertIn("first 20 numbers in number order", lg["pool_marker"])
        self.edit_json(self.Q1, lambda d: d["synthetic_practice_landscape"].update(
            values=[float(i % 7) for i in range(1000)]))
        lg = _strict(self.body("q1_candidate_landscape"))["data"]["synthetic_practice_landscape"]["legend"]
        self.assertIn("ties are ordered by number", lg["ties"])
        self.assertIn("ties ordered by number", lg["pool_marker"])
        js = _get(self.port, "/static/app.js")[1].decode()
        self.assertIn('if (lg.ties) box.appendChild(el("div", "legend-text legend-ties", lg.ties));', js)

    def test_s150a_a11_one_percentage_format(self):
        for p, text in ((0.0999, "10.0%"), (0.1, "10.0%"), (0.3, "30.0%"), (0.02, "2.0%"), (1.0, "100.0%")):
            self.assertEqual(serve.pct_text(p), text)
        for p in (0.0001, 0.05, 0.0999, 0.1, 0.1001, 0.5, 0.999):
            self.assertRegex(serve.pct_text(p), r"^\d+\.\d%$")

    def test_s150a_a13_heat_map_keyboard_static(self):
        js = _get(self.port, "/static/app.js")[1].decode()
        hm = js[js.index("function heatMap"):js.index("function heatLegend(")]
        for s in ("c.tabIndex = i === 0 ? 0 : -1;", 'c.addEventListener("focus", () => show(i, v));',
                  'c.addEventListener("keydown", ev => {', "ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols",
                  "cells[to].focus();", 'readout.setAttribute("aria-live", "polite");'):
            self.assertIn(s, hm)
        self.assertIn(".heat-cell:focus-visible", _get(self.port, "/static/style.css")[1].decode())

    def test_s150a_m12_m15_contrast_both_themes(self):
        """Banner, SYNTHETIC label and every state word at least 4.5:1 on what they sit on, both themes."""
        v = _css_vars(_get(self.port, "/static/style.css")[1].decode())
        for theme in ("dark", "light"):
            t = v[theme]
            syn_grounds = ([t["synthetic-bg"]] if t["synthetic-bg"] != "transparent"
                           else [t["head-bg"], t["panel-bg"], t["bg"]])
            pairs = [("banner", t["banner-fg"], t["banner-bg"])]
            pairs += [("SYNTHETIC label", t["synthetic-fg"], g) for g in syn_grounds]
            for word in ("state-ok", "state-warn"):   # ok / unreadable / not available / stale / UNCALIBRATED
                pairs += [(word, t[word], t[g]) for g in ("head-bg", "panel-bg", "bg")]
            for what, fg, bg in pairs:
                self.assertGreaterEqual(_contrast(fg, bg), 4.5, "%s %s %s on %s" % (theme, what, fg, bg))


CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")


class _ProbeHandler(serve.Handler):
    """Test-only pages on the same loopback origin: the console page plus one probe script, a
    localStorage seed page, and a panel whose reply is not valid JSON. Nothing here ships."""

    def do_GET(self):
        path, srv = self.path.split("?", 1)[0], self.server
        if path == "/__probe":
            with open(os.path.join(STATIC, "index.html"), encoding="utf-8") as fh:
                page = fh.read().replace('<script src="/static/app.js"></script>',
                                         '<script src="/static/app.js"></script><script src="/__probe.js"></script>')
            return self._send(200, page.encode(), "text/html; charset=utf-8")
        if path == "/__seed":
            return self._send(200, b'<!doctype html><script src="/__seed.js"></script>', "text/html; charset=utf-8")
        if path in ("/__probe.js", "/__seed.js"):
            return self._send(200, srv.scripts[path].encode(), "text/javascript; charset=utf-8")
        if path.startswith("/api/panel/") and path[len("/api/panel/"):] in srv.broken:
            return self._send(200, b'{"states": ["ok"], "data": NaN', "application/json")
        return super().do_GET()


@unittest.skipUnless(CHROME, "no headless Chrome on this box: the browser checks are static only")
class BrowserS150a(_PrivateFixtures):
    """Local headless Chrome, --dump-dom, against a loopback port only (as attack s148x did)."""

    def dom(self, path="/", scripts=None, broken=()):
        srv = serve.ThreadingHTTPServer((serve.BIND_HOST, 0), _ProbeHandler)
        srv.scripts, srv.broken = scripts or {}, set(broken)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        prof = tempfile.mkdtemp(prefix="s150a_chrome_")
        try:
            r = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run",
                                "--no-default-browser-check", "--user-data-dir=" + prof,
                                "--virtual-time-budget=6000", "--dump-dom",
                                "http://127.0.0.1:%d%s" % (srv.server_address[1], path)],
                               capture_output=True, text=True, timeout=90)
            return r.stdout
        finally:
            srv.shutdown()
            srv.server_close()
            shutil.rmtree(prof, ignore_errors=True)

    @staticmethod
    def card_state(dom, card):
        m = re.search(r'data-card="%s".*?class="state card-state[^"]*">([^<]*)<' % card, dom, re.S)
        return m.group(1) if m else None

    @staticmethod
    def headline(dom):
        m = re.search(r'id="q1-headline">(.*?)</span>\s*<span class="synthetic card-synthetic"', dom, re.S)
        return re.sub(r"<[^>]+>", "", m.group(1)) if m else None

    def test_s150a_browser_default_page(self):
        dom = self.dom()
        self.assertIn('class="prob-tile"', dom, "page rendered")
        # M06: the collapsed Q1 header names the newest pool with its figure and label.
        self.assertRegex(self.headline(dom), r"^newest SYN-POOL-010: \d+\.\d%(UNCALIBRATED estimate|calibrated on \d+ graded draws)")
        # M09: a card is 'ok' only when every panel is; Q4 has a panel with no fixture.
        self.assertEqual(self.card_state(dom, "q1"), "ok")
        q4 = self.card_state(dom, "q4")
        self.assertNotEqual(q4, "ok")
        self.assertIn("not available", q4.split("; "))
        # M11: each pool's outcome badge carries the colour class of its state.
        want = {"graded: hit": "outcome-hit", "graded: miss": "outcome-miss",
                "sealed, awaiting draw": "outcome-sealed", "pending": "outcome-pending"}
        badges = re.findall(r'<span class="outcome (outcome-\w+)"><span class="outcome-dot"></span>([^<]*)</span>', dom)
        tile_badges = [b for b in badges if b[1] in want]
        self.assertGreaterEqual(len(tile_badges), 20)
        for cls, state in tile_badges:
            self.assertEqual(cls, want[state], state)

    def test_s150a_browser_bad_values_stay_local(self):
        """A1/A3/A6 in the browser: NaN pool estimate, NaN and 7.5 'said': cards still draw."""
        self.edit_json("SYNTHETIC_q1_pool_aggregates.json",
                       lambda d: d["pools"][0].update(pool_hit_probability=float("nan")))

        def q4(d):
            e = d["probability_history"]["entries"]
            e[3]["said"], e[7]["said"] = 7.5, float("nan")
        self.edit_json("SYNTHETIC_q4_walkforward.json", q4)
        dom = self.dom()
        self.assertEqual(dom.count('class="prob-tile"'), 10)
        self.assertEqual(self.card_state(dom, "q1"), "ok")
        self.assertTrue(self.headline(dom).startswith("newest SYN-POOL-010: "))
        lines = re.findall(r'<polyline points="([^"]*)"[^>]*stroke: var\(--series-1\)', dom)
        hist = lines[-1].split()
        self.assertEqual(len(hist), 22, "24 entries, 2 not valid -> 22 points")
        ys = [float(p.split(",")[1]) for p in hist]
        self.assertTrue(all(10 <= y <= 106 for y in ys), ys)
        self.assertIn("not available (left out of the line): SYN-DRAW-04, SYN-DRAW-08", dom)

    def test_s150a_browser_missing_said_never_at_zero(self):
        """M05: a draw with no estimate is left out of the line, never drawn at 0%."""
        self.edit_json("SYNTHETIC_q4_walkforward.json",
                       lambda d: [e.pop("said") for e in d["probability_history"]["entries"][:4]])
        dom = self.dom()
        hist = re.findall(r'<polyline points="([^"]*)"[^>]*stroke: var\(--series-1\)', dom)[-1].split()
        self.assertEqual(len(hist), 20)
        self.assertIn("not available (left out of the line): SYN-DRAW-01, SYN-DRAW-02", dom)

    def test_s150a_browser_parse_failure_is_panel_unreadable(self):
        dom = self.dom(broken={"q2_model_diagnostics"})
        self.assertEqual(self.card_state(dom, "q2"), "unreadable")
        m = re.search(r'data-panel="q2_model_diagnostics">(.*?)</div>', dom, re.S)
        self.assertIn('<span class="state state-warn">unreadable</span>', m.group(1))
        self.assertEqual(self.card_state(dom, "q1"), "ok")
        self.assertIn('class="prob-tile"', dom)

    def test_s150a_browser_stored_theme_and_collapse(self):
        """M07/M08: the stored theme and collapse state are applied on reload."""
        js = _get(self.port, "/static/app.js")[1].decode()
        tk, ck = re.search(r'const THEME_KEY = "([^"]+)", COLLAPSED_KEY = "([^"]+)";', js).groups()
        seed = ('localStorage.setItem("%s", "light"); localStorage.setItem("%s", JSON.stringify(["q2"]));'
                ' location.replace("/");' % (tk, ck))
        dom = self.dom("/__seed", scripts={"/__seed.js": seed})
        self.assertRegex(dom, r'<html lang="en" data-theme="light"')
        tog = {card: exp for exp, card in re.findall(r'aria-expanded="(true|false)" aria-controls="(\w+)-body"', dom)}
        self.assertEqual(tog.get("q2"), "false", tog)
        self.assertEqual(tog.get("q1"), "true", tog)

    def test_s150a_browser_heat_map_keyboard(self):
        """A13: Tab reaches one cell; arrow keys move the focused cell and the readout follows."""
        probe = r'''
setTimeout(() => {
  const out = [], cells = [...document.querySelectorAll(".heat-cell")];
  const ro = document.querySelector(".heat-readout");
  const tab = cells.filter(c => c.tabIndex === 0);
  out.push("tabbable=" + tab.length);
  tab[0].focus();
  const at = () => cells.indexOf(document.activeElement) + "|" + ro.textContent.split(":")[0];
  out.push("start=" + at());
  const key = k => document.activeElement.dispatchEvent(new KeyboardEvent("keydown", {key: k, bubbles: true, cancelable: true}));
  for (const k of ["ArrowRight", "ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp", "End", "Home"]) { key(k); out.push(k + "=" + at()); }
  out.push("tabbable_after=" + cells.filter(c => c.tabIndex === 0).length);
  const pre = document.createElement("pre"); pre.id = "probe"; pre.textContent = out.join(";");
  document.body.appendChild(pre);
}, 2500);'''
        dom = self.dom("/__probe", scripts={"/__probe.js": probe})
        m = re.search(r'<pre id="probe">([^<]*)</pre>', dom)
        self.assertIsNotNone(m, "probe ran")
        self.assertEqual(m.group(1).split(";"), [
            "tabbable=1", "start=0|number 000", "ArrowRight=1|number 001", "ArrowRight=2|number 002",
            "ArrowDown=52|number 052", "ArrowLeft=51|number 051", "ArrowUp=1|number 001",
            "End=999|number 999", "Home=0|number 000", "tabbable_after=1"])


class CommandLine(unittest.TestCase):
    def test_one_command_starts_on_loopback(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        proc = subprocess.Popen([sys.executable, os.path.join(CONSOLE, "serve.py"), "--port", str(port)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            line = proc.stdout.readline()
            self.assertIn("http://127.0.0.1:%d/" % port, line)
            self.assertIn("SYNTHETIC", line)
            deadline = time.time() + 10
            while True:
                try:
                    code, _ = _get(port, "/api/panels")
                    break
                except OSError:
                    if time.time() > deadline:
                        raise
                    time.sleep(0.1)
            self.assertEqual(code, 200)
        finally:
            proc.terminate()
            proc.communicate(timeout=10)


if __name__ == "__main__":
    unittest.main()
